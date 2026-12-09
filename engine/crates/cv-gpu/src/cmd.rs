//! Command recording: dispatch with a barrier after it, copies, timestamps, submit and wait.

use crate::decoder::Imported;
use crate::gpu::{Dev, Gpu, MAX_TIMESTAMPS, Slot};
use crate::resources::{Bind, Buffer, BufferInner, Image, ImageInner, Pipeline, PipelineInner, Res, color_range};
use anyhow::{Result, bail, ensure};
use ash::vk;
use std::fmt;
use std::marker::PhantomData;
use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

/// Keeps resources alive until the submission that uses them has completed (or forever, if it never does).
#[allow(dead_code)] // the payloads are only held, never read
pub(crate) enum Keep {
    Image(Arc<ImageInner>),
    Buffer(Arc<BufferInner>),
    Pipeline(Arc<PipelineInner>),
    Imported(Arc<Imported>),
}

/// A descriptor as the dispatch needs it. Internal resources (imported dma-buf images) go through this too.
#[derive(Clone, Copy)]
pub(crate) enum Bound {
    None,
    Storage(vk::ImageView),
    Sampled(vk::ImageView),
    Buffer(vk::Buffer),
}

const MAX_BINDS: usize = 16;
/// A submission that takes longer than this is a hung GPU.
const SUBMIT_TIMEOUT: Duration = Duration::from_secs(10);

/// One recording command buffer.
///
/// `'a` is the borrow of every buffer the commands use: while a `Cmd` exists, those buffers cannot be mapped
/// (`Buffer::mapped`/`mapped_mut` take `&mut`), and `submit_wait` returns only after the GPU is done with them.
pub struct Cmd<'a> {
    pub(crate) dev: Arc<Dev>,
    slot: Option<Slot>,
    _buffers: PhantomData<&'a Buffer>,
}

/// The timestamps of one submission: `(label, ms since the first timestamp)` in recording order. Derefs to a
/// slice; held inline, so reading timestamps never allocates.
#[derive(Clone, Copy)]
pub struct Timestamps {
    n: usize,
    t: [(&'static str, f32); MAX_TIMESTAMPS as usize],
}

impl Deref for Timestamps {
    type Target = [(&'static str, f32)];
    fn deref(&self) -> &Self::Target {
        &self.t[..self.n]
    }
}

impl fmt::Debug for Timestamps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl Gpu {
    /// Start recording. Fails once an earlier submission timed out (the GPU is then considered hung).
    pub fn begin<'a>(&self) -> Result<Cmd<'a>> {
        let dev = &self.dev;
        ensure!(!dev.is_poisoned(), "the GPU is unusable: an earlier submission did not finish");
        let popped = dev.slots.lock().unwrap().pop();
        let slot = match popped {
            Some(s) => s,
            None => dev.new_slot()?,
        };
        // SAFETY: the slot's command buffer is not pending (its last submission completed) and its pool is used
        // by this `Cmd` only; beginning implicitly resets it (RESET_COMMAND_BUFFER pool).
        let begun = unsafe {
            dev.device
                .begin_command_buffer(
                    slot.cb,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map(|()| dev.device.cmd_reset_query_pool(slot.cb, slot.queries, 0, MAX_TIMESTAMPS))
        };
        if let Err(e) = begun {
            recycle(dev, slot);
            return Err(e.into());
        }
        Ok(Cmd { dev: dev.clone(), slot: Some(slot), _buffers: PhantomData })
    }
}

/// Return an idle slot to the free list with empty scratch lists (their capacity is kept).
fn recycle(dev: &Dev, mut slot: Slot) {
    slot.labels.clear();
    slot.keep.clear();
    dev.slots.lock().unwrap().push(slot);
}

impl<'a> Cmd<'a> {
    fn slot(&mut self) -> &mut Slot {
        self.slot.as_mut().expect("Cmd used after submit")
    }

    fn cb(&self) -> vk::CommandBuffer {
        self.slot.as_ref().expect("Cmd used after submit").cb
    }

    fn memory_barrier(
        &self,
        src_stage: vk::PipelineStageFlags,
        src: vk::AccessFlags,
        dst_stage: vk::PipelineStageFlags,
        dst: vk::AccessFlags,
    ) {
        let b = [vk::MemoryBarrier::default().src_access_mask(src).dst_access_mask(dst)];
        // SAFETY: the command buffer is recording.
        unsafe {
            self.dev.device.cmd_pipeline_barrier(
                self.cb(),
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &b,
                &[],
                &[],
            )
        };
    }

    fn image_barrier(
        &self,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
        b: vk::ImageMemoryBarrier,
    ) {
        // SAFETY: the command buffer is recording.
        unsafe {
            self.dev.device.cmd_pipeline_barrier(
                self.cb(),
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[b.subresource_range(color_range())],
            )
        };
    }

    /// Run `p` over `groups` workgroups with `res` bound at bindings 0.. and `push` as the push constants, then a
    /// full compute->compute memory barrier, so the next dispatch sees all writes.
    pub fn dispatch(&mut self, p: &Pipeline, res: &[Res<'a>], push: &[u8], groups: [u32; 3]) {
        let pi = &*p.inner;
        assert_eq!(res.len(), pi.binds.len(), "dispatch: {} resources for {} bindings", res.len(), pi.binds.len());
        assert!(res.len() <= MAX_BINDS, "dispatch: more than {MAX_BINDS} bindings");
        let mut bound = [Bound::None; MAX_BINDS];
        for (i, (r, b)) in res.iter().zip(&pi.binds).enumerate() {
            bound[i] = match (r, b) {
                (Res::Image(im), Bind::StorageImage) => {
                    self.slot().keep.push(Keep::Image(im.inner.clone()));
                    Bound::Storage(im.inner.view)
                }
                (Res::Image(im), Bind::SampledImage) => {
                    self.slot().keep.push(Keep::Image(im.inner.clone()));
                    Bound::Sampled(im.inner.view)
                }
                (Res::Buffer(bf), Bind::StorageBuffer) => {
                    self.slot().keep.push(Keep::Buffer(bf.inner.clone()));
                    Bound::Buffer(bf.inner.buf)
                }
                _ => panic!("dispatch: binding {i} is {b:?} but the resource is a different kind"),
            };
        }
        self.dispatch_bound(p, &bound[..res.len()], push, groups);
    }

    /// Hold `k` until this submission completes.
    pub(crate) fn keep(&mut self, k: Keep) {
        self.slot().keep.push(k);
    }

    /// `dispatch` on raw descriptors; the caller keeps the bound resources alive through `keep`.
    pub(crate) fn dispatch_bound(&mut self, p: &Pipeline, bound: &[Bound], push: &[u8], groups: [u32; 3]) {
        let pi = &*p.inner;
        assert_eq!(
            push.len(),
            pi.push_bytes as usize,
            "dispatch: push constants are {} bytes, expected {}",
            push.len(),
            pi.push_bytes
        );
        self.slot().keep.push(Keep::Pipeline(p.inner.clone()));
        let dev = &self.dev;
        let cb = self.cb();

        let mut images = [vk::DescriptorImageInfo::default(); MAX_BINDS];
        let mut buffers = [vk::DescriptorBufferInfo::default(); MAX_BINDS];
        for (i, b) in bound.iter().enumerate() {
            match *b {
                Bound::Storage(view) => {
                    images[i] =
                        vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)
                }
                Bound::Sampled(view) => {
                    images[i] = vk::DescriptorImageInfo::default()
                        .sampler(dev.sampler)
                        .image_view(view)
                        .image_layout(vk::ImageLayout::GENERAL)
                }
                Bound::Buffer(buf) => {
                    buffers[i] = vk::DescriptorBufferInfo::default().buffer(buf).range(vk::WHOLE_SIZE)
                }
                Bound::None => unreachable!("unbound slot below the binding count"),
            }
        }
        let mut writes = [vk::WriteDescriptorSet::default(); MAX_BINDS];
        for (i, b) in bound.iter().enumerate() {
            let w = vk::WriteDescriptorSet::default().dst_binding(i as u32);
            writes[i] = match b {
                Bound::Storage(_) => {
                    w.descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(std::slice::from_ref(&images[i]))
                }
                Bound::Sampled(_) => w
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&images[i])),
                Bound::Buffer(_) => {
                    w.descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&buffers[i]))
                }
                Bound::None => unreachable!(),
            };
        }
        // SAFETY: recording command buffer; `writes` reference live local arrays; layouts match the pipeline.
        unsafe {
            dev.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pi.pipeline);
            dev.push_desc.cmd_push_descriptor_set(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                pi.layout,
                0,
                &writes[..bound.len()],
            );
            if !push.is_empty() {
                dev.device.cmd_push_constants(cb, pi.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            dev.device.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
        }
        let all = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        self.memory_barrier(vk::PipelineStageFlags::COMPUTE_SHADER, all, vk::PipelineStageFlags::COMPUTE_SHADER, all);
    }

    /// Copy the whole image, tightly packed (rows of `width * bytes_per_pixel`), into `dst`.
    pub fn copy_image_to_buffer(&mut self, src: &Image, dst: &'a Buffer) {
        let i = &*src.inner;
        let bytes = i.w as usize * i.h as usize * i.fmt.bytes_per_pixel();
        assert!(dst.size() >= bytes, "copy_image_to_buffer: buffer is {} bytes, image needs {bytes}", dst.size());
        self.slot().keep.push(Keep::Image(src.inner.clone()));
        self.slot().keep.push(Keep::Buffer(dst.inner.clone()));
        let region = copy_region(i.w, i.h);
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        self.memory_barrier(compute, vk::AccessFlags::SHADER_WRITE, transfer, vk::AccessFlags::TRANSFER_READ);
        // SAFETY: recording; the image is in GENERAL; the buffer is large enough (asserted).
        unsafe {
            self.dev.device.cmd_copy_image_to_buffer(
                self.cb(),
                i.image,
                vk::ImageLayout::GENERAL,
                dst.inner.buf,
                &[region],
            )
        };
        // Result to the host (read after the fence) and to later device work.
        self.memory_barrier(
            transfer,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::HOST | compute | transfer,
            vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
        );
    }

    /// Fill the whole image from `src`, tightly packed rows.
    pub fn copy_buffer_to_image(&mut self, src: &'a Buffer, dst: &Image) {
        let i = &*dst.inner;
        let bytes = i.w as usize * i.h as usize * i.fmt.bytes_per_pixel();
        assert!(src.size() >= bytes, "copy_buffer_to_image: buffer is {} bytes, image needs {bytes}", src.size());
        self.slot().keep.push(Keep::Image(dst.inner.clone()));
        self.slot().keep.push(Keep::Buffer(src.inner.clone()));
        let region = copy_region(i.w, i.h);
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        // Earlier device writes to the image or buffer, and host writes made before the submit.
        self.memory_barrier(
            compute | transfer,
            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
            transfer,
            vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
        );
        // SAFETY: recording; the image is in GENERAL; the buffer is large enough (asserted).
        unsafe {
            self.dev.device.cmd_copy_buffer_to_image(
                self.cb(),
                src.inner.buf,
                i.image,
                vk::ImageLayout::GENERAL,
                &[region],
            )
        };
        self.memory_barrier(
            transfer,
            vk::AccessFlags::TRANSFER_WRITE,
            compute | transfer,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ,
        );
    }

    /// Record a timestamp after all previous work; `submit_wait` reports it in ms since the first one.
    pub fn timestamp(&mut self, label: &'static str) {
        let (cb, qp, n) = {
            let s = self.slot();
            (s.cb, s.queries, s.labels.len() as u32)
        };
        assert!(n < MAX_TIMESTAMPS, "more than {MAX_TIMESTAMPS} timestamps in one command buffer");
        // SAFETY: recording; the query was reset in `begin`.
        unsafe { self.dev.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, n) };
        self.slot().labels.push(label);
    }

    /// First use of a new image: UNDEFINED -> GENERAL, where it stays.
    pub(crate) fn transition_to_general(&mut self, img: &Image) {
        self.slot().keep.push(Keep::Image(img.inner.clone()));
        self.image_barrier(
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(img.inner.image),
        );
    }

    /// First use of an imported dma-buf image: UNDEFINED -> GENERAL, released to the foreign producer (the VA-API
    /// decoder). Between frames the image is always in this state: GENERAL, owned by `QUEUE_FAMILY_FOREIGN_EXT`.
    pub(crate) fn init_foreign(&mut self, img: &Arc<Imported>) {
        self.slot().keep.push(Keep::Imported(img.clone()));
        // The first use takes the image on this queue family (implicitly); the layout transition happens here,
        // then a plain GENERAL -> GENERAL release, the same as after every frame.
        self.image_barrier(
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(img.image),
        );
        self.release_foreign(img);
    }

    /// Acquire an imported dma-buf image from the foreign producer: invalidates the device caches for it so
    /// shaders read what the decoder wrote. Pair with `release_foreign` after the last read.
    pub(crate) fn acquire_foreign(&mut self, img: &Arc<Imported>) {
        self.slot().keep.push(Keep::Imported(img.clone()));
        self.image_barrier(
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                .dst_queue_family_index(self.dev.qfam)
                .image(img.image),
        );
    }

    /// Release an imported dma-buf image back to the foreign producer after the last shader read, so the next
    /// decode may overwrite it.
    pub(crate) fn release_foreign(&mut self, img: &Arc<Imported>) {
        self.image_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(self.dev.qfam)
                .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                .image(img.image),
        );
    }

    /// Submit, wait on the fence, and return the timestamps: `submit` then `Pending::wait`.
    pub fn submit_wait(self) -> Result<Timestamps> {
        self.submit()?.wait()
    }

    /// Submit without waiting. Later work on the queue runs after this: every dispatch ends with a barrier.
    pub(crate) fn submit(mut self) -> Result<Pending<'a>> {
        let slot = self.slot.take().expect("Cmd used after submit");
        let dev = self.dev.clone();
        // SAFETY: the command buffer is recording; the slot's fence is unsignaled and idle.
        let submitted = unsafe {
            dev.device.cmd_pipeline_barrier(
                slot.cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)],
                &[],
                &[],
            );
            dev.device.end_command_buffer(slot.cb).and_then(|()| {
                let cbs = [slot.cb];
                let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
                let q = dev.queue.lock().unwrap();
                dev.device.queue_submit(*q, &submit, slot.fence)
            })
        };
        if let Err(e) = submitted {
            // Nothing reached the queue.
            recycle(&dev, slot);
            return Err(e.into());
        }
        Ok(Pending { dev, slot: Some(slot), _buffers: PhantomData })
    }
}

/// A submission in flight. Like the `Cmd` it came from, it holds the borrow of every buffer its commands use, so none
/// can be mapped before `wait`; dropped instead, it waits then.
#[must_use = "the submission is only known to be complete after `wait`"]
pub(crate) struct Pending<'a> {
    dev: Arc<Dev>,
    slot: Option<Slot>,
    _buffers: PhantomData<&'a Buffer>,
}

impl Pending<'_> {
    /// Wait on the fence and return the timestamps. Device writes are visible to the host when this returns. If the
    /// GPU does not finish within 10 s, the submission and every resource it uses are kept alive for good and the
    /// `Gpu` is poisoned: later `begin` calls fail and host mappings panic.
    pub(crate) fn wait(mut self) -> Result<Timestamps> {
        let slot = self.slot.take().expect("a Pending holds its slot until it is waited for");
        finish(&self.dev, slot)
    }
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            let _ = finish(&self.dev, slot);
        }
    }
}

/// Waits for the submission of `slot`, reads its timestamps and recycles it (see `Pending::wait`).
fn finish(dev: &Arc<Dev>, slot: Slot) -> Result<Timestamps> {
    // SAFETY: the fence belongs to this submission.
    match unsafe { dev.device.wait_for_fences(&[slot.fence], true, SUBMIT_TIMEOUT.as_nanos() as u64) } {
        Ok(()) => {}
        Err(e) => {
            // The GPU may still run this work: keep it and its resources, and refuse all later work.
            dev.poisoned.store(true, Ordering::Release);
            dev.pending.lock().unwrap().push(slot);
            if e == vk::Result::TIMEOUT {
                bail!("GPU submission did not finish in {SUBMIT_TIMEOUT:?}; the GPU is now unusable");
            }
            bail!("waiting for a GPU submission failed ({e}); the GPU is now unusable");
        }
    }
    let mut out = Timestamps { n: 0, t: [("", 0.0); MAX_TIMESTAMPS as usize] };
    let n = slot.labels.len();
    // SAFETY: the fence is signaled, so it can be reset; n queries were written by this submission.
    let read = unsafe {
        dev.device.reset_fences(&[slot.fence]).and_then(|()| {
            let mut raw = [0u64; MAX_TIMESTAMPS as usize];
            if n > 0 {
                dev.device.get_query_pool_results(
                    slot.queries,
                    0,
                    &mut raw[..n],
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
            }
            Ok(raw)
        })
    };
    let result = read.map(|raw| {
        let t0 = raw[0] & dev.timestamp_mask;
        for ((dst, label), t) in out.t.iter_mut().zip(&slot.labels).zip(&raw[..n]) {
            let ticks = (t & dev.timestamp_mask).wrapping_sub(t0) & dev.timestamp_mask;
            *dst = (*label, (ticks as f64 * dev.timestamp_period_ns / 1e6) as f32);
        }
        out.n = n;
        out
    });
    recycle(dev, slot);
    Ok(result?)
}

impl Drop for Cmd<'_> {
    fn drop(&mut self) {
        // Dropped without submitting: close the recording and recycle the slot (`begin` resets it).
        if let Some(slot) = self.slot.take() {
            // SAFETY: the command buffer is recording and was never submitted.
            let _ = unsafe { self.dev.device.end_command_buffer(slot.cb) };
            recycle(&self.dev, slot);
        }
    }
}

fn copy_region(w: u32, h: u32) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1),
        )
        .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })
}

pub(crate) fn check_same_size(a: &Image, w: u32, h: u32) -> Result<()> {
    ensure!(a.width() == w && a.height() == h, "image is {}x{}, expected {w}x{h}", a.width(), a.height());
    Ok(())
}
