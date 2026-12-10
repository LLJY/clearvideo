//! Images, buffers and compute pipelines.

use crate::gpu::{Dev, Gpu};
use anyhow::{Context, Result, ensure};
use ash::vk;
use std::sync::Arc;

/// Image formats. In GLSL: `rgba16f`, `rgba32f`, `rg32f`, `r32f`, `r16f`, `r8` (`R8u` is 8-bit unsigned *normalized*, so
/// it is also sampleable with linear filtering and reads as a float in 0..1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmt {
    Rgba16f,
    Rgba32f,
    Rg32f,
    R32f,
    R16f,
    R8u,
}

impl Fmt {
    pub(crate) fn vk(self) -> vk::Format {
        match self {
            Fmt::Rgba16f => vk::Format::R16G16B16A16_SFLOAT,
            Fmt::Rgba32f => vk::Format::R32G32B32A32_SFLOAT,
            Fmt::Rg32f => vk::Format::R32G32_SFLOAT,
            Fmt::R32f => vk::Format::R32_SFLOAT,
            Fmt::R16f => vk::Format::R16_SFLOAT,
            Fmt::R8u => vk::Format::R8_UNORM,
        }
    }

    pub fn bytes_per_pixel(self) -> usize {
        match self {
            Fmt::Rgba32f => 16,
            Fmt::Rgba16f | Fmt::Rg32f => 8,
            Fmt::R32f => 4,
            Fmt::R16f => 2,
            Fmt::R8u => 1,
        }
    }
}

/// Where a buffer lives. `Upload` and `Readback` are host-visible, coherent and persistently mapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mem {
    Device,
    Upload,
    Readback,
}

/// Descriptor kinds, in binding order. `SampledImage` is linearly filtered with clamp-to-edge and normalized
/// coordinates; images stay in `GENERAL` layout, so the same image can be bound either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bind {
    StorageImage,
    SampledImage,
    StorageBuffer,
}

pub enum Res<'a> {
    Image(&'a Image),
    Buffer(&'a Buffer),
}

pub(crate) struct ImageInner {
    pub dev: Arc<Dev>,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub mem: vk::DeviceMemory,
    pub w: u32,
    pub h: u32,
    pub fmt: Fmt,
}

impl Drop for ImageInner {
    fn drop(&mut self) {
        // SAFETY: the `Arc` keeps the device alive; submissions using this image completed (`submit_wait`).
        unsafe {
            self.dev.device.destroy_image_view(self.view, None);
            self.dev.device.destroy_image(self.image, None);
            self.dev.device.free_memory(self.mem, None);
        }
    }
}

/// Device-local 2D image usable as storage and sampled image and as a copy source/destination.
#[derive(Clone)]
pub struct Image {
    pub(crate) inner: Arc<ImageInner>,
}

impl Image {
    pub fn width(&self) -> u32 {
        self.inner.w
    }
    pub fn height(&self) -> u32 {
        self.inner.h
    }
    pub fn format(&self) -> Fmt {
        self.inner.fmt
    }
}

pub(crate) struct BufferInner {
    pub dev: Arc<Dev>,
    pub buf: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub size: usize,
    pub ptr: *mut u8,
}

// SAFETY: `ptr` is a persistent mapping owned by the buffer. The host reaches it only through `&mut Buffer`
// (`mapped`/`mapped_mut`), which cannot coexist with a `Cmd` using the buffer; after a `submit_wait` timeout the
// device is poisoned and both refuse.
unsafe impl Send for BufferInner {}
unsafe impl Sync for BufferInner {}

impl Drop for BufferInner {
    fn drop(&mut self) {
        // SAFETY: as in `ImageInner::drop`; freeing the memory unmaps it.
        unsafe {
            self.dev.device.destroy_buffer(self.buf, None);
            self.dev.device.free_memory(self.mem, None);
        }
    }
}

/// A storage buffer. `Upload`/`Readback` buffers are persistently mapped; the mapping is reachable only through
/// `&mut Buffer`, so it never overlaps a recording or running `Cmd` that uses the buffer.
pub struct Buffer {
    pub(crate) inner: Arc<BufferInner>,
}

impl Buffer {
    pub fn size(&self) -> usize {
        self.inner.size
    }

    /// The mapping of an `Upload`/`Readback` buffer: what the last `submit_wait` left there. Panics on a
    /// `Device` buffer and after a GPU timeout (see `Cmd::submit_wait`).
    pub fn mapped(&mut self) -> &[u8] {
        self.host_ptr("mapped");
        // SAFETY: a live mapping of `size` bytes; `&mut self` excludes every `Cmd` that uses this buffer, and all
        // submitted work completed (the device is not poisoned).
        unsafe { std::slice::from_raw_parts(self.inner.ptr, self.inner.size) }
    }

    /// Writable mapping; host writes are visible to work submitted afterwards. Panics like `mapped`.
    pub fn mapped_mut(&mut self) -> &mut [u8] {
        self.host_ptr("mapped_mut");
        // SAFETY: as in `mapped`.
        unsafe { std::slice::from_raw_parts_mut(self.inner.ptr, self.inner.size) }
    }

    fn host_ptr(&self, what: &str) {
        assert!(!self.inner.ptr.is_null(), "Buffer::{what} on a Mem::Device buffer");
        assert!(!self.inner.dev.is_poisoned(), "Buffer::{what} after a GPU submission timed out");
    }
}

pub(crate) struct PipelineInner {
    pub dev: Arc<Dev>,
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub set_layout: vk::DescriptorSetLayout,
    pub binds: Vec<Bind>,
    pub push_bytes: u32,
}

impl Drop for PipelineInner {
    fn drop(&mut self) {
        // SAFETY: as in `ImageInner::drop`.
        unsafe {
            self.dev.device.destroy_pipeline(self.pipeline, None);
            self.dev.device.destroy_pipeline_layout(self.layout, None);
            self.dev.device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// Compute pipeline: entry point `main`, one push-descriptor set (binding `i` is `binds[i]`) and a push constant
/// block of `push_bytes`.
#[derive(Clone)]
pub struct Pipeline {
    pub(crate) inner: Arc<PipelineInner>,
}

impl Gpu {
    pub fn image(&self, w: u32, h: u32, f: Fmt) -> Result<Image> {
        ensure!(w > 0 && h > 0, "empty image {w}x{h}");
        let dev = &self.dev;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(f.vk())
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid device and create infos; on failure the already created objects are destroyed.
        let inner = unsafe {
            let image = dev.device.create_image(&info, None)?;
            let req = dev.device.get_image_memory_requirements(image);
            let mem = match dev.allocate(req, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty()) {
                Ok(m) => m,
                Err(e) => {
                    dev.device.destroy_image(image, None);
                    return Err(e);
                }
            };
            let view = dev.device.bind_image_memory(image, mem, 0).and_then(|_| {
                dev.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(f.vk())
                        .subresource_range(color_range()),
                    None,
                )
            });
            match view {
                Ok(view) => ImageInner { dev: dev.clone(), image, view, mem, w, h, fmt: f },
                Err(e) => {
                    dev.device.destroy_image(image, None);
                    dev.device.free_memory(mem, None);
                    return Err(e.into());
                }
            }
        };
        let img = Image { inner: Arc::new(inner) };
        // All images live in GENERAL for their whole life: no per-use layout transitions anywhere.
        let mut cmd = self.begin()?;
        cmd.transition_to_general(&img);
        cmd.submit_wait()?;
        Ok(img)
    }

    pub fn buffer(&self, bytes: usize, m: Mem) -> Result<Buffer> {
        ensure!(bytes > 0, "empty buffer");
        let dev = &self.dev;
        let info = vk::BufferCreateInfo::default()
            .size(bytes as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let (required, preferred) = match m {
            Mem::Device => (vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty()),
            Mem::Upload => (
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::empty(),
            ),
            Mem::Readback => (
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::HOST_CACHED,
            ),
        };
        // SAFETY: valid device and infos; failure paths destroy what was created.
        unsafe {
            let buf = dev.device.create_buffer(&info, None)?;
            let req = dev.device.get_buffer_memory_requirements(buf);
            let mem = match dev.allocate(req, required, preferred) {
                Ok(m) => m,
                Err(e) => {
                    dev.device.destroy_buffer(buf, None);
                    return Err(e);
                }
            };
            let bound = dev.device.bind_buffer_memory(buf, mem, 0).and_then(|_| {
                if m == Mem::Device {
                    Ok(std::ptr::null_mut())
                } else {
                    dev.device.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                }
            });
            match bound {
                Ok(ptr) => Ok(Buffer {
                    inner: Arc::new(BufferInner { dev: dev.clone(), buf, mem, size: bytes, ptr: ptr as *mut u8 }),
                }),
                Err(e) => {
                    dev.device.destroy_buffer(buf, None);
                    dev.device.free_memory(mem, None);
                    Err(e.into())
                }
            }
        }
    }

    /// `spirv` is the compiled shader (see `spirv_words`); its entry point is `main`.
    pub fn pipeline(&self, spirv: &[u32], binds: &[Bind], push_bytes: u32) -> Result<Pipeline> {
        let dev = &self.dev;
        let bindings: Vec<_> = binds
            .iter()
            .enumerate()
            .map(|(i, b)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(match b {
                        Bind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
                        Bind::SampledImage => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                        Bind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
                    })
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(push_bytes)];
        // SAFETY: valid device; objects created in order and destroyed on failure.
        unsafe {
            let set_layout = dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&bindings),
                None,
            )?;
            let layouts = [set_layout];
            let mut layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            if push_bytes > 0 {
                layout_info = layout_info.push_constant_ranges(&ranges);
            }
            let layout = match dev.device.create_pipeline_layout(&layout_info, None) {
                Ok(l) => l,
                Err(e) => {
                    dev.device.destroy_descriptor_set_layout(set_layout, None);
                    return Err(e.into());
                }
            };
            let result = (|| -> Result<vk::Pipeline> {
                let module = dev
                    .device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None)
                    .context("vkCreateShaderModule")?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let created = dev.device.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
                    None,
                );
                dev.device.destroy_shader_module(module, None);
                created.map(|p| p[0]).map_err(|(_, e)| anyhow::Error::new(e).context("vkCreateComputePipelines"))
            })();
            match result {
                Ok(pipeline) => Ok(Pipeline {
                    inner: Arc::new(PipelineInner {
                        dev: dev.clone(),
                        pipeline,
                        layout,
                        set_layout,
                        binds: binds.to_vec(),
                        push_bytes,
                    }),
                }),
                Err(e) => {
                    dev.device.destroy_pipeline_layout(layout, None);
                    dev.device.destroy_descriptor_set_layout(set_layout, None);
                    Err(e)
                }
            }
        }
    }
}

pub(crate) fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)
}

/// SPIR-V bytes (as generated by build.rs) to the words `Gpu::pipeline` takes.
pub fn spirv_words(bytes: &[u8]) -> Vec<u32> {
    let (words, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty(), "SPIR-V length is not a multiple of 4");
    words.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

/// Push constants from `u32` words (floats via `f32::to_bits`), in declaration order.
pub fn push_u32(words: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding and u8 has alignment 1.
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, std::mem::size_of_val(words)) }
}
