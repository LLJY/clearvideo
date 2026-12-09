//! MJPEG decode on the VCN engine through VA-API, imported into Vulkan without a copy.
//!
//! The VA surface (YUYV 4:2:2) is exported once as a dma-buf and imported once as a Vulkan image; every frame is
//! decoded into the same surface, so per frame only `vaSyncSurface` and one conversion dispatch remain.
//!
//! Synchronization: `vaSyncSurface` (CPU wait for the decode job) before the Vulkan submit. Between frames the
//! imported image is owned by `VK_QUEUE_FAMILY_FOREIGN_EXT` (released there once at startup); each conversion
//! acquires it (invalidating the shader caches for what the decoder wrote) and releases it back after the
//! shader's last read, before the next decode overwrites the surface. The conversion is submitted without a CPU wait:
//! the consumer's work follows it on the queue, and the next decode waits for it before VA rewrites the surface.

use crate::cmd::{Bound, Keep, Pending};
use crate::gpu::{Dev, Gpu};
use crate::jpeg::{self, Jpeg};
use crate::resources::{Bind, Fmt, Image, Pipeline, push_u32, spirv_words};
use crate::shaders;
use crate::va::*;
use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use std::ffi::{CStr, c_int, c_void};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::sync::Arc;
use std::time::Instant;

/// What the VA driver exported and how Vulkan imported it (the A3 decode gate record).
#[derive(Clone, Debug)]
pub struct ExportInfo {
    pub va_fourcc: u32,
    pub drm_format: u32,
    pub modifier: u64,
    pub surface_w: u32,
    pub surface_h: u32,
    pub num_objects: u32,
    pub object_size: u32,
    pub num_layers: u32,
    pub planes: u32,
    pub offset: u32,
    pub pitch: u32,
    /// How the Vulkan image views the buffer.
    pub import: &'static str,
}

fn fourcc(v: u32) -> String {
    v.to_le_bytes().iter().map(|&b| if b.is_ascii_graphic() { b as char } else { '?' }).collect()
}

impl fmt::Display for ExportInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "VA fourcc {} drm format {} modifier {:#x} surface {}x{} objects {} (size {}) layers {} planes {} offset {} pitch {}; Vulkan import: {}",
            fourcc(self.va_fourcc),
            fourcc(self.drm_format),
            self.modifier,
            self.surface_w,
            self.surface_h,
            self.num_objects,
            self.object_size,
            self.num_layers,
            self.planes,
            self.offset,
            self.pitch,
            self.import
        )
    }
}

/// Per-frame costs of the last `decode`.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeTimings {
    /// CPU time to build the VA buffers and submit the job (vaCreateBuffer .. vaEndPicture).
    pub submit_ms: f32,
    /// Wall time of `vaSyncSurface`: the VCN decode job still running after the submit.
    pub sync_ms: f32,
    /// The conversion dispatch on the compute queue (GPU timestamps).
    pub convert_ms: f32,
}

const DRM_FORMAT_MOD_LINEAR: u64 = 0;
const DRM_FORMAT_YUYV: u32 = u32::from_le_bytes(*b"YUYV");

fn va_check(status: VAStatus, what: &str) -> Result<()> {
    if status == VA_STATUS_SUCCESS {
        return Ok(());
    }
    // SAFETY: vaErrorStr returns a static NUL-terminated string.
    let msg = unsafe { CStr::from_ptr(vaErrorStr(status)) }.to_string_lossy();
    bail!("{what}: {msg} (VA status {status})")
}

/// The VA parameter structures of one picture, allocated once and refilled per frame.
struct Params {
    pic: VAPictureParameterBufferJPEGBaseline,
    iq: VAIQMatrixBufferJPEGBaseline,
    huff: VAHuffmanTableBufferJPEGBaseline,
    slice: VASliceParameterBufferJPEGBaseline,
}

const NO_HUFFMAN_TABLE: VAHuffmanTable = VAHuffmanTable {
    num_dc_codes: [0; 16],
    dc_values: [0; 12],
    num_ac_codes: [0; 16],
    ac_values: [0; 162],
    pad: [0; 2],
};

impl Params {
    fn new() -> Box<Params> {
        // SAFETY: plain integer structs, for which all-zero is valid.
        Box::new(unsafe { std::mem::zeroed() })
    }

    /// Fill from a parsed frame (`jpeg::parse` checked that every selected table exists). DC and AC tables are
    /// taken independently, so a frame may define e.g. only DC table 0 and AC table 1.
    fn fill(&mut self, j: &Jpeg) {
        let pic = &mut self.pic;
        pic.picture_width = j.width;
        pic.picture_height = j.height;
        for (dst, c) in pic.components.iter_mut().zip(&j.components) {
            *dst = JpegComponent {
                component_id: c.id,
                h_sampling_factor: c.h,
                v_sampling_factor: c.v,
                quantiser_table_selector: c.tq,
            };
        }
        pic.num_components = j.components.len() as u8;
        pic.crop_rectangle = VARectangle { x: 0, y: 0, width: j.width, height: j.height };

        for (t, q) in j.quant.iter().enumerate() {
            self.iq.load_quantiser_table[t] = q.is_some() as u8;
            self.iq.quantiser_table[t] = q.unwrap_or([0; 64]);
        }

        // Mesa rebuilds a DHT with both halves of every loaded slot, and the VCN JPEG firmware hangs on an empty
        // table. So both slots are always loaded, and a half the frame does not define gets the other slot's
        // table of that class: the scan never selects it (parse checked), so its content does not matter.
        let huff = &mut self.huff;
        for t in 0..2 {
            let h = &mut huff.huffman_table[t];
            *h = NO_HUFFMAN_TABLE;
            let (dc, ac) = (j.dc[t].or(j.dc[1 - t]), j.ac[t].or(j.ac[1 - t]));
            if let (Some(dc), Some(ac)) = (dc, ac) {
                h.num_dc_codes = dc.counts;
                h.dc_values.copy_from_slice(&dc.values[..12]);
                h.num_ac_codes = ac.counts;
                h.ac_values = ac.values;
            }
            huff.load_huffman_table[t] = (dc.is_some() && ac.is_some()) as u8;
        }

        let slice = &mut self.slice;
        slice.slice_data_size = j.data.len() as u32;
        slice.slice_data_flag = VA_SLICE_DATA_FLAG_ALL;
        for (dst, s) in slice.components.iter_mut().zip(&j.scan) {
            *dst = ScanComponent { component_selector: s.id, dc_table_selector: s.td, ac_table_selector: s.ta };
        }
        slice.num_components = j.scan.len() as u8;
        slice.restart_interval = j.restart_interval;
        let (mx, my) = j.mcu_grid();
        slice.num_mcus = mx * my;
    }
}

/// The VA buffers of one picture, destroyed on drop whether the picture decoded or failed: libva never frees
/// them itself (see `vaDestroyBuffer` in va.h).
struct PictureBuffers {
    dpy: VADisplay,
    ids: [VABufferID; 5],
}

impl Drop for PictureBuffers {
    fn drop(&mut self) {
        for &id in &self.ids {
            if id != VA_INVALID_ID {
                // SAFETY: created by vaCreateBuffer on this display and destroyed once.
                unsafe { vaDestroyBuffer(self.dpy, id) };
            }
        }
    }
}

struct Va {
    dpy: VADisplay,
    _drm: File,
    config: VAConfigID,
    surface: VASurfaceID,
    context: VAContextID,
    params: Box<Params>,
    /// Pictures submitted to VA.
    #[cfg(test)]
    submitted: u32,
}

// SAFETY: the VA display is only used through `&mut Decoder`.
unsafe impl Send for Va {}

impl Va {
    fn new(render_minor: u32, w: u32, h: u32) -> Result<Va> {
        let path = format!("/dev/dri/renderD{render_minor}");
        let drm = OpenOptions::new().read(true).write(true).open(&path).with_context(|| format!("opening {path}"))?;
        // SAFETY: valid DRM fd, kept open in the struct.
        let dpy = unsafe { vaGetDisplayDRM(drm.as_raw_fd()) };
        ensure!(!dpy.is_null(), "vaGetDisplayDRM failed for {path}");
        let (mut major, mut minor) = (0, 0);
        // SAFETY: valid display.
        va_check(unsafe { vaInitialize(dpy, &mut major, &mut minor) }, "vaInitialize")?;
        let mut va = Va {
            dpy,
            _drm: drm,
            config: VA_INVALID_ID,
            surface: VA_INVALID_ID,
            context: VA_INVALID_ID,
            params: Params::new(),
            #[cfg(test)]
            submitted: 0,
        };
        // On failure `Drop` releases what `setup` created and terminates the display, once.
        va.setup(w, h)?;
        Ok(va)
    }

    fn setup(&mut self, w: u32, h: u32) -> Result<()> {
        let mut attr = VAConfigAttrib { type_: VAConfigAttribRTFormat, value: 0 };
        // SAFETY: valid display and attribute array of 1.
        va_check(
            unsafe { vaGetConfigAttributes(self.dpy, VAProfileJPEGBaseline, VAEntrypointVLD, &mut attr, 1) },
            "vaGetConfigAttributes(JPEGBaseline)",
        )?;
        ensure!(
            attr.value & VA_RT_FORMAT_YUV422 != 0,
            "the VA driver does not decode JPEG to 4:2:2 (RT formats {:#x})",
            attr.value
        );
        attr.value = VA_RT_FORMAT_YUV422;
        // SAFETY: as above.
        va_check(
            unsafe { vaCreateConfig(self.dpy, VAProfileJPEGBaseline, VAEntrypointVLD, &mut attr, 1, &mut self.config) },
            "vaCreateConfig",
        )?;
        let mut sattr = VASurfaceAttrib {
            type_: VASurfaceAttribPixelFormat,
            flags: VA_SURFACE_ATTRIB_SETTABLE,
            value: VAGenericValue { type_: VAGenericValueTypeInteger, value: VA_FOURCC_YUY2 as usize },
        };
        // SAFETY: valid display; one attribute.
        va_check(
            unsafe { vaCreateSurfaces(self.dpy, VA_RT_FORMAT_YUV422, w, h, &mut self.surface, 1, &mut sattr, 1) },
            "vaCreateSurfaces(YUV422/YUY2)",
        )?;
        // SAFETY: valid config and surface.
        va_check(
            unsafe {
                vaCreateContext(
                    self.dpy,
                    self.config,
                    w as c_int,
                    h as c_int,
                    VA_PROGRESSIVE,
                    &mut self.surface,
                    1,
                    &mut self.context,
                )
            },
            "vaCreateContext",
        )
    }

    /// Export the surface as dma-buf objects. The fds come back owned: each closes on drop unless its ownership
    /// moves elsewhere (a successful Vulkan import).
    fn export(&self) -> Result<(VADRMPRIMESurfaceDescriptor, [Option<OwnedFd>; 4])> {
        let mut d = VADRMPRIMESurfaceDescriptor::default();
        // SAFETY: `d` is the PRIME_2 descriptor the call fills.
        va_check(
            unsafe {
                vaExportSurfaceHandle(
                    self.dpy,
                    self.surface,
                    VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
                    VA_EXPORT_SURFACE_READ_ONLY | VA_EXPORT_SURFACE_COMPOSED_LAYERS,
                    &mut d as *mut _ as *mut c_void,
                )
            },
            "vaExportSurfaceHandle",
        )?;
        let n = (d.num_objects as usize).min(d.objects.len());
        // SAFETY: the export returned these fds and nothing else owns them.
        let fds = std::array::from_fn(|k| (k < n).then(|| unsafe { OwnedFd::from_raw_fd(d.objects[k].fd) }));
        Ok((d, fds))
    }

    /// Submit one frame for decoding and wait for it; returns (submit ms, sync ms).
    fn decode(&mut self, j: &Jpeg) -> Result<(f32, f32)> {
        #[cfg(test)]
        {
            self.submitted += 1;
        }
        let t0 = Instant::now();
        self.params.fill(j);
        let p = &mut *self.params;
        let parts: [(c_int, usize, *mut c_void); 5] = [
            (VAPictureParameterBufferType, size_of_val(&p.pic), &mut p.pic as *mut _ as *mut c_void),
            (VAIQMatrixBufferType, size_of_val(&p.iq), &mut p.iq as *mut _ as *mut c_void),
            (VAHuffmanTableBufferType, size_of_val(&p.huff), &mut p.huff as *mut _ as *mut c_void),
            (VASliceParameterBufferType, size_of_val(&p.slice), &mut p.slice as *mut _ as *mut c_void),
            (VASliceDataBufferType, j.data.len(), j.data.as_ptr() as *mut c_void),
        ];
        let mut bufs = PictureBuffers { dpy: self.dpy, ids: [VA_INVALID_ID; 5] };
        for (dst, &(ty, size, data)) in bufs.ids.iter_mut().zip(&parts) {
            let mut id = VA_INVALID_ID;
            // SAFETY: `data` points to `size` readable bytes during the call; libva copies them.
            va_check(
                unsafe { vaCreateBuffer(self.dpy, self.context, ty, size as u32, 1, data, &mut id) },
                "vaCreateBuffer",
            )?;
            *dst = id;
        }
        // SAFETY: valid display, context, surface and buffer ids. A begun picture is always ended; `bufs` is
        // destroyed after the sync.
        unsafe {
            va_check(vaBeginPicture(self.dpy, self.context, self.surface), "vaBeginPicture")?;
            let n = bufs.ids.len() as c_int;
            let rendered =
                va_check(vaRenderPicture(self.dpy, self.context, bufs.ids.as_mut_ptr(), n), "vaRenderPicture");
            let ended = va_check(vaEndPicture(self.dpy, self.context), "vaEndPicture");
            rendered.and(ended)?;
            let submitted = Instant::now();
            va_check(vaSyncSurface(self.dpy, self.surface), "vaSyncSurface")?;
            Ok(((submitted - t0).as_secs_f32() * 1e3, submitted.elapsed().as_secs_f32() * 1e3))
        }
    }
}

impl Drop for Va {
    fn drop(&mut self) {
        // SAFETY: each id is destroyed once, only if it was created; the display is terminated last, once.
        unsafe {
            if self.context != VA_INVALID_ID {
                vaDestroyContext(self.dpy, self.context);
            }
            if self.surface != VA_INVALID_ID {
                vaDestroySurfaces(self.dpy, &mut self.surface, 1);
            }
            if self.config != VA_INVALID_ID {
                vaDestroyConfig(self.dpy, self.config);
            }
            vaTerminate(self.dpy);
        }
    }
}

/// The VA surface as a Vulkan image (RGBA8, width/2 texels: one texel = one YUYV pixel pair).
pub(crate) struct Imported {
    dev: Arc<Dev>,
    pub image: vk::Image,
    pub view: vk::ImageView,
    mem: vk::DeviceMemory,
}

impl Drop for Imported {
    fn drop(&mut self) {
        // SAFETY: no submission uses the image any more (`Keep` holds it until completion); the Arc keeps the
        // device alive.
        unsafe {
            self.dev.device.destroy_image_view(self.view, None);
            self.dev.device.destroy_image(self.image, None);
            self.dev.device.free_memory(self.mem, None);
        }
    }
}

/// Import the exported surface. Ownership of the selected object's fd moves to Vulkan at the successful
/// `vkAllocateMemory` (its slot in `fds` becomes `None`); every other fd stays with the caller.
fn import_surface(
    dev: &Arc<Dev>,
    d: &VADRMPRIMESurfaceDescriptor,
    fds: &mut [Option<OwnedFd>; 4],
    w: u32,
    h: u32,
) -> Result<(Imported, ExportInfo)> {
    ensure!(
        d.num_layers == 1 && d.layers[0].num_planes == 1,
        "unexpected export: {} layers, {} planes",
        d.num_layers,
        d.layers[0].num_planes
    );
    let layer = d.layers[0];
    let oi = layer.object_index[0] as usize;
    let fd = fds.get(oi).and_then(Option::as_ref).map(AsRawFd::as_raw_fd);
    let fd = fd.with_context(|| format!("export names object {oi} of {}", d.num_objects))?;
    let obj = d.objects[oi];
    ensure!(
        layer.drm_format == DRM_FORMAT_YUYV,
        "unexpected exported DRM format {} (wanted YUYV)",
        fourcc(layer.drm_format)
    );
    ensure!(
        obj.drm_format_modifier == DRM_FORMAT_MOD_LINEAR,
        "exported modifier {:#x} is not linear; a YUYV surface is only sampled here as RGBA8 pairs, which needs linear",
        obj.drm_format_modifier
    );
    let info = ExportInfo {
        va_fourcc: d.fourcc,
        drm_format: layer.drm_format,
        modifier: obj.drm_format_modifier,
        surface_w: d.width,
        surface_h: d.height,
        num_objects: d.num_objects,
        object_size: obj.size,
        num_layers: d.num_layers,
        planes: layer.num_planes,
        offset: layer.offset[0],
        pitch: layer.pitch[0],
        import: "R8G8B8A8_UNORM, width/2, DRM_FORMAT_MODIFIER_EXT explicit layout, dma-buf",
    };

    let fmt = vk::Format::R8G8B8A8_UNORM;
    let usage = vk::ImageUsageFlags::SAMPLED;
    let handle = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;

    // Does the driver accept this modifier for dma-buf import?
    let mut ext_q = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle);
    let mut mod_q = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
        .drm_format_modifier(obj.drm_format_modifier)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let q = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(fmt)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
        .usage(usage)
        .push_next(&mut ext_q)
        .push_next(&mut mod_q);
    let mut ext_p = vk::ExternalImageFormatProperties::default();
    let mut props = vk::ImageFormatProperties2::default().push_next(&mut ext_p);
    // SAFETY: valid physical device and query structs.
    unsafe { dev.instance.get_physical_device_image_format_properties2(dev.phys, &q, &mut props) }
        .context("Vulkan rejects the exported modifier for R8G8B8A8_UNORM images")?;
    ensure!(
        ext_p.external_memory_properties.external_memory_features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE),
        "Vulkan cannot import dma-buf R8G8B8A8_UNORM images with modifier {:#x}",
        obj.drm_format_modifier
    );

    let layouts = [vk::SubresourceLayout {
        offset: layer.offset[0] as u64,
        size: 0,
        row_pitch: layer.pitch[0] as u64,
        array_pitch: 0,
        depth_pitch: 0,
    }];
    let mut ext_ci = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle);
    let mut mod_ci = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
        .drm_format_modifier(obj.drm_format_modifier)
        .plane_layouts(&layouts);
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(fmt)
        .extent(vk::Extent3D { width: w / 2, height: h, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut ext_ci)
        .push_next(&mut mod_ci);

    let fd_ext = ash::khr::external_memory_fd::Device::new(&dev.instance, &dev.device);
    // SAFETY: valid device; failure paths destroy what was created; `fd` is open until its ownership moves.
    unsafe {
        let image = dev.device.create_image(&ci, None).context("vkCreateImage with the exported layout")?;
        let imported = (|| -> Result<(vk::DeviceMemory, vk::ImageView)> {
            let req = dev.device.get_image_memory_requirements(image);
            let mut fdp = vk::MemoryFdPropertiesKHR::default();
            fd_ext.get_memory_fd_properties(handle, fd, &mut fdp).context("vkGetMemoryFdPropertiesKHR")?;
            let ty = dev
                .find_memory_type(
                    req.memory_type_bits & fdp.memory_type_bits,
                    vk::MemoryPropertyFlags::empty(),
                    vk::MemoryPropertyFlags::empty(),
                )
                .context("no memory type fits both the image and the dma-buf")?;
            ensure!(
                req.size <= obj.size as u64,
                "the image needs {} bytes but the exported buffer has {}",
                req.size,
                obj.size
            );
            let mut import = vk::ImportMemoryFdInfoKHR::default().handle_type(handle).fd(fd);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let mem = dev
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty)
                        .push_next(&mut import)
                        .push_next(&mut dedicated),
                    None,
                )
                .context("importing the dma-buf as device memory")?;
            // The import succeeded: the fd is Vulkan's now, released with `mem`.
            let _ = fds[oi].take().map(IntoRawFd::into_raw_fd);
            let view = dev.device.bind_image_memory(image, mem, 0).and_then(|_| {
                dev.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(fmt)
                        .subresource_range(crate::resources::color_range()),
                    None,
                )
            });
            match view {
                Ok(v) => Ok((mem, v)),
                Err(e) => {
                    dev.device.free_memory(mem, None);
                    Err(e.into())
                }
            }
        })();
        match imported {
            Ok((mem, view)) => Ok((Imported { dev: dev.clone(), image, view, mem }, info)),
            Err(e) => {
                dev.device.destroy_image(image, None);
                Err(e)
            }
        }
    }
}

/// MJPEG -> Rgba16f. Decodes on the VCN engine with VA-API (`VAProfileJPEGBaseline`, 4:2:2) into a surface shared
/// with Vulkan, then converts to the working image with full-range BT.601.
pub struct Decoder {
    /// The last conversion, until `finish` (or the next `decode`) collects it. First, so that a drop waits for it
    /// before anything it reads goes.
    convert: Option<Pending<'static>>,
    out: Image,
    pipe: Pipeline,
    imported: Arc<Imported>,
    va: Va,
    w: u32,
    h: u32,
    info: ExportInfo,
    timings: DecodeTimings,
}

impl Decoder {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<Decoder> {
        ensure!(w.is_multiple_of(2), "width must be even");
        let dmabuf = gpu.dev.dmabuf.as_ref().context(
            "the Vulkan device cannot import dma-bufs (VK_EXT_external_memory_dma_buf / image_drm_format_modifier)",
        )?;
        let va = Va::new(dmabuf.render_minor, w, h).context("setting up VA-API MJPEG decode")?;
        // The fds the import does not take close when `fds` drops.
        let (desc, mut fds) = va.export()?;
        let (imported, info) = import_surface(&gpu.dev, &desc, &mut fds, w, h)?;
        drop(fds);
        let imported = Arc::new(imported);
        let pipe = gpu.pipeline(&spirv_words(shaders::YUYV_TO_RGBA), &[Bind::SampledImage, Bind::StorageImage], 8)?;
        let out = gpu.image(w, h, Fmt::Rgba16f)?;
        let mut cmd = gpu.begin()?;
        cmd.init_foreign(&imported);
        cmd.submit_wait()?;
        Ok(Decoder { convert: None, out, pipe, imported, va, w, h, info, timings: DecodeTimings::default() })
    }

    /// What the driver exported and how it was imported.
    pub fn export_info(&self) -> &ExportInfo {
        &self.info
    }

    /// Costs of the last `decode`; `convert_ms` once `finish` collected its conversion.
    pub fn timings(&self) -> DecodeTimings {
        self.timings
    }

    /// Decode one JPEG (baseline, 4:2:2, `w` x `h`). The returned image is overwritten by the next call. Its
    /// conversion is submitted without a wait: work submitted after it on the queue runs after it, and `finish`
    /// collects it.
    pub fn decode(&mut self, gpu: &Gpu, jpeg: &[u8]) -> Result<&Image> {
        let j = jpeg::parse(jpeg)?;
        ensure!(
            (j.width as u32, j.height as u32) == (self.w, self.h),
            "JPEG is {}x{}, the decoder was created for {}x{}",
            j.width,
            j.height,
            self.w,
            self.h
        );
        ensure!(j.is_422(), "only 4:2:2 JPEG (Y 2x1, Cb 1x1, Cr 1x1) is supported, got {:?}", j.components);

        // `begin` refuses a poisoned GPU, and it must do so before VA writes the shared surface: a conversion
        // whose fence wait timed out may still be reading it. The last conversion read it too: it must be done.
        let mut cmd = gpu.begin()?;
        self.finish()?;
        (self.timings.submit_ms, self.timings.sync_ms) = self.va.decode(&j)?;

        cmd.timestamp("start");
        cmd.acquire_foreign(&self.imported);
        cmd.keep(Keep::Image(self.out.inner.clone()));
        cmd.dispatch_bound(
            &self.pipe,
            &[Bound::Sampled(self.imported.view), Bound::Storage(self.out.inner.view)],
            push_u32(&[self.w, self.h]),
            [self.w.div_ceil(16), self.h.div_ceil(16), 1],
        );
        cmd.release_foreign(&self.imported);
        cmd.timestamp("convert");
        self.convert = Some(cmd.submit()?);
        Ok(&self.out)
    }

    /// Waits for the last `decode`'s conversion (at once if work submitted after it has completed) and records its
    /// GPU time in `timings`; returns its image.
    pub fn finish(&mut self) -> Result<&Image> {
        if let Some(convert) = self.convert.take() {
            self.timings.convert_ms = convert.wait()?[1].1;
        }
        Ok(&self.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jpeg::tests::synthetic;

    #[test]
    fn huffman_tables_load_per_class() {
        let mut p = Params::new();
        // `synthetic` gives table (class, id) the single value `class << 4 | id`.
        let values = |p: &Params| p.huff.huffman_table.map(|t| (t.dc_values[0], t.ac_values[0]));
        let full = synthetic(&[(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 0), (1, 1), (1, 1)]);
        p.fill(&jpeg::parse(&full).unwrap());
        assert_eq!(p.huff.load_huffman_table, [1, 1]);
        assert_eq!(values(&p), [(0x00, 0x10), (0x01, 0x11)]);
        // DC table 0 and AC table 1 only: both slots are complete (no empty table reaches the firmware), the
        // selected tables are the frame's own, and nothing of the previous frame lingers.
        let d = synthetic(&[(0, 0), (1, 1)], [(0, 1); 3]);
        p.fill(&jpeg::parse(&d).unwrap());
        assert_eq!(p.huff.load_huffman_table, [1, 1]);
        assert_eq!(values(&p), [(0x00, 0x11), (0x00, 0x11)]);
        let sel: Vec<_> = p.slice.components[..3].iter().map(|s| (s.dc_table_selector, s.ac_table_selector)).collect();
        assert_eq!(sel, [(0, 1); 3]);
    }

    #[test]
    fn poisoned_gpu_leaves_the_surface_alone() {
        let gpu = Gpu::new().unwrap();
        let mut dec = Decoder::new(&gpu, 1920, 1080).unwrap();
        // What a timed-out conversion leaves behind; that conversion may still be reading the VA surface.
        gpu.dev.poisoned.store(true, std::sync::atomic::Ordering::Release);
        let jpeg = synthetic(&[(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 0), (1, 1), (1, 1)]);
        assert!(dec.decode(&gpu, &jpeg).is_err());
        assert_eq!(dec.va.submitted, 0, "VA decoded into the surface of a quarantined conversion");
    }
}
