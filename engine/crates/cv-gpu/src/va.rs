//! The slice of libva (and libva-drm) the MJPEG decoder uses, with the exact C layouts.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void};

pub type VADisplay = *mut c_void;
pub type VAStatus = c_int;
pub type VAConfigID = c_uint;
pub type VAContextID = c_uint;
pub type VASurfaceID = c_uint;
pub type VABufferID = c_uint;

pub const VA_STATUS_SUCCESS: VAStatus = 0;
pub const VA_INVALID_ID: c_uint = 0xffff_ffff;

pub const VAProfileJPEGBaseline: c_int = 12;
pub const VAEntrypointVLD: c_int = 1;
pub const VAConfigAttribRTFormat: c_int = 0;
pub const VA_RT_FORMAT_YUV422: c_uint = 0x2;
pub const VA_PROGRESSIVE: c_int = 1;

pub const VAPictureParameterBufferType: c_int = 0;
pub const VAIQMatrixBufferType: c_int = 1;
pub const VASliceParameterBufferType: c_int = 4;
pub const VASliceDataBufferType: c_int = 5;
pub const VAHuffmanTableBufferType: c_int = 12;

pub const VA_SLICE_DATA_FLAG_ALL: u32 = 0;

pub const VASurfaceAttribPixelFormat: c_int = 1;
pub const VA_SURFACE_ATTRIB_SETTABLE: u32 = 2;
pub const VAGenericValueTypeInteger: c_int = 1;

pub const VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2: u32 = 0x4000_0000;
pub const VA_EXPORT_SURFACE_READ_ONLY: u32 = 1;
pub const VA_EXPORT_SURFACE_COMPOSED_LAYERS: u32 = 8;

pub const VA_FOURCC_YUY2: u32 = u32::from_le_bytes(*b"YUY2");

#[repr(C)]
pub struct VAConfigAttrib {
    pub type_: c_int,
    pub value: c_uint,
}

#[repr(C)]
pub struct VAGenericValue {
    pub type_: c_int,
    pub value: usize,
}

#[repr(C)]
pub struct VASurfaceAttrib {
    pub type_: c_int,
    pub flags: u32,
    pub value: VAGenericValue,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VARectangle {
    pub x: i16,
    pub y: i16,
    pub width: u16,
    pub height: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct JpegComponent {
    pub component_id: u8,
    pub h_sampling_factor: u8,
    pub v_sampling_factor: u8,
    pub quantiser_table_selector: u8,
}

#[repr(C)]
pub struct VAPictureParameterBufferJPEGBaseline {
    pub picture_width: u16,
    pub picture_height: u16,
    pub components: [JpegComponent; 255],
    pub num_components: u8,
    pub color_space: u8,
    pub rotation: u32,
    pub crop_rectangle: VARectangle,
    pub va_reserved: [u32; 5],
}

#[repr(C)]
pub struct VAIQMatrixBufferJPEGBaseline {
    pub load_quantiser_table: [u8; 4],
    pub quantiser_table: [[u8; 64]; 4],
    pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAHuffmanTable {
    pub num_dc_codes: [u8; 16],
    pub dc_values: [u8; 12],
    pub num_ac_codes: [u8; 16],
    pub ac_values: [u8; 162],
    pub pad: [u8; 2],
}

#[repr(C)]
pub struct VAHuffmanTableBufferJPEGBaseline {
    pub load_huffman_table: [u8; 2],
    pub huffman_table: [VAHuffmanTable; 2],
    pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ScanComponent {
    pub component_selector: u8,
    pub dc_table_selector: u8,
    pub ac_table_selector: u8,
}

#[repr(C)]
pub struct VASliceParameterBufferJPEGBaseline {
    pub slice_data_size: u32,
    pub slice_data_offset: u32,
    pub slice_data_flag: u32,
    pub slice_horizontal_position: u32,
    pub slice_vertical_position: u32,
    pub components: [ScanComponent; 4],
    pub num_components: u8,
    pub restart_interval: u16,
    pub num_mcus: u32,
    pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmObject {
    pub fd: c_int,
    pub size: u32,
    pub drm_format_modifier: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmLayer {
    pub drm_format: u32,
    pub num_planes: u32,
    pub object_index: [u32; 4],
    pub offset: [u32; 4],
    pub pitch: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VADRMPRIMESurfaceDescriptor {
    pub fourcc: u32,
    pub width: u32,
    pub height: u32,
    pub num_objects: u32,
    pub objects: [DrmObject; 4],
    pub num_layers: u32,
    pub layers: [DrmLayer; 4],
}

const _: () = {
    use std::mem::size_of;
    assert!(size_of::<VAPictureParameterBufferJPEGBaseline>() == 1060);
    assert!(size_of::<VAIQMatrixBufferJPEGBaseline>() == 276);
    assert!(size_of::<VAHuffmanTableBufferJPEGBaseline>() == 436);
    assert!(size_of::<VASliceParameterBufferJPEGBaseline>() == 56);
    assert!(size_of::<VASurfaceAttrib>() == 24);
    assert!(size_of::<VADRMPRIMESurfaceDescriptor>() == 312);
};

#[link(name = "va")]
unsafe extern "C" {
    pub fn vaInitialize(dpy: VADisplay, major: *mut c_int, minor: *mut c_int) -> VAStatus;
    pub fn vaTerminate(dpy: VADisplay) -> VAStatus;
    pub fn vaErrorStr(status: VAStatus) -> *const c_char;
    pub fn vaGetConfigAttributes(
        dpy: VADisplay,
        profile: c_int,
        entrypoint: c_int,
        attribs: *mut VAConfigAttrib,
        n: c_int,
    ) -> VAStatus;
    pub fn vaCreateConfig(
        dpy: VADisplay,
        profile: c_int,
        entrypoint: c_int,
        attribs: *mut VAConfigAttrib,
        n: c_int,
        config: *mut VAConfigID,
    ) -> VAStatus;
    pub fn vaDestroyConfig(dpy: VADisplay, config: VAConfigID) -> VAStatus;
    pub fn vaCreateSurfaces(
        dpy: VADisplay,
        rt_format: c_uint,
        w: c_uint,
        h: c_uint,
        surfaces: *mut VASurfaceID,
        n: c_uint,
        attribs: *mut VASurfaceAttrib,
        num_attribs: c_uint,
    ) -> VAStatus;
    pub fn vaDestroySurfaces(dpy: VADisplay, surfaces: *mut VASurfaceID, n: c_int) -> VAStatus;
    pub fn vaCreateContext(
        dpy: VADisplay,
        config: VAConfigID,
        w: c_int,
        h: c_int,
        flag: c_int,
        targets: *mut VASurfaceID,
        n: c_int,
        context: *mut VAContextID,
    ) -> VAStatus;
    pub fn vaDestroyContext(dpy: VADisplay, context: VAContextID) -> VAStatus;
    pub fn vaCreateBuffer(
        dpy: VADisplay,
        context: VAContextID,
        type_: c_int,
        size: c_uint,
        num_elements: c_uint,
        data: *mut c_void,
        buf: *mut VABufferID,
    ) -> VAStatus;
    pub fn vaDestroyBuffer(dpy: VADisplay, buf: VABufferID) -> VAStatus;
    pub fn vaBeginPicture(dpy: VADisplay, context: VAContextID, target: VASurfaceID) -> VAStatus;
    pub fn vaRenderPicture(dpy: VADisplay, context: VAContextID, bufs: *mut VABufferID, n: c_int) -> VAStatus;
    pub fn vaEndPicture(dpy: VADisplay, context: VAContextID) -> VAStatus;
    pub fn vaSyncSurface(dpy: VADisplay, surface: VASurfaceID) -> VAStatus;
    pub fn vaExportSurfaceHandle(
        dpy: VADisplay,
        surface: VASurfaceID,
        mem_type: u32,
        flags: u32,
        descriptor: *mut c_void,
    ) -> VAStatus;
}

#[link(name = "va-drm")]
unsafe extern "C" {
    pub fn vaGetDisplayDRM(fd: c_int) -> VADisplay;
}
