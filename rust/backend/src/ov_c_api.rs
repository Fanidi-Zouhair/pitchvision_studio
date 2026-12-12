//! Dynamic OpenVINO C API wrapper (loads `openvino_c.dll` at runtime via `libloading`).
//! Compatible with OpenVINO 2026.x with zero bindgen/C-toolchain dependency.

use anyhow::{bail, Context, Result};
use libloading::{Library, Symbol};
use once_cell::sync::OnceCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[repr(C)]
pub struct OvCoreOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OvModelOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OvCompiledModelOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OvInferRequestOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OvTensorOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OvLayoutOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OvPrePostProcessorOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OvPreProcessInputInfoOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OvPreProcessInputTensorInfoOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OvPreProcessInputModelInfoOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OvPreProcessStepsOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OvOutputConstNodeOpaque {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct OvShape {
    pub rank: i64,
    pub dims: *mut i64,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct OvAvailableDevices {
    pub devices: *mut *mut c_char,
    pub size: usize,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct OvProperty {
    pub key: *const c_char,
    pub value: *const c_void,
}

#[repr(i32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum OvElementType {
    Dynamic = 0,
    Boolean = 1,
    Bf16 = 2,
    F16 = 3,
    F32 = 4,
    F64 = 5,
    I4 = 6,
    I8 = 7,
    I16 = 8,
    I32 = 9,
    I64 = 10,
    U1 = 11,
    U2 = 12,
    U3 = 13,
    U4 = 14,
    U6 = 15,
    U8 = 16,
}

#[repr(i32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum OvColorFormat {
    Undefine = 0,
    Nv12SinglePlane = 1,
    Nv12TwoPlanes = 2,
    I420SinglePlane = 3,
    I420ThreePlanes = 4,
    Rgb = 5,
    Bgr = 6,
    Gray = 7,
    Rgbx = 8,
    Bgrx = 9,
}

type OvStatus = i32;
const OV_OK: OvStatus = 0;

macro_rules! load_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        let sym: Symbol<$ty> = unsafe { $lib.get($name) }
            .with_context(|| format!("Missing symbol {:?}", std::str::from_utf8($name)))?;
        *sym
    }};
}

pub struct OvApi {
    _lib: Library,
    // core
    ov_core_create: unsafe extern "C" fn(*mut *mut OvCoreOpaque) -> OvStatus,
    ov_core_free: unsafe extern "C" fn(*mut OvCoreOpaque),
    ov_core_set_properties:
        unsafe extern "C" fn(*const OvCoreOpaque, *const c_char, usize, *const OvProperty) -> OvStatus,
    ov_core_get_available_devices:
        unsafe extern "C" fn(*const OvCoreOpaque, *mut OvAvailableDevices) -> OvStatus,
    ov_available_devices_free: unsafe extern "C" fn(*mut OvAvailableDevices),
    ov_core_read_model:
        unsafe extern "C" fn(*const OvCoreOpaque, *const c_char, *const c_char, *mut *mut OvModelOpaque) -> OvStatus,
    ov_core_compile_model_props: unsafe extern "C" fn(
        *const OvCoreOpaque,
        *const OvModelOpaque,
        *const c_char,
        usize,
        *const OvProperty,
        *mut *mut OvCompiledModelOpaque,
    ) -> OvStatus,
    // model
    ov_model_free: unsafe extern "C" fn(*mut OvModelOpaque),
    ov_model_const_input_by_index:
        unsafe extern "C" fn(*const OvModelOpaque, usize, *mut *mut OvOutputConstNodeOpaque) -> OvStatus,
    ov_const_port_get_shape:
        unsafe extern "C" fn(*const OvOutputConstNodeOpaque, *mut OvShape) -> OvStatus,
    ov_output_const_port_free: unsafe extern "C" fn(*mut OvOutputConstNodeOpaque),
    // shape
    ov_shape_free: unsafe extern "C" fn(*mut OvShape),
    // layout
    ov_layout_create: unsafe extern "C" fn(*const c_char, *mut *mut OvLayoutOpaque) -> OvStatus,
    ov_layout_free: unsafe extern "C" fn(*mut OvLayoutOpaque),
    // prepostprocess
    ov_preprocess_prepostprocessor_create:
        unsafe extern "C" fn(*const OvModelOpaque, *mut *mut OvPrePostProcessorOpaque) -> OvStatus,
    ov_preprocess_prepostprocessor_free: unsafe extern "C" fn(*mut OvPrePostProcessorOpaque),
    ov_preprocess_prepostprocessor_get_input_info_by_index: unsafe extern "C" fn(
        *const OvPrePostProcessorOpaque,
        usize,
        *mut *mut OvPreProcessInputInfoOpaque,
    ) -> OvStatus,
    ov_preprocess_input_info_free: unsafe extern "C" fn(*mut OvPreProcessInputInfoOpaque),
    ov_preprocess_input_info_get_tensor_info: unsafe extern "C" fn(
        *const OvPreProcessInputInfoOpaque,
        *mut *mut OvPreProcessInputTensorInfoOpaque,
    ) -> OvStatus,
    ov_preprocess_input_tensor_info_free: unsafe extern "C" fn(*mut OvPreProcessInputTensorInfoOpaque),
    ov_preprocess_input_tensor_info_set_element_type:
        unsafe extern "C" fn(*mut OvPreProcessInputTensorInfoOpaque, OvElementType) -> OvStatus,
    ov_preprocess_input_tensor_info_set_layout:
        unsafe extern "C" fn(*mut OvPreProcessInputTensorInfoOpaque, *mut OvLayoutOpaque) -> OvStatus,
    ov_preprocess_input_tensor_info_set_color_format:
        unsafe extern "C" fn(*mut OvPreProcessInputTensorInfoOpaque, OvColorFormat) -> OvStatus,
    ov_preprocess_input_info_get_preprocess_steps:
        unsafe extern "C" fn(*const OvPreProcessInputInfoOpaque, *mut *mut OvPreProcessStepsOpaque) -> OvStatus,
    ov_preprocess_preprocess_steps_free: unsafe extern "C" fn(*mut OvPreProcessStepsOpaque),
    ov_preprocess_preprocess_steps_convert_element_type:
        unsafe extern "C" fn(*mut OvPreProcessStepsOpaque, OvElementType) -> OvStatus,
    ov_preprocess_preprocess_steps_convert_color:
        unsafe extern "C" fn(*mut OvPreProcessStepsOpaque, OvColorFormat) -> OvStatus,
    ov_preprocess_preprocess_steps_scale:
        unsafe extern "C" fn(*mut OvPreProcessStepsOpaque, f32) -> OvStatus,
    ov_preprocess_input_info_get_model_info: unsafe extern "C" fn(
        *const OvPreProcessInputInfoOpaque,
        *mut *mut OvPreProcessInputModelInfoOpaque,
    ) -> OvStatus,
    ov_preprocess_input_model_info_free: unsafe extern "C" fn(*mut OvPreProcessInputModelInfoOpaque),
    ov_preprocess_input_model_info_set_layout:
        unsafe extern "C" fn(*mut OvPreProcessInputModelInfoOpaque, *mut OvLayoutOpaque) -> OvStatus,
    ov_preprocess_prepostprocessor_build:
        unsafe extern "C" fn(*const OvPrePostProcessorOpaque, *mut *mut OvModelOpaque) -> OvStatus,
    // compiled model
    ov_compiled_model_free: unsafe extern "C" fn(*mut OvCompiledModelOpaque),
    ov_compiled_model_outputs_size:
        unsafe extern "C" fn(*const OvCompiledModelOpaque, *mut usize) -> OvStatus,
    ov_compiled_model_output_by_index:
        unsafe extern "C" fn(*const OvCompiledModelOpaque, usize, *mut *mut OvOutputConstNodeOpaque) -> OvStatus,
    ov_compiled_model_create_infer_request:
        unsafe extern "C" fn(*const OvCompiledModelOpaque, *mut *mut OvInferRequestOpaque) -> OvStatus,
    ov_compiled_model_get_property: unsafe extern "C" fn(
        *const OvCompiledModelOpaque,
        *const c_char,
        *mut *mut c_char,
    ) -> OvStatus,
    // infer request
    ov_infer_request_free: unsafe extern "C" fn(*mut OvInferRequestOpaque),
    ov_infer_request_infer: unsafe extern "C" fn(*mut OvInferRequestOpaque) -> OvStatus,
    ov_infer_request_start_async: unsafe extern "C" fn(*mut OvInferRequestOpaque) -> OvStatus,
    ov_infer_request_wait: unsafe extern "C" fn(*mut OvInferRequestOpaque) -> OvStatus,
    ov_infer_request_get_input_tensor_by_index:
        unsafe extern "C" fn(*const OvInferRequestOpaque, usize, *mut *mut OvTensorOpaque) -> OvStatus,
    ov_infer_request_get_output_tensor_by_index:
        unsafe extern "C" fn(*const OvInferRequestOpaque, usize, *mut *mut OvTensorOpaque) -> OvStatus,
    // tensor
    ov_tensor_free: unsafe extern "C" fn(*mut OvTensorOpaque),
    ov_tensor_data: unsafe extern "C" fn(*const OvTensorOpaque, *mut *mut c_void) -> OvStatus,
    ov_tensor_get_byte_size: unsafe extern "C" fn(*const OvTensorOpaque, *mut usize) -> OvStatus,
    ov_tensor_get_shape: unsafe extern "C" fn(*const OvTensorOpaque, *mut OvShape) -> OvStatus,
    // error / free
    ov_get_error_info: unsafe extern "C" fn(OvStatus) -> *const c_char,
    ov_free: unsafe extern "C" fn(*const c_char),
}

// OpenVINO C API handles are thread-safe for concurrent distinct requests on compiled models.
unsafe impl Send for OvApi {}
unsafe impl Sync for OvApi {}

impl OvApi {
    fn check(&self, st: OvStatus, ctx: &str) -> Result<()> {
        if st == OV_OK {
            return Ok(());
        }
        let msg = unsafe {
            let p = (self.ov_get_error_info)(st);
            if p.is_null() {
                "unknown error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        bail!("OpenVINO error in {ctx} (status={st}): {msg}");
    }
}

fn find_openvino_libs_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("OPENVINO_LIB_DIR") {
        let p = PathBuf::from(d);
        if p.join("openvino_c.dll").exists() {
            return Some(p);
        }
    }
    let home = dirs::home_dir()?;
    let candidates = [
        home.join(r"AppData\Roaming\Python\Python314\site-packages\openvino\libs"),
        home.join(r"AppData\Roaming\Python\Python313\site-packages\openvino\libs"),
        home.join(r"AppData\Roaming\Python\Python312\site-packages\openvino\libs"),
        home.join(r"AppData\Roaming\Python\Python311\site-packages\openvino\libs"),
    ];
    for c in candidates {
        if c.join("openvino_c.dll").exists() {
            return Some(c);
        }
    }
    // Check PATH
    if let Ok(path_var) = std::env::var("PATH") {
        for part in std::env::split_paths(&path_var) {
            if part.join("openvino_c.dll").exists() {
                return Some(part);
            }
        }
    }
    None
}

#[cfg(windows)]
fn add_dll_search_dir(dir: &Path) {
    // Prepend to PATH so OpenVINO plugin DLLs (GPU, NPU, CPU, IR frontend, TBB) resolve cleanly.
    if let Ok(old) = std::env::var("PATH") {
        let new_path = format!("{};{}", dir.display(), old);
        std::env::set_var("PATH", new_path);
    } else {
        std::env::set_var("PATH", dir.display().to_string());
    }
}

#[cfg(not(windows))]
fn add_dll_search_dir(_dir: &Path) {}

static OV_API: OnceCell<Arc<OvApi>> = OnceCell::new();

pub fn get_ov_api() -> Result<Arc<OvApi>> {
    if let Some(api) = OV_API.get() {
        return Ok(api.clone());
    }
    let libs_dir = find_openvino_libs_dir()
        .context("Could not find openvino_c.dll. Set OPENVINO_LIB_DIR or install openvino.")?;
    add_dll_search_dir(&libs_dir);
    let dll_path = libs_dir.join("openvino_c.dll");
    let lib = unsafe { Library::new(&dll_path) }
        .with_context(|| format!("Failed to load {}", dll_path.display()))?;

    let api = Arc::new(OvApi {
        ov_core_create: load_sym!(lib, b"ov_core_create\0", _),
        ov_core_free: load_sym!(lib, b"ov_core_free\0", _),
        ov_core_set_properties: load_sym!(lib, b"ov_core_set_properties\0", _),
        ov_core_get_available_devices: load_sym!(lib, b"ov_core_get_available_devices\0", _),
        ov_available_devices_free: load_sym!(lib, b"ov_available_devices_free\0", _),
        ov_core_read_model: load_sym!(lib, b"ov_core_read_model\0", _),
        ov_core_compile_model_props: load_sym!(lib, b"ov_core_compile_model_props\0", _),
        ov_model_free: load_sym!(lib, b"ov_model_free\0", _),
        ov_model_const_input_by_index: load_sym!(lib, b"ov_model_const_input_by_index\0", _),
        ov_const_port_get_shape: load_sym!(lib, b"ov_const_port_get_shape\0", _),
        ov_output_const_port_free: load_sym!(lib, b"ov_output_const_port_free\0", _),
        ov_shape_free: load_sym!(lib, b"ov_shape_free\0", _),
        ov_layout_create: load_sym!(lib, b"ov_layout_create\0", _),
        ov_layout_free: load_sym!(lib, b"ov_layout_free\0", _),
        ov_preprocess_prepostprocessor_create: load_sym!(lib, b"ov_preprocess_prepostprocessor_create\0", _),
        ov_preprocess_prepostprocessor_free: load_sym!(lib, b"ov_preprocess_prepostprocessor_free\0", _),
        ov_preprocess_prepostprocessor_get_input_info_by_index: load_sym!(
            lib,
            b"ov_preprocess_prepostprocessor_get_input_info_by_index\0",
            _
        ),
        ov_preprocess_input_info_free: load_sym!(lib, b"ov_preprocess_input_info_free\0", _),
        ov_preprocess_input_info_get_tensor_info: load_sym!(
            lib,
            b"ov_preprocess_input_info_get_tensor_info\0",
            _
        ),
        ov_preprocess_input_tensor_info_free: load_sym!(lib, b"ov_preprocess_input_tensor_info_free\0", _),
        ov_preprocess_input_tensor_info_set_element_type: load_sym!(
            lib,
            b"ov_preprocess_input_tensor_info_set_element_type\0",
            _
        ),
        ov_preprocess_input_tensor_info_set_layout: load_sym!(
            lib,
            b"ov_preprocess_input_tensor_info_set_layout\0",
            _
        ),
        ov_preprocess_input_tensor_info_set_color_format: load_sym!(
            lib,
            b"ov_preprocess_input_tensor_info_set_color_format\0",
            _
        ),
        ov_preprocess_input_info_get_preprocess_steps: load_sym!(
            lib,
            b"ov_preprocess_input_info_get_preprocess_steps\0",
            _
        ),
        ov_preprocess_preprocess_steps_free: load_sym!(lib, b"ov_preprocess_preprocess_steps_free\0", _),
        ov_preprocess_preprocess_steps_convert_element_type: load_sym!(
            lib,
            b"ov_preprocess_preprocess_steps_convert_element_type\0",
            _
        ),
        ov_preprocess_preprocess_steps_convert_color: load_sym!(
            lib,
            b"ov_preprocess_preprocess_steps_convert_color\0",
            _
        ),
        ov_preprocess_preprocess_steps_scale: load_sym!(
            lib,
            b"ov_preprocess_preprocess_steps_scale\0",
            _
        ),
        ov_preprocess_input_info_get_model_info: load_sym!(
            lib,
            b"ov_preprocess_input_info_get_model_info\0",
            _
        ),
        ov_preprocess_input_model_info_free: load_sym!(lib, b"ov_preprocess_input_model_info_free\0", _),
        ov_preprocess_input_model_info_set_layout: load_sym!(
            lib,
            b"ov_preprocess_input_model_info_set_layout\0",
            _
        ),
        ov_preprocess_prepostprocessor_build: load_sym!(
            lib,
            b"ov_preprocess_prepostprocessor_build\0",
            _
        ),
        ov_compiled_model_free: load_sym!(lib, b"ov_compiled_model_free\0", _),
        ov_compiled_model_outputs_size: load_sym!(lib, b"ov_compiled_model_outputs_size\0", _),
        ov_compiled_model_output_by_index: load_sym!(lib, b"ov_compiled_model_output_by_index\0", _),
        ov_compiled_model_create_infer_request: load_sym!(
            lib,
            b"ov_compiled_model_create_infer_request\0",
            _
        ),
        ov_compiled_model_get_property: load_sym!(lib, b"ov_compiled_model_get_property\0", _),
        ov_infer_request_free: load_sym!(lib, b"ov_infer_request_free\0", _),
        ov_infer_request_infer: load_sym!(lib, b"ov_infer_request_infer\0", _),
        ov_infer_request_start_async: load_sym!(lib, b"ov_infer_request_start_async\0", _),
        ov_infer_request_wait: load_sym!(lib, b"ov_infer_request_wait\0", _),
        ov_infer_request_get_input_tensor_by_index: load_sym!(
            lib,
            b"ov_infer_request_get_input_tensor_by_index\0",
            _
        ),
        ov_infer_request_get_output_tensor_by_index: load_sym!(
            lib,
            b"ov_infer_request_get_output_tensor_by_index\0",
            _
        ),
        ov_tensor_free: load_sym!(lib, b"ov_tensor_free\0", _),
        ov_tensor_data: load_sym!(lib, b"ov_tensor_data\0", _),
        ov_tensor_get_byte_size: load_sym!(lib, b"ov_tensor_get_byte_size\0", _),
        ov_tensor_get_shape: load_sym!(lib, b"ov_tensor_get_shape\0", _),
        ov_get_error_info: load_sym!(lib, b"ov_get_error_info\0", _),
        ov_free: load_sym!(lib, b"ov_free\0", _),
        _lib: lib,
    });
    let _ = OV_API.set(api);
    Ok(OV_API.get().unwrap().clone())
}

pub struct OvCore {
    api: Arc<OvApi>,
    ptr: *mut OvCoreOpaque,
}
unsafe impl Send for OvCore {}
unsafe impl Sync for OvCore {}

impl Drop for OvCore {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.ov_core_free)(self.ptr) };
        }
    }
}

impl OvCore {
    pub fn new(cache_dir: Option<&Path>) -> Result<Self> {
        let api = get_ov_api()?;
        let mut ptr: *mut OvCoreOpaque = std::ptr::null_mut();
        let st = unsafe { (api.ov_core_create)(&mut ptr) };
        api.check(st, "ov_core_create")?;
        let core = Self { api, ptr };
        if let Some(cd) = cache_dir {
            let _ = core.set_property_str("", "CACHE_DIR", &cd.to_string_lossy());
        }
        Ok(core)
    }

    pub fn set_property_str(&self, device: &str, key: &str, value: &str) -> Result<()> {
        let dev_c = CString::new(device)?;
        let key_c = CString::new(key)?;
        let val_c = CString::new(value)?;
        let prop = OvProperty {
            key: key_c.as_ptr(),
            value: val_c.as_ptr() as *const c_void,
        };
        let dev_ptr = if device.is_empty() {
            std::ptr::null()
        } else {
            dev_c.as_ptr()
        };
        let st = unsafe { (self.api.ov_core_set_properties)(self.ptr, dev_ptr, 1, &prop) };
        self.api.check(st, "ov_core_set_properties")
    }

    pub fn available_devices(&self) -> Result<Vec<String>> {
        let mut devs = OvAvailableDevices {
            devices: std::ptr::null_mut(),
            size: 0,
        };
        let st = unsafe { (self.api.ov_core_get_available_devices)(self.ptr, &mut devs) };
        self.api.check(st, "ov_core_get_available_devices")?;
        let mut out = Vec::with_capacity(devs.size);
        unsafe {
            for i in 0..devs.size {
                let p = *devs.devices.add(i);
                if !p.is_null() {
                    out.push(CStr::from_ptr(p).to_string_lossy().into_owned());
                }
            }
            (self.api.ov_available_devices_free)(&mut devs);
        }
        Ok(out)
    }

    pub fn read_model_with_u8_bgr_ppp(&self, xml_path: &Path) -> Result<(OvModel, usize, usize)> {
        let xml_c = CString::new(xml_path.to_string_lossy().as_bytes())?;
        let mut model_ptr: *mut OvModelOpaque = std::ptr::null_mut();
        let st = unsafe {
            (self.api.ov_core_read_model)(self.ptr, xml_c.as_ptr(), std::ptr::null(), &mut model_ptr)
        };
        self.api.check(st, "ov_core_read_model")?;

        // Read input shape [1, C, H, W]
        let mut port_ptr: *mut OvOutputConstNodeOpaque = std::ptr::null_mut();
        let st = unsafe { (self.api.ov_model_const_input_by_index)(model_ptr, 0, &mut port_ptr) };
        self.api.check(st, "ov_model_const_input_by_index")?;
        let mut shape = OvShape {
            rank: 0,
            dims: std::ptr::null_mut(),
        };
        let st = unsafe { (self.api.ov_const_port_get_shape)(port_ptr, &mut shape) };
        unsafe { (self.api.ov_output_const_port_free)(port_ptr) };
        if st != OV_OK || shape.rank < 4 {
            unsafe {
                (self.api.ov_shape_free)(&mut shape);
                (self.api.ov_model_free)(model_ptr);
            }
            self.api.check(st, "ov_const_port_get_shape")?;
            bail!("Expected 4D input shape for {}", xml_path.display());
        }
        let img_h = unsafe { *shape.dims.add(2) } as usize;
        let img_w = unsafe { *shape.dims.add(3) } as usize;
        unsafe { (self.api.ov_shape_free)(&mut shape) };

        // Apply PrePostProcessor: u8 NHWC BGR -> f32 RGB / 255.0 NCHW
        let mut ppp: *mut OvPrePostProcessorOpaque = std::ptr::null_mut();
        let st = unsafe { (self.api.ov_preprocess_prepostprocessor_create)(model_ptr, &mut ppp) };
        self.api.check(st, "ov_preprocess_prepostprocessor_create")?;

        let mut in_info: *mut OvPreProcessInputInfoOpaque = std::ptr::null_mut();
        unsafe {
            self.api.check(
                (self.api.ov_preprocess_prepostprocessor_get_input_info_by_index)(ppp, 0, &mut in_info),
                "ppp_get_input_info_by_index",
            )?;
            let mut t_info: *mut OvPreProcessInputTensorInfoOpaque = std::ptr::null_mut();
            self.api.check(
                (self.api.ov_preprocess_input_info_get_tensor_info)(in_info, &mut t_info),
                "ppp_get_tensor_info",
            )?;
            let nhwc_c = CString::new("NHWC")?;
            let mut nhwc: *mut OvLayoutOpaque = std::ptr::null_mut();
            self.api.check((self.api.ov_layout_create)(nhwc_c.as_ptr(), &mut nhwc), "layout NHWC")?;
            self.api.check(
                (self.api.ov_preprocess_input_tensor_info_set_element_type)(t_info, OvElementType::U8),
                "set_element_type U8",
            )?;
            self.api.check(
                (self.api.ov_preprocess_input_tensor_info_set_layout)(t_info, nhwc),
                "set_tensor_layout NHWC",
            )?;
            self.api.check(
                (self.api.ov_preprocess_input_tensor_info_set_color_format)(t_info, OvColorFormat::Bgr),
                "set_color_format BGR",
            )?;
            (self.api.ov_layout_free)(nhwc);
            (self.api.ov_preprocess_input_tensor_info_free)(t_info);

            let mut steps: *mut OvPreProcessStepsOpaque = std::ptr::null_mut();
            self.api.check(
                (self.api.ov_preprocess_input_info_get_preprocess_steps)(in_info, &mut steps),
                "get_preprocess_steps",
            )?;
            self.api.check(
                (self.api.ov_preprocess_preprocess_steps_convert_element_type)(steps, OvElementType::F32),
                "convert_element_type F32",
            )?;
            self.api.check(
                (self.api.ov_preprocess_preprocess_steps_convert_color)(steps, OvColorFormat::Rgb),
                "convert_color RGB",
            )?;
            self.api.check(
                (self.api.ov_preprocess_preprocess_steps_scale)(steps, 255.0),
                "scale 255",
            )?;
            (self.api.ov_preprocess_preprocess_steps_free)(steps);

            let mut m_info: *mut OvPreProcessInputModelInfoOpaque = std::ptr::null_mut();
            self.api.check(
                (self.api.ov_preprocess_input_info_get_model_info)(in_info, &mut m_info),
                "get_model_info",
            )?;
            let nchw_c = CString::new("NCHW")?;
            let mut nchw: *mut OvLayoutOpaque = std::ptr::null_mut();
            self.api.check((self.api.ov_layout_create)(nchw_c.as_ptr(), &mut nchw), "layout NCHW")?;
            self.api.check(
                (self.api.ov_preprocess_input_model_info_set_layout)(m_info, nchw),
                "set_model_layout NCHW",
            )?;
            (self.api.ov_layout_free)(nchw);
            (self.api.ov_preprocess_input_model_info_free)(m_info);
            (self.api.ov_preprocess_input_info_free)(in_info);

            let mut built: *mut OvModelOpaque = std::ptr::null_mut();
            self.api.check(
                (self.api.ov_preprocess_prepostprocessor_build)(ppp, &mut built),
                "ppp_build",
            )?;
            (self.api.ov_preprocess_prepostprocessor_free)(ppp);
            (self.api.ov_model_free)(model_ptr);
            Ok((
                OvModel {
                    api: self.api.clone(),
                    ptr: built,
                },
                img_h,
                img_w,
            ))
        }
    }

    pub fn compile_model(
        &self,
        model: &OvModel,
        device: &str,
        perf_hint: &str,
    ) -> Result<OvCompiledModel> {
        let dev_c = CString::new(device)?;
        let key_c = CString::new("PERFORMANCE_HINT")?;
        let val_c = CString::new(perf_hint)?;
        let prop = OvProperty {
            key: key_c.as_ptr(),
            value: val_c.as_ptr() as *const c_void,
        };
        let mut compiled: *mut OvCompiledModelOpaque = std::ptr::null_mut();
        let st = unsafe {
            (self.api.ov_core_compile_model_props)(
                self.ptr,
                model.ptr,
                dev_c.as_ptr(),
                1,
                &prop,
                &mut compiled,
            )
        };
        self.api.check(st, &format!("compile_model({device}, {perf_hint})"))?;
        Ok(OvCompiledModel {
            api: self.api.clone(),
            ptr: compiled,
        })
    }
}

pub struct OvModel {
    api: Arc<OvApi>,
    ptr: *mut OvModelOpaque,
}
unsafe impl Send for OvModel {}
unsafe impl Sync for OvModel {}
impl Drop for OvModel {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.ov_model_free)(self.ptr) };
        }
    }
}

pub struct OvCompiledModel {
    api: Arc<OvApi>,
    ptr: *mut OvCompiledModelOpaque,
}
unsafe impl Send for OvCompiledModel {}
unsafe impl Sync for OvCompiledModel {}
impl Drop for OvCompiledModel {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.ov_compiled_model_free)(self.ptr) };
        }
    }
}

impl OvCompiledModel {
    pub fn outputs_size(&self) -> Result<usize> {
        let mut n = 0usize;
        let st = unsafe { (self.api.ov_compiled_model_outputs_size)(self.ptr, &mut n) };
        self.api.check(st, "outputs_size")?;
        Ok(n)
    }

    pub fn output_shape(&self, idx: usize) -> Result<Vec<i64>> {
        let mut port: *mut OvOutputConstNodeOpaque = std::ptr::null_mut();
        let st = unsafe { (self.api.ov_compiled_model_output_by_index)(self.ptr, idx, &mut port) };
        self.api.check(st, "output_by_index")?;
        let mut shape = OvShape {
            rank: 0,
            dims: std::ptr::null_mut(),
        };
        let st = unsafe { (self.api.ov_const_port_get_shape)(port, &mut shape) };
        unsafe { (self.api.ov_output_const_port_free)(port) };
        self.api.check(st, "output_shape")?;
        let mut dims = Vec::with_capacity(shape.rank.max(0) as usize);
        unsafe {
            for i in 0..shape.rank.max(0) as usize {
                dims.push(*shape.dims.add(i));
            }
            (self.api.ov_shape_free)(&mut shape);
        }
        Ok(dims)
    }

    pub fn optimal_n_ireq(&self) -> usize {
        let key_c = CString::new("OPTIMAL_NUMBER_OF_INFER_REQUESTS").unwrap();
        let mut val_ptr: *mut c_char = std::ptr::null_mut();
        let st = unsafe {
            (self.api.ov_compiled_model_get_property)(self.ptr, key_c.as_ptr(), &mut val_ptr)
        };
        if st != OV_OK || val_ptr.is_null() {
            return 4;
        }
        let s = unsafe { CStr::from_ptr(val_ptr).to_string_lossy().into_owned() };
        unsafe { (self.api.ov_free)(val_ptr) };
        s.trim().parse::<usize>().unwrap_or(4).max(1)
    }

    pub fn create_infer_request(&self) -> Result<OvInferRequest> {
        let mut req: *mut OvInferRequestOpaque = std::ptr::null_mut();
        let st = unsafe { (self.api.ov_compiled_model_create_infer_request)(self.ptr, &mut req) };
        self.api.check(st, "create_infer_request")?;
        Ok(OvInferRequest {
            api: self.api.clone(),
            ptr: req,
        })
    }
}

pub struct OvInferRequest {
    api: Arc<OvApi>,
    ptr: *mut OvInferRequestOpaque,
}
unsafe impl Send for OvInferRequest {}
impl Drop for OvInferRequest {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.ov_infer_request_free)(self.ptr) };
        }
    }
}

impl OvInferRequest {
    pub fn set_input_u8(&mut self, index: usize, data: &[u8]) -> Result<()> {
        let mut ten: *mut OvTensorOpaque = std::ptr::null_mut();
        let st = unsafe { (self.api.ov_infer_request_get_input_tensor_by_index)(self.ptr, index, &mut ten) };
        self.api.check(st, "get_input_tensor")?;
        let mut dst_ptr: *mut c_void = std::ptr::null_mut();
        let mut byte_size = 0usize;
        let st1 = unsafe { (self.api.ov_tensor_data)(ten, &mut dst_ptr) };
        let st2 = unsafe { (self.api.ov_tensor_get_byte_size)(ten, &mut byte_size) };
        if st1 != OV_OK || st2 != OV_OK || dst_ptr.is_null() {
            unsafe { (self.api.ov_tensor_free)(ten) };
            self.api.check(if st1 != OV_OK { st1 } else { st2 }, "input tensor data")?;
            bail!("Null input tensor buffer");
        }
        let copy_len = data.len().min(byte_size);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr as *mut u8, copy_len);
            (self.api.ov_tensor_free)(ten);
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn infer(&mut self) -> Result<()> {
        let st = unsafe { (self.api.ov_infer_request_infer)(self.ptr) };
        self.api.check(st, "infer")
    }

    pub fn start_async(&mut self) -> Result<()> {
        let st = unsafe { (self.api.ov_infer_request_start_async)(self.ptr) };
        self.api.check(st, "start_async")
    }

    pub fn wait(&mut self) -> Result<()> {
        let st = unsafe { (self.api.ov_infer_request_wait)(self.ptr) };
        self.api.check(st, "wait")
    }

    pub fn get_output_f32(&self, index: usize) -> Result<(Vec<f32>, Vec<i64>)> {
        let mut ten: *mut OvTensorOpaque = std::ptr::null_mut();
        let st = unsafe { (self.api.ov_infer_request_get_output_tensor_by_index)(self.ptr, index, &mut ten) };
        self.api.check(st, "get_output_tensor")?;
        let mut src_ptr: *mut c_void = std::ptr::null_mut();
        let mut byte_size = 0usize;
        let mut shape = OvShape {
            rank: 0,
            dims: std::ptr::null_mut(),
        };
        let st1 = unsafe { (self.api.ov_tensor_data)(ten, &mut src_ptr) };
        let st2 = unsafe { (self.api.ov_tensor_get_byte_size)(ten, &mut byte_size) };
        let st3 = unsafe { (self.api.ov_tensor_get_shape)(ten, &mut shape) };
        if st1 != OV_OK || st2 != OV_OK || st3 != OV_OK || src_ptr.is_null() {
            unsafe {
                (self.api.ov_shape_free)(&mut shape);
                (self.api.ov_tensor_free)(ten);
            }
            self.api.check(
                if st1 != OV_OK { st1 } else if st2 != OV_OK { st2 } else { st3 },
                "output tensor read",
            )?;
            bail!("Null output tensor buffer");
        }
        let n_elems = byte_size / std::mem::size_of::<f32>();
        let mut out = vec![0.0_f32; n_elems];
        let mut dims = Vec::with_capacity(shape.rank.max(0) as usize);
        unsafe {
            std::ptr::copy_nonoverlapping(src_ptr as *const f32, out.as_mut_ptr(), n_elems);
            for i in 0..shape.rank.max(0) as usize {
                dims.push(*shape.dims.add(i));
            }
            (self.api.ov_shape_free)(&mut shape);
            (self.api.ov_tensor_free)(ten);
        }
        Ok((out, dims))
    }
}

pub fn get_shared_ov_core() -> Result<Arc<OvCore>> {
    static CORE: OnceCell<Arc<OvCore>> = OnceCell::new();
    if let Some(c) = CORE.get() {
        return Ok(c.clone());
    }
    let core = Arc::new(OvCore::new(Some(&crate::config::PATHS.ov_cache_dir))?);
    let _ = CORE.set(core.clone());
    Ok(CORE.get().unwrap().clone())
}

pub struct AcceleratorEngine {
    pub device_name: String,
    pub compiled: Arc<OvCompiledModel>,
    pub n_ireq: usize,
}

pub fn compile_work_stealing_engines(
    core: &OvCore,
    model: &OvModel,
    device: &str,
) -> Result<Vec<AcceleratorEngine>> {
    let avail: Vec<String> = core.available_devices().unwrap_or_default();
    let req_dev = device.to_uppercase();
    let mut engines = Vec::new();

    if matches!(req_dev.as_str(), "GPU" | "AUTO" | "MULTI") {
        if avail.iter().any(|d| d == "GPU") {
            if let Ok(cg) = core.compile_model(model, "GPU", "LATENCY") {
                engines.push(AcceleratorEngine {
                    device_name: "GPU".to_string(),
                    compiled: Arc::new(cg),
                    n_ireq: 4,
                });
            }
        }
        if avail.iter().any(|d| d == "NPU") {
            if let Ok(cn) = core.compile_model(model, "NPU", "THROUGHPUT") {
                let opt_n = cn.optimal_n_ireq().clamp(4, 8);
                engines.push(AcceleratorEngine {
                    device_name: "NPU".to_string(),
                    compiled: Arc::new(cn),
                    n_ireq: opt_n,
                });
            }
        }
    } else if req_dev == "NPU" && avail.iter().any(|d| d == "NPU") {
        let cn = core.compile_model(model, "NPU", "THROUGHPUT")?;
        let opt_n = cn.optimal_n_ireq().clamp(4, 8);
        engines.push(AcceleratorEngine {
            device_name: "NPU".to_string(),
            compiled: Arc::new(cn),
            n_ireq: opt_n,
        });
    }

    if engines.is_empty() {
        let fallback = if avail.iter().any(|d| d == &req_dev) {
            req_dev.as_str()
        } else if avail.iter().any(|d| d == "GPU") {
            "GPU"
        } else {
            "CPU"
        };
        let hint = if fallback == "GPU" {
            "LATENCY"
        } else {
            "THROUGHPUT"
        };
        let cf = core.compile_model(model, fallback, hint)?;
        let n_req = if fallback == "GPU" {
            4
        } else {
            cf.optimal_n_ireq().clamp(4, 8)
        };
        engines.push(AcceleratorEngine {
            device_name: fallback.to_string(),
            compiled: Arc::new(cf),
            n_ireq: n_req,
        });
    }

    Ok(engines)
}
