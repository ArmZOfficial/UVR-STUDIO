//! Native Rust <-> C++ ONNX Runtime FFI Bridge.
//! Dynamically links against `onnxruntime.dll` (C++ CUDA backend) via `libloading`
//! using the official C ABI (`OrtGetApiBase`).

use serde::Serialize;
use std::ffi::{c_char, CStr};
use std::path::Path;

#[repr(C)]
struct OrtApiBase {
    get_api: extern "system" fn(u32) -> *const std::ffi::c_void,
    get_version_string: extern "system" fn() -> *const c_char,
}

#[derive(Debug, Clone, Serialize)]
pub struct OnnxNativeStatus {
    pub linked: bool,
    pub dll_path: Option<String>,
    pub version: Option<String>,
    pub cuda_ep_dll_present: bool,
    pub directml_dll_present: bool,
}

pub fn probe_onnx_cpp_backend(project_root: &Path) -> OnnxNativeStatus {
    let capi_dir = project_root
        .join("worker")
        .join(".venv")
        .join("Lib")
        .join("site-packages")
        .join("onnxruntime")
        .join("capi");

    let dll_path = capi_dir.join("onnxruntime.dll");
    let cuda_ep_present = capi_dir.join("onnxruntime_providers_cuda.dll").exists();
    let directml_present = capi_dir.join("DirectML.dll").exists();

    if !dll_path.exists() {
        return OnnxNativeStatus {
            linked: false,
            dll_path: None,
            version: None,
            cuda_ep_dll_present: cuda_ep_present,
            directml_dll_present: directml_present,
        };
    }

    unsafe {
        match libloading::Library::new(&dll_path) {
            Ok(lib) => {
                let version = lib
                    .get::<extern "system" fn() -> *const OrtApiBase>(b"OrtGetApiBase\0")
                    .ok()
                    .and_then(|get_base| {
                        let base = get_base();
                        if base.is_null() {
                            return None;
                        }
                        let vptr = ((*base).get_version_string)();
                        if vptr.is_null() {
                            return None;
                        }
                        CStr::from_ptr(vptr).to_str().ok().map(|s| s.to_string())
                    });

                OnnxNativeStatus {
                    linked: version.is_some(),
                    dll_path: Some(dll_path.to_string_lossy().to_string()),
                    version,
                    cuda_ep_dll_present: cuda_ep_present,
                    directml_dll_present: directml_present,
                }
            }
            Err(_) => OnnxNativeStatus {
                linked: false,
                dll_path: Some(dll_path.to_string_lossy().to_string()),
                version: None,
                cuda_ep_dll_present: cuda_ep_present,
                directml_dll_present: directml_present,
            },
        }
    }
}
