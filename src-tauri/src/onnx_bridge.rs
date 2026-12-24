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

#[cfg(target_os = "windows")]
fn find_onnx_library(project_root: &Path) -> (Option<std::path::PathBuf>, bool, bool) {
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
    (
        dll_path.exists().then_some(dll_path),
        cuda_ep_present,
        directml_present,
    )
}

#[cfg(not(target_os = "windows"))]
fn find_onnx_library(project_root: &Path) -> (Option<std::path::PathBuf>, bool, bool) {
    let lib_root = project_root.join("worker").join(".venv").join("lib");
    let Ok(entries) = std::fs::read_dir(&lib_root) else {
        return (None, false, false);
    };
    for entry in entries.flatten() {
        let capi_dir = entry
            .path()
            .join("site-packages")
            .join("onnxruntime")
            .join("capi");
        let Ok(capi_entries) = std::fs::read_dir(&capi_dir) else {
            continue;
        };
        for file in capi_entries.flatten() {
            let name = file.file_name().to_string_lossy().to_string();
            let is_ort = name.starts_with("libonnxruntime")
                && (name.ends_with(".dylib") || name.contains(".so"));
            if is_ort && file.path().is_file() {
                return (Some(file.path()), false, false);
            }
        }
    }
    (None, false, false)
}

pub fn probe_onnx_cpp_backend(project_root: &Path) -> OnnxNativeStatus {
    let (dll_opt, cuda_ep_present, directml_present) = find_onnx_library(project_root);

    let Some(dll_path) = dll_opt else {
        return OnnxNativeStatus {
            linked: false,
            dll_path: None,
            version: None,
            cuda_ep_dll_present: cuda_ep_present,
            directml_dll_present: directml_present,
        };
    };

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
