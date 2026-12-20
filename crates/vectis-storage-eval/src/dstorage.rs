//! Dynamic COM loader and safe wrapper for Microsoft DirectStorage 1.4.0
//! (`dstorage.dll` + `dstoragecore.dll`) with honest GPU decompression probing.
//!
//! ABI sizes & field offsets are verified directly against `dstorage.h`
//! (`DSTORAGE_SDK_VERSION = 400`, x64 MSVC).
//!
//! Design rule (M17):
//! - Never statically link `dstorage.lib`; dynamically discover and load
//!   `dstorage.dll` so machines without DirectStorage still compile, probe
//!   cleanly, and record an explicit fallback reason.
//! - Never fake GPU decompression: always query `IDStorageQueue2::GetCompressionSupport`
//!   and mark GPU decompression uncovered with the exact fallback reason whenever
//!   `CPU_FALLBACK` or `NONE` is reported.

use anyhow::{anyhow, bail, ensure, Result};
use serde::{Deserialize, Serialize};
use std::ffi::{c_char, c_void, CString, OsStr};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use windows::core::{Interface, GUID, HRESULT, PCSTR, PCWSTR};
use windows::Win32::Foundation::{HANDLE, HMODULE};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Fence, ID3D12Resource};
use windows::Win32::Storage::FileSystem::BY_HANDLE_FILE_INFORMATION;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_FLAGS, LOAD_WITH_ALTERED_SEARCH_PATH,
};

use crate::dx12::EvalDx12;
use crate::pack::{BlockCompressor, PackCompression};

// ---------------------------------------------------------------------------
// DirectStorage 1.4.0 IIDs (verified against native/include/dstorage.h)
// ---------------------------------------------------------------------------

pub const IID_IDSTORAGE_FILE: GUID = GUID::from_u128(0x5de95e7b_955a_4868_a73c_243b29f4b8da);
pub const IID_IDSTORAGE_FACTORY: GUID = GUID::from_u128(0x6924ea0c_c3cd_4826_b10a_f64f4ed927c1);
pub const IID_IDSTORAGE_STATUS_ARRAY: GUID =
    GUID::from_u128(0x82397587_7cd5_453b_a02e_31379bd64656);
pub const IID_IDSTORAGE_QUEUE: GUID = GUID::from_u128(0xcfdbd83f_9e06_4fda_8ea5_69042137f49b);
pub const IID_IDSTORAGE_QUEUE1: GUID = GUID::from_u128(0xdd2f482c_5eff_41e8_9c9e_d2374b278128);
pub const IID_IDSTORAGE_QUEUE2: GUID = GUID::from_u128(0xb1c9d643_3a49_44a2_b46f_653649470d18);
pub const IID_IDSTORAGE_COMPRESSION_CODEC: GUID =
    GUID::from_u128(0x84ef5121_9b43_4d03_b5c1_cc34606b262d);

// ---------------------------------------------------------------------------
// Constants & Enums
// ---------------------------------------------------------------------------

pub const DSTORAGE_MIN_QUEUE_CAPACITY: u16 = 0x80;
pub const DSTORAGE_MAX_QUEUE_CAPACITY: u16 = 0x2000;

pub const DSTORAGE_PRIORITY_LOW: i8 = -1;
pub const DSTORAGE_PRIORITY_NORMAL: i8 = 0;
pub const DSTORAGE_PRIORITY_HIGH: i8 = 1;
pub const DSTORAGE_PRIORITY_REALTIME: i8 = 2;

pub const DSTORAGE_REQUEST_SOURCE_FILE: u64 = 0;
pub const DSTORAGE_REQUEST_SOURCE_MEMORY: u64 = 1;

pub const DSTORAGE_REQUEST_DESTINATION_MEMORY: u64 = 0;
pub const DSTORAGE_REQUEST_DESTINATION_BUFFER: u64 = 1;

pub const DSTORAGE_COMPRESSION_FORMAT_NONE: u8 = 0;
pub const DSTORAGE_COMPRESSION_FORMAT_GDEFLATE: u8 = 1;
pub const DSTORAGE_COMPRESSION_FORMAT_ZSTD: u8 = 2;

pub const DSTORAGE_COMPRESSION_FASTEST: i32 = -1;
pub const DSTORAGE_COMPRESSION_DEFAULT: i32 = 0;
pub const DSTORAGE_COMPRESSION_BEST_RATIO: i32 = 1;

pub const DSTORAGE_COMPRESSION_SUPPORT_NONE: u32 = 0x00;
pub const DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED: u32 = 0x01;
pub const DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK: u32 = 0x02;
pub const DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK: u32 = 0x04;
pub const DSTORAGE_COMPRESSION_SUPPORT_USES_COMPUTE_QUEUE: u32 = 0x08;
pub const DSTORAGE_COMPRESSION_SUPPORT_USES_COPY_QUEUE: u32 = 0x10;

pub const E_PENDING_HR: i32 = 0x8000_000Au32 as i32;

// ---------------------------------------------------------------------------
// Exact x64 MSVC ABI structs (verified via cl.exe against dstorage.h)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DStorageQueueDesc {
    pub source_type: u64,
    pub capacity: u16,
    pub priority: i8,
    pub _pad: [u8; 5],
    pub name: *const c_char,
    pub device: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DStorageQueueInfo {
    pub desc: DStorageQueueDesc,
    pub empty_slot_count: u16,
    pub request_count_until_auto_submit: u16,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DStorageRequestOptions {
    pub compression_format: u8,
    pub gacl_transform_type: u8,
    pub reserved1: [u8; 6],
    /// Bit 0: SourceType, Bits 1..=7: DestinationType, Bits 8..=63: 0.
    pub flags: u64,
}

impl DStorageRequestOptions {
    pub const fn file_to_buffer(compression_format: u8) -> Self {
        Self {
            compression_format,
            gacl_transform_type: 0,
            reserved1: [0; 6],
            flags: (DSTORAGE_REQUEST_SOURCE_FILE & 1)
                | ((DSTORAGE_REQUEST_DESTINATION_BUFFER & 0x7f) << 1),
        }
    }

    pub const fn file_to_memory(compression_format: u8) -> Self {
        Self {
            compression_format,
            gacl_transform_type: 0,
            reserved1: [0; 6],
            flags: (DSTORAGE_REQUEST_SOURCE_FILE & 1)
                | ((DSTORAGE_REQUEST_DESTINATION_MEMORY & 0x7f) << 1),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DStorageSourceFile {
    pub source: *mut c_void,
    pub offset: u64,
    pub size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DStorageSourceMemory {
    pub source: *const c_void,
    pub size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union DStorageSource {
    pub memory: DStorageSourceMemory,
    pub file: DStorageSourceFile,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DStorageDestinationMemory {
    pub buffer: *mut c_void,
    pub size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DStorageDestinationBuffer {
    pub resource: *mut c_void,
    pub offset: u64,
    pub size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union DStorageDestination {
    pub memory: DStorageDestinationMemory,
    pub buffer: DStorageDestinationBuffer,
    /// Ensures exact 40-byte union footprint matching `DSTORAGE_DESTINATION_TEXTURE_REGION` / `TILES`.
    pub _raw: [u64; 5],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DStorageRequest {
    pub options: DStorageRequestOptions,
    pub source: DStorageSource,
    pub destination: DStorageDestination,
    pub uncompressed_size: u32,
    pub _pad_after_uncompressed: u32,
    pub cancellation_tag: u64,
    pub name: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DStorageErrorRecord {
    pub failure_count: u32,
    pub _pad: u32,
    pub first_hresult: i32,
    pub first_command_type: i32,
    pub _first_payload: [u64; 86],
}

impl Default for DStorageErrorRecord {
    fn default() -> Self {
        Self {
            failure_count: 0,
            _pad: 0,
            first_hresult: 0,
            first_command_type: -1,
            _first_payload: [0; 86],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DStorageConfiguration1 {
    pub num_submit_threads: u32,
    pub num_builtin_cpu_decompression_threads: i32,
    pub force_mapping_layer: i32,
    pub disable_bypass_io: i32,
    pub disable_telemetry: i32,
    pub disable_gpu_decompression_metacommand: i32,
    pub disable_gpu_decompression: i32,
    pub force_file_buffering: i32,
}

// ---------------------------------------------------------------------------
// COM Vtables
// ---------------------------------------------------------------------------

#[repr(C)]
struct IUnknownVtbl {
    query_interface:
        unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

#[repr(C)]
struct IDStorageFileVtbl {
    base: IUnknownVtbl,
    close: unsafe extern "system" fn(*mut c_void),
    get_file_information:
        unsafe extern "system" fn(*mut c_void, *mut BY_HANDLE_FILE_INFORMATION) -> HRESULT,
}

#[repr(C)]
struct IDStorageFactoryVtbl {
    base: IUnknownVtbl,
    create_queue: unsafe extern "system" fn(
        *mut c_void,
        *const DStorageQueueDesc,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    open_file: unsafe extern "system" fn(
        *mut c_void,
        *const u16,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    create_status_array: unsafe extern "system" fn(
        *mut c_void,
        u32,
        *const c_char,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    set_debug_flags: unsafe extern "system" fn(*mut c_void, u32),
    set_staging_buffer_size: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT,
}

#[repr(C)]
struct IDStorageStatusArrayVtbl {
    base: IUnknownVtbl,
    is_complete: unsafe extern "system" fn(*mut c_void, u32) -> u8,
    get_hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT,
}

#[repr(C)]
struct IDStorageQueue2Vtbl {
    base: IUnknownVtbl,
    // IDStorageQueue
    enqueue_request: unsafe extern "system" fn(*mut c_void, *const DStorageRequest),
    enqueue_status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32),
    enqueue_signal: unsafe extern "system" fn(*mut c_void, *mut c_void, u64),
    submit: unsafe extern "system" fn(*mut c_void),
    cancel_requests_with_tag: unsafe extern "system" fn(*mut c_void, u64, u64),
    close: unsafe extern "system" fn(*mut c_void),
    get_error_event: unsafe extern "system" fn(*mut c_void) -> HANDLE,
    retrieve_error_record: unsafe extern "system" fn(*mut c_void, *mut DStorageErrorRecord),
    query: unsafe extern "system" fn(*mut c_void, *mut DStorageQueueInfo),
    // IDStorageQueue1
    enqueue_set_event: unsafe extern "system" fn(*mut c_void, HANDLE),
    // IDStorageQueue2
    get_compression_support: unsafe extern "system" fn(*mut c_void, u8) -> u32,
}

#[repr(C)]
struct IDStorageCompressionCodecVtbl {
    base: IUnknownVtbl,
    compress_buffer: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        usize,
        i32,
        *mut c_void,
        usize,
        *mut usize,
    ) -> HRESULT,
    decompress_buffer: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        usize,
        *mut c_void,
        usize,
        *mut usize,
    ) -> HRESULT,
    compress_buffer_bound: unsafe extern "system" fn(*mut c_void, usize) -> usize,
}

#[inline]
unsafe fn vtbl<T>(ptr: *mut c_void) -> &'static T {
    unsafe { &**(ptr as *const *const T) }
}

unsafe fn com_release(ptr: *mut c_void) {
    if !ptr.is_null() {
        let v = unsafe { vtbl::<IUnknownVtbl>(ptr) };
        unsafe { (v.release)(ptr) };
    }
}

fn check_hr(hr: HRESULT, context: &str) -> Result<()> {
    if hr.is_ok() {
        Ok(())
    } else {
        bail!(
            "{context} failed with HRESULT 0x{:08x} ({})",
            hr.0 as u32,
            hr.message()
        )
    }
}

fn to_wide_null(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain(Some(0)).collect()
}

// ---------------------------------------------------------------------------
// Dynamic DLL Loader
// ---------------------------------------------------------------------------

type FnDStorageGetFactory = unsafe extern "system" fn(*const GUID, *mut *mut c_void) -> HRESULT;
type FnDStorageCreateCompressionCodec =
    unsafe extern "system" fn(u8, u32, *const GUID, *mut *mut c_void) -> HRESULT;
type FnDStorageSetConfiguration1 =
    unsafe extern "system" fn(*const DStorageConfiguration1) -> HRESULT;

struct LoadedDll {
    _core_module: Option<HMODULE>,
    _dstorage_module: HMODULE,
    dll_path: PathBuf,
    core_dll_path: Option<PathBuf>,
    get_factory: FnDStorageGetFactory,
    create_codec: FnDStorageCreateCompressionCodec,
    _set_config1: Option<FnDStorageSetConfiguration1>,
}

// Safety: HMODULEs and function pointers are immutable process-wide handles.
unsafe impl Send for LoadedDll {}
unsafe impl Sync for LoadedDll {}

static GLOBAL_DLL: OnceLock<std::result::Result<LoadedDll, String>> = OnceLock::new();
static RUNTIME_LOCK: Mutex<()> = Mutex::new(());

/// Serialize DirectStorage / DX12 tests across cargo test threads to prevent
/// contention on the process-global DirectStorage factory/staging pool.
pub fn lock_dstorage_runtime() -> std::sync::MutexGuard<'static, ()> {
    RUNTIME_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Configuration for probing DirectStorage availability.
#[derive(Clone, Debug, Default)]
pub struct ProbeConfig {
    /// Additional directories to search before default locations.
    pub extra_search_dirs: Vec<PathBuf>,
    /// If set, skip default NuGet / exe / system paths (used to test missing-DLL fallback).
    pub disable_default_search: bool,
    /// If set, intentionally treat DirectStorage as disabled and report this reason.
    pub force_disable_reason: Option<String>,
}

fn discover_dll_in_dirs(dirs: &[PathBuf]) -> Option<(PathBuf, Option<PathBuf>)> {
    for dir in dirs {
        let dll = dir.join("dstorage.dll");
        if dll.is_file() {
            let core = dir.join("dstoragecore.dll");
            return Some((dll, core.is_file().then_some(core)));
        }
    }
    None
}

fn default_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dir) = std::env::var("VECTIS_DSTORAGE_DIR") {
        if !env_dir.is_empty() {
            dirs.push(PathBuf::from(env_dir));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.to_path_buf());
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let pkg_root = PathBuf::from(profile)
            .join(".nuget")
            .join("packages")
            .join("microsoft.direct3d.directstorage");
        if let Ok(read_dir) = std::fs::read_dir(&pkg_root) {
            let mut versions: Vec<PathBuf> = read_dir
                .filter_map(|e| e.ok().map(|entry| entry.path()))
                .filter(|p| p.is_dir())
                .collect();
            // Sort descending so newest version (e.g. 1.4.0) is picked first.
            versions.sort();
            versions.reverse();
            for ver_dir in versions {
                dirs.push(ver_dir.join("native").join("bin").join("x64"));
            }
        }
    }
    dirs.push(PathBuf::from("third_party/directstorage/x64"));
    dirs.push(PathBuf::from("out/directstorage/x64"));
    dirs
}

fn load_dll_from_path(
    dll_path: &Path,
    core_path: Option<&Path>,
) -> std::result::Result<LoadedDll, String> {
    unsafe {
        let core_module = if let Some(core) = core_path {
            let w = to_wide_null(core.as_os_str());
            match LoadLibraryExW(PCWSTR(w.as_ptr()), None, LOAD_WITH_ALTERED_SEARCH_PATH) {
                Ok(m) => Some(m),
                Err(e) => {
                    return Err(format!(
                        "failed to load dstoragecore.dll from {}: {e}",
                        core.display()
                    ))
                }
            }
        } else {
            None
        };

        let w = to_wide_null(dll_path.as_os_str());
        let flags = if dll_path.is_absolute() {
            LOAD_WITH_ALTERED_SEARCH_PATH
        } else {
            LOAD_LIBRARY_FLAGS(0)
        };
        let dstorage_module = LoadLibraryExW(PCWSTR(w.as_ptr()), None, flags).map_err(|e| {
            format!(
                "failed to load dstorage.dll from {}: {e}",
                dll_path.display()
            )
        })?;

        let get_factory_raw = GetProcAddress(
            dstorage_module,
            PCSTR(c"DStorageGetFactory".as_ptr().cast()),
        )
        .ok_or_else(|| "missing export DStorageGetFactory in dstorage.dll".to_owned())?;
        let create_codec_raw = GetProcAddress(
            dstorage_module,
            PCSTR(c"DStorageCreateCompressionCodec".as_ptr().cast()),
        )
        .ok_or_else(|| {
            "missing export DStorageCreateCompressionCodec in dstorage.dll".to_owned()
        })?;
        let set_config1_raw = GetProcAddress(
            dstorage_module,
            PCSTR(c"DStorageSetConfiguration1".as_ptr().cast()),
        );

        Ok(LoadedDll {
            _core_module: core_module,
            _dstorage_module: dstorage_module,
            dll_path: dll_path.to_path_buf(),
            core_dll_path: core_path.map(Path::to_path_buf),
            get_factory: std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                FnDStorageGetFactory,
            >(get_factory_raw),
            create_codec: std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                FnDStorageCreateCompressionCodec,
            >(create_codec_raw),
            _set_config1: set_config1_raw.map(|f| {
                std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    FnDStorageSetConfiguration1,
                >(f)
            }),
        })
    }
}

fn ensure_global_dll(config: &ProbeConfig) -> std::result::Result<&'static LoadedDll, String> {
    if let Some(reason) = &config.force_disable_reason {
        return Err(reason.clone());
    }
    let mut dirs = config.extra_search_dirs.clone();
    if !config.disable_default_search {
        dirs.extend(default_search_dirs());
    }
    let found = discover_dll_in_dirs(&dirs);
    if config.disable_default_search && found.is_none() {
        return Err(format!(
            "dstorage.dll not found in configured search dirs ({:?})",
            dirs
        ));
    }

    let loaded = GLOBAL_DLL.get_or_init(|| {
        if let Some((dll, core)) = found {
            load_dll_from_path(&dll, core.as_deref())
        } else {
            // Try system default DLL search order as last resort.
            load_dll_from_path(Path::new("dstorage.dll"), None)
        }
    });

    loaded.as_ref().map_err(Clone::clone)
}

// ---------------------------------------------------------------------------
// Safe COM Wrappers
// ---------------------------------------------------------------------------

pub struct DStorageFactory {
    ptr: *mut c_void,
}

unsafe impl Send for DStorageFactory {}

impl DStorageFactory {
    pub fn open(config: &ProbeConfig) -> Result<(Self, PathBuf, Option<PathBuf>)> {
        let dll = ensure_global_dll(config).map_err(|e| anyhow!(e))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        let hr = unsafe { (dll.get_factory)(&IID_IDSTORAGE_FACTORY, &mut raw) };
        check_hr(hr, "DStorageGetFactory")?;
        ensure!(!raw.is_null(), "DStorageGetFactory returned null");
        Ok((
            Self { ptr: raw },
            dll.dll_path.clone(),
            dll.core_dll_path.clone(),
        ))
    }

    pub fn set_staging_buffer_size(&self, bytes: u32) -> Result<()> {
        let v = unsafe { vtbl::<IDStorageFactoryVtbl>(self.ptr) };
        let hr = unsafe { (v.set_staging_buffer_size)(self.ptr, bytes) };
        // E_DSTORAGE_STAGING_BUFFER_LOCKED (0x8924001F) is expected if another queue exists.
        if hr.0 as u32 == 0x8924_001F {
            return Ok(());
        }
        check_hr(hr, "IDStorageFactory::SetStagingBufferSize")
    }

    pub fn open_file(&self, path: &Path) -> Result<DStorageFile> {
        let w = to_wide_null(path.as_os_str());
        let v = unsafe { vtbl::<IDStorageFactoryVtbl>(self.ptr) };
        let mut raw: *mut c_void = std::ptr::null_mut();
        let hr = unsafe { (v.open_file)(self.ptr, w.as_ptr(), &IID_IDSTORAGE_FILE, &mut raw) };
        check_hr(
            hr,
            &format!("IDStorageFactory::OpenFile({})", path.display()),
        )?;
        ensure!(!raw.is_null(), "OpenFile returned null");
        Ok(DStorageFile { ptr: raw })
    }

    pub fn create_status_array(&self, capacity: u32, name: &str) -> Result<DStorageStatusArray> {
        let cname = CString::new(name)?;
        let v = unsafe { vtbl::<IDStorageFactoryVtbl>(self.ptr) };
        let mut raw: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            (v.create_status_array)(
                self.ptr,
                capacity,
                cname.as_ptr(),
                &IID_IDSTORAGE_STATUS_ARRAY,
                &mut raw,
            )
        };
        check_hr(hr, "IDStorageFactory::CreateStatusArray")?;
        ensure!(!raw.is_null(), "CreateStatusArray returned null");
        Ok(DStorageStatusArray { ptr: raw })
    }

    pub fn create_file_queue(
        &self,
        device: &ID3D12Device,
        capacity: u16,
        priority: i8,
        name: &str,
    ) -> Result<DStorageQueue> {
        let cap = capacity.clamp(DSTORAGE_MIN_QUEUE_CAPACITY, DSTORAGE_MAX_QUEUE_CAPACITY);
        let cname = CString::new(name)?;
        let desc = DStorageQueueDesc {
            source_type: DSTORAGE_REQUEST_SOURCE_FILE,
            capacity: cap,
            priority,
            _pad: [0; 5],
            name: cname.as_ptr(),
            device: device.as_raw(),
        };
        let v = unsafe { vtbl::<IDStorageFactoryVtbl>(self.ptr) };
        let mut raw: *mut c_void = std::ptr::null_mut();
        let hr = unsafe { (v.create_queue)(self.ptr, &desc, &IID_IDSTORAGE_QUEUE2, &mut raw) };
        check_hr(hr, "IDStorageFactory::CreateQueue(IDStorageQueue2)")?;
        ensure!(!raw.is_null(), "CreateQueue returned null");
        Ok(DStorageQueue { ptr: raw })
    }
}

impl Drop for DStorageFactory {
    fn drop(&mut self) {
        unsafe { com_release(self.ptr) };
    }
}

pub struct DStorageFile {
    ptr: *mut c_void,
}

impl DStorageFile {
    pub fn as_raw(&self) -> *mut c_void {
        self.ptr
    }

    pub fn file_size(&self) -> Result<u64> {
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        let v = unsafe { vtbl::<IDStorageFileVtbl>(self.ptr) };
        let hr = unsafe { (v.get_file_information)(self.ptr, &mut info) };
        check_hr(hr, "IDStorageFile::GetFileInformation")?;
        Ok((u64::from(info.nFileSizeHigh) << 32) | u64::from(info.nFileSizeLow))
    }
}

impl Drop for DStorageFile {
    fn drop(&mut self) {
        unsafe {
            let v = vtbl::<IDStorageFileVtbl>(self.ptr);
            (v.close)(self.ptr);
            com_release(self.ptr);
        }
    }
}

pub struct DStorageStatusArray {
    ptr: *mut c_void,
}

impl DStorageStatusArray {
    pub fn as_raw(&self) -> *mut c_void {
        self.ptr
    }

    pub fn is_complete(&self, index: u32) -> bool {
        let v = unsafe { vtbl::<IDStorageStatusArrayVtbl>(self.ptr) };
        unsafe { (v.is_complete)(self.ptr, index) != 0 }
    }

    pub fn hresult(&self, index: u32) -> HRESULT {
        let v = unsafe { vtbl::<IDStorageStatusArrayVtbl>(self.ptr) };
        unsafe { (v.get_hresult)(self.ptr, index) }
    }
}

impl Drop for DStorageStatusArray {
    fn drop(&mut self) {
        unsafe { com_release(self.ptr) };
    }
}

pub struct DStorageQueue {
    ptr: *mut c_void,
}

/// Parameters for a file-to-GPU-buffer DirectStorage read request.
pub struct FileToBufferRequest<'a> {
    pub file: &'a DStorageFile,
    pub file_offset: u64,
    pub source_size: u32,
    pub dest_buffer: &'a ID3D12Resource,
    pub dest_offset: u64,
    pub uncompressed_size: u32,
    pub compression_format: u8,
    pub cancellation_tag: u64,
}

impl DStorageQueue {
    pub fn get_compression_support(&self, format: u8) -> u32 {
        let v = unsafe { vtbl::<IDStorageQueue2Vtbl>(self.ptr) };
        unsafe { (v.get_compression_support)(self.ptr, format) }
    }

    pub fn enqueue_file_to_buffer(&self, params: &FileToBufferRequest<'_>) {
        let req = DStorageRequest {
            options: DStorageRequestOptions::file_to_buffer(params.compression_format),
            source: DStorageSource {
                file: DStorageSourceFile {
                    source: params.file.as_raw(),
                    offset: params.file_offset,
                    size: params.source_size,
                    _pad: 0,
                },
            },
            destination: DStorageDestination {
                buffer: DStorageDestinationBuffer {
                    resource: params.dest_buffer.as_raw(),
                    offset: params.dest_offset,
                    size: params.uncompressed_size,
                    _pad: 0,
                },
            },
            uncompressed_size: params.uncompressed_size,
            _pad_after_uncompressed: 0,
            cancellation_tag: params.cancellation_tag,
            name: std::ptr::null(),
        };
        let v = unsafe { vtbl::<IDStorageQueue2Vtbl>(self.ptr) };
        unsafe { (v.enqueue_request)(self.ptr, &req) };
    }

    pub fn enqueue_status(&self, status: &DStorageStatusArray, index: u32) {
        let v = unsafe { vtbl::<IDStorageQueue2Vtbl>(self.ptr) };
        unsafe { (v.enqueue_status)(self.ptr, status.as_raw(), index) };
    }

    pub fn enqueue_signal(&self, fence: &ID3D12Fence, value: u64) {
        let v = unsafe { vtbl::<IDStorageQueue2Vtbl>(self.ptr) };
        unsafe { (v.enqueue_signal)(self.ptr, fence.as_raw(), value) };
    }

    pub fn submit(&self) {
        let v = unsafe { vtbl::<IDStorageQueue2Vtbl>(self.ptr) };
        unsafe { (v.submit)(self.ptr) };
    }

    pub fn cancel_requests_with_tag(&self, mask: u64, value: u64) {
        let v = unsafe { vtbl::<IDStorageQueue2Vtbl>(self.ptr) };
        unsafe { (v.cancel_requests_with_tag)(self.ptr, mask, value) };
    }

    pub fn retrieve_error_record(&self) -> DStorageErrorRecord {
        let mut rec = DStorageErrorRecord::default();
        let v = unsafe { vtbl::<IDStorageQueue2Vtbl>(self.ptr) };
        unsafe { (v.retrieve_error_record)(self.ptr, &mut rec) };
        rec
    }

    pub fn query(&self) -> DStorageQueueInfo {
        let mut info = DStorageQueueInfo {
            desc: DStorageQueueDesc {
                source_type: 0,
                capacity: 0,
                priority: 0,
                _pad: [0; 5],
                name: std::ptr::null(),
                device: std::ptr::null_mut(),
            },
            empty_slot_count: 0,
            request_count_until_auto_submit: 0,
            _pad: 0,
        };
        let v = unsafe { vtbl::<IDStorageQueue2Vtbl>(self.ptr) };
        unsafe { (v.query)(self.ptr, &mut info) };
        info
    }
}

impl Drop for DStorageQueue {
    fn drop(&mut self) {
        unsafe {
            let v = vtbl::<IDStorageQueue2Vtbl>(self.ptr);
            (v.close)(self.ptr);
            com_release(self.ptr);
        }
    }
}

/// Real Microsoft GDeflate CPU compressor/decompressor backed by
/// `DStorageCreateCompressionCodec(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE)`.
pub struct GDeflateCodec {
    ptr: *mut c_void,
    level: i32,
}

impl GDeflateCodec {
    pub fn new(config: &ProbeConfig, num_threads: u32, level: i32) -> Result<Self> {
        let dll = ensure_global_dll(config).map_err(|e| anyhow!(e))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            (dll.create_codec)(
                DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
                num_threads,
                &IID_IDSTORAGE_COMPRESSION_CODEC,
                &mut raw,
            )
        };
        check_hr(hr, "DStorageCreateCompressionCodec(GDEFLATE)")?;
        ensure!(
            !raw.is_null(),
            "DStorageCreateCompressionCodec returned null"
        );
        Ok(Self { ptr: raw, level })
    }

    pub fn compress_bound(&self, uncompressed_size: usize) -> usize {
        let v = unsafe { vtbl::<IDStorageCompressionCodecVtbl>(self.ptr) };
        unsafe { (v.compress_buffer_bound)(self.ptr, uncompressed_size) }
    }
}

impl BlockCompressor for GDeflateCodec {
    fn kind(&self) -> PackCompression {
        PackCompression::GDeflate
    }

    fn compress(&self, input: &[u8]) -> Result<Vec<u8>> {
        let bound = self.compress_bound(input.len());
        let mut out = vec![0u8; bound];
        let mut written: usize = 0;
        let v = unsafe { vtbl::<IDStorageCompressionCodecVtbl>(self.ptr) };
        let hr = unsafe {
            (v.compress_buffer)(
                self.ptr,
                input.as_ptr().cast(),
                input.len(),
                self.level,
                out.as_mut_ptr().cast(),
                out.len(),
                &mut written,
            )
        };
        check_hr(hr, "IDStorageCompressionCodec::CompressBuffer(GDEFLATE)")?;
        out.truncate(written);
        Ok(out)
    }

    fn decompress(&self, input: &[u8], expected_uncompressed_len: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; expected_uncompressed_len];
        let mut written: usize = 0;
        let v = unsafe { vtbl::<IDStorageCompressionCodecVtbl>(self.ptr) };
        let hr = unsafe {
            (v.decompress_buffer)(
                self.ptr,
                input.as_ptr().cast(),
                input.len(),
                out.as_mut_ptr().cast(),
                out.len(),
                &mut written,
            )
        };
        check_hr(hr, "IDStorageCompressionCodec::DecompressBuffer(GDEFLATE)")?;
        ensure!(
            written == expected_uncompressed_len,
            "GDeflate decompressed length mismatch: expected {expected_uncompressed_len}, got {written}"
        );
        Ok(out)
    }
}

impl Drop for GDeflateCodec {
    fn drop(&mut self) {
        unsafe { com_release(self.ptr) };
    }
}

// ---------------------------------------------------------------------------
// Honest Capability Probe Report
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DirectStorageProbeReport {
    pub adapter_name: String,
    pub adapter_luid: String,
    pub is_software_adapter: bool,
    pub dll_loaded: bool,
    pub dll_path: Option<String>,
    pub core_dll_path: Option<String>,
    pub factory_ready: bool,
    pub file_queue_ready: bool,
    pub gdeflate_codec_ready: bool,
    pub compression_support_bits: u32,
    pub compression_support_labels: Vec<String>,
    pub gdeflate_gpu_optimized: bool,
    pub gdeflate_gpu_fallback_shader: bool,
    pub gdeflate_cpu_fallback: bool,
    pub uses_compute_queue: bool,
    pub uses_copy_queue: bool,
    /// True ONLY when DirectStorage actually executes GDeflate decompression on the GPU.
    pub gpu_decompression_active: bool,
    /// Explicitly populated whenever DirectStorage or GPU decompression is NOT active.
    pub fallback_reason: Option<String>,
}

pub fn decode_compression_support(bits: u32) -> Vec<String> {
    let mut labels = Vec::new();
    if bits == DSTORAGE_COMPRESSION_SUPPORT_NONE {
        labels.push("NONE".into());
        return labels;
    }
    if bits & DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED != 0 {
        labels.push("GPU_OPTIMIZED".into());
    }
    if bits & DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK != 0 {
        labels.push("GPU_FALLBACK".into());
    }
    if bits & DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK != 0 {
        labels.push("CPU_FALLBACK".into());
    }
    if bits & DSTORAGE_COMPRESSION_SUPPORT_USES_COMPUTE_QUEUE != 0 {
        labels.push("USES_COMPUTE_QUEUE".into());
    }
    if bits & DSTORAGE_COMPRESSION_SUPPORT_USES_COPY_QUEUE != 0 {
        labels.push("USES_COPY_QUEUE".into());
    }
    labels
}

/// Probe DirectStorage 1.4.0 and real GDeflate GPU decompression support on `dx12`.
pub fn probe_directstorage(dx12: &EvalDx12, config: &ProbeConfig) -> DirectStorageProbeReport {
    let mut report = DirectStorageProbeReport {
        adapter_name: dx12.adapter.name.clone(),
        adapter_luid: dx12.adapter.luid.clone(),
        is_software_adapter: dx12.adapter.is_software,
        dll_loaded: false,
        dll_path: None,
        core_dll_path: None,
        factory_ready: false,
        file_queue_ready: false,
        gdeflate_codec_ready: false,
        compression_support_bits: 0,
        compression_support_labels: vec!["NONE".into()],
        gdeflate_gpu_optimized: false,
        gdeflate_gpu_fallback_shader: false,
        gdeflate_cpu_fallback: false,
        uses_compute_queue: false,
        uses_copy_queue: false,
        gpu_decompression_active: false,
        fallback_reason: None,
    };

    let (factory, dll_path, core_path) = match DStorageFactory::open(config) {
        Ok(v) => v,
        Err(err) => {
            report.fallback_reason = Some(format!("DirectStorage unavailable: {err}"));
            return report;
        }
    };

    report.dll_loaded = true;
    report.dll_path = Some(dll_path.display().to_string());
    report.core_dll_path = core_path.map(|p| p.display().to_string());
    report.factory_ready = true;

    report.gdeflate_codec_ready =
        GDeflateCodec::new(config, 1, DSTORAGE_COMPRESSION_DEFAULT).is_ok();

    let queue = match factory.create_file_queue(
        &dx12.device,
        DSTORAGE_MIN_QUEUE_CAPACITY,
        DSTORAGE_PRIORITY_NORMAL,
        "VectisM17::ProbeQueue",
    ) {
        Ok(q) => q,
        Err(err) => {
            report.fallback_reason = Some(format!(
                "DirectStorage file queue creation failed on {}: {err}",
                dx12.adapter.name
            ));
            return report;
        }
    };

    report.file_queue_ready = true;
    let bits = queue.get_compression_support(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE);
    report.compression_support_bits = bits;
    report.compression_support_labels = decode_compression_support(bits);
    report.gdeflate_gpu_optimized = (bits & DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED) != 0;
    report.gdeflate_gpu_fallback_shader = (bits & DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK) != 0;
    report.gdeflate_cpu_fallback = (bits & DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK) != 0;
    report.uses_compute_queue = (bits & DSTORAGE_COMPRESSION_SUPPORT_USES_COMPUTE_QUEUE) != 0;
    report.uses_copy_queue = (bits & DSTORAGE_COMPRESSION_SUPPORT_USES_COPY_QUEUE) != 0;

    let has_gpu_path = report.gdeflate_gpu_optimized || report.gdeflate_gpu_fallback_shader;
    if dx12.adapter.is_software {
        report.gpu_decompression_active = false;
        report.fallback_reason = Some(format!(
            "software adapter '{}' does not qualify as hardware GPU decompression (DirectStorage reported {:?})",
            dx12.adapter.name, report.compression_support_labels
        ));
    } else if has_gpu_path && !report.gdeflate_cpu_fallback {
        report.gpu_decompression_active = true;
    } else {
        report.gpu_decompression_active = false;
        report.fallback_reason = Some(format!(
            "DirectStorage did not select GPU decompression on '{}' (GetCompressionSupport(GDEFLATE) = 0x{bits:x} {:?})",
            dx12.adapter.name, report.compression_support_labels
        ));
    }

    report
}

#[cfg(test)]
mod abi_tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    /// Exact ABI checks against `cl.exe` measurements on `dstorage.h` (SDK 1.4.0 x64).
    #[test]
    fn dstorage_1_4_msvc_x64_abi_exact() {
        assert_eq!(size_of::<DStorageQueueDesc>(), 32);
        assert_eq!(align_of::<DStorageQueueDesc>(), 8);
        assert_eq!(offset_of!(DStorageQueueDesc, source_type), 0);
        assert_eq!(offset_of!(DStorageQueueDesc, capacity), 8);
        assert_eq!(offset_of!(DStorageQueueDesc, priority), 10);
        assert_eq!(offset_of!(DStorageQueueDesc, name), 16);
        assert_eq!(offset_of!(DStorageQueueDesc, device), 24);

        assert_eq!(size_of::<DStorageQueueInfo>(), 40);
        assert_eq!(offset_of!(DStorageQueueInfo, empty_slot_count), 32);
        assert_eq!(
            offset_of!(DStorageQueueInfo, request_count_until_auto_submit),
            34
        );

        assert_eq!(size_of::<DStorageRequestOptions>(), 16);
        assert_eq!(size_of::<DStorageSourceFile>(), 24);
        assert_eq!(size_of::<DStorageSource>(), 24);
        assert_eq!(size_of::<DStorageDestinationBuffer>(), 24);
        assert_eq!(size_of::<DStorageDestination>(), 40);

        assert_eq!(size_of::<DStorageRequest>(), 104);
        assert_eq!(align_of::<DStorageRequest>(), 8);
        assert_eq!(offset_of!(DStorageRequest, options), 0);
        assert_eq!(offset_of!(DStorageRequest, source), 16);
        assert_eq!(offset_of!(DStorageRequest, destination), 40);
        assert_eq!(offset_of!(DStorageRequest, uncompressed_size), 80);
        assert_eq!(offset_of!(DStorageRequest, cancellation_tag), 88);
        assert_eq!(offset_of!(DStorageRequest, name), 96);

        assert_eq!(size_of::<DStorageErrorRecord>(), 704);
        assert_eq!(offset_of!(DStorageErrorRecord, failure_count), 0);
        assert_eq!(offset_of!(DStorageErrorRecord, first_hresult), 8);
        assert_eq!(offset_of!(DStorageErrorRecord, first_command_type), 12);

        assert_eq!(size_of::<DStorageConfiguration1>(), 32);
    }
}
