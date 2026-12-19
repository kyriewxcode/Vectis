//! Direct3D 12 device wrapper, Debug Layer, DRED diagnostics, and Fence synchronization.

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;

use vectis_protocol::{AdapterInfo, DredReport, ErrorCode, ProtocolError};
use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::IDXGIAdapter1;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

/// Convert a Rust `&str` to a null-terminated UTF-16 buffer for Win32/D3D12 object naming.
pub fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(Some(0)).collect()
}

/// Assign a human-readable debug name to any D3D12 object for PIX & DRED breadcrumbs.
pub fn set_d3d_name<T: Interface>(obj: &T, name: &str) {
    if let Ok(d3d_obj) = obj.cast::<ID3D12Object>() {
        let wide = to_wide_null(name);
        unsafe {
            let _ = d3d_obj.SetName(PCWSTR(wide.as_ptr()));
        }
    }
}

/// Enable D3D12 Debug Layer, optional GPU-Based Validation, and DRED auto-breadcrumbs/page-faults.
/// Must be called before `D3D12CreateDevice`.
pub fn configure_debug_and_dred(enable_debug_layer: bool, enable_gbv: bool) {
    unsafe {
        if enable_debug_layer {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok() {
                if let Some(debug) = debug {
                    debug.EnableDebugLayer();
                    if enable_gbv {
                        if let Ok(debug1) = debug.cast::<ID3D12Debug1>() {
                            debug1.SetEnableGPUBasedValidation(true);
                        }
                    }
                }
            }
        }

        let mut dred_settings: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
        if D3D12GetDebugInterface(&mut dred_settings).is_ok() {
            if let Some(dred) = dred_settings {
                dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
        }
    }
}

/// Managed Direct3D 12 device, direct command queue, and CPU/GPU fence primitive.
pub struct Dx12Context {
    pub adapter_info: AdapterInfo,
    pub device: ID3D12Device,
    pub queue: ID3D12CommandQueue,
    pub fence: ID3D12Fence,
    pub fence_value: u64,
    fence_event: HANDLE,
    info_queue: Option<ID3D12InfoQueue>,
}

impl Dx12Context {
    pub fn new(
        adapter: &IDXGIAdapter1,
        adapter_info: AdapterInfo,
        enable_debug_layer: bool,
        enable_gbv: bool,
    ) -> Result<Self, ProtocolError> {
        vectis_protocol::validate_debug_flags(enable_debug_layer, enable_gbv)?;
        configure_debug_and_dred(enable_debug_layer, enable_gbv);

        let mut device_opt: Option<ID3D12Device> = None;
        unsafe {
            D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut device_opt).map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!(
                        "D3D12CreateDevice failed on '{}' (LUID {}): {e}",
                        adapter_info.name, adapter_info.luid
                    ),
                )
            })?;
        }
        let device = device_opt.ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::Dx12Error,
                "D3D12CreateDevice succeeded but returned null device",
            )
        })?;
        set_d3d_name(&device, "Vectis::Device");

        let info_queue = if enable_debug_layer {
            device.cast::<ID3D12InfoQueue>().ok()
        } else {
            None
        };

        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
            Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
            NodeMask: 0,
        };
        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&queue_desc).map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("CreateCommandQueue(DIRECT) failed: {e}"),
                )
            })?
        };
        set_d3d_name(&queue, "Vectis::DirectQueue");

        let fence: ID3D12Fence = unsafe {
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| {
                ProtocolError::new(ErrorCode::Dx12Error, format!("CreateFence failed: {e}"))
            })?
        };
        set_d3d_name(&fence, "Vectis::MainFence");

        let fence_event = unsafe {
            CreateEventW(None, false, false, PCWSTR::null()).map_err(|e| {
                ProtocolError::new(ErrorCode::Dx12Error, format!("CreateEventW failed: {e}"))
            })?
        };

        Ok(Self {
            adapter_info,
            device,
            queue,
            fence,
            fence_value: 0,
            fence_event,
            info_queue,
        })
    }

    /// Execute a closed command list and block until the GPU reaches the signaled fence value.
    pub fn execute_and_wait(
        &mut self,
        cmd_list: &ID3D12GraphicsCommandList,
    ) -> Result<(), ProtocolError> {
        let base_list: ID3D12CommandList = cmd_list.cast().map_err(|e| {
            ProtocolError::new(
                ErrorCode::Dx12Error,
                format!("cast ID3D12CommandList failed: {e}"),
            )
        })?;

        self.fence_value += 1;
        let target = self.fence_value;

        unsafe {
            self.queue.ExecuteCommandLists(&[Some(base_list)]);
            if let Err(e) = self.queue.Signal(&self.fence, target) {
                return Err(self.classify_dx12_error("CommandQueue::Signal failed", e));
            }
            if self.fence.GetCompletedValue() < target {
                if let Err(e) = self.fence.SetEventOnCompletion(target, self.fence_event) {
                    return Err(self.classify_dx12_error("Fence::SetEventOnCompletion failed", e));
                }
                let wait = WaitForSingleObject(self.fence_event, INFINITE);
                if wait != WAIT_OBJECT_0 {
                    return Err(ProtocolError::new(
                        ErrorCode::Dx12Error,
                        format!("WaitForSingleObject returned unexpected status: {:?}", wait),
                    ));
                }
            }
        }

        // Verify device health after fence completion.
        let reason = unsafe { self.device.GetDeviceRemovedReason() };
        if reason.is_err() {
            let dred = self.collect_dred_report();
            return Err(ProtocolError::new(
                ErrorCode::DeviceRemoved,
                format!(
                    "DX12 device removed after GPU submission (reason {})",
                    dred.device_removed_reason_hex
                ),
            )
            .with_dred(dred));
        }

        Ok(())
    }

    /// Classify a DX12 call error, attaching a structured DRED report if the device was removed.
    pub fn classify_dx12_error(&self, context: &str, err: windows::core::Error) -> ProtocolError {
        let reason = unsafe { self.device.GetDeviceRemovedReason() };
        if reason.is_err() {
            let dred = self.collect_dred_report();
            ProtocolError::new(
                ErrorCode::DeviceRemoved,
                format!(
                    "{context}: {err} (device removed: {})",
                    dred.device_removed_reason_hex
                ),
            )
            .with_dred(dred)
        } else {
            ProtocolError::new(ErrorCode::Dx12Error, format!("{context}: {err}"))
        }
    }

    /// Drain all Error, Corruption, and Warning messages from the DX12 Debug Layer InfoQueue.
    pub fn debug_active(&self) -> bool {
        self.info_queue.is_some()
    }

    pub fn wait_until(&self, target: u64, timeout_ms: u32) -> Result<(), ProtocolError> {
        unsafe {
            if self.fence.GetCompletedValue() < target {
                self.fence
                    .SetEventOnCompletion(target, self.fence_event)
                    .map_err(|e| self.classify_dx12_error("Fence::SetEventOnCompletion", e))?;
                let status = WaitForSingleObject(self.fence_event, timeout_ms);
                if status != WAIT_OBJECT_0 || self.fence.GetCompletedValue() < target {
                    return Err(ProtocolError::new(
                        ErrorCode::Dx12Error,
                        format!("timeout waiting for fence {target}, status {status:?}"),
                    ));
                }
            }
            self.device
                .GetDeviceRemovedReason()
                .map_err(|e| self.classify_dx12_error("frame submission", e))
        }
    }

    pub fn drain_debug_messages(&self) -> Vec<String> {
        let Some(ref iq) = self.info_queue else {
            return Vec::new();
        };

        let mut messages = Vec::new();
        unsafe {
            let count = iq.GetNumStoredMessages();
            for i in 0..count {
                let mut len: usize = 0;
                if iq.GetMessage(i, None, &mut len).is_err() || len == 0 {
                    continue;
                }
                let mut buf = vec![0u8; len];
                let msg_ptr = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
                if iq.GetMessage(i, Some(msg_ptr), &mut len).is_err() {
                    continue;
                }
                let msg = &*msg_ptr;
                let severity = match msg.Severity {
                    D3D12_MESSAGE_SEVERITY_CORRUPTION => "CORRUPTION",
                    D3D12_MESSAGE_SEVERITY_ERROR => "ERROR",
                    D3D12_MESSAGE_SEVERITY_WARNING => "WARNING",
                    _ => continue,
                };
                let desc = if !msg.pDescription.is_null() && msg.DescriptionByteLength > 0 {
                    let slice =
                        std::slice::from_raw_parts(msg.pDescription, msg.DescriptionByteLength);
                    let trimmed = slice.strip_suffix(&[0]).unwrap_or(slice);
                    String::from_utf8_lossy(trimmed).into_owned()
                } else {
                    String::from("<empty>")
                };
                messages.push(format!("[{severity} id={}] {desc}", msg.ID.0));
            }
            iq.ClearStoredMessages();
        }
        messages
    }

    /// Collect DRED auto-breadcrumbs and page-fault diagnostics, separating observed clues
    /// from confirmed causes.
    pub fn collect_dred_report(&self) -> DredReport {
        let reason_hr = unsafe { self.device.GetDeviceRemovedReason() };
        let reason_code = match reason_hr {
            Ok(()) => 0u32,
            Err(ref e) => e.code().0 as u32,
        };

        let mut recent_completed_ops = Vec::new();
        let mut suspected_pass = None;
        let mut page_fault_va_hex = None;
        let mut clues = Vec::new();

        if let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData>() {
            unsafe {
                if let Ok(breadcrumbs) = dred.GetAutoBreadcrumbsOutput() {
                    let mut node = breadcrumbs.pHeadAutoBreadcrumbNode;
                    while !node.is_null() {
                        let n = &*node;
                        let list_name = read_optional_pwstr(n.pCommandListDebugNameW)
                            .unwrap_or_else(|| "<unnamed-cmdlist>".to_string());
                        let last_val = if !n.pLastBreadcrumbValue.is_null() {
                            *n.pLastBreadcrumbValue
                        } else {
                            0
                        };
                        clues.push(format!(
                            "breadcrumb node '{list_name}': completed {last_val}/{} ops",
                            n.BreadcrumbCount
                        ));
                        if last_val < n.BreadcrumbCount && suspected_pass.is_none() {
                            suspected_pass = Some(list_name.clone());
                        }
                        if !n.pCommandHistory.is_null() && n.BreadcrumbCount > 0 {
                            let completed_count =
                                (last_val as usize).min(n.BreadcrumbCount as usize);
                            let start = completed_count.saturating_sub(8);
                            let hist = std::slice::from_raw_parts(
                                n.pCommandHistory,
                                n.BreadcrumbCount as usize,
                            );
                            for op in &hist[start..completed_count] {
                                recent_completed_ops.push(format!("{list_name}::{:?}", op));
                            }
                        }
                        node = n.pNext;
                    }
                } else {
                    clues.push("DRED auto-breadcrumbs output unavailable".to_string());
                }

                if let Ok(pf) = dred.GetPageFaultAllocationOutput() {
                    if pf.PageFaultVA != 0 {
                        page_fault_va_hex = Some(format!("0x{:016x}", pf.PageFaultVA));
                        clues.push(format!("GPU page fault VA: 0x{:016x}", pf.PageFaultVA));
                    }
                    let mut alloc = pf.pHeadExistingAllocationNode;
                    while !alloc.is_null() {
                        let a = &*alloc;
                        if let Some(name) = read_optional_pwstr(a.ObjectNameW) {
                            clues.push(format!(
                                "existing allocation near fault: '{name}' ({:?})",
                                a.AllocationType
                            ));
                        }
                        alloc = a.pNext;
                    }
                    let mut freed = pf.pHeadRecentFreedAllocationNode;
                    while !freed.is_null() {
                        let a = &*freed;
                        if let Some(name) = read_optional_pwstr(a.ObjectNameW) {
                            clues.push(format!(
                                "recently freed allocation near fault: '{name}' ({:?})",
                                a.AllocationType
                            ));
                        }
                        freed = a.pNext;
                    }
                }
            }
        } else {
            clues.push("ID3D12DeviceRemovedExtendedData interface unavailable".to_string());
        }

        let confirmed_cause = if reason_code == 0 {
            Some("device reports S_OK (not removed)".to_string())
        } else {
            None
        };

        DredReport {
            device_removed_reason_hex: format!("0x{reason_code:08x}"),
            confirmed_cause,
            suspected_pass,
            recent_completed_ops,
            page_fault_va_hex,
            clues,
        }
    }
}

impl Drop for Dx12Context {
    fn drop(&mut self) {
        unsafe {
            if !self.fence_event.is_invalid() && !self.fence_event.0.is_null() {
                let _ = CloseHandle(self.fence_event);
            }
        }
    }
}

unsafe fn read_optional_pwstr(ptr: PCWSTR) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    unsafe { ptr.to_string().ok() }
}
