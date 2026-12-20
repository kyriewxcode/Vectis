//! Minimal standalone Direct3D 12 device, graphics queue, dual-fence
//! synchronization (storage fence + graphics fence), and GPU readback helper
//! for M17 storage evaluation.

use anyhow::{anyhow, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, IDXGIAdapter1, IDXGIFactory4, DXGI_ADAPTER_FLAG,
    DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

use crate::page::PAGE_BYTES;
use crate::tracker::DualFence;

/// Adapter selection mode for M17 benchmarks and fallback tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdapterPreference {
    /// Prefer the highest-VRAM discrete hardware adapter (e.g., RTX 5080).
    Hardware,
    /// Explicitly select the Windows WARP software rasterizer (tests fallback paths).
    Warp,
    /// Match a specific adapter LUID formatted as `high:low` hex (e.g. `00000000:00012345`).
    Luid(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdapterSummary {
    pub name: String,
    pub luid: String,
    pub dedicated_video_memory_bytes: u64,
    pub is_software: bool,
}

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(Some(0)).collect()
}

pub fn set_d3d_name<T: Interface>(obj: &T, name: &str) {
    if let Ok(d3d_obj) = obj.cast::<ID3D12Object>() {
        let wide = to_wide_null(name);
        unsafe {
            let _ = d3d_obj.SetName(PCWSTR(wide.as_ptr()));
        }
    }
}

fn format_luid(high: i32, low: u32) -> String {
    format!("{:08x}:{:08x}", high as u32, low)
}

fn adapter_summary(adapter: &IDXGIAdapter1) -> Result<AdapterSummary> {
    let desc = unsafe { adapter.GetDesc1() }?;
    let end = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    let name = String::from_utf16_lossy(&desc.Description[..end]);
    let is_software = (DXGI_ADAPTER_FLAG(desc.Flags as i32) & DXGI_ADAPTER_FLAG_SOFTWARE).0 != 0;
    Ok(AdapterSummary {
        name,
        luid: format_luid(desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart),
        dedicated_video_memory_bytes: desc.DedicatedVideoMemory as u64,
        is_software,
    })
}

pub fn select_adapter(pref: &AdapterPreference) -> Result<(IDXGIAdapter1, AdapterSummary)> {
    let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }
        .context("CreateDXGIFactory2")?;

    if *pref == AdapterPreference::Warp {
        let warp: IDXGIAdapter1 =
            unsafe { factory.EnumWarpAdapter() }.context("EnumWarpAdapter")?;
        let summary = adapter_summary(&warp)?;
        return Ok((warp, summary));
    }

    let mut best: Option<(IDXGIAdapter1, AdapterSummary)> = None;
    let mut index = 0u32;
    loop {
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(a) => a,
            Err(_) => break,
        };
        index += 1;
        let summary = match adapter_summary(&adapter) {
            Ok(s) => s,
            Err(_) => continue,
        };
        match pref {
            AdapterPreference::Luid(target) => {
                if summary.luid.eq_ignore_ascii_case(target) {
                    return Ok((adapter, summary));
                }
            }
            AdapterPreference::Hardware => {
                if summary.is_software {
                    continue;
                }
                let replace = best.as_ref().is_none_or(|(_, cur)| {
                    summary.dedicated_video_memory_bytes > cur.dedicated_video_memory_bytes
                });
                if replace {
                    best = Some((adapter, summary));
                }
            }
            AdapterPreference::Warp => unreachable!(),
        }
    }

    best.ok_or_else(|| anyhow!("no matching DXGI adapter found for {pref:?}"))
}

pub fn buffer_desc(bytes: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes.max(4),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    }
}

pub fn heap_props(heap_type: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    }
}

/// Gate that pauses the DX12 direct/graphics queue until released (mirrors
/// `Renderer::hold()` in `crates/vectis-rhi-dx12/src/city/mod.rs`).
pub struct GpuQueueGate {
    gate: ID3D12Fence,
    released: bool,
}

impl GpuQueueGate {
    pub fn release(mut self) -> Result<()> {
        unsafe { self.gate.Signal(1) }?;
        self.released = true;
        Ok(())
    }
}

impl Drop for GpuQueueGate {
    fn drop(&mut self) {
        if !self.released {
            let _ = unsafe { self.gate.Signal(1) };
        }
    }
}

/// Standalone DX12 context with dedicated storage & graphics fences.
pub struct EvalDx12 {
    pub adapter: AdapterSummary,
    pub device: ID3D12Device,
    pub graphics_queue: ID3D12CommandQueue,
    pub graphics_fence: ID3D12Fence,
    pub storage_fence: ID3D12Fence,
    graphics_fence_value: u64,
    storage_fence_value: u64,
    fence_event: HANDLE,
    cmd_allocator: ID3D12CommandAllocator,
    cmd_list: ID3D12GraphicsCommandList,
}

impl EvalDx12 {
    pub fn new(pref: &AdapterPreference) -> Result<Self> {
        let (adapter, summary) = select_adapter(pref)?;
        let mut device_opt: Option<ID3D12Device> = None;
        unsafe {
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device_opt)
                .with_context(|| format!("D3D12CreateDevice on {}", summary.name))?;
        }
        let device = device_opt.context("D3D12CreateDevice returned null")?;
        set_d3d_name(&device, "VectisM17::Device");

        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
            Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
            NodeMask: 0,
        };
        let graphics_queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&queue_desc) }
            .context("CreateCommandQueue(DIRECT)")?;
        set_d3d_name(&graphics_queue, "VectisM17::GraphicsQueue");

        let graphics_fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
            .context("CreateFence(graphics)")?;
        set_d3d_name(&graphics_fence, "VectisM17::GraphicsFence");

        let storage_fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
            .context("CreateFence(storage)")?;
        set_d3d_name(&storage_fence, "VectisM17::StorageFence");

        let fence_event =
            unsafe { CreateEventW(None, false, false, PCWSTR::null()) }.context("CreateEventW")?;

        let cmd_allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
                .context("CreateCommandAllocator")?;
        let cmd_list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &cmd_allocator, None)
        }
        .context("CreateCommandList")?;
        unsafe { cmd_list.Close() }?;

        Ok(Self {
            adapter: summary,
            device,
            graphics_queue,
            graphics_fence,
            storage_fence,
            graphics_fence_value: 0,
            storage_fence_value: 0,
            fence_event,
            cmd_allocator,
            cmd_list,
        })
    }

    pub fn next_storage_fence(&mut self) -> u64 {
        self.storage_fence_value += 1;
        self.storage_fence_value
    }

    pub fn current_submitted(&self) -> DualFence {
        DualFence::new(self.storage_fence_value, self.graphics_fence_value)
    }

    pub fn completed_fences(&self) -> DualFence {
        unsafe {
            DualFence::new(
                self.storage_fence.GetCompletedValue(),
                self.graphics_fence.GetCompletedValue(),
            )
        }
    }

    /// Signal the storage fence directly from CPU (for non-DirectStorage paths
    /// that already wrote into a mapped upload buffer).
    pub fn signal_storage_cpu(&mut self) -> Result<u64> {
        let val = self.next_storage_fence();
        unsafe { self.storage_fence.Signal(val) }.context("storage_fence.Signal")?;
        Ok(val)
    }

    /// Instruct the graphics queue to wait on `storage_fence >= storage_val`
    /// and then signal a new graphics fence value (cross-queue synchronization).
    pub fn graphics_wait_storage_and_signal(&mut self, storage_val: u64) -> Result<u64> {
        if storage_val > 0 {
            unsafe { self.graphics_queue.Wait(&self.storage_fence, storage_val) }
                .context("graphics_queue.Wait(storage_fence)")?;
        }
        self.graphics_fence_value += 1;
        let gfx_val = self.graphics_fence_value;
        unsafe { self.graphics_queue.Signal(&self.graphics_fence, gfx_val) }
            .context("graphics_queue.Signal")?;
        Ok(gfx_val)
    }

    pub fn wait_storage(&self, target: u64, timeout_ms: u32) -> Result<()> {
        wait_fence(
            &self.device,
            &self.storage_fence,
            self.fence_event,
            target,
            timeout_ms,
        )
    }

    pub fn wait_graphics(&self, target: u64, timeout_ms: u32) -> Result<()> {
        wait_fence(
            &self.device,
            &self.graphics_fence,
            self.fence_event,
            target,
            timeout_ms,
        )
    }

    pub fn flush_all(&self) -> Result<()> {
        self.wait_storage(self.storage_fence_value, 30_000)?;
        self.wait_graphics(self.graphics_fence_value, 30_000)?;
        Ok(())
    }

    /// Hold the graphics queue behind an unsignaled gate fence so callers can
    /// verify that in-flight resources are NOT recycled prematurely.
    pub fn hold_graphics_queue(&self) -> Result<GpuQueueGate> {
        let gate: ID3D12Fence = unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }?;
        unsafe { self.graphics_queue.Wait(&gate, 1) }?;
        Ok(GpuQueueGate {
            gate,
            released: false,
        })
    }

    /// Aligned allocation footprint reported by D3D12 (64 KiB for committed meshlet pages).
    pub fn allocation_size(&self, resource: &ID3D12Resource) -> u64 {
        let desc = unsafe { resource.GetDesc() };
        unsafe {
            self.device
                .GetResourceAllocationInfo(0, &[desc])
                .SizeInBytes
        }
    }

    /// Allocate a committed `UPLOAD` heap buffer populated with `data`, matching
    /// `crates/vectis-rhi-dx12/src/city/mesh.rs::load` (64 KiB alignment).
    pub fn create_upload_buffer(&self, data: &[u8], name: &str) -> Result<ID3D12Resource> {
        ensure!(!data.is_empty(), "cannot create empty upload buffer");
        let desc = buffer_desc(data.len() as u64);
        let props = heap_props(D3D12_HEAP_TYPE_UPLOAD);
        let mut resource: Option<ID3D12Resource> = None;
        unsafe {
            self.device.CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut resource,
            )
        }
        .with_context(|| format!("CreateCommittedResource(UPLOAD, {name})"))?;
        let resource = resource.context("null upload resource")?;
        set_d3d_name(&resource, name);

        let mut mapped = std::ptr::null_mut();
        let read_range = D3D12_RANGE { Begin: 0, End: 0 };
        unsafe {
            resource.Map(0, Some(&read_range), Some(&mut mapped))?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), data.len());
            resource.Unmap(0, None);
        }
        Ok(resource)
    }

    /// Allocate a committed `DEFAULT` heap buffer in `D3D12_RESOURCE_STATE_COMMON`
    /// as required for DirectStorage GPU destinations (uncompressed or GDeflate).
    pub fn create_default_buffer(&self, byte_size: u64, name: &str) -> Result<ID3D12Resource> {
        ensure!(byte_size > 0, "cannot create empty default buffer");
        let desc = buffer_desc(byte_size);
        let props = heap_props(D3D12_HEAP_TYPE_DEFAULT);
        let mut resource: Option<ID3D12Resource> = None;
        unsafe {
            self.device.CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut resource,
            )
        }
        .with_context(|| format!("CreateCommittedResource(DEFAULT, {name})"))?;
        let resource = resource.context("null default resource")?;
        set_d3d_name(&resource, name);
        Ok(resource)
    }

    /// Read back `byte_len` bytes from any GPU buffer (UPLOAD or DEFAULT/COMMON)
    /// into CPU memory for strict byte-for-byte verification.
    pub fn readback_buffer(
        &mut self,
        src: &ID3D12Resource,
        byte_len: usize,
        wait_storage_fence: Option<u64>,
    ) -> Result<Vec<u8>> {
        let external = wait_storage_fence
            .filter(|&v| v > 0)
            .map(|v| (self.storage_fence.clone(), v));
        self.readback_buffer_with_fence(src, byte_len, external.as_ref().map(|(f, v)| (f, *v)))
    }

    /// Read back `byte_len` bytes after optionally waiting on an external
    /// storage fence (such as `MeshPageBatch::storage_fence`).
    pub fn readback_buffer_with_fence(
        &mut self,
        src: &ID3D12Resource,
        byte_len: usize,
        wait_fence: Option<(&ID3D12Fence, u64)>,
    ) -> Result<Vec<u8>> {
        ensure!(
            byte_len > 0 && byte_len <= PAGE_BYTES,
            "invalid readback len {byte_len}"
        );
        // Wait for any previous command list using our single allocator before reset.
        self.wait_graphics(self.graphics_fence_value, 30_000)?;

        let desc = buffer_desc(byte_len as u64);
        let props = heap_props(D3D12_HEAP_TYPE_READBACK);
        let mut readback: Option<ID3D12Resource> = None;
        unsafe {
            self.device.CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
        }
        .context("CreateCommittedResource(READBACK)")?;
        let readback = readback.context("null readback buffer")?;

        if let Some((fence, val)) = wait_fence {
            if val > 0 {
                unsafe { self.graphics_queue.Wait(fence, val) }
                    .context("graphics_queue.Wait before readback")?;
            }
        }

        unsafe {
            self.cmd_allocator.Reset()?;
            self.cmd_list.Reset(&self.cmd_allocator, None)?;
            self.cmd_list
                .CopyBufferRegion(&readback, 0, src, 0, byte_len as u64);
            self.cmd_list.Close()?;
        }

        let base: ID3D12CommandList = self.cmd_list.cast()?;
        self.graphics_fence_value += 1;
        let target = self.graphics_fence_value;
        unsafe {
            self.graphics_queue.ExecuteCommandLists(&[Some(base)]);
            self.graphics_queue.Signal(&self.graphics_fence, target)?;
        }
        self.wait_graphics(target, 30_000)?;

        let mut out = vec![0u8; byte_len];
        let mut mapped = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: byte_len,
        };
        let empty = D3D12_RANGE { Begin: 0, End: 0 };
        unsafe {
            readback.Map(0, Some(&range), Some(&mut mapped))?;
            std::ptr::copy_nonoverlapping(mapped.cast::<u8>(), out.as_mut_ptr(), byte_len);
            readback.Unmap(0, Some(&empty));
        }
        Ok(out)
    }
}

impl Drop for EvalDx12 {
    fn drop(&mut self) {
        let _ = self.flush_all();
        unsafe {
            if !self.fence_event.is_invalid() && !self.fence_event.0.is_null() {
                let _ = CloseHandle(self.fence_event);
            }
        }
    }
}

fn wait_fence(
    device: &ID3D12Device,
    fence: &ID3D12Fence,
    event: HANDLE,
    target: u64,
    timeout_ms: u32,
) -> Result<()> {
    unsafe {
        if fence.GetCompletedValue() < target {
            fence
                .SetEventOnCompletion(target, event)
                .context("SetEventOnCompletion")?;
            let status = WaitForSingleObject(event, timeout_ms);
            ensure!(
                status == WAIT_OBJECT_0 && fence.GetCompletedValue() >= target,
                "timeout waiting for D3D12 fence {target} (completed={}, status={status:?})",
                fence.GetCompletedValue()
            );
        }
        device
            .GetDeviceRemovedReason()
            .context("D3D12 device removed")?;
    }
    Ok(())
}
