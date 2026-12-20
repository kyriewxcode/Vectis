//! Pooled `ID3D12Heap` placed-resource slot ring (`CreatePlacedResource`, 64 KiB slots).
//!
//! Eliminates per-page `CreateCommittedResource` WDDM kernel allocation latency
//! from the M17 5-way storage benchmark while enforcing strict dual-fence slot
//! retirement: a slot index is NEVER handed out again until BOTH the storage
//! queue fence and the graphics queue fence have passed its last-use values.

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::ptr::NonNull;

use windows::Win32::Graphics::Direct3D12::*;

use crate::dx12::{buffer_desc, heap_props, set_d3d_name};
use crate::page::PAGE_BYTES;

/// Resource allocation strategy compared in M17.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllocationMode {
    /// V0.2 baseline: allocate one committed `ID3D12Resource` per page load.
    #[default]
    CommittedPerPage,
    /// M17 pooled ring: pre-allocate a single `ID3D12Heap` partitioned into
    /// `capacity_slots` 64 KiB `CreatePlacedResource` slots (default 32 = 2 MiB).
    PooledPlacedHeap { capacity_slots: usize },
}

impl AllocationMode {
    /// Exact V0.2 2 MiB page budget = 32 x 64 KiB placed slots.
    pub const POOLED_2MIB: Self = Self::PooledPlacedHeap { capacity_slots: 32 };

    pub fn label(self) -> String {
        match self {
            Self::CommittedPerPage => "committed_per_page".into(),
            Self::PooledPlacedHeap { capacity_slots } => {
                format!(
                    "pooled_placed_{}slots_{}kib",
                    capacity_slots,
                    capacity_slots * 64
                )
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolHeapKind {
    Upload,
    Default,
}

/// Lease token identifying one 64 KiB slot inside a `PlacedPagePool`.
///
/// Must be routed through `DualFenceRetirement` and returned via
/// `PlacedPagePool::release` ONLY after both storage & graphics fences complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlacedSlotLease {
    pub heap: PoolHeapKind,
    pub slot_index: usize,
    pub generation: u64,
    pub byte_size: u64,
}

struct SlotEntry {
    resource: ID3D12Resource,
    /// Non-null only for `PoolHeapKind::Upload` (persistently mapped).
    mapped: Option<NonNull<u8>>,
    generation: u64,
    in_use: bool,
}

// Safety: Persistently mapped upload pointers belong exclusively to the pool and
// are only written while `in_use == true` before submission to any GPU queue.
unsafe impl Send for SlotEntry {}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct PoolStats {
    pub capacity_slots: usize,
    pub capacity_bytes: u64,
    pub in_use_slots: usize,
    pub free_slots: usize,
    pub peak_in_use_slots: usize,
    pub total_acquisitions: u64,
    pub total_reuses: u64,
}

/// Single `ID3D12Heap` partitioned into `capacity_slots` 64 KiB placed buffers.
pub struct PlacedPagePool {
    heap_kind: PoolHeapKind,
    _heap: ID3D12Heap,
    slots: Vec<SlotEntry>,
    free: VecDeque<usize>,
    next_generation: u64,
    peak_in_use_slots: usize,
    total_acquisitions: u64,
    total_reuses: u64,
    used_once_count: usize,
}

impl PlacedPagePool {
    pub fn new(
        device: &ID3D12Device,
        heap_kind: PoolHeapKind,
        capacity_slots: usize,
    ) -> Result<Self> {
        ensure!(
            capacity_slots > 0,
            "PlacedPagePool requires capacity_slots > 0"
        );
        let slot_bytes = PAGE_BYTES as u64;
        let total_bytes = (capacity_slots as u64)
            .checked_mul(slot_bytes)
            .context("placed heap size overflow")?;

        let d3d_heap_type = match heap_kind {
            PoolHeapKind::Upload => D3D12_HEAP_TYPE_UPLOAD,
            PoolHeapKind::Default => D3D12_HEAP_TYPE_DEFAULT,
        };
        let initial_state = match heap_kind {
            PoolHeapKind::Upload => D3D12_RESOURCE_STATE_GENERIC_READ,
            PoolHeapKind::Default => D3D12_RESOURCE_STATE_COMMON,
        };

        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: total_bytes,
            Properties: heap_props(d3d_heap_type),
            Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };

        let mut heap_opt: Option<ID3D12Heap> = None;
        unsafe { device.CreateHeap(&heap_desc, &mut heap_opt) }
            .with_context(|| format!("CreateHeap({heap_kind:?}, {total_bytes} bytes)"))?;
        let heap = heap_opt.context("CreateHeap returned null")?;
        set_d3d_name(&heap, &format!("VectisM17::PlacedHeap::{heap_kind:?}"));

        let desc = buffer_desc(slot_bytes);
        let mut slots = Vec::with_capacity(capacity_slots);
        let mut free = VecDeque::with_capacity(capacity_slots);

        for i in 0..capacity_slots {
            let offset = (i as u64) * slot_bytes;
            let mut res_opt: Option<ID3D12Resource> = None;
            unsafe {
                device.CreatePlacedResource(&heap, offset, &desc, initial_state, None, &mut res_opt)
            }
            .with_context(|| format!("CreatePlacedResource({heap_kind:?}, slot={i})"))?;
            let resource = res_opt.context("CreatePlacedResource returned null")?;
            set_d3d_name(
                &resource,
                &format!("VectisM17::PlacedSlot::{heap_kind:?}[{i}]"),
            );

            let mapped = if heap_kind == PoolHeapKind::Upload {
                let mut raw = std::ptr::null_mut();
                let read_range = D3D12_RANGE { Begin: 0, End: 0 };
                unsafe { resource.Map(0, Some(&read_range), Some(&mut raw)) }
                    .with_context(|| format!("Map placed upload slot {i}"))?;
                Some(NonNull::new(raw.cast::<u8>()).context("null mapped placed upload slot")?)
            } else {
                None
            };

            slots.push(SlotEntry {
                resource,
                mapped,
                generation: 0,
                in_use: false,
            });
            free.push_back(i);
        }

        Ok(Self {
            heap_kind,
            _heap: heap,
            slots,
            free,
            next_generation: 0,
            peak_in_use_slots: 0,
            total_acquisitions: 0,
            total_reuses: 0,
            used_once_count: 0,
        })
    }

    pub fn heap_kind(&self) -> PoolHeapKind {
        self.heap_kind
    }

    pub fn capacity_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn free_slots(&self) -> usize {
        self.free.len()
    }

    pub fn in_use_slots(&self) -> usize {
        self.slots.len() - self.free.len()
    }

    pub fn stats(&self) -> PoolStats {
        PoolStats {
            capacity_slots: self.slots.len(),
            capacity_bytes: (self.slots.len() as u64) * (PAGE_BYTES as u64),
            in_use_slots: self.in_use_slots(),
            free_slots: self.free.len(),
            peak_in_use_slots: self.peak_in_use_slots,
            total_acquisitions: self.total_acquisitions,
            total_reuses: self.total_reuses,
        }
    }

    /// Acquire one free 64 KiB placed slot in O(1) with zero kernel calls.
    /// Returns `None` if all slots are active or pending dual-fence retirement.
    pub fn try_acquire(&mut self) -> Option<(PlacedSlotLease, ID3D12Resource)> {
        let idx = self.free.pop_front()?;
        self.next_generation += 1;
        let gen = self.next_generation;

        let entry = &mut self.slots[idx];
        debug_assert!(!entry.in_use, "free list contained in-use slot {idx}");
        let was_used_before = entry.generation > 0;
        entry.in_use = true;
        entry.generation = gen;
        let resource = entry.resource.clone();

        self.total_acquisitions += 1;
        if was_used_before {
            self.total_reuses += 1;
        } else {
            self.used_once_count += 1;
        }
        let in_use = self.in_use_slots();
        self.peak_in_use_slots = self.peak_in_use_slots.max(in_use);

        let lease = PlacedSlotLease {
            heap: self.heap_kind,
            slot_index: idx,
            generation: gen,
            byte_size: PAGE_BYTES as u64,
        };
        Some((lease, resource))
    }

    /// Write CPU page bytes directly into an acquired persistently-mapped `Upload` slot.
    pub fn write_upload_slot(&self, lease: PlacedSlotLease, data: &[u8]) -> Result<()> {
        ensure!(
            self.heap_kind == PoolHeapKind::Upload && lease.heap == PoolHeapKind::Upload,
            "write_upload_slot called on non-upload pool"
        );
        ensure!(
            !data.is_empty() && data.len() <= PAGE_BYTES,
            "invalid page length {} for 64 KiB placed slot",
            data.len()
        );
        let entry = self
            .slots
            .get(lease.slot_index)
            .context("placed slot index out of bounds")?;
        ensure!(
            entry.in_use && entry.generation == lease.generation,
            "write to inactive or stale placed slot {} (lease gen {}, current {})",
            lease.slot_index,
            lease.generation,
            entry.generation
        );
        let dst = entry.mapped.context("upload slot missing mapped pointer")?;
        // Safety: slot is exclusively leased and not yet referenced by any in-flight GPU work.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst.as_ptr(), data.len());
        }
        Ok(())
    }

    /// Return a retired slot back to the free ring. MUST ONLY be invoked after
    /// `DualFenceRetirement::collect` confirms BOTH storage & graphics fences passed.
    pub fn release(&mut self, lease: PlacedSlotLease) -> Result<()> {
        ensure!(
            lease.heap == self.heap_kind,
            "mismatched heap kind releasing slot ({:?} vs {:?})",
            lease.heap,
            self.heap_kind
        );
        let entry = self
            .slots
            .get_mut(lease.slot_index)
            .context("placed slot index out of bounds")?;
        if !entry.in_use || entry.generation != lease.generation {
            bail!(
                "double-free or stale release for slot {} (lease gen {}, current gen {}, in_use={})",
                lease.slot_index,
                lease.generation,
                entry.generation,
                entry.in_use
            );
        }
        entry.in_use = false;
        self.free.push_back(lease.slot_index);
        Ok(())
    }
}

impl Drop for PlacedPagePool {
    fn drop(&mut self) {
        if self.heap_kind == PoolHeapKind::Upload {
            for slot in &mut self.slots {
                if slot.mapped.take().is_some() {
                    unsafe { slot.resource.Unmap(0, None) };
                }
            }
        }
    }
}

/// Lazily initialized pair of `ID3D12Heap` pools (Upload for CPU paths, Default
/// for DirectStorage paths) so a single backend only allocates one heap.
pub struct DualPlacedPagePools {
    capacity_slots: usize,
    upload: Option<PlacedPagePool>,
    default: Option<PlacedPagePool>,
}

impl DualPlacedPagePools {
    pub fn new(capacity_slots: usize) -> Self {
        Self {
            capacity_slots,
            upload: None,
            default: None,
        }
    }

    pub fn capacity_slots(&self) -> usize {
        self.capacity_slots
    }

    pub fn upload_pool(&mut self, device: &ID3D12Device) -> Result<&mut PlacedPagePool> {
        if self.upload.is_none() {
            self.upload = Some(PlacedPagePool::new(
                device,
                PoolHeapKind::Upload,
                self.capacity_slots,
            )?);
        }
        Ok(self.upload.as_mut().unwrap())
    }

    pub fn default_pool(&mut self, device: &ID3D12Device) -> Result<&mut PlacedPagePool> {
        if self.default.is_none() {
            self.default = Some(PlacedPagePool::new(
                device,
                PoolHeapKind::Default,
                self.capacity_slots,
            )?);
        }
        Ok(self.default.as_mut().unwrap())
    }

    pub fn free_slots(&self, kind: PoolHeapKind) -> usize {
        match kind {
            PoolHeapKind::Upload => self
                .upload
                .as_ref()
                .map_or(self.capacity_slots, PlacedPagePool::free_slots),
            PoolHeapKind::Default => self
                .default
                .as_ref()
                .map_or(self.capacity_slots, PlacedPagePool::free_slots),
        }
    }

    pub fn release(&mut self, lease: PlacedSlotLease) -> Result<()> {
        match lease.heap {
            PoolHeapKind::Upload => self
                .upload
                .as_mut()
                .context("release on uninitialized upload pool")?
                .release(lease),
            PoolHeapKind::Default => self
                .default
                .as_mut()
                .context("release on uninitialized default pool")?
                .release(lease),
        }
    }

    pub fn stats(&self, kind: PoolHeapKind) -> Option<PoolStats> {
        match kind {
            PoolHeapKind::Upload => self.upload.as_ref().map(PlacedPagePool::stats),
            PoolHeapKind::Default => self.default.as_ref().map(PlacedPagePool::stats),
        }
    }
}
