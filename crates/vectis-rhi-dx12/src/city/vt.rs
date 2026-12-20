//! BC7 software virtual textures. Tails stay resident; a frame may only
//! overwrite a cache tile via the direct queue, after all prior draws.
use super::*;
use super::{
    vt_cache::{Cache, CacheStats},
    vt_source::Source,
};
use std::collections::BTreeMap;

pub(super) const DESCRIPTORS: u32 = 6 + 32; // 3 frame tables + 16 two-view atlases
const EDGE: u32 = 136;
const COLS: u32 = 64;
const BANK: u32 = COLS * COLS;
const ROW_BYTES: usize = 34 * 16;
const STRIDE: usize = 768;
const PITCH: usize = 34 * STRIDE;
const BATCH: usize = 192;
pub(super) const SETTLE_BATCH: usize = 1024;

pub(super) fn enabled() -> bool {
    std::env::var("VECTIS_VT_MIB").is_ok_and(|v| !v.is_empty() && v != "0")
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct VtStats {
    pub atlas_bytes: u64,
    pub atlas_budget_bytes: u64,
    pub tail_bytes: u64,
    pub table_and_feedback_bytes: u64,
    pub staging_bytes: u64,
    pub texture_bytes: u64,
    pub textures: usize,
    pub paged_textures: usize,
    pub capacity: usize,
    pub virtual_pages: usize,
    #[serde(flatten)]
    pub(super) cache: CacheStats,
}
impl VtStats {
    pub fn settled(&self) -> bool {
        self.cache.missing <= self.cache.requested.saturating_sub(self.capacity)
    }
    pub fn requested(&self) -> usize {
        self.cache.requested
    }
    pub fn missing(&self) -> usize {
        self.cache.missing
    }
    pub fn resident(&self) -> usize {
        self.cache.resident
    }
}

// Place many small mip tails within the same local heap. Creating one
// committed allocation per 64x64 texture would round every tail to 64 KiB.
#[derive(Default)]
struct Tails {
    heaps: Vec<ID3D12Heap>,
    free: BTreeMap<u64, Vec<(usize, u64)>>,
    active: BTreeMap<usize, (u64, usize, u64)>,
    bytes: u64,
}
impl Tails {
    fn allocate(
        &mut self,
        d: &ID3D12Device,
        desc: &D3D12_RESOURCE_DESC,
    ) -> Result<(ID3D12Resource, u64)> {
        let mut small = *desc;
        small.Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT as u64;
        let info = unsafe { d.GetResourceAllocationInfo(0, &[small]) };
        if info.Alignment != small.Alignment || info.SizeInBytes > 65536 || info.SizeInBytes == 0 {
            let tex = allocate(
                d,
                desc,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COPY_DEST,
                "VT long mip tail",
            )?;
            let bytes = size(d, &tex);
            return Ok((tex, bytes));
        }
        let bytes = info.SizeInBytes;
        let free = self.free.entry(bytes).or_default();
        if free.is_empty() {
            let len = 4 << 20;
            let hd = D3D12_HEAP_DESC {
                SizeInBytes: len,
                Properties: heap_props(D3D12_HEAP_TYPE_DEFAULT),
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                ..Default::default()
            };
            let mut heap = None;
            unsafe { d.CreateHeap(&hd, &mut heap) }?;
            let index = self.heaps.len();
            self.heaps.push(heap.context("VT tail heap")?);
            self.bytes += len;
            free.extend((0..len / bytes).rev().map(|i| (index, i * bytes)));
        }
        let (index, offset) = free.pop().unwrap();
        let mut r: Option<ID3D12Resource> = None;
        unsafe {
            d.CreatePlacedResource(
                &self.heaps[index],
                offset,
                &small,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut r,
            )
        }?;
        let r = r.context("VT mip tail")?;
        self.active
            .insert(r.as_raw() as usize, (bytes, index, offset));
        Ok((r, bytes))
    }
    fn retire(&mut self, r: &ID3D12Resource) {
        if let Some((bytes, index, offset)) = self.active.remove(&(r.as_raw() as usize)) {
            self.free.entry(bytes).or_default().push((index, offset));
        }
    }
}

struct Frame {
    table: ID3D12Resource,
    feedback: ID3D12Resource,
    read: ID3D12Resource,
    upload: ID3D12Resource,
    table_cap: usize,
    bits_cap: usize,
    capacity: usize,
    bytes: usize,
    feedback_bytes: usize,
    tile_start: usize,
    slots: Vec<u32>,
}
impl Frame {
    fn new(
        d: &ID3D12Device,
        heap: &Heap,
        base: u32,
        table_cap: usize,
        bits_cap: usize,
        capacity: usize,
    ) -> Result<Self> {
        let table = allocate(
            d,
            &buffer_desc(table_cap as u64),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            "VT page table",
        )?;
        let feedback = uav(d, bits_cap as u64, "VT feedback")?;
        let read = readback(d, bits_cap as u64, "VT feedback readback")?;
        let upload = allocate(
            d,
            &buffer_desc(capacity as u64),
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            "VT upload",
        )?;
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    NumElements: (table_cap / 4) as u32,
                    ..Default::default()
                },
            },
        };
        let ud = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    NumElements: (bits_cap / 4) as u32,
                    ..Default::default()
                },
            },
        };
        unsafe {
            d.CreateShaderResourceView(&table, Some(&srv), heap.at(base));
            d.CreateUnorderedAccessView(&feedback, None, Some(&ud), heap.at(base + 1));
        }
        Ok(Self {
            table,
            feedback,
            read,
            upload,
            table_cap,
            bits_cap,
            capacity,
            bytes: 0,
            feedback_bytes: 0,
            tile_start: 0,
            slots: Vec::new(),
        })
    }
    fn stage(&mut self, meta: &[[u32; 4]], table: &[u32], tiles: &[(u32, Vec<u8>)]) -> Result<()> {
        self.bytes = std::mem::size_of_val(meta) + std::mem::size_of_val(table);
        self.feedback_bytes = table.len().div_ceil(32).max(1) * 4;
        self.tile_start = (self.bytes + self.feedback_bytes).next_multiple_of(512);
        let mut data = vec![0; self.tile_start + tiles.len() * PITCH];
        let n = std::mem::size_of_val(meta);
        data[..n].copy_from_slice(bytemuck::cast_slice(meta));
        data[n..self.bytes].copy_from_slice(bytemuck::cast_slice(table));
        self.slots.clear();
        for (i, (slot, pixels)) in tiles.iter().enumerate() {
            ensure!(pixels.len() == 34 * ROW_BYTES, "invalid VT tile");
            self.slots.push(*slot);
            let first = self.tile_start + i * PITCH;
            for (src, dst) in pixels
                .as_chunks::<ROW_BYTES>()
                .0
                .iter()
                .zip(data[first..first + PITCH].as_chunks_mut::<STRIDE>().0)
            {
                dst[..ROW_BYTES].copy_from_slice(src);
            }
        }
        write(&self.upload, 0, &data)
    }
}
pub(super) struct Runtime {
    base: u32,
    bank_descs: Vec<D3D12_RESOURCE_DESC>,
    banks: Vec<ID3D12Resource>,
    cache: Cache,
    meta: Vec<[u32; 4]>,
    frames: [Option<Frame>; 3],
    feedback: Vec<u32>,
    tails: Tails,
    slots: usize,
    atlas_budget_bytes: u64,
    pub blocking: bool,
    pub excluded: BTreeSet<String>,
}
impl Runtime {
    pub fn new(d: &ID3D12Device, heap: &Heap, base: u32, texture_count: u32) -> Result<Self> {
        let mut runtime = Self::planned(d, base, texture_count)?;
        runtime.ensure_banks(d, heap, runtime.bank_descs.len())?;
        Ok(runtime)
    }

    /// Account for the complete pool up front but publish banks only when a
    /// frame first uploads pages into them. Until then all entries are zero.
    pub fn planned(d: &ID3D12Device, base: u32, texture_count: u32) -> Result<Self> {
        let mib = std::env::var("VECTIS_VT_MIB")?
            .parse::<u32>()
            .context("VECTIS_VT_MIB must be an integer")?;
        ensure!(
            (8..=1024).contains(&mib),
            "VT physical cache must be 8..1024 MiB"
        );
        let budget = u64::from(mib) << 20;
        let mut slots = 0;
        let mut atlas_bytes = 0;
        let mut bank_descs = Vec::new();
        // The driver may align entire rows of a compressed image. Use the
        // actual allocation size, including that padding, even for the last bank.
        while bank_descs.len() < 16 {
            let Some((h, desc, bytes)) = (1..=COLS).rev().find_map(|h| {
                let desc = texture_desc(
                    EDGE * COLS,
                    EDGE * h,
                    DXGI_FORMAT_BC7_TYPELESS,
                    D3D12_RESOURCE_FLAG_NONE,
                );
                let n = unsafe { d.GetResourceAllocationInfo(0, &[desc]).SizeInBytes };
                (n <= budget - atlas_bytes).then_some((h, desc, n))
            }) else {
                break;
            };
            atlas_bytes += bytes;
            bank_descs.push(desc);
            slots += (COLS * h) as usize;
            if h < COLS {
                break;
            }
        }
        ensure!(
            slots != 0 && atlas_bytes <= budget,
            "VT page allocation outside budget"
        );
        Ok(Self {
            base,
            bank_descs,
            banks: Vec::new(),
            cache: Cache::new(slots)?,
            meta: vec![[0; 4]; texture_count as usize],
            frames: Default::default(),
            feedback: vec![],
            tails: Tails::default(),
            slots,
            atlas_budget_bytes: atlas_bytes,
            blocking: false,
            excluded: Default::default(),
        })
    }

    fn ensure_banks(&mut self, d: &ID3D12Device, heap: &Heap, count: usize) -> Result<()> {
        ensure!(
            count <= self.bank_descs.len(),
            "VT page outside planned pool"
        );
        // Never rewrite an existing descriptor. In-flight page tables cannot
        // refer to these slots until after the corresponding copy is queued.
        while self.banks.len() < count {
            let bank = allocate(
                d,
                &self.bank_descs[self.banks.len()],
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                "VT BC7 cache",
            )?;
            for (i, fmt) in [DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_BC7_UNORM_SRGB]
                .into_iter()
                .enumerate()
            {
                let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: fmt,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MipLevels: 1,
                            ..Default::default()
                        },
                    },
                };
                unsafe {
                    d.CreateShaderResourceView(
                        &bank,
                        Some(&srv),
                        heap.at(self.base + 6 + 2 * self.banks.len() as u32 + i as u32),
                    )
                };
            }
            self.banks.push(bank);
        }
        Ok(())
    }
    pub fn bind(&mut self, index: u32, source: Option<Source>) -> Result<()> {
        self.meta[index as usize] = match source {
            Some(src) if src.tail_mip() != 0 => self.cache.register(src)?,
            _ => [0; 4],
        };
        Ok(())
    }
    pub fn allocate_tail(
        &mut self,
        d: &ID3D12Device,
        desc: &D3D12_RESOURCE_DESC,
    ) -> Result<(ID3D12Resource, u64)> {
        self.tails.allocate(d, desc)
    }
    pub fn retire(&mut self, index: u32, tex: &ID3D12Resource) {
        self.meta[index as usize] = [0; 4];
        self.tails.retire(tex);
    }
    pub fn atlas_budget_bytes(&self) -> u64 {
        self.atlas_budget_bytes
    }
    pub(super) fn generation(&self, texture: u32) -> u64 {
        self.cache.generation(self.meta[texture as usize][3])
    }
    pub fn progress(&self) -> (usize, CacheStats) {
        (self.slots, self.cache.stats())
    }
    pub fn stats(&self, d: &ID3D12Device, textures: usize, tail_bytes: u64) -> VtStats {
        let mut control = 0;
        let mut staging = 0;
        for f in self.frames.iter().flatten() {
            control += size(d, &f.table) + size(d, &f.feedback);
            staging += size(d, &f.upload) + size(d, &f.read);
        }
        let tail_bytes = self.tails.bytes
            + tail_bytes.saturating_sub(self.tails.active.values().map(|x| x.0).sum());
        let atlas_bytes = self.banks.iter().map(|bank| size(d, bank)).sum();
        VtStats {
            atlas_bytes,
            atlas_budget_bytes: self.atlas_budget_bytes,
            tail_bytes,
            table_and_feedback_bytes: control,
            staging_bytes: staging,
            texture_bytes: atlas_bytes + tail_bytes + control,
            textures,
            paged_textures: self.meta.iter().filter(|m| m[3] != 0).count(),
            capacity: self.slots,
            virtual_pages: self.cache.table().len(),
            cache: self.cache.stats(),
        }
    }
    pub fn prepare(&mut self, d: &ID3D12Device, heap: &Heap, slot: usize) -> Result<()> {
        let limit = if self.blocking { SETTLE_BATCH } else { BATCH };
        let mut tiles = self.cache.update(&self.feedback, limit, self.blocking)?;
        self.feedback.clear();
        tiles.sort_unstable_by_key(|t| t.0);
        if let Some((last, _)) = tiles.last() {
            self.ensure_banks(d, heap, (last / BANK + 1) as usize)?;
        }
        let table = self.cache.table();
        let n = self.meta.len() * 16 + std::mem::size_of_val(table);
        let b = table.len().div_ceil(32).max(1) * 4;
        let cap = (n + b).next_multiple_of(512) + tiles.len() * PITCH;
        let f = &mut self.frames[slot];
        if f.as_ref()
            .is_none_or(|r| r.table_cap < n || r.bits_cap < b || r.capacity < cap)
        {
            *f = Some(Frame::new(
                d,
                heap,
                self.base + slot as u32 * 2,
                n.next_multiple_of(65536),
                b.next_multiple_of(65536),
                cap.next_multiple_of(65536),
            )?);
        }
        f.as_mut().unwrap().stage(&self.meta, table, &tiles)
    }
    pub fn config(&self, slot: u32) -> [u32; 4] {
        [
            self.base + slot * 2,
            self.base + slot * 2 + 1,
            self.base + 6,
            self.meta.len() as u32 * 16,
        ]
    }
    pub fn collect(&mut self, slot: usize) -> Result<()> {
        let f = self.frames[slot].as_ref().unwrap();
        self.feedback = read(&f.read, f.feedback_bytes)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        Ok(())
    }
    pub fn invalidate(&mut self) {
        self.cache.invalidate();
    }

    pub fn begin(&self, list: &ID3D12GraphicsCommandList, slot: usize) {
        let f = self.frames[slot].as_ref().unwrap();
        let trans = |r, a, b| record_transition(list, r, a, b);
        let common = D3D12_RESOURCE_STATE_COMMON;
        let copy = D3D12_RESOURCE_STATE_COPY_DEST;
        let shader = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        trans(&f.table, common, copy);
        trans(&f.feedback, common, copy);
        unsafe {
            list.CopyBufferRegion(&f.table, 0, &f.upload, 0, f.bytes as u64);
            list.CopyBufferRegion(
                &f.feedback,
                0,
                &f.upload,
                f.bytes as u64,
                f.feedback_bytes as u64,
            );
        }
        trans(&f.table, copy, shader);
        trans(&f.feedback, copy, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        // One transition pair per touched atlas. A previous in-flight frame
        // reads it before the same direct queue executes these copies.
        let mut first = 0;
        for group in f.slots.chunk_by(|a, b| a / BANK == b / BANK) {
            let bank = &self.banks[(group[0] / BANK) as usize];
            trans(bank, shader, copy);
            let mut dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(bank.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            for &id in group {
                let mut src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(f.upload.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: (f.tile_start + first * PITCH) as u64,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_BC7_UNORM,
                                Width: EDGE,
                                Height: EDGE,
                                Depth: 1,
                                RowPitch: STRIDE as u32,
                            },
                        },
                    },
                };
                unsafe {
                    list.CopyTextureRegion(
                        &dst,
                        id % COLS * EDGE,
                        id % BANK / COLS * EDGE,
                        0,
                        &src,
                        None,
                    );
                    ManuallyDrop::drop(&mut src.pResource);
                }
                first += 1;
            }
            unsafe { ManuallyDrop::drop(&mut dst.pResource) };
            trans(bank, copy, shader);
        }
    }
    pub fn end(&self, list: &ID3D12GraphicsCommandList, slot: usize) {
        let f = self.frames[slot].as_ref().unwrap();
        record_transition(
            list,
            &f.table,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        record_transition(
            list,
            &f.feedback,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        unsafe { list.CopyBufferRegion(&f.read, 0, &f.feedback, 0, f.feedback_bytes as u64) };
        record_transition(
            list,
            &f.feedback,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        );
    }
}

pub(super) fn tail_desc(src: &Source) -> D3D12_RESOURCE_DESC {
    let level = src.tail_mip();
    let format = if src.srgb {
        DXGI_FORMAT_BC7_UNORM_SRGB
    } else {
        DXGI_FORMAT_BC7_UNORM
    };
    let mut desc = texture_desc(
        src.width >> level,
        src.height >> level,
        format,
        D3D12_RESOURCE_FLAG_NONE,
    );
    desc.MipLevels = (src.width.max(src.height).ilog2() + 1 - level) as u16;
    desc
}
