use super::*;
use vectis_render::graph::{Barrier, Name, State};

/// Immutable optional packed-scene metadata, bound through the view heap.
/// Keep allocation and payload sizes separate in residency/upload telemetry.
pub(super) struct PackedTable {
    _buffer: ID3D12Resource,
    pub bytes: u64,
    pub payload: u64,
}

impl PackedTable {
    pub fn upload(
        ctx: &mut Dx12Context,
        words: &[u32],
        srv: D3D12_CPU_DESCRIPTOR_HANDLE,
        budget: u64,
        name: &str,
    ) -> Result<Option<Self>> {
        let blob = bytemuck::cast_slice(words);
        let payload = blob.len() as u64;
        let d = &ctx.device;
        let desc = buffer_desc(payload);
        let bytes = unsafe { d.GetResourceAllocationInfo(0, &[desc]).SizeInBytes };
        if bytes > budget {
            eprintln!("[core] Insufficient budget for {name} ({bytes} bytes)");
            return Ok(None);
        }
        let buffer = allocate(
            d,
            &desc,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            name,
        )?;
        let upload = create_upload_buffer(d, blob, "packed metadata staging")?;
        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    NumElements: u32::try_from(words.len())?,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        unsafe {
            let pool: ID3D12CommandAllocator =
                d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList =
                d.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &pool, None)?;
            list.CopyBufferRegion(&buffer, 0, &upload, 0, payload);
            record_transition(
                &list,
                &buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            list.Close()?;
            ctx.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
            let fence = ctx.fence_value + 1;
            ctx.queue.Signal(&ctx.fence, fence)?;
            ctx.fence_value = fence;
            ctx.wait_until(fence, 60_000)?;
            d.CreateShaderResourceView(&buffer, Some(&view), srv);
        }
        Ok(Some(Self {
            _buffer: buffer,
            bytes,
            payload,
        }))
    }
}

pub(super) fn allocate(
    d: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    heap: D3D12_HEAP_TYPE,
    initial: D3D12_RESOURCE_STATES,
    name: &str,
) -> Result<ID3D12Resource> {
    let mut out = None;
    let clear = if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) {
        let value = if desc.Format == DXGI_FORMAT_R8G8B8A8_UNORM {
            [16. / 255., 24. / 255., 40. / 255., 1.]
        } else {
            [0.; 4]
        };
        Some(D3D12_CLEAR_VALUE {
            Format: desc.Format,
            Anonymous: D3D12_CLEAR_VALUE_0 { Color: value },
        })
    } else if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
        Some(D3D12_CLEAR_VALUE {
            // The optimized clear value describes the typed depth view, including
            // when the underlying R32 resource is also sampled as a float texture.
            Format: if desc.Format == DXGI_FORMAT_R32_TYPELESS {
                DXGI_FORMAT_D32_FLOAT
            } else {
                desc.Format
            },
            Anonymous: D3D12_CLEAR_VALUE_0 {
                DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                    Depth: 0.,
                    Stencil: 0,
                },
            },
        })
    } else {
        None
    };
    unsafe {
        d.CreateCommittedResource(
            &heap_props(heap),
            D3D12_HEAP_FLAG_NONE,
            desc,
            initial,
            clear.as_ref().map(std::ptr::from_ref),
            &mut out,
        )
    }
    .with_context(|| format!("allocate {name}"))?;
    let r = out.context("device returned a null allocation")?;
    set_d3d_name(&r, name);
    Ok(r)
}

pub(super) fn texture_desc(
    w: u32,
    h: u32,
    fmt: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: w.into(),
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: fmt,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
        ..Default::default()
    }
}

pub(super) fn uav(d: &ID3D12Device, bytes: u64, name: &str) -> Result<ID3D12Resource> {
    let mut desc = buffer_desc(bytes.max(16));
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    allocate(
        d,
        &desc,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COMMON,
        name,
    )
}

pub(super) fn readback(d: &ID3D12Device, bytes: u64, name: &str) -> Result<ID3D12Resource> {
    allocate(
        d,
        &buffer_desc(bytes.max(16)),
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_STATE_COPY_DEST,
        name,
    )
}

pub(super) fn read(r: &ID3D12Resource, len: usize) -> Result<Vec<u8>> {
    let mut p = std::ptr::null_mut();
    unsafe {
        ensure!(
            len <= r.GetDesc().Width as usize,
            "readback size exceeds buffer"
        );
        r.Map(0, Some(&D3D12_RANGE { Begin: 0, End: len }), Some(&mut p))?;
        let out = std::slice::from_raw_parts(p.cast::<u8>(), len).to_vec();
        r.Unmap(0, Some(&D3D12_RANGE::default()));
        Ok(out)
    }
}

pub(super) fn write(r: &ID3D12Resource, start: usize, bytes: &[u8]) -> Result<()> {
    let mut p = std::ptr::null_mut();
    let end = start
        .checked_add(bytes.len())
        .context("upload length overflow")?;
    unsafe {
        ensure!(
            end <= r.GetDesc().Width as usize,
            "write outside upload heap"
        );
        r.Map(0, Some(&D3D12_RANGE::default()), Some(&mut p))?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>().add(start), bytes.len());
        r.Unmap(
            0,
            Some(&D3D12_RANGE {
                Begin: start,
                End: end,
            }),
        );
    }
    Ok(())
}

pub(super) fn size(d: &ID3D12Device, r: &ID3D12Resource) -> u64 {
    unsafe { d.GetResourceAllocationInfo(0, &[r.GetDesc()]).SizeInBytes }
}

pub(super) fn addr(r: &ID3D12Resource) -> u64 {
    unsafe { r.GetGPUVirtualAddress() }
}

pub(super) struct Heap {
    pub heap: ID3D12DescriptorHeap,
    stride: u32,
    count: u32,
}
impl Heap {
    pub fn new(
        d: &ID3D12Device,
        ty: D3D12_DESCRIPTOR_HEAP_TYPE,
        count: u32,
        visible: bool,
        name: &str,
    ) -> Result<Self> {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: ty,
            NumDescriptors: count,
            Flags: if visible {
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
            } else {
                D3D12_DESCRIPTOR_HEAP_FLAG_NONE
            },
            NodeMask: 0,
        };
        let heap = unsafe { d.CreateDescriptorHeap(&desc) }?;
        set_d3d_name(&heap, name);
        Ok(Self {
            heap,
            stride: unsafe { d.GetDescriptorHandleIncrementSize(ty) },
            count,
        })
    }
    pub fn at(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        assert!(i < self.count);
        let mut handle = unsafe { self.heap.GetCPUDescriptorHandleForHeapStart() };
        handle.ptr += (i * self.stride) as usize;
        handle
    }
}

pub(super) struct Footprint {
    index: u32,
    pub layout: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub row: usize,
    pub height: usize,
}
impl Footprint {
    pub fn new(d: &ID3D12Device, tex: &ID3D12Resource) -> Self {
        Self::at(d, tex, 0, 0)
    }
    pub fn at(d: &ID3D12Device, tex: &ID3D12Resource, index: u32, offset: u64) -> Self {
        let (mut layout, mut h, mut row) = Default::default();
        unsafe {
            d.GetCopyableFootprints(
                &tex.GetDesc(),
                index,
                1,
                offset,
                Some(&mut layout),
                Some(&mut h),
                Some(&mut row),
                None,
            )
        };
        Self {
            layout,
            index,
            row: row as usize,
            height: h as usize,
        }
    }
    pub fn stride(&self) -> usize {
        self.layout.Footprint.RowPitch as usize
    }
    pub fn len(&self) -> usize {
        self.stride() * self.height
    }
    pub fn copy(
        &self,
        list: &ID3D12GraphicsCommandList,
        tex: &ID3D12Resource,
        buf: &ID3D12Resource,
        to_gpu: bool,
    ) {
        let mut image = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(tex.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: self.index,
            },
        };
        let mut mem = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(buf.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: self.layout,
            },
        };
        unsafe {
            if to_gpu {
                list.CopyTextureRegion(&image, 0, 0, 0, &mem, None)
            } else {
                list.CopyTextureRegion(&mem, 0, 0, 0, &image, None)
            }
            ManuallyDrop::drop(&mut image.pResource);
            ManuallyDrop::drop(&mut mem.pResource);
        }
    }
    pub fn unpack(&self, buf: &ID3D12Resource) -> Result<Vec<u8>> {
        let padded = read(buf, self.len())?;
        let mut out = Vec::with_capacity(self.row * self.height);
        for row in padded.chunks_exact(self.stride()) {
            out.extend_from_slice(&row[..self.row]);
        }
        Ok(out)
    }
}

fn state(s: State) -> D3D12_RESOURCE_STATES {
    match s {
        State::Common => D3D12_RESOURCE_STATE_COMMON,
        State::Indirect => D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        State::Uav => D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        State::Target => D3D12_RESOURCE_STATE_RENDER_TARGET,
        State::Depth => D3D12_RESOURCE_STATE_DEPTH_WRITE,
        State::DepthRead => D3D12_RESOURCE_STATE_DEPTH_READ,
        State::Source => D3D12_RESOURCE_STATE_COPY_SOURCE,
        State::Destination => D3D12_RESOURCE_STATE_COPY_DEST,
        State::Acceleration => D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        State::Shader => {
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
        }
    }
}

pub(super) fn barriers(
    list: &ID3D12GraphicsCommandList,
    resources: &BTreeMap<Name, ID3D12Resource>,
    batch: &[Barrier],
) {
    for &barrier in batch {
        match barrier {
            Barrier::Transition(n, a, b) => {
                record_transition(list, &resources[n], state(a), state(b))
            }
            Barrier::OrderUav(n) => order_uav(list, &resources[n]),
        }
    }
}

pub(super) fn order_uav(list: &ID3D12GraphicsCommandList, resource: &ID3D12Resource) {
    let mut b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: ManuallyDrop::new(Some(resource.clone())),
            }),
        },
        ..Default::default()
    };
    unsafe {
        list.ResourceBarrier(std::slice::from_ref(&b));
        let uav = &mut *b.Anonymous.UAV;
        ManuallyDrop::drop(&mut uav.pResource);
    }
}
