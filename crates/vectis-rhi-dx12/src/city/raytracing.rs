//! Inline DXR 1.1 for secondary rays. Every resident near mesh contributes
//! one object-space BLAS. The TLAS contains all resident objects including
//! those outside the raster frustum, so a mirror can see behind the camera.
//! The direct queue orders builds and shading. A frame holds strong references
//! to every resource it uses until its submission fence completes.
use super::*;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

pub use vectis_render::metrics::DxrStats;

struct Buffer {
    resource: ID3D12Resource,
    capacity: u64,
    bytes: u64,
    live: Rc<Cell<u64>>,
}

impl Buffer {
    fn track(d: &ID3D12Device, resource: ID3D12Resource, live: &Rc<Cell<u64>>) -> Self {
        let bytes = size(d, &resource);
        live.set(live.get() + bytes);
        Self {
            capacity: unsafe { resource.GetDesc().Width },
            resource,
            bytes,
            live: live.clone(),
        }
    }
}

// The scene and each in-flight build keep their own references. An allocation
// is writable only when the pool itself is its sole owner. That happens after
// both scene invalidation and completion of the last referencing queue fence.
// Bound the cache to the direct queue's three frame slots per buffer type.
#[derive(Default)]
struct Pool(RefCell<Vec<Rc<Buffer>>>);

impl Pool {
    fn acquire(
        &self,
        bytes: u64,
        create: impl FnOnce(u64) -> Result<Buffer>,
    ) -> Result<Rc<Buffer>> {
        let mut pool = self.0.borrow_mut();
        let available = pool
            .iter()
            .enumerate()
            .filter(|(_, b)| Rc::strong_count(b) == 1);
        if let Some((_, buf)) = available
            .clone()
            .filter(|(_, b)| b.capacity >= bytes)
            .min_by_key(|(_, b)| b.capacity)
        {
            return Ok(buf.clone());
        }
        // Allocate the whole alignment quantum already charged by D3D12, so
        // small changes in resident count do not force new committed buffers.
        let capacity = bytes
            .checked_next_multiple_of(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64)
            .context("DXR buffer alignment overflow")?;
        let buf = Rc::new(create(capacity)?);
        if let Some((index, _)) = available.min_by_key(|(_, b)| b.capacity) {
            pool[index] = buf.clone();
        } else if pool.len() < 3 {
            pool.push(buf.clone());
        }
        Ok(buf)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.live.set(self.live.get() - self.bytes);
    }
}

// The instance upload count increases on every insert and replacement.
// A pure removal always decreases the length. Together these detect edits,
// evictions and slot reuse without hashing the city on each camera change.
fn key(s: &Storage) -> (u64, usize) {
    (s.stats.instance_uploads, s.records.len())
}

struct Scene {
    key: (u64, usize),
    meshes: u32,
    acceleration: Rc<Buffer>,
    tlas: u64,
}

#[derive(Default)]
pub(super) struct Cache {
    current: Option<Rc<Scene>>,
    live: Rc<Cell<u64>>,
    acceleration: Pool,
    scratch: Pool,
    instances: Pool,
}

pub(super) struct Flight {
    pub stats: DxrStats,
    scene: Rc<Scene>,
    _build: Option<BuildBuffers>,
}

struct BuildBuffers {
    scratch: Rc<Buffer>,
    instances: Rc<Buffer>,
}

impl Flight {
    /// A failed command recording must never publish uninitialized data.
    pub fn publish(&self, cache: &mut Cache) {
        if self.stats.rebuilt {
            cache.current = Some(self.scene.clone());
        }
    }
}

impl Renderer {
    pub(super) fn invalidate_dxr(&mut self) {
        if let Some(t) = &mut self.targets {
            t.rays.current.take_if(|r| r.key != key(&self.storage));
        }
        if self.storage.records.is_empty() {
            self.trim_dxr();
        }
    }

    pub(super) fn trim_dxr(&mut self) {
        if let Some(t) = &mut self.targets {
            t.rays.acceleration.0.get_mut().clear();
            t.rays.scratch.0.get_mut().clear();
            t.rays.instances.0.get_mut().clear();
        }
    }

    /// Tracks acceleration structures, scratch and instance uploads separately
    /// from the streaming texture/mesh pool. Current and pending allocations
    /// are counted once, including spare capacity and older pending frames.
    pub fn dxr_bytes(&self) -> u64 {
        self.targets.as_ref().map_or(0, |t| t.rays.live.get())
    }
}

impl Cache {
    pub fn record(
        &self,
        d: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        s: &Storage,
        origins: &ID3D12Resource,
    ) -> Result<Flight> {
        let start = std::time::Instant::now();
        let (scene, build) = if let Some(r) = self.current.as_ref().filter(|r| r.key == key(s)) {
            (r.clone(), None)
        } else {
            let (scene, build) = self.build(d, list, s, origins)?;
            (Rc::new(scene), Some(build))
        };
        unsafe {
            list.SetGraphicsRootShaderResourceView(17, scene.tlas);
            list.SetGraphicsRootShaderResourceView(18, s.index_view().BufferLocation);
        }
        let stats = DxrStats {
            rebuilt: build.is_some(),
            record_ms: start.elapsed().as_secs_f64() * 1_000.,
            instances: u32::try_from(s.records.len())?,
            meshes: scene.meshes,
            acceleration_bytes: scene.acceleration.bytes,
            scratch_bytes: build.as_ref().map_or(0, |b| b.scratch.bytes),
            instance_bytes: build.as_ref().map_or(0, |b| b.instances.bytes),
            resident_bytes: self.live.get(),
        };
        Ok(Flight {
            stats,
            scene,
            _build: build,
        })
    }

    fn build(
        &self,
        d: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        s: &Storage,
        origins: &ID3D12Resource,
    ) -> Result<(Scene, BuildBuffers)> {
        let device: ID3D12Device5 = d.cast().context("DXR device")?;
        let commands: ID3D12GraphicsCommandList4 = list.cast().context("DXR command list")?;
        let mut layout = Region::default();
        let mut meshes = BTreeMap::new();
        let vertices = s.srvs(origins)[3];
        let indices = s.index_view().BufferLocation;
        for (_, inst) in s.records.values() {
            let draw = inst.draws[0];
            if meshes.contains_key(&draw.base) {
                continue;
            }
            let count = s
                .ray_vertices(draw.base)
                .context("missing DXR vertex range")?;
            ensure!(
                draw.base >= 0 && draw.count.is_multiple_of(3) && count > 0,
                "invalid DXR triangle range"
            );
            // The same fenced upload heaps feed indexed rendering and the
            // BLAS builder. GENERIC_READ includes NON_PIXEL_SHADER_RESOURCE.
            let geometry = D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_R32_UINT,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: draw.count,
                        VertexCount: count,
                        IndexBuffer: indices + u64::from(draw.first) * 4,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: vertices + draw.base as u64 * size_of::<Vertex>() as u64,
                            StrideInBytes: size_of::<Vertex>() as u64,
                        },
                    },
                },
            };
            let region = layout.reserve(&device, &bottom(&geometry))?;
            meshes.insert(draw.base, (geometry, region));
        }
        let num = u32::try_from(s.records.len())?;
        ensure!(num < (1 << 24), "too many DXR instances");
        let mut top = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: num,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            ..Default::default()
        };
        let top_region = layout.reserve(&device, &top)?;

        let buffer = |bytes, state, name| -> Result<Buffer> {
            let mut desc = buffer_desc(bytes);
            desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            Ok(Buffer::track(
                d,
                allocate(d, &desc, D3D12_HEAP_TYPE_DEFAULT, state, name)?,
                &self.live,
            ))
        };
        let acceleration = self.acceleration.acquire(layout.dest, |n| {
            buffer(
                n,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                "DXR resident BLAS + TLAS",
            )
        })?;
        let scratch = self.scratch.acquire(layout.scratch.max(256), |n| {
            buffer(n, D3D12_RESOURCE_STATE_COMMON, "DXR build scratch")
        })?;
        record_transition(
            list,
            &scratch.resource,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let base = addr(&acceleration.resource);
        let scratch_addr = addr(&scratch.resource);
        let mut descs = Vec::with_capacity(s.records.len().max(1));
        if let Some((_, first)) = s.records.values().next() {
            // Keep the spatial anchor stationary when only the camera moves.
            // CPU coordinates are reduced in f64 before packing DXR's f32
            // transform. raytracing.hlsli subtracts the matching chunk origin.
            let anchor = s.library.chunks[first.chunk as usize].origin(s.library.chunk_size);
            for &(slot, inst) in s.records.values() {
                let translation = s.library.chunks[inst.chunk as usize]
                    .relative_origin_f32(s.library.chunk_size, anchor);
                let blas = base + meshes[&inst.draws[0].base].1.dest;
                descs.push(InstanceDesc::from_slot(slot, inst, translation, blas)?);
            }
        } else {
            // A non-null upload address is provided, but NumDescs stays zero.
            descs.push(InstanceDesc::default());
        }
        let data = bytemuck::cast_slice::<_, u8>(&descs);
        let instances = self.instances.acquire(data.len() as u64, |n| {
            let resource = allocate(
                d,
                &buffer_desc(n),
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                "DXR TLAS instances",
            )?;
            Ok(Buffer::track(d, resource, &self.live))
        })?;
        write(&instances.resource, 0, data)?;
        top.Anonymous.InstanceDescs = addr(&instances.resource);

        let build = |inputs, region: Region| unsafe {
            commands.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: base + region.dest,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch_addr + region.scratch,
                },
                None,
            );
        };
        // All builds have disjoint destinations and scratch ranges. A UAV
        // barrier on the packed result makes each level visible to the next.
        for (geometry, region) in meshes.values() {
            build(bottom(geometry), *region);
        }
        if !meshes.is_empty() {
            order_uav(list, &acceleration.resource);
        }
        build(top, top_region);
        order_uav(list, &acceleration.resource);
        record_transition(
            list,
            &scratch.resource,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        Ok((
            Scene {
                key: key(s),
                meshes: u32::try_from(meshes.len())?,
                acceleration,
                tlas: base + top_region.dest,
            },
            BuildBuffers { scratch, instances },
        ))
    }
}

fn bottom(
    geometry: &D3D12_RAYTRACING_GEOMETRY_DESC,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: geometry,
        },
    }
}

#[derive(Clone, Copy, Default)]
struct Region {
    dest: u64,
    scratch: u64,
}
impl Region {
    fn reserve(
        &mut self,
        device: &ID3D12Device5,
        inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    ) -> Result<Region> {
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut info) };
        ensure!(info.ResultDataMaxSizeInBytes > 0, "DXR prebuild failed");
        let offset = *self;
        let advance = |n: u64, len: u64| {
            n.checked_add(len)
                .and_then(|v| {
                    v.checked_next_multiple_of(
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT.into(),
                    )
                })
                .context("DXR memory size overflow")
        };
        self.dest = advance(self.dest, info.ResultDataMaxSizeInBytes)?;
        self.scratch = advance(self.scratch, info.ScratchDataSizeInBytes)?;
        Ok(offset)
    }
}

/// Binary layout of D3D12_RAYTRACING_INSTANCE_DESC. Keeping the two bit-fields
/// explicit makes the 24-bit slot limit and the inclusion mask testable.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct InstanceDesc {
    transform: [f32; 12],
    slot_and_mask: u32,
    flags: u32,
    blas: u64,
}
const _: () = assert!(size_of::<InstanceDesc>() == size_of::<D3D12_RAYTRACING_INSTANCE_DESC>());
impl InstanceDesc {
    fn from_slot(slot: u32, i: Instance, origin: [f32; 3], blas: u64) -> Result<Self> {
        ensure!(slot < 1 << 24, "DXR instance slot exceeds 24 bits");
        let [x, y, z] = std::array::from_fn(|a| origin[a] + i.position[a]);
        let [sx, sy, sz] = i.scale;
        let transform = [sx, 0., 0., x, 0., sy, 0., y, 0., 0., sz, z];
        ensure!(
            transform.iter().all(|x| x.is_finite()),
            "nonfinite DXR transform"
        );
        Ok(Self {
            transform,
            slot_and_mask: slot | 0xff00_0000,
            flags: 0,
            blas,
        })
    }
}

#[test]
fn m9_instance_transform() {
    let i = Instance {
        position: [1., -3., 4.],
        scale: [2., 3., 4.],
        ..Default::default()
    };
    let d = InstanceDesc::from_slot(0x123456, i, [-256., 0., 256.], 4096).unwrap();
    assert_eq!(
        d.transform,
        [2., 0., 0., -255., 0., 3., 0., -3., 0., 0., 4., 260.]
    );
    assert_eq!(d.slot_and_mask, 0xff12_3456);
    assert_eq!(d.blas, 4096);
    assert!(InstanceDesc::from_slot(1 << 24, i, [0.; 3], 4096).is_err());
}
