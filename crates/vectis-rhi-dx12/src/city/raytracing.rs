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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MeshGeomKey {
    base: i32,
    first: u32,
    count: u32,
    vertices: u32,
    has_mask: bool,
}

/// Immutable object-space BLAS pack reused across frames while resident
/// geometry uploads remain unchanged (120 FPS dynamic TLAS-only updates).
struct BlasSet {
    geometry_uploads: u64,
    meshes: BTreeMap<i32, (MeshGeomKey, u64)>,
    buffer: Rc<Buffer>,
}

struct Scene {
    key: (u64, usize),
    meshes: u32,
    blas: Option<Rc<BlasSet>>,
    tlas: Rc<Buffer>,
    tlas_addr: u64,
}

impl Scene {
    fn acceleration_bytes(&self) -> u64 {
        self.blas.as_ref().map_or(0, |b| b.buffer.bytes) + self.tlas.bytes
    }
}

#[derive(Default)]
pub(super) struct Cache {
    current: Option<Rc<Scene>>,
    blas: Option<Rc<BlasSet>>,
    live: Rc<Cell<u64>>,
    blas_pool: Pool,
    tlas_pool: Pool,
    scratch: Pool,
    instances: Pool,
    pub(super) blas_rebuilds: u64,
    pub(super) tlas_rebuilds: u64,
}

pub(super) struct Flight {
    pub stats: DxrStats,
    scene: Rc<Scene>,
    blas_rebuilt: bool,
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
            cache.tlas_rebuilds += 1;
            if self.blas_rebuilt {
                cache.blas = self.scene.blas.clone();
                cache.blas_rebuilds += 1;
            } else if self.scene.blas.is_none() {
                cache.blas = None;
            }
        }
    }
}

impl Renderer {
    pub(super) fn invalidate_dxr(&mut self) {
        if let Some(t) = &mut self.targets {
            t.rays.current.take_if(|r| r.key != key(&self.storage));
            if self.storage.records.is_empty() {
                t.rays.blas = None;
            }
        }
        if self.storage.records.is_empty() {
            self.trim_dxr();
        }
    }

    pub(super) fn trim_dxr(&mut self) {
        if let Some(t) = &mut self.targets {
            t.rays.blas_pool.0.get_mut().clear();
            t.rays.tlas_pool.0.get_mut().clear();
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

    /// Total BLAS rebuilds published on the current render target set.
    /// Remains flat across dynamic rigid-body/vehicle/ragdoll motion when
    /// resident mesh geometry is unchanged.
    pub fn dxr_blas_rebuilds(&self) -> u64 {
        self.targets.as_ref().map_or(0, |t| t.rays.blas_rebuilds)
    }

    /// Total TLAS rebuilds published on the current render target set.
    pub fn dxr_tlas_rebuilds(&self) -> u64 {
        self.targets.as_ref().map_or(0, |t| t.rays.tlas_rebuilds)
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
        let (scene, build, blas_rebuilt) =
            if let Some(r) = self.current.as_ref().filter(|r| r.key == key(s)) {
                (r.clone(), None, false)
            } else {
                let (scene, build, blas_rebuilt) = self.build(d, list, s, origins)?;
                (Rc::new(scene), Some(build), blas_rebuilt)
            };
        unsafe {
            list.SetGraphicsRootShaderResourceView(17, scene.tlas_addr);
            list.SetGraphicsRootShaderResourceView(18, s.index_view().BufferLocation);
        }
        let stats = DxrStats {
            rebuilt: build.is_some(),
            record_ms: start.elapsed().as_secs_f64() * 1_000.,
            instances: u32::try_from(s.records.len())?,
            meshes: scene.meshes,
            acceleration_bytes: scene.acceleration_bytes(),
            scratch_bytes: build.as_ref().map_or(0, |b| b.scratch.bytes),
            instance_bytes: build.as_ref().map_or(0, |b| b.instances.bytes),
            resident_bytes: self.live.get(),
        };
        Ok(Flight {
            stats,
            scene,
            blas_rebuilt,
            _build: build,
        })
    }

    fn build(
        &self,
        d: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        s: &Storage,
        origins: &ID3D12Resource,
    ) -> Result<(Scene, BuildBuffers, bool)> {
        let device: ID3D12Device5 = d.cast().context("DXR device")?;
        let commands: ID3D12GraphicsCommandList4 = list.cast().context("DXR command list")?;
        let mut needed = BTreeMap::<i32, MeshGeomKey>::new();
        for (_, inst) in s.records.values() {
            let draw = inst.draws[0];
            let inst_mask = s.instance_has_alpha_mask(inst);
            if let Some(entry) = needed.get_mut(&draw.base) {
                entry.has_mask |= inst_mask;
                continue;
            }
            let count = s
                .ray_vertices(draw.base)
                .context("missing DXR vertex range")?;
            ensure!(
                draw.base >= 0 && draw.count.is_multiple_of(3) && count > 0,
                "invalid DXR triangle range"
            );
            needed.insert(
                draw.base,
                MeshGeomKey {
                    base: draw.base,
                    first: draw.first,
                    count: draw.count,
                    vertices: count,
                    has_mask: inst_mask,
                },
            );
        }
        let buffer = |bytes, state, name| -> Result<Buffer> {
            let mut desc = buffer_desc(bytes);
            desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            Ok(Buffer::track(
                d,
                allocate(d, &desc, D3D12_HEAP_TYPE_DEFAULT, state, name)?,
                &self.live,
            ))
        };

        let cached_hit = if needed.is_empty() {
            None
        } else {
            self.blas.as_ref().filter(|b| {
                b.geometry_uploads == s.stats.geometry_uploads
                    && needed
                        .iter()
                        .all(|(base, geom)| b.meshes.get(base).is_some_and(|(k, _)| *k == *geom))
            })
        };

        let mut blas_builds = Vec::new();
        let mut blas_scratch = 0_u64;
        let (blas_set, blas_rebuilt) = if needed.is_empty() {
            (None, false)
        } else if let Some(hit) = cached_hit {
            (Some(hit.clone()), false)
        } else {
            let vertices = s.srvs(origins)[3];
            let indices = s.index_view().BufferLocation;
            let mut blas_layout = Region::default();
            let mut offsets = BTreeMap::new();
            for (&base, &geom_key) in &needed {
                // The same fenced upload heaps feed indexed rendering and the
                // BLAS builder. GENERIC_READ includes NON_PIXEL_SHADER_RESOURCE.
                let geometry = D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                    // Clear GEOMETRY_FLAG_OPAQUE ONLY on BLAS meshes referenced by alpha-MASK
                    // materials so purely opaque BLASes keep zero-overhead hardware traversal.
                    Flags: if geom_key.has_mask {
                        D3D12_RAYTRACING_GEOMETRY_FLAG_NONE
                    } else {
                        D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
                    },
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                        Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                            Transform3x4: 0,
                            IndexFormat: DXGI_FORMAT_R32_UINT,
                            VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                            IndexCount: geom_key.count,
                            VertexCount: geom_key.vertices,
                            IndexBuffer: indices + u64::from(geom_key.first) * 4,
                            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                StartAddress: vertices + base as u64 * size_of::<Vertex>() as u64,
                                StrideInBytes: size_of::<Vertex>() as u64,
                            },
                        },
                    },
                };
                let region = blas_layout.reserve(&device, &bottom(&geometry))?;
                offsets.insert(base, (geom_key, region.dest));
                blas_builds.push((geometry, region));
            }
            let blas_buf = self.blas_pool.acquire(blas_layout.dest, |n| {
                buffer(
                    n,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                    "DXR cached static BLAS",
                )
            })?;
            blas_scratch = blas_layout.scratch;
            (
                Some(Rc::new(BlasSet {
                    geometry_uploads: s.stats.geometry_uploads,
                    meshes: offsets,
                    buffer: blas_buf,
                })),
                true,
            )
        };

        let num = u32::try_from(s.records.len())?;
        ensure!(num < (1 << 24), "too many DXR instances");
        let mut top = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: num,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            ..Default::default()
        };
        let mut tlas_layout = Region {
            dest: 0,
            scratch: blas_scratch,
        };
        let top_region = tlas_layout.reserve(&device, &top)?;

        let tlas = self.tlas_pool.acquire(tlas_layout.dest, |n| {
            buffer(
                n,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                "DXR dynamic TLAS",
            )
        })?;
        let scratch = self.scratch.acquire(tlas_layout.scratch.max(256), |n| {
            buffer(n, D3D12_RESOURCE_STATE_COMMON, "DXR build scratch")
        })?;
        record_transition(
            list,
            &scratch.resource,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let tlas_addr = addr(&tlas.resource);
        let scratch_addr = addr(&scratch.resource);
        let mut descs = Vec::with_capacity(s.records.len().max(1));
        if let Some((_, first)) = s.records.values().next() {
            let blas = blas_set.as_ref().expect("non-empty DXR scene has BLAS");
            let blas_base = addr(&blas.buffer.resource);
            // Keep the spatial anchor stationary when only the camera moves.
            // CPU coordinates are reduced in f64 before packing DXR's f32
            // transform. raytracing.hlsli subtracts the matching chunk origin.
            let anchor = s.library.chunks[first.chunk as usize].origin(s.library.chunk_size);
            for &(slot, inst) in s.records.values() {
                let translation = s.library.chunks[inst.chunk as usize]
                    .relative_origin_f32(s.library.chunk_size, anchor);
                let blas_va = blas_base + blas.meshes[&inst.draws[0].base].1;
                descs.push(InstanceDesc::from_slot(slot, inst, translation, blas_va)?);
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

        let build = |dest_base: u64, inputs, region: Region| unsafe {
            commands.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: dest_base + region.dest,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch_addr + region.scratch,
                },
                None,
            );
        };
        if blas_rebuilt {
            let blas = blas_set.as_ref().expect("rebuilt BLAS missing");
            let blas_base = addr(&blas.buffer.resource);
            for (geometry, region) in &blas_builds {
                build(blas_base, bottom(geometry), *region);
            }
            order_uav(list, &blas.buffer.resource);
        }
        build(tlas_addr, top, top_region);
        order_uav(list, &tlas.resource);
        record_transition(
            list,
            &scratch.resource,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        Ok((
            Scene {
                key: key(s),
                meshes: u32::try_from(needed.len())?,
                blas: blas_set,
                tlas,
                tlas_addr,
            },
            BuildBuffers { scratch, instances },
            blas_rebuilt,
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
        let [qx, qy, qz, qw] = i.rotation;
        let (xx, yy, zz) = (qx * qx, qy * qy, qz * qz);
        let (xy, xz, yz) = (qx * qy, qx * qz, qy * qz);
        let (wx, wy, wz) = (qw * qx, qw * qy, qw * qz);
        // 3x4 row-major affine matrix for M = T * R(q) * S (column j of R scaled by scale[j]).
        let transform = [
            (1. - 2. * (yy + zz)) * sx,
            (2. * (xy - wz)) * sy,
            (2. * (xz + wy)) * sz,
            x,
            (2. * (xy + wz)) * sx,
            (1. - 2. * (xx + zz)) * sy,
            (2. * (yz - wx)) * sz,
            y,
            (2. * (xz - wy)) * sx,
            (2. * (yz + wx)) * sy,
            (1. - 2. * (xx + yy)) * sz,
            z,
        ];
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

#[test]
fn m13_rotated_instance_transform() {
    use vectis_math::{DVec3, Quat};
    let q = Quat::from_euler_deg(23.0, -47.0, 31.0);
    let i = Instance {
        position: [3., 5., -2.],
        scale: [2., 4., 0.5],
        rotation: q.to_f32_xyzw(),
        ..Default::default()
    };
    let origin = [-256., 0., 128.];
    let d = InstanceDesc::from_slot(7, i, origin, 8192).unwrap();
    let v = DVec3::new(0.75, -0.5, 1.0);
    let m = d.transform;
    let got = [
        m[0] * v.x as f32 + m[1] * v.y as f32 + m[2] * v.z as f32 + m[3],
        m[4] * v.x as f32 + m[5] * v.y as f32 + m[6] * v.z as f32 + m[7],
        m[8] * v.x as f32 + m[9] * v.y as f32 + m[10] * v.z as f32 + m[11],
    ];
    let scaled = DVec3::new(
        v.x * i.scale[0] as f64,
        v.y * i.scale[1] as f64,
        v.z * i.scale[2] as f64,
    );
    let expected = q.rotate_vec3(scaled)
        + DVec3::new(
            (origin[0] + i.position[0]) as f64,
            (origin[1] + i.position[1]) as f64,
            (origin[2] + i.position[2]) as f64,
        );
    for (a, b) in got
        .into_iter()
        .zip([expected.x as f32, expected.y as f32, expected.z as f32])
    {
        assert!((a - b).abs() < 1e-4, "got={got:?} expected={expected:?}");
    }
}
