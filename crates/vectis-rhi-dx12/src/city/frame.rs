use super::*;
use vectis_render::{graph::Name, metrics::OcclusionStats};

#[derive(Clone, Debug, serde::Serialize)]
pub struct Telemetry {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vsm: Option<vectis_render::metrics::VsmStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mesh: Option<MeshStats>,
    pub frame: u64,
    pub fence: u64,
    pub frequency: u64,
    /// Last pass on the direct queue. Only comparable within this queue's lifetime.
    #[serde(skip)]
    pub gpu_end_tick: u64,
    pub gpu_ms: f64,
    pub passes: BTreeMap<Name, f64>,
    pub instances: u32,
    pub visible: u32,
    pub near: u32,
    pub triangles: u32,
    pub dropped: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occlusion: Option<OcclusionStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dxr: Option<DxrStats>,
}

#[derive(Debug)]
pub struct FrameResult {
    pub telemetry: Telemetry,
    pub cpu: Vec<(String, u32)>,
    pub gpu: Vec<(String, u32)>,
    pub commands: Vec<Command>,
    pub mapping: BTreeMap<u32, String>,
    /// Packed top-left-origin rows. Depth here still contains reversed device Z.
    pub data: BTreeMap<Channel, Vec<u8>>,
    /// Packed top-left-origin V0.4 linear HDR / lighting decomposition raw buffers.
    pub extra_data: BTreeMap<ExtraChannel, Vec<u8>>,
}
impl FrameResult {
    pub fn verify(&self) -> Result<()> {
        ensure!(
            self.telemetry.dropped == 0,
            "indirect command capacity exhausted"
        );
        ensure!(
            self.cpu == self.gpu,
            "CPU/GPU visible set mismatch ({}/{})",
            self.cpu.len(),
            self.gpu.len()
        );
        ensure!(
            self.gpu.len() == self.telemetry.visible as usize,
            "missing GPU diagnostics"
        );
        let names: BTreeSet<_> = self.gpu.iter().map(|(id, _)| id.as_str()).collect();
        ensure!(names.len() == self.gpu.len(), "repeated GPU instance");
        if let Some(data) = self.data.get(&Channel::EntityId) {
            for id in data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .filter(|&i| i != 0)
            {
                let entity = self
                    .mapping
                    .get(&id)
                    .with_context(|| format!("entity_id {id} has no persistent mapping"))?;
                ensure!(
                    names.contains(entity.as_str()),
                    "entity_id points to a culled object {entity}"
                );
            }
        }
        Ok(())
    }
    pub fn ids(&self) -> Result<Vec<u32>> {
        let bytes = self
            .data
            .get(&Channel::EntityId)
            .context("entity_id was not captured")?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect())
    }
}

struct Capture {
    images: BTreeMap<Channel, (ID3D12Resource, Footprint)>,
    extra_images: BTreeMap<ExtraChannel, (ID3D12Resource, Footprint)>,
    ao_in_ambient: bool,
    commands: ID3D12Resource,
    heat: Option<(ID3D12Resource, usize)>,
    slots: BTreeMap<u32, (String, Instance)>,
    cpu: Vec<(String, u32)>,
    wire: Option<Vec<u8>>,
}
impl Capture {
    fn new(
        d: &ID3D12Device,
        t: &Targets,
        s: &Storage,
        v: &View,
        origins: &[[f32; 4]],
        mesh: Option<&mesh::Flight>,
    ) -> Result<Self> {
        let mut images = BTreeMap::new();
        for &(ch, name) in t
            .core_targets
            .iter()
            .chain(std::iter::once(&(Channel::Depth, "depth")))
        {
            if !t.channels.contains(&ch) {
                continue;
            }
            let fp = Footprint::new(d, &t.resources[name]);
            let buf = readback(d, fp.len() as u64, &format!("{name}.readback"))?;
            images.insert(ch, (buf, fp));
        }
        let mut extra_images = BTreeMap::new();
        for &(ech, name) in &t.extra_targets {
            if !t.extra_channels.contains(&ech) {
                continue;
            }
            let fp = Footprint::new(d, &t.resources[name]);
            let buf = readback(d, fp.len() as u64, &format!("{name}.readback"))?;
            extra_images.insert(ech, (buf, fp));
        }
        let commands = readback(
            d,
            t.max_commands as u64 * size_of::<Command>() as u64,
            "commands.readback",
        )?;
        let heat = if t.channels.contains(&Channel::OverdrawLod) {
            let size = t.width as usize * t.height as usize * 4;
            Some((readback(d, size as u64, "fragments.readback")?, size))
        } else {
            None
        };
        let f = v.validate()?;
        let slots = s.slot_table();
        let cpu = s
            .commands(origins, &f)
            .iter()
            .map(|cmd| {
                let (name, instance) = &slots[&cmd.slot];
                let fallback = mesh
                    .is_some_and(|flight| flight.fallback.contains(&instance.draws[0].reserved));
                (name.clone(), if fallback { 1 } else { cmd.lod })
            })
            .collect();
        let wire = if v.channels.contains(&Channel::WireframeBounds) {
            Some(vectis_render::diagnostics::bounds_with_debug(
                &s.entities,
                (!s.rotations.is_empty()).then_some(&s.rotations),
                (!s.collision_debug.is_empty()).then_some(&s.collision_debug),
                &s.resident,
                s.library.chunk_size,
                v.camera,
                v.width,
                v.height,
                v.tree_depth,
            )?)
        } else {
            None
        };
        Ok(Self {
            images,
            extra_images,
            ao_in_ambient: t.ao_in_ambient,
            commands,
            heat,
            slots,
            cpu,
            wire,
        })
    }
    fn record(&self, list: &ID3D12GraphicsCommandList, t: &Targets) {
        unsafe {
            list.CopyBufferRegion(
                &self.commands,
                0,
                &t.resources["commands"],
                0,
                t.max_commands as u64 * size_of::<Command>() as u64,
            );
            if let Some((buf, n)) = &self.heat {
                list.CopyBufferRegion(buf, 0, &t.resources["fragments"], 0, *n as u64);
            }
        }
        for &(ch, name) in t
            .core_targets
            .iter()
            .chain(std::iter::once(&(Channel::Depth, "depth")))
        {
            if let Some((buf, fp)) = self.images.get(&ch) {
                fp.copy(list, &t.resources[name], buf, false);
            }
        }
        for &(ech, name) in &t.extra_targets {
            if let Some((buf, fp)) = self.extra_images.get(&ech) {
                fp.copy(list, &t.resources[name], buf, false);
            }
        }
    }
    fn unpack(self, out: &mut FrameResult) -> Result<()> {
        for (ch, (buf, layout)) in self.images {
            out.data.insert(
                ch,
                layout
                    .unpack(&buf)
                    .with_context(|| format!("readback {ch:?}"))?,
            );
        }
        for (ech, (buf, layout)) in self.extra_images {
            out.extra_data.insert(
                ech,
                layout
                    .unpack(&buf)
                    .with_context(|| format!("readback {ech:?}"))?,
            );
        }
        if self.ao_in_ambient {
            if let Some(amb) = out.extra_data.get(&ExtraChannel::Ambient) {
                let mut ao_bytes = Vec::with_capacity(amb.len() / 4);
                for px in amb.as_chunks::<16>().0 {
                    ao_bytes.extend_from_slice(&px[12..16]);
                }
                out.extra_data.insert(ExtraChannel::Ao, ao_bytes);
            }
        }
        if let Some((buf, len)) = self.heat {
            out.data.insert(Channel::OverdrawLod, read(&buf, len)?);
        }
        if let Some(wire) = self.wire {
            out.data.insert(Channel::WireframeBounds, wire);
        }
        out.cpu = self.cpu;
        out.mapping = self
            .slots
            .values()
            .map(|(id, i)| (i.short_id, id.clone()))
            .collect();
        let len = out.telemetry.visible as usize * size_of::<Command>();
        let raw = read(&self.commands, len)?;
        let mut triangles = 0u64;
        for chunk in raw.as_chunks::<{ size_of::<Command>() }>().0 {
            let cmd: Command = bytemuck::pod_read_unaligned(chunk);
            let (id, i) = self
                .slots
                .get(&cmd.slot)
                .context("GPU returned a retired instance slot")?;
            ensure!(
                cmd.lod <= i.has_far && i.command(cmd.slot, cmd.lod) == cmd,
                "invalid indexed draw from GPU for {id}"
            );
            out.gpu.push((id.clone(), cmd.lod));
            out.commands.push(cmd);
            triangles += (cmd.count / 3) as u64;
        }
        out.gpu.sort();
        ensure!(
            triangles == out.telemetry.triangles as u64,
            "triangle counter disagrees with indirect stream"
        );
        Ok(())
    }
}

const MAX_STAMPS: u32 = 80;
const STATS_BYTES: u64 = 48 + targets::MESH_STATS_BYTES;
const HIZ_OFFSET: usize = size_of::<ViewData>() + size_of::<lighting::LightFrame>();
const WEATHER_OFFSET: usize = HIZ_OFFSET + size_of::<occlusion::HistoryFrame>();
const V04_OFFSET: usize = WEATHER_OFFSET + 16;
const V05_LIGHTING_OFFSET: usize = V04_OFFSET + size_of::<V04Frame>();
const V05_SHADOW_IBL_OFFSET: usize = V05_LIGHTING_OFFSET + size_of::<V05LightingFrame>();

#[repr(C, align(16))]
#[derive(Default, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct V04Frame {
    views: [u32; 4], // hdr_srv, fxaa_src_srv, env_srv, env_smp
    flags: [u32; 4], // shading_mode (0=pbr, 1=pure_texture), fxaa_smp, env_max_mip, dxr_has_alpha
}

#[repr(C, align(16))]
#[derive(Default, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct V05LightingFrame {
    lights: [u32; 4],    // [localLightsSrv, clusterSrv, clusterUav, activeLightCount]
    cluster: [f32; 4],   // [tileSizePx(32), tilesX, tilesY, slicesZ(16)]
    cluster_z: [f32; 4], // [near, far, logScale/invRange, logBias]
    diag: [u32; 4],      // [localDirectUav, shadowMaskUav, v05Flags, frameSeed]
}

#[repr(C, align(16))]
#[derive(Default, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct V05ShadowIblFrame {
    sun_shadow: [f32; 4], // [snappedSunZ, tanSunRadius, softSamples, pcssMaxTexels]
    local_shadow: [u32; 4], // [spotAtlasSrv, spotMatsSrv, spotShadowCount, tileSize(512)]
    ibl: [u32; 4],        // [irradianceSrv, prefilteredSrv, brdfLutSrv, envCubeSrv]
    ibl_params: [u32; 4], // [iblMaxMip(5), brdfSmp(2), cubeSmp(3), iblFlags]
}

const _: () = assert!(
    HIZ_OFFSET == 384
        && WEATHER_OFFSET == 480
        && V04_OFFSET == 496
        && V05_LIGHTING_OFFSET == 528
        && V05_SHADOW_IBL_OFFSET == 592
        && V05_SHADOW_IBL_OFFSET + size_of::<V05ShadowIblFrame>() == 656
);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WireVertex {
    position: [f32; 3],
    color: u32,
}
const _: () = assert!(size_of::<WireVertex>() == 16);

pub(super) struct Slot {
    pub slot_index: u32,
    mesh: Option<mesh::Flight>,
    allocator: ID3D12CommandAllocator,
    pub list: ID3D12GraphicsCommandList,
    view: ID3D12Resource,
    origins: ID3D12Resource,
    local_lights_buf: Option<(ID3D12Resource, u32)>,
    spot_mats_buf: Option<ID3D12Resource>,
    wire_buf: Option<(ID3D12Resource, usize)>,
    stats: ID3D12Resource,
    query: ID3D12QueryHeap,
    stamps: ID3D12Resource,
    passes: Vec<Name>,
    pub fence: u64,
    pub frame: u64,
    total: u32,
    history: Option<bool>,
    pub(super) rays: Option<raytracing::Flight>,
    pub(super) vsm: Option<vsm::Flight>,
    sun_upload: vsm::Upload,
    capture: Option<Capture>,
}
impl Slot {
    pub fn new(d: &ID3D12Device, chunks: usize, slot_index: u32) -> Result<Self> {
        let allocator = unsafe { d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }?;
        let list: ID3D12GraphicsCommandList =
            unsafe { d.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }?;
        set_d3d_name(&list, "city frame");
        unsafe { list.Close() }?;
        let mut query = None;
        unsafe {
            d.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: MAX_STAMPS,
                    NodeMask: 0,
                },
                &mut query,
            )
        }?;
        Ok(Self {
            slot_index,
            allocator,
            list,
            view: create_upload_buffer(d, &vec![0; vsm::VIEW_BYTES], "view constants")?,
            vsm: None,
            sun_upload: vsm::Upload::default(),
            origins: create_upload_buffer(d, &vec![0; 16 * chunks.max(1)], "chunk origins")?,
            local_lights_buf: None,
            spot_mats_buf: None,
            wire_buf: None,
            mesh: None,
            stats: readback(d, STATS_BYTES, "stats.readback")?,
            query: query.context("timestamp query heap")?,
            stamps: readback(d, MAX_STAMPS as u64 * 8, "timestamp.readback")?,
            passes: Vec::new(),
            fence: 0,
            frame: 0,
            total: 0,
            history: None,
            rays: None,
            capture: None,
        })
    }
    pub fn begin(&mut self, name: Name) {
        let i = self.passes.len() as u32 * 2;
        assert!(i + 1 < MAX_STAMPS);
        self.passes.push(name);
        unsafe {
            // SDK pix_win.h PIX_EVENT_ANSI_VERSION includes the trailing NUL.
            let label = std::ffi::CString::new(name).expect("static PIX label");
            self.list.BeginEvent(
                1,
                Some(label.as_ptr().cast()),
                label.as_bytes_with_nul().len() as u32,
            );
            self.list
                .EndQuery(&self.query, D3D12_QUERY_TYPE_TIMESTAMP, i);
        }
    }
    pub fn end(&self) {
        unsafe {
            self.list.EndQuery(
                &self.query,
                D3D12_QUERY_TYPE_TIMESTAMP,
                self.passes.len() as u32 * 2 - 1,
            );
            self.list.EndEvent();
        }
    }
    pub fn mesh_storage_fence(&self) -> Option<(&ID3D12Fence, u64)> {
        self.mesh
            .as_ref()
            .and_then(|f| f.storage_fence.as_ref().map(|(fence, v)| (fence, *v)))
    }
    pub fn mark_mesh_submitted(&self, graphics_fence: u64) {
        if let Some(flight) = &self.mesh {
            flight.mark_submitted(graphics_fence);
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        d: &ID3D12Device,
        p: &Pipelines,
        s: &Storage,
        t: &Targets,
        v: &View,
        mesh_source: Option<&mut (dyn MeshPageSource + 'static)>,
        completed_fence: u64,
        wire_overlay: bool,
        env_hdri: Option<store::HdriBinding>,
    ) -> Result<()> {
        let f = v.validate()?;
        self.total = u32::try_from(s.active_instance_count())?;
        let [az, el] = v.sun.unwrap_or(s.library.sun);
        let [x, y, z] = sun_direction_from_angles(az, el);
        let pos = v.camera.position;
        // Pack lighting scalars into the unused w lanes of the camera basis.
        let ray = |r: [f32; 4], w: f32| {
            let len2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            [r[0] / len2, r[1] / len2, r[2] / len2, w]
        };
        let constants = ViewData {
            rows: f.rows,
            planes: f.planes,
            lod: f.lod,
            sun: [x, y, z, v.exposure],
            counts: [
                self.total,
                v.capacity.unwrap_or(t.max_commands).min(t.max_commands),
                v.width,
                v.height,
            ],
            eye: [
                pos.x.rem_euclid(256.) as f32,
                pos.y as f32,
                pos.z.rem_euclid(256.) as f32,
                u8::from(v.environment) as f32,
            ],
            right: ray(f.rows[0], v.ibl_intensity),
            up: ray(f.rows[1], v.rtao_radius.unwrap_or_default()),
        };
        let origins = s.origins(&v.camera);
        self.mesh = t
            .mesh
            .as_ref()
            .map(|cache| cache.prepare(d, s, v, &origins, mesh_source, completed_fence))
            .transpose()?;
        let reference = v.reference.then(|| s.commands(&origins, &f));
        let transparent = if v.draws_blend() {
            s.blend_commands(&origins, &f, self.mesh.as_ref().map(|m| &m.fallback))
        } else {
            Vec::new()
        };
        let vb = t
            .visibility
            .as_ref()
            .filter(|_| v.draws_blend() && !v.lod_colors);
        if let Some(flight) = self.mesh.as_mut() {
            flight.stats.blend_draws = transparent.len() as u32;
            flight.stats.blend_triangles = transparent
                .iter()
                .map(|c| u64::from(c.count / 3) * u64::from(c.instances))
                .sum();
            flight.stats.visibility_buffer = vb.is_some();
            flight.stats.micro_raster = vb.is_some_and(|b| b.micro.is_some());
        }
        let aux = s.view_base + lighting::LIGHT_VIEWS;
        write(
            &self.view,
            vsm::PACKED_AUX,
            bytemuck::bytes_of(&[
                s.packed_traversal
                    .as_ref()
                    .map_or(0, |_| aux + store::TRAVERSAL_SRV),
                s.packed_cones
                    .as_ref()
                    .map_or(0, |_| aux + store::CONES_SRV),
                vb.map_or(0, |_| aux + store::VISIBILITY_SRV),
                vb.and_then(|b| b.micro.as_ref())
                    .map_or(0, |_| aux + store::MICRO_SRV),
            ]),
        )?;
        self.capture = if v.capture {
            Some(Capture::new(d, t, s, v, &origins, self.mesh.as_ref())?)
        } else {
            None
        };
        write(&self.view, 0, bytemuck::bytes_of(&constants))?;
        let [cut, pages] = self.mesh.as_ref().map_or([0; 2], |flight| {
            flight.bind_packed_cut(d, s, self.slot_index)
        });
        write(
            &self.view,
            V05_SHADOW_IBL_OFFSET + size_of::<V05ShadowIblFrame>(),
            bytemuck::bytes_of(&[
                v.cluster_lod_error.to_bits(),
                cut,
                pages,
                u32::from(t.packed_subpixel),
            ]),
        )?;
        let vt_config =
            s.vt.as_ref()
                .map_or([0; 4], |vt| vt.config(self.slot_index));
        write(&self.view, 672, bytemuck::bytes_of(&vt_config))?;
        let (lights, snapped_sun_z) = t.lighting.constants(v, s, [x, y, z]);
        self.vsm = if let Some(cache) = &t.vsm {
            let projection = vsm::Projection::new(&lights, [x, y, z]);
            let flight = cache.prepare(&mut self.sun_upload, &self.view, s, v, &f, projection)?;
            self.sun_upload.stage(d)?;
            Some(flight)
        } else {
            write(
                &self.view,
                vsm::OFFSET,
                bytemuck::bytes_of(&[0u32, 0, 0, s.instance_slot_capacity()]),
            )?;
            None
        };
        write(
            &self.view,
            size_of::<ViewData>(),
            bytemuck::bytes_of(&lights),
        )?;
        self.history = if let Some(h) = &t.hiz {
            let data = h.constants(v)?;
            write(&self.view, HIZ_OFFSET, bytemuck::bytes_of(&data))?;
            Some(data.delta[3] != 0.)
        } else {
            None
        };
        write(
            &self.view,
            WEATHER_OFFSET,
            bytemuck::bytes_of(&v.weather.gpu_constants(pos)),
        )?;
        let (env_srv, env_max_mip) = env_hdri
            .map(|h| (h.equirect_srv, h.equirect_max_mip))
            .unwrap_or((u32::MAX, 0));
        let v04_frame = V04Frame {
            views: [
                if t.has_hdr { t.hdr_srv } else { u32::MAX },
                if t.fxaa { t.fxaa_src_srv } else { u32::MAX },
                env_srv,
                s.env_sampler,
            ],
            flags: [
                u32::from(v.shading_mode == ShadingMode::PureTexture),
                s.fxaa_sampler,
                env_max_mip,
                u32::from(s.any_alpha()),
            ],
        };
        write(&self.view, V04_OFFSET, bytemuck::bytes_of(&v04_frame))?;

        // V0.5 M25/M26/M27 frame upload: clustered local lights, soft/spot shadows, Split-Sum IBL.
        let packed = local_lights::pack_lights(v)?;
        let active_light_count = u32::try_from(packed.gpu_lights.len())?;
        let base2 = s.view_base + lighting::LIGHT_VIEWS;
        let local_lights_srv = if active_light_count > 0 {
            let srv_slot = base2 + 4 + self.slot_index;
            let needs_alloc = self
                .local_lights_buf
                .as_ref()
                .is_none_or(|(_, cap)| *cap < active_light_count);
            if needs_alloc {
                let cap = active_light_count.next_power_of_two().max(64);
                let bytes = u64::from(cap) * size_of::<GpuLocalLight>() as u64;
                let buf = allocate(
                    d,
                    &buffer_desc(bytes),
                    D3D12_HEAP_TYPE_UPLOAD,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    "local lights upload",
                )?;
                let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_UNKNOWN,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 0,
                            NumElements: cap,
                            StructureByteStride: size_of::<GpuLocalLight>() as u32,
                            Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                        },
                    },
                };
                unsafe {
                    d.CreateShaderResourceView(&buf, Some(&srv_desc), s.texture_heap.at(srv_slot));
                }
                self.local_lights_buf = Some((buf, cap));
            }
            let (buf, _) = self.local_lights_buf.as_ref().unwrap();
            write(buf, 0, bytemuck::cast_slice(&packed.gpu_lights))?;
            srv_slot
        } else {
            u32::MAX
        };

        let spot_shadow_count = u32::try_from(packed.spot_mats.len())?;
        if t.local_lights.spot_shadows {
            let mats_bytes =
                local_lights::MAX_SPOT_SHADOWS * size_of::<local_lights::SpotShadowMat>();
            if self.spot_mats_buf.is_none() {
                self.spot_mats_buf = Some(create_upload_buffer(
                    d,
                    &vec![0u8; mats_bytes],
                    "spot shadow mats upload",
                )?);
            }
            let mut padded =
                [local_lights::SpotShadowMat::default(); local_lights::MAX_SPOT_SHADOWS];
            for (dst, src) in padded.iter_mut().zip(&packed.spot_mats) {
                *dst = *src;
            }
            let buf = self.spot_mats_buf.as_ref().unwrap();
            write(buf, 0, bytemuck::cast_slice(&padded))?;
        }

        let (cluster_z, is_ortho) = local_lights::cluster_z_params(&v.camera);
        // The top byte is a display selector, independent of captured channels.
        let mut v05_flags = v.display.map_or(0, |mode| (mode as u32) << 24);
        if v.soft_shadows {
            v05_flags |= local_lights::V05_FLAG_SOFT_SHADOWS;
        }
        if v.local_shadows {
            v05_flags |= local_lights::V05_FLAG_LOCAL_SHADOWS;
        }
        if v.capture {
            v05_flags |= local_lights::V05_FLAG_CAPTURE;
        }
        if is_ortho {
            v05_flags |= local_lights::V05_FLAG_CLUSTER_ORTHO;
        }
        if t.local_lights.active_lights && active_light_count > 0 {
            v05_flags |= local_lights::V05_FLAG_LOCAL_LIGHTS_ACTIVE;
        }
        let v05_lighting = V05LightingFrame {
            lights: [
                local_lights_srv,
                t.local_lights.cluster_srv,
                t.local_lights.cluster_uav,
                active_light_count,
            ],
            cluster: [
                local_lights::CLUSTER_TILE_SIZE as f32,
                t.local_lights.tiles_x as f32,
                t.local_lights.tiles_y as f32,
                local_lights::CLUSTER_SLICES_Z as f32,
            ],
            cluster_z,
            diag: [
                t.local_direct_uav,
                t.shadow_mask_uav,
                v05_flags,
                (self.frame & 0xFFFF_FFFF) as u32,
            ],
        };
        write(
            &self.view,
            V05_LIGHTING_OFFSET,
            bytemuck::bytes_of(&v05_lighting),
        )?;

        let tan_sun = f64::from(v.sun_angular_radius_deg).to_radians().tan() as f32;
        let dxr_soft_samples = if v.capture { 8.0_f32 } else { 4.0_f32 };
        let (ibl_srvs, ibl_max_mip, ibl_flags) = if let Some(hb) = env_hdri {
            (
                [
                    hb.irradiance_srv,
                    hb.prefiltered_srv,
                    hb.brdf_lut_srv,
                    hb.env_cube_srv,
                ],
                hb.prefiltered_max_mip,
                if v.ibl_mode == IblMode::SplitSum {
                    local_lights::V05_IBL_FLAG_SPLIT_SUM
                } else {
                    0
                },
            )
        } else {
            ([u32::MAX; 4], 0, 0)
        };
        let v05_shadow_ibl = V05ShadowIblFrame {
            sun_shadow: [snapped_sun_z, tan_sun, dxr_soft_samples, 10.0],
            local_shadow: [
                t.local_lights.spot_atlas_srv,
                t.local_lights.spot_mats_srv,
                spot_shadow_count,
                local_lights::SPOT_TILE_SIZE,
            ],
            ibl: ibl_srvs,
            ibl_params: [
                ibl_max_mip,
                s.ibl_brdf_sampler,
                s.ibl_cube_sampler,
                ibl_flags,
            ],
        };
        write(
            &self.view,
            V05_SHADOW_IBL_OFFSET,
            bytemuck::bytes_of(&v05_shadow_ibl),
        )?;
        write(&self.origins, 0, bytemuck::cast_slice(&origins))?;
        let wire_verts = if !wire_overlay || v.display == Some(DisplayMode::Overdraw) {
            // Release per-slot upload buffer when overlay is disabled (0 bytes overhead).
            self.wire_buf = None;
            0
        } else if v.channels.contains(&Channel::Rgb) && !s.collision_debug.is_empty() {
            let mut segs = Vec::new();
            vectis_render::diagnostics::emit_collision_segments(
                &s.collision_debug,
                v.camera.position,
                &mut segs,
            );
            if segs.is_empty() {
                0
            } else {
                let mut verts = Vec::with_capacity(segs.len() * 2);
                for (a, b, rgba) in segs {
                    let color = u32::from_le_bytes(rgba);
                    verts.push(WireVertex { position: a, color });
                    verts.push(WireVertex { position: b, color });
                }
                let bytes: &[u8] = bytemuck::cast_slice(&verts);
                let needs_alloc = self
                    .wire_buf
                    .as_ref()
                    .is_none_or(|(_, cap)| *cap < bytes.len());
                if needs_alloc {
                    let cap = bytes.len().next_power_of_two().max(4096);
                    let buf = allocate(
                        d,
                        &buffer_desc(cap as u64),
                        D3D12_HEAP_TYPE_UPLOAD,
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                        "wireframe overlay vertices",
                    )?;
                    self.wire_buf = Some((buf, cap));
                }
                let (buf, _) = self.wire_buf.as_ref().unwrap();
                write(buf, 0, bytes)?;
                u32::try_from(verts.len())?
            }
        } else {
            0
        };
        self.passes.clear();
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
        }
        self.begin("upload");
        if let Some(vt) = &s.vt {
            vt.begin(&self.list, self.slot_index as usize);
        }
        s.record_uploads(&self.list);
        self.end();
        unsafe {
            let list = &self.list;
            list.SetDescriptorHeaps(&[
                Some(s.texture_heap.heap.clone()),
                Some(s.sampler_heap.heap.clone()),
            ]);
            list.SetComputeRootSignature(&p.root);
            list.SetGraphicsRootSignature(&p.root);
            list.SetComputeRootConstantBufferView(1, addr(&self.view));
            list.SetGraphicsRootConstantBufferView(1, addr(&self.view));
            for (i, address) in s.srvs(&self.origins).into_iter().enumerate() {
                list.SetComputeRootShaderResourceView(2 + i as u32, address);
                list.SetGraphicsRootShaderResourceView(2 + i as u32, address);
            }
            list.SetComputeRootUnorderedAccessView(8, addr(&t.resources["stats"]));
            list.SetComputeRootUnorderedAccessView(9, addr(&t.resources["commands"]));
            list.IASetIndexBuffer(Some(&s.index_view()));
            if let Some(flight) = &self.mesh {
                flight.bind(list, t);
            }
        }
        let (reset, cull) = if t.mesh.is_some() {
            let mesh = p
                .mesh_cull
                .as_ref()
                .context("meshlet cull pipeline missing")?;
            (&mesh.reset, &mesh.cull)
        } else {
            (&p.reset, &p.cull)
        };
        t.viewport(&self.list);
        for (name, batch) in &t.plan.passes {
            self.begin(name);
            let list = &self.list;
            barriers(list, &t.resources, batch);
            unsafe {
                match *name {
                    "dxr_build" => {
                        self.rays = Some(t.rays.record(d, list, s, &self.origins)?);
                    }
                    "reset" => {
                        list.SetPipelineState(reset);
                        list.Dispatch(1, 1, 1);
                    }
                    "cull" => {
                        list.SetPipelineState(cull);
                        list.Dispatch(self.total.div_ceil(64).max(1), 1, 1);
                    }
                    "sun_depth" if t.lighting.virtual_sun => {
                        self.vsm
                            .as_ref()
                            .context("missing virtual sun plan")?
                            .draw(list, p, t, &self.sun_upload)?;
                    }
                    "sun_reset" | "sun_cull" | "sun_depth" | "atmosphere" | "cloud_lattice"
                    | "cloud_integrate" => t.lighting_pass(name, list, p)?,
                    "local_shadow_reset" | "local_shadow_cull" | "local_shadow_depth"
                    | "light_cull" => {
                        t.local_light_pass(name, list, p, self.spot_mats_buf.as_ref())?
                    }
                    "hiz_depth" => match vb {
                        Some(buffer) => buffer.draw(t, list, p, true)?,
                        None => t.occlusion_pass(name, list, p, None)?,
                    },
                    "hiz_reset" | "hiz_first" | "hiz_reduce" | "hiz_retest" => {
                        t.occlusion_pass(name, list, p, vb)?
                    }
                    "mesh_args_early" => t.build_mesh_args(list, p, true)?,
                    "mesh_args" => t.build_mesh_args(list, p, false)?,
                    "clear_diag" => t.clear_diag(list, p)?,
                    "diag_depth" => match vb {
                        Some(buffer) => buffer.draw(t, list, p, false)?,
                        None => t.diag_depth(list, p, reference.as_deref())?,
                    },
                    "opaque" => {
                        t.opaque(list, p, reference.as_deref(), v, vb)?;
                        if !transparent.is_empty() {
                            self.end();
                            self.begin("blend");
                            t.blend_pass(&self.list, p, v, &transparent);
                        }
                    }
                    "tonemap" => {
                        if v.display != Some(DisplayMode::Overdraw) {
                            t.tonemap(list, p)?;
                        }
                        if !t.fxaa {
                            t.display_overlay(list, p, v, self.total)?;
                        }
                        if !t.fxaa && wire_verts > 0 {
                            let (buf, _) = self.wire_buf.as_ref().unwrap();
                            t.wireframe_overlay(list, p, buf, wire_verts)?;
                        }
                    }
                    "fxaa" => {
                        if v.display != Some(DisplayMode::Overdraw) {
                            t.fxaa(list, p)?;
                        }
                        t.display_overlay(list, p, v, self.total)?;
                        if wire_verts > 0 {
                            let (buf, _) = self.wire_buf.as_ref().unwrap();
                            t.wireframe_overlay(list, p, buf, wire_verts)?;
                        }
                    }
                    "clear_heat" => {
                        if v.display.is_none_or(|mode| mode == DisplayMode::Overdraw) {
                            list.SetComputeRootUnorderedAccessView(
                                10,
                                addr(&t.resources["fragments"]),
                            );
                            list.SetPipelineState(p.clear_heat.as_ref().expect("clear_heat PSO"));
                            list.Dispatch(v.width.div_ceil(8), v.height.div_ceil(8), 1);
                        }
                    }
                    "overdraw" => t.capture_overdraw(list, p, reference.as_deref()),
                    "resolve" => {
                        list.CopyBufferRegion(&self.stats, 0, &t.resources["stats"], 0, 16);
                        if t.mesh.is_some() {
                            list.CopyBufferRegion(
                                &self.stats,
                                48,
                                &t.resources["mesh_stats"],
                                0,
                                targets::MESH_STATS_BYTES,
                            );
                        }
                        if t.hiz.is_some() {
                            list.CopyBufferRegion(
                                &self.stats,
                                16,
                                &t.resources["early_count"],
                                0,
                                16,
                            );
                            list.CopyBufferRegion(
                                &self.stats,
                                32,
                                &t.resources["late_count"],
                                0,
                                16,
                            );
                        }
                        if let Some(capture) = &self.capture {
                            capture.record(list, t);
                        }
                    }
                    _ => anyhow::bail!("unknown render pass {name}"),
                }
            }
            self.end();
        }
        barriers(&self.list, &t.resources, &t.plan.finish);
        if let Some(vt) = &s.vt {
            vt.end(&self.list, self.slot_index as usize);
        }
        Ok(())
    }
    pub fn close(&self) -> Result<()> {
        unsafe {
            self.list.ResolveQueryData(
                &self.query,
                D3D12_QUERY_TYPE_TIMESTAMP,
                0,
                self.passes.len() as u32 * 2,
                &self.stamps,
                0,
            );
            self.list.Close().context("close frame command list")?;
        }
        Ok(())
    }
    pub fn resolve(&mut self, frequency: u64) -> Result<FrameResult> {
        // Only reached after this slot's queue fence. Drop the scratch buffers
        // and release our reference to the retired acceleration structures.
        let dxr = self.rays.take().map(|flight| flight.stats);
        let times = read(&self.stamps, self.passes.len() * 16)?;
        let times: Vec<u64> = times
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b))
            .collect();
        ensure!(
            frequency > 0 && !times.is_empty() && times.windows(2).all(|p| p[1] >= p[0]),
            "missing or nonmonotonic GPU timestamps"
        );
        let ms = |a: u64, b: u64| (b - a) as f64 * 1000. / frequency as f64;
        let passes = self
            .passes
            .iter()
            .enumerate()
            .map(|(i, &name)| (name, ms(times[2 * i], times[2 * i + 1])))
            .collect();
        let gpu_end_tick = *times.last().unwrap();
        let gpu_ms = ms(times[0], gpu_end_tick);
        ensure!(gpu_ms > 0., "zero GPU timestamp interval");
        let counts = read(
            &self.stats,
            if self.mesh.is_some() {
                STATS_BYTES as usize
            } else if self.history.is_some() {
                48
            } else {
                16
            },
        )?;
        let [visible, triangles, dropped, near]: [u32; 4] =
            bytemuck::pod_read_unaligned(&counts[..16]);
        ensure!(
            near <= visible && visible + dropped <= self.total,
            "invalid GPU counters"
        );
        let occlusion = if let Some(history_valid) = self.history {
            let [early, te, candidates, ne]: [u32; 4] =
                bytemuck::pod_read_unaligned(&counts[16..32]);
            let [recovered, tl, _, nl]: [u32; 4] = bytemuck::pod_read_unaligned(&counts[32..48]);
            ensure!(
                early <= visible
                    && candidates == visible - early
                    && recovered <= candidates
                    && (history_valid || candidates == 0)
                    && te <= triangles
                    && tl <= triangles - te
                    && ne <= early
                    && nl <= recovered
                    && ne + nl <= near,
                "inconsistent Hi-Z counters"
            );
            Some(OcclusionStats {
                history_valid,
                early,
                candidates,
                recovered,
                culled: candidates - recovered,
                submitted: early + recovered,
                triangles: te + tl,
                near: ne + nl,
            })
        } else {
            None
        };
        let mesh = if let Some(flight) = self.mesh.take() {
            let [meshlets, culled, submitted, occluded_meshlets]: [u32; 4] =
                bytemuck::pod_read_unaligned(&counts[48..64]);
            let [backfaces, subpixel, subpixel_meshlets]: [u32; 3] =
                bytemuck::pod_read_unaligned(&counts[92..104]);
            let [traversal_candidates, traversal_lanes, traversal_visited, cone_culled, blend_meshlets,
                micro_triangles, micro_pixels, micro_overflow, micro_clusters, micro_tiles]: [u32; 10] =
                bytemuck::pod_read_unaligned(&counts[104..144]);
            ensure!(
                traversal_lanes <= traversal_candidates
                    && traversal_visited <= traversal_candidates
                    && cone_culled <= culled
                    && blend_meshlets <= culled - cone_culled
                    && u64::from(micro_pixels) <= u64::from(micro_triangles) * 16
                    && micro_tiles <= micro_clusters
                    && micro_clusters.saturating_add(micro_overflow)
                        <= meshlets.saturating_sub(culled)
                    && (flight.stats.micro_raster
                        || (micro_triangles | micro_overflow | micro_clusters) == 0),
                "inconsistent packed visibility counters"
            );
            ensure!(
                occluded_meshlets <= culled
                    && subpixel_meshlets <= culled - occluded_meshlets
                    && culled <= meshlets
                    && backfaces <= submitted
                    && subpixel <= submitted - backfaces
                    && micro_triangles <= submitted - backfaces - subpixel
                    && submitted <= occlusion.as_ref().map_or(triangles, |o| o.triangles)
                    && (occlusion.is_some() || occluded_meshlets == 0)
                    && (meshlets - culled..=(meshlets - culled).saturating_mul(64))
                        .contains(&submitted)
                    // A visible instance AABB can have an empty cut when all
                    // its individual page / group bounds miss the camera.
                    && (flight.stats.streaming || meshlets >= occlusion.as_ref().map_or(visible, |o| o.submitted)),
                "inconsistent mesh shader counters"
            );
            Some(MeshStats {
                meshlets,
                culled,
                occluded_meshlets,
                lod_histogram: bytemuck::pod_read_unaligned(&counts[64..88]),
                lod_skipped: flight
                    .stats
                    .lod_skipped
                    .saturating_add(bytemuck::pod_read_unaligned(&counts[88..92])),
                backfaces,
                subpixel,
                subpixel_meshlets,
                triangles: submitted,
                traversal_candidates,
                traversal_lanes,
                traversal_visited,
                cone_culled,
                blend_meshlets,
                micro_triangles,
                micro_pixels,
                micro_overflow,
                micro_clusters,
                micro_tiles,
                ..flight.stats
            })
        } else {
            None
        };
        let telemetry = Telemetry {
            vsm: self.vsm.take().map(|flight| flight.stats),
            mesh,
            dxr,
            occlusion,
            frame: self.frame,
            fence: self.fence,
            frequency,
            gpu_end_tick,
            gpu_ms,
            passes,
            instances: self.total,
            visible,
            triangles,
            dropped,
            near,
        };
        let mut out = FrameResult {
            telemetry,
            cpu: Vec::new(),
            gpu: Vec::new(),
            commands: Vec::new(),
            mapping: BTreeMap::new(),
            data: BTreeMap::new(),
            extra_data: BTreeMap::new(),
        };
        if let Some(capture) = self.capture.take() {
            capture.unpack(&mut out)?;
        }
        Ok(out)
    }
}

impl FrameResult {
    pub fn export(&self, view: &View, folder: &Path) -> Result<BTreeMap<Channel, PathBuf>> {
        let (files, _) = self.export_extended(view, folder)?;
        Ok(files)
    }

    pub fn export_extended(
        &self,
        view: &View,
        folder: &Path,
    ) -> Result<(BTreeMap<Channel, PathBuf>, BTreeMap<String, PathBuf>)> {
        let levels: BTreeMap<_, _> = self.gpu.iter().map(|(k, l)| (k, *l)).collect();
        let lods: BTreeMap<_, _> = self
            .mapping
            .iter()
            .filter_map(|(&id, name)| levels.get(name).map(|&l| (id, l)))
            .collect();
        let (files, extra_files) = vectis_render::diagnostics::Export {
            width: view.width,
            height: view.height,
            camera: view.camera,
            channels: &view.channels,
            raw: &self.data,
            lods: view.lod_colors.then_some(&lods),
        }
        .save_extended(
            folder,
            &view.extra_channels,
            &self.extra_data,
            view.exposure,
            view.shading_mode,
        )?;
        let info = serde_json::json!({
            "telemetry": self.telemetry,
            "cpu": self.cpu,
            "gpu": self.gpu,
            "short_id_to_entity": self.mapping,
            "exposure": view.exposure,
            "ibl_intensity": view.ibl_intensity,
            "rtao_radius": view.rtao_radius,
            "shading_mode": view.shading_mode.as_str(),
            "fxaa": view.fxaa,
            "extra_channels": extra_files,
            "lod_pixels": view.lod_pixels,
            "environment": view.environment,
            "shadows": view.shadows,
            "physical_sky": view.physical_sky,
            "hi_z": view.hi_z,
            "weather": view.weather,
            "bvh_depth": view.tree_depth,
            "cpu_reference": view.reference
        });
        std::fs::write(folder.join("draws.json"), serde_json::to_vec(&info)?)?;
        Ok((files, extra_files))
    }
}
