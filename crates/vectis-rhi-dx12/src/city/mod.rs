//! GPU driven static glTF renderer. One direct queue covers copies, compute,
//! indexed draws, diagnostics and timestamp resolve.
use anyhow::{anyhow, ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::mem::{size_of, ManuallyDrop};
use std::path::{Path, PathBuf};
use vectis_math::{Camera, ChunkCoord};
use vectis_protocol::{
    AdapterSelection, DiagnosticChannel as Channel, DxcToolInfo, ErrorCode, ProtocolError,
    SnapshotEntityRecord,
};
pub use vectis_render::diagnostics::{ExtraChannel, ShadingMode, ALL_EXTRA_CHANNELS};
use vectis_render::scene::*;
use windows::core::Interface;
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};

use crate::box_mrt::{
    buffer_desc, create_upload_buffer, heap_props, record_transition, sun_direction_from_angles,
};
use crate::device::{set_d3d_name, Dx12Context};

pub mod hdri;
pub mod ibl;
mod lighting;
mod local_lights;
mod mesh;
mod raytracing;
pub use mesh::{MeshPageBatch, MeshPageLoaded, MeshPageRequest, MeshPageSource, MeshStats};
pub use raytracing::DxrStats;
mod occlusion;
use lighting::Lighting;
use occlusion::Occlusion;
mod memory;
mod mips;
mod pipeline;
mod store;
use memory::*;
use pipeline::*;
use store::Storage;
pub use store::{MemoryStats, Transfer};

pub const ALL: [Channel; 7] = [
    Channel::Rgb,
    Channel::EntityId,
    Channel::Albedo,
    Channel::Normal,
    Channel::Depth,
    Channel::WireframeBounds,
    Channel::OverdrawLod,
];

pub fn protocol_error(error: anyhow::Error) -> ProtocolError {
    if let Some(e) = error.downcast_ref::<ProtocolError>() {
        return e.clone();
    }
    ProtocolError::new(ErrorCode::Dx12Error, format!("{error:#}"))
}

mod frame;
pub mod surface;
mod targets;
use frame::Slot;
pub use frame::{FrameResult, Telemetry};
use targets::Targets;

/// V0.5 Image-Based Lighting shading mode when an environment map (`hdri_path`) is active.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IblMode {
    #[default]
    SplitSum,
    Legacy,
}

impl IblMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SplitSum => "split_sum",
            Self::Legacy => "legacy",
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Result<Self> {
        match s {
            "split_sum" => Ok(Self::SplitSum),
            "legacy" => Ok(Self::Legacy),
            other => {
                anyhow::bail!("invalid ibl_mode '{other}' (expected 'split_sum' or 'legacy')")
            }
        }
    }
}

impl std::str::FromStr for IblMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::from_str(s)
    }
}

#[derive(Clone, Debug)]
pub struct View {
    pub width: u32,
    pub height: u32,
    pub camera: Camera,
    pub channels: BTreeSet<Channel>,
    pub extra_channels: BTreeSet<ExtraChannel>,
    pub lod_pixels: f32,
    pub exposure: f32,
    pub shading_mode: ShadingMode,
    pub fxaa: bool,
    pub hdri_path: Option<PathBuf>,
    pub sun: Option<[f64; 2]>,
    pub environment: bool,
    pub shadows: bool,
    pub hi_z: bool,
    pub physical_sky: bool,
    pub mesh_shaders: bool,
    pub virtual_geometry: bool,
    /// Byte limit for meshlet pages, separate from the indexed fallback scene.
    pub mesh_budget: u64,
    pub dxr: bool,
    pub weather: vectis_protocol::Weather,
    pub local_lights_enabled: bool,
    pub local_lights: Vec<vectis_protocol::LocalLightSpec>,
    pub soft_shadows: bool,
    pub sun_angular_radius_deg: f32,
    pub local_shadows: bool,
    pub ibl_mode: IblMode,
    pub capacity: Option<u32>,
    pub reference: bool,
    pub capture: bool,
    pub lod_colors: bool,
    pub tree_depth: Option<usize>,
}
impl View {
    pub fn new(width: u32, height: u32, camera: impl Into<Camera>) -> Self {
        Self {
            width,
            height,
            camera: camera.into(),
            channels: [Channel::Rgb].into(),
            extra_channels: BTreeSet::new(),
            lod_pixels: 55.,
            exposure: 1.,
            shading_mode: ShadingMode::Pbr,
            fxaa: false,
            hdri_path: None,
            sun: None,
            environment: true,
            shadows: false,
            hi_z: false,
            physical_sky: false,
            mesh_shaders: false,
            virtual_geometry: false,
            mesh_budget: 16 << 20,
            dxr: false,
            weather: Default::default(),
            local_lights_enabled: true,
            local_lights: Vec::new(),
            soft_shadows: false,
            sun_angular_radius_deg: vectis_protocol::DEFAULT_SUN_ANGULAR_RADIUS_DEG as f32,
            local_shadows: false,
            ibl_mode: IblMode::SplitSum,
            capacity: None,
            reference: false,
            capture: true,
            lod_colors: false,
            tree_depth: Some(3),
        }
    }
    pub fn all(mut self) -> Self {
        self.channels = ALL.into();
        self
    }
    pub fn needs_hdr(&self) -> bool {
        self.channels.contains(&Channel::Rgb) || self.extra_channels.contains(&ExtraChannel::Hdr)
    }
    pub fn needs_lighting(&self) -> bool {
        self.needs_hdr()
            || self.extra_channels.iter().any(|c| {
                matches!(
                    c,
                    ExtraChannel::Direct
                        | ExtraChannel::Ambient
                        | ExtraChannel::Reflection
                        | ExtraChannel::Emissive
                        | ExtraChannel::LocalDirect
                        | ExtraChannel::ShadowMask
                )
            })
    }
    pub fn needs_opaque(&self) -> bool {
        self.needs_lighting()
            || !self.extra_channels.is_empty()
            || self.channels.iter().any(|c| {
                matches!(
                    c,
                    Channel::EntityId | Channel::Albedo | Channel::Normal | Channel::Depth
                )
            })
            || (self.lod_colors && self.channels.contains(&Channel::OverdrawLod))
    }
    /// Apply the same rendering request to an interactive, benchmark or frozen view.
    pub fn apply_options(&mut self, options: vectis_protocol::RenderOptions) {
        self.hi_z = options.hi_z;
        self.shadows = options.shadows;
        self.physical_sky = options.physical_sky;
        self.mesh_shaders = options.mesh_shaders || options.virtual_geometry;
        self.virtual_geometry = options.virtual_geometry;
        self.mesh_budget = options.mesh_budget;
        self.dxr = options.dxr;
        if let Some(exp) = options.exposure {
            self.exposure = exp;
        }
        if let Some(ref mode) = options.shading_mode {
            if let Ok(parsed) = ShadingMode::parse(mode) {
                self.shading_mode = parsed;
            }
        }
        if let Some(fxaa) = options.fxaa {
            self.fxaa = fxaa;
        }
        if let Some(ref hdri) = options.hdri_path {
            self.hdri_path = Some(PathBuf::from(hdri));
        }
        if let Some(local_lights) = options.local_lights {
            self.local_lights_enabled = local_lights;
        }
        if let Some(soft_shadows) = options.soft_shadows {
            self.soft_shadows = soft_shadows;
        }
        if let Some(deg) = options.sun_angular_radius_deg {
            self.sun_angular_radius_deg = deg as f32;
        }
        if let Some(local_shadows) = options.local_shadows {
            self.local_shadows = local_shadows;
        }
        if let Some(ref mode) = options.ibl_mode {
            if let Ok(parsed) = IblMode::from_str(mode) {
                self.ibl_mode = parsed;
            }
        }
        for name in &options.extra_channels {
            if let Some(ech) = ExtraChannel::parse(name) {
                self.extra_channels.insert(ech);
            }
        }
    }
    fn validate(&self) -> Result<vectis_math::Frustum> {
        self.weather.validate()?;
        ensure!(
            !self.virtual_geometry || self.mesh_budget > 0,
            "mesh page budget must be positive"
        );
        ensure!(
            self.width > 0
                && self.height > 0
                && self.width <= 16384
                && self.height <= 16384
                && (self.width as u64 * self.height as u64) <= 33_554_432,
            "invalid capture dimensions"
        );
        ensure!(
            self.exposure.is_finite()
                && self.exposure > 0.
                && self.sun.is_none_or(|s| s.into_iter().all(f64::is_finite)),
            "invalid exposure or sun direction"
        );
        ensure!(
            self.sun_angular_radius_deg.is_finite()
                && self.sun_angular_radius_deg > 0.0
                && self.sun_angular_radius_deg <= 45.0,
            "invalid sun_angular_radius_deg"
        );
        ensure!(
            !self.channels.is_empty() || !self.extra_channels.is_empty(),
            "empty diagnostic channel request"
        );
        self.camera
            .prepare(self.height, self.lod_pixels)
            .map_err(|m| anyhow!(m))
    }
}

/// The selected path is part of the measurement. In particular, a successful
/// fallback must never be counted as a run of a missing hardware feature.
#[derive(Clone, Debug, Default, serde::Serialize, PartialEq, Eq)]
pub struct RenderPath {
    pub mesh_shaders: bool,
    pub virtual_geometry: bool,
    pub dxr: bool,
    pub clouds: bool,
    pub fallback: Vec<&'static str>,
}

impl RenderPath {
    fn select(v: &View, supports_mesh: bool, supports_dxr: bool) -> Self {
        let mut path = Self::default();
        let lit = v.needs_lighting() && v.shading_mode == ShadingMode::Pbr;
        let opaque = v.needs_opaque();
        if v.mesh_shaders || v.virtual_geometry {
            if v.reference {
                path.fallback.push("CPU reference uses indexed draws");
            } else if !supports_mesh {
                path.fallback
                    .push("Mesh Shader Tier 1 unavailable, using indexed draws");
            } else if !opaque {
                path.fallback.push("no opaque pass requested");
            } else {
                path.mesh_shaders = true;
                path.virtual_geometry = v.virtual_geometry;
            }
        }
        if v.dxr {
            if !supports_dxr {
                path.fallback
                    .push("DXR 1.1 unavailable, using raster lighting");
            } else if !lit {
                path.fallback.push("DXR requires the RGB channel");
            } else {
                path.dxr = true;
            }
        }
        if v.local_shadows && lit && !path.dxr && local_lights::has_shadow_casting_points(v) {
            path.fallback.push(
                "DXR 1.1 unavailable: point-light shadows skipped (spot lights use 4x4 2048x2048 shadow atlas)",
            );
        }
        path.clouds = v.weather.enabled && v.weather.coverage > 0. && v.environment && lit;
        path
    }
}

type DisplayFn<'a> = dyn FnMut(&ID3D12GraphicsCommandList, &BTreeMap<&'static str, ID3D12Resource>) -> Result<()>
    + 'a;
pub struct Renderer {
    ctx: Dx12Context,
    dxc: DxcToolInfo,
    pipelines: Pipelines,
    storage: Storage,
    mesh_source: Option<Box<dyn MeshPageSource>>,
    debug_wireframe_overlay: bool,
    targets: Option<Targets>,
    free: Vec<Slot>,
    pending: VecDeque<Slot>,
    ready: VecDeque<FrameResult>,
    frequency: u64,
    queue_wait: std::time::Duration,
}

pub struct Hold {
    gate: ID3D12Fence,
}
impl Hold {
    pub fn release(self) -> Result<()> {
        unsafe { self.gate.Signal(1) }?;
        Ok(())
    }
}
impl Drop for Hold {
    fn drop(&mut self) {
        let _ = unsafe { self.gate.Signal(1) };
    }
}

impl Renderer {
    pub fn new(
        library: Library,
        adapter: &AdapterSelection,
        debug: bool,
        gbv: bool,
        budget: u64,
    ) -> Result<Self> {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/city.hlsl");
        Self::with_shader(library, adapter, debug, gbv, budget, source)
    }
    pub fn with_shader(
        library: Library,
        adapter: &AdapterSelection,
        debug: bool,
        gbv: bool,
        budget: u64,
        path: std::path::PathBuf,
    ) -> Result<Self> {
        vectis_protocol::validate_debug_flags(debug, gbv)?;
        let (a, mut info) = crate::select_adapter(adapter, debug)?;
        let dxc = crate::discover_dxc()?;
        let caps = crate::probe_adapter_capabilities(&a, &info, Some(&dxc), debug);
        if !caps.device_created
            || !caps.supports_binding_tier_3
            || !caps.supports_sm_6_6
            || !caps.supports_bindless_root_signature
            || !caps.supports_bindless_compute_probe
        {
            return Err(ProtocolError::new(
                ErrorCode::UnsupportedDevice,
                format!(
                    "{} requires SM 6.6, Tier 3 and bindless resources: {caps:?}",
                    info.name
                ),
            )
            .into());
        }
        info.capabilities = Some(caps);
        let ctx = Dx12Context::new(&a, info, debug, gbv)?;
        ensure!(
            !debug || ctx.debug_active(),
            "DX12 Debug Layer is unavailable"
        );

        let pipelines = Pipelines::new(&ctx.device, &dxc, path)?;
        let frequency = unsafe { ctx.queue.GetTimestampFrequency() }?;
        ensure!(frequency > 0, "invalid queue timestamp frequency");
        let mut free = Vec::new();
        for slot_index in 0..3u32 {
            free.push(Slot::new(&ctx.device, library.chunks.len(), slot_index)?);
        }
        let storage = Storage::new(&ctx.device, dxc.clone(), library, budget)?;
        Ok(Self {
            ctx,
            dxc,
            pipelines,
            storage,
            mesh_source: None,
            debug_wireframe_overlay: false,
            targets: None,
            free,
            frequency,
            queue_wait: std::time::Duration::ZERO,
            pending: VecDeque::new(),
            ready: VecDeque::new(),
        })
    }
    pub fn adapter(&self) -> &vectis_protocol::AdapterInfo {
        &self.ctx.adapter_info
    }
    pub fn dxc(&self) -> &DxcToolInfo {
        &self.dxc
    }
    pub fn device(&self) -> &ID3D12Device {
        &self.ctx.device
    }
    pub fn queue(&self) -> &ID3D12CommandQueue {
        &self.ctx.queue
    }
    pub fn messages(&self) -> Vec<String> {
        self.ctx.drain_debug_messages()
    }
    pub fn dred(&self) -> vectis_protocol::DredReport {
        self.ctx.collect_dred_report()
    }
    pub fn submitted(&self) -> u64 {
        self.ctx.fence_value
    }
    /// Cumulative wall time spent waiting for outstanding frame fences.
    /// Separate from the GPU timestamp clock and streaming scheduler waits.
    pub fn queue_wait(&self) -> std::time::Duration {
        self.queue_wait
    }
    pub fn completed(&self) -> u64 {
        unsafe { self.ctx.fence.GetCompletedValue() }
    }
    pub fn memory(&self) -> MemoryStats {
        self.storage.stats
    }
    pub fn transfers(&mut self) -> Vec<Transfer> {
        std::mem::take(&mut self.storage.events)
    }
    pub fn mapping(&self) -> BTreeMap<u32, String> {
        self.storage.mapping()
    }
    pub fn hold(&self) -> Result<Hold> {
        let gate: ID3D12Fence = unsafe { self.ctx.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }?;
        unsafe { self.ctx.queue.Wait(&gate, 1) }?;
        Ok(Hold { gate })
    }
    pub fn update(
        &mut self,
        entities: &[SnapshotEntityRecord],
        resident: &[ChunkCoord],
        sources: &Sources<'_>,
    ) -> Result<()> {
        let completed = self.completed();
        self.storage
            .update(&mut self.ctx, completed, entities.iter(), resident, sources)?;
        self.storage.entities.extend_from_slice(entities);
        self.invalidate_dxr();
        self.collect_mesh();
        Ok(())
    }
    pub fn update_with_rotations(
        &mut self,
        entities: &[SnapshotEntityRecord],
        rotations: &BTreeMap<String, [f64; 4]>,
        resident: &[ChunkCoord],
        sources: &Sources<'_>,
    ) -> Result<()> {
        let completed = self.completed();
        self.storage.update_with_rotations(
            &mut self.ctx,
            completed,
            entities.iter(),
            Some(rotations),
            resident,
            sources,
        )?;
        self.storage.entities.extend_from_slice(entities);
        self.invalidate_dxr();
        self.collect_mesh();
        Ok(())
    }
    /// Fast M15 dynamic-body transform update/upsert without rescanning static instances.
    /// Returns `true` if any GPU instance slot changed.
    pub fn update_dynamic_instances(
        &mut self,
        entities: &[SnapshotEntityRecord],
        rotations: Option<&BTreeMap<String, [f64; 4]>>,
    ) -> Result<bool> {
        let changed = self.storage.update_dynamic_instances(
            &self.ctx.device,
            self.completed(),
            entities,
            rotations,
        )?;
        if changed {
            self.invalidate_dxr();
        }
        Ok(changed)
    }
    /// Fast M15/M16 dynamic-body add/update/remove path (e.g. `driver_01` capsule <->
    /// 7 ragdoll limbs or vehicle chassis + 4 wheels) without full scene reload or
    /// touching static instances. Returns `true` if any GPU instance slot changed.
    pub fn sync_dynamic_instances(
        &mut self,
        upserts: &[SnapshotEntityRecord],
        remove_ids: &[&str],
        rotations: Option<&BTreeMap<String, [f64; 4]>>,
        sources: &Sources<'_>,
    ) -> Result<bool> {
        let changed = self.storage.sync_dynamic_instances(
            &self.ctx.device,
            self.completed(),
            upserts,
            remove_ids,
            rotations,
            sources,
        )?;
        if changed {
            self.invalidate_dxr();
        }
        Ok(changed)
    }
    /// Remove dynamic entities by ID without rescanning static instances.
    /// Returns `true` if any resident entity was removed.
    pub fn remove_dynamic_instances(&mut self, remove_ids: &[&str]) -> Result<bool> {
        self.sync_dynamic_instances(&[], remove_ids, None, &Sources::default())
    }
    pub fn update_streaming(
        &mut self,
        chunks: &BTreeMap<ChunkCoord, vectis_streaming::io::LoadedChunk>,
    ) -> Result<()> {
        let mut chunk_rotations = BTreeMap::new();
        for chunk in chunks.values() {
            for (id, &rot) in &chunk.rotations {
                chunk_rotations.entry(id.clone()).or_insert(rot);
            }
        }
        let rot_ref = (!chunk_rotations.is_empty()).then_some(&chunk_rotations);
        self.update_streaming_inner(chunks, rot_ref)
    }
    pub fn update_streaming_with_rotations(
        &mut self,
        chunks: &BTreeMap<ChunkCoord, vectis_streaming::io::LoadedChunk>,
        rotations: &BTreeMap<String, [f64; 4]>,
    ) -> Result<()> {
        self.update_streaming_inner(chunks, Some(rotations))
    }
    fn update_streaming_inner(
        &mut self,
        chunks: &BTreeMap<ChunkCoord, vectis_streaming::io::LoadedChunk>,
        rotations: Option<&BTreeMap<String, [f64; 4]>>,
    ) -> Result<()> {
        let cells: Vec<_> = chunks.keys().copied().collect();
        // Borrow the immutable CPU data for this call only. A cross-cell record
        // is registered once even if several resident chunks reference it.
        let mut seen = std::collections::HashSet::new();
        let records: Vec<_> = chunks
            .values()
            .flat_map(|c| &c.entities)
            .filter(|e| seen.insert(e.entity_id.as_str()))
            .collect();
        let completed = self.completed();
        self.storage.update_with_rotations(
            &mut self.ctx,
            completed,
            records.iter().copied(),
            rotations,
            &cells,
            &Sources::from_chunks(chunks),
        )?;
        self.invalidate_dxr();
        self.collect_mesh();
        Ok(())
    }
    pub fn set_debug_entities(&mut self, entities: Vec<SnapshotEntityRecord>) -> Result<()> {
        ensure!(
            entities.len() == self.storage.records.len()
                && entities
                    .iter()
                    .all(|e| self.storage.records.contains_key(&e.entity_id)),
            "wireframe residency mismatch"
        );
        self.storage.entities = entities;
        Ok(())
    }
    pub fn set_debug_entities_with_rotations(
        &mut self,
        entities: Vec<SnapshotEntityRecord>,
        rotations: BTreeMap<String, [f64; 4]>,
    ) -> Result<()> {
        self.set_debug_entities(entities)?;
        self.storage.rotations = rotations;
        Ok(())
    }
    pub fn set_collision_debug(&mut self, data: vectis_render::diagnostics::CollisionDebugData) {
        self.storage.collision_debug = data;
    }
    pub fn clear_collision_debug(&mut self) {
        self.storage.collision_debug.clear();
    }
    /// Opt-in interactive RGB collision wireframe overlay (`LINELIST` over final `Rgb`).
    /// Disabled by default (0 ms and 0 bytes overhead when off). Leaves
    /// `EntityId`, `Depth`, `Normal`, and `Albedo` attachments untouched.
    pub fn set_debug_wireframe_overlay(&mut self, enabled: bool) {
        self.debug_wireframe_overlay = enabled;
    }
    pub fn debug_wireframe_overlay(&self) -> bool {
        self.debug_wireframe_overlay
    }
    pub fn collect(&mut self) {
        self.storage.collect(&self.ctx.device, self.completed());
        self.collect_mesh();
    }
    fn resolve_oldest(&mut self) -> Result<()> {
        let slot = self.pending.front().context("frame ring underflow")?;
        if self.completed() < slot.fence {
            let before = std::time::Instant::now();
            self.ctx.wait_until(slot.fence, 30000)?;
            self.queue_wait += before.elapsed();
        }
        let mut slot = self.pending.pop_front().unwrap();
        let result = slot.resolve(self.frequency);
        self.free.push(slot);
        self.collect();
        self.ready.push_back(result?);
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        while !self.pending.is_empty() {
            self.resolve_oldest()?;
        }
        self.collect();
        self.trim_dxr();
        Ok(())
    }
    pub fn drain(&mut self) -> Result<Vec<FrameResult>> {
        self.flush()?;
        Ok(self.ready.drain(..).collect())
    }
    pub fn take_ready(&mut self) -> Result<Vec<FrameResult>> {
        while self
            .pending
            .front()
            .is_some_and(|s| self.completed() >= s.fence)
        {
            self.resolve_oldest()?;
        }
        Ok(self.ready.drain(..).collect())
    }
    pub fn render_path(&self, v: &View) -> RenderPath {
        let caps = self.adapter().capabilities.as_ref();
        let mut path = RenderPath::select(
            v,
            caps.is_some_and(|c| c.supports_mesh_shaders),
            caps.is_some_and(|c| c.supports_dxr_1_1),
        );
        if path.mesh_shaders && self.storage.library.mesh_pages.is_empty() {
            path.mesh_shaders = false;
            path.virtual_geometry = false;
            path.fallback
                .push("no baked meshlets in this world revision, using indexed draws");
        }
        path
    }
    fn effective_view(&self, requested: &View) -> View {
        let mut v = requested.clone();
        if v.lod_colors && v.channels.contains(&Channel::OverdrawLod) {
            v.channels.insert(Channel::EntityId);
        }
        let path = self.render_path(&v);
        v.mesh_shaders = path.mesh_shaders;
        v.virtual_geometry = path.virtual_geometry;
        v.dxr = path.dxr;
        v
    }
    pub fn prepare(&mut self, v: &View) -> Result<()> {
        self.prepare_effective(&self.effective_view(v))
    }
    fn prepare_effective(&mut self, v: &View) -> Result<()> {
        v.validate()?;
        let required_commands = self.storage.records.len() as u32;
        if !self
            .targets
            .as_ref()
            .is_some_and(|t| t.matches(v, required_commands))
        {
            self.flush()?;
            self.evict_all_mesh_pages()?;
            self.targets = None;
            let mask = self.pipelines.prepare(&self.ctx.device, &self.dxc, v)?;
            self.pipelines
                .prepare_lighting(&self.ctx.device, &self.dxc, Lighting::from_view(v))?;
            self.pipelines.prepare_v05(&self.ctx.device, &self.dxc, v)?;
            if Occlusion::enabled(v) {
                self.pipelines.prepare_hiz(&self.ctx.device, &self.dxc)?;
            }
            let max_commands = (self
                .storage
                .library
                .ids
                .len()
                .max(self.storage.records.len())
                + 64)
                .max(64) as u32;
            self.targets = Some(Targets::new(
                &self.ctx.device,
                &self.storage,
                v,
                mask,
                max_commands,
            )?);
        }
        Ok(())
    }
    pub fn submit(&mut self, frame: u64, v: &View) -> Result<u64> {
        self.submit_inner(frame, v, None)
    }

    /// The optional presentation step runs after diagnostics and before timestamp resolve.
    pub fn submit_with(
        &mut self,
        frame: u64,
        v: &View,
        display: impl FnOnce(
            &ID3D12GraphicsCommandList,
            &BTreeMap<&'static str, ID3D12Resource>,
        ) -> Result<()>,
    ) -> Result<u64> {
        let mut callback = Some(display);
        self.submit_inner(
            frame,
            v,
            Some(&mut |list, r| callback.take().unwrap()(list, r)),
        )
    }
    fn submit_inner(
        &mut self,
        frame: u64,
        v: &View,
        mut display: Option<&mut DisplayFn<'_>>,
    ) -> Result<u64> {
        let v = &self.effective_view(v);
        self.prepare_effective(v)?;
        let env_hdri = if let Some(ref hdri_path) = v.hdri_path {
            if !self.storage.has_cached_hdri(hdri_path) {
                self.flush()?;
            }
            Some(self.storage.ensure_hdri(&mut self.ctx, hdri_path)?)
        } else {
            None
        };
        if self.debug_wireframe_overlay && v.channels.contains(&Channel::Rgb) {
            self.pipelines.prepare_wire(&self.ctx.device, &self.dxc)?;
        }
        if self.free.is_empty() {
            self.resolve_oldest()?;
        }
        let completed = self.completed();
        let t = self.targets.as_ref().unwrap();
        let mut slot = self.free.pop().context("no available frame slot")?;
        slot.frame = frame;
        let recorded = (|| -> Result<ID3D12CommandList> {
            slot.record(
                &self.ctx.device,
                &self.pipelines,
                &self.storage,
                t,
                v,
                self.mesh_source.as_deref_mut(),
                completed,
                self.debug_wireframe_overlay,
                env_hdri,
            )?;
            if let Some(draw) = display.as_mut() {
                slot.begin("present_copy");
                draw(&slot.list, &t.resources)?;
                slot.end();
            }
            slot.close()?;
            Ok(slot.list.cast()?)
        })();
        let base = match recorded {
            Ok(list) => list,
            Err(error) => {
                // A missing page or a small budget can fail in the middle of
                // recording. No queue owns this slot, but the command list can
                // be open or poisoned. Replace it so retries keep a full ring.
                let slot_index = slot.slot_index;
                drop(slot);
                self.free.push(Slot::new(
                    &self.ctx.device,
                    self.storage.library.chunks.len(),
                    slot_index,
                )?);
                return Err(error);
            }
        };
        let fence = self.ctx.fence_value + 1;
        unsafe {
            if let Some((storage_fence, value)) = slot.mesh_storage_fence() {
                self.ctx
                    .queue
                    .Wait(storage_fence, value)
                    .map_err(|e| self.ctx.classify_dx12_error("wait mesh storage fence", e))?;
                if let Some(cache) = self.targets.as_ref().and_then(|t| t.mesh.as_ref()) {
                    cache.clear_storage_wait();
                }
            }
            self.ctx.queue.ExecuteCommandLists(&[Some(base)]);
            self.ctx
                .queue
                .Signal(&self.ctx.fence, fence)
                .map_err(|e| self.ctx.classify_dx12_error("signal city frame", e))?;
        }
        slot.mark_mesh_submitted(fence);
        let targets = self.targets.as_mut().unwrap();
        if let Some(rays) = &slot.rays {
            rays.publish(&mut targets.rays);
        }
        targets.advance_history(v.camera);
        self.ctx.fence_value = fence;
        slot.fence = fence;
        self.storage.submitted(&self.ctx.device, fence);
        self.pending.push_back(slot);
        Ok(fence)
    }
    pub fn capture(&mut self, v: &View) -> Result<FrameResult> {
        ensure!(v.capture, "capture disabled for this view");
        self.submit(self.submitted() + 1, v)?;
        self.flush()?;
        self.ready.pop_back().context("capture missing")
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        if self.ctx.fence_value > 0 {
            let _ = self.ctx.wait_until(self.ctx.fence_value, 30000);
        }
        let _ = self.evict_all_mesh_pages();
    }
}

#[test]
fn m6_independent_hardware_fallback() {
    let mut v = View::new(
        512,
        512,
        vectis_math::OrthoCamera::top_down(0., 10., 0., 32., 32., 1., 100.),
    );
    v.virtual_geometry = true;
    v.dxr = true;
    v.weather.enabled = true;
    for (mesh, rays) in [(true, true), (false, true), (true, false), (false, false)] {
        let path = RenderPath::select(&v, mesh, rays);
        assert_eq!(
            (
                path.mesh_shaders,
                path.virtual_geometry,
                path.dxr,
                path.clouds
            ),
            (mesh, mesh, rays, true)
        );
        assert_eq!(path.fallback.len(), usize::from(!mesh) + usize::from(!rays));
    }
    v.reference = true;
    let p = RenderPath::select(&v, true, true);
    assert!(p.dxr && !p.mesh_shaders && !p.virtual_geometry);
    v.channels = [Channel::EntityId].into();
    let ids = RenderPath::select(&v, true, true);
    assert!(!ids.dxr && !ids.clouds);
}

#[derive(Debug, serde::Serialize)]
pub struct FenceReport {
    pub submitted: u64,
    pub held: u64,
    pub completed: u64,
    pub reclaimed_bytes: u64,
    pub transfers: Vec<Transfer>,
}

impl Renderer {
    /// Hold a short queue submission while making the same records resident
    /// again. No CPU wait, resize, or resource reuse is permitted inside the hold.
    pub fn verify_retirement(&mut self, v: &View) -> Result<FenceReport> {
        self.flush()?;
        self.prepare(v)?;
        let entities = self.storage.entities.clone();
        let resident = self.storage.resident.clone();
        let original = self.storage.texture_addresses();
        ensure!(
            !original.is_empty(),
            "retirement verification needs a textured mesh"
        );
        let before = self.memory().reclaimed;
        let gate = self.hold()?;
        let submitted = self.submit(self.submitted() + 1, v)?;
        self.update(&[], &[], &Sources::default())?;
        ensure!(
            self.memory().pending > 0,
            "retired resources were released early"
        );
        self.update(&entities, &resident, &Sources::default())?;
        let next = self.storage.texture_addresses();
        ensure!(original.is_disjoint(&next), "in-flight descriptor reused");
        let held = self.completed();
        ensure!(
            held < submitted && self.memory().reclaimed == before,
            "held submission completed unexpectedly"
        );
        gate.release()?;
        let mut frames = self.drain()?;
        if v.capture {
            frames.pop().context("missing held frame")?.verify()?;
        }
        let completed = self.completed();
        let transfers = self.transfers();
        let reclaimed_bytes = transfers
            .iter()
            .filter(|e| e.op == "release" && e.fence == submitted)
            .map(|e| e.allocation_bytes)
            .sum::<u64>();
        ensure!(
            completed >= submitted
                && reclaimed_bytes > 0
                && self.memory().reclaimed - before >= reclaimed_bytes,
            "fence completed without reclaiming textures"
        );
        self.submit(self.submitted() + 1, v)?;
        for frame in self.drain()? {
            if v.capture {
                frame.verify()?;
            }
        }
        ensure!(
            self.memory().pending == 0 && self.memory().uploading == 0,
            "in-flight work after drain"
        );
        Ok(FenceReport {
            submitted,
            held,
            completed,
            reclaimed_bytes,
            transfers,
        })
    }
}
