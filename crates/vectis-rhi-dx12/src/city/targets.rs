use super::*;
use vectis_render::graph::{Access::*, Graph, Name, Plan, State::*};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::{
    D3D_PRIMITIVE_TOPOLOGY_LINELIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
};

// ByteAddressBuffer in Reset, ClassifyClusters, RasterTiles and DrawClusters.
pub(super) const MESH_STATS_BYTES: u64 = 96;

pub(super) struct Targets {
    pub plan: Plan,
    pub resources: BTreeMap<Name, ID3D12Resource>,
    pub channels: BTreeSet<Channel>,
    pub extra_channels: BTreeSet<ExtraChannel>,
    pub width: u32,
    pub height: u32,
    pub mask: u64,
    pub mesh: Option<mesh::Cache>,
    pub queues: Option<mesh::Queues>,
    pub hierarchy: bool,
    pub visibility: Option<visibility::Buffer>,
    pub packed_subpixel: bool,
    mesh_budget: u64,
    virtual_geometry: bool,
    pub capture: bool,
    pub max_commands: u32,
    pub opaque_rtv_count: u32,
    pub has_hdr: bool,
    pub hdr_fp32: bool,
    pub ao_in_ambient: bool,
    pub fxaa: bool,
    live: bool,
    pub shading_mode: ShadingMode,
    pub hdr_srv: u32,
    pub fxaa_src_srv: u32,
    pub wants_diag_uav: bool,
    pub local_direct_uav: u32,
    pub shadow_mask_uav: u32,
    pub core_targets: Vec<(Channel, Name)>,
    pub extra_targets: Vec<(ExtraChannel, Name)>,
    rgb_rtv_slot: Option<u32>,
    tonemap_rtv_slot: Option<u32>,
    rtv: Heap,
    pub(super) dsv: Heap,
    pub lighting: Lighting,
    pub vsm: Option<vsm::Cache>,
    pub local_lights: local_lights::LocalLightTargets,
    pub hiz: Option<Occlusion>,
    pub rays: raytracing::Cache,
}

impl Targets {
    pub fn matches(&self, v: &View, required_commands: u32) -> bool {
        self.width == v.width
            && self.height == v.height
            && (self.mask & MASK_DXR != 0) == v.dxr
            && self.mesh.is_some() == v.mesh_shaders
            && self.mesh_budget == v.mesh_budget
            && self.virtual_geometry == v.virtual_geometry
            && self.channels == v.channels
            && self.extra_channels == v.extra_channels
            && self.fxaa == v.fxaa
            && self.live == v.display.is_some()
            && self.shading_mode == v.shading_mode
            && self.capture == v.capture
            && self.lighting == Lighting::from_view(v)
            && self.local_lights.matches(v)
            && self.hiz.is_some() == Occlusion::enabled(v)
            && self.max_commands >= required_commands
    }

    pub fn new(
        d: &ID3D12Device,
        scene: &Storage,
        view: &View,
        mask: u64,
        max_commands: u32,
    ) -> Result<Self> {
        let (w, h) = (view.width, view.height);
        // Up to 8 opaque RTVs + final rgb + optional pre-FXAA tonemap_rgb = 10 RTV slots. Slot 10 is reserved for visibility.
        let rtv = Heap::new(d, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 11, false, "view RTV")?;
        // 5 DSV slots: 0=depth, 1=sun_atlas, 2=occluder_depth, 3=depth_ro, 4=local_shadow_atlas.
        let dsv = Heap::new(d, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 5, false, "view DSV")?;
        let mut graph = Graph::default();
        let mut resources = BTreeMap::new();
        let mut core_targets = Vec::new();
        let mut extra_targets = Vec::new();
        let base2 = scene.view_base + lighting::LIGHT_VIEWS;
        let hdr_srv = base2 + 1;
        let fxaa_src_srv = base2 + 2;

        resources.insert(
            "commands",
            uav(
                d,
                max_commands as u64 * size_of::<Command>() as u64,
                "commands",
            )?,
        );
        resources.insert("stats", uav(d, 32, "stats")?);
        let hierarchy = view.mesh_shaders && scene.has_mesh_hierarchy();
        if view.mesh_shaders {
            resources.insert("mesh_stats", uav(d, MESH_STATS_BYTES, "mesh_stats")?);
            graph.pass("reset", [Write("stats", Uav), Write("mesh_stats", Uav)]);
        } else {
            graph.pass("reset", [Write("stats", Uav)]);
        }
        graph.pass("cull", [Update("stats"), Write("commands", Uav)]);
        let dependencies = [Read("commands", Indirect), Read("stats", Indirect)];
        let mut outputs = Vec::new();
        if view.dxr && view.needs_lighting() && view.shading_mode == ShadingMode::Pbr {
            graph.import("tlas", Acceleration);
            graph.pass("dxr_build", [Write("tlas", Acceleration)]);
            outputs.push(Read("tlas", Acceleration));
        }
        let lighting = Lighting::from_view(view);
        lighting.allocate(d, scene, &dsv, [w, h], max_commands, &mut resources)?;
        lighting.declare(&mut graph, &mut outputs);
        let local_lights = local_lights::LocalLightTargets::allocate(
            d,
            scene,
            &dsv,
            view,
            max_commands,
            &mut resources,
        )?;
        local_lights.declare(&mut graph, &mut outputs);
        let mut copy = vec![Read("stats", Source)];
        let hiz = if Occlusion::enabled(view) {
            let h = Occlusion::allocate(d, scene, &dsv, view, max_commands, &mut resources)?;
            Occlusion::declare(&mut graph, &mut outputs, &mut copy, hierarchy);
            Some(h)
        } else {
            outputs.extend(dependencies);
            None
        };
        if view.capture {
            copy.push(Read("commands", Source));
        }
        let queues = if view.mesh_shaders {
            Some(mesh::Queues::new(
                d,
                scene,
                view,
                mask & MASK_VISIBILITY != 0 && scene.packed_micro.is_some(),
            )?)
        } else {
            None
        };
        if let Some(q) = &queues {
            // Preserve the original indexed stream for diagnostics and Hi-Z depth.
            let mut inputs = Vec::new();
            for &(draws, count, args) in mesh::streams(hiz.is_some()) {
                outputs.retain(|a| *a != Read(draws, Indirect));
                resources.insert(args, uav(d, q.job_bytes(), args)?);
                let uses = [Read(draws, Shader), Read(count, Shader), Write(args, Uav)];
                if hierarchy && args == "mesh_early" {
                    graph.pass("mesh_args_early", uses);
                } else {
                    inputs.extend(uses);
                }
                outputs.push(Read(args, Shader));
            }
            graph.pass("mesh_args", inputs);
            if hiz.is_some() {
                outputs.push(Read("hiz_new", Uav));
            }
            outputs.push(Update("mesh_stats"));
            copy.push(Read("mesh_stats", Source));
        }

        let mut next_rtv = 0u32;
        let has_hdr = view.needs_hdr();
        let hdr_fp32 = view.extra_channels.contains(&ExtraChannel::Hdr);
        let want_amb = view.extra_channels.contains(&ExtraChannel::Ambient);
        let want_ao = view.extra_channels.contains(&ExtraChannel::Ao);
        let ao_in_ambient = want_amb && want_ao;

        let alloc_rtv = |next_rtv: &mut u32,
                         name: Name,
                         format: DXGI_FORMAT|
         -> Result<(u32, ID3D12Resource)> {
            let desc = texture_desc(w, h, format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
            let tex = allocate(
                d,
                &desc,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                name,
            )?;
            let slot = *next_rtv;
            unsafe { d.CreateRenderTargetView(&tex, None, rtv.at(slot)) };
            *next_rtv += 1;
            Ok((slot, tex))
        };

        // Allocate opaque-pass RTVs in the exact SV_TargetN order compiled by Pipelines::prepare.
        if has_hdr {
            let fmt = if hdr_fp32 {
                DXGI_FORMAT_R32G32B32A32_FLOAT
            } else {
                DXGI_FORMAT_R16G16B16A16_FLOAT
            };
            let (_, tex) = alloc_rtv(&mut next_rtv, "hdr", fmt)?;
            unsafe {
                d.CreateShaderResourceView(&tex, None, scene.texture_heap.at(hdr_srv));
            }
            resources.insert("hdr", tex);
            outputs.push(Write("hdr", Target));
            if hdr_fp32 {
                extra_targets.push((ExtraChannel::Hdr, "hdr"));
                if view.capture {
                    copy.push(Read("hdr", Source));
                }
            }
        }
        for (ch, name, fmt) in [
            (Channel::EntityId, "entity_id", DXGI_FORMAT_R32_UINT),
            (Channel::Albedo, "albedo", DXGI_FORMAT_R32G32B32A32_FLOAT),
            (Channel::Normal, "normal", DXGI_FORMAT_R32G32B32A32_FLOAT),
        ] {
            if !view.channels.contains(&ch) {
                continue;
            }
            let (_, tex) = alloc_rtv(&mut next_rtv, name, fmt)?;
            resources.insert(name, tex);
            outputs.push(Write(name, Target));
            core_targets.push((ch, name));
            if view.capture {
                copy.push(Read(name, Source));
            }
        }
        for (ech, name, fmt) in [
            (
                ExtraChannel::Direct,
                "direct",
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            ),
            (
                ExtraChannel::Ambient,
                "ambient",
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            ),
            (
                ExtraChannel::Reflection,
                "reflection",
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            ),
            (
                ExtraChannel::Emissive,
                "emissive",
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            ),
        ] {
            if !view.extra_channels.contains(&ech) {
                continue;
            }
            let (_, tex) = alloc_rtv(&mut next_rtv, name, fmt)?;
            resources.insert(name, tex);
            outputs.push(Write(name, Target));
            extra_targets.push((ech, name));
            if view.capture {
                copy.push(Read(name, Source));
            }
        }
        if want_ao && !want_amb {
            let (_, tex) = alloc_rtv(&mut next_rtv, "ao", DXGI_FORMAT_R32_FLOAT)?;
            resources.insert("ao", tex);
            outputs.push(Write("ao", Target));
            extra_targets.push((ExtraChannel::Ao, "ao"));
            if view.capture {
                copy.push(Read("ao", Source));
            }
        }
        let opaque_rtv_count = next_rtv;
        ensure!(
            opaque_rtv_count <= 8,
            "opaque pass exceeded 8 RTVs ({opaque_rtv_count})"
        );

        // V0.5 M25/M28 Bindless UAV diagnostic channels (0 RTV slots consumed).
        let want_local_direct = view.extra_channels.contains(&ExtraChannel::LocalDirect);
        let want_shadow_mask = view.extra_channels.contains(&ExtraChannel::ShadowMask);
        let wants_diag_uav = want_local_direct || want_shadow_mask;
        let depth_prepass = wants_diag_uav
            || mask & MASK_VISIBILITY != 0
            || (vt::enabled() && opaque_rtv_count > 0);
        let mut local_direct_uav = u32::MAX;
        let mut shadow_mask_uav = u32::MAX;
        if wants_diag_uav {
            let mut clear_access = Vec::new();
            for (want, ech, name, slot_off, out_slot) in [
                (
                    want_local_direct,
                    ExtraChannel::LocalDirect,
                    "local_direct",
                    15u32,
                    &mut local_direct_uav,
                ),
                (
                    want_shadow_mask,
                    ExtraChannel::ShadowMask,
                    "shadow_mask",
                    16u32,
                    &mut shadow_mask_uav,
                ),
            ] {
                if !want {
                    continue;
                }
                let desc = texture_desc(
                    w,
                    h,
                    DXGI_FORMAT_R32G32B32A32_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                );
                let tex = allocate(
                    d,
                    &desc,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_COMMON,
                    name,
                )?;
                let uav_idx = base2 + slot_off;
                unsafe {
                    d.CreateUnorderedAccessView(&tex, None, None, scene.texture_heap.at(uav_idx));
                }
                *out_slot = uav_idx;
                resources.insert(name, tex);
                clear_access.push(Write(name, Uav));
                outputs.push(Update(name));
                extra_targets.push((ech, name));
                if view.capture {
                    copy.push(Read(name, Source));
                }
            }
            graph.pass("clear_diag", clear_access);
        }

        // All live modes keep the same targets. On key 7, the main draw
        // writes fragments instead of color, through its normal visible streams.
        if view.display.is_some() || view.channels.contains(&Channel::OverdrawLod) {
            resources.insert("fragments", uav(d, w as u64 * h as u64 * 4, "fragments")?);
            graph.pass("clear_heat", [Write("fragments", Uav)]);
            if view.display.is_some() {
                outputs.push(Update("fragments"));
            }
        }
        let has_depth =
            opaque_rtv_count > 0 || view.channels.contains(&Channel::Depth) || wants_diag_uav;
        if has_depth {
            let desc = texture_desc(
                w,
                h,
                DXGI_FORMAT_D32_FLOAT,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            );
            let depth = allocate(
                d,
                &desc,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                "depth",
            )?;
            unsafe {
                d.CreateDepthStencilView(&depth, None, dsv.at(0));
                let ro_dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: DXGI_FORMAT_D32_FLOAT,
                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                    Flags: D3D12_DSV_FLAG_READ_ONLY_DEPTH,
                    ..Default::default()
                };
                d.CreateDepthStencilView(&depth, Some(&ro_dsv), dsv.at(3));
            }
            resources.insert("depth", depth);
            if depth_prepass {
                let mut depth_access = Vec::new();
                if hiz.is_some() {
                    // The first Hi-Z phase used the exact same early draws,
                    // depth shader, alpha mask and viewport. Only late draws remain.
                    depth_access.push(Read("occluder_depth", Source));
                }
                if hierarchy {
                    for &(_, count, args) in mesh::streams(hiz.is_some()) {
                        if args == "mesh_early" {
                            continue;
                        }
                        depth_access.extend([Read(count, Indirect), Read(args, Shader)]);
                    }
                } else if hiz.is_some() {
                    depth_access.extend([
                        Read("late_count", Indirect),
                        Read("late_draws", Indirect),
                    ]);
                } else {
                    depth_access.extend(dependencies);
                }
                depth_access.push(Write("depth", Depth));
                graph.pass("diag_depth", depth_access);
                outputs.push(Read("depth", DepthRead));
            } else {
                outputs.push(Write("depth", Depth));
            }
            if view.capture && view.channels.contains(&Channel::Depth) {
                copy.push(Read("depth", Source));
            }
            graph.pass("opaque", outputs);
        }

        // Native snapshots keep the historical, visibility-independent indexed
        // diagnostic so the same capture is comparable across rendering paths.
        if view.channels.contains(&Channel::OverdrawLod) {
            graph.pass(
                "overdraw",
                dependencies.into_iter().chain([Update("fragments")]),
            );
            if view.capture {
                copy.push(Read("fragments", Source));
            }
        }
        let heat_read = view.display.is_some().then_some(Read("fragments", Uav));
        let mut rgb_rtv_slot = None;
        let mut tonemap_rtv_slot = None;
        if view.channels.contains(&Channel::Rgb) {
            let (rgb_slot, rgb_tex) = alloc_rtv(&mut next_rtv, "rgb", DXGI_FORMAT_R8G8B8A8_UNORM)?;
            resources.insert("rgb", rgb_tex);
            rgb_rtv_slot = Some(rgb_slot);
            core_targets.push((Channel::Rgb, "rgb"));
            if view.capture {
                copy.push(Read("rgb", Source));
            }

            if view.fxaa {
                let (tm_slot, tm_tex) =
                    alloc_rtv(&mut next_rtv, "tonemap_rgb", DXGI_FORMAT_R8G8B8A8_UNORM)?;
                unsafe {
                    d.CreateShaderResourceView(&tm_tex, None, scene.texture_heap.at(fxaa_src_srv));
                }
                resources.insert("tonemap_rgb", tm_tex);
                tonemap_rtv_slot = Some(tm_slot);
                graph.pass(
                    "tonemap",
                    [Read("hdr", Shader), Write("tonemap_rgb", Target)],
                );
                graph.pass(
                    "fxaa",
                    [
                        Read("tonemap_rgb", Shader),
                        Read("depth", DepthRead),
                        Write("rgb", Target),
                    ]
                    .into_iter()
                    .chain(heat_read),
                );
            } else {
                graph.pass(
                    "tonemap",
                    [
                        Read("hdr", Shader),
                        Read("depth", DepthRead),
                        Write("rgb", Target),
                    ]
                    .into_iter()
                    .chain(heat_read),
                );
            }
        }

        graph.pass("resolve", copy);
        for &k in resources.keys() {
            graph.export(k, Common);
        }
        let plan = graph.compile()?;
        Ok(Self {
            mesh: view.mesh_shaders.then(mesh::Cache::default),
            queues,
            hierarchy,
            visibility: if mask & MASK_VISIBILITY != 0 {
                Some(visibility::Buffer::new(d, scene, view, rtv.at(10))?)
            } else {
                None
            },
            packed_subpixel: view.mesh_shaders
                && scene.is_packed_scene()
                && !matches!(
                    std::env::var("VECTIS_PACKED_SUBPIXEL").as_deref(),
                    Ok("0" | "off" | "false")
                ),
            mesh_budget: view.mesh_budget,
            virtual_geometry: view.virtual_geometry,
            plan,
            rays: raytracing::Cache::default(),
            lighting,
            vsm: lighting.virtual_sun.then(vsm::Cache::default),
            local_lights,
            hiz,
            resources,
            opaque_rtv_count,
            has_hdr,
            hdr_fp32,
            ao_in_ambient,
            fxaa: view.fxaa,
            live: view.display.is_some(),
            shading_mode: view.shading_mode,
            hdr_srv,
            fxaa_src_srv,
            wants_diag_uav: depth_prepass,
            local_direct_uav,
            shadow_mask_uav,
            core_targets,
            extra_targets,
            rgb_rtv_slot,
            tonemap_rtv_slot,
            mask,
            rtv,
            dsv,
            width: w,
            height: h,
            channels: view.channels.clone(),
            extra_channels: view.extra_channels.clone(),
            capture: view.capture,
            max_commands,
        })
    }

    pub fn viewport(&self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.RSSetViewports(&[D3D12_VIEWPORT {
                Width: self.width as f32,
                Height: self.height as f32,
                MaxDepth: 1.,
                ..Default::default()
            }]);
            list.RSSetScissorRects(&[RECT {
                right: self.width as i32,
                bottom: self.height as i32,
                ..Default::default()
            }]);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        }
    }

    fn draw(&self, list: &ID3D12GraphicsCommandList, p: &Pipelines, reference: Option<&[Command]>) {
        unsafe {
            if let Some(cmds) = reference {
                for c in cmds {
                    list.SetGraphicsRoot32BitConstants(0, 2, std::ptr::from_ref(c).cast(), 0);
                    list.DrawIndexedInstanced(c.count, 1, c.first, c.base, 0);
                }
            } else {
                self.draw_stream(list, p, "commands", "stats");
            }
        }
    }

    pub fn clear_diag(&self, list: &ID3D12GraphicsCommandList, p: &Pipelines) -> Result<()> {
        let pso = p.clear_diag.as_ref().context("clear_diag pipeline")?;
        unsafe {
            list.SetPipelineState(pso);
            list.Dispatch(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
        Ok(())
    }

    pub fn diag_depth(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        reference: Option<&[Command]>,
    ) -> Result<()> {
        let pso = p.diag_depth.as_ref().context("diag_depth pipeline")?;
        unsafe {
            let ds = self.dsv.at(0);
            if self.hiz.is_some() {
                let depth = &self.resources["depth"];
                let write = D3D12_RESOURCE_STATE_DEPTH_WRITE;
                let dst = D3D12_RESOURCE_STATE_COPY_DEST;
                record_transition(list, depth, write, dst);
                list.CopyResource(depth, &self.resources["occluder_depth"]);
                record_transition(list, depth, dst, write);
            } else {
                list.ClearDepthStencilView(ds, D3D12_CLEAR_FLAG_DEPTH, 0., 0, &[]);
            }
            list.OMSetRenderTargets(0, None, false, Some(&ds));
            list.SetPipelineState(pso);
        }
        if self.hierarchy {
            self.mesh_depth(list, p, false)?;
        } else if self.hiz.is_some() {
            self.draw_stream(list, p, "late_draws", "late_count");
        } else {
            self.draw(list, p, reference);
        }
        unsafe {
            list.OMSetRenderTargets(0, None, false, None);
        }
        Ok(())
    }

    pub fn opaque(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        reference: Option<&[Command]>,
        view: &View,
        visibility: Option<&visibility::Buffer>,
    ) -> Result<()> {
        if view.display == Some(DisplayMode::Overdraw) {
            return self.count_visible(list, p, reference);
        }
        let environment =
            view.environment && view.display.is_none_or(|mode| mode == DisplayMode::Rgb);
        let zero = [0.0f32; 4];
        unsafe {
            for i in 0..self.opaque_rtv_count {
                list.ClearRenderTargetView(self.rtv.at(i), &zero, None);
            }
            let start = self.rtv.at(0);
            if self.has_hdr && environment && self.shading_mode == ShadingMode::Pbr {
                list.OMSetRenderTargets(1, Some(&start), true, None);
                list.SetPipelineState(if self.hdr_fp32 {
                    &p.sky_fp32
                } else {
                    &p.sky_fp16
                });
                list.DrawInstanced(3, 1, 0, 0);
            }
            if let Some(vb) = visibility {
                return vb.resolve(self, list, p, start);
            }
            let dsv_handle = if self.wants_diag_uav {
                self.dsv.at(3)
            } else {
                let ds = self.dsv.at(0);
                list.ClearDepthStencilView(ds, D3D12_CLEAR_FLAG_DEPTH, 0., 0, &[]);
                ds
            };
            if self.opaque_rtv_count > 0 {
                list.OMSetRenderTargets(
                    self.opaque_rtv_count,
                    Some(&start),
                    true,
                    Some(&dsv_handle),
                );
            } else {
                list.OMSetRenderTargets(0, None, false, Some(&dsv_handle));
            }
            list.SetPipelineState(&p.opaque[&self.mask]);
        }
        self.draw_visible(list, p, reference, &p.opaque[&self.mask])
    }

    pub fn blend_pass(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        view: &View,
        transparent: &[Command],
    ) {
        if !transparent.is_empty() {
            // Rebind just HDR, leaving all diagnostic attachments untouched.
            // Meshlet and Hi-Z streams have no ordering guarantee, so use
            // the same sorted indexed draws for every color path.
            let depth = self.dsv.at(if self.wants_diag_uav { 3 } else { 0 });
            unsafe {
                list.OMSetRenderTargets(1, Some(&self.rtv.at(0)), true, Some(&depth));
                list.SetPipelineState(&p.blend[&(self.hdr_fp32, view.dxr)]);
            }
            self.draw(list, p, Some(transparent));
        }
    }

    fn draw_visible(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        reference: Option<&[Command]>,
        draw: &ID3D12PipelineState,
    ) -> Result<()> {
        if self.mesh.is_some() {
            self.dispatch_streams(list, p, None, draw, None)?;
        } else if self.hiz.is_some() {
            self.draw_stream(list, p, "early_draws", "early_count");
            self.draw_stream(list, p, "late_draws", "late_count");
        } else {
            self.draw(list, p, reference);
        }
        Ok(())
    }

    pub fn tonemap(&self, list: &ID3D12GraphicsCommandList, p: &Pipelines) -> Result<()> {
        let slot = if self.fxaa {
            self.tonemap_rtv_slot.context("missing tonemap_rgb RTV")?
        } else {
            self.rgb_rtv_slot.context("missing rgb RTV")?
        };
        let pso = if self.fxaa {
            p.tonemap_fxaa
                .as_ref()
                .context("missing tonemap_fxaa PSO")?
        } else {
            &p.tonemap_direct
        };
        let rt = self.rtv.at(slot);
        unsafe {
            list.OMSetRenderTargets(1, Some(&rt), true, None);
            list.SetPipelineState(pso);
            list.DrawInstanced(3, 1, 0, 0);
        }
        Ok(())
    }

    pub fn fxaa(&self, list: &ID3D12GraphicsCommandList, p: &Pipelines) -> Result<()> {
        let slot = self.rgb_rtv_slot.context("missing rgb RTV")?;
        let pso = p.fxaa.as_ref().context("missing fxaa PSO")?;
        let rt = self.rtv.at(slot);
        unsafe {
            list.OMSetRenderTargets(1, Some(&rt), true, None);
            list.SetPipelineState(pso);
            list.DrawInstanced(3, 1, 0, 0);
        }
        Ok(())
    }

    pub fn display_overlay(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        v: &View,
        active: u32,
    ) -> Result<()> {
        let Some(mode @ (DisplayMode::Bounds | DisplayMode::Overdraw)) = v.display else {
            return Ok(());
        };
        let rgb = self
            .rtv
            .at(self.rgb_rtv_slot.context("missing viewport RTV")?);
        unsafe {
            if mode == DisplayMode::Bounds {
                let depth = self.dsv.at(3);
                list.OMSetRenderTargets(1, Some(&rgb), true, Some(&depth));
                list.SetPipelineState(p.bounds.as_ref().context("missing bounds PSO")?);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_LINELIST);
                list.DrawInstanced(24, active, 0, 0);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            } else {
                list.OMSetRenderTargets(1, Some(&rgb), true, None);
                list.SetGraphicsRootUnorderedAccessView(10, addr(&self.resources["fragments"]));
                list.SetPipelineState(
                    p.heat_display
                        .as_ref()
                        .context("missing heat display PSO")?,
                );
                list.DrawInstanced(3, 1, 0, 0);
            }
        }
        Ok(())
    }

    /// Draw opt-in collision debug line segments onto final `rgb` only, using
    /// read-only Reversed-Z depth testing so `EntityId`/`Albedo`/`Normal`/`Depth`
    /// and pre-exposure HDR attachments remain bit-exact untouched.
    pub fn wireframe_overlay(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        vertices: &ID3D12Resource,
        vertex_count: u32,
    ) -> Result<()> {
        let Some(rgb_slot) = self.rgb_rtv_slot else {
            return Ok(());
        };
        if vertex_count == 0 {
            return Ok(());
        }
        let (occluded, visible) = p
            .wire
            .as_ref()
            .context("wireframe overlay pipeline missing")?;
        let rgb = self.rtv.at(rgb_slot);
        let dsv = self.dsv.at(3);
        let occluded_alpha = [0.28_f32.to_bits(), 0u32];
        let visible_alpha = [1.0_f32.to_bits(), 0u32];
        unsafe {
            list.OMSetRenderTargets(1, Some(&rgb), true, Some(&dsv));
            list.SetGraphicsRootShaderResourceView(20, addr(vertices));
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_LINELIST);

            list.SetPipelineState(occluded);
            list.SetGraphicsRoot32BitConstants(0, 2, occluded_alpha.as_ptr().cast(), 0);
            list.DrawInstanced(vertex_count, 1, 0, 0);

            list.SetPipelineState(visible);
            list.SetGraphicsRoot32BitConstants(0, 2, visible_alpha.as_ptr().cast(), 0);
            list.DrawInstanced(vertex_count, 1, 0, 0);

            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        }
        Ok(())
    }

    fn count_visible(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        reference: Option<&[Command]>,
    ) -> Result<()> {
        let count = if self.mesh.is_some() {
            p.mesh_count.get(&self.hiz.is_some())
        } else {
            p.count.as_ref()
        }
        .context("missing live overdraw pipeline")?;
        self.bind_count(list, count);
        self.draw_visible(list, p, reference, count)
    }

    fn bind_count(&self, list: &ID3D12GraphicsCommandList, count: &ID3D12PipelineState) {
        unsafe {
            list.OMSetRenderTargets(0, None, false, None);
            list.SetPipelineState(count);
            list.SetGraphicsRootUnorderedAccessView(10, addr(&self.resources["fragments"]));
        }
    }

    pub fn capture_overdraw(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        reference: Option<&[Command]>,
    ) {
        self.bind_count(list, p.count.as_ref().expect("overdraw PSO"));
        self.draw(list, p, reference);
    }
}
