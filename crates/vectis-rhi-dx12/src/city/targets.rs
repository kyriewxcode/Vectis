use super::*;
use vectis_render::graph::{Access::*, Graph, Name, Plan, State::*};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::{
    D3D_PRIMITIVE_TOPOLOGY_LINELIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
};

pub(super) struct Targets {
    pub plan: Plan,
    pub resources: BTreeMap<Name, ID3D12Resource>,
    pub channels: BTreeSet<Channel>,
    pub width: u32,
    pub height: u32,
    pub mask: u32,
    pub mesh: Option<mesh::Cache>,
    mesh_budget: u64,
    virtual_geometry: bool,
    pub capture: bool,
    pub max_commands: u32,
    pub colors: Vec<(Channel, Name)>,
    rtv: Heap,
    pub(super) dsv: Heap,
    pub lighting: Lighting,
    pub hiz: Option<Occlusion>,
    pub rays: raytracing::Cache,
}

impl Targets {
    pub fn matches(&self, v: &View, required_commands: u32) -> bool {
        self.width == v.width
            && (self.mask & (1 << 8) != 0) == v.dxr
            && self.mesh.is_some() == v.mesh_shaders
            && self.mesh_budget == v.mesh_budget
            && self.virtual_geometry == v.virtual_geometry
            && self.height == v.height
            && self.channels == v.channels
            && self.capture == v.capture
            && self.lighting == Lighting::from_view(v)
            && self.hiz.is_some() == Occlusion::enabled(v)
            && self.max_commands >= required_commands
    }
    pub fn new(
        d: &ID3D12Device,
        scene: &Storage,
        view: &View,
        mask: u32,
        max_commands: u32,
    ) -> Result<Self> {
        let (w, h) = (view.width, view.height);
        let rtv = Heap::new(d, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 4, false, "view RTV")?;
        let dsv = Heap::new(d, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 3, false, "view DSV")?;
        let mut graph = Graph::default();
        let mut resources = BTreeMap::new();
        let mut colors = Vec::new();
        resources.insert(
            "commands",
            uav(
                d,
                max_commands as u64 * size_of::<Command>() as u64,
                "commands",
            )?,
        );
        resources.insert("stats", uav(d, 32, "stats")?);
        if view.mesh_shaders {
            resources.insert("mesh_stats", uav(d, 16, "mesh_stats")?);
            graph.pass("reset", [Write("stats", Uav), Write("mesh_stats", Uav)]);
        } else {
            graph.pass("reset", [Write("stats", Uav)]);
        }
        graph.pass("cull", [Update("stats"), Write("commands", Uav)]);
        let dependencies = [Read("commands", Indirect), Read("stats", Indirect)];
        let mut outputs = Vec::new();
        if view.dxr && view.channels.contains(&Channel::Rgb) {
            graph.import("tlas", Acceleration);
            graph.pass("dxr_build", [Write("tlas", Acceleration)]);
            outputs.push(Read("tlas", Acceleration));
        }
        let lighting = Lighting::from_view(view);
        lighting.allocate(d, scene, &dsv, [w, h], max_commands, &mut resources)?;
        lighting.declare(&mut graph, &mut outputs);
        let mut copy = vec![Read("stats", Source)];
        let hiz = if Occlusion::enabled(view) {
            let h = Occlusion::allocate(d, scene, &dsv, view, max_commands, &mut resources)?;
            Occlusion::declare(&mut graph, &mut outputs, &mut copy);
            Some(h)
        } else {
            outputs.extend(dependencies);
            None
        };
        if view.capture {
            copy.push(Read("commands", Source));
        }
        if view.mesh_shaders {
            for usage in &mut outputs {
                if let Read(_, state @ Indirect) = usage {
                    *state = Shader;
                }
            }
            outputs.push(Update("mesh_stats"));
            copy.push(Read("mesh_stats", Source));
        }
        for (channel, name, _, format) in COLORS {
            if !view.channels.contains(&channel) {
                continue;
            }
            let desc = texture_desc(w, h, format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
            let tex = allocate(
                d,
                &desc,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                name,
            )?;
            unsafe { d.CreateRenderTargetView(&tex, None, rtv.at(colors.len() as u32)) };
            colors.push((channel, name));
            resources.insert(name, tex);
            outputs.push(Write(name, Target));
            if view.capture {
                copy.push(Read(name, Source));
            }
        }
        if !colors.is_empty() || view.channels.contains(&Channel::Depth) {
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
            unsafe { d.CreateDepthStencilView(&depth, None, dsv.at(0)) };
            resources.insert("depth", depth);
            outputs.push(Write("depth", Depth));
            if view.capture && view.channels.contains(&Channel::Depth) {
                copy.push(Read("depth", Source));
            }
            graph.pass("opaque", outputs);
        }
        if view.channels.contains(&Channel::OverdrawLod) {
            resources.insert("fragments", uav(d, w as u64 * h as u64 * 4, "fragments")?);
            graph.pass("clear_heat", [Write("fragments", Uav)]);
            graph.pass(
                "overdraw",
                dependencies.into_iter().chain([Update("fragments")]),
            );
            if view.capture {
                copy.push(Read("fragments", Source));
            }
        }
        graph.pass("resolve", copy);
        for &k in resources.keys() {
            graph.export(k, Common);
        }
        let plan = graph.compile()?;
        Ok(Self {
            mesh: view.mesh_shaders.then(mesh::Cache::default),
            mesh_budget: view.mesh_budget,
            virtual_geometry: view.virtual_geometry,
            plan,
            rays: raytracing::Cache::default(),
            lighting,
            hiz,
            resources,
            colors,
            mask,
            rtv,
            dsv,
            width: w,
            height: h,
            channels: view.channels.clone(),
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
    pub fn opaque(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        reference: Option<&[Command]>,
        environment: bool,
    ) -> Result<()> {
        let clear = [16. / 255., 24. / 255., 40. / 255., 1.];
        unsafe {
            for (i, (channel, _)) in self.colors.iter().enumerate() {
                let value = if *channel == Channel::Rgb {
                    &clear
                } else {
                    &[0.; 4]
                };
                list.ClearRenderTargetView(self.rtv.at(i as u32), value, None);
            }
            let start = self.rtv.at(0);
            if self.channels.contains(&Channel::Rgb) && environment {
                list.OMSetRenderTargets(1, Some(&start), true, None);
                list.SetPipelineState(&p.sky);
                list.DrawInstanced(3, 1, 0, 0);
            }
            list.ClearDepthStencilView(self.dsv.at(0), D3D12_CLEAR_FLAG_DEPTH, 0., 0, &[]);
            list.OMSetRenderTargets(
                self.colors.len() as u32,
                Some(&start),
                true,
                Some(&self.dsv.at(0)),
            );
            list.SetPipelineState(&p.opaque[&self.mask]);
        }
        if self.mesh.is_some() {
            self.dispatch_mesh(list)?;
        } else if self.hiz.is_some() {
            self.draw_stream(list, p, "early_draws", "early_count");
            self.draw_stream(list, p, "late_draws", "late_count");
        } else {
            self.draw(list, p, reference);
        }
        Ok(())
    }
    /// Draw opt-in collision debug line segments onto RT0 (`Rgb`) only, using
    /// read-only Reversed-Z depth testing so `EntityId`/`Albedo`/`Normal`/`Depth`
    /// remain bit-exact untouched.
    pub fn wireframe_overlay(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        vertices: &ID3D12Resource,
        vertex_count: u32,
    ) -> Result<()> {
        if vertex_count == 0 || !self.channels.contains(&Channel::Rgb) {
            return Ok(());
        }
        let (occluded, visible) = p
            .wire
            .as_ref()
            .context("wireframe overlay pipeline missing")?;
        let rgb = self.rtv.at(0);
        let dsv = self.dsv.at(0);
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
    pub fn overdraw(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        reference: Option<&[Command]>,
    ) {
        unsafe {
            list.OMSetRenderTargets(0, None, false, None);
            list.SetPipelineState(p.count.as_ref().expect("overdraw PSO"));
            list.SetGraphicsRootUnorderedAccessView(10, addr(&self.resources["fragments"]));
        }
        self.draw(list, p, reference);
    }
}
