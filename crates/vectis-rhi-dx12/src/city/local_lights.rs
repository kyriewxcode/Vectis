//! V0.5 M25 GPU 3D Clustered Local Lights (`32x32x16`) and M26 non-DXR 4x4 Spot Shadow Atlas.
use super::*;
use vectis_math::DVec3;
use vectis_protocol::{LightKind, DEFAULT_SPOT_INNER_CONE_DEG, DEFAULT_SPOT_OUTER_CONE_DEG};
use vectis_render::graph::{
    Access::{self, *},
    Graph, Name,
    State::*,
};
use windows::Win32::Foundation::RECT;

pub(super) const CLUSTER_TILE_SIZE: u32 = 32;
pub(super) const CLUSTER_SLICES_Z: u32 = 16;
pub(super) const CLUSTER_STRIDE_BYTES: u64 = 132; // u32 count + 64 * u16 indices
pub(super) const MAX_LOCAL_LIGHTS: usize = 65_535;

pub(super) const MAX_SPOT_SHADOWS: usize = 16;
pub(super) const SPOT_ATLAS_SIZE: u32 = 2048;
pub(super) const SPOT_TILE_SIZE: u32 = 512;
pub(super) const SPOT_SHADOW_DSV_SLOT: u32 = 4;

pub(super) const V05_FLAG_SOFT_SHADOWS: u32 = 1 << 0;
pub(super) const V05_FLAG_LOCAL_SHADOWS: u32 = 1 << 1;
pub(super) const V05_FLAG_CAPTURE: u32 = 1 << 2;
pub(super) const V05_FLAG_CLUSTER_ORTHO: u32 = 1 << 3;
pub(super) const V05_FLAG_LOCAL_LIGHTS_ACTIVE: u32 = 1 << 4;
pub(super) const V05_IBL_FLAG_SPLIT_SUM: u32 = 1 << 0;

/// 112-byte GPU spot shadow matrix record matching `struct SpotShadowMat` in `shaders/shadows.hlsli`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SpotShadowMat {
    pub rows: [[f32; 4]; 4],
    /// `xyz = camera-relative spot position`, `w = near`.
    pub origin_near: [f32; 4],
    /// `xyz = unit spot direction`, `w = far (range)`.
    pub dir_far: [f32; 4],
    /// `x = shadow_bias`, `y = tileX (0..3)`, `z = tileY (0..3)`, `w = tan(outer)`.
    pub bias_tile: [f32; 4],
}
const _: () = assert!(size_of::<SpotShadowMat>() == 112);

pub(super) struct PackedLights {
    pub gpu_lights: Vec<GpuLocalLight>,
    pub spot_mats: Vec<SpotShadowMat>,
}

pub(super) fn has_active_local_lights(v: &View) -> bool {
    v.local_lights_enabled
        && v.needs_lighting()
        && v.shading_mode == ShadingMode::Pbr
        && v.local_lights
            .iter()
            .any(|l| l.enabled && l.intensity > 0.0 && l.range > 0.0)
}

pub(super) fn has_shadow_casting_spots(v: &View) -> bool {
    !v.dxr
        && v.local_shadows
        && v.local_lights_enabled
        && v.needs_lighting()
        && v.shading_mode == ShadingMode::Pbr
        && v.local_lights.iter().any(|l| {
            l.enabled
                && l.intensity > 0.0
                && l.range > 0.0
                && l.cast_shadows
                && l.kind == LightKind::Spot
        })
}

pub(super) fn has_shadow_casting_points(v: &View) -> bool {
    v.local_lights_enabled
        && v.local_lights.iter().any(|l| {
            l.enabled
                && l.intensity > 0.0
                && l.range > 0.0
                && l.cast_shadows
                && l.kind == LightKind::Point
        })
}

pub(super) fn cluster_dims(width: u32, height: u32) -> (u32, u32) {
    (
        width.div_ceil(CLUSTER_TILE_SIZE).max(1),
        height.div_ceil(CLUSTER_TILE_SIZE).max(1),
    )
}

pub(super) fn cluster_z_params(cam: &Camera) -> ([f32; 4], bool) {
    let near = cam.near.max(1e-4);
    let far = cam.far.max(near + 1e-3);
    match cam.projection {
        vectis_math::Projection::Ortho { .. } => ([near, far, 1.0 / (far - near), 0.0], true),
        vectis_math::Projection::Perspective { .. } => {
            let log_scale = (CLUSTER_SLICES_Z as f32) / (far / near).ln();
            let log_bias = -near.ln() * log_scale;
            ([near, far, log_scale, log_bias], false)
        }
    }
}

fn spot_shadow_matrix(
    pos_rel: DVec3,
    dir: DVec3,
    outer_deg: f32,
    source_radius: f32,
    range: f32,
    shadow_bias: f32,
    slot: u32,
) -> SpotShadowMat {
    let f = dir.normalize();
    let up_ref = if f.y.abs() < 0.99 {
        DVec3::UNIT_Y
    } else {
        DVec3::UNIT_Z
    };
    let r = f.cross(up_ref).normalize();
    let u = r.cross(f).normalize();

    let outer_rad = f64::from(outer_deg.clamp(1.0, 89.5)).to_radians();
    let tan_outer = outer_rad.tan();
    let sy = 1.0 / tan_outer;
    let far = f64::from(range).max(0.2);
    let near = f64::from(source_radius).max(0.1).min(far * 0.25);
    let zscale = near / (far - near);

    let row0 = [
        (sy * r.x) as f32,
        (sy * r.y) as f32,
        (sy * r.z) as f32,
        (-sy * r.dot(pos_rel)) as f32,
    ];
    let row1 = [
        (sy * u.x) as f32,
        (sy * u.y) as f32,
        (sy * u.z) as f32,
        (-sy * u.dot(pos_rel)) as f32,
    ];
    let row2 = [
        (-zscale * f.x) as f32,
        (-zscale * f.y) as f32,
        (-zscale * f.z) as f32,
        (zscale * f.dot(pos_rel) + zscale * far) as f32,
    ];
    let row3 = [f.x as f32, f.y as f32, f.z as f32, (-f.dot(pos_rel)) as f32];

    SpotShadowMat {
        rows: [row0, row1, row2, row3],
        origin_near: [
            pos_rel.x as f32,
            pos_rel.y as f32,
            pos_rel.z as f32,
            near as f32,
        ],
        dir_far: [f.x as f32, f.y as f32, f.z as f32, far as f32],
        bias_tile: [
            shadow_bias.max(0.0),
            (slot % 4) as f32,
            (slot / 4) as f32,
            tan_outer as f32,
        ],
    }
}

/// Pack active enabled local lights into camera-relative 64-byte GPU records and
/// prioritize up to 16 shadow-casting spot lights for the non-DXR 4x4 atlas.
pub(super) fn pack_lights(v: &View) -> Result<PackedLights> {
    if !has_active_local_lights(v) {
        return Ok(PackedLights {
            gpu_lights: Vec::new(),
            spot_mats: Vec::new(),
        });
    }

    let cam_pos = v.camera.position;
    let active: Vec<&vectis_protocol::LocalLightSpec> = v
        .local_lights
        .iter()
        .filter(|l| l.enabled && l.intensity > 0.0 && l.range > 0.0)
        .take(MAX_LOCAL_LIGHTS)
        .collect();

    // Assign non-DXR spot shadow atlas tiles (0..16) by descending priority (intensity / max(d^2, 1)).
    let mut spot_slot_by_active = vec![LIGHT_SHADOW_SLOT_NONE; active.len()];
    let mut spot_mats = Vec::new();
    if !v.dxr && v.local_shadows {
        let mut candidates: Vec<(usize, f64, &str)> = active
            .iter()
            .enumerate()
            .filter(|(_, l)| l.cast_shadows && l.kind == LightKind::Spot)
            .map(|(idx, l)| {
                let rel = l.position - cam_pos;
                let dist_sq = rel.x * rel.x + rel.y * rel.y + rel.z * rel.z;
                let score = f64::from(l.intensity) / dist_sq.max(1.0);
                (idx, score, l.light_id.as_str())
            })
            .collect();
        candidates.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.2.cmp(b.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        for (slot, (active_idx, _, _)) in candidates.into_iter().take(MAX_SPOT_SHADOWS).enumerate()
        {
            let l = active[active_idx];
            let rel = l.position - cam_pos;
            let raw_dir = l.direction.unwrap_or([0.0, -1.0, 0.0]);
            let dir = DVec3::new(
                f64::from(raw_dir[0]),
                f64::from(raw_dir[1]),
                f64::from(raw_dir[2]),
            )
            .try_normalize()
            .unwrap_or(DVec3::new(0.0, -1.0, 0.0));
            let outer_deg = l.outer_cone_deg.unwrap_or(DEFAULT_SPOT_OUTER_CONE_DEG);
            spot_slot_by_active[active_idx] = slot as u32;
            spot_mats.push(spot_shadow_matrix(
                rel,
                dir,
                outer_deg,
                l.source_radius,
                l.range,
                l.shadow_bias,
                slot as u32,
            ));
        }
    }

    let mut gpu_lights = Vec::with_capacity(active.len());
    for (idx, l) in active.iter().enumerate() {
        let rel = l.position - cam_pos;
        let inv_range_sq = 1.0_f32 / (l.range * l.range);
        let (dir_cos_outer, inv_cos_delta, mut flags) = match l.kind {
            LightKind::Point => ([0.0_f32, -1.0, 0.0, -1.0], 1.0_f32, 0u32),
            LightKind::Spot => {
                let raw_dir = l.direction.unwrap_or([0.0, -1.0, 0.0]);
                let dir = DVec3::new(
                    f64::from(raw_dir[0]),
                    f64::from(raw_dir[1]),
                    f64::from(raw_dir[2]),
                )
                .try_normalize()
                .unwrap_or(DVec3::new(0.0, -1.0, 0.0));
                let inner_deg = l
                    .inner_cone_deg
                    .unwrap_or(DEFAULT_SPOT_INNER_CONE_DEG)
                    .clamp(0.0, 89.0);
                let outer_deg = l
                    .outer_cone_deg
                    .unwrap_or(DEFAULT_SPOT_OUTER_CONE_DEG)
                    .clamp(inner_deg.max(0.01), 89.5);
                let cos_inner = f64::from(inner_deg).to_radians().cos() as f32;
                let cos_outer = f64::from(outer_deg).to_radians().cos() as f32;
                let inv_delta = 1.0_f32 / (cos_inner - cos_outer).max(1e-4);
                (
                    [dir.x as f32, dir.y as f32, dir.z as f32, cos_outer],
                    inv_delta,
                    LIGHT_FLAG_SPOT,
                )
            }
        };
        if v.local_shadows && l.cast_shadows {
            flags |= LIGHT_FLAG_CAST_SHADOWS;
        }
        let shadow_slot = spot_slot_by_active[idx];
        let packed_flags = flags | ((shadow_slot & 0xFF) << 8) | (((idx as u32) & 0xFFFF) << 16);
        gpu_lights.push(GpuLocalLight {
            pos_inv_range_sq: [rel.x as f32, rel.y as f32, rel.z as f32, inv_range_sq],
            color_range: [
                l.color[0] * l.intensity,
                l.color[1] * l.intensity,
                l.color[2] * l.intensity,
                l.range,
            ],
            dir_cos_outer,
            spot_shadow_flags: [
                inv_cos_delta,
                l.source_radius.max(0.0),
                l.shadow_bias.max(0.0),
                f32::from_bits(packed_flags),
            ],
        });
    }

    Ok(PackedLights {
        gpu_lights,
        spot_mats,
    })
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LocalLightTargets {
    pub active_lights: bool,
    pub spot_shadows: bool,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub cluster_srv: u32,
    pub cluster_uav: u32,
    pub spot_atlas_srv: u32,
    pub spot_mats_srv: u32,
}

impl LocalLightTargets {
    pub fn matches(&self, v: &View) -> bool {
        self.active_lights == has_active_local_lights(v)
            && self.spot_shadows == has_shadow_casting_spots(v)
    }

    pub fn allocate(
        device: &ID3D12Device,
        scene: &Storage,
        dsv: &Heap,
        view: &View,
        max_commands: u32,
        resources: &mut BTreeMap<Name, ID3D12Resource>,
    ) -> Result<Self> {
        let active_lights = has_active_local_lights(view);
        let spot_shadows = has_shadow_casting_spots(view);
        let (tiles_x, tiles_y) = cluster_dims(view.width, view.height);
        let base2 = scene.view_base + lighting::LIGHT_VIEWS;
        let cluster_srv = base2 + 7;
        let cluster_uav = base2 + 8;
        let spot_atlas_srv = base2 + 9;
        let spot_mats_srv = base2 + 10;

        if active_lights {
            let cluster_count =
                u64::from(tiles_x) * u64::from(tiles_y) * u64::from(CLUSTER_SLICES_Z);
            let cluster_bytes = cluster_count * CLUSTER_STRIDE_BYTES;
            let buf = uav(device, cluster_bytes, "cluster_grid")?;
            let num_u32 = u32::try_from(cluster_bytes / 4)?;
            let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        NumElements: num_u32,
                        ..Default::default()
                    },
                },
            };
            let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        NumElements: num_u32,
                        ..Default::default()
                    },
                },
            };
            unsafe {
                device.CreateShaderResourceView(
                    &buf,
                    Some(&srv_desc),
                    scene.texture_heap.at(cluster_srv),
                );
                device.CreateUnorderedAccessView(
                    &buf,
                    None,
                    Some(&uav_desc),
                    scene.texture_heap.at(cluster_uav),
                );
            }
            resources.insert("cluster_grid", buf);
        }

        if spot_shadows {
            let atlas = lighting::depth_texture(
                device,
                [SPOT_ATLAS_SIZE, SPOT_ATLAS_SIZE],
                "local_shadow_atlas",
                dsv.at(SPOT_SHADOW_DSV_SLOT),
                scene.texture_heap.at(spot_atlas_srv),
            )?;
            resources.insert("local_shadow_atlas", atlas);

            let mats_bytes = (MAX_SPOT_SHADOWS * size_of::<SpotShadowMat>()) as u64;
            let mats = allocate(
                device,
                &buffer_desc(mats_bytes),
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                "local_shadow_mats",
            )?;
            let mats_srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: MAX_SPOT_SHADOWS as u32,
                        StructureByteStride: size_of::<SpotShadowMat>() as u32,
                        Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                    },
                },
            };
            unsafe {
                device.CreateShaderResourceView(
                    &mats,
                    Some(&mats_srv_desc),
                    scene.texture_heap.at(spot_mats_srv),
                );
            }
            resources.insert("local_shadow_mats", mats);
            resources.insert("local_shadow_count", uav(device, 32, "local_shadow_count")?);
            let draw_bytes = (MAX_SPOT_SHADOWS as u64)
                * u64::from(max_commands.max(1))
                * size_of::<Command>() as u64;
            resources.insert(
                "local_shadow_draws",
                uav(device, draw_bytes, "local_shadow_draws")?,
            );
        }

        Ok(Self {
            active_lights,
            spot_shadows,
            tiles_x,
            tiles_y,
            cluster_srv: if active_lights { cluster_srv } else { u32::MAX },
            cluster_uav: if active_lights { cluster_uav } else { u32::MAX },
            spot_atlas_srv: if spot_shadows {
                spot_atlas_srv
            } else {
                u32::MAX
            },
            spot_mats_srv: if spot_shadows {
                spot_mats_srv
            } else {
                u32::MAX
            },
        })
    }

    pub fn declare(self, graph: &mut Graph, opaque: &mut Vec<Access>) {
        if self.spot_shadows {
            graph.pass(
                "local_shadow_reset",
                [
                    Write("local_shadow_count", Uav),
                    Write("local_shadow_mats", Destination),
                ],
            );
            graph.pass(
                "local_shadow_cull",
                [
                    Read("local_shadow_mats", Shader),
                    Update("local_shadow_count"),
                    Write("local_shadow_draws", Uav),
                ],
            );
            graph.pass(
                "local_shadow_depth",
                [
                    Read("local_shadow_mats", Shader),
                    Read("local_shadow_draws", Indirect),
                    Read("local_shadow_count", Indirect),
                    Write("local_shadow_atlas", Depth),
                ],
            );
            opaque.push(Read("local_shadow_atlas", Shader));
            opaque.push(Read("local_shadow_mats", Shader));
        }
        if self.active_lights {
            graph.pass("light_cull", [Write("cluster_grid", Uav)]);
            opaque.push(Read("cluster_grid", Shader));
        }
    }
}

impl super::targets::Targets {
    pub fn local_light_pass(
        &self,
        name: Name,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        spot_mats_upload: Option<&ID3D12Resource>,
    ) -> Result<()> {
        unsafe {
            match name {
                "local_shadow_reset" => {
                    if let Some(upload) = spot_mats_upload {
                        list.CopyBufferRegion(
                            &self.resources["local_shadow_mats"],
                            0,
                            upload,
                            0,
                            (MAX_SPOT_SHADOWS * size_of::<SpotShadowMat>()) as u64,
                        );
                    }
                    list.SetComputeRootUnorderedAccessView(
                        8,
                        addr(&self.resources["local_shadow_count"]),
                    );
                    list.SetComputeRootUnorderedAccessView(
                        9,
                        addr(&self.resources["local_shadow_draws"]),
                    );
                    list.SetPipelineState(&p.reset);
                    list.Dispatch(1, 1, 1);
                    list.SetComputeRootUnorderedAccessView(8, addr(&self.resources["stats"]));
                    list.SetComputeRootUnorderedAccessView(9, addr(&self.resources["commands"]));
                }
                "local_shadow_cull" => {
                    list.SetComputeRootUnorderedAccessView(
                        8,
                        addr(&self.resources["local_shadow_count"]),
                    );
                    list.SetComputeRootUnorderedAccessView(
                        9,
                        addr(&self.resources["local_shadow_draws"]),
                    );
                    list.SetPipelineState(
                        p.spot_shadow_cull
                            .as_ref()
                            .context("spot shadow cull pipeline")?,
                    );
                    list.Dispatch(self.max_commands.div_ceil(64).max(1), 1, 1);
                    list.SetComputeRootUnorderedAccessView(8, addr(&self.resources["stats"]));
                    list.SetComputeRootUnorderedAccessView(9, addr(&self.resources["commands"]));
                }
                "local_shadow_depth" => {
                    list.RSSetViewports(&[D3D12_VIEWPORT {
                        Width: SPOT_ATLAS_SIZE as f32,
                        Height: SPOT_ATLAS_SIZE as f32,
                        MaxDepth: 1.,
                        ..Default::default()
                    }]);
                    list.RSSetScissorRects(&[RECT {
                        right: SPOT_ATLAS_SIZE as i32,
                        bottom: SPOT_ATLAS_SIZE as i32,
                        ..Default::default()
                    }]);
                    let ds = self.dsv.at(SPOT_SHADOW_DSV_SLOT);
                    list.ClearDepthStencilView(ds, D3D12_CLEAR_FLAG_DEPTH, 0., 0, &[]);
                    list.OMSetRenderTargets(0, None, false, Some(&ds));
                    list.SetPipelineState(
                        p.spot_shadow_depth
                            .as_ref()
                            .context("spot shadow depth pipeline")?,
                    );
                    list.ExecuteIndirect(
                        &p.signature,
                        MAX_SPOT_SHADOWS as u32 * self.max_commands,
                        &self.resources["local_shadow_draws"],
                        0,
                        &self.resources["local_shadow_count"],
                        0,
                    );
                    list.OMSetRenderTargets(0, None, false, None);
                    self.viewport(list);
                }
                "light_cull" => {
                    list.SetPipelineState(p.light_cull.as_ref().context("light cull pipeline")?);
                    list.Dispatch(
                        self.local_lights.tiles_x.div_ceil(4),
                        self.local_lights.tiles_y.div_ceil(4),
                        CLUSTER_SLICES_Z.div_ceil(4),
                    );
                }
                _ => anyhow::bail!("unknown local light pass {name}"),
            }
        }
        Ok(())
    }
}
