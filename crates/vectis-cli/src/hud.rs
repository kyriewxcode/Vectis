//! Convert egui's tessellated, premultiplied font meshes to the display-only pass.
use anyhow::{ensure, Result};
use egui::{epaint::Primitive, pos2, vec2, Align2, Color32, FontId, Rect};
use std::collections::VecDeque;
use vectis_render::controls::{Controls, Hud};
use vectis_render::metrics::Frame;
use vectis_rhi_dx12::city::surface::{Batch, HudVertex, Overlay};
use vectis_rhi_dx12::city::DisplayMode;

#[allow(dead_code)]
#[derive(Clone, Debug, Default)]
pub struct WorldStreamHud {
    pub tier_cells: [u32; 3],
    pub resident_cells: u32,
    pub max_resident_cells: u32,
    pub pending_io: usize,
    pub mounted_total: u64,
    pub unmounted_total: u64,
    pub active_instances: u32,
    pub max_active_instances: u32,
    pub total_world_instances: u64,
    pub resident_meshes: u32,
    pub cached_unreferenced_meshes: u32,
    pub total_world_meshes: u32,
    pub active_vertices: u32,
    pub max_vertices: u32,
    pub active_indices: u32,
    pub max_indices: u32,
    pub active_materials: u32,
    pub max_materials: u32,
    pub resident_vt_tails: u32,
    pub total_textures: u32,
    pub io_mb_per_sec: f64,
    pub flight_speed_mps: f64,
    pub camera_xyz: [f64; 3],
}

#[allow(dead_code)]
fn fmt_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{}K", n / 1_000)
    } else {
        n.to_string()
    }
}

#[derive(Default)]
pub struct Panel {
    /// Packed core has camera presets and no streamed geometry cells.
    pub packed: bool,
    pub vt: Option<[usize; 4]>,
    pub lod_error: Option<f32>,
    #[allow(dead_code)]
    pub world_stream: Option<WorldStreamHud>,
    pub model: Hud,
    // Frame number, end timestamp, and ticks per second on the direct queue.
    last_completion: Option<(u64, u64, u64)>,
    history: VecDeque<[f32; 2]>,
    pub gpu_budget: u64,
    pub details: bool,
    pub mesh: Overlay,
    context: egui::Context,
}
fn fps_label(ms: f64) -> String {
    if ms <= 0. {
        "-- fps".into()
    } else if ms >= 100. {
        format!("{:.1} fps", 1000. / ms)
    } else {
        format!("{:.0} fps", 1000. / ms)
    }
}

fn frame_label(ms: f64) -> String {
    if ms > 0. {
        format!("Frame {ms:.2}")
    } else {
        "Frame --".into()
    }
}

impl Panel {
    /// Compare consecutive completions, including gaps between submissions.
    /// CPU simulation dt can be several queued frames ahead of these timestamps.
    pub fn push_completed(&mut self, mut row: Frame, end: u64) {
        if let Some((frame, ..)) = self.last_completion {
            if frame >= row.frame {
                return;
            }
        }
        let hz = row.frequency;
        row.frame_ms = match self.last_completion.replace((row.frame, end, hz)) {
            Some((prev, tick, freq))
                if prev + 1 == row.frame && freq == hz && hz > 0 && end > tick =>
            {
                (end - tick) as f64 * 1000. / hz as f64
            }
            _ => 0.,
        };
        self.push(row);
    }

    fn push(&mut self, row: Frame) {
        if row.frame_ms > 0. {
            if self.history.len() == 120 {
                self.history.pop_front();
            }
            self.history
                .push_back([row.frame_ms as f32, row.gpu_ms as f32]);
        }
        self.model.push(row);
    }

    fn graph(&self, p: &egui::Painter, frame: u64, mode: &str) {
        let mint = Color32::from_rgb(89, 237, 197);
        let blue = Color32::from_rgb(116, 180, 255);
        let gold = Color32::from_rgb(255, 190, 107);
        let violet = Color32::from_rgb(188, 158, 255);
        let dim = Color32::from_rgb(169, 190, 208);
        let white = Color32::WHITE;
        let track = Color32::from_rgb(43, 59, 75);
        let label = |x, y, size, color, body: &str| {
            p.text(
                pos2(x, y),
                Align2::LEFT_CENTER,
                body,
                FontId::monospace(size),
                color,
            );
        };
        let right = |y, color, body: &str| {
            p.text(
                pos2(342., y),
                Align2::RIGHT_CENTER,
                body,
                FontId::monospace(12.),
                color,
            );
        };
        let block = |x, y, w, h, c| {
            if w > 0. {
                p.rect_filled(
                    Rect::from_min_size(pos2(x, y), vec2(w, h)),
                    (h * 0.5_f32).min(w * 0.5),
                    c,
                );
            }
        };
        let Some(f) = self.model.sample(frame) else {
            label(28., 40., 13., white, "Waiting for GPU timestamps");
            return;
        };
        let available = p.clip_rect().height();
        let count = if available < 530. { 3 } else { 6 };
        let mut passes: Vec<_> = f.passes.iter().collect();
        passes.sort_by(|a, b| b.1.total_cmp(a.1));
        passes.truncate(count);
        let geometry = 177. + passes.len() as f32 * 19.;
        let mesh = f.mesh.as_ref();
        let lod = mesh.filter(|m| m.lod_histogram.iter().any(|&v| v > 0));
        let memory = geometry + if lod.is_some() { 114. } else { 78. };
        let world_extra = if self.world_stream.is_some() { 66. } else { 0. };
        let bottom = memory
            + 94.
            + if f.vsm.is_some() { 22. } else { 0. }
            + if mesh.is_some() { 22. } else { 0. }
            + if self.vt.is_some() { 22. } else { 0. }
            + world_extra;
        p.rect_filled(
            Rect::from_min_max(pos2(14., 14.), pos2(356., bottom)),
            10.,
            Color32::from_rgba_unmultiplied(9, 18, 29, 236),
        );
        label(28., 39., 21., white, &fps_label(f.frame_ms));
        label(136., 39., 13., mint, &frame_label(f.frame_ms));
        right(39., blue, &format!("GPU {:.2} ms", f.gpu_ms));
        let mut times: Vec<_> = self.history.iter().map(|r| r[0]).collect();
        times.sort_unstable_by(f32::total_cmp);
        let quantile = |pct: usize| {
            times
                .get((times.len() * pct).div_ceil(100).saturating_sub(1))
                .copied()
                .unwrap_or_default()
        };
        let budget = 1000_f32 / 120.;
        // Cap isolated spikes so a cold start cannot flatten the entire chart.
        let peak = (quantile(95) * 1.2)
            .min(quantile(50) * 3.)
            .max(budget * 1.25);
        let y = |ms: f32| 111. - 52. * (ms / peak).min(1.);
        for ms in [0., budget] {
            p.line_segment([pos2(28., y(ms)), pos2(290., y(ms))], (1., track));
        }
        right(y(budget), dim, "8.3 ms");
        for (i, color) in [mint, blue].into_iter().enumerate() {
            let points = self
                .history
                .iter()
                .rev()
                .enumerate()
                .map(|(j, t)| {
                    let x = 290. - j as f32 * 2.2;
                    if t[i] > peak {
                        p.circle_filled(pos2(x, 58.), 2., gold);
                    }
                    pos2(x, y(t[i]))
                })
                .collect();
            p.add(egui::Shape::line(points, (1.6, color)));
        }
        label(
            28.,
            129.,
            12.,
            dim,
            &format!("P50 {:.2}    P99 {:.2}", quantile(50), quantile(99)),
        );
        right(
            129.,
            gold,
            &format!("Max {:.1} ms", times.last().copied().unwrap_or_default()),
        );
        let section = |y, title: &str, value: &str| {
            block(28., y - 14., 314., 1., track);
            label(28., y, 11., dim, title);
            right(y, white, value);
        };
        section(
            157.,
            "GPU PASSES",
            &format!("{} total  /  ms", f.passes.len()),
        );
        for (i, (name, ms)) in passes.iter().enumerate() {
            let cy = 177. + i as f32 * 19.;
            label(
                28.,
                cy,
                12.,
                white,
                &name.chars().take(17).collect::<String>(),
            );
            block(158., cy - 3., 133., 6., track);
            block(
                158.,
                cy - 3.,
                133. * (**ms / passes[0].1.max(0.000001)) as f32,
                6.,
                if i == 0 { mint } else { blue },
            );
            right(cy, white, &format!("{ms:.3}"));
        }
        let tris = mesh.map_or_else(
            || f.occlusion.map_or(f.triangles, |o| o.triangles),
            |m| m.triangles,
        );
        section(
            geometry + 9.,
            "GEOMETRY",
            &format!("{:.2} M triangles", tris as f64 / 1e6),
        );
        let (kind, total, visible, hiz) = if let Some(m) = mesh {
            (
                "meshlets",
                m.meshlets,
                m.meshlets.saturating_sub(m.culled),
                m.occluded_meshlets,
            )
        } else {
            (
                "instances",
                f.instances,
                f.occlusion.map_or(f.visible, |o| o.submitted),
                f.occlusion.map_or(0, |o| o.culled),
            )
        };
        let rejected = total.saturating_sub(visible + hiz);
        let stack = |cy, values: &[u32], colors: &[Color32]| {
            let sum = values.iter().map(|&v| v as f32).sum::<f32>().max(1.);
            let mut x = 28.;
            for (&v, &color) in values.iter().zip(colors) {
                let w = 314. * v as f32 / sum;
                block(x, cy, (w - 1.).max(0.), 7., color);
                x += w;
            }
        };
        label(
            28.,
            geometry + 29.,
            12.,
            white,
            &format!("{visible} / {total} {kind}"),
        );
        right(
            geometry + 29.,
            mint,
            &format!("{:.0}% drawn", 100. * visible as f32 / total.max(1) as f32),
        );
        stack(
            geometry + 42.,
            &[visible, rejected, hiz],
            &[mint, blue, violet],
        );
        label(28., geometry + 61., 11., mint, "Drawn");
        label(
            107.,
            geometry + 61.,
            11.,
            blue,
            &format!(
                "{} {rejected}",
                if self.packed { "Other" } else { "Frustum" }
            ),
        );
        right(geometry + 61., violet, &format!("Hi-Z {hiz}"));
        if let Some(m) = lod {
            let colors = [mint, blue, violet, gold, Color32::LIGHT_RED, dim];
            stack(geometry + 76., &m.lod_histogram, &colors);
            for (i, &c) in colors.iter().enumerate() {
                label(
                    28. + 54. * i as f32,
                    geometry + 95.,
                    11.,
                    c,
                    ["LOD 0", "LOD 1", "LOD 2", "LOD 3", "LOD 4", "LOD 5+"][i],
                );
            }
        }
        section(
            memory + 9.,
            "RESIDENCY",
            &format!("Upload {:.0} KiB", f.upload_bytes as f64 / 1024.),
        );
        let meter = |y, name: &str, used: u64, limit: u64, color, unit: &str| {
            label(28., y, 12., white, name);
            let ratio = used as f32 / limit.max(1) as f32;
            block(91., y - 3., 102., 6., track);
            block(
                91.,
                y - 3.,
                102. * ratio.min(1.),
                6.,
                if ratio > 0.9 { gold } else { color },
            );
            right(y, white, &format!("{used} / {limit} {unit}"));
        };
        let mut row = memory + 31.;
        meter(
            row,
            "Scene",
            f.gpu_bytes >> 20,
            self.gpu_budget >> 20,
            blue,
            "MiB",
        );
        if let Some(m) = mesh {
            row += 22.;
            if self.packed && !m.streaming {
                label(28., row, 12., violet, "LOD table in scene");
                right(
                    row,
                    white,
                    &format!("{:.1} MiB", m.resident_bytes as f64 / 1048576.),
                );
            } else {
                meter(
                    row,
                    "Mesh",
                    m.resident_bytes >> 20,
                    m.budget >> 20,
                    violet,
                    "MiB",
                );
            }
        }
        if let Some([slots, resident, _, _]) = self.vt {
            row += 22.;
            meter(row, "VT", resident as u64, slots as u64, mint, "pg");
        }
        let missing = self.vt.map_or(0, |v| v[3]);
        if let Some(v) = f.vsm {
            row += 22.;
            label(28., row, 12., violet, "VSM");
            right(
                row,
                white,
                &format!("{} updated   {} / 1024 pg", v.updated, v.resident),
            );
        }
        if let Some(ws) = &self.world_stream {
            row += 22.;
            meter(
                row,
                "Inst",
                u64::from(ws.active_instances / 1000),
                u64::from(ws.max_active_instances.max(1000) / 1000),
                mint,
                "K",
            );
            row += 22.;
            meter(
                row,
                "VB",
                (u64::from(ws.active_vertices) * 32) >> 20,
                ((u64::from(ws.max_vertices) * 32) >> 20).max(1),
                gold,
                "MiB",
            );
            row += 22.;
            label(28., row, 11., mint, "World");
            right(
                row,
                white,
                &format!(
                    "T {}/{}/{} M{} Q{} {:.0}MB/s {:.0}m/s",
                    ws.tier_cells[0],
                    ws.tier_cells[1],
                    ws.tier_cells[2],
                    fmt_count(u64::from(ws.resident_meshes)),
                    ws.pending_io,
                    ws.io_mb_per_sec,
                    ws.flight_speed_mps
                ),
            );
        }
        let pages = mesh.map_or(0, |m| m.missing_pages);
        let status = if self.packed {
            match self.lod_error {
                Some(e) if mesh.is_some_and(|m| m.streaming) => {
                    format!("LOD {e:.2} px   Missing Mesh {pages}   VT {missing}")
                }
                Some(e) => format!("LOD {e:.2} px    Missing VT {missing}"),
                None => format!("Indexed    Missing VT {missing}"),
            }
        } else {
            format!("Missing   Mesh {pages}    VT {missing}")
        };
        label(
            28.,
            row + 21.,
            12.,
            if pages > 0 || missing > 0 { gold } else { dim },
            &status,
        );
        block(28., bottom - 33., 314., 1., track);
        label(
            28.,
            bottom - 17.,
            11.,
            dim,
            &format!("{mode}    G details    H hide"),
        );
        right(bottom - 17., dim, &format!("#{}", f.frame));
    }
    pub fn layout(
        &mut self,
        c: &Controls,
        frame: u64,
        display: DisplayMode,
        mesh_available: bool,
    ) -> Result<()> {
        self.mesh.verts.clear();
        self.mesh.batches.clear();
        if !c.hud {
            return Ok(());
        }
        let [width, height] = c.size.map(|n| n as f32);
        let mode = if self.world_stream.is_some() {
            "OPEN WORLD"
        } else if self.packed {
            "CORE"
        } else if c.paused {
            "PAUSED"
        } else if c.playback {
            "REPLAY"
        } else if c.recording {
            "REC"
        } else if c.hud_focus {
            "HUD"
        } else {
            "FLY"
        };
        type Section = (&'static str, Vec<(&'static str, String)>);
        let mut sections: Vec<Section> = Vec::new();
        let mut passes = Vec::new();
        let sample = self.model.sample(frame);
        if self.details {
            if let Some(f) = sample {
                let tris = f.mesh.as_ref().map_or_else(
                    || f.occlusion.map_or(f.triangles, |o| o.triangles),
                    |m| m.triangles,
                );
                let mut geometry = vec![
                    (
                        "Instances",
                        format!(
                            "{} / {}",
                            f.occlusion.map_or(f.visible, |o| o.submitted),
                            f.instances
                        ),
                    ),
                    ("Triangles", tris.to_string()),
                ];
                if let Some(o) = f.occlusion {
                    geometry.push((
                        "Hidden / restored",
                        format!("{} / {}", o.culled, o.recovered),
                    ));
                }
                if let Some(m) = &f.mesh {
                    geometry.extend([
                        (
                            "Meshlets",
                            format!("{} / {}", m.meshlets.saturating_sub(m.culled), m.meshlets),
                        ),
                        (
                            "Frustum / Hi-Z",
                            format!(
                                "{} / {}",
                                m.culled
                                    .saturating_sub(m.occluded_meshlets)
                                    .saturating_sub(m.subpixel_meshlets)
                                    .saturating_sub(m.cone_culled)
                                    .saturating_sub(m.blend_meshlets),
                                m.occluded_meshlets
                            ),
                        ),
                    ]);
                    if self.packed {
                        geometry.push(("Subpixel meshlets", m.subpixel_meshlets.to_string()));
                        geometry.push((
                            "Backfaces / subpixel",
                            format!("{} / {}", m.backfaces, m.subpixel),
                        ));
                        geometry.push((
                            "Hardware triangles",
                            tris.saturating_sub(m.backfaces)
                                .saturating_sub(m.subpixel)
                                .saturating_sub(m.micro_triangles)
                                .to_string(),
                        ));
                        geometry.push((
                            "Cone / blend skipped",
                            format!("{} / {}", m.cone_culled, m.blend_meshlets),
                        ));
                        if m.traversal_candidates != 0 {
                            geometry.push((
                                "Visited / candidates",
                                format!("{} / {}", m.traversal_visited, m.traversal_candidates),
                            ));
                        }
                        if m.blend_draws != 0 {
                            geometry.push((
                                "Blend draws / tris",
                                format!("{} / {}", m.blend_draws, m.blend_triangles),
                            ));
                        }
                        if m.visibility_buffer {
                            geometry.push((
                                "Visibility buffer",
                                if m.micro_raster {
                                    "CS tiles + HW"
                                } else {
                                    "CS cull + HW"
                                }
                                .to_string(),
                            ));
                            if m.micro_raster {
                                geometry.push((
                                    "SW clusters / tiles",
                                    format!("{} / {}", m.micro_clusters, m.micro_tiles),
                                ));
                                geometry.push((
                                    "SW tris / pixels",
                                    format!("{} / {}", m.micro_triangles, m.micro_pixels),
                                ));
                                if m.micro_overflow > 0 {
                                    geometry.push(("SW fallback", m.micro_overflow.to_string()));
                                }
                            }
                        }
                    } else {
                        geometry.push(("Backfaces", m.backfaces.to_string()));
                    }
                }
                sections.push(("VISIBILITY", geometry));
                if let Some(v) = f.vsm {
                    sections.push((
                        "VIRTUAL SUN SHADOWS",
                        vec![
                            ("Resident pages", format!("{} / 1024", v.resident)),
                            (
                                "Updated / needed",
                                format!("{} / {}", v.updated, v.requested),
                            ),
                            ("Evicted / regions", format!("{} / {}", v.evicted, v.rects)),
                            (
                                "Draws / triangles",
                                format!("{} / {}", v.draws, v.triangles),
                            ),
                        ],
                    ));
                }
                if let Some(m) = &f.mesh {
                    let mut lod = Vec::new();
                    if let Some(error) = self.lod_error {
                        let [a, b, c, d, e, g] = m.lod_histogram;
                        lod.push(("LOD 0 / 1 / 2", format!("{a} / {b} / {c}")));
                        lod.push(("LOD 3 / 4 / 5+", format!("{d} / {e} / {g}")));
                        let auto: u32 = m.lod_histogram.iter().sum();
                        lod.push((
                            "Auto / fixed",
                            format!(
                                "{} / {}",
                                auto,
                                m.meshlets.saturating_sub(m.culled).saturating_sub(auto)
                            ),
                        ));
                        lod.push((
                            "LOD error",
                            if error == 0. {
                                "Locked   0 resume".into()
                            } else {
                                format!("{error:.2} px    [ ]   0 lock")
                            },
                        ));
                    }
                    if self.packed && !m.streaming {
                        lod.push((
                            "LOD table in scene",
                            format!("{:.1} MiB", m.resident_bytes as f64 / 1048576.),
                        ));
                    } else if m.streaming && !self.packed {
                        let [up, down] = m.lod_changes;
                        lod.push(("Finer / coarser", format!("{up} / {down}")));
                        lod.push((
                            "Groups visited",
                            format!("{} / {}", m.traversal_groups, m.hierarchy_groups),
                        ));
                        lod.push(("Coarse groups", m.fallback_groups.to_string()));
                    }
                    if !lod.is_empty() {
                        sections.push(("LEVEL OF DETAIL", lod));
                    }
                }
                if let Some(m) = f.mesh.as_ref().filter(|m| !self.packed || m.streaming) {
                    let mut pages = vec![
                        (
                            "Mesh pool",
                            format!(
                                "{:.1} / {} MiB",
                                m.resident_bytes as f64 / 1048576.,
                                m.budget >> 20
                            ),
                        ),
                        (
                            "Loaded / evicted",
                            format!("+{} / -{}", m.uploads, m.evictions),
                        ),
                    ];
                    if m.streaming {
                        pages.push((
                            "Requested / base",
                            format!("{} / {}", m.requested_pages, m.required_pages),
                        ));
                        pages.push(("Missing pages", m.missing_pages.to_string()));
                        pages.push((
                            "Page table",
                            format!("{:.1} KiB", m.page_table_bytes as f64 / 1024.),
                        ));
                    } else {
                        pages.push(("Coarse instances", m.fallback_instances.to_string()));
                    }
                    sections.push(("MESH STREAMING", pages));
                }
                if let Some([slots, resident, requested, missing]) = self.vt {
                    sections.push((
                        "VIRTUAL TEXTURES",
                        vec![
                            ("Resident pages", format!("{resident} / {slots}")),
                            ("Needed / missing", format!("{requested} / {missing}")),
                        ],
                    ));
                }
                let mut scene = Vec::new();
                if self.packed {
                    scene.push((
                        "GPU / budget",
                        format!(
                            "{:.1} / {} MiB",
                            f.gpu_bytes as f64 / 1048576.,
                            self.gpu_budget >> 20
                        ),
                    ));
                } else {
                    scene.push((
                        "CPU / GPU",
                        format!(
                            "{:.1} / {:.1} MiB",
                            f.cpu_bytes as f64 / 1048576.,
                            f.gpu_bytes as f64 / 1048576.
                        ),
                    ));
                    scene.push((
                        "Cells / missing",
                        format!(
                            "{} / {}    ({}, {})",
                            f.chunks, f.missing, f.camera[0], f.camera[1]
                        ),
                    ));
                    scene.push((
                        "Upload / pending",
                        format!(
                            "{} / {} KiB",
                            f.upload_bytes / 1024,
                            f.retiring_bytes / 1024
                        ),
                    ));
                }
                if let Some(d) = f.dxr {
                    scene.push((
                        "DXR instances",
                        format!(
                            "{}   {:.1} MiB",
                            d.instances,
                            d.resident_bytes as f64 / 1048576.
                        ),
                    ));
                }
                sections.push(("SCENE MEMORY", scene));
                if let Some(ws) = &self.world_stream {
                    let vb_used_g =
                        (u64::from(ws.active_vertices) * 32) as f64 / (1024.0 * 1024.0 * 1024.0);
                    let vb_max_g =
                        (u64::from(ws.max_vertices) * 32) as f64 / (1024.0 * 1024.0 * 1024.0);
                    let ib_used_g =
                        (u64::from(ws.active_indices) * 4) as f64 / (1024.0 * 1024.0 * 1024.0);
                    let ib_max_g =
                        (u64::from(ws.max_indices) * 4) as f64 / (1024.0 * 1024.0 * 1024.0);
                    let stream = vec![
                        (
                            "Cells T0/T1/T2",
                            format!(
                                "{} / {} / {}  ({}/{})",
                                ws.tier_cells[0],
                                ws.tier_cells[1],
                                ws.tier_cells[2],
                                ws.resident_cells,
                                ws.max_resident_cells
                            ),
                        ),
                        (
                            "Queue / +M -U",
                            format!(
                                "{} io   +{} / -{}",
                                ws.pending_io, ws.mounted_total, ws.unmounted_total
                            ),
                        ),
                        (
                            "Active inst",
                            format!(
                                "{} / {} ({} world)",
                                fmt_count(u64::from(ws.active_instances)),
                                fmt_count(u64::from(ws.max_active_instances)),
                                fmt_count(ws.total_world_instances)
                            ),
                        ),
                        (
                            "Meshes res/lru",
                            format!(
                                "{} / {} ({} world)",
                                fmt_count(u64::from(ws.resident_meshes)),
                                fmt_count(u64::from(ws.cached_unreferenced_meshes)),
                                fmt_count(u64::from(ws.total_world_meshes))
                            ),
                        ),
                        (
                            "VB / IB pool",
                            format!(
                                "{vb_used_g:.2}/{vb_max_g:.2}G  {ib_used_g:.2}/{ib_max_g:.2}G"
                            ),
                        ),
                        (
                            "Mat / VT tails",
                            format!(
                                "{}/{}  {}/{}",
                                fmt_count(u64::from(ws.active_materials)),
                                fmt_count(u64::from(ws.max_materials)),
                                fmt_count(u64::from(ws.resident_vt_tails)),
                                fmt_count(u64::from(ws.total_textures))
                            ),
                        ),
                        (
                            "I/O / Speed",
                            format!(
                                "{:.1} MB/s   {:.0} m/s",
                                ws.io_mb_per_sec, ws.flight_speed_mps
                            ),
                        ),
                    ];
                    sections.push(("WORLD STREAMING", stream));
                }
                passes.extend(f.passes.iter());
                passes.sort_by(|a, b| b.1.total_cmp(a.1));
            }
        }
        let legend = match display {
            DisplayMode::TexelDensity => {
                "Base tx/m   Pink 0   Red <32   Amber <64   Green <256   Blue 256+   Gray no map"
            }
            DisplayMode::Lod if self.lod_error.is_some() => {
                "0 teal  1 blue  2 purple  3 gold  4 orange  5+ pink  Fixed gray"
            }
            DisplayMode::Lod => "Gray single   Orange near   Blue far",
            DisplayMode::Overdraw => {
                "Before depth    Blue 1   Teal 2   Yellow 3   Orange 4-6   Red 7+"
            }
            DisplayMode::Meshlets if self.packed => "Stable meshlet IDs    F9 show LOD levels",
            DisplayMode::Meshlets => "Stable meshlet IDs    9 show LOD levels",
            _ => "",
        };
        let split = !passes.is_empty();
        let panel_w = if split { 752. } else { 412. };
        let left_h = sections
            .iter()
            .map(|(_, rows)| 36. + rows.len() as f32 * 20.)
            .sum::<f32>();
        let right_h = 40. + passes.len() as f32 * 24.;
        let footer = 94. + left_h.max(right_h);
        let bottom = footer + if legend.is_empty() { 80. } else { 102. };
        let graph_h = 563. + if self.world_stream.is_some() { 66. } else { 0. };
        let zoom = if self.details {
            1.24_f32
                .min(height / (bottom + 16.))
                .min(width / (panel_w + 32.))
        } else {
            1.30_f32.min(height / graph_h).min(width / 370.)
        }
        .max(0.1);
        let mut raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(
                pos2(0., 0.),
                vec2(width / zoom, height / zoom),
            )),
            ..Default::default()
        };
        raw.viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(zoom);
        let context = self.context.clone();
        let mut out=context.run_ui(raw,|ui|{
            let p=ui.painter();
            if !self.details{return self.graph(p,frame,mode);}
            let Some(f)=sample else{return self.graph(p,frame,mode)};
            let mint=Color32::from_rgb(102,235,199);
            let blue=Color32::from_rgb(128,191,255);
            let purple=Color32::from_rgb(197,171,255);
            let gold=Color32::from_rgb(255,198,123);
            let dim=Color32::from_rgb(172,194,211);
            let white=Color32::WHITE;
            let box_at=|x,y,w,h,r,color|{p.rect_filled(Rect::from_min_size(pos2(x,y),vec2(w,h)),r,color);};
            let text=|x,y,anchor,sz,color,s:&str|{
                p.text(pos2(x,y),anchor,s,FontId::monospace(sz),color);
            };
            let left=Align2::LEFT_CENTER;
            let right=Align2::RIGHT_CENTER;
            let edge=14.+panel_w;
            box_at(14.,14.,panel_w,bottom-14.,12.,Color32::from_rgba_unmultiplied(8,16,26,242));
            text(30.,36.,left,13.,mint,&format!("VECTIS   /   {mode}   /   {display:?}"));
            if split{
                let location = if let Some(ws) = &self.world_stream {
                    let [x, y, z] = ws.camera_xyz;
                    format!("XYZ {x:.1} {y:.1} {z:.1}")
                } else if self.packed {
                    let [x, y, z] = f.position;
                    format!("XYZ {x:.1} {y:.1} {z:.1}")
                } else {
                    format!("Tick {}", f.tick)
                };
                text(edge-16.,36.,right,12.,dim,&format!("{} x {}    Frame {}    {location}", c.size[0],c.size[1],f.frame));
            }
            text(30.,66.,left,22.,white,&fps_label(f.frame_ms));
            text(154.,66.,left,15.,mint,&format!("{} ms",frame_label(f.frame_ms)));
            text(302.,66.,left,15.,blue,&format!("GPU {:.2} ms",f.gpu_ms));
            let mut y=90.;
            for (i,(title,rows)) in sections.iter().enumerate(){
                let color=[mint,purple,blue,gold,mint][i%5];
                box_at(26.,y,388.,28.+20.*rows.len() as f32,6.,Color32::from_rgb(22,35,49));
                box_at(37.,y+8.,3.,11.,1.,color);
                text(48.,y+14.,left,12.,color,title);
                y+=34.;
                for (name,value) in rows{
                    text(38.,y,left,13.,dim,name);
                    text(402.,y,right,13.,white,value);
                    y+=20.;
                }
                y+=2.;
            }
            if let Some((_,max))=passes.first(){
                box_at(424.,90.,330.,footer-100.,6.,Color32::from_rgb(18,30,44));
                text(438.,107.,left,13.,blue,&format!("GPU PASSES   /   {}",passes.len()));
                text(741.,107.,right,12.,dim,"ms");
                for (i,(name,ms)) in passes.iter().enumerate(){
                    let cy=135.+i as f32*24.;
                    let col=if i==0{mint}else{blue};
                    text(438.,cy,left,13.,if i<3 {white}else{dim},name);
                    box_at(613.,cy-3.,66.,6.,3.,Color32::from_rgb(41,58,75));
                    let w=66.*(**ms/max.max(0.000001)) as f32;
                    if w>0. {box_at(613.,cy-3.,w,6.,3.,col);}
                    text(741.,cy,right,13.,if i<3 {col}else{white},&format!("{ms:.3}"));
                }
            }
            let keys=if self.packed && mesh_available {"F1 RGB  F2 ID  F3 Albedo  F4 Normal  F5 Depth  F6 Bounds  F7 Heat  F8 Meshlets  F9 LOD  F10 Density"}
              else if self.packed {"F1 RGB  F2 ID  F3 Albedo  F4 Normal  F5 Depth  F6 Bounds  F7 Heat  F10 Density"}
              else if mesh_available {"1 RGB   2 ID   3 Albedo   4 Normal   5 Depth   6 Bounds   7 Heat   8 Meshlets   9 LOD"}
              else {"1 RGB   2 ID   3 Albedo   4 Normal   5 Depth   6 Bounds   7 Heat   9 LOD"};
            if split{
                text(30.,footer+12.,left,12.,mint,keys);
                let navigation = if self.world_stream.is_some() {
                    "1-8 Landmarks   Drag look   WASD+QE   Wheel speed   Shift/Ctrl   Esc exit"
                } else if self.packed {
                    "1-6 Cameras   Drag to look   WASD + QE   Shift fast   Esc exit"
                } else {
                    "Drag to look   WASD + QE   P pause   R record   L play   Esc exit"
                };
                text(30.,footer+34.,left,12.,dim,navigation);
                text(30.,footer+56.,left,12.,gold,legend);
            }
            text(edge-16.,bottom-20.,right,13.,white,"G graph    H hide");
        });
        for (id, deltas) in out.textures_delta.set.drain() {
            for delta in deltas {
                ensure!(id == egui::TextureId::Managed(0), "unexpected egui texture");
                let egui::ImageData::Color(image) = delta.image;
                let [w, h] = image.resolution();
                if delta.pos.is_none() {
                    self.mesh.dims = [w as u32, h as u32];
                    self.mesh.image.resize(w * h, 0);
                }
                let [x, y] = delta.pos.unwrap_or([0, 0]);
                let stride = self.mesh.dims[0] as usize;
                ensure!(
                    x + w <= stride && y + h <= self.mesh.dims[1] as usize,
                    "egui font patch out of range"
                );
                for (j, row) in image.pixels().chunks_exact(w).enumerate() {
                    let start = (y + j) * stride + x;
                    for (dst, p) in self.mesh.image[start..start + w].iter_mut().zip(row) {
                        *dst = u32::from_le_bytes(p.to_array());
                    }
                }
                self.mesh.dirty = true;
            }
        }
        out.textures_delta.clear();
        let scale = out.pixels_per_point;
        for clipped in self.context.tessellate(out.shapes, scale) {
            let Primitive::Mesh(mesh) = clipped.primitive else {
                continue;
            };
            ensure!(
                mesh.texture_id == egui::TextureId::Managed(0),
                "unexpected overlay texture"
            );
            let first = self.mesh.verts.len() as u32;
            for idx in mesh.indices {
                let v = &mesh.vertices[idx as usize];
                self.mesh.verts.push(HudVertex {
                    pos: [
                        v.pos.x * scale * 2. / width - 1.,
                        1. - v.pos.y * scale * 2. / height,
                    ],
                    uv: [v.uv.x, v.uv.y],
                    color: u32::from_le_bytes(v.color.to_array()),
                });
            }
            let clip = clipped.clip_rect;
            let x = |v: f32| (v * scale).clamp(0., width).round() as i32;
            let y = |v: f32| (v * scale).clamp(0., height).round() as i32;
            self.mesh.batches.push(Batch {
                first,
                count: self.mesh.verts.len() as u32 - first,
                scissor: [x(clip.min.x), y(clip.min.y), x(clip.max.x), y(clip.max.y)],
            });
        }
        Ok(())
    }
}

#[test]
fn hud_real_font_and_mesh() {
    let mut hud = Panel::default();
    let mut c = Controls::new("test".into(), [800, 450]);
    hud.layout(&c, 1, DisplayMode::Rgb, true).unwrap();
    assert!(!hud.mesh.verts.is_empty() && !hud.mesh.image.is_empty() && hud.mesh.dirty);
    c.hud = false;
    hud.layout(&c, 2, DisplayMode::Rgb, true).unwrap();
    assert!(hud.mesh.verts.is_empty());
}

#[test]
fn streaming_counters_fit_hud() -> Result<()> {
    use vectis_render::metrics::{Frame, MeshStats};
    let mut hud = Panel {
        details: true,
        lod_error: Some(2.),
        ..Default::default()
    };
    hud.model.push(Frame {
        frame: 1,
        frame_ms: 8.,
        gpu_ms: 6.,
        mesh: Some(MeshStats {
            streaming: true,
            meshlets: 50_138,
            culled: 27_293,
            lod_histogram: [1247, 3726, 375, 0, 0, 0],
            lod_changes: [12, 24],
            traversal_groups: 1_234_567,
            hierarchy_groups: 2_345_678,
            fallback_groups: 123_456,
            requested_pages: 123_456,
            required_pages: 12_345,
            missing_pages: 111_111,
            page_table_bytes: 32 << 20,
            ..Default::default()
        }),
        ..Default::default()
    });
    let controls = Controls::new("test".into(), [1024, 720]);
    hud.layout(&controls, 1, DisplayMode::Lod, true)?;
    // Include the panel's one-pixel antialiasing fringe.
    assert!(hud
        .mesh
        .verts
        .iter()
        .all(|v| (v.pos[0] + 1.) * 512. <= 429.));
    Ok(())
}

#[test]
fn hud_uses_same_queue_as_gpu_passes_even_when_cpu_runs_ahead() {
    let mut hud = Panel::default();
    let mut sample = |id, tick, frequency| {
        hud.push_completed(
            Frame {
                frame: id,
                frequency,
                frame_ms: 8.04,
                gpu_ms: 556.68,
                ..Default::default()
            },
            tick,
        );
        hud.model.sample(id).unwrap().frame_ms
    };
    let hz = 1_000_000_000;
    assert_eq!(fps_label(sample(1, hz, hz)), "-- fps");
    let slow = sample(2, hz + 556_680_000, hz);
    assert!((slow - 556.68).abs() < 1e-6);
    assert_eq!(fps_label(slow), "1.8 fps");
    assert_eq!(sample(3, 3 * hz, hz), 1443.32); // includes idle time
    assert_eq!(sample(5, 4 * hz, hz), 0.);
    assert_eq!(sample(6, hz, hz), 0.);
    assert_eq!(sample(7, hz + 100, 0), 0.);
    assert_eq!(sample(8, hz + 200, hz), 0.);
    assert_eq!(hud.history.len(), 2);
}

#[test]
fn packed_camera_panels_toggle_with_vt() -> Result<()> {
    let mut hud = Panel {
        packed: true,
        gpu_budget: 6550 << 20,
        vt: Some([14400, 1408, 1408, 0]),
        lod_error: Some(2.),
        ..Default::default()
    };
    hud.push(Frame {
        frame: 1,
        frame_ms: 16.,
        gpu_ms: 12.,
        position: [337.59, 6.09, 320.57],
        mesh: Some(vectis_render::metrics::MeshStats {
            streaming: true,
            budget: 1024 << 20,
            visibility_buffer: true,
            micro_raster: true,
            micro_triangles: 128,
            requested_pages: 977,
            resident_bytes: 977 << 16,
            ..Default::default()
        }),
        ..Default::default()
    });
    let mut c = Controls::new("core".into(), [1920, 1080]);
    for details in [true, false] {
        hud.details = details;
        c.hud = true;
        hud.layout(&c, 1, DisplayMode::Overdraw, true)?;
        assert!(!hud.mesh.verts.is_empty());
        c.hud = false;
        hud.layout(&c, 1, DisplayMode::Overdraw, true)?;
        assert!(hud.mesh.verts.is_empty());
    }
    Ok(())
}

#[test]
fn profiler_switches_layouts_across_window_sizes() -> Result<()> {
    let mut hud = Panel::default();
    hud.push(Frame {
        frame: 1,
        frame_ms: 6.,
        gpu_ms: 3.,
        passes: (0..25)
            .map(|i| (format!("pass_{i}"), i as f64 / 100.))
            .collect(),
        ..Default::default()
    });
    for size in [[1920, 1080], [800, 450], [1280, 720]] {
        let controls = Controls::new("test".into(), size);
        for details in [false, true, false] {
            hud.details = details;
            hud.layout(&controls, 1, DisplayMode::Rgb, true)?;
            assert!(!hud.mesh.verts.is_empty());
            assert!(hud
                .mesh
                .verts
                .iter()
                .all(|v| v.pos.iter().all(|n| n.abs() <= 1.)));
        }
    }
    Ok(())
}

#[test]
fn world_stream_hud_renders_cleanly_in_both_modes() -> Result<()> {
    for lod_error in [Some(2.0), None] {
        let mut hud = Panel {
            packed: true,
            gpu_budget: 11 << 30,
            vt: Some([14400, 3200, 3200, 0]),
            lod_error,
            world_stream: Some(WorldStreamHud {
                tier_cells: [24, 18, 12],
                resident_cells: 54,
                max_resident_cells: 512,
                pending_io: 3,
                mounted_total: 120,
                unmounted_total: 66,
                active_instances: 312_000,
                max_active_instances: 524_288,
                total_world_instances: 8_808_538,
                resident_meshes: 14_200,
                cached_unreferenced_meshes: 2_400,
                total_world_meshes: 121_452,
                active_vertices: 50_000_000,
                max_vertices: 100_663_296,
                active_indices: 150_000_000,
                max_indices: 322_122_547,
                active_materials: 48_000,
                max_materials: 131_072,
                resident_vt_tails: 12_400,
                total_textures: 71_400,
                io_mb_per_sec: 412.5,
                flight_speed_mps: 120.0,
                camera_xyz: [1234.5, 45.6, -7890.1],
            }),
            ..Default::default()
        };
        hud.push(Frame {
            frame: 1,
            frame_ms: 6.5,
            gpu_ms: 5.2,
            gpu_bytes: 4 << 30,
            passes: [
                ("vis_cull".into(), 1.4),
                ("opaque".into(), 2.1),
                ("vsm".into(), 0.8),
            ]
            .into(),
            ..Default::default()
        });
        for size in [[1920, 1080], [1280, 720]] {
            let controls = Controls::new("open_world".into(), size);
            for details in [true, false] {
                hud.details = details;
                hud.layout(&controls, 1, DisplayMode::Rgb, lod_error.is_some())?;
                assert!(!hud.mesh.verts.is_empty());
                assert!(hud
                    .mesh
                    .verts
                    .iter()
                    .all(|v| v.pos.iter().all(|n| n.abs() <= 1.01)));
            }
        }
    }
    Ok(())
}
