//! Convert egui's tessellated, premultiplied font meshes to the display-only pass.
use anyhow::{ensure, Result};
use egui::{epaint::Primitive, pos2, vec2, Align2, Color32, FontId, Rect};
use std::collections::VecDeque;
use vectis_render::controls::{Controls, Hud};
use vectis_render::metrics::Frame;
use vectis_rhi_dx12::city::surface::{Batch, HudVertex, Overlay};

#[derive(Default)]
pub struct Panel {
    pub model: Hud,
    history: VecDeque<[f32; 2]>,
    pub details: bool,
    pub mesh: Overlay,
    context: egui::Context,
}
impl Panel {
    pub fn push(&mut self, row: Frame) {
        if self.history.len() == 120 {
            self.history.pop_front();
        }
        self.history
            .push_back([row.frame_ms as f32, row.gpu_ms as f32]);
        self.model.push(row);
    }

    fn graph(&self, p: &egui::Painter, frame: u64, mode: &str) {
        let mint = Color32::from_rgb(89, 237, 197);
        let blue = Color32::from_rgb(116, 180, 255);
        let dim = Color32::from_rgb(160, 181, 200);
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
        p.rect_filled(
            Rect::from_min_max(pos2(14., 14.), pos2(318., 266.)),
            10.,
            Color32::from_rgba_unmultiplied(9, 18, 29, 235),
        );
        label(
            28.,
            247.,
            11.,
            dim,
            &format!("{mode}    G details    H hide"),
        );
        let Some(f) = self.model.sample(frame) else {
            label(28., 40., 13., dim, "Waiting for GPU timestamps");
            return;
        };
        label(
            28.,
            39.,
            20.,
            Color32::WHITE,
            &format!("{:.0} fps", 1000. / f.frame_ms.max(0.01)),
        );
        label(137., 39., 12., mint, &format!("Frame {:.2}", f.frame_ms));
        label(230., 39., 12., blue, &format!("GPU {:.2}", f.gpu_ms));
        let budget = 1000_f32 / 120.;
        let peak = self
            .history
            .iter()
            .flatten()
            .copied()
            .fold(budget * 1.2, f32::max);
        let y = |ms: f32| 118. - 58. * ms / peak;
        for ms in [0., budget] {
            p.line_segment([pos2(28., y(ms)), pos2(257., y(ms))], (1., track));
        }
        label(264., y(budget), 11., dim, "8.3ms");
        for (i, color) in [mint, blue].into_iter().enumerate() {
            let points = self
                .history
                .iter()
                .rev()
                .enumerate()
                .map(|(j, t)| pos2(257. - j as f32 * 1.92, y(t[i])))
                .collect();
            p.add(egui::Shape::line(points, (1.6, color)));
        }
        let mut passes: Vec<_> = f.passes.iter().collect();
        passes.sort_by(|a, b| b.1.total_cmp(a.1));
        label(28., 136., 11., dim, "GPU PASSES                         ms");
        for (i, (name, ms)) in passes.iter().take(4).enumerate() {
            let cy = 156. + i as f32 * 21.;
            label(
                28.,
                cy,
                12.,
                Color32::WHITE,
                &name.chars().take(14).collect::<String>(),
            );
            let bar = |w| Rect::from_min_size(pos2(136., cy - 3.), vec2(w, 6.));
            p.rect_filled(bar(116.), 3., track);
            let fraction = **ms / passes[0].1.max(0.000001);
            p.rect_filled(
                bar(116. * fraction as f32),
                3.,
                if i == 0 { mint } else { blue },
            );
            label(264., cy, 12., Color32::WHITE, &format!("{ms:.2}"));
        }
    }
    pub fn layout(&mut self, c: &Controls, frame: u64) -> Result<()> {
        self.mesh.verts.clear();
        self.mesh.batches.clear();
        if !c.hud {
            return Ok(());
        }
        let [width, height] = c.size.map(|n| n as f32);
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(width, height))),
            ..Default::default()
        };
        let mode = if c.paused {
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
        let mut lines = Vec::new();
        if self.details {
            if let Some(f) = self.model.sample(frame) {
                lines.push(format!(
                    "{:>5.0} fps    frame {:>5.2} ms    GPU {:>5.2} ms",
                    1000. / f.frame_ms,
                    f.frame_ms,
                    f.gpu_ms
                ));
                lines.push(format!(
                    "Culling     {:>5} / {:<5}      {:>6} tris",
                    f.occlusion.map_or(f.visible, |o| o.submitted),
                    f.instances,
                    f.mesh.as_ref().map_or_else(
                        || f.occlusion.map_or(f.triangles, |o| o.triangles),
                        |m| m.triangles
                    )
                ));
                if let Some(m) = &f.mesh {
                    lines.push(format!(
                        "Meshlets   {} / {}     {:>4.1} MiB",
                        m.meshlets - m.culled,
                        m.meshlets,
                        m.resident_bytes as f64 / 1048576.
                    ));
                    lines.push(format!(
                        "Pages    +{} -{}     {} coarse instances",
                        m.uploads, m.evictions, m.fallback_instances
                    ));
                }
                if let Some(d) = &f.dxr {
                    lines.push(format!(
                        "DXR    {} instances     {:>4.1} MiB",
                        d.instances,
                        d.resident_bytes as f64 / 1048576.
                    ));
                }
                if let Some(o) = f.occlusion {
                    lines.push(format!(
                        "Hi-Z      {:>5} hidden      {:>5} restored",
                        o.culled, o.recovered
                    ));
                }
                lines.push(format!(
                    "Resident    {:>2} cells          ({:>2}, {:>2})",
                    f.chunks, f.camera[0], f.camera[1]
                ));
                lines.push(format!(
                    "Scene       CPU {:>4.1} MiB     GPU {:>4.1} MiB",
                    f.cpu_bytes as f64 / 1048576.,
                    f.gpu_bytes as f64 / 1048576.
                ));
                lines.push(format!(
                    "Transfer  {:>5} KiB up   {:>5} KiB pending",
                    f.upload_bytes / 1024,
                    f.retiring_bytes / 1024
                ));
                let passes: Vec<_> = f
                    .passes
                    .iter()
                    .map(|(key, value)| format!("{key} {value:.3}"))
                    .collect();
                for group in passes.chunks(2) {
                    lines.push(group.join("    "));
                }
                lines.push(format!(
                    "Sample {}    Tick {}    Missing {}",
                    f.frame, f.tick, f.missing
                ));
            } else {
                lines.push("Waiting for GPU timestamps".into());
            }
        }
        let context = self.context.clone();
        let mut out = context.run_ui(raw, |ui| {
            let painter = ui.painter();
            if !self.details {
                return self.graph(painter, frame, mode);
            }
            let accent = Color32::from_rgb(103, 230, 199);
            let muted = Color32::from_rgb(163, 184, 199);
            let bottom = 110. + lines.len() as f32 * 18.;
            painter.rect_filled(
                Rect::from_min_max(pos2(14., 14.), pos2(428., bottom)),
                8.,
                Color32::from_rgba_unmultiplied(10, 19, 29, 232),
            );
            painter.rect_filled(
                Rect::from_min_size(pos2(26., 27.), vec2(3., 15.)),
                1.,
                accent,
            );
            let text = |x, y, body: String, color| {
                painter.text(
                    pos2(x, y),
                    Align2::LEFT_TOP,
                    body,
                    FontId::monospace(14.),
                    color,
                );
            };
            text(
                39.,
                26.,
                format!("VECTIS   /   {mode}   /   {:?}", c.channel),
                accent,
            );
            for (i, line) in lines.iter().enumerate() {
                text(
                    26.,
                    54. + 18. * i as f32,
                    line.to_owned(),
                    if i < 2 { Color32::WHITE } else { muted },
                );
            }
            text(
                26.,
                bottom - 40.,
                "G graph   1-7 channel   P pause   R rec   L play".into(),
                accent,
            );
            text(
                26.,
                bottom - 22.,
                "Drag to look   WASD + QE   H HUD   Esc exit".into(),
                muted,
            );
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
    hud.layout(&c, 1).unwrap();
    assert!(!hud.mesh.verts.is_empty() && !hud.mesh.image.is_empty() && hud.mesh.dirty);
    c.hud = false;
    hud.layout(&c, 2).unwrap();
    assert!(hud.mesh.verts.is_empty());
}
