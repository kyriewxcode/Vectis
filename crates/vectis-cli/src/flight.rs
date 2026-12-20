//! Shared viewport and benchmark working set. LoadedChunk keeps decoded assets
//! alive until eviction. GPU textures have independent descriptor/fence lifetimes.
use anyhow::{anyhow, ensure, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{Duration, Instant};
use vectis_math::{ChunkCoord, DVec3};
use vectis_protocol::{LocalLightSpec, RunMode, StreamConfig};
use vectis_render::scene::Sources;
use vectis_rhi_dx12::city::{Renderer, View};
use vectis_streaming::{io::AssetSource, scheduler::Scheduler};
use vectis_world::WorldManifest;

const WAIT: Duration = Duration::from_secs(20);

#[derive(Clone, Copy, Default, Debug)]
pub struct Step {
    pub missing: usize,
    pub wait: Duration,
    pub chunks: usize,
    pub cpu_bytes: u64,
    pub uploads: u64,
    pub camera: [i32; 2],
}
pub struct Flight {
    pub renderer: Renderer,
    scheduler: Scheduler,
    whole: bool,
    size: f64,
    world: Vec<ChunkCoord>,
    last: Option<(ChunkCoord, ChunkCoord)>,
    used: BTreeMap<ChunkCoord, u64>,
    pub events: Vec<serde_json::Value>,
    pub cpu_budget: u64,
    pub gpu_budget: u64,
    pub lights: Vec<LocalLightSpec>,
    pub sun_angular_radius_deg: Option<f64>,
    pub current: Step,
    pub tick: u64,
    pub stream_timeout: Duration,
}

impl Flight {
    fn scheduler(
        source: AssetSource,
        dir: &Path,
        w: &WorldManifest,
        whole: bool,
        cpu: u64,
        gpu: u64,
    ) -> Result<Scheduler> {
        let config = StreamConfig {
            mode: RunMode::Bench,
            seed: 42,
            track: vec![],
            radius: if whole { 8 } else { 1 },
            max_chunks: if whole { w.chunks.len().max(1) } else { 16 },
            cpu_budget: cpu,
            gpu_budget: gpu,
            timeout_ms: 20000,
        };
        Scheduler::with_asset_source(dir, w, &config, 4, source).map_err(anyhow::Error::msg)
    }
    pub fn new(
        renderer: Renderer,
        dir: &Path,
        w: &WorldManifest,
        whole: bool,
        cpu: u64,
        gpu: u64,
    ) -> Result<Self> {
        let scheduler =
            Self::scheduler(renderer.streaming_asset_source(), dir, w, whole, cpu, gpu)?;
        Ok(Self::from_scheduler(
            renderer, scheduler, w, whole, cpu, gpu,
        ))
    }

    /// Decode only the entity records for a packed startup while DX12 opens.
    /// The regular transition still decides which cells to publish.
    pub fn viewport(
        dir: &Path,
        w: &WorldManifest,
        cpu: u64,
        gpu: u64,
        eye: DVec3,
        open: impl FnOnce() -> Result<Renderer>,
    ) -> Result<Self> {
        if !std::env::var_os("VECTIS_CITY_CACHE").is_some_and(|p| !p.is_empty() && p != "0") {
            return Self::new(open()?, dir, w, false, cpu, gpu);
        }
        let (renderer, pending) = std::thread::scope(|scope| -> Result<_> {
            let records = scope.spawn(|| -> Result<_> {
                let mut s = Self::scheduler(AssetSource::RenderPack, dir, w, false, cpu, gpu)?;
                let center = ChunkCoord::from_world_pos(eye, w.chunk_size);
                for &c in &w.chunks {
                    if center.x.abs_diff(c.x) <= 1 && center.z.abs_diff(c.z) <= 1 {
                        s.request(c, 1).map_err(anyhow::Error::msg)?;
                    }
                }
                Ok(s)
            });
            let renderer = open()?;
            Ok((
                renderer,
                records
                    .join()
                    .map_err(|_| anyhow!("initial streaming worker panicked"))?,
            ))
        })?;
        if renderer.streaming_asset_source() != AssetSource::RenderPack {
            drop(pending);
            return Self::new(renderer, dir, w, false, cpu, gpu);
        }
        Ok(Self::from_scheduler(renderer, pending?, w, false, cpu, gpu))
    }
    fn from_scheduler(
        renderer: Renderer,
        scheduler: Scheduler,
        w: &WorldManifest,
        whole: bool,
        cpu: u64,
        gpu: u64,
    ) -> Self {
        Self {
            renderer,
            scheduler,
            whole,
            size: w.chunk_size,
            world: w.chunks.clone(),
            last: None,
            used: BTreeMap::new(),
            events: Vec::new(),
            cpu_budget: cpu,
            gpu_budget: gpu,
            lights: w.lights.clone(),
            sun_angular_radius_deg: w.sun_angular_radius_deg,
            current: Step::default(),
            tick: 0,
            stream_timeout: WAIT,
        }
    }
    /// Populate world-authored V0.5 local lights and default solar angular half-radius on `view`.
    pub fn apply_world_lighting(&self, view: &mut View, use_world_sun_radius: bool) {
        view.local_lights = self.lights.clone();
        if use_world_sun_radius {
            if let Some(deg) = self.sun_angular_radius_deg {
                view.sun_angular_radius_deg = deg as f32;
            }
        }
    }
    pub fn cpu_peak(&self) -> u64 {
        self.scheduler.cpu_peak
    }
    pub fn cpu_final(&self) -> u64 {
        self.scheduler.usage().cpu_bytes
    }
    fn nearby(&self, c: ChunkCoord) -> Vec<ChunkCoord> {
        self.world
            .iter()
            .copied()
            .filter(|other| c.x.abs_diff(other.x) <= 1 && c.z.abs_diff(other.z) <= 1)
            .collect()
    }

    /// Preload the predicted 3x3 neighbourhood up to the hard cap. Keep a small
    /// history until a new reservation needs that memory. Never discard a required cell.
    fn transition(&mut self, center: ChunkCoord, future: ChunkCoord) -> Result<(usize, Duration)> {
        let required = if self.whole {
            self.world.clone()
        } else {
            self.nearby(center)
        };
        let mut want = required.clone();
        if !self.whole {
            for c in self.nearby(future) {
                if want.len() < 16 && !want.contains(&c) {
                    want.push(c);
                }
            }
        }
        let keep: BTreeSet<_> = want.iter().copied().collect();
        let s = &mut self.scheduler;
        let mut wait = Duration::ZERO;
        let obsolete: Vec<_> = s
            .pending()
            .into_iter()
            .filter(|c| !keep.contains(c))
            .collect();
        if !obsolete.is_empty() {
            let start = Instant::now();
            s.discard(&obsolete, self.stream_timeout)
                .map_err(anyhow::Error::msg)?;
            wait += start.elapsed();
        }
        let mut changed = false;
        for &c in &want {
            let immediate = required.contains(&c);
            if immediate {
                self.used.insert(c, self.tick);
            }
            while let Err(error) = s.request(c, i32::from(immediate)) {
                let victim = s
                    .visible()
                    .keys()
                    .copied()
                    .filter(|k| !keep.contains(k))
                    .min_by_key(|k| (self.used.get(k).copied().unwrap_or(0), *k));
                if let Some(k) = victim {
                    s.evict(k).map_err(anyhow::Error::msg)?;
                    changed = true;
                } else if !immediate {
                    break;
                } else {
                    return Err(anyhow!("cannot fit required cell {c}: {error}"));
                }
            }
        }
        s.poll().map_err(anyhow::Error::msg)?;
        let ready = s.ready();
        let mut missing: Vec<_> = required
            .iter()
            .copied()
            .filter(|c| !s.visible().contains_key(c))
            .collect();
        missing.sort();
        let delayed: Vec<_> = missing
            .iter()
            .copied()
            .filter(|c| !ready.contains(c))
            .collect();
        if !delayed.is_empty() {
            let start = Instant::now();
            s.wait_for(&delayed, self.stream_timeout)
                .map_err(anyhow::Error::msg)?;
            wait += start.elapsed();
        }
        if !missing.is_empty() {
            s.commit(&missing).map_err(anyhow::Error::msg)?;
            changed = true;
        }
        ensure!(
            self.whole || s.visible().len() + s.pending().len() <= 16,
            "resident limit exceeded"
        );
        if changed {
            if self.last.is_none() && std::env::var_os("VECTIS_STARTUP_LOG").is_some() {
                eprintln!("  {} cells ready ({:.2}s waiting for disk/decode, {:.1} MiB CPU). Uploading geometry and textures",
                    s.visible().len(), wait.as_secs_f64(), s.usage().cpu_bytes as f64 / 1048576.);
            }
            let rotations = s.entity_rotations();
            if rotations.is_empty() {
                self.renderer.update_streaming(s.visible())?;
            } else {
                self.renderer
                    .update_streaming_with_rotations(s.visible(), &rotations)?;
            }
        }
        Ok((delayed.len(), wait))
    }

    pub fn step(&mut self, tick: u64, pos: DVec3, predict: DVec3) -> Result<Step> {
        self.tick = tick;
        self.scheduler.begin_tick(tick);
        let center = ChunkCoord::from_world_pos(pos, self.size);
        let future = ChunkCoord::from_world_pos(predict, self.size);
        let before = self.renderer.memory();
        self.renderer.collect();
        let (missing, wait) =
            if self.last.is_none() || (!self.whole && self.last != Some((center, future))) {
                let result = self.transition(center, future)?;
                self.last = Some((center, future));
                result
            } else {
                (0, Duration::ZERO)
            };
        // Reservations include unfinished prefetches; poll even without a tile change.
        self.scheduler.poll().map_err(anyhow::Error::msg)?;
        let usage = self.scheduler.usage();
        let m = self.renderer.memory();
        ensure!(
            usage.cpu_bytes <= self.cpu_budget && m.bytes <= self.gpu_budget,
            "streaming budget exceeded"
        );
        self.current = Step {
            missing,
            wait,
            chunks: usage.resident_chunks,
            cpu_bytes: usage.cpu_bytes,
            uploads: m.upload_bytes - before.upload_bytes,
            camera: [center.x, center.z],
        };
        Ok(self.current)
    }

    pub fn record(&mut self) -> Result<()> {
        let mut commits = Vec::new();
        for mut e in self.scheduler.events.drain(..) {
            match e.op {
                "commit" => commits.push(e),
                "release" => {
                    e.op = "cpu_release";
                    self.events.push(serde_json::to_value(e)?);
                }
                _ => self.events.push(serde_json::to_value(e)?),
            }
        }
        for event in self.renderer.transfers() {
            let mut value = serde_json::to_value(&event)?;
            value["asset"] = serde_json::json!(event.hash);
            value["tick"] = serde_json::json!(self.tick);
            value["chunk"] = serde_json::json!([event.chunk.x, event.chunk.z]);
            self.events.push(value);
        }
        // A GPU commit is visible to the subsequent draw only after upload
        // commands have been enqueued on the direct queue.
        for e in commits {
            self.events.push(serde_json::to_value(e)?);
        }
        Ok(())
    }
    pub fn shutdown(&mut self) -> Result<()> {
        self.renderer.drain()?;
        let s = &mut self.scheduler;
        s.discard(&s.pending(), self.stream_timeout)
            .map_err(anyhow::Error::msg)?;
        for k in s.visible().keys().copied().collect::<Vec<_>>() {
            s.evict(k).map_err(anyhow::Error::msg)?;
        }
        self.renderer.update(&[], &[], &Sources::default())?;
        self.renderer.collect();
        self.record()?;
        let m = self.renderer.memory();
        ensure!(
            self.cpu_final() == 0
                && m.pending == 0
                && m.uploading == 0
                && self.renderer.mesh_bytes() == 0
                && self.renderer.dxr_bytes() == 0,
            "retirement incomplete"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::TEST_DEVICE as GPU;
    use vectis_math::Camera;
    use vectis_protocol::AdapterSelection;
    use vectis_render::scene::Library;
    use vectis_rhi_dx12::city::View;
    fn small(tag: &str, cpu: u64, gpu: u64) -> Result<(tempfile::TempDir, Flight)> {
        let workspace = tempfile::tempdir()?;
        let dir = workspace.path().join(tag);
        vectis_city::generate(&dir, 256).map_err(anyhow::Error::msg)?;
        let cache = dir.join("cache");
        let world = crate::gpu::bake(&dir.join("world.vworld"), &cache)?;
        let r = Renderer::new(
            Library::open(&cache, &world)?,
            &AdapterSelection::Warp,
            true,
            false,
            gpu,
        )?;
        Ok((workspace, Flight::new(r, &cache, &world, false, cpu, gpu)?))
    }
    #[test]
    fn m4_low_evict_reload() {
        let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let (_workspace, mut f) = small("cycle", 500000, 8 << 20).unwrap();
        for i in 0..=64 {
            let position = |k| {
                let [x, y, z] = vectis_city::low_camera(k, 65);
                DVec3::new(x, y, z)
            };
            let p = position(i + 1);
            let step = f.step(i + 1, p, position(i + 2)).unwrap();
            assert!(step.chunks <= 16 && step.cpu_bytes <= 500000);
            let mut v = View::new(
                97,
                73,
                Camera::look_at(p, p + DVec3::new(12., -2., 12.), 58., 97. / 73.),
            );
            v.capture = false;
            f.renderer.submit(i, &v).unwrap();
            f.record().unwrap();
            let _ = f.renderer.take_ready().unwrap();
        }
        f.shutdown().unwrap();
        let t = &f.events;
        let hash = crate::bench::check_cycle(t).unwrap();
        let matching = |op: &str| {
            t.iter()
                .filter(|e| e["asset"] == hash && e["op"] == op)
                .count()
        };
        assert!(matching("read") >= 3 && matching("upload") >= 3 && matching("release") >= 3);
        assert_eq!(f.cpu_final(), 0);
        assert_eq!(f.renderer.memory().pending, 0);
        assert!(f.renderer.messages().is_empty());
    }
    #[test]
    fn m4_low_pressure() {
        let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let (_workspace, mut f) = small("cpu", 16, 8 << 20).unwrap();
        let p = DVec3::new(128., 24., 128.);
        assert!(f
            .step(1, p, p)
            .unwrap_err()
            .to_string()
            .contains("required cell"));
        drop(f);
        let error = small("gpu", 500000, 16).err().unwrap();
        assert!(error.to_string().contains("budget"));
    }
}
