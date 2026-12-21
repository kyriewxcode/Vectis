//! Unified interactive & automated DX12 open-world streaming viewport.
//!
//! Runs every cooked `vectis-open-world` directory (UE5 Big City 18 km × 23 km,
//! GTA6 250-tile 23 km × 20 km, or any custom world) through one fixed-budget
//! streaming pipeline with zero mode splits.
#[cfg(windows)]
#[path = "../src/hud.rs"]
mod hud;
#[cfg(windows)]
#[path = "open_world/flythrough.rs"]
mod flythrough;
#[cfg(windows)]
#[path = "open_world/format.rs"]
mod format;
#[cfg(windows)]
#[path = "open_world/scheduler.rs"]
mod scheduler;

#[cfg(not(windows))]
fn main() {
    eprintln!("The open-world streaming viewer requires Windows and DirectX 12.");
}

#[cfg(windows)]
fn main() -> anyhow::Result<()> {
    app::run()
}

#[cfg(windows)]
mod app {
    use super::flythrough::{
        FlythroughPath, FlythroughReport, KeyframeRecord, SlowFrameRecord, StreamingSummary,
        TimingSummary, VgSummary, VramLeakReport, VramSnapshot, VsmSummary,
    };
    use super::format::{
        load_world_assets, slugify, DecodedCell, DecodedMesh, DecodedVtTail, Landmark,
        WorldManifest,
    };
    use super::hud::{Panel, WorldStreamHud};
    use super::scheduler::{
        MountBudget, PoolUsage, SchedulerConfig, StreamingBackend, WorldScheduler,
        DEFAULT_MULTI_PACK_RADII_M, DEFAULT_SHARED_POOL_RADII_M,
    };
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use std::collections::{BTreeMap, HashSet};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use vectis_math::{Camera, DVec3};
    use vectis_render::{
        controls::{Controls, Pose},
        metrics::Frame,
    };
    use vectis_rhi_dx12::city::{
        surface::Surface, DisplayMode, FrameResult, Renderer, StreamingCellInstance,
        StreamingCellMeshRef, StreamingCellPayload, StreamingMeshPayload, StreamingVtTailPayload,
        StreamingWorldConfig, StreamingWorldStats, View, DEFAULT_INDEX_POOL_BYTES,
        DEFAULT_MAX_STREAMING_BINDINGS, DEFAULT_MAX_STREAMING_CELLS,
        DEFAULT_MAX_STREAMING_INSTANCES, DEFAULT_MAX_STREAMING_MATERIALS,
        DEFAULT_VERTEX_POOL_BYTES, MAX_INDEX_POOL_BYTES, MAX_VERTEX_POOL_BYTES,
    };
    use windows::Win32::Foundation::HWND;
    use winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
        event_loop::{ActiveEventLoop, EventLoop},
        keyboard::{KeyCode, PhysicalKey},
        raw_window_handle::{HasWindowHandle, RawWindowHandle},
        window::{Window, WindowId},
    };

    const MIN_FLIGHT_SPEED_MPS: f64 = 2.0;
    const MAX_FLIGHT_SPEED_MPS: f64 = 400.0;
    const DEFAULT_FLIGHT_SPEED_MPS: f64 = 24.0;
    const SHIFT_BOOST_MULT: f64 = 5.0;
    const CTRL_SLOW_MULT: f64 = 0.2;
    const LARGE_WORLD_VB_THRESHOLD_BYTES: u64 = 4u64 << 30;
    const LARGE_WORLD_VB_POOL_MIB: u32 = 3840;
    const LARGE_WORLD_IB_POOL_MIB: u32 = 1920;
    const LARGE_WORLD_BUDGET_MIB: u32 = 12288;
    const MAX_DX12_VB_POOL_MIB: i64 = (MAX_VERTEX_POOL_BYTES >> 20) as i64;
    const MAX_DX12_IB_POOL_MIB: i64 = (MAX_INDEX_POOL_BYTES >> 20) as i64;
    const EAGER_VT_TAIL_PRELOAD_LIMIT: u32 = 16_384;

    const MODES: [DisplayMode; 10] = [
        DisplayMode::Rgb,
        DisplayMode::EntityId,
        DisplayMode::Albedo,
        DisplayMode::Normal,
        DisplayMode::Depth,
        DisplayMode::Bounds,
        DisplayMode::Overdraw,
        DisplayMode::Meshlets,
        DisplayMode::Lod,
        DisplayMode::TexelDensity,
    ];

    fn supported_mode(index: usize, mesh: bool) -> Option<DisplayMode> {
        MODES
            .get(index)
            .copied()
            .filter(|mode| mesh || !matches!(mode, DisplayMode::Meshlets | DisplayMode::Lod))
    }

    fn parse_vec3(s: &str) -> Result<[f64; 3]> {
        let parts: Vec<&str> = s.split(',').map(str::trim).collect();
        ensure!(
            parts.len() == 3,
            "expected 'X,Y,Z' three comma-separated numbers, got '{s}'"
        );
        let x: f64 = parts[0].parse().with_context(|| format!("invalid X in '{s}'"))?;
        let y: f64 = parts[1].parse().with_context(|| format!("invalid Y in '{s}'"))?;
        let z: f64 = parts[2].parse().with_context(|| format!("invalid Z in '{s}'"))?;
        ensure!(
            x.is_finite() && y.is_finite() && z.is_finite(),
            "non-finite coordinates in '{s}'"
        );
        Ok([x, y, z])
    }

    fn resolve_radii(
        manifest: &WorldManifest,
        fits_pool: bool,
        macro_arg: Option<f64>,
        mid_arg: Option<f64>,
        near_arg: Option<f64>,
    ) -> [f64; 3] {
        let defaults = manifest.recommended_radii.unwrap_or(if fits_pool {
            DEFAULT_SHARED_POOL_RADII_M
        } else {
            DEFAULT_MULTI_PACK_RADII_M
        });
        [
            macro_arg.unwrap_or(defaults[0]),
            mid_arg.unwrap_or(defaults[1]),
            near_arg.unwrap_or(defaults[2]),
        ]
    }

    #[derive(Parser, Debug)]
    #[command(
        name = "open_world",
        about = "Vectis Unified Open-World Streaming Viewport"
    )]
    struct Args {
        /// Cooked open-world directory containing world.json (e.g. out/big_city_world).
        #[arg(value_name = "DIR", required_unless_present = "world")]
        dir: Option<PathBuf>,
        /// Alternative flag form for the cooked open-world directory (overrides positional DIR if both are given).
        #[arg(long, value_name = "DIR")]
        world: Option<PathBuf>,
        /// Starting landmark (1-8 from world.json). Also selects single landmark for --capture.
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=8))]
        preset: Option<u8>,
        /// Override starting camera position (world XYZ meters, e.g. 0,10,0).
        #[arg(long, allow_hyphen_values = true)]
        eye: Option<String>,
        /// Override starting camera look target (world XYZ meters, e.g. 50,10,0).
        #[arg(long, allow_hyphen_values = true)]
        target: Option<String>,
        /// Override vertical field of view in degrees.
        #[arg(long)]
        fov: Option<f32>,
        /// Tier 0 macro load radius in meters (default: world.json recommended_radii, else 16000 / 2200).
        #[arg(long)]
        macro_radius: Option<f64>,
        /// Tier 1 mid load radius in meters (default: world.json recommended_radii, else 1400 / 900).
        #[arg(long)]
        mid_radius: Option<f64>,
        /// Tier 2 near load radius in meters (default: world.json recommended_radii, else 280 / 320).
        #[arg(long)]
        near_radius: Option<f64>,
        /// Viewport width in pixels (default 1600 interactive, 1920 for --capture/--flythrough).
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=8192))]
        width: Option<u32>,
        /// Viewport height in pixels (default 900 interactive, 1080 for --capture/--flythrough).
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=8192))]
        height: Option<u32>,
        /// Total GPU scene budget in MiB (default: 11264, or 12288 for >4 GiB multi-pack worlds).
        #[arg(long, value_parser = clap::value_parser!(u32).range(256..=65536))]
        budget_mib: Option<u32>,
        /// Virtual Geometry 64 KiB refinement page pool budget in MiB (when cluster_lod/ is present).
        #[arg(long, default_value_t = 1024, value_parser = clap::value_parser!(u32).range(1..=8192))]
        mesh_budget_mib: u32,
        /// Maximum active instances in the fixed GPU streaming arena.
        #[arg(long, default_value_t = DEFAULT_MAX_STREAMING_INSTANCES)]
        max_instances: u32,
        /// Maximum resident cells in the dynamic GPU chunk table.
        #[arg(long, default_value_t = DEFAULT_MAX_STREAMING_CELLS)]
        max_cells: u32,
        /// Vertex pool budget in MiB (default 3072, or 3840 for >4 GiB worlds; max 3968 MiB).
        #[arg(long, value_parser = clap::value_parser!(u32).range(16..=MAX_DX12_VB_POOL_MIB))]
        vb_pool_mib: Option<u32>,
        /// Index pool budget in MiB (default ~1228, or 1920 for >4 GiB worlds; max 2048 MiB).
        #[arg(long, value_parser = clap::value_parser!(u32).range(16..=MAX_DX12_IB_POOL_MIB))]
        ib_pool_mib: Option<u32>,
        /// Max active materials in the dynamic GPU material pool.
        #[arg(long, default_value_t = DEFAULT_MAX_STREAMING_MATERIALS)]
        max_materials: u32,
        /// Max active primitive material bindings in the dynamic GPU binding pool.
        #[arg(long, default_value_t = DEFAULT_MAX_STREAMING_BINDINGS)]
        max_bindings: u32,
        /// Screen-space cluster LOD error in pixels (0 locks leaves).
        #[arg(long, default_value_t = 2.0)]
        lod_error: f32,
        /// Enable DX12 debug layer.
        #[arg(long)]
        debug: bool,
        /// Start with HUD hidden (press H to toggle).
        #[arg(long, conflicts_with = "show_hud")]
        no_hud: bool,
        /// Keep the live streaming HUD visible even during --capture or --flythrough screenshots.
        #[arg(long)]
        show_hud: bool,
        /// Initial display channel matching F1-F10.
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=10), default_value_t = 1)]
        debug_view: u8,
        /// Force indexed draws (skip optional cluster_lod / Mesh Shaders).
        #[arg(long)]
        indexed: bool,
        /// Keep full cluster-lod.bin resident instead of 64 KiB VG page streaming.
        #[arg(long, conflicts_with = "indexed")]
        resident_lod: bool,
        /// Hidden-window smoke test warming spawn & landmarks, printing startup + steady-state JSON.
        #[arg(long, conflicts_with_all = ["capture", "flythrough"])]
        smoke: bool,
        /// Extra uncapped steady-state frames to measure per landmark in --smoke mode.
        #[arg(long, requires = "smoke", value_parser = clap::value_parser!(u32).range(1..=3600))]
        profile_frames: Option<u32>,
        /// Export PNG screenshots + JSON telemetry for all landmarks (or single --preset N).
        #[arg(long, conflicts_with_all = ["smoke", "flythrough"])]
        capture: Option<PathBuf>,
        /// Run automated multi-kilometer streaming flythrough, saving keyframes + flythrough.json.
        #[arg(long, conflicts_with_all = ["smoke", "capture"])]
        flythrough: Option<PathBuf>,
        /// Total frames for --flythrough benchmark.
        #[arg(long, default_value_t = 720, value_parser = clap::value_parser!(u32).range(60..=3600))]
        flythrough_frames: u32,
    }

    impl Args {
        fn world_dir(&self) -> &Path {
            self.world
                .as_deref()
                .or(self.dir.as_deref())
                .expect("clap enforces either DIR or --world")
        }
    }

    struct RendererBackend<'a> {
        renderer: &'a mut Renderer,
    }

    impl StreamingBackend for RendererBackend<'_> {
        fn is_mesh_resident(&self, mesh_id: u32) -> bool {
            self.renderer.is_streaming_mesh_resident(mesh_id)
        }

        fn is_vt_tail_resident(&self, tex_id: u32) -> bool {
            self.renderer.is_vt_tail_resident(tex_id)
        }

        fn preupload_meshes(
            &mut self,
            meshes: Vec<DecodedMesh>,
            vt_tails: Vec<DecodedVtTail>,
        ) -> Result<usize> {
            let meshes = meshes
                .into_iter()
                .map(|m| StreamingMeshPayload {
                    mesh_id: m.mesh_id,
                    vertices: m.vertices,
                    indices: m.indices,
                })
                .collect();
            let vt_tails = vt_tails
                .into_iter()
                .map(|t| StreamingVtTailPayload {
                    tex_id: t.tex_id,
                    tail_bytes: t.tail_bytes,
                })
                .collect();
            self.renderer.preupload_streaming_meshes(meshes, vt_tails)
        }

        fn mount_cell(&mut self, cell: DecodedCell) -> Result<bool> {
            let instances = cell
                .instances
                .into_iter()
                .map(|i| StreamingCellInstance {
                    mesh_id: i.mesh_id,
                    short_id: i.short_id,
                    position: i.position,
                    scale: i.scale,
                    rotation: i.rotation,
                    center: i.center,
                    extent: i.extent,
                })
                .collect();
            let mesh_refs = cell
                .mesh_refs
                .into_iter()
                .map(|m| StreamingCellMeshRef {
                    mesh_id: m.mesh_id,
                    max_scale: m.max_scale,
                    max_extent: m.max_extent,
                    instance_count: m.instance_count,
                })
                .collect();
            let meshes = cell
                .meshes
                .into_iter()
                .map(|m| StreamingMeshPayload {
                    mesh_id: m.mesh_id,
                    vertices: m.vertices,
                    indices: m.indices,
                })
                .collect();
            let vt_tails = cell
                .vt_tails
                .into_iter()
                .map(|t| StreamingVtTailPayload {
                    tex_id: t.tex_id,
                    tail_bytes: t.tail_bytes,
                })
                .collect();
            self.renderer.mount_streaming_cell(StreamingCellPayload {
                cell_id: cell.cell_id,
                tier: cell.tier,
                cx: cell.cx,
                cz: cell.cz,
                origin: cell.origin,
                bounds_min: cell.bounds_min,
                bounds_max: cell.bounds_max,
                instances,
                mesh_refs,
                meshes,
                vt_tails,
            })
        }

        fn unmount_cell(&mut self, cell_id: u32) -> Result<bool> {
            self.renderer.unmount_streaming_cell(cell_id)
        }

        fn flush_updates(&mut self) -> Result<()> {
            self.renderer.flush_streaming_world_updates()
        }

        fn pool_usage(&self) -> PoolUsage {
            let s = self.renderer.streaming_world_stats();
            PoolUsage {
                resident_cells: s.resident_cells,
                active_instances: s.active_instances,
                active_vertices: s.active_vertices,
                max_vertices: s.max_vertices,
                active_indices: s.active_indices,
                max_indices: s.max_indices,
                cached_unreferenced_meshes: s.cached_unreferenced_meshes,
            }
        }
    }

    fn resolve_lod_path(dir: &Path, args: &Args, fits_pool: bool) -> Result<Option<PathBuf>> {
        if args.indexed || !fits_pool {
            return Ok(None);
        }
        if args.resident_lod {
            for rel in ["cluster_lod/cluster-lod.bin", "cluster-lod.bin"] {
                let p = dir.join(rel);
                if p.exists() {
                    return Ok(Some(p));
                }
            }
            anyhow::bail!(
                "--resident-lod requested but cluster-lod.bin not found in {}",
                dir.display()
            );
        }
        for rel in [
            "cluster_lod/cluster-lod.vg-bin",
            "cluster-lod.vg-bin",
            "cluster_lod/cluster-lod.bin",
            "cluster-lod.bin",
        ] {
            let p = dir.join(rel);
            if p.exists() {
                return Ok(Some(p));
            }
        }
        Ok(None)
    }

    fn resolve_initial_pose(
        args: &Args,
        manifest: &WorldManifest,
        landmarks: &[Landmark],
    ) -> Result<(Pose, f32)> {
        let base_lm = if let Some(p) = args.preset {
            let idx = usize::from(p - 1);
            landmarks.get(idx).with_context(|| {
                format!(
                    "--preset {p} out of range (world has {} landmarks)",
                    landmarks.len()
                )
            })?
        } else {
            &manifest.default_spawn
        };
        let (mut pose, mut fov) = base_lm.to_pose()?;
        let custom_eye = args.eye.as_deref().map(parse_vec3).transpose()?;
        let custom_target = args.target.as_deref().map(parse_vec3).transpose()?;
        if let Some(eye) = custom_eye {
            pose.position = DVec3::new(eye[0], eye[1], eye[2]);
        }
        if let Some(target) = custom_target {
            let t = DVec3::new(target[0], target[1], target[2]);
            let d = (t - pose.position)
                .try_normalize()
                .context("--eye and --target must not coincide")?;
            pose.yaw = d.x.atan2(d.z);
            pose.pitch = d.y.clamp(-1.0, 1.0).asin().clamp(-1.55, 1.55);
        }
        if let Some(f) = args.fov {
            ensure!(
                f.is_finite() && (15.0..=140.0).contains(&f),
                "--fov must be finite and in [15, 140]"
            );
            fov = f;
        }
        Ok((pose, fov))
    }

    const INTERACTIVE_VSM_PAGE_BUDGET: u32 = 20;

    fn camera_view(
        pose: Pose,
        fov: f32,
        [w, h]: [u32; 2],
        lod_error: Option<f32>,
        mesh_budget: u64,
        virtual_geometry: bool,
        vsm_page_budget: Option<u32>,
    ) -> View {
        let cam = Camera::look_at(
            pose.position,
            pose.position + pose.direction(),
            fov,
            w as f32 / h as f32,
        );
        let mut v = View::new(w, h, cam);
        v.physical_sky = true;
        v.fxaa = true;
        v.exposure = 0.92;
        v.shadows = true;
        v.virtual_shadows = !matches!(
            std::env::var("VECTIS_VSM").as_deref(),
            Ok("0" | "off" | "false")
        );
        v.vsm_page_budget = vsm_page_budget;
        v.hi_z = true;
        v.mesh_shaders = lod_error.is_some();
        v.virtual_geometry = virtual_geometry && v.mesh_shaders;
        v.cluster_lod_error = lod_error.unwrap_or_default();
        v.mesh_budget = mesh_budget;
        v
    }

    #[derive(Clone, Debug)]
    enum RunMode {
        Interactive,
        Smoke {
            profile_frames: u32,
            selected: Option<usize>,
        },
        Capture {
            dir: PathBuf,
            selected: Option<usize>,
            custom_pose: bool,
        },
        Flythrough {
            dir: PathBuf,
            frames: u32,
        },
    }

    #[derive(Default)]
    struct FlythroughAcc {
        gpu_ms: Vec<f64>,
        frame_ms_clean: Vec<f64>,
        frame_ms_all: Vec<f64>,
        frame_records: BTreeMap<u64, SlowFrameRecord>,
        vg_peak_bytes: u64,
        vg_peak_missing: u32,
        vg_uploads: u64,
        vg_evictions: u64,
        vsm_updates: u64,
        vsm_peak_resident: u32,
        vsm_last_resident: u32,
        peak_instances: u32,
        peak_cells: u32,
        peak_meshes: u32,
        peak_vertices: u32,
        peak_indices: u32,
        peak_materials: u32,
        peak_vt_tails: u32,
    }

    pub(super) fn run() -> Result<()> {
        let startup = Instant::now();
        let args = Args::parse();
        ensure!(
            args.lod_error.is_finite() && (0.0..=128.0).contains(&args.lod_error),
            "--lod-error must be finite and in [0, 128]"
        );
        ensure!(
            args.macro_radius.is_none_or(|r| r.is_finite() && r >= 0.0)
                && args.mid_radius.is_none_or(|r| r.is_finite() && r >= 0.0)
                && args.near_radius.is_none_or(|r| r.is_finite() && r >= 0.0),
            "streaming radii must be finite and non-negative"
        );
        if let Some(dir) = args.capture.as_ref().or(args.flythrough.as_ref()) {
            ensure!(
                !dir.exists() || dir.read_dir()?.next().is_none(),
                "choose a new or empty output directory: {}",
                dir.display()
            );
        }

        let world_dir = args.world_dir().to_path_buf();
        let t_manifest = Instant::now();
        let manifest = WorldManifest::load(&world_dir)?;
        let assets = Arc::new(load_world_assets(&world_dir, &manifest)?);
        let manifest_ms = t_manifest.elapsed().as_secs_f64() * 1000.0;
        let landmarks = manifest.effective_landmarks();
        let (pose, fov) = resolve_initial_pose(&args, &manifest, &landmarks)?;

        let large_world = manifest.total_vb_bytes() > LARGE_WORLD_VB_THRESHOLD_BYTES;
        let vb_pool_bytes = args.vb_pool_mib.map_or(
            if large_world {
                u64::from(LARGE_WORLD_VB_POOL_MIB) << 20
            } else {
                DEFAULT_VERTEX_POOL_BYTES
            },
            |m| u64::from(m) << 20,
        );
        let ib_pool_bytes = args.ib_pool_mib.map_or(
            if large_world {
                u64::from(LARGE_WORLD_IB_POOL_MIB) << 20
            } else {
                DEFAULT_INDEX_POOL_BYTES
            },
            |m| u64::from(m) << 20,
        );
        let budget_mib = args
            .budget_mib
            .unwrap_or(if large_world { LARGE_WORLD_BUDGET_MIB } else { 11264 });
        let fits_pool =
            manifest.total_vb_bytes() <= vb_pool_bytes && manifest.total_ib_bytes() <= ib_pool_bytes;
        let [macro_radius, mid_radius, near_radius] = resolve_radii(
            &manifest,
            fits_pool,
            args.macro_radius,
            args.mid_radius,
            args.near_radius,
        );

        let mut sched_cfg =
            SchedulerConfig::default().with_radii(macro_radius, mid_radius, near_radius);
        sched_cfg.max_active_instances = args.max_instances;
        sched_cfg.max_resident_cells = args.max_cells;

        let lod_path = resolve_lod_path(&world_dir, &args, fits_pool)?;

        let mut scheduler = WorldScheduler::new(world_dir.clone(), &manifest, assets, sched_cfg);
        if lod_path.is_none() {
            // Small worlds (<= 16,384 textures) eagerly preload VT tails inside open_streaming_world;
            // large worlds (> 16,384) prefetch missing spawn VT tails off-thread in parallel with DX12 init.
            if manifest.texture_count <= EAGER_VT_TAIL_PRELOAD_LIMIT {
                scheduler.sync_vt_tail_hints(|_| true);
            }
            scheduler.prefetch(pose.position, pose.direction());
        }

        eprintln!(
            "[open_world +{:.3}s] World loaded in {:.1}ms ({} cells, {} meshes, {} instances, {:.2} GiB VB, {} packs, radii [{:.0}, {:.0}, {:.0}]m, {} landmarks)",
            startup.elapsed().as_secs_f64(),
            manifest_ms,
            manifest.cells.len(),
            manifest.mesh_count,
            manifest.total_instances,
            manifest.total_vb_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            manifest.mesh_packs.len(),
            macro_radius,
            mid_radius,
            near_radius,
            landmarks.len(),
        );

        let budget = u64::from(budget_mib) << 20;
        let mesh_budget = u64::from(args.mesh_budget_mib) << 20;

        let rt_config = StreamingWorldConfig {
            budget_bytes: budget,
            max_active_instances: args.max_instances,
            max_resident_cells: args.max_cells,
            vertex_pool_bytes: vb_pool_bytes,
            index_pool_bytes: ib_pool_bytes,
            max_active_materials: args.max_materials,
            max_active_bindings: args.max_bindings,
            debug: args.debug,
        };

        let mut renderer = Renderer::open_streaming_world(&world_dir, rt_config, lod_path.as_deref())?;
        scheduler.sync_mesh_residency_hints(|id| renderer.is_streaming_mesh_resident(id));
        scheduler.sync_vt_tail_hints(|id| renderer.is_vt_tail_resident(id));
        if lod_path.is_some() {
            scheduler.prefetch(pose.position, pose.direction());
        }

        let run_mode = if let Some(dir) = args.capture.clone() {
            RunMode::Capture {
                dir,
                selected: args.preset.map(|n| usize::from(n - 1)),
                custom_pose: args.eye.is_some() || args.target.is_some(),
            }
        } else if let Some(dir) = args.flythrough.clone() {
            RunMode::Flythrough {
                dir,
                frames: args.flythrough_frames,
            }
        } else if args.smoke {
            RunMode::Smoke {
                profile_frames: args.profile_frames.unwrap_or(30),
                selected: args.preset.map(|n| usize::from(n - 1)),
            }
        } else {
            RunMode::Interactive
        };

        let headless = !matches!(run_mode, RunMode::Interactive);
        let default_1080 = matches!(
            run_mode,
            RunMode::Capture { .. } | RunMode::Flythrough { .. }
        );
        let width = args.width.unwrap_or(if default_1080 { 1920 } else { 1600 });
        let height = args.height.unwrap_or(if default_1080 { 1080 } else { 900 });

        let initial_view = camera_view(
            pose,
            fov,
            [width, height],
            lod_path.as_ref().map(|_| args.lod_error),
            mesh_budget,
            lod_path.is_some() && !args.resident_lod,
            None,
        );
        let path = renderer.render_path(&initial_view);
        eprintln!(
            "[open_world +{:.3}s] Render path {}",
            startup.elapsed().as_secs_f64(),
            serde_json::to_string(&path)?
        );

        let lod_error = path.mesh_shaders.then_some(args.lod_error);
        let display_mode = supported_mode(usize::from(args.debug_view - 1), path.mesh_shaders)
            .unwrap_or_else(|| {
                eprintln!(
                    "[open_world] F{} requires active Mesh Shaders. Showing RGB.",
                    args.debug_view
                );
                DisplayMode::Rgb
            });

        // Quick initial cell mount before opening swapchain so frame 1 already shows
        // the surrounding street and skyline (capped at 250 ms in interactive mode).
        {
            let warm_start = Instant::now();
            let mut backend = RendererBackend {
                renderer: &mut renderer,
            };
            let warm_budget = MountBudget {
                max_cells: 64,
                max_instances: u32::MAX,
                max_preupload_bytes: 256 << 20,
                max_vt_tails: 512,
            };
            while warm_start.elapsed() < Duration::from_millis(250) {
                let r = scheduler.tick(
                    pose.position,
                    pose.direction(),
                    DVec3::ZERO,
                    warm_budget,
                    &mut backend,
                )?;
                if !r.pending_work || scheduler.immediate_area_ready(pose.position, 400.0) {
                    break;
                }
                let _ = scheduler.wait_for_io(Duration::from_millis(5))?;
            }
        }

        let mut hud = Panel::default();
        hud.packed = true;
        hud.details = true;
        hud.gpu_budget = budget + if path.virtual_geometry { mesh_budget } else { 0 };
        hud.lod_error = lod_error;

        let mut controls = Controls::new("open_world".into(), [width, height]);
        controls.hud = if args.show_hud {
            true
        } else {
            !args.no_hud
                && !matches!(
                    run_mode,
                    RunMode::Capture { .. } | RunMode::Flythrough { .. }
                )
        };

        let mut viewer = Viewer {
            world_dir,
            manifest,
            landmarks,
            scheduler,
            run_mode,
            headless,
            startup,
            size: PhysicalSize::new(width, height),
            surface: None,
            window: None,
            renderer,
            keys: HashSet::new(),
            dragging: false,
            cursor: None,
            last_frame: Instant::now(),
            pose,
            fov,
            base_speed: DEFAULT_FLIGHT_SPEED_MPS,
            current_speed: DEFAULT_FLIGHT_SPEED_MPS,
            velocity: DVec3::ZERO,
            frames: 0,
            vt_idle: 0,
            mesh_budget,
            virtual_geometry: path.virtual_geometry,
            resume_error: if args.lod_error > 0.0 {
                args.lod_error
            } else {
                2.0
            },
            mode: display_mode,
            hud,
            controls,
            pending: BTreeMap::new(),
            fly_acc: None,
            smoke_gpu_samples: None,
            first_present_ms: None,
            error: None,
        };

        EventLoop::new()?.run_app(&mut viewer)?;
        if let Some(e) = viewer.error {
            return Err(e);
        }
        if let Some(surface) = viewer.surface.as_mut() {
            surface.drain()?;
        }
        viewer.renderer.drain()?;
        let messages = viewer.renderer.messages();
        ensure!(
            messages.is_empty(),
            "DX12 debug messages ({}): {:?}",
            messages.len(),
            messages.iter().take(4).collect::<Vec<_>>()
        );
        eprintln!("[open_world] Presented {} frames cleanly", viewer.frames);
        Ok(())
    }

    struct Viewer {
        world_dir: PathBuf,
        manifest: WorldManifest,
        landmarks: Vec<Landmark>,
        scheduler: WorldScheduler,
        run_mode: RunMode,
        headless: bool,
        startup: Instant,
        size: PhysicalSize<u32>,
        surface: Option<Surface>,
        window: Option<Window>,
        renderer: Renderer,
        keys: HashSet<KeyCode>,
        dragging: bool,
        cursor: Option<(f64, f64)>,
        last_frame: Instant,
        pose: Pose,
        fov: f32,
        base_speed: f64,
        current_speed: f64,
        velocity: DVec3,
        frames: u64,
        vt_idle: u8,
        mesh_budget: u64,
        virtual_geometry: bool,
        resume_error: f32,
        mode: DisplayMode,
        hud: Panel,
        controls: Controls,
        pending: BTreeMap<u64, Frame>,
        fly_acc: Option<FlythroughAcc>,
        smoke_gpu_samples: Option<Vec<f64>>,
        first_present_ms: Option<f64>,
        error: Option<anyhow::Error>,
    }

    impl Viewer {
        fn open(&mut self, el: &ActiveEventLoop) -> Result<()> {
            let title = if self.hud.lod_error.is_some() {
                "Vectis | Open World | 1-8 landmarks | Wheel speed | F1-F10 channels | [ ] 0 LOD | G graph | H HUD"
            } else {
                "Vectis | Open World | 1-8 landmarks | Wheel speed | F1-F7 F10 channels | G graph | H HUD"
            };
            let win = el.create_window(
                Window::default_attributes()
                    .with_title(title)
                    .with_inner_size(self.size)
                    .with_visible(!self.headless),
            )?;
            let RawWindowHandle::Win32(handle) = win.window_handle()?.as_raw() else {
                anyhow::bail!("Win32 window handle required")
            };
            let size = win.inner_size();
            self.surface = Some(Surface::new(
                &self.renderer,
                HWND(handle.hwnd.get() as *mut _),
                size.width,
                size.height,
            )?);
            self.window = Some(win);

            let mode = self.run_mode.clone();
            match mode {
                RunMode::Interactive => {
                    self.window.as_ref().unwrap().request_redraw();
                }
                RunMode::Smoke {
                    profile_frames,
                    selected,
                } => {
                    self.run_smoke(profile_frames, selected)?;
                    el.exit();
                }
                RunMode::Capture {
                    dir,
                    selected,
                    custom_pose,
                } => {
                    self.run_capture(&dir, selected, custom_pose)?;
                    el.exit();
                }
                RunMode::Flythrough { dir, frames } => {
                    self.run_flythrough(&dir, frames)?;
                    el.exit();
                }
            }
            Ok(())
        }

        fn vram_snapshot(&self) -> VramSnapshot {
            let scene_bytes = self.renderer.memory().bytes;
            let mesh_bytes = self.renderer.mesh_bytes();
            let s = self.renderer.streaming_world_stats();
            VramSnapshot {
                scene_bytes,
                mesh_bytes,
                total_bytes: scene_bytes + mesh_bytes,
                resident_cells: s.resident_cells,
                active_instances: s.active_instances,
                resident_meshes: s.resident_meshes,
                cached_unreferenced_meshes: s.cached_unreferenced_meshes,
                active_vertices: s.active_vertices,
                active_indices: s.active_indices,
                active_materials: s.active_materials,
                resident_vt_tails: s.resident_vt_tails,
            }
        }

        fn sync_world_hud(&mut self) {
            let sched = self.scheduler.stats();
            let rt: StreamingWorldStats = self.renderer.streaming_world_stats();
            self.hud.world_stream = Some(WorldStreamHud {
                tier_cells: rt.tier_cells,
                resident_cells: rt.resident_cells,
                max_resident_cells: sched.max_resident_cells,
                pending_io: sched.pending_io,
                mounted_total: rt.mounted_total,
                unmounted_total: rt.unmounted_total,
                active_instances: rt.active_instances,
                max_active_instances: rt.max_active_instances,
                total_world_instances: self.manifest.total_instances,
                resident_meshes: rt.resident_meshes,
                cached_unreferenced_meshes: rt.cached_unreferenced_meshes,
                total_world_meshes: self.manifest.mesh_count,
                active_vertices: rt.active_vertices,
                max_vertices: rt.max_vertices,
                active_indices: rt.active_indices,
                max_indices: rt.max_indices,
                active_materials: rt.active_materials,
                max_materials: rt.max_materials,
                resident_vt_tails: rt.resident_vt_tails,
                total_textures: self.manifest.texture_count,
                io_mb_per_sec: sched.io_mb_per_sec,
                flight_speed_mps: self.current_speed,
                camera_xyz: self.pose.position.to_array(),
            });
        }

        /// Wait for all desired streaming cells at the current camera pose, then settle VT/VG.
        /// Presents frame 1 immediately as soon as camera-adjacent cells (`<= 400 m`) are ready
        /// so cold startup stays fast while outer skyline cells continue streaming in live.
        fn settle_current_view(&mut self, label: &str) -> Result<()> {
            self.velocity = DVec3::ZERO;
            let start = Instant::now();
            let mut blocked_frames = 0u32;

            loop {
                let tick = {
                    let mut backend = RendererBackend {
                        renderer: &mut self.renderer,
                    };
                    self.scheduler.tick(
                        self.pose.position,
                        self.pose.direction(),
                        DVec3::ZERO,
                        MountBudget::unlimited(),
                        &mut backend,
                    )?
                };
                if !tick.pending_work {
                    break;
                }
                let near_ready = self.scheduler.immediate_area_ready(self.pose.position, 400.0);
                if tick.mount_blocked_by_capacity {
                    self.draw_frame(false, false, None)?;
                    self.drain_samples()?;
                    if tick.mounted == 0 && tick.unmounted == 0 && tick.preuploaded_meshes == 0 {
                        blocked_frames += 1;
                        if blocked_frames >= 16 {
                            break;
                        }
                    } else {
                        blocked_frames = 0;
                    }
                } else if self.frames == 0 && near_ready {
                    // Present first frame promptly once foreground cells (<= 400 m) are mounted.
                    self.draw_frame(false, false, None)?;
                } else if tick.preuploaded_meshes > 0 || tick.mounted > 0 {
                    // Advance GPU command queue while drip-feeding multi-pack meshes / mounts.
                    blocked_frames = 0;
                    self.draw_frame(false, false, None)?;
                } else if !self.scheduler.has_inflight_io() {
                    // Ready cell waiting on a retry tick after eviction: advance GPU fence now.
                    self.draw_frame(false, false, None)?;
                    self.drain_samples()?;
                } else {
                    let _ = self.scheduler.wait_for_io(Duration::from_millis(10))?;
                }
                ensure!(
                    start.elapsed() < Duration::from_secs(90),
                    "cell streaming timed out at '{label}'"
                );
            }

            self.vt_idle = 0;
            let mut warmup_frames = 0u32;
            let mut last_vt_resident = usize::MAX;
            let mut last_vg_bytes = u64::MAX;
            let mut stable_frames = 0u32;
            while self.vt_idle < 6 && warmup_frames < 400 {
                self.draw_frame(false, false, None)?;
                warmup_frames += 1;
                let vt_res = self.renderer.vt_progress().map_or(0, |p| p[1]);
                let vg_bytes = self.renderer.mesh_bytes();
                if vt_res == last_vt_resident && vg_bytes == last_vg_bytes {
                    stable_frames += 1;
                } else {
                    last_vt_resident = vt_res;
                    last_vg_bytes = vg_bytes;
                    stable_frames = 0;
                }
                if warmup_frames >= 12 && stable_frames >= 12 {
                    break;
                }
                ensure!(
                    start.elapsed() < Duration::from_secs(120),
                    "VT/VG warmup timed out at '{label}'"
                );
            }
            Ok(())
        }

        fn run_smoke(&mut self, profile_frames: u32, selected: Option<usize>) -> Result<()> {
            let indices: Vec<usize> = match selected {
                Some(i) => {
                    ensure!(i < self.landmarks.len(), "preset out of range");
                    vec![i]
                }
                None => (0..self.landmarks.len()).collect(),
            };
            let mut reports = Vec::with_capacity(indices.len());
            for idx in indices {
                let lm = self.landmarks[idx].clone();
                let (pose, fov) = lm.to_pose()?;
                self.pose = pose;
                self.fov = fov;
                let settle_start = Instant::now();
                self.settle_current_view(&lm.name)?;
                let settle_ms = settle_start.elapsed().as_secs_f64() * 1000.0;

                self.drain_samples()?;
                self.smoke_gpu_samples = Some(Vec::with_capacity(profile_frames as usize));
                let prof_start = Instant::now();
                for _ in 0..profile_frames {
                    self.draw_frame(false, false, None)?;
                }
                self.drain_samples()?;
                let prof_secs = prof_start.elapsed().as_secs_f64().max(1e-6);
                let gpu_samples = self.smoke_gpu_samples.take().unwrap_or_default();
                let gpu_summary = TimingSummary::from_values(gpu_samples);
                let rt = self.renderer.streaming_world_stats();
                let vt = self.renderer.vt_stats();
                let last_frame = self.hud.model.sample(self.frames).cloned();

                eprintln!(
                    "[open_world] smoke '{}': settled {:.1}ms | {:.1} fps | GPU P50 {:.2}ms P95 {:.2}ms | cells {} inst {} meshes {}",
                    lm.name,
                    settle_ms,
                    f64::from(profile_frames) / prof_secs,
                    gpu_summary.p50,
                    gpu_summary.p95,
                    rt.resident_cells,
                    rt.active_instances,
                    rt.resident_meshes
                );
                reports.push(serde_json::json!({
                    "landmark": lm.name,
                    "settle_ms": settle_ms,
                    "profile_frames": profile_frames,
                    "fps": f64::from(profile_frames) / prof_secs,
                    "gpu_ms": gpu_summary,
                    "streaming": rt,
                    "vram": self.vram_snapshot(),
                    "vt": vt,
                    "last_frame": last_frame,
                }));
            }
            let summary = serde_json::json!({
                "world_dir": self.world_dir.display().to_string(),
                "resolution": [self.size.width, self.size.height],
                "first_present_ms": self.first_present_ms,
                "total_elapsed_ms": self.startup.elapsed().as_secs_f64() * 1000.0,
                "landmarks": reports,
            });
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }

        fn run_capture(
            &mut self,
            dir: &Path,
            selected: Option<usize>,
            custom_pose: bool,
        ) -> Result<()> {
            fs::create_dir_all(dir)?;
            let jobs: Vec<(String, String, Option<(Pose, f32)>)> = if custom_pose {
                vec![("Custom View".into(), "01_custom_view".into(), None)]
            } else {
                let indices: Vec<usize> = match selected {
                    Some(i) => {
                        ensure!(i < self.landmarks.len(), "preset out of range");
                        vec![i]
                    }
                    None => (0..self.landmarks.len()).collect(),
                };
                indices
                    .into_iter()
                    .map(|idx| {
                        let lm = &self.landmarks[idx];
                        let stem = format!("{:02}_{}", idx + 1, slugify(&lm.name));
                        Ok((lm.name.clone(), stem, Some(lm.to_pose()?)))
                    })
                    .collect::<Result<_>>()?
            };
            let mut captured = Vec::with_capacity(jobs.len());
            for (lm_name, stem, pose_opt) in jobs {
                if let Some((pose, fov)) = pose_opt {
                    self.pose = pose;
                    self.fov = fov;
                }
                self.settle_current_view(&lm_name)?;

                let png_path = dir.join(format!("{stem}.png"));
                let json_path = dir.join(format!("{stem}.json"));
                self.surface
                    .as_mut()
                    .unwrap()
                    .request_screenshot(png_path.clone());
                self.draw_frame(false, false, None)?;
                self.drain_samples()?;

                let frame = self
                    .hud
                    .model
                    .sample(self.frames)
                    .cloned()
                    .context("missing GPU telemetry for captured landmark")?;
                let rt = self.renderer.streaming_world_stats();
                let vt = self.renderer.vt_stats();
                let entry = serde_json::json!({
                    "landmark": lm_name,
                    "file": format!("{stem}.png"),
                    "eye": self.pose.position.to_array(),
                    "fov": self.fov,
                    "display_mode": format!("{:?}", self.mode),
                    "hud": self.controls.hud,
                    "streaming": rt,
                    "vram": self.vram_snapshot(),
                    "vt": vt,
                    "telemetry": frame,
                });
                fs::write(&json_path, serde_json::to_vec_pretty(&entry)?)?;
                eprintln!(
                    "[open_world] captured {} (GPU {:.2}ms, {} cells, {} instances, {} meshes)",
                    png_path.display(),
                    frame.gpu_ms,
                    rt.resident_cells,
                    rt.active_instances,
                    rt.resident_meshes
                );
                captured.push(entry);
            }
            let summary = serde_json::json!({
                "world_dir": self.world_dir.display().to_string(),
                "resolution": [self.size.width, self.size.height],
                "first_present_ms": self.first_present_ms,
                "captures": captured,
            });
            fs::write(dir.join("summary.json"), serde_json::to_vec_pretty(&summary)?)?;
            Ok(())
        }

        fn run_flythrough(&mut self, dir: &Path, total_frames: u32) -> Result<()> {
            fs::create_dir_all(dir)?;
            let path = FlythroughPath::build(&self.manifest, total_frames, 8)?;
            let start_sample = &path.samples[0];
            self.pose = start_sample.pose;
            self.fov = start_sample.fov;
            self.settle_current_view("flythrough_start")?;
            self.drain_samples()?;

            let vram_before = self.vram_snapshot();
            let mut vram_mid = vram_before.clone();
            let mid_idx = path.samples.len() / 2;
            let mut keyframes = Vec::new();
            let mut acc = FlythroughAcc::default();
            acc.gpu_ms.reserve(path.samples.len());
            acc.frame_ms_clean.reserve(path.samples.len());
            acc.frame_ms_all.reserve(path.samples.len());
            self.fly_acc = Some(acc);

            let flight_start = Instant::now();
            let interactive_budget = self.scheduler.interactive_budget();

            for (i, sample) in path.samples.iter().enumerate() {
                let frame_start = Instant::now();
                let prev_rt = self.renderer.streaming_world_stats();
                self.pose = sample.pose;
                self.fov = sample.fov;
                self.velocity = sample.velocity;
                self.current_speed = sample.velocity.length();

                let t_tick = Instant::now();
                let tick_report = {
                    let mut backend = RendererBackend {
                        renderer: &mut self.renderer,
                    };
                    self.scheduler.tick(
                        self.pose.position,
                        self.pose.direction(),
                        self.velocity,
                        interactive_budget,
                        &mut backend,
                    )?
                };
                let streaming_tick_ms = t_tick.elapsed().as_secs_f64() * 1000.0;

                let is_keyframe = sample.keyframe_index.is_some();
                let kf_file = sample
                    .keyframe_index
                    .map(|k| format!("keyframe_{k:02}.png"));
                if let Some(ref fname) = kf_file {
                    self.surface
                        .as_mut()
                        .unwrap()
                        .request_screenshot(dir.join(fname));
                }

                let t_draw = Instant::now();
                self.draw_frame(false, false, Some(INTERACTIVE_VSM_PAGE_BUDGET))?;
                let submit_present_ms = t_draw.elapsed().as_secs_f64() * 1000.0;
                let wall_ms = frame_start.elapsed().as_secs_f64() * 1000.0;

                let rt = self.renderer.streaming_world_stats();
                if let Some(acc) = self.fly_acc.as_mut() {
                    acc.frame_ms_all.push(wall_ms);
                    if !is_keyframe {
                        acc.frame_ms_clean.push(wall_ms);
                        acc.frame_records.insert(
                            self.frames,
                            SlowFrameRecord {
                                flythrough_frame: sample.frame,
                                global_frame: self.frames,
                                wall_ms,
                                gpu_ms: 0.0,
                                streaming_tick_ms,
                                submit_present_ms,
                                mounted: tick_report.mounted,
                                unmounted: tick_report.unmounted,
                                budget_evictions: tick_report.budget_evictions,
                                mount_retries: tick_report.mount_retries,
                                mesh_uploads: rt
                                    .mesh_uploads_total
                                    .saturating_sub(prev_rt.mesh_uploads_total),
                                vt_tails_loaded: rt
                                    .resident_vt_tails
                                    .saturating_sub(prev_rt.resident_vt_tails),
                                vsm_invalidated: rt
                                    .vsm_invalidations
                                    .saturating_sub(prev_rt.vsm_invalidations),
                                vsm_updated: 0,
                                vg_uploads: 0,
                                top_passes: Vec::new(),
                            },
                        );
                    }
                    acc.peak_instances = acc.peak_instances.max(rt.active_instances);
                    acc.peak_cells = acc.peak_cells.max(rt.resident_cells);
                    acc.peak_meshes = acc.peak_meshes.max(rt.resident_meshes);
                    acc.peak_vertices = acc.peak_vertices.max(rt.active_vertices);
                    acc.peak_indices = acc.peak_indices.max(rt.active_indices);
                    acc.peak_materials = acc.peak_materials.max(rt.active_materials);
                    acc.peak_vt_tails = acc.peak_vt_tails.max(rt.resident_vt_tails);
                }

                if i == mid_idx {
                    vram_mid = self.vram_snapshot();
                }

                if let (Some(kf_idx), Some(file)) = (sample.keyframe_index, kf_file) {
                    let gpu_ms = self
                        .hud
                        .model
                        .sample(self.frames)
                        .map_or(0.0, |f| f.gpu_ms);
                    keyframes.push(KeyframeRecord {
                        index: kf_idx,
                        frame: sample.frame,
                        file,
                        distance_m: sample.distance_m,
                        eye: sample.pose.position.to_array(),
                        resident_cells: rt.resident_cells,
                        active_instances: rt.active_instances,
                        gpu_ms,
                    });
                }
            }

            let elapsed_secs = flight_start.elapsed().as_secs_f64().max(1e-6);
            self.drain_samples()?;
            if let Some(surface) = self.surface.as_mut() {
                surface.drain()?;
            }
            let vram_end = self.vram_snapshot();
            let acc = self.fly_acc.take().unwrap_or_default();

            let mut top_slow_frames: Vec<SlowFrameRecord> =
                acc.frame_records.into_values().collect();
            top_slow_frames.sort_by(|a, b| {
                b.wall_ms
                    .max(b.gpu_ms)
                    .total_cmp(&a.wall_ms.max(a.gpu_ms))
            });
            top_slow_frames.truncate(10);

            let rt = self.renderer.streaming_world_stats();
            let sched = self.scheduler.stats();
            let gpu_summary = TimingSummary::from_values(acc.gpu_ms.clone());
            let frame_summary = TimingSummary::from_values(acc.frame_ms_clean.clone());
            let frame_all_summary = TimingSummary::from_values(acc.frame_ms_all.clone());

            let report = FlythroughReport {
                world_dir: self.world_dir.display().to_string(),
                resolution: [self.size.width, self.size.height],
                total_frames: path.samples.len() as u32,
                distance_m: path.total_distance_m,
                elapsed_secs,
                avg_fps: path.samples.len() as f64 / elapsed_secs,
                waypoints: path.waypoint_names,
                gpu_ms: gpu_summary,
                frame_ms: frame_summary,
                frame_ms_including_screenshots: frame_all_summary,
                gpu_hitches_over_33_33ms: acc.gpu_ms.iter().filter(|&&v| v > 33.33).count(),
                gpu_hitches_over_16_67ms: acc.gpu_ms.iter().filter(|&&v| v > 16.67).count(),
                gpu_hitches_over_8_33ms: acc.gpu_ms.iter().filter(|&&v| v > 8.33).count(),
                frame_hitches_over_33_33ms: acc
                    .frame_ms_clean
                    .iter()
                    .filter(|&&v| v > 33.33)
                    .count(),
                frame_hitches_over_16_67ms: acc
                    .frame_ms_clean
                    .iter()
                    .filter(|&&v| v > 16.67)
                    .count(),
                frame_hitches_over_8_33ms: acc
                    .frame_ms_clean
                    .iter()
                    .filter(|&&v| v > 8.33)
                    .count(),
                top_slow_frames,
                streaming: StreamingSummary {
                    mounted_total: rt.mounted_total,
                    unmounted_total: rt.unmounted_total,
                    mesh_uploads_total: rt.mesh_uploads_total,
                    mesh_evictions_total: rt.mesh_evictions_total,
                    budget_evictions: sched.budget_evictions,
                    mount_retries: sched.mount_retries,
                    peak_active_instances: acc.peak_instances,
                    peak_resident_cells: acc.peak_cells,
                    peak_resident_meshes: acc.peak_meshes,
                    peak_active_vertices: acc.peak_vertices,
                    peak_active_indices: acc.peak_indices,
                    peak_active_materials: acc.peak_materials,
                    peak_vt_tails: acc.peak_vt_tails,
                    total_world_instances: self.manifest.total_instances,
                    total_world_meshes: self.manifest.mesh_count,
                    total_io_bytes: sched.total_io_bytes,
                    avg_io_mb_s: (sched.total_io_bytes as f64 / (1024.0 * 1024.0)) / elapsed_secs,
                    vsm_invalidations: rt.vsm_invalidations,
                },
                vg: VgSummary {
                    active: self.virtual_geometry,
                    peak_resident_bytes: acc.vg_peak_bytes,
                    peak_missing_pages: acc.vg_peak_missing,
                    total_uploads: acc.vg_uploads,
                    total_evictions: acc.vg_evictions,
                },
                vt: self.renderer.vt_stats(),
                vsm: VsmSummary {
                    total_updates: acc.vsm_updates,
                    peak_resident_pages: acc.vsm_peak_resident,
                    final_resident_pages: acc.vsm_last_resident,
                },
                vram: VramLeakReport {
                    delta_bytes: vram_end.total_bytes as i64 - vram_before.total_bytes as i64,
                    before: vram_before,
                    mid: vram_mid,
                    end: vram_end,
                },
                keyframes,
            };

            let json = serde_json::to_string_pretty(&report)?;
            fs::write(dir.join("flythrough.json"), &json)?;
            println!("{json}");
            eprintln!(
                "[open_world] flythrough complete: {:.2} km in {:.2}s ({:.1} fps) | GPU P50 {:.2}ms P99 {:.2}ms | hitches >16.7ms: {} (>33.3ms: {}) | cells +{} -{} | VRAM delta {:+.1} MiB",
                report.distance_m / 1000.0,
                report.elapsed_secs,
                report.avg_fps,
                report.gpu_ms.p50,
                report.gpu_ms.p99,
                report.frame_hitches_over_16_67ms,
                report.frame_hitches_over_33_33ms,
                report.streaming.mounted_total,
                report.streaming.unmounted_total,
                report.vram.delta_bytes as f64 / (1024.0 * 1024.0),
            );
            Ok(())
        }

        fn drain_samples(&mut self) -> Result<()> {
            for result in self.renderer.drain()? {
                self.sample(result);
            }
            Ok(())
        }

        fn sample(&mut self, result: FrameResult) {
            let t = result.telemetry;
            if let Some(samples) = &mut self.smoke_gpu_samples {
                samples.push(t.gpu_ms);
            }
            if let Some(acc) = &mut self.fly_acc {
                acc.gpu_ms.push(t.gpu_ms);
                if let Some(m) = &t.mesh {
                    acc.vg_peak_bytes = acc.vg_peak_bytes.max(m.resident_bytes);
                    acc.vg_peak_missing = acc.vg_peak_missing.max(m.missing_pages);
                    acc.vg_uploads += u64::from(m.uploads);
                    acc.vg_evictions += u64::from(m.evictions);
                }
                if let Some(v) = t.vsm {
                    acc.vsm_updates += u64::from(v.updated);
                    acc.vsm_peak_resident = acc.vsm_peak_resident.max(v.resident);
                    acc.vsm_last_resident = v.resident;
                }
                if let Some(rec) = acc.frame_records.get_mut(&t.frame) {
                    rec.gpu_ms = t.gpu_ms;
                    rec.vsm_updated = t.vsm.map_or(0, |v| v.updated);
                    rec.vg_uploads = t.mesh.as_ref().map_or(0, |m| m.uploads);
                    let mut passes: Vec<(String, f64)> = t
                        .passes
                        .iter()
                        .map(|(&k, &v)| (k.to_owned(), v))
                        .collect();
                    passes.sort_by(|a, b| b.1.total_cmp(&a.1));
                    passes.truncate(3);
                    rec.top_passes = passes;
                }
            }
            if let Some(mut frame) = self.pending.remove(&t.frame) {
                frame.gpu_ms = t.gpu_ms;
                frame.visible = t.visible;
                frame.instances = t.instances;
                frame.triangles = t.triangles;
                frame.near = t.near;
                frame.occlusion = t.occlusion;
                frame.vsm = t.vsm;
                frame.mesh = t.mesh;
                frame.fence = t.fence;
                frame.frequency = t.frequency;
                frame.passes = t
                    .passes
                    .into_iter()
                    .map(|(k, v)| (k.to_owned(), v))
                    .collect();
                self.hud.push_completed(frame, t.gpu_end_tick);
            }
        }

        fn draw_interactive(&mut self) -> Result<()> {
            use KeyCode::*;
            let elapsed = self.last_frame.elapsed().as_secs_f64();
            let dt = elapsed.clamp(1e-4, 0.1);
            self.last_frame = Instant::now();

            let pressed = |k| self.keys.contains(&k);
            let axis = |a, b| f64::from(pressed(a) as i32 - pressed(b) as i32);
            let mult = if pressed(ShiftLeft) || pressed(ShiftRight) {
                SHIFT_BOOST_MULT
            } else if pressed(ControlLeft) || pressed(ControlRight) {
                CTRL_SLOW_MULT
            } else {
                1.0
            };
            self.current_speed = self.base_speed * mult;

            let (s, c) = self.pose.yaw.sin_cos();
            let side = axis(KeyD, KeyA);
            let move_dir = self.pose.direction().scale(axis(KeyW, KeyS))
                + DVec3::new(-side * c, axis(KeyE, KeyQ), side * s);
            let delta = move_dir.scale(dt * self.current_speed);
            self.pose.position = self.pose.position + delta;

            let inst_vel = delta.scale(1.0 / dt);
            self.velocity = self.velocity.scale(0.75) + inst_vel.scale(0.25);

            let budget = self.scheduler.interactive_budget();
            {
                let mut backend = RendererBackend {
                    renderer: &mut self.renderer,
                };
                let _ = self.scheduler.tick(
                    self.pose.position,
                    self.pose.direction(),
                    self.velocity,
                    budget,
                    &mut backend,
                )?;
            }

            let vsm_budget = if self.frames == 0 {
                None
            } else {
                Some(INTERACTIVE_VSM_PAGE_BUDGET)
            };
            self.draw_frame(true, true, vsm_budget)
        }

        fn draw_frame(
            &mut self,
            vsync: bool,
            request_next: bool,
            vsm_page_budget: Option<u32>,
        ) -> Result<()> {
            let win = self.window.as_ref().unwrap();
            let size = win.inner_size();
            if size.width == 0 || size.height == 0 {
                return Ok(());
            }
            let mut view = camera_view(
                self.pose,
                self.fov,
                [size.width, size.height],
                self.hud.lod_error,
                self.mesh_budget,
                self.virtual_geometry,
                vsm_page_budget,
            );
            view.set_display(self.mode);

            self.frames += 1;
            self.pending.insert(
                self.frames,
                Frame {
                    frame: self.frames,
                    position: self.pose.position.to_array(),
                    gpu_bytes: self.renderer.memory().bytes + self.renderer.mesh_bytes(),
                    ..Default::default()
                },
            );
            self.renderer.submit(self.frames, &view)?;
            for result in self.renderer.take_ready()? {
                self.sample(result);
            }
            self.pending.retain(|id, _| *id + 6 >= self.frames);

            self.controls.resize([size.width, size.height]);
            let progress = self.renderer.vt_progress();
            self.hud.vt = progress;
            self.sync_world_hud();
            self.hud.layout(
                &self.controls,
                self.frames,
                self.mode,
                self.hud.lod_error.is_some(),
            )?;

            self.surface
                .as_mut()
                .unwrap()
                .present(&self.renderer, None, &mut self.hud.mesh, vsync)?;

            if self.frames == 1 {
                let first_ms = self.startup.elapsed().as_secs_f64() * 1000.0;
                self.first_present_ms = Some(first_ms);
                eprintln!(
                    "[open_world +{:.3}s] First frame presented ({}x{})",
                    first_ms / 1000.0,
                    size.width,
                    size.height
                );
                self.last_frame = Instant::now();
            }

            if self.renderer.packed_detail_pending() {
                self.vt_idle = 0;
            } else if let Some([capacity, _, requested, missing]) = progress {
                self.vt_idle = if missing <= requested.saturating_sub(capacity) {
                    self.vt_idle.saturating_add(1)
                } else {
                    0
                };
            } else {
                self.vt_idle = self.vt_idle.saturating_add(1);
            }

            if request_next
                && !self.headless
                && (!self.keys.is_empty()
                    || self.scheduler.has_pending_work()
                    || (self.controls.hud && self.window.as_ref().unwrap().has_focus())
                    || self.vt_idle < 6)
            {
                self.window.as_ref().unwrap().request_redraw();
            }
            Ok(())
        }

        fn event(&mut self, el: &ActiveEventLoop, event: WindowEvent) -> Result<()> {
            use KeyCode::*;
            if !matches!(event, WindowEvent::RedrawRequested) || !self.keys.is_empty() {
                self.vt_idle = 0;
            }
            match event {
                WindowEvent::CloseRequested => el.exit(),
                WindowEvent::RedrawRequested if !self.headless => return self.draw_interactive(),
                WindowEvent::Resized(s) => {
                    self.surface
                        .as_mut()
                        .unwrap()
                        .resize(&mut self.renderer, s.width, s.height)?;
                }
                WindowEvent::Focused(false) => {
                    self.dragging = false;
                    self.cursor = None;
                    self.keys.clear();
                    self.velocity = DVec3::ZERO;
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let steps = match delta {
                        MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                        MouseScrollDelta::PixelDelta(pos) => pos.y / 40.0,
                    };
                    if steps.is_finite() && steps != 0.0 {
                        self.base_speed = (self.base_speed * 1.22_f64.powf(steps))
                            .clamp(MIN_FLIGHT_SPEED_MPS, MAX_FLIGHT_SPEED_MPS);
                        self.current_speed = self.base_speed;
                    }
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    if let PhysicalKey::Code(k) = event.physical_key {
                        if event.state == ElementState::Released {
                            self.keys.remove(&k);
                        } else if !event.repeat {
                            if k == Escape {
                                el.exit();
                            }
                            if let Some(index) = [F1, F2, F3, F4, F5, F6, F7, F8, F9, F10]
                                .iter()
                                .position(|&key| key == k)
                            {
                                self.mode = supported_mode(index, self.hud.lod_error.is_some())
                                    .unwrap_or(DisplayMode::Rgb);
                            }
                            if let Some(error) = self.hud.lod_error.as_mut() {
                                match k {
                                    BracketLeft => {
                                        *error = if *error <= 0.125 { 0.0 } else { *error * 0.5 }
                                    }
                                    BracketRight => *error = (*error * 2.0).clamp(0.125, 128.0),
                                    Digit0 | Numpad0 => {
                                        *error = if *error > 0.0 { 0.0 } else { self.resume_error }
                                    }
                                    _ => {}
                                }
                                if *error > 0.0 {
                                    self.resume_error = *error;
                                }
                            }
                            if k == KeyH {
                                self.controls.hud = !self.controls.hud;
                            }
                            if k == KeyG {
                                self.hud.details = !self.hud.details;
                                self.controls.hud = true;
                            }
                            if let Some(n) = [
                                Digit1, Digit2, Digit3, Digit4, Digit5, Digit6, Digit7, Digit8,
                            ]
                            .iter()
                            .position(|&v| v == k)
                            {
                                if let Some(lm) = self.landmarks.get(n) {
                                    if let Ok((pose, fov)) = lm.to_pose() {
                                        self.pose = pose;
                                        self.fov = fov;
                                        self.velocity = DVec3::ZERO;
                                        eprintln!(
                                            "[open_world] Landmark {}: {} ({:.1}, {:.1}, {:.1})",
                                            n + 1,
                                            lm.name,
                                            pose.position.x,
                                            pose.position.y,
                                            pose.position.z
                                        );
                                    }
                                }
                            }
                            if matches!(
                                k,
                                KeyW | KeyA
                                    | KeyS
                                    | KeyD
                                    | KeyQ
                                    | KeyE
                                    | ShiftLeft
                                    | ShiftRight
                                    | ControlLeft
                                    | ControlRight
                            ) {
                                if self.keys.is_empty() {
                                    self.last_frame = Instant::now();
                                }
                                self.keys.insert(k);
                            }
                        }
                    }
                }
                WindowEvent::MouseInput {
                    state,
                    button: MouseButton::Left,
                    ..
                } => self.dragging = state == ElementState::Pressed,
                WindowEvent::CursorMoved { position, .. } => {
                    let prev = self.cursor.replace((position.x, position.y));
                    if !self.dragging {
                        return Ok(());
                    }
                    if let Some((x, y)) = prev {
                        self.pose.yaw -= (position.x - x) * 0.003;
                        self.pose.pitch =
                            (self.pose.pitch - (position.y - y) * 0.003).clamp(-1.56, 1.56);
                    }
                }
                _ => return Ok(()),
            }
            if !self.headless {
                self.window.as_ref().unwrap().request_redraw();
            }
            Ok(())
        }
    }

    impl ApplicationHandler for Viewer {
        fn resumed(&mut self, el: &ActiveEventLoop) {
            if self.window.is_none() {
                if let Err(e) = self.open(el) {
                    self.error = Some(e);
                    el.exit();
                }
            }
        }

        fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
            if let Err(e) = self.event(el, event) {
                self.error = Some(e);
                el.exit();
            }
        }
    }

    #[test]
    fn cli_args_support_world_radii_show_hud_and_negative_eye() {
        let a = Args::try_parse_from([
            "open_world",
            "out/big_city_world",
            "--preset",
            "2",
            "--mid-radius",
            "1400",
            "--near-radius",
            "280",
            "--eye",
            "-120.5,45.0,-800.25",
            "--target",
            "0,10,0",
            "--fov",
            "65",
            "--show-hud",
        ])
        .unwrap();
        assert_eq!(a.world_dir(), Path::new("out/big_city_world"));
        assert_eq!(
            parse_vec3(a.eye.as_deref().unwrap()).unwrap(),
            [-120.5, 45.0, -800.25]
        );
        assert_eq!(a.mid_radius, Some(1400.0));
        assert_eq!(a.near_radius, Some(280.0));
        assert!(a.show_hud);

        let b = Args::try_parse_from([
            "open_world",
            "--world",
            "out/gta6_world",
            "--flythrough",
            "out/fly",
            "--flythrough-frames",
            "600",
            "--vb-pool-mib",
            "3072",
        ])
        .unwrap();
        assert_eq!(b.world_dir(), Path::new("out/gta6_world"));
        assert_eq!(b.flythrough_frames, 600);
        assert_eq!(b.vb_pool_mib, Some(3072));
        assert!(Args::try_parse_from(["open_world", "dir", "--show-hud", "--no-hud"]).is_err());
        assert!(Args::try_parse_from(["open_world", "dir", "--smoke", "--capture", "out"]).is_err());
    }

    #[test]
    fn resolve_radii_prefers_cli_then_recommended_then_pool_defaults() {
        let mut manifest = WorldManifest {
            format: "vectis-open-world".into(),
            version: 1,
            source: "test".into(),
            cell_size_m: 256.0,
            macro_cell_size_m: 1024.0,
            recommended_radii: Some([12000.0, 1500.0, 260.0]),
            mesh_count: 0,
            material_count: 0,
            binding_count: 0,
            texture_count: 0,
            total_vertices: 0,
            total_indices: 0,
            total_instances: 0,
            total_triangles: 0,
            tier_counts: [0; 3],
            world_min: [0.0; 3],
            world_max: [1.0; 3],
            mesh_packs: vec![],
            default_spawn: Landmark {
                name: "S".into(),
                eye: [0.0, 5.0, 0.0],
                target: [1.0, 5.0, 0.0],
                fov: 60.0,
            },
            landmarks: vec![],
            cells: vec![],
        };
        assert_eq!(
            resolve_radii(&manifest, true, None, None, None),
            [12000.0, 1500.0, 260.0]
        );
        assert_eq!(
            resolve_radii(&manifest, false, Some(5000.0), None, Some(200.0)),
            [5000.0, 1500.0, 200.0]
        );
        manifest.recommended_radii = None;
        assert_eq!(
            resolve_radii(&manifest, true, None, None, None),
            DEFAULT_SHARED_POOL_RADII_M
        );
        assert_eq!(
            resolve_radii(&manifest, false, None, None, None),
            DEFAULT_MULTI_PACK_RADII_M
        );
    }

    #[test]
    fn debug_modes_gate_mesh_shader_channels() {
        assert_eq!(supported_mode(0, false), Some(DisplayMode::Rgb));
        assert_eq!(supported_mode(7, false), None);
        assert_eq!(supported_mode(8, false), None);
        assert_eq!(supported_mode(7, true), Some(DisplayMode::Meshlets));
        assert_eq!(supported_mode(8, true), Some(DisplayMode::Lod));
        assert_eq!(supported_mode(9, false), Some(DisplayMode::TexelDensity));
    }
}
