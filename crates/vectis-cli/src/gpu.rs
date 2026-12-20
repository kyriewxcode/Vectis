use super::{resolve_adapter_selection, Cli};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use vectis_math::{Camera, DVec3, OrthoCamera};
use vectis_protocol::{DiagnosticChannel as Ch, SnapshotEntityRecord, WorldBuildRequest};
use vectis_render::scene::{Library, Sources};
use vectis_rhi_dx12::city::{ExtraChannel, FrameResult, Renderer, View, ALL};
use vectis_world::{load_baked_chunk, load_world_manifest, WorldManifest};

// D3D12 debug and GPU validation settings affect every device in this process.
#[cfg(test)]
pub(crate) static TEST_DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn fresh(path: &Path) -> Result<()> {
    fs::create_dir_all(path)?;
    ensure!(
        fs::read_dir(path)?.next().is_none(),
        "output directory must be empty: {}",
        path.display()
    );
    Ok(())
}
pub fn bake(world: &Path, dir: &Path) -> Result<WorldManifest> {
    let build = vectis_baker::build_world(&WorldBuildRequest {
        world_file: world.to_owned(),
        build_dir: dir.to_owned(),
        full_rebake: false,
        compile_shaders: false,
    })?;
    Ok(load_world_manifest(dir, Some(&build.world_revision))?)
}
pub fn renderer(cli: &Cli, world: &WorldManifest, dir: &Path, budget: u64) -> Result<Renderer> {
    renderer_with_lod(cli, world, dir, budget, &ClusterOptions::default())
}

#[derive(Debug, Default, clap::Args, serde::Serialize)]
pub struct ClusterOptions {
    /// Build and select automatic hierarchical meshlet LODs. Implies --mesh-shaders.
    #[arg(long)]
    pub cluster_lod: bool,
    /// Maximum projected cluster error in pixels (default 2). Zero selects all leaves.
    #[arg(long, requires = "cluster_lod")]
    pub lod_error: Option<f32>,
}

impl ClusterOptions {
    pub fn apply(&self, view: &mut View) {
        if self.cluster_lod {
            view.mesh_shaders = true;
            view.cluster_lod_error = self.lod_error.unwrap_or(2.);
        }
    }
}

pub fn renderer_with_lod(
    cli: &Cli,
    world: &WorldManifest,
    dir: &Path,
    budget: u64,
    lod: &ClusterOptions,
) -> Result<Renderer> {
    let adapter = resolve_adapter_selection(cli.adapter.as_deref(), cli.adapter_luid.as_deref())?;
    ensure!(
        lod.lod_error.is_none_or(|e| e.is_finite() && e >= 0.),
        "--lod-error must be finite and nonnegative"
    );
    Renderer::loading(
        || {
            let mut library = Library::open(dir, world)?;
            if lod.cluster_lod {
                crate::cluster_cache::prepare(&mut library)?;
            }
            Ok(library)
        },
        &adapter,
        !cli.no_debug_layer,
        cli.gbv,
        budget,
    )
}
pub type EntityRecordsWithRotations = (Vec<SnapshotEntityRecord>, BTreeMap<String, [f64; 4]>);

pub fn records_with_rotations(
    dir: &Path,
    world: &WorldManifest,
) -> Result<EntityRecordsWithRotations> {
    let mut entities = Vec::new();
    let mut rotations = BTreeMap::new();
    for &c in &world.chunks {
        let chunk = load_baked_chunk(dir, world, c)?.context("missing baked chunk")?;
        for inst in &chunk.instances {
            entities.push(inst.to_snapshot_record());
            if !vectis_protocol::is_identity_rotation(&inst.rotation) {
                rotations.insert(inst.entity_id.clone(), inst.rotation);
            }
        }
    }
    entities.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));
    ensure!(
        entities.len() == world.entity_chunk_index.len(),
        "instance count mismatch"
    );
    Ok((entities, rotations))
}
#[allow(dead_code)]
pub fn records(dir: &Path, world: &WorldManifest) -> Result<Vec<SnapshotEntityRecord>> {
    Ok(records_with_rotations(dir, world)?.0)
}
fn setup(cli: &Cli, world: &Path, out: &Path, budget: u64) -> Result<(Renderer, WorldManifest)> {
    fresh(out)?;
    let dir = out.join("build");
    let manifest = bake(world, &dir)?;
    let mut engine = renderer(cli, &manifest, &dir, budget)?;
    let (entities, rotations) = records_with_rotations(&dir, &manifest)?;
    if rotations.is_empty() {
        engine.update(&entities, &manifest.chunks, &Sources::default())?;
    } else {
        engine.update_with_rotations(
            &entities,
            &rotations,
            &manifest.chunks,
            &Sources::default(),
        )?;
    }
    Ok((engine, manifest))
}
fn save(out: &Path, report: &Value, cli: &Cli) -> Result<()> {
    fs::write(out.join("report.json"), serde_json::to_vec_pretty(report)?)?;
    if cli.json {
        println!("{report}")
    } else {
        println!(
            "{}  {}",
            report["adapter"]["name"],
            out.join("report.json").display()
        )
    }
    Ok(())
}

fn check_pick(frame: &FrameResult, v: &View, entity: &str) -> Result<Value> {
    let ids = frame.ids()?;
    let (&short, _) = frame
        .mapping
        .iter()
        .find(|(_, id)| id.as_str() == entity)
        .context("pick target missing from mapping")?;
    let i = ids
        .iter()
        .enumerate()
        .filter(|(_, sid)| **sid == short)
        .min_by_key(|(i, _)| {
            (i % v.width as usize).abs_diff(v.width as usize / 2)
                + (i / v.width as usize).abs_diff(v.height as usize / 2)
        })
        .map(|(i, _)| i as u32)
        .context("pick target not present in ID buffer")?;
    ensure!(
        frame.gpu.iter().any(|(id, _)| id == entity),
        "pick was culled"
    );
    Ok(json!({"x":i%v.width,"y":i/v.width,"entity_id":entity}))
}

pub fn verify(cli: &Cli, world: &Path, out: &Path) -> Result<()> {
    ensure!(!cli.no_debug_layer, "verify-gpu requires the Debug Layer");
    let (mut r, manifest) = setup(cli, world, out, 512 << 20)?;
    let ortho = View::new(
        511,
        319,
        OrthoCamera::top_down(256., 100., 128., 48., 30., 0.1, 500.),
    )
    .all();
    let angled = View::new(
        513,
        321,
        Camera::look_at(
            DVec3::new(236., 17., 104.),
            DVec3::new(252., 5., 128.),
            48.,
            513. / 321.,
        ),
    )
    .all();
    let mut views = Vec::new();
    let mut first = None;
    for (id, v) in [("overview", &ortho), ("street", &angled)] {
        let frame = r.capture(v)?;
        frame.verify()?;
        let pick = check_pick(&frame, v, "city_A")?;
        let mut files = frame.export(v, &out.join(id))?;
        for path in files.values_mut() {
            *path = Path::new(id).join(&*path)
        }
        ensure!(files.len() == 7, "incomplete diagnostic channels");
        let rgb = &frame.data[&Ch::Rgb];
        ensure!(first.as_ref() != Some(rgb), "two identical RGB outputs");
        first = Some(rgb.clone());
        let reference = r.capture(&View {
            reference: true,
            ..v.clone()
        })?;
        ensure!(
            reference.data[&Ch::EntityId] == frame.data[&Ch::EntityId]
                && reference.data[&Ch::Rgb] == *rgb,
            "CPU reference draw differs from indirect rendering"
        );
        views.push(
            json!({"view_id":id,"width":v.width,"height":v.height,"camera":v.camera,
            "cpu":frame.cpu,"gpu":frame.gpu,"channels":files,"short_id_to_entity":frame.mapping,
            "pick":pick,"draws":frame.telemetry}),
        );
    }
    let fence = r.verify_retirement(&angled)?;
    let messages = r.messages();
    let report = json!({"adapter":r.adapter(),"debug_messages":messages,"snapshot_id":format!("gpu-{}-{}",manifest.world_revision,std::process::id()),
        "revision":manifest.world_revision,"dred":r.dred(),"views":views,"fence":fence,"memory":r.memory()});
    save(out, &report, cli)?;
    ensure!(messages.is_empty(), "DX12 diagnostics: {messages:?}");
    Ok(())
}

pub(super) use super::Appearance;
impl Appearance {
    pub fn apply(&self, view: &mut View) {
        view.apply_options(self.options());
        view.weather = self.weather.settings();
    }

    pub fn apply_world(&self, view: &mut View, world: &WorldManifest) {
        self.apply(view);
        view.local_lights = world.lights.clone();
        if self.sun_angular_radius.is_none() {
            if let Some(deg) = world.sun_angular_radius_deg {
                view.sun_angular_radius_deg = deg as f32;
            }
        }
    }
}

pub fn auto_gpu_budget(dir: &Path, world: &WorldManifest, floor_bytes: u64) -> u64 {
    let Ok(catalog) = vectis_world::load_asset_catalog(dir, &world.world_revision) else {
        return floor_bytes;
    };
    let tex_mip_bytes: u64 = catalog
        .textures
        .values()
        .map(|t| {
            t.decoded_bytes
                .saturating_mul(4)
                .saturating_div(3)
                .saturating_add(128 << 10)
        })
        .sum();
    let geom_bytes: u64 = catalog
        .geometries
        .values()
        .map(|g| g.decoded_bytes.saturating_mul(2))
        .sum();
    tex_mip_bytes
        .saturating_add(geom_bytes)
        .saturating_add(512 << 20)
        .max(floor_bytes)
}

#[derive(Debug, clap::Args)]
pub struct Capture {
    #[command(flatten)]
    cluster: ClusterOptions,
    #[command(flatten)]
    appearance: Appearance,
    /// Sample the same weather clock as the viewport and session at this tick.
    #[arg(long, default_value_t = 0)]
    weather_tick: u64,
    /// Override the world sun azimuth and elevation (degrees) for one diagnostic view.
    #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
    sun: Option<Vec<f64>>,
    #[arg(long)]
    world: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 1920)]
    width: u32,
    #[arg(long, default_value_t = 1080)]
    height: u32,
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "1395,74,880",
        allow_hyphen_values = true
    )]
    eye: Vec<f64>,
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "1220,19,1050",
        allow_hyphen_values = true
    )]
    target: Vec<f64>,
    #[arg(long, default_value_t = 34.)]
    fov: f32,
    #[arg(long, default_value_t = 55.)]
    lod_pixels: f32,
    #[arg(long, default_value = "rgb", value_delimiter = ',')]
    channels: Vec<String>,
    #[arg(long)]
    lod_colors: bool,
    #[arg(long)]
    reference: bool,
    #[arg(long)]
    no_environment: bool,
    /// GPU VRAM budget in bytes (default 4 GiB for hardware scenes like Bistro).
    #[arg(long)]
    gpu_budget: Option<u64>,
}
pub fn capture(cli: &Cli, c: &Capture) -> Result<()> {
    c.appearance
        .options()
        .validate()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let xyz = |v: &[f64]| -> Result<_> {
        ensure!(v.len() == 3, "expected three coordinates");
        Ok(DVec3::new(v[0], v[1], v[2]))
    };
    let camera = Camera::look_at(
        xyz(&c.eye)?,
        xyz(&c.target)?,
        c.fov,
        c.width as f32 / c.height as f32,
    );
    let mut view = View::new(c.width, c.height, camera);
    c.appearance.apply(&mut view);
    c.cluster.apply(&mut view);
    view.channels.clear();
    if c.channels == ["all"] {
        view.channels = ALL.into();
    } else {
        for s in &c.channels {
            if let Some(ex) = ExtraChannel::parse(s) {
                view.extra_channels.insert(ex);
            } else {
                let ch: Ch = serde_json::from_value(json!(s))
                    .with_context(|| format!("unsupported diagnostic channel '{s}'"))?;
                view.channels.insert(ch);
            }
        }
    }
    view.weather = view.weather.at_tick(c.weather_tick);
    if let Some(s) = &c.sun {
        ensure!(
            s.len() == 2 && s[0].is_finite() && (-90.0..=90.0).contains(&s[1]),
            "expected finite azimuth,elevation"
        );
        view.sun = Some([s[0], s[1]]);
    }
    view.lod_pixels = c.lod_pixels;
    view.lod_colors = c.lod_colors;
    view.reference = c.reference;
    view.environment = !c.no_environment;
    fresh(&c.out)?;
    let dir = c.out.join("build");
    let manifest = bake(&c.world, &dir)?;
    let budget = c
        .gpu_budget
        .unwrap_or_else(|| auto_gpu_budget(&dir, &manifest, 4 << 30));
    let mut r = renderer_with_lod(cli, &manifest, &dir, budget, &c.cluster)?;
    let (entities, rotations) = records_with_rotations(&dir, &manifest)?;
    if rotations.is_empty() {
        r.update(&entities, &manifest.chunks, &Sources::default())?;
    } else {
        r.update_with_rotations(&entities, &rotations, &manifest.chunks, &Sources::default())?;
    }
    view.local_lights = manifest.lights.clone();
    if c.appearance.sun_angular_radius.is_none() {
        if let Some(deg) = manifest.sun_angular_radius_deg {
            view.sun_angular_radius_deg = deg as f32;
        }
    }
    if view.hi_z && !view.reference {
        r.capture(&view)?.verify()?;
    }
    let frame = r.capture(&view)?;
    frame.verify()?;
    let (files, extra_files) = frame.export_extended(&view, &c.out)?;
    let files: BTreeMap<_, _> = files;
    let messages = r.messages();
    save(
        &c.out,
        &json!({
            "adapter": r.adapter(),
            "revision": manifest.world_revision,
            "channels": files,
            "extra_channels": extra_files,
            "short_id_to_entity": frame.mapping,
            "camera": camera,
            "sun": view.sun.unwrap_or(manifest.sun_angle_deg),
            "appearance": c.appearance,
            "cluster_lod_error": view.cluster_lod_error,
            "shading_mode": view.shading_mode.as_str(),
            "fxaa": view.fxaa,
            "local_lights_enabled": view.local_lights_enabled,
            "local_lights_count": view.local_lights.len(),
            "soft_shadows": view.soft_shadows,
            "sun_angular_radius_deg": view.sun_angular_radius_deg,
            "local_shadows": view.local_shadows,
            "ibl_mode": view.ibl_mode.as_str(),
            "path": r.render_path(&view),
            "weather": view.weather,
            "weather_tick": c.weather_tick,
            "exposure": view.exposure,
            "environment": view.environment,
            "draws": frame.telemetry,
            "debug_messages": messages,
            "memory": r.memory()
        }),
        cli,
    )?;
    ensure!(messages.is_empty(), "DX12 diagnostics: {messages:?}");
    Ok(())
}
