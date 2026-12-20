//! Files in a published snapshot never depend on a mutable latest_revision pointer.
//! Render assets are owned by this snapshot and may be released independently.
use super::*;
use std::fs::File;
use vectis_protocol::{
    validate_id, validate_views, CameraCaptureRequest, CaptureAction, CaptureReport, FrozenInfo,
    ReplayInput, RunMode,
};
use vectis_supervisor::{
    load_snapshot,
    publication::{commit, stage_path},
};
use vectis_world::{
    asset_catalog_path, load_asset_catalog, sha256_hex, shared_geometry_path, shared_material_path,
    shared_texture_meta_path, shared_texture_pixels_path,
};

type Result<T> = std::result::Result<T, ProtocolError>;

fn io(e: std::io::Error) -> ProtocolError {
    ProtocolError::new(ErrorCode::IoError, e.to_string())
}
fn mismatch(why: impl Into<String>) -> ProtocolError {
    ProtocolError::new(ErrorCode::VerificationFailed, why)
}
fn invalid(why: impl Into<String>) -> ProtocolError {
    ProtocolError::new(ErrorCode::InvalidArgument, why)
}
fn gone() -> ProtocolError {
    ProtocolError::new(ErrorCode::RenderStateExpired,
    "render package is no longer retained. Use action=replay with the original world revision to create a new snapshot")
}
fn read(path: &Path) -> Result<Vec<u8>> {
    fs::read(path)
        .map_err(|e| ProtocolError::new(ErrorCode::IoError, format!("{}: {e}", path.display())))
}
fn save(path: &Path, bytes: &[u8]) -> Result<String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(io)?;
    }
    fs::write(path, bytes).map_err(io)?;
    Ok(sha256_hex(bytes))
}
fn json<T: serde::Serialize>(path: &Path, v: &T) -> Result<String> {
    save(
        path,
        &serde_json::to_vec(v).map_err(|e| mismatch(e.to_string()))?,
    )
}
fn checked(path: &Path, want: &str) -> Result<Vec<u8>> {
    let bytes = read(path)?;
    if sha256_hex(&bytes) != want {
        return Err(mismatch(format!(
            "frozen file digest mismatch: {}",
            path.display()
        )));
    }
    Ok(bytes)
}
fn worker_hash() -> Result<String> {
    Ok(sha256_hex(&read(&std::env::current_exe().map_err(io)?)?))
}
fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// A unique directory per actual child. An existing snapshot or another worker's
/// directory is never adopted or erased, including on validation failures.
pub(super) struct Stage(pub PathBuf);
impl Stage {
    pub fn new(root: &Path, run: &str, final_dir: &Path) -> Result<Self> {
        validate_id(run)?;
        if final_dir.try_exists().map_err(io)? {
            return Err(invalid(format!(
                "already published: {}",
                final_dir.display()
            )));
        }
        fs::create_dir_all(root).map_err(io)?;
        let path = stage_path(root, run, std::process::id());
        fs::create_dir(&path).map_err(io)?;
        Ok(Self(path))
    }
    pub fn publish(self, final_dir: &Path) -> Result<()> {
        commit()?;
        // Both snapshots and batches are nonempty directories. The rename cannot
        // replace an already published target, even if another process won the race.
        fs::rename(&self.0, final_dir).map_err(io)
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn normal(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty()
        || !path
            .components()
            .all(|p| matches!(p, std::path::Component::Normal(_)))
    {
        return Err(mismatch(format!("invalid package path {}", path.display())));
    }
    Ok(())
}
fn digest_id(s: &str) -> Result<()> {
    if s.len() != 64 || !s.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(mismatch("invalid asset digest"));
    }
    Ok(())
}

fn retain_render(
    root: &Path,
    req: &SessionRunRequest,
    world: &WorldManifest,
    entities: &[SnapshotEntityRecord],
) -> Result<String> {
    let pack = root.join("render");
    let build = &req.build_dir;
    let rev = &world.world_revision;
    let mut index = BTreeMap::<PathBuf, String>::new();
    let mut files = BTreeSet::new();
    let names = entities.iter().map(|e| &e.asset).collect::<BTreeSet<_>>();
    if asset_catalog_path(build, rev).is_file() {
        let cat = load_asset_catalog(build, rev)?;
        files.insert(asset_catalog_path(Path::new(""), rev));
        for name in &names {
            let a = cat
                .assets
                .get(*name)
                .ok_or_else(|| mismatch(format!("missing asset {name}")))?;
            digest_id(&a.geometry_hash)?;
            files.insert(shared_geometry_path(Path::new(""), &a.geometry_hash));
            for m in &a.submesh_materials {
                digest_id(m)?;
                files.insert(shared_material_path(Path::new(""), m));
            }
            for t in &a.texture_hashes {
                digest_id(t)?;
                files.insert(shared_texture_meta_path(Path::new(""), t));
                files.insert(shared_texture_pixels_path(Path::new(""), t));
            }
        }
    }
    for dep in &world.dependencies {
        match dep.kind.as_str() {
            "lod_geometry" if names.contains(&dep.name) => {
                digest_id(&dep.sha256)?;
                files.insert(shared_geometry_path(Path::new(""), &dep.sha256));
            }
            "shader_program" | "dxil" => {
                digest_id(&dep.sha256)?;
                let ext = if dep.kind == "dxil" { "dxil" } else { "json" };
                let path = Path::new("shared/shaders").join(format!("{}.{ext}", dep.sha256));
                if path != dep.path {
                    return Err(mismatch("shader binding mismatch"));
                }
                files.insert(path);
            }
            _ => {}
        }
    }
    // Page retention follows the geometry, including the far LOD. Iterate
    // separately so package contents never depend on manifest entry order.
    for dep in world
        .dependencies
        .iter()
        .filter(|d| d.kind == "meshlet_page")
    {
        let (geometry, page) = dep
            .name
            .split_once('.')
            .ok_or_else(|| mismatch("invalid meshlet page name"))?;
        digest_id(geometry)?;
        page.parse::<u32>()
            .map_err(|_| mismatch("invalid meshlet page index"))?;
        if !files.contains(&shared_geometry_path(Path::new(""), geometry)) {
            continue;
        }
        digest_id(&dep.sha256)?;
        let path = Path::new("shared/meshlets").join(format!("{}.vpage", dep.sha256));
        if path != dep.path {
            return Err(mismatch("meshlet page binding mismatch"));
        }
        index.insert(
            path.clone(),
            save(
                &pack.join(&path),
                &checked(&build.join(&path), &dep.sha256)?,
            )?,
        );
    }
    for p in files {
        normal(&p)?;
        index.insert(p.clone(), save(&pack.join(&p), &read(&build.join(&p))?)?);
    }
    // Freeze the pass source as well. Baked DXIL, where supplied, takes precedence.
    let box_shader = if let Some(dir) = &req.shader_dir {
        let path = dir.join("box_mrt.hlsl");
        read(&if path.is_file() {
            path
        } else {
            dir.join("m1/box_mrt.hlsl")
        })?
    } else {
        include_bytes!("../../../shaders/m1/box_mrt.hlsl").to_vec()
    };
    for (name, data) in [
        ("box_mrt.hlsl", box_shader.as_slice()),
        (
            "city.hlsl",
            &include_bytes!("../../../shaders/city.hlsl")[..],
        ),
        (
            "weather.hlsli",
            &include_bytes!("../../../shaders/weather.hlsli")[..],
        ),
        (
            "mesh.hlsli",
            &include_bytes!("../../../shaders/mesh.hlsli")[..],
        ),
        (
            "virtual_texture.hlsli",
            &include_bytes!("../../../shaders/virtual_texture.hlsli")[..],
        ),
        (
            "raytracing.hlsli",
            &include_bytes!("../../../shaders/raytracing.hlsli")[..],
        ),
        (
            "shadows.hlsli",
            &include_bytes!("../../../shaders/shadows.hlsli")[..],
        ),
        (
            "local_lights.hlsli",
            &include_bytes!("../../../shaders/local_lights.hlsli")[..],
        ),
    ] {
        index.insert(name.into(), save(&pack.join(name), data)?);
    }
    json(&pack.join("index.json"), &index)
}

pub(super) fn freeze(
    root: &Path,
    input: &ReplayInput,
    world: &WorldManifest,
    entities: &[SnapshotEntityRecord],
    chunks: &[ChunkCoord],
) -> Result<FrozenInfo> {
    let rev = &world.world_revision;
    validate_id(rev)?;
    let req = &input.session;
    if req.world_revision.as_ref().is_some_and(|s| s != rev) {
        return Err(mismatch("requested revision does not match manifest"));
    }
    let rev_dir = req.build_dir.join("revisions").join(rev);
    let bytes = read(&rev_dir.join("provenance.json"))?;
    let sources: vectis_world::ProvenanceIndex =
        serde_json::from_slice(&bytes).map_err(|e| mismatch(e.to_string()))?;
    if sources.world_revision != *rev {
        return Err(mismatch("provenance revision mismatch"));
    }
    let provenance_sha256 = save(&root.join("provenance.json"), &bytes)?;
    let manifest_sha256 = json(&root.join("manifest.json"), world)?;
    let render_index_sha256 = retain_render(root, req, world, entities)?;
    let mut pinned = input.clone();
    pinned.session.world_revision = Some(rev.clone());
    pinned.session.hold_before_publish_ready_file = None;
    pinned.session.hold_before_publish_ms = 0;
    let replay_sha256 = json(&root.join("replay.json"), &pinned)?;
    let commits_sha256 = if input.stream.is_some() {
        sha256_hex(&read(&root.join("stream-log.json"))?)
    } else {
        json(
            &root.join("commits.json"),
            &serde_json::json!({"tick":0,"commits":chunks}),
        )?
    };
    File::create(root.join("state.lock")).map_err(io)?;
    Ok(FrozenInfo {
        engine_version: env!("CARGO_PKG_VERSION").into(),
        worker_sha256: worker_hash()?,
        manifest_sha256,
        provenance_sha256,
        render_index_sha256,
        replay_sha256,
        commits_sha256,
        published_unix_ms: 0,
        expires_unix_ms: None,
    })
}

pub(super) fn set_lifetime(info: &mut FrozenInfo, seconds: Option<u64>) -> Result<()> {
    info.published_unix_ms = now();
    if let Some(s) = seconds {
        let expires = s
            .checked_mul(1000)
            .and_then(|d| now().checked_add(d))
            .filter(|_| s > 0)
            .ok_or_else(|| invalid("retention_secs must be positive and fit the timestamp"))?;
        info.expires_unix_ms = Some(expires);
    }
    Ok(())
}
fn open_replay(folder: &Path, snapshot: &SnapshotManifest) -> Result<ReplayInput> {
    let f = snapshot.timings_ms.frozen.as_ref().ok_or_else(gone)?;
    let input: ReplayInput =
        serde_json::from_slice(&checked(&folder.join("replay.json"), &f.replay_sha256)?)
            .map_err(|e| mismatch(e.to_string()))?;
    if input.session.world_revision.as_ref() != Some(&snapshot.world_revision)
        || input.session.target_tick != snapshot.tick
        || input.session.seed != snapshot.seed
        || input.session.weather.at_tick(snapshot.tick) != snapshot.timings_ms.weather
        || input.session.rendering != snapshot.timings_ms.rendering
        || input.session.physics != snapshot.timings_ms.physics
        || worker_hash()? != f.worker_sha256
    {
        return Err(mismatch(
            "pinned revision, simulation inputs or worker build mismatch",
        ));
    }
    Ok(input)
}

pub fn operate(run: &str, req: &CameraCaptureRequest) -> Result<WorkerPayload> {
    use CaptureAction::*;
    validate_id(run)?;
    validate_id(&req.snapshot_id)?;
    validate_views(&req.views)?;
    vectis_protocol::validate_v04_views(&req.views)?;
    vectis_protocol::validate_debug_flags(req.enable_debug_layer, req.enable_gbv)?;
    if req.action != Replay && req.replay_build_dir.is_some() {
        return Err(invalid("replay_build_dir requires action=replay"));
    }
    if req.action == Capture && req.views.is_empty() {
        return Err(invalid("capture requires at least one view"));
    }
    if matches!(req.action, Release | Expire) && !req.views.is_empty() {
        return Err(invalid("cannot render when releasing state"));
    }
    let dir = req.snapshot_root.join(&req.snapshot_id);
    let lock_path = dir.join("state.lock");
    if !lock_path.is_file() {
        load_snapshot(&req.snapshot_root, &req.snapshot_id)?;
        return Err(gone());
    }
    let lock = File::options()
        .read(true)
        .write(true)
        .open(lock_path)
        .map_err(io)?;
    // A release waits for all active readers. Process termination frees the OS lock.
    if matches!(req.action, Release | Expire) {
        lock.lock().map_err(io)?;
    } else {
        lock.lock_shared().map_err(io)?;
    }
    let snapshot = load_snapshot(&req.snapshot_root, &req.snapshot_id)?;
    if req
        .world_revision
        .as_ref()
        .is_some_and(|r| r != &snapshot.world_revision)
    {
        return Err(mismatch(
            "world_revision differs from the historical snapshot",
        ));
    }
    let pack = dir.join("render");
    let mut views = Vec::new();
    match req.action {
        Release | Expire => {
            commit()?;
            if pack.try_exists().map_err(io)? {
                fs::remove_dir_all(&pack).map_err(io)?;
            }
            if req.action == Expire {
                File::create_new(dir.join("expired")).map_err(io)?;
            }
        }
        Replay => {
            let mut input = open_replay(&dir, &snapshot)?;
            let f = snapshot.timings_ms.frozen.as_ref().ok_or_else(gone)?;
            let session = &mut input.session;
            if let Some(build) = &req.replay_build_dir {
                session.build_dir = build.clone();
            }
            session.snapshot_root = req.snapshot_root.clone();
            session.mode = RunMode::Replay;
            session.adapter = req.adapter.clone();
            session.enable_debug_layer = req.enable_debug_layer;
            session.enable_gbv = req.enable_gbv;
            if !req.views.is_empty() {
                session.views = req.views.clone();
            }
            let log = if let Some(config) = input.stream.as_mut() {
                config.mode = RunMode::Replay;
                let path = dir.join("stream-log.json");
                checked(&path, &f.commits_sha256)?;
                Some(path)
            } else {
                checked(&dir.join("commits.json"), &f.commits_sha256)?;
                None
            };
            let driving_track = super::load_driving_track_from_dir(&dir)?;
            let report = super::execute_session_run_with_track(
                run,
                &input,
                log.as_deref(),
                Some(&snapshot),
                driving_track.as_ref(),
            )?;
            return Ok(WorkerPayload::SessionRun {
                report: Box::new(report),
            });
        }
        Capture => {
            if !pack.is_dir() {
                return Err(gone());
            }
            let mut session = open_replay(&dir, &snapshot)?.session;
            let f = snapshot.timings_ms.frozen.as_ref().ok_or_else(gone)?;
            let world: WorldManifest =
                serde_json::from_slice(&checked(&dir.join("manifest.json"), &f.manifest_sha256)?)
                    .map_err(|e| mismatch(e.to_string()))?;
            let index: BTreeMap<PathBuf, String> =
                serde_json::from_slice(&checked(&pack.join("index.json"), &f.render_index_sha256)?)
                    .map_err(|e| mismatch(e.to_string()))?;
            for (p, digest) in index {
                normal(&p)?;
                checked(&pack.join(p), &digest)?;
            }
            session.views = req.views.clone();
            session.enable_debug_layer = req.enable_debug_layer;
            session.enable_gbv = req.enable_gbv;
            session.adapter = req.adapter.clone();
            let root = dir.join("captures");
            let dest = root.join(run);
            let stage = Stage::new(&root, run, &dest)?;
            let scene = RenderInput {
                manifest: &world,
                weather: snapshot.timings_ms.weather,
                entities: &snapshot.entities,
                rotations: &snapshot.timings_ms.entity_rotations,
                contacts: &snapshot.timings_ms.physics_contacts,
                resident_chunks: &snapshot.resident_chunks,
                snapshot_id: &snapshot.snapshot_id,
                pack: &pack,
            };
            views = render_views(run, &session, scene, &stage.0, &dest)?.view_manifests;
            json(&stage.0.join("views.json"), &views)?;
            vectis_supervisor::snapshot::ensure_live(&dir, &snapshot)?;
            stage.publish(&dest)?;
        }
    }
    Ok(WorkerPayload::CameraCapture {
        report: Box::new(CaptureReport {
            snapshot_id: snapshot.snapshot_id,
            world_revision: snapshot.world_revision,
            run_id: run.into(),
            tick: snapshot.tick,
            action: req.action,
            views,
        }),
    })
}
