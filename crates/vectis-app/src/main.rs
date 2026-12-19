//! Isolated `vectis-worker` executable managed by `vectis-supervisor`.
//!
//! Reads a JSON `WorkerRequest` from `--request`, executes the operation inside this
//! isolated OS process, and atomically publishes a JSON `WorkerResponse` to `--response`.
//! Logs go strictly to stderr so stdout remains clean.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use clap::Parser;
use vectis_math::ChunkCoord;
use vectis_protocol::{
    DiagnosticChannel, ErrorCode, ProtocolError, SessionRunReport, SessionRunRequest,
    SessionTimingsMs, SnapshotEntityRecord, SnapshotManifest, ViewManifest, WorkerPayload,
    WorkerRequest, WorkerResponse,
};
use vectis_spatial::run_spatial_query;
use vectis_streaming::simulation::{Dispatch, RunLog, Simulation};
use vectis_world::{
    compute_logic_hash, load_baked_chunk, load_world_manifest, validate_baked_chunk_header,
    BakedChunk, ChunkStaticInstance, DeterministicRng, SharedMeshResidency, WorldManifest,
};

#[derive(Debug, Parser)]
#[command(
    name = "vectis-worker",
    version,
    about = "Vectis isolated runtime worker"
)]
struct WorkerArgs {
    /// Path to JSON-encoded WorkerRequest.
    #[arg(long)]
    request: PathBuf,
    /// Path where the atomic JSON-encoded WorkerResponse will be published.
    #[arg(long)]
    response: PathBuf,
}

fn write_atomic_json(path: &Path, response: &WorkerResponse) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create response dir: {e}"))?;
        }
    }
    let bytes =
        serde_json::to_vec_pretty(response).map_err(|e| format!("serialize response: {e}"))?;
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, &bytes).map_err(|e| format!("write temp response: {e}"))?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename response into place: {e}")
    })
}

#[derive(Debug)]
struct LoadedSessionWorld {
    manifest: WorldManifest,
    resident_chunks: Vec<ChunkCoord>,
    entities: Vec<SnapshotEntityRecord>,
    mesh_residency: SharedMeshResidency,
}

impl LoadedSessionWorld {
    fn verify_all_entities_resident(&self) -> Result<(), ProtocolError> {
        for entity in &self.entities {
            if self.mesh_residency.get_mesh(&entity.mesh_hash).is_none() {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    format!(
                        "entity '{}' mesh '{}' missing from CPU mesh residency table",
                        entity.entity_id, entity.mesh_hash
                    ),
                ));
            }
        }
        Ok(())
    }
}

fn load_session_world(
    build_dir: &Path,
    world_revision: Option<&str>,
    load_chunks: Option<&[ChunkCoord]>,
    allow_backfill: bool,
) -> Result<LoadedSessionWorld, ProtocolError> {
    load_session_world_with_loader(
        build_dir,
        world_revision,
        load_chunks,
        allow_backfill,
        load_baked_chunk,
    )
}

fn load_session_world_with_loader<F>(
    build_dir: &Path,
    world_revision: Option<&str>,
    load_chunks: Option<&[ChunkCoord]>,
    allow_backfill: bool,
    mut load_chunk: F,
) -> Result<LoadedSessionWorld, ProtocolError>
where
    F: FnMut(&Path, &WorldManifest, ChunkCoord) -> Result<Option<BakedChunk>, ProtocolError>,
{
    let manifest = load_world_manifest(build_dir, world_revision)?;

    let mut resident_chunks: Vec<ChunkCoord> = match load_chunks {
        Some(explicit) => {
            let set: BTreeSet<ChunkCoord> = explicit.iter().copied().collect();
            set.into_iter().collect()
        }
        None => manifest.chunks.clone(),
    };
    resident_chunks.sort();
    resident_chunks.dedup();

    let resident_set: BTreeSet<ChunkCoord> = resident_chunks.iter().copied().collect();

    // Pass 1: Load each requested resident `.vchunk` at most once and merge external
    // backfill requests by non-resident `primary_chunk`.
    let mut entity_map: BTreeMap<String, SnapshotEntityRecord> = BTreeMap::new();
    let mut loaded_resident_chunks: Vec<BakedChunk> = Vec::with_capacity(resident_chunks.len());
    let mut pending_backfill: BTreeMap<ChunkCoord, BTreeSet<String>> = BTreeMap::new();

    for &chunk in &resident_chunks {
        if let Some(baked) = load_chunk(build_dir, &manifest, chunk)? {
            if baked.chunk != chunk {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    format!(
                        "baked chunk file for {chunk} actually declares chunk {}",
                        baked.chunk
                    ),
                ));
            }
            for inst in &baked.instances {
                entity_map
                    .entry(inst.entity_id.clone())
                    .or_insert_with(|| inst.to_snapshot_record());
            }
            if allow_backfill {
                for xref in &baked.external_refs {
                    if !resident_set.contains(&xref.primary_chunk) {
                        pending_backfill
                            .entry(xref.primary_chunk)
                            .or_default()
                            .insert(xref.entity_id.clone());
                    }
                }
            }
            loaded_resident_chunks.push(baked);
        }
    }

    // Pass 2: Load each referenced non-resident primary chunk at most once and retain
    // only the matched backfilled instances (dropping all unrelated instances).
    let mut backfilled_instances: BTreeMap<ChunkCoord, BTreeMap<String, ChunkStaticInstance>> =
        BTreeMap::new();
    for (primary_chunk, wanted_ids) in pending_backfill {
        let remaining_ids: BTreeSet<String> = wanted_ids
            .into_iter()
            .filter(|id| !entity_map.contains_key(id))
            .collect();
        if remaining_ids.is_empty() {
            continue;
        }
        if let Some(primary_baked) = load_chunk(build_dir, &manifest, primary_chunk)? {
            if primary_baked.chunk != primary_chunk {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    format!(
                        "baked chunk file for {primary_chunk} actually declares chunk {}",
                        primary_baked.chunk
                    ),
                ));
            }
            validate_baked_chunk_header(&manifest, &primary_baked)?;
            for inst in primary_baked.instances {
                if remaining_ids.contains(&inst.entity_id)
                    && !entity_map.contains_key(&inst.entity_id)
                {
                    if inst.home_chunk != primary_chunk {
                        return Err(ProtocolError::new(
                            ErrorCode::VerificationFailed,
                            format!(
                                "backfilled instance '{}' in chunk {primary_chunk} declares mismatched home_chunk {}",
                                inst.entity_id, inst.home_chunk
                            ),
                        ));
                    }
                    entity_map.insert(inst.entity_id.clone(), inst.to_snapshot_record());
                    backfilled_instances
                        .entry(primary_chunk)
                        .or_default()
                        .insert(inst.entity_id.clone(), inst);
                }
            }
        }
    }

    // Pass 3: Each referencing chunk needs a lease of its own, even when the
    // primary is already resident and did not require another read.
    let primaries: BTreeMap<_, _> = loaded_resident_chunks
        .iter()
        .flat_map(|chunk| &chunk.instances)
        .chain(
            backfilled_instances
                .values()
                .flat_map(|values| values.values()),
        )
        .map(|inst| ((inst.home_chunk, inst.entity_id.as_str()), inst))
        .collect();
    let mut backfilled_by_resident: BTreeMap<ChunkCoord, Vec<&ChunkStaticInstance>> =
        BTreeMap::new();
    if allow_backfill {
        for baked in &loaded_resident_chunks {
            let mut seen_refs: BTreeSet<(ChunkCoord, &str)> = BTreeSet::new();
            let mut refs_for_chunk: Vec<&ChunkStaticInstance> = Vec::new();
            for xref in &baked.external_refs {
                if seen_refs.insert((xref.primary_chunk, xref.entity_id.as_str())) {
                    let inst = primaries
                        .get(&(xref.primary_chunk, xref.entity_id.as_str()))
                        .ok_or_else(|| {
                            ProtocolError::new(
                                ErrorCode::VerificationFailed,
                                format!(
                                    "missing primary {} for chunk {}",
                                    xref.entity_id, baked.chunk
                                ),
                            )
                        })?;
                    refs_for_chunk.push(*inst);
                }
            }
            if !refs_for_chunk.is_empty() {
                backfilled_by_resident.insert(baked.chunk, refs_for_chunk);
            }
        }
    }

    let mut mesh_residency = SharedMeshResidency::new();
    let chunk_inputs = loaded_resident_chunks.iter().map(|baked| {
        let extra: &[&ChunkStaticInstance] = backfilled_by_resident
            .get(&baked.chunk)
            .map(Vec::as_slice)
            .unwrap_or_default();
        (baked, extra.iter().copied())
    });
    mesh_residency.acquire_baked_chunks_with_backfill(build_dir, &manifest, chunk_inputs)?;

    let entities: Vec<SnapshotEntityRecord> = entity_map.into_values().collect();
    let loaded = LoadedSessionWorld {
        manifest,
        resident_chunks,
        entities,
        mesh_residency,
    };
    loaded.verify_all_entities_resident()?;
    Ok(loaded)
}

mod history;
use vectis_protocol::ReplayInput;

fn execute_session_run(
    run_id: &str,
    input: &ReplayInput,
    replay_path: Option<&Path>,
    expected: Option<&SnapshotManifest>,
) -> Result<SessionRunReport, ProtocolError> {
    let req = &input.session;
    let stream = input.stream.as_ref().map(|config| (config, replay_path));
    vectis_protocol::validate_views(&req.views)?;
    req.weather.validate()?;
    req.rendering.validate()?;
    if let Some(revision) = &req.world_revision {
        vectis_protocol::validate_id(revision)?;
    }
    let total_start = Instant::now();
    vectis_protocol::validate_debug_flags(req.enable_debug_layer, req.enable_gbv)?;
    // Weather is sampled once per tick, independently of I/O order and GPU
    // latency. It is a visual property and does not affect simulation hashes.
    let mut timings = SessionTimingsMs {
        weather: req.weather.at_tick(req.target_tick),
        rendering: req.rendering,
        ..Default::default()
    };

    // 1. Load published immutable WorldManifest, requested chunks, merged cross-chunk backfills,
    // and register only required shared meshes into the CPU residency table.
    let load_start = Instant::now();
    let mut streaming = None;
    let mut static_residency = None;
    let (manifest, resident_chunks, entities, logic_hash) =
        if let Some((config, replay_path)) = stream {
            if req.target_tick == 0
                || (config.track.len() as u64) < req.target_tick
                || req.mode != config.mode
                || req.seed != config.seed
                || req.load_chunks.is_some()
            {
                return Err(ProtocolError::new(
                    ErrorCode::InvalidArgument,
                    "inconsistent streaming request",
                ));
            }
            let world = load_world_manifest(&req.build_dir, req.world_revision.as_deref())?;
            let mut log: Option<RunLog> = replay_path
                .map(|path| {
                    let raw = fs::read(path)
                        .map_err(|e| ProtocolError::new(ErrorCode::IoError, e.to_string()))?;
                    serde_json::from_slice(&raw)
                        .map_err(|e| ProtocolError::new(ErrorCode::InvalidArgument, e.to_string()))
                })
                .transpose()?;
            // Preserve the submitted input in replay.json. Simulate only the requested
            // prefix, accepting either a matching full log or its exact captured prefix.
            let mut prefix;
            let config = if config.track.len() as u64 > req.target_tick {
                let end = req.target_tick as usize;
                if let Some(source) = log.as_mut().filter(|l| l.ticks.len() == config.track.len()) {
                    if source
                        .ticks
                        .iter()
                        .zip(&config.track)
                        .enumerate()
                        .any(|(i, (t, p))| t.tick != i as u64 + 1 || t.camera != *p)
                    {
                        return Err(ProtocolError::new(
                            ErrorCode::VerificationFailed,
                            "replay track differs from supplied input",
                        ));
                    }
                    source.ticks.truncate(end);
                }
                prefix = config.clone();
                prefix.track.truncate(end);
                &prefix
            } else {
                config
            };
            let mut sim = Simulation::new(&req.build_dir, &world, config, 3)
                .map_err(|e| ProtocolError::new(ErrorCode::InvalidArgument, e))?;
            timings.load_world_ms = load_start.elapsed().as_millis() as u64;
            let sim_start = Instant::now();
            sim.execute(&world, config, Dispatch::ByDistance, log.as_ref())
                .map_err(|e| ProtocolError::new(ErrorCode::VerificationFailed, e))?;
            let chunks = sim.scheduler.visible().keys().copied().collect();
            let entities = sim.scheduler.entities();
            let hash = sim.log.ticks.last().expect("nonempty track").hash.clone();
            streaming = Some(sim);
            timings.simulate_ms = sim_start.elapsed().as_millis() as u64;
            (world, chunks, entities, hash)
        } else {
            let loaded = load_session_world(
                &req.build_dir,
                req.world_revision.as_deref(),
                req.load_chunks.as_deref(),
                req.allow_backfill,
            )?;
            timings.load_world_ms = load_start.elapsed().as_millis() as u64;
            let sim_start = Instant::now();
            let mut rng = DeterministicRng::from_seed(req.seed);
            for _ in 0..req.target_tick {
                rng.next_u64();
            }
            let hash = compute_logic_hash(
                req.target_tick,
                rng.state(),
                loaded.manifest.chunk_size,
                loaded.manifest.sun_angle_deg,
                &loaded.resident_chunks,
                &loaded.entities,
            );
            timings.simulate_ms = sim_start.elapsed().as_millis() as u64;
            static_residency = Some(loaded.mesh_residency);
            (
                loaded.manifest,
                loaded.resident_chunks,
                loaded.entities,
                hash,
            )
        };

    // 3. Prepare staging directory for atomic immutable snapshot publication.
    let snapshot_id = format!("snap-{run_id}-t{}", req.target_tick);
    let final_dir = req.snapshot_root.join(&snapshot_id);
    let stage = history::Stage::new(&req.snapshot_root, run_id, &final_dir)?;
    let staging_dir = &stage.0;
    if let Some(sim) = &streaming {
        for (file, value) in [
            ("stream-log.json", serde_json::to_vec(&sim.log)),
            (
                "stream-events.json",
                serde_json::to_vec(&sim.scheduler.events),
            ),
        ] {
            fs::write(
                staging_dir.join(file),
                value.map_err(|e| ProtocolError::new(ErrorCode::InternalError, e.to_string()))?,
            )
            .map_err(|e| ProtocolError::new(ErrorCode::IoError, e.to_string()))?;
        }
    }

    let mut frozen = history::freeze(staging_dir, input, &manifest, &entities, &resident_chunks)?;
    if let Some(original) = expected {
        let old =
            original.timings_ms.frozen.as_ref().ok_or_else(|| {
                ProtocolError::new(ErrorCode::RenderStateExpired, "legacy snapshot")
            })?;
        if original.world_revision != manifest.world_revision
            || original.logic_hash != logic_hash
            || original.timings_ms.weather != timings.weather
            || original.timings_ms.rendering != timings.rendering
            || original.tick != req.target_tick
            || original.resident_chunks != resident_chunks
            || old.manifest_sha256 != frozen.manifest_sha256
            || old.provenance_sha256 != frozen.provenance_sha256
            || old.render_index_sha256 != frozen.render_index_sha256
            || old.worker_sha256 != frozen.worker_sha256
        {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                "replay does not reproduce the pinned revision, build, inputs and logical state",
            ));
        }
    }
    let render_start = Instant::now();
    let scene = RenderInput {
        manifest: &manifest,
        weather: timings.weather,
        entities: &entities,
        resident_chunks: &resident_chunks,
        snapshot_id: &snapshot_id,
        pack: &staging_dir.join("render"),
    };
    let Rendered {
        view_manifests,
        adapter_info,
        dxc_info,
        debug_layer_messages,
    } = render_views(run_id, req, scene, staging_dir, &final_dir)?;
    timings.render_readback_ms = render_start.elapsed().as_millis() as u64;

    // 6. Assemble frozen SnapshotManifest and optional inline spatial query.
    timings.spatial_dependencies = Some(vectis_world::stream_index::missing_dependencies(
        &req.build_dir,
        &manifest,
        &resident_chunks,
        &entities,
    )?);
    let mut snapshot = SnapshotManifest {
        snapshot_id: snapshot_id.clone(),
        world_revision: manifest.world_revision.clone(),
        run_id: run_id.to_string(),
        mode: req.mode,
        seed: req.seed,
        tick: req.target_tick,
        logic_hash,
        build_dir: req.build_dir.clone(),
        chunk_size: manifest.chunk_size,
        all_world_chunks: manifest.chunks.clone(),
        resident_chunks,
        sun_angle_deg: manifest.sun_angle_deg,
        entities,
        views: view_manifests,
        adapter: adapter_info,
        dxc: dxc_info,
        debug_layer_messages,
        timings_ms: timings,
    };

    let query_start = Instant::now();
    let spatial_result = if let Some(ref sq) = req.spatial_query {
        Some(run_spatial_query(&snapshot, sq)?)
    } else {
        None
    };
    snapshot.timings_ms.spatial_query_ms = query_start.elapsed().as_millis() as u64;

    // 7. Atomically publish immutable snapshot directory (`staging -> final`).
    let pub_start = Instant::now();
    fs::write(
        staging_dir.join("query.json"),
        serde_json::to_vec(&spatial_result)
            .map_err(|e| ProtocolError::new(ErrorCode::InternalError, e.to_string()))?,
    )
    .map_err(|e| ProtocolError::new(ErrorCode::IoError, e.to_string()))?;
    history::set_lifetime(&mut frozen, input.retention_secs)?;
    snapshot.timings_ms.frozen = Some(frozen);
    snapshot.timings_ms.publish_ms = pub_start.elapsed().as_millis() as u64;
    snapshot.timings_ms.total_worker_ms = total_start.elapsed().as_millis() as u64;

    let snap_bytes = serde_json::to_vec_pretty(&snapshot).map_err(|e| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("serialize snapshot manifest failed: {e}"),
        )
    })?;
    fs::write(staging_dir.join("snapshot.json"), snap_bytes).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("write snapshot.json failed: {e}"),
        )
    })?;

    // Optional kill-before-publish hook for exception testing.
    if let Some(ref ready_file) = req.hold_before_publish_ready_file {
        if let Some(parent) = ready_file.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(ready_file, format!("{}:{snapshot_id}", std::process::id())).map_err(|e| {
            ProtocolError::new(ErrorCode::IoError, format!("write ready file failed: {e}"))
        })?;
        thread::sleep(Duration::from_millis(req.hold_before_publish_ms.max(100)));
    }

    stage.publish(&final_dir)?;

    // Leases cover simulation, rendering, spatial queries and the publication barrier.
    drop((static_residency, streaming));
    Ok(SessionRunReport {
        snapshot,
        spatial_result,
    })
}

struct Rendered {
    view_manifests: Vec<ViewManifest>,
    adapter_info: Option<vectis_protocol::AdapterInfo>,
    dxc_info: Option<vectis_protocol::DxcToolInfo>,
    debug_layer_messages: Vec<String>,
}
struct RenderInput<'a> {
    manifest: &'a WorldManifest,
    weather: vectis_protocol::Weather,
    entities: &'a [SnapshotEntityRecord],
    resident_chunks: &'a [ChunkCoord],
    snapshot_id: &'a str,
    pack: &'a Path,
}
fn render_views(
    run_id: &str,
    req: &SessionRunRequest,
    scene: RenderInput<'_>,
    staging_dir: &Path,
    final_dir: &Path,
) -> Result<Rendered, ProtocolError> {
    let RenderInput {
        manifest,
        weather,
        entities,
        resident_chunks,
        snapshot_id,
        pack,
    } = scene;
    let token = vectis_world::sha256_hex(format!("{snapshot_id}/{run_id}").as_bytes());
    let make_id = |idx: usize| format!("view-{idx:02}-{}", &token[..24]);
    let mut view_manifests = Vec::new();
    let mut adapter_info = None;
    let mut dxc_info = None;
    let mut debug_layer_messages = Vec::new();

    if !req.views.is_empty() {
        #[cfg(windows)]
        {
            let options = req.rendering;
            let use_scene = !options.is_default()
                || (weather.enabled && weather.coverage > 0.)
                || entities.iter().any(|e| e.asset.ends_with(".gltf"))
                || req.views.iter().any(|v| {
                    v.channels
                        .iter()
                        .any(|c| !matches!(c, DiagnosticChannel::Rgb | DiagnosticChannel::EntityId))
                });
            if use_scene {
                use vectis_render::scene::{Library, Sources};
                use vectis_rhi_dx12::city::{protocol_error, Renderer, View};
                let library = Library::open(pack, manifest).map_err(protocol_error)?;
                let mut renderer = Renderer::with_shader(
                    library,
                    &req.adapter,
                    req.enable_debug_layer,
                    req.enable_gbv,
                    u64::MAX,
                    pack.join("city.hlsl"),
                )
                .map_err(protocol_error)?;
                renderer
                    .update(entities, resident_chunks, &Sources::default())
                    .map_err(protocol_error)?;
                for (idx, v) in req.views.iter().enumerate() {
                    let vid = make_id(idx);
                    let stage = staging_dir.join("views").join(&vid);
                    let dest = final_dir.join("views").join(&vid);
                    let mut view = View::new(v.width, v.height, v.camera);
                    view.weather = weather;
                    view.apply_options(options);
                    view.channels = v.channels.iter().copied().collect();
                    let frame = renderer.capture(&view).map_err(protocol_error)?;
                    frame.verify().map_err(|e| {
                        ProtocolError::new(ErrorCode::VerificationFailed, e.to_string())
                    })?;
                    let files = frame.export(&view, &stage).map_err(protocol_error)?;
                    view_manifests.push(ViewManifest {
                        render_path: Some(serde_json::json!(renderer.render_path(&view))),
                        view_id: vid,
                        name: v.name.clone(),
                        snapshot_id: snapshot_id.to_owned(),
                        width: v.width,
                        height: v.height,
                        camera: v.camera,
                        channels: files
                            .into_iter()
                            .map(|(ch, file)| (ch, dest.join(file)))
                            .collect(),
                        short_id_to_entity: frame
                            .mapping
                            .into_iter()
                            .map(|(k, v)| (k.to_string(), v))
                            .collect(),
                    });
                }
                adapter_info = Some(renderer.adapter().clone());
                dxc_info = Some(renderer.dxc().clone());
                debug_layer_messages = renderer.messages();
                if !debug_layer_messages.is_empty() {
                    return Err(ProtocolError::new(
                        ErrorCode::VerificationFailed,
                        format!("DX12 diagnostics: {debug_layer_messages:?}"),
                    ));
                }
            } else {
                let mut mrt_specs = Vec::with_capacity(req.views.len());
                let mut view_ids = Vec::with_capacity(req.views.len());
                for (idx, v) in req.views.iter().enumerate() {
                    let vid = make_id(idx);
                    let stage_vdir = staging_dir.join("views").join(&vid);
                    fs::create_dir_all(&stage_vdir).map_err(|e| {
                        ProtocolError::new(
                            ErrorCode::IoError,
                            format!("create view dir failed: {e}"),
                        )
                    })?;

                    let want_rgb = v.channels.contains(&DiagnosticChannel::Rgb);
                    let want_id = v.channels.contains(&DiagnosticChannel::EntityId);

                    mrt_specs.push(vectis_rhi_dx12::MrtViewSpec {
                        name: v.name.clone(),
                        width: v.width,
                        height: v.height,
                        camera: v.camera,
                        rgb_png_out: want_rgb.then(|| stage_vdir.join("rgb.png")),
                        entity_id_u32_out: want_id.then(|| stage_vdir.join("entity_id.u32")),
                    });
                    view_ids.push(vid);
                }

                let scene = vectis_rhi_dx12::MrtRenderScene {
                    adapter: &req.adapter,
                    enable_debug_layer: req.enable_debug_layer,
                    enable_gbv: req.enable_gbv,
                    shader_dir: Some(pack),
                    chunk_size: manifest.chunk_size,
                    sun_angle_deg: manifest.sun_angle_deg,
                    entities,
                };

                let bound = if req.shader_dir.is_none() {
                    vectis_baker::load_m1_shaders(pack, manifest)?
                } else {
                    None
                };
                let batch = if let Some((dxc, vs, ps)) = bound {
                    vectis_rhi_dx12::render_m1_mrt_views_with_dxil(
                        &scene, &mrt_specs, dxc, &vs, &ps,
                    )?
                } else {
                    vectis_rhi_dx12::render_m1_mrt_views(&scene, &mrt_specs)?
                };
                adapter_info = Some(batch.adapter);
                dxc_info = Some(batch.dxc);
                debug_layer_messages = batch.debug_layer_messages;

                for ((vreq, vid), vout) in req.views.iter().zip(view_ids).zip(batch.views) {
                    let final_vdir = final_dir.join("views").join(&vid);
                    let mut channels = BTreeMap::new();
                    if vreq.channels.contains(&DiagnosticChannel::Rgb) {
                        channels.insert(DiagnosticChannel::Rgb, final_vdir.join("rgb.png"));
                    }
                    if vreq.channels.contains(&DiagnosticChannel::EntityId) {
                        channels.insert(
                            DiagnosticChannel::EntityId,
                            final_vdir.join("entity_id.u32"),
                        );
                    }

                    view_manifests.push(ViewManifest {
                        render_path: None,
                        view_id: vid,
                        name: vout.name,
                        snapshot_id: snapshot_id.to_owned(),
                        width: vout.width,
                        height: vout.height,
                        camera: vreq.camera,
                        channels,
                        short_id_to_entity: vout
                            .short_id_to_entity
                            .into_iter()
                            .map(|(k, v)| (k.to_string(), v))
                            .collect(),
                    });
                }
            }
        }
        #[cfg(not(windows))]
        {
            return Err(ProtocolError::new(
                ErrorCode::UnsupportedDevice,
                "DX12 offscreen view rendering requires Windows",
            ));
        }
    }

    Ok(Rendered {
        view_manifests,
        adapter_info,
        dxc_info,
        debug_layer_messages,
    })
}

fn respond(run_id: String, result: Result<WorkerPayload, ProtocolError>) -> WorkerResponse {
    match result {
        Ok(payload) => WorkerResponse::success(run_id, payload),
        Err(e) => WorkerResponse::failure(run_id, e),
    }
}
fn dispatch(req: WorkerRequest) -> WorkerResponse {
    let run_id = req.run_id().to_string();

    match req {
        WorkerRequest::Ping { .. } => WorkerResponse::success(
            run_id,
            WorkerPayload::Pong {
                worker_pid: std::process::id(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
        ),
        WorkerRequest::ListAdapters {
            probe_capabilities,
            enable_debug_layer,
            ..
        } => {
            #[cfg(windows)]
            {
                let dxc = vectis_rhi_dx12::discover_dxc().ok();
                match vectis_rhi_dx12::enumerate_adapters(
                    probe_capabilities,
                    dxc.as_ref(),
                    enable_debug_layer,
                ) {
                    Ok(adapters) => {
                        WorkerResponse::success(run_id, WorkerPayload::Adapters { dxc, adapters })
                    }
                    Err(err) => WorkerResponse::failure(run_id, err),
                }
            }
            #[cfg(not(windows))]
            {
                let _ = (probe_capabilities, enable_debug_layer);
                WorkerResponse::failure(
                    run_id,
                    ProtocolError::new(
                        ErrorCode::UnsupportedDevice,
                        "DX12 adapter enumeration requires Windows",
                    ),
                )
            }
        }
        WorkerRequest::RenderTriangle { request, .. } => {
            if let Err(e) = vectis_protocol::validate_debug_flags(
                request.enable_debug_layer,
                request.enable_gbv,
            ) {
                return WorkerResponse::failure(run_id, e);
            }
            #[cfg(windows)]
            {
                match vectis_rhi_dx12::render_m0_triangle(&run_id, &request) {
                    Ok(report) => WorkerResponse::success(
                        run_id,
                        WorkerPayload::RenderTriangle {
                            report: Box::new(report),
                        },
                    ),
                    Err(err) => WorkerResponse::failure(run_id, err),
                }
            }
            #[cfg(not(windows))]
            {
                let _ = request;
                WorkerResponse::failure(
                    run_id,
                    ProtocolError::new(
                        ErrorCode::UnsupportedDevice,
                        "DX12 offscreen rendering requires Windows",
                    ),
                )
            }
        }
        WorkerRequest::SessionJob {
            input, replay_log, ..
        } => respond(
            run_id.clone(),
            execute_session_run(&run_id, &input, replay_log.as_deref(), None).map(|report| {
                WorkerPayload::SessionRun {
                    report: Box::new(report),
                }
            }),
        ),
        WorkerRequest::CameraCapture { request, .. } => {
            respond(run_id.clone(), history::operate(&run_id, &request))
        }
        WorkerRequest::Build { request, .. } => respond(
            run_id,
            vectis_baker::build_with_publish_guard(
                &request,
                &Default::default(),
                vectis_supervisor::publication::commit,
            )
            .map(|report| WorkerPayload::Build {
                report: Box::new(report),
            }),
        ),
        WorkerRequest::SessionRun { request, .. } => {
            match execute_session_run(
                &run_id,
                &ReplayInput {
                    session: *request,
                    stream: None,
                    retention_secs: None,
                },
                None,
                None,
            ) {
                Ok(report) => WorkerResponse::success(
                    run_id,
                    WorkerPayload::SessionRun {
                        report: Box::new(report),
                    },
                ),
                Err(err) => WorkerResponse::failure(run_id, err),
            }
        }
        WorkerRequest::StreamRun {
            ref request,
            ref config,
            ..
        } if config.track.len() as u64 != request.target_tick => WorkerResponse::failure(
            run_id,
            ProtocolError::new(ErrorCode::InvalidArgument, "inconsistent streaming request"),
        ),
        WorkerRequest::StreamRun {
            request,
            config,
            replay_log,
            ..
        } => match execute_session_run(
            &run_id,
            &ReplayInput {
                session: *request,
                stream: Some(*config),
                retention_secs: None,
            },
            replay_log.as_deref(),
            None,
        ) {
            Ok(report) => WorkerResponse::success(
                run_id,
                WorkerPayload::SessionRun {
                    report: Box::new(report),
                },
            ),
            Err(err) => WorkerResponse::failure(run_id, err),
        },
        WorkerRequest::HoldForKill {
            ready_file,
            staging_artifact,
            duration_ms,
            ..
        } => {
            if let Some(ref staging) = staging_artifact {
                if let Some(parent) = staging.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let _ = fs::write(staging, b"INCOMPLETE_UNPUBLISHED_SNAPSHOT");
            }
            if let Some(parent) = ready_file.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Err(e) = fs::write(&ready_file, format!("{}", std::process::id())) {
                return WorkerResponse::failure(
                    run_id,
                    ProtocolError::new(ErrorCode::IoError, format!("write ready_file failed: {e}")),
                );
            }
            thread::sleep(Duration::from_millis(duration_ms));
            WorkerResponse::success(
                run_id,
                WorkerPayload::HoldCompleted {
                    worker_pid: std::process::id(),
                },
            )
        }
    }
}

fn main() -> ExitCode {
    if std::env::var_os(vectis_supervisor::publication::START_GATE).is_some() {
        use std::io::Read as _;
        let mut start = [0];
        if std::io::stdin().read_exact(&mut start).is_err() || start != [1] {
            return ExitCode::FAILURE;
        }
    }
    let args = WorkerArgs::parse();

    let raw = match fs::read_to_string(&args.request) {
        Ok(s) => s,
        Err(e) => {
            let resp = WorkerResponse::failure(
                "unknown",
                ProtocolError::new(
                    ErrorCode::IoError,
                    format!(
                        "failed to read worker request {}: {e}",
                        args.request.display()
                    ),
                ),
            );
            let _ = write_atomic_json(&args.response, &resp);
            return ExitCode::from(2);
        }
    };

    let req: WorkerRequest = match serde_json::from_str(&raw) {
        Ok(r) => r,
        Err(e) => {
            let resp = WorkerResponse::failure(
                "unknown",
                ProtocolError::new(
                    ErrorCode::InvalidArgument,
                    format!("invalid worker request JSON: {e}"),
                ),
            );
            let _ = write_atomic_json(&args.response, &resp);
            return ExitCode::from(2);
        }
    };

    let resp = dispatch(req);
    let ok = resp.ok;
    if let Err(e) = write_atomic_json(&args.response, &resp) {
        eprintln!("vectis-worker fatal: {e}");
        return ExitCode::from(3);
    }

    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vectis_baker::build_world;
    use vectis_protocol::WorldBuildRequest;
    use vectis_world::{
        chunk_key, compute_shared_mesh_bytes, compute_shared_mesh_hash, shared_mesh_path,
        ChunkResidencyKey, DependencyEntry, SharedMeshAsset,
    };

    fn temp_worker_test_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("vectis_worker_unit_{}_{}", std::process::id(), tag));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn bake_kdl_world(root: &Path, base_layer_kdl: &str) -> (PathBuf, WorldManifest) {
        let src_dir = root.join("src");
        let build_dir = root.join("build");
        fs::create_dir_all(src_dir.join("layers")).unwrap();

        let world_file = src_dir.join("world.vworld");
        let base_layer = src_dir.join("layers").join("base.vlayer");
        fs::write(
            &world_file,
            r#"
schema_version 1
chunk_size 256.0
units "meters"
lighting {
    sun_angle azimuth=35.0 elevation=55.0
}
layers {
    layer "base" path="layers/base.vlayer"
}
"#,
        )
        .unwrap();
        fs::write(&base_layer, base_layer_kdl).unwrap();

        let report = build_world(&WorldBuildRequest {
            world_file,
            build_dir: build_dir.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .expect("bake test world");
        let manifest = load_world_manifest(&build_dir, Some(&report.world_revision))
            .expect("load baked manifest");
        (build_dir, manifest)
    }

    fn make_custom_mesh(asset_id: &str, scale: f32, extra_tri: bool) -> SharedMeshAsset {
        let mut vertices = vec![
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [scale, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, scale, 0.0, 1.0, 0.0],
        ];
        let mut indices = vec![0, 1, 2];
        if extra_tri {
            vertices.push([0.0, scale, 0.0, 0.0, 0.0, 1.0]);
            indices.extend_from_slice(&[0, 1, 3]);
        }
        let mesh_hash = compute_shared_mesh_hash(&vertices, &indices);
        SharedMeshAsset {
            mesh_hash,
            asset_id: asset_id.to_string(),
            vertex_count: vertices.len() as u32,
            index_count: indices.len() as u32,
            vertices,
            indices,
        }
    }

    fn write_mesh_file(build_dir: &Path, file_hash: &str, mesh: &SharedMeshAsset) {
        let path = shared_mesh_path(build_dir, file_hash);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, serde_json::to_vec_pretty(mesh).unwrap()).unwrap();
    }

    fn update_manifest_asset_hash(manifest: &mut WorldManifest, asset_id: &str, mesh_hash: &str) {
        manifest
            .shared_meshes
            .insert(asset_id.to_string(), mesh_hash.to_string());
        manifest
            .dependencies
            .retain(|d| !(d.kind == "shared_mesh" && d.name == asset_id));
        manifest.dependencies.push(DependencyEntry {
            kind: "shared_mesh".to_string(),
            name: asset_id.to_string(),
            path: PathBuf::from("shared")
                .join("meshes")
                .join(format!("{mesh_hash}.vmesh")),
            sha256: mesh_hash.to_string(),
        });
    }

    fn save_manifest(build_dir: &Path, manifest: &WorldManifest) {
        let path = build_dir
            .join("revisions")
            .join(&manifest.world_revision)
            .join("manifest.json");
        fs::write(path, serde_json::to_vec_pretty(manifest).unwrap()).unwrap();
    }

    fn save_chunk(build_dir: &Path, manifest: &WorldManifest, baked: &BakedChunk) {
        let rel = manifest
            .chunk_files
            .get(&chunk_key(baked.chunk))
            .expect("chunk file path in manifest");
        fs::write(
            build_dir.join(rel),
            serde_json::to_vec_pretty(baked).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn m2_resident_primary_independent_leases() {
        let root = temp_worker_test_dir("resident_crossing");
        let (build, manifest) = bake_kdl_world(
            &root,
            r#"schema_version 1
entity "bridge" {
    asset "builtin:box"
    position x=255.0 y=1.0 z=50.0
    half_extents x=3.0 y=1.0 z=1.0
}
"#,
        );
        let a = ChunkCoord::new(0, 0);
        let b = ChunkCoord::new(1, 0);
        let mut loaded = load_session_world(&build, None, Some(&[a, b]), true).unwrap();
        let key = &loaded.entities[0].mesh_hash;
        let table = &mut loaded.mesh_residency;
        assert_eq!(table.mesh_holder_count(key), 2);
        assert_eq!(table.stats().disk_load_count, 1);
        table.release_chunk(&manifest.world_revision, a);
        assert!(table.get_mesh(key).is_some());
        assert_eq!(table.mesh_holder_count(key), 1);
        table.release_chunk(&manifest.world_revision, b);
        assert_eq!(table.stats().resident_total_bytes, 0);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn session_backfill_merges_primary_chunk_once_for_many_crossing_entities() {
        let root = temp_worker_test_dir("multi_entity_backfill");
        let mut layer = String::from("schema_version 1\n");
        for idx in 0..12 {
            let z = 16.0 + (idx as f64) * 16.0;
            layer.push_str(&format!(
                r#"
entity "bridge_{idx:02}" {{
    asset "builtin:box"
    position x=255.0 y=4.0 z={z:.1}
    half_extents x=3.0 y=4.0 z=1.0
}}
"#
            ));
        }
        for idx in 0..3 {
            let z = 20.0 + (idx as f64) * 20.0;
            layer.push_str(&format!(
                r#"
entity "local_a_{idx}" {{
    asset "builtin:box"
    position x=40.0 y=4.0 z={z:.1}
    half_extents x=1.0 y=4.0 z=1.0
}}
"#
            ));
        }
        layer.push_str(
            r#"
entity "native_b" {
    asset "builtin:box"
    position x=300.0 y=4.0 z=128.0
    half_extents x=1.0 y=4.0 z=1.0
}
entity "west_bridge" {
    asset "builtin:box"
    position x=257.0 y=4.0 z=220.0
    half_extents x=3.0 y=4.0 z=1.0
}
"#,
        );

        let (build_dir, manifest) = bake_kdl_world(&root, &layer);
        let c_a = ChunkCoord::new(0, 0);
        let c_b = ChunkCoord::new(1, 0);

        let mut load_counts: BTreeMap<ChunkCoord, usize> = BTreeMap::new();
        let loaded = load_session_world_with_loader(
            &build_dir,
            Some(&manifest.world_revision),
            Some(&[c_b]),
            true,
            |dir, m, coord| {
                *load_counts.entry(coord).or_default() += 1;
                load_baked_chunk(dir, m, coord)
            },
        )
        .expect("partial load of chunk B with 12 backfilled entities from chunk A");

        assert_eq!(load_counts.get(&c_b), Some(&1));
        assert_eq!(
            load_counts.get(&c_a),
            Some(&1),
            "primary chunk A must be loaded at most once even with 12 crossing entities"
        );
        assert_eq!(loaded.resident_chunks, vec![c_b]);
        assert_eq!(
            loaded.mesh_residency.resident_chunks(),
            vec![ChunkResidencyKey::new(
                manifest.world_revision.as_str(),
                c_b
            )]
        );
        assert_eq!(loaded.entities.len(), 14);
        let entity_ids: BTreeSet<&str> = loaded
            .entities
            .iter()
            .map(|e| e.entity_id.as_str())
            .collect();
        for idx in 0..12 {
            assert!(entity_ids.contains(format!("bridge_{idx:02}").as_str()));
        }
        assert!(entity_ids.contains("native_b"));
        assert!(entity_ids.contains("west_bridge"));
        for idx in 0..3 {
            assert!(!entity_ids.contains(format!("local_a_{idx}").as_str()));
        }

        let stats = loaded.mesh_residency.stats();
        assert_eq!(stats.resident_mesh_count, 1);
        assert_eq!(stats.resident_chunk_count, 1);
        assert_eq!(stats.total_holder_count, 1);
        assert_eq!(stats.disk_load_count, 1);
        assert_eq!(stats.resident_total_bytes, 720);

        // Requesting both A and B together (where A < B and B also has west_bridge crossing into A)
        // must still load each chunk at most once without duplicate backfill reads.
        let mut both_counts: BTreeMap<ChunkCoord, usize> = BTreeMap::new();
        let loaded_both = load_session_world_with_loader(
            &build_dir,
            Some(&manifest.world_revision),
            Some(&[c_a, c_b]),
            true,
            |dir, m, coord| {
                *both_counts.entry(coord).or_default() += 1;
                load_baked_chunk(dir, m, coord)
            },
        )
        .expect("loading both A and B with backfill enabled");
        assert_eq!(both_counts.get(&c_a), Some(&1));
        assert_eq!(both_counts.get(&c_b), Some(&1));
        assert_eq!(loaded_both.entities.len(), 17);
        assert_eq!(loaded_both.mesh_residency.stats().disk_load_count, 1);
        assert_eq!(loaded_both.mesh_residency.stats().resident_chunk_count, 2);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn session_partial_load_ignores_unrelated_corrupt_mesh_but_fails_on_required_backfill_mesh() {
        let root = temp_worker_test_dir("unrelated_mesh_isolation");
        let layer = r#"
schema_version 1
entity "crossing_a1" {
    asset "asset:crossing"
    position x=255.0 y=4.0 z=64.0
    half_extents x=3.0 y=4.0 z=1.0
}
entity "crossing_a2" {
    asset "asset:crossing"
    position x=255.0 y=4.0 z=96.0
    half_extents x=3.0 y=4.0 z=1.0
}
entity "local_only_y" {
    asset "asset:unrelated_local"
    position x=64.0 y=4.0 z=64.0
    half_extents x=1.0 y=4.0 z=1.0
}
entity "native_b" {
    asset "builtin:box"
    position x=300.0 y=4.0 z=128.0
    half_extents x=1.0 y=4.0 z=1.0
}
"#;
        let (build_dir, mut manifest) = bake_kdl_world(&root, layer);
        let c_a = ChunkCoord::new(0, 0);
        let c_b = ChunkCoord::new(1, 0);

        let box_hash = manifest
            .shared_meshes
            .get("builtin:box")
            .expect("builtin:box hash")
            .clone();
        let crossing_mesh = make_custom_mesh("asset:crossing", 2.0, true);
        let unrelated_mesh = make_custom_mesh("asset:unrelated_local", 3.0, false);
        let crossing_bytes = compute_shared_mesh_bytes(&crossing_mesh)
            .unwrap()
            .total_bytes;

        let mut baked_a = load_baked_chunk(&build_dir, &manifest, c_a)
            .unwrap()
            .expect("chunk A exists");
        for inst in &mut baked_a.instances {
            match inst.asset.as_str() {
                "asset:crossing" => inst.mesh_hash = crossing_mesh.mesh_hash.clone(),
                "asset:unrelated_local" => inst.mesh_hash = unrelated_mesh.mesh_hash.clone(),
                _ => {}
            }
        }
        save_chunk(&build_dir, &manifest, &baked_a);
        update_manifest_asset_hash(&mut manifest, "asset:crossing", &crossing_mesh.mesh_hash);
        update_manifest_asset_hash(
            &mut manifest,
            "asset:unrelated_local",
            &unrelated_mesh.mesh_hash,
        );
        save_manifest(&build_dir, &manifest);

        // Write ONLY crossing_mesh; intentionally omit unrelated_mesh on disk.
        write_mesh_file(&build_dir, &crossing_mesh.mesh_hash, &crossing_mesh);
        assert!(!shared_mesh_path(&build_dir, &unrelated_mesh.mesh_hash).exists());

        // 1. Missing unrelated mesh in primary chunk A must NOT block partial load of chunk B.
        let mut load_counts: BTreeMap<ChunkCoord, usize> = BTreeMap::new();
        let loaded = load_session_world_with_loader(
            &build_dir,
            Some(&manifest.world_revision),
            Some(&[c_b]),
            true,
            |dir, m, coord| {
                *load_counts.entry(coord).or_default() += 1;
                load_baked_chunk(dir, m, coord)
            },
        )
        .expect("partial load of B must ignore missing mesh of non-crossing entity Y in A");
        assert_eq!(load_counts.get(&c_a), Some(&1));
        assert_eq!(load_counts.get(&c_b), Some(&1));
        let ids: Vec<&str> = loaded
            .entities
            .iter()
            .map(|e| e.entity_id.as_str())
            .collect();
        assert_eq!(ids, vec!["crossing_a1", "crossing_a2", "native_b"]);
        assert!(loaded.mesh_residency.contains_mesh(&box_hash));
        assert!(loaded
            .mesh_residency
            .contains_mesh(&crossing_mesh.mesh_hash));
        assert!(!loaded
            .mesh_residency
            .contains_mesh(&unrelated_mesh.mesh_hash));
        assert_eq!(loaded.mesh_residency.stats().resident_mesh_count, 2);
        assert_eq!(loaded.mesh_residency.stats().resident_chunk_count, 1);
        assert_eq!(
            loaded.mesh_residency.stats().resident_total_bytes,
            720 + crossing_bytes
        );

        // 2. Corrupt unrelated mesh in A also must NOT block partial load of B.
        let mut corrupt_unrelated = unrelated_mesh.clone();
        corrupt_unrelated.vertex_count += 1;
        write_mesh_file(&build_dir, &unrelated_mesh.mesh_hash, &corrupt_unrelated);
        let loaded_with_corrupt_unrelated = load_session_world(
            &build_dir,
            Some(&manifest.world_revision),
            Some(&[c_b]),
            true,
        )
        .expect("partial load of B must ignore corrupt mesh of non-crossing entity Y in A");
        assert_eq!(loaded_with_corrupt_unrelated.entities.len(), 3);

        // 3. Loading A itself MUST fail because local_only_y is now resident and corrupt.
        let err_chunk_a = load_session_world(
            &build_dir,
            Some(&manifest.world_revision),
            Some(&[c_a]),
            true,
        )
        .unwrap_err();
        assert_eq!(err_chunk_a.code, ErrorCode::VerificationFailed);

        // 4. Corrupt required backfilled mesh MUST fail the entire batch.
        let mut corrupt_crossing = crossing_mesh.clone();
        corrupt_crossing.vertices[0][0] += 0.5;
        write_mesh_file(&build_dir, &crossing_mesh.mesh_hash, &corrupt_crossing);
        let err_corrupt_backfill = load_session_world(
            &build_dir,
            Some(&manifest.world_revision),
            Some(&[c_b]),
            true,
        )
        .unwrap_err();
        assert_eq!(err_corrupt_backfill.code, ErrorCode::VerificationFailed);

        // 5. Missing required backfilled mesh MUST fail the entire batch with IoError.
        fs::remove_file(shared_mesh_path(&build_dir, &crossing_mesh.mesh_hash)).unwrap();
        let err_missing_backfill = load_session_world(
            &build_dir,
            Some(&manifest.world_revision),
            Some(&[c_b]),
            true,
        )
        .unwrap_err();
        assert_eq!(err_missing_backfill.code, ErrorCode::IoError);

        // 6. With allow_backfill=false, B succeeds using only native_b (not referencing crossing).
        let loaded_no_backfill = load_session_world(
            &build_dir,
            Some(&manifest.world_revision),
            Some(&[c_b]),
            false,
        )
        .expect("load B without backfill must ignore missing crossing mesh");
        assert_eq!(loaded_no_backfill.entities.len(), 1);
        assert_eq!(loaded_no_backfill.entities[0].entity_id, "native_b");
        assert_eq!(
            loaded_no_backfill
                .mesh_residency
                .stats()
                .resident_total_bytes,
            720
        );

        // 7. Missing resident chunk B's own mesh MUST fail even when backfilled mesh is valid.
        write_mesh_file(&build_dir, &crossing_mesh.mesh_hash, &crossing_mesh);
        fs::remove_file(shared_mesh_path(&build_dir, &box_hash)).unwrap();
        let err_missing_resident = load_session_world(
            &build_dir,
            Some(&manifest.world_revision),
            Some(&[c_b]),
            true,
        )
        .unwrap_err();
        assert_eq!(err_missing_resident.code, ErrorCode::IoError);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn session_backfill_dedups_across_multiple_resident_chunks_referencing_same_primary() {
        let root = temp_worker_test_dir("multi_resident_shared_primary");
        let layer = r#"
schema_version 1
entity "cross_east" {
    asset "builtin:box"
    position x=255.0 y=4.0 z=100.0
    half_extents x=3.0 y=4.0 z=1.0
}
entity "cross_south" {
    asset "builtin:box"
    position x=100.0 y=4.0 z=255.0
    half_extents x=1.0 y=4.0 z=3.0
}
entity "cross_corner" {
    asset "builtin:box"
    position x=255.0 y=4.0 z=255.0
    half_extents x=3.0 y=4.0 z=3.0
}
entity "stay_inside_a" {
    asset "builtin:box"
    position x=50.0 y=4.0 z=50.0
    half_extents x=1.0 y=4.0 z=1.0
}
"#;
        let (build_dir, manifest) = bake_kdl_world(&root, layer);
        let c_a = ChunkCoord::new(0, 0);
        let c_east = ChunkCoord::new(1, 0);
        let c_south = ChunkCoord::new(0, 1);

        let mut load_counts: BTreeMap<ChunkCoord, usize> = BTreeMap::new();
        let mut loaded = load_session_world_with_loader(
            &build_dir,
            Some(&manifest.world_revision),
            Some(&[c_east, c_south]),
            true,
            |dir, m, coord| {
                *load_counts.entry(coord).or_default() += 1;
                load_baked_chunk(dir, m, coord)
            },
        )
        .expect("backfill shared primary A across resident chunks (1,0) and (0,1)");

        assert_eq!(load_counts.get(&c_a), Some(&1));
        assert_eq!(load_counts.get(&c_east), Some(&1));
        assert_eq!(load_counts.get(&c_south), Some(&1));
        let ids: Vec<&str> = loaded
            .entities
            .iter()
            .map(|e| e.entity_id.as_str())
            .collect();
        assert_eq!(ids, vec!["cross_corner", "cross_east", "cross_south"]);

        let stats = loaded.mesh_residency.stats();
        assert_eq!(stats.resident_mesh_count, 1);
        assert_eq!(stats.resident_chunk_count, 2);
        assert_eq!(stats.total_holder_count, 2);
        assert_eq!(stats.disk_load_count, 1);
        assert_eq!(stats.cache_reuse_count, 1);
        assert_eq!(stats.resident_total_bytes, 720);

        let rel_east = loaded
            .mesh_residency
            .release_chunk(&manifest.world_revision, c_east);
        assert!(rel_east.released);
        assert!(rel_east.evicted_meshes.is_empty());
        assert_eq!(loaded.mesh_residency.stats().resident_total_bytes, 720);

        let rel_south = loaded
            .mesh_residency
            .release_chunk(&manifest.world_revision, c_south);
        assert!(rel_south.released);
        assert_eq!(rel_south.evicted_meshes.len(), 1);
        assert!(loaded.mesh_residency.is_empty());
        assert_eq!(loaded.mesh_residency.stats().resident_total_bytes, 0);

        let _ = fs::remove_dir_all(&root);
    }
}
