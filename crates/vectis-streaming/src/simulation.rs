//! Deterministic 60 Hz simulation. The request order affects actual background I/O
//! but never determines the order of a tick's visible state changes.
use crate::physics::{
    CollisionPrefetchConfig, MergedPhysicsFrame, PhysicsStepInput, PhysicsStepper,
    PhysicsStreamCoordinator,
};
use crate::scheduler::Scheduler;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{Duration, Instant};
use vectis_math::{ChunkCoord, DVec3};
use vectis_protocol::{PhysicsConfig, RunMode, StreamConfig};
use vectis_world::{compute_logic_hash, compute_logic_hash_v2, DeterministicRng, WorldManifest};

pub const TICKS_PER_SECOND: u32 = 60;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TickRecord {
    pub tick: u64,
    pub camera: [f64; 3],
    pub requests: Vec<ChunkCoord>,
    pub discards: Vec<ChunkCoord>,
    pub evictions: Vec<ChunkCoord>,
    pub commits: Vec<ChunkCoord>,
    pub hash: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunLog {
    pub revision: String,
    pub seed: u64,
    pub radius: u32,
    pub max_chunks: usize,
    pub cpu_budget: u64,
    pub gpu_budget: u64,
    pub ticks: Vec<TickRecord>,
}

/// Select a physical dispatch order independently from the simulation PRNG.
#[derive(Clone, Copy)]
pub enum Dispatch {
    ByDistance,
    Shuffled(u64),
}

pub struct Simulation {
    pub scheduler: Scheduler,
    pub log: RunLog,
    /// Populated when `execute_with_physics` runs; `None` for V0.2 static streaming.
    pub physics_frame: Option<MergedPhysicsFrame>,
    /// Populated when `execute_with_physics` runs for M14 diagnostics/telemetry inspection.
    pub physics_coordinator: Option<PhysicsStreamCoordinator>,
}

impl Simulation {
    pub fn new(
        dir: &Path,
        world: &WorldManifest,
        config: &StreamConfig,
        workers: usize,
    ) -> Result<Self, String> {
        if config.track.is_empty() {
            return Err("camera track is empty".into());
        }
        Ok(Self {
            scheduler: Scheduler::new(dir, world, config, workers)?,
            log: RunLog {
                revision: world.world_revision.clone(),
                seed: config.seed,
                radius: config.radius,
                max_chunks: config.max_chunks,
                cpu_budget: config.cpu_budget,
                gpu_budget: config.gpu_budget,
                ticks: Vec::new(),
            },
            physics_frame: None,
            physics_coordinator: None,
        })
    }

    pub fn execute(
        &mut self,
        world: &WorldManifest,
        config: &StreamConfig,
        dispatch: Dispatch,
        replay: Option<&RunLog>,
    ) -> Result<(), String> {
        let compatible = |log: &RunLog| {
            log.revision == world.world_revision
                && log.seed == config.seed
                && log.radius == config.radius
                && log.max_chunks == config.max_chunks
                && log.cpu_budget == config.cpu_budget
                && log.gpu_budget == config.gpu_budget
        };
        if !compatible(&self.log) || !self.log.ticks.is_empty() {
            return Err("simulation already used or configuration changed".into());
        }
        if let Some(source) = replay {
            if !compatible(source) || config.mode != RunMode::Replay {
                return Err("replay log revision, mode or configuration mismatch".into());
            }
            if source.ticks.len() != config.track.len() {
                return Err(format!(
                    "replay step count mismatch: expected {}, got {}",
                    config.track.len(),
                    source.ticks.len()
                ));
            }
        }
        let mut rng = DeterministicRng::from_seed(config.seed);
        let mut io_rng = match dispatch {
            Dispatch::ByDistance => None,
            Dispatch::Shuffled(seed) => Some(DeterministicRng::from_seed(seed)),
        };
        let timeout = Duration::from_millis(config.timeout_ms);
        let scheduler = &mut self.scheduler;
        for (i, &camera) in config.track.iter().enumerate() {
            let tick = i as u64 + 1;
            scheduler.begin_tick(tick);
            let input = replay.map(|source| &source.ticks[i]);
            let result = (|| -> Result<TickRecord, String> {
                if input.is_some_and(|entry| entry.tick != tick || entry.camera != camera) {
                    return Err("replay tick or camera mismatch".into());
                }
                let desired = scheduler.select(camera, config.radius, &BTreeMap::new())?;
                let keep = desired.iter().copied().collect::<BTreeSet<_>>();
                let evictions: Vec<_> = scheduler
                    .visible()
                    .keys()
                    .filter(|c| !keep.contains(*c))
                    .copied()
                    .collect();
                let discards: Vec<_> = scheduler
                    .pending()
                    .into_iter()
                    .filter(|c| !keep.contains(c))
                    .collect();
                let pending = scheduler.pending();
                let mut issue: Vec<_> = desired
                    .into_iter()
                    .filter(|c| !scheduler.visible().contains_key(c) && !pending.contains(c))
                    .collect();
                let mut requests = issue.clone();
                requests.sort_unstable();
                if input.is_some_and(|entry| {
                    entry.evictions != evictions
                        || entry.discards != discards
                        || entry.requests != requests
                }) {
                    return Err("requests, discards or evictions contradict the working set".into());
                }
                scheduler.discard(&discards, timeout)?;
                for &c in &evictions {
                    scheduler.evict(c)?;
                }

                // At a bench boundary only already-issued jobs may become visible.
                // Allow at most one fixed timestep for outstanding work.
                let bench_ready = if config.mode == RunMode::Bench {
                    scheduler.poll_until(
                        Instant::now() + Duration::from_secs_f64(1.0 / f64::from(TICKS_PER_SECOND)),
                    )?;
                    scheduler.ready()
                } else {
                    Vec::new()
                };
                if let Some(random) = &mut io_rng {
                    for j in (1..issue.len()).rev() {
                        issue.swap(j, (random.next_u64() % (j as u64 + 1)) as usize);
                    }
                }
                for (rank, c) in issue.into_iter().enumerate() {
                    scheduler.request(c, i32::MAX - rank as i32)?;
                }
                let commits = match (config.mode, input) {
                    (RunMode::Bench, _) => bench_ready,
                    (RunMode::Replay, Some(entry)) => entry.commits.clone(),
                    (RunMode::Replay, None) => scheduler.pending(),
                };
                if config.mode == RunMode::Replay {
                    scheduler.wait_for(&commits, timeout)?;
                }
                scheduler.commit(&commits)?;
                rng.next_u64();
                let chunks: Vec<_> = scheduler.visible().keys().copied().collect();
                let entities = scheduler.entities();
                let state = compute_logic_hash(
                    tick,
                    rng.state(),
                    world.chunk_size,
                    world.sun_angle_deg,
                    &chunks,
                    &entities,
                );
                let mut hash = Sha256::new();
                hash.update(b"VECTIS_STREAM_LOGIC_V1");
                hash.update(state);
                for x in camera {
                    hash.update(if x == 0.0 { 0u64 } else { x.to_bits() }.to_le_bytes());
                }
                // Preserve material-to-submesh bindings as well as mesh transforms.
                for data in scheduler.visible().values() {
                    hash.update(data.binding_digest);
                }
                let hash = format!("{:x}", hash.finalize());
                if let Some(expected) = input {
                    if expected.hash != hash {
                        return Err(format!(
                            "logical hash mismatch, expected {}, got {hash}, visible {chunks:?}",
                            expected.hash
                        ));
                    }
                }
                Ok(TickRecord {
                    tick,
                    camera,
                    requests,
                    discards,
                    evictions,
                    commits,
                    hash,
                })
            })();
            match result {
                Ok(row) => self.log.ticks.push(row),
                Err(e) => {
                    let message = format!("tick {tick}: {e}");
                    let c = ChunkCoord::from_world_pos(
                        DVec3::new(camera[0], camera[1], camera[2]),
                        world.chunk_size,
                    );
                    scheduler.record_error(c, message.clone());
                    return Err(message);
                }
            }
        }
        Ok(())
    }

    /// Deterministic 60 Hz streaming simulation with M14 cross-chunk physics integration.
    ///
    /// Per-tick pipeline (strictly after `scheduler.commit(&commits)`):
    /// 1. Commit newly ready CPU collision chunks (evict removed static chunks without
    ///    recreating active/constrained dynamic bodies).
    /// 2. Compute velocity + braking-distance + latency collision prefetch priorities.
    /// 3. Verify collision chunk residency (stalling cleanly if required collision chunk is absent),
    ///    apply deterministic 60 Hz input, and step `stepper`.
    /// 4. Update cross-chunk dynamic ownership (`EntityId -> ChunkCoord`) in-place.
    /// 5. Merge dynamic transforms/rotations/AABBs/velocities/contacts into runtime state.
    /// 6. Compute versioned `compute_logic_hash_v2`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_with_physics(
        &mut self,
        world: &WorldManifest,
        config: &StreamConfig,
        physics_config: &PhysicsConfig,
        prefetch_config: CollisionPrefetchConfig,
        stepper: &mut dyn PhysicsStepper,
        inputs: &[PhysicsStepInput],
        dispatch: Dispatch,
        replay: Option<&RunLog>,
    ) -> Result<(), String> {
        if !physics_config.enabled {
            return self.execute(world, config, dispatch, replay);
        }
        physics_config.validate().map_err(|e| e.to_string())?;
        let compatible = |log: &RunLog| {
            log.revision == world.world_revision
                && log.seed == config.seed
                && log.radius == config.radius
                && log.max_chunks == config.max_chunks
                && log.cpu_budget == config.cpu_budget
                && log.gpu_budget == config.gpu_budget
        };
        if !compatible(&self.log) || !self.log.ticks.is_empty() {
            return Err("simulation already used or configuration changed".into());
        }
        if let Some(source) = replay {
            if !compatible(source) || config.mode != RunMode::Replay {
                return Err("replay log revision, mode or configuration mismatch".into());
            }
            if source.ticks.len() != config.track.len() {
                return Err(format!(
                    "replay step count mismatch: expected {}, got {}",
                    config.track.len(),
                    source.ticks.len()
                ));
            }
        }

        let mut rng = DeterministicRng::from_seed(config.seed);
        let mut io_rng = match dispatch {
            Dispatch::ByDistance => None,
            Dispatch::Shuffled(seed) => Some(DeterministicRng::from_seed(seed)),
        };
        let timeout = Duration::from_millis(config.timeout_ms);
        let dt = physics_config.fixed_dt_seconds();
        let known_chunks = self.scheduler.known_chunks();
        let mut coordinator =
            PhysicsStreamCoordinator::new(world.chunk_size, known_chunks, prefetch_config);
        let input_by_tick: BTreeMap<u64, &PhysicsStepInput> =
            inputs.iter().map(|inp| (inp.tick, inp)).collect();
        let default_input = PhysicsStepInput::default();
        let mut last_frame = MergedPhysicsFrame::default();

        let scheduler = &mut self.scheduler;
        for (i, &camera) in config.track.iter().enumerate() {
            let tick = i as u64 + 1;
            scheduler.begin_tick(tick);
            let input = replay.map(|source| &source.ticks[i]);
            let result = (|| -> Result<TickRecord, String> {
                if input.is_some_and(|entry| entry.tick != tick || entry.camera != camera) {
                    return Err("replay tick or camera mismatch".into());
                }

                // Velocity-driven collision chunk prefetching (independent of camera look direction).
                // Pin required collision chunks first, then velocity-prefetch chunks, ahead of
                // camera-only chunks so large worlds (> max_chunks) displace farthest camera-only
                // chunks instead of starving or evicting active rigid bodies.
                let mut priorities = BTreeMap::new();
                let required = coordinator.required_collision_chunks(dt);
                let prefetch = coordinator.prefetch_chunks();
                let mut pinned = Vec::with_capacity(required.len() + prefetch.len());
                for c in &required {
                    priorities.insert(*c, 2_000_000);
                    pinned.push(*c);
                }
                for c in &prefetch {
                    priorities.entry(*c).or_insert(1_000_000);
                    if !required.contains(c) {
                        pinned.push(*c);
                    }
                }

                let desired =
                    scheduler.select_with_pinned(camera, config.radius, &priorities, &pinned)?;
                let keep: BTreeSet<ChunkCoord> = desired.iter().copied().collect();
                let evictions: Vec<_> = scheduler
                    .visible()
                    .keys()
                    .filter(|c| !keep.contains(*c))
                    .copied()
                    .collect();
                let discards: Vec<_> = scheduler
                    .pending()
                    .into_iter()
                    .filter(|c| !keep.contains(c))
                    .collect();
                let pending = scheduler.pending();
                let mut issue: Vec<_> = desired
                    .into_iter()
                    .filter(|c| !scheduler.visible().contains_key(c) && !pending.contains(c))
                    .collect();
                let mut requests = issue.clone();
                requests.sort_unstable();
                if input.is_some_and(|entry| {
                    entry.evictions != evictions
                        || entry.discards != discards
                        || entry.requests != requests
                }) {
                    return Err("requests, discards or evictions contradict the working set".into());
                }
                scheduler.discard(&discards, timeout)?;
                for &c in &evictions {
                    scheduler.evict(c)?;
                    coordinator
                        .evict_collision_chunk(stepper, c)
                        .map_err(|e| e.to_string())?;
                }

                let bench_ready = if config.mode == RunMode::Bench {
                    scheduler.poll_until(
                        Instant::now() + Duration::from_secs_f64(1.0 / f64::from(TICKS_PER_SECOND)),
                    )?;
                    scheduler.ready()
                } else {
                    Vec::new()
                };
                if let Some(random) = &mut io_rng {
                    for j in (1..issue.len()).rev() {
                        issue.swap(j, (random.next_u64() % (j as u64 + 1)) as usize);
                    }
                }
                for (rank, c) in issue.into_iter().enumerate() {
                    let base_prio = if required.contains(&c) || prefetch.contains(&c) {
                        i32::MAX - rank as i32
                    } else {
                        (i32::MAX / 2) - rank as i32
                    };
                    scheduler.request(c, base_prio)?;
                }
                let commits = match (config.mode, input) {
                    (RunMode::Bench, _) => bench_ready,
                    (RunMode::Replay, Some(entry)) => entry.commits.clone(),
                    (RunMode::Replay, None) => scheduler.pending(),
                };
                if config.mode == RunMode::Replay {
                    scheduler.wait_for(&commits, timeout)?;
                }
                scheduler.commit(&commits)?;

                // Step 1: commit ready CPU collision chunks into physics world.
                for &c in &commits {
                    if let Some(loaded) = scheduler.visible().get(&c) {
                        coordinator
                            .commit_collision_chunk(stepper, loaded)
                            .map_err(|e| e.to_string())?;
                    }
                }

                // Steps 2-4: apply 60 Hz input, stall if collision chunk missing else step physics
                // & migrate cross-chunk ownership in-place.
                let tick_input = input_by_tick.get(&tick).copied().unwrap_or(&default_input);
                coordinator
                    .step_tick(stepper, tick, dt, tick_input)
                    .map_err(|e| e.to_string())?;

                rng.next_u64();

                // Step 5: merge dynamic poses/rotations/velocities/contacts over visible chunks.
                let chunks: Vec<_> = scheduler.visible().keys().copied().collect();
                let base_entities = scheduler.entities();
                let base_rotations = scheduler.entity_rotations();
                let base_initial = scheduler.initial_entity_params();
                last_frame = coordinator.merge_snapshot_state(
                    &base_entities,
                    &base_rotations,
                    &base_initial,
                );

                // Step 6: compute versioned V2 logic hash covering poses, rotations, velocities & contacts.
                let state = compute_logic_hash_v2(
                    tick,
                    rng.state(),
                    world.chunk_size,
                    world.sun_angle_deg,
                    &chunks,
                    &last_frame.entities,
                    &last_frame.entity_rotations,
                    physics_config,
                    &last_frame.entity_physics,
                    &last_frame.physics_contacts,
                );
                let mut hash = Sha256::new();
                hash.update(b"VECTIS_STREAM_LOGIC_V2");
                hash.update(state);
                for x in camera {
                    hash.update(if x == 0.0 { 0u64 } else { x.to_bits() }.to_le_bytes());
                }
                for data in scheduler.visible().values() {
                    hash.update(data.binding_digest);
                }
                let hash = format!("{:x}", hash.finalize());
                if let Some(expected) = input {
                    if expected.hash != hash {
                        return Err(format!(
                            "logical hash mismatch, expected {}, got {hash}, visible {chunks:?}",
                            expected.hash
                        ));
                    }
                }
                Ok(TickRecord {
                    tick,
                    camera,
                    requests,
                    discards,
                    evictions,
                    commits,
                    hash,
                })
            })();
            match result {
                Ok(row) => self.log.ticks.push(row),
                Err(e) => {
                    let message = format!("tick {tick}: {e}");
                    let c = ChunkCoord::from_world_pos(
                        DVec3::new(camera[0], camera[1], camera[2]),
                        world.chunk_size,
                    );
                    scheduler.record_error(c, message.clone());
                    return Err(message);
                }
            }
        }

        self.physics_frame = Some(last_frame);
        self.physics_coordinator = Some(coordinator);
        Ok(())
    }

    /// Retain the final working set for captures until the caller explicitly drains it.
    pub fn drain(&mut self, timeout: Duration) -> Result<(), String> {
        let scheduler = &mut self.scheduler;
        scheduler.discard(&scheduler.pending(), timeout)?;
        let remaining: Vec<_> = scheduler.visible().keys().copied().collect();
        for c in remaining {
            scheduler.evict(c)?;
        }
        Ok(())
    }
}
