//! Deterministic 60 Hz simulation. The request order affects actual background I/O
//! but never determines the order of a tick's visible state changes.
use crate::scheduler::Scheduler;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{Duration, Instant};
use vectis_math::{ChunkCoord, DVec3};
use vectis_protocol::{RunMode, StreamConfig};
use vectis_world::{compute_logic_hash, DeterministicRng, WorldManifest};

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
