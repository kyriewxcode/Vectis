//! M14 Cross-Chunk Physics Streaming:
//! - CPU-readable collision chunk residency decoupled from GPU detail-page order
//! - Velocity + braking-distance + measured-latency collision chunk prefetching
//! - In-place persistent-ID cross-chunk ownership migration without recreating moving
//!   or constrained rigid bodies
//! - Missing-collision-chunk stall/resume so dynamic bodies never enter uncollided voids

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use vectis_math::{Aabb64, ChunkCoord, DVec3, Quat};
use vectis_protocol::{
    is_identity_rotation, EntityInitialParams, EntityPhysicsSpec, PhysicsBackendInfo,
    PhysicsBodyKind, PhysicsBodyState, PhysicsContact, PhysicsDiagnostic, ProtocolError,
    SnapshotEntityRecord,
};
use vectis_world::home_chunk_for_aabb;

use crate::io::LoadedChunk;

/// Rigid-body creation descriptor passed across the streaming physics boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamingBodyDesc {
    pub entity_id: String,
    pub position: DVec3,
    pub rotation: Quat,
    pub half_extents: DVec3,
    pub spec: EntityPhysicsSpec,
    pub home_chunk: ChunkCoord,
}

/// Exported per-step dynamic rigid-body pose and state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicBodyPose {
    pub entity_id: String,
    pub position: DVec3,
    pub rotation: Quat,
    pub aabb: Aabb64,
    pub state: PhysicsBodyState,
}

/// Per-entity deterministic 60 Hz control command (M14/M15 driving/test input).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct BodyInputCommand {
    #[serde(default)]
    pub force: DVec3,
    #[serde(default)]
    pub impulse: DVec3,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_velocity: Option<DVec3>,
    #[serde(default)]
    pub throttle: f64,
    #[serde(default)]
    pub brake: f64,
    #[serde(default)]
    pub steer: f64,
}

/// Deterministic input frame applied once per 60 Hz simulation step.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PhysicsStepInput {
    pub tick: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub commands: BTreeMap<String, BodyInputCommand>,
}

/// Backend-agnostic physics stepping contract consumed by `vectis-streaming` without introducing
/// workspace dependency edges on `vectis-spatial` or `vectis-physics-jolt`.
pub trait PhysicsStepper {
    fn backend_info(&self) -> PhysicsBackendInfo;
    fn create_body(&mut self, desc: &StreamingBodyDesc) -> Result<(), ProtocolError>;
    fn remove_body(&mut self, entity_id: &str) -> Result<bool, ProtocolError>;
    fn apply_input(&mut self, _input: &PhysicsStepInput) -> Result<(), ProtocolError> {
        Ok(())
    }
    fn step_fixed(&mut self, dt_seconds: f64) -> Result<(), ProtocolError>;
    fn export_dynamic_poses(&self) -> Vec<DynamicBodyPose>;
    fn export_contacts(&self) -> Vec<PhysicsContact>;
    fn release(&mut self);
}

/// Parameters controlling velocity + braking-distance + latency collision chunk prefetching.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CollisionPrefetchConfig {
    /// Conservative maximum braking deceleration `(m/s^2)` used for stopping distance `v^2 / (2a)`.
    pub max_deceleration_mps2: f64,
    /// Measured chunk I/O + decode latency in seconds (lookahead `v * latency`).
    pub measured_load_latency_secs: f64,
    /// Extra horizontal safety halo in meters around the swept body footprint.
    pub safety_margin_meters: f64,
}

impl Default for CollisionPrefetchConfig {
    fn default() -> Self {
        Self {
            max_deceleration_mps2: 8.0,
            measured_load_latency_secs: 0.25,
            safety_margin_meters: 4.0,
        }
    }
}

/// Velocity-driven collision chunk predictor completely independent of camera look direction
/// and GPU detail-page arrival order.
#[derive(Debug, Clone, Copy, Default)]
pub struct CollisionPrefetcher {
    pub config: CollisionPrefetchConfig,
}

impl CollisionPrefetcher {
    pub fn new(config: CollisionPrefetchConfig) -> Self {
        Self { config }
    }

    /// Compute the deterministic sorted list of known world chunks that must be prefetched
    /// ahead of a body with current `aabb` and `velocity`.
    pub fn predict_chunks(
        &self,
        aabb: &Aabb64,
        velocity: DVec3,
        chunk_size: f64,
        known_chunks: &BTreeSet<ChunkCoord>,
    ) -> Vec<ChunkCoord> {
        let decel = self.config.max_deceleration_mps2.max(0.1);
        let latency = self.config.measured_load_latency_secs.max(0.0);
        let margin = self.config.safety_margin_meters.max(0.0);

        let v_horiz = velocity.x.hypot(velocity.z);
        let d_stop = (v_horiz * v_horiz) / (2.0 * decel);
        let d_latency = v_horiz * latency;
        let total_ahead = d_stop + d_latency;

        let (dx, dz) = if v_horiz > 1e-9 {
            (
                (velocity.x / v_horiz) * total_ahead,
                (velocity.z / v_horiz) * total_ahead,
            )
        } else {
            (0.0, 0.0)
        };

        let swept = Aabb64 {
            min: DVec3::new(
                aabb.min.x.min(aabb.min.x + dx) - margin,
                aabb.min.y,
                aabb.min.z.min(aabb.min.z + dz) - margin,
            ),
            max: DVec3::new(
                aabb.max.x.max(aabb.max.x + dx) + margin,
                aabb.max.y,
                aabb.max.z.max(aabb.max.z + dz) + margin,
            ),
        };

        swept
            .intersected_chunks(chunk_size)
            .into_iter()
            .filter(|c| known_chunks.contains(c))
            .collect()
    }
}

/// Persistent dynamic rigid body tracked across chunk migrations without recreation.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackedDynamicBody {
    pub entity_id: String,
    pub template: SnapshotEntityRecord,
    pub owner_chunk: ChunkCoord,
    pub intersected_chunks: Vec<ChunkCoord>,
    pub initial_params: EntityInitialParams,
    pub pose: DynamicBodyPose,
    pub constrained: bool,
    pub migration_count: u64,
    pub boundary_crossings: Vec<(u64, ChunkCoord, ChunkCoord)>,
}

/// Per-step result reported by [`PhysicsStreamCoordinator::step_tick`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicsTickOutcome {
    pub tick: u64,
    pub stalled: bool,
    pub missing_chunks: Vec<ChunkCoord>,
    pub migrations: usize,
    pub active_contacts: usize,
}

/// Merged runtime state exported at the end of a simulation tick or session run.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MergedPhysicsFrame {
    pub entities: Vec<SnapshotEntityRecord>,
    pub entity_rotations: BTreeMap<String, [f64; 4]>,
    pub entity_physics: BTreeMap<String, PhysicsBodyState>,
    pub initial_entity_params: BTreeMap<String, EntityInitialParams>,
    pub physics_contacts: Vec<PhysicsContact>,
    pub physics_stalled_chunks: Vec<ChunkCoord>,
    pub physics_backend: Option<PhysicsBackendInfo>,
}

/// Coordinates CPU collision-chunk residency, cross-chunk dynamic ownership migration,
/// velocity-based prefetching, and missing-collision-chunk stalling.
pub struct PhysicsStreamCoordinator {
    chunk_size: f64,
    known_chunks: BTreeSet<ChunkCoord>,
    prefetcher: CollisionPrefetcher,
    resident_collision_chunks: BTreeSet<ChunkCoord>,
    /// Ref-counted static/kinematic bodies keyed by `entity_id` -> set of chunks holding them.
    static_entity_chunks: BTreeMap<String, BTreeSet<ChunkCoord>>,
    /// Persistent dynamic bodies keyed by `entity_id`. Never recreated on chunk crossing!
    dynamic_bodies: BTreeMap<String, TrackedDynamicBody>,
    active_contacts: Vec<PhysicsContact>,
    stalled_chunks: Vec<ChunkCoord>,
    stall_diagnostics: Vec<PhysicsDiagnostic>,
    stall_tick_count: u64,
    stepped_tick_count: u64,
    backend_info: Option<PhysicsBackendInfo>,
}

impl PhysicsStreamCoordinator {
    pub fn new(
        chunk_size: f64,
        known_chunks: BTreeSet<ChunkCoord>,
        prefetch_config: CollisionPrefetchConfig,
    ) -> Self {
        Self {
            chunk_size,
            known_chunks,
            prefetcher: CollisionPrefetcher::new(prefetch_config),
            resident_collision_chunks: BTreeSet::new(),
            static_entity_chunks: BTreeMap::new(),
            dynamic_bodies: BTreeMap::new(),
            active_contacts: Vec::new(),
            stalled_chunks: Vec::new(),
            stall_diagnostics: Vec::new(),
            stall_tick_count: 0,
            stepped_tick_count: 0,
            backend_info: None,
        }
    }

    pub fn update_measured_latency(&mut self, measured_load_latency_secs: f64) {
        if measured_load_latency_secs.is_finite() && measured_load_latency_secs >= 0.0 {
            self.prefetcher.config.measured_load_latency_secs = measured_load_latency_secs;
        }
    }

    pub fn set_body_constrained(&mut self, entity_id: &str, constrained: bool) {
        if let Some(body) = self.dynamic_bodies.get_mut(entity_id) {
            body.constrained = constrained;
        }
    }

    pub fn resident_collision_chunks(&self) -> &BTreeSet<ChunkCoord> {
        &self.resident_collision_chunks
    }

    pub fn dynamic_bodies(&self) -> &BTreeMap<String, TrackedDynamicBody> {
        &self.dynamic_bodies
    }

    pub fn stalled_chunks(&self) -> &[ChunkCoord] {
        &self.stalled_chunks
    }

    pub fn stall_diagnostics(&self) -> &[PhysicsDiagnostic] {
        &self.stall_diagnostics
    }

    pub fn stall_tick_count(&self) -> u64 {
        self.stall_tick_count
    }

    pub fn stepped_tick_count(&self) -> u64 {
        self.stepped_tick_count
    }

    pub fn active_contacts(&self) -> &[PhysicsContact] {
        &self.active_contacts
    }

    /// Commit a CPU-readable collision chunk into the physics world in deterministic ascending
    /// `entity_id` order. Already-live dynamic bodies are NEVER duplicated or reset.
    pub fn commit_collision_chunk(
        &mut self,
        stepper: &mut dyn PhysicsStepper,
        chunk: &LoadedChunk,
    ) -> Result<(), ProtocolError> {
        if self.backend_info.is_none() {
            self.backend_info = Some(stepper.backend_info());
        }
        self.resident_collision_chunks.insert(chunk.chunk);

        let mut sorted: Vec<&SnapshotEntityRecord> = chunk.entities.iter().collect();
        sorted.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));

        for e in sorted {
            let Some(spec) = chunk.physics_specs.get(&e.entity_id) else {
                continue;
            };
            let rot = chunk
                .rotations
                .get(&e.entity_id)
                .copied()
                .map(|r| Quat::from_xyzw(r).normalize())
                .unwrap_or(Quat::IDENTITY);
            let initial_params = chunk
                .initial_params
                .get(&e.entity_id)
                .cloned()
                .unwrap_or_else(|| EntityInitialParams {
                    position: e.position,
                    rotation: rot.canonicalize().to_xyzw(),
                    half_extents: e.half_extents,
                    physics: Some(spec.clone()),
                });

            match spec.body_kind {
                PhysicsBodyKind::Dynamic => {
                    // Never recreate an active or migrated dynamic body!
                    if self.dynamic_bodies.contains_key(&e.entity_id) {
                        continue;
                    }
                    let desc = StreamingBodyDesc {
                        entity_id: e.entity_id.clone(),
                        position: e.position,
                        rotation: rot,
                        half_extents: e.half_extents,
                        spec: spec.clone(),
                        home_chunk: e.home_chunk,
                    };
                    stepper.create_body(&desc)?;
                    let init_state = PhysicsBodyState {
                        body_kind: PhysicsBodyKind::Dynamic,
                        linear_velocity: spec.initial_linear_velocity.unwrap_or(DVec3::ZERO),
                        angular_velocity: spec.initial_angular_velocity.unwrap_or(DVec3::ZERO),
                        sleeping: false,
                        grounded: false,
                        contacts: Vec::new(),
                    };
                    self.dynamic_bodies.insert(
                        e.entity_id.clone(),
                        TrackedDynamicBody {
                            entity_id: e.entity_id.clone(),
                            template: e.clone(),
                            owner_chunk: e.home_chunk,
                            intersected_chunks: e.intersected_chunks.clone(),
                            initial_params,
                            pose: DynamicBodyPose {
                                entity_id: e.entity_id.clone(),
                                position: e.position,
                                rotation: rot,
                                aabb: e.aabb,
                                state: init_state,
                            },
                            constrained: false,
                            migration_count: 0,
                            boundary_crossings: Vec::new(),
                        },
                    );
                }
                PhysicsBodyKind::Static | PhysicsBodyKind::Kinematic => {
                    let refs = self
                        .static_entity_chunks
                        .entry(e.entity_id.clone())
                        .or_default();
                    let was_empty = refs.is_empty();
                    refs.insert(chunk.chunk);
                    if was_empty {
                        let desc = StreamingBodyDesc {
                            entity_id: e.entity_id.clone(),
                            position: e.position,
                            rotation: rot,
                            half_extents: e.half_extents,
                            spec: spec.clone(),
                            home_chunk: e.home_chunk,
                        };
                        stepper.create_body(&desc)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Evict a collision chunk: release static bodies no longer referenced by any resident chunk,
    /// while NEVER destroying moving or constrained dynamic bodies.
    pub fn evict_collision_chunk(
        &mut self,
        stepper: &mut dyn PhysicsStepper,
        chunk: ChunkCoord,
    ) -> Result<(), ProtocolError> {
        self.resident_collision_chunks.remove(&chunk);
        let mut to_remove = Vec::new();
        for (entity_id, refs) in &mut self.static_entity_chunks {
            refs.remove(&chunk);
            if refs.is_empty() {
                to_remove.push(entity_id.clone());
            }
        }
        for entity_id in to_remove {
            self.static_entity_chunks.remove(&entity_id);
            stepper.remove_body(&entity_id)?;
        }
        Ok(())
    }

    /// Immediate chunks required to safely step all active dynamic bodies for `dt_seconds`
    /// without entering an uncollided region.
    pub fn required_collision_chunks(&self, dt_seconds: f64) -> BTreeSet<ChunkCoord> {
        let mut required = BTreeSet::new();
        let pad = 0.05;
        for body in self.dynamic_bodies.values() {
            let aabb = body.pose.aabb;
            let vel = body.pose.state.linear_velocity;
            let step_dx = vel.x * dt_seconds;
            let step_dz = vel.z * dt_seconds;
            let swept = Aabb64 {
                min: DVec3::new(
                    aabb.min.x.min(aabb.min.x + step_dx) - pad,
                    aabb.min.y,
                    aabb.min.z.min(aabb.min.z + step_dz) - pad,
                ),
                max: DVec3::new(
                    aabb.max.x.max(aabb.max.x + step_dx) + pad,
                    aabb.max.y,
                    aabb.max.z.max(aabb.max.z + step_dz) + pad,
                ),
            };
            for c in swept.intersected_chunks(self.chunk_size) {
                if self.known_chunks.contains(&c) {
                    required.insert(c);
                }
            }
        }
        required
    }

    /// Predict collision chunks to prefetch ahead of all dynamic bodies based on velocity,
    /// braking distance, and measured chunk load latency (independent of camera look direction).
    pub fn prefetch_chunks(&self) -> Vec<ChunkCoord> {
        let mut wanted = BTreeSet::new();
        for body in self.dynamic_bodies.values() {
            for c in self.prefetcher.predict_chunks(
                &body.pose.aabb,
                body.pose.state.linear_velocity,
                self.chunk_size,
                &self.known_chunks,
            ) {
                wanted.insert(c);
            }
        }
        wanted.into_iter().collect()
    }

    /// Execute one deterministic fixed-step physics update:
    /// 1. Verify all required collision chunks are resident; if not, stall cleanly without stepping.
    /// 2. Apply tick inputs and advance `stepper.step_fixed(dt_seconds)`.
    /// 3. Update cross-chunk ownership (`owner_chunk`, `intersected_chunks`) in-place without
    ///    recreating any moving or constrained body.
    pub fn step_tick(
        &mut self,
        stepper: &mut dyn PhysicsStepper,
        tick: u64,
        dt_seconds: f64,
        input: &PhysicsStepInput,
    ) -> Result<PhysicsTickOutcome, ProtocolError> {
        if self.backend_info.is_none() {
            self.backend_info = Some(stepper.backend_info());
        }

        let required = self.required_collision_chunks(dt_seconds);
        let missing: Vec<ChunkCoord> = required
            .into_iter()
            .filter(|c| !self.resident_collision_chunks.contains(c))
            .collect();

        if !missing.is_empty() {
            let affected: Vec<String> = self
                .dynamic_bodies
                .values()
                .filter(|b| {
                    let v = b.pose.state.linear_velocity;
                    let swept = Aabb64 {
                        min: DVec3::new(
                            b.pose.aabb.min.x.min(b.pose.aabb.min.x + v.x * dt_seconds) - 0.05,
                            b.pose.aabb.min.y,
                            b.pose.aabb.min.z.min(b.pose.aabb.min.z + v.z * dt_seconds) - 0.05,
                        ),
                        max: DVec3::new(
                            b.pose.aabb.max.x.max(b.pose.aabb.max.x + v.x * dt_seconds) + 0.05,
                            b.pose.aabb.max.y,
                            b.pose.aabb.max.z.max(b.pose.aabb.max.z + v.z * dt_seconds) + 0.05,
                        ),
                    };
                    swept
                        .intersected_chunks(self.chunk_size)
                        .iter()
                        .any(|c| missing.contains(c))
                })
                .map(|b| b.entity_id.clone())
                .collect();
            self.stalled_chunks = missing.clone();
            self.stall_tick_count += 1;
            self.stall_diagnostics
                .push(PhysicsDiagnostic::MissingCollisionChunkStall {
                    tick,
                    missing_chunks: missing.clone(),
                    affected_entities: affected,
                    reason: "required collision chunk not yet resident; physics stepping paused"
                        .to_string(),
                });
            return Ok(PhysicsTickOutcome {
                tick,
                stalled: true,
                missing_chunks: missing,
                migrations: 0,
                active_contacts: self.active_contacts.len(),
            });
        }

        self.stalled_chunks.clear();
        stepper.apply_input(input)?;
        stepper.step_fixed(dt_seconds)?;
        self.stepped_tick_count += 1;

        let poses = stepper.export_dynamic_poses();
        let mut contacts = stepper.export_contacts();
        canonicalize_contacts(&mut contacts);
        self.active_contacts = contacts;

        let mut contact_map: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        for c in &self.active_contacts {
            contact_map
                .entry(c.entity_a.as_str())
                .or_default()
                .insert(c.entity_b.as_str());
            contact_map
                .entry(c.entity_b.as_str())
                .or_default()
                .insert(c.entity_a.as_str());
        }

        let mut migrations = 0usize;
        for mut pose in poses {
            if let Some(body) = self.dynamic_bodies.get_mut(&pose.entity_id) {
                pose.rotation = pose.rotation.canonicalize();
                if pose.state.contacts.is_empty() {
                    if let Some(peers) = contact_map.get(pose.entity_id.as_str()) {
                        pose.state.contacts = peers.iter().map(|s| (*s).to_string()).collect();
                    }
                } else {
                    pose.state.contacts.sort();
                    pose.state.contacts.dedup();
                }

                let new_owner = home_chunk_for_aabb(&pose.aabb, self.chunk_size);
                let new_intersected = pose.aabb.intersected_chunks(self.chunk_size);
                if new_owner != body.owner_chunk {
                    let old_owner = body.owner_chunk;
                    body.owner_chunk = new_owner;
                    body.migration_count += 1;
                    body.boundary_crossings.push((tick, old_owner, new_owner));
                    migrations += 1;
                }
                body.intersected_chunks = new_intersected;
                body.pose = pose;
            }
        }

        Ok(PhysicsTickOutcome {
            tick,
            stalled: false,
            missing_chunks: Vec::new(),
            migrations,
            active_contacts: self.active_contacts.len(),
        })
    }

    /// Merge live dynamic rigid-body transforms/rotations/AABBs/velocities/contacts on top of
    /// static visible chunk records so Worker/Snapshot export never reads back stale start poses.
    pub fn merge_snapshot_state(
        &self,
        base_entities: &[SnapshotEntityRecord],
        base_rotations: &BTreeMap<String, [f64; 4]>,
        base_initial_params: &BTreeMap<String, EntityInitialParams>,
    ) -> MergedPhysicsFrame {
        let mut entity_map: BTreeMap<String, SnapshotEntityRecord> = base_entities
            .iter()
            .map(|e| (e.entity_id.clone(), e.clone()))
            .collect();
        let mut rotations = base_rotations.clone();
        let mut initial_params = base_initial_params.clone();
        let mut entity_physics = BTreeMap::new();

        for (entity_id, body) in &self.dynamic_bodies {
            let mut rec = entity_map
                .remove(entity_id)
                .unwrap_or_else(|| body.template.clone());
            rec.position = body.pose.position;
            rec.aabb = body.pose.aabb;
            rec.home_chunk = body.owner_chunk;
            rec.intersected_chunks = body.intersected_chunks.clone();
            entity_map.insert(entity_id.clone(), rec);

            let rot_arr = body.pose.rotation.canonicalize().to_xyzw();
            if is_identity_rotation(&rot_arr) {
                rotations.remove(entity_id);
            } else {
                rotations.insert(entity_id.clone(), rot_arr);
            }

            entity_physics.insert(entity_id.clone(), body.pose.state.clone());
            initial_params.insert(entity_id.clone(), body.initial_params.clone());
        }

        MergedPhysicsFrame {
            entities: entity_map.into_values().collect(),
            entity_rotations: rotations,
            entity_physics,
            initial_entity_params: initial_params,
            physics_contacts: self.active_contacts.clone(),
            physics_stalled_chunks: self.stalled_chunks.clone(),
            physics_backend: self.backend_info.clone(),
        }
    }
}

pub fn canonicalize_contacts(contacts: &mut [PhysicsContact]) {
    for c in contacts.iter_mut() {
        if c.entity_a > c.entity_b {
            std::mem::swap(&mut c.entity_a, &mut c.entity_b);
            c.normal = -c.normal;
        }
    }
    contacts.sort_by(|a, b| {
        a.entity_a
            .cmp(&b.entity_a)
            .then_with(|| a.entity_b.cmp(&b.entity_b))
            .then_with(|| a.point.x.total_cmp(&b.point.x))
            .then_with(|| a.point.y.total_cmp(&b.point.y))
            .then_with(|| a.point.z.total_cmp(&b.point.z))
    });
}
