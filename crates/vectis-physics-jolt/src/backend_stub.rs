use crate::error::PhysicsError;
use crate::types::{
    BackendMetadata, BodyDesc, BodyHandle, BodyState, CharacterDesc, CharacterInput,
    CharacterState, CollisionLayer, ContactPair, HingeJointDesc, RagdollConfig, RagdollState,
    RaycastHit, StepStats, SwingTwistJointDesc, VehicleDesc, VehicleInput, VehicleState,
    WorldConfig, DEFAULT_FIXED_DT_SECONDS, JOLT_GIT_COMMIT, JOLT_GIT_TAG, JOLT_VERSION,
};
use crate::validate::{
    validate_and_normalize_quat, validate_body_desc, validate_character_desc,
    validate_character_input, validate_dt, validate_hinge_joint, validate_ragdoll_config,
    validate_raycast, validate_swing_twist_joint, validate_vec3_finite, validate_vehicle_desc,
    validate_vehicle_input, validate_world_config,
};

/// Pure-Rust fallback stub compiled when the `jolt` feature is disabled.
///
/// Attempting to construct a `JoltPhysicsWorld` returns [`PhysicsError::BackendUnavailable`]
/// with a clear diagnostic message while allowing downstream crates to compile cleanly
/// without C++/CMake/Jolt.
#[derive(Debug)]
pub struct JoltPhysicsWorld {
    config: WorldConfig,
    world_origin: [f64; 3],
    step_index: u64,
}

pub fn is_jolt_available() -> bool {
    false
}

pub fn backend_metadata() -> BackendMetadata {
    BackendMetadata {
        backend_name: "unavailable".to_string(),
        available: false,
        jolt_version: JOLT_VERSION.to_string(),
        jolt_git_tag: JOLT_GIT_TAG.to_string(),
        jolt_git_commit: JOLT_GIT_COMMIT.to_string(),
        jolt_abi_configuration: "disabled (compiled without `jolt` feature)".to_string(),
        double_precision: false,
        cross_platform_deterministic: false,
        single_threaded_default: true,
        target_triple: option_env!("VECTIS_PHYSICS_TARGET")
            .unwrap_or("unknown")
            .to_string(),
        crate_version: env!("CARGO_PKG_VERSION").to_string(),
    }
}

fn unavailable() -> PhysicsError {
    PhysicsError::backend_unavailable(
        "crate `vectis-physics-jolt` was compiled without the `jolt` feature",
    )
}

impl JoltPhysicsWorld {
    pub fn new(config: WorldConfig) -> Result<Self, PhysicsError> {
        validate_world_config(&config)?;
        Err(unavailable())
    }

    pub fn config(&self) -> &WorldConfig {
        &self.config
    }

    pub fn world_origin(&self) -> [f64; 3] {
        self.world_origin
    }

    pub fn step_index(&self) -> u64 {
        self.step_index
    }

    pub fn body_count(&self) -> usize {
        0
    }

    pub fn contains_entity(&self, _entity_id: &str) -> bool {
        false
    }

    pub fn register_collision_group_filter(
        &mut self,
        _group_id: u32,
        _num_sub_groups: u32,
        _disabled_pairs: &[(u32, u32)],
    ) -> Result<(), PhysicsError> {
        Err(unavailable())
    }

    pub fn add_body(&mut self, desc: &BodyDesc) -> Result<BodyHandle, PhysicsError> {
        validate_body_desc(desc)?;
        Err(unavailable())
    }

    pub fn add_bodies_sorted(
        &mut self,
        bodies: &[BodyDesc],
    ) -> Result<Vec<BodyHandle>, PhysicsError> {
        for desc in bodies {
            validate_body_desc(desc)?;
        }
        Err(unavailable())
    }

    pub fn remove_body(&mut self, _entity_id: &str) -> Result<(), PhysicsError> {
        Err(unavailable())
    }

    pub fn optimize_broad_phase(&mut self) -> Result<(), PhysicsError> {
        Err(unavailable())
    }

    pub fn step(&mut self, dt_seconds: f64) -> Result<StepStats, PhysicsError> {
        validate_dt(dt_seconds)?;
        Err(unavailable())
    }

    pub fn step_fixed_60hz(&mut self) -> Result<StepStats, PhysicsError> {
        self.step(DEFAULT_FIXED_DT_SECONDS)
    }

    pub fn body_state(&self, _entity_id: &str) -> Result<BodyState, PhysicsError> {
        Err(unavailable())
    }

    pub fn all_body_states(&self) -> Result<Vec<BodyState>, PhysicsError> {
        Err(unavailable())
    }

    pub fn set_body_transform(
        &mut self,
        _entity_id: &str,
        position: [f64; 3],
        rotation: [f64; 4],
        _activate: bool,
    ) -> Result<(), PhysicsError> {
        validate_vec3_finite("position", position)?;
        validate_and_normalize_quat("rotation", rotation)?;
        Err(unavailable())
    }

    pub fn set_body_velocities(
        &mut self,
        _entity_id: &str,
        linear_velocity: [f64; 3],
        angular_velocity: [f64; 3],
    ) -> Result<(), PhysicsError> {
        validate_vec3_finite("linear_velocity", linear_velocity)?;
        validate_vec3_finite("angular_velocity", angular_velocity)?;
        Err(unavailable())
    }

    pub fn add_force(&mut self, _entity_id: &str, force: [f64; 3]) -> Result<(), PhysicsError> {
        validate_vec3_finite("force", force)?;
        Err(unavailable())
    }

    pub fn add_impulse(&mut self, _entity_id: &str, impulse: [f64; 3]) -> Result<(), PhysicsError> {
        validate_vec3_finite("impulse", impulse)?;
        Err(unavailable())
    }

    pub fn add_torque(&mut self, _entity_id: &str, torque: [f64; 3]) -> Result<(), PhysicsError> {
        validate_vec3_finite("torque", torque)?;
        Err(unavailable())
    }

    pub fn set_body_active(&mut self, _entity_id: &str, _active: bool) -> Result<(), PhysicsError> {
        Err(unavailable())
    }

    pub fn set_collision_layer(
        &mut self,
        _entity_id: &str,
        _layer: CollisionLayer,
    ) -> Result<(), PhysicsError> {
        Err(unavailable())
    }

    pub fn shift_world_origin(&mut self, new_origin: [f64; 3]) -> Result<(), PhysicsError> {
        validate_vec3_finite("new_origin", new_origin)?;
        Err(unavailable())
    }

    pub fn active_contacts(&self) -> Vec<ContactPair> {
        Vec::new()
    }

    pub fn contacts_for_entity(&self, _entity_id: &str) -> Vec<ContactPair> {
        Vec::new()
    }

    pub fn raycast_closest(
        &self,
        origin: [f64; 3],
        direction: [f64; 3],
        max_distance: f64,
    ) -> Result<Option<RaycastHit>, PhysicsError> {
        self.raycast_closest_filtered(origin, direction, max_distance, None)
    }

    pub fn raycast_closest_filtered(
        &self,
        origin: [f64; 3],
        direction: [f64; 3],
        max_distance: f64,
        _ignore_entity_id: Option<&str>,
    ) -> Result<Option<RaycastHit>, PhysicsError> {
        validate_raycast(origin, direction, max_distance)?;
        Err(unavailable())
    }

    pub fn raycast_all(
        &self,
        origin: [f64; 3],
        direction: [f64; 3],
        max_distance: f64,
        _ignore_entity_id: Option<&str>,
    ) -> Result<Vec<RaycastHit>, PhysicsError> {
        validate_raycast(origin, direction, max_distance)?;
        Err(unavailable())
    }

    pub fn add_swing_twist_joint(
        &mut self,
        desc: &SwingTwistJointDesc,
    ) -> Result<u64, PhysicsError> {
        validate_swing_twist_joint(desc)?;
        Err(unavailable())
    }

    pub fn add_hinge_joint(&mut self, desc: &HingeJointDesc) -> Result<u64, PhysicsError> {
        validate_hinge_joint(desc)?;
        Err(unavailable())
    }

    pub fn remove_constraint(&mut self, _constraint_id: u64) -> Result<(), PhysicsError> {
        Err(unavailable())
    }

    pub fn jolt_live_body_count(&self) -> usize {
        0
    }

    pub fn constraint_count(&self) -> usize {
        0
    }

    pub fn add_vehicle(&mut self, desc: &VehicleDesc) -> Result<BodyHandle, PhysicsError> {
        validate_vehicle_desc(desc)?;
        Err(unavailable())
    }

    pub fn remove_vehicle(&mut self, _entity_id: &str) -> Result<(), PhysicsError> {
        Err(unavailable())
    }

    pub fn set_vehicle_input(
        &mut self,
        _entity_id: &str,
        input: VehicleInput,
    ) -> Result<(), PhysicsError> {
        validate_vehicle_input(&input)?;
        Err(unavailable())
    }

    pub fn vehicle_state(&self, _entity_id: &str) -> Result<VehicleState, PhysicsError> {
        Err(unavailable())
    }

    pub fn vehicle_seat_occupant(
        &self,
        _vehicle_id: &str,
        _seat_index: usize,
    ) -> Result<Option<&str>, PhysicsError> {
        Err(unavailable())
    }

    pub fn add_character(&mut self, desc: &CharacterDesc) -> Result<u64, PhysicsError> {
        validate_character_desc(desc)?;
        Err(unavailable())
    }

    pub fn remove_character(&mut self, _entity_id: &str) -> Result<(), PhysicsError> {
        Err(unavailable())
    }

    pub fn step_character(
        &mut self,
        _entity_id: &str,
        input: CharacterInput,
        dt_seconds: f64,
    ) -> Result<CharacterState, PhysicsError> {
        validate_character_input(&input)?;
        validate_dt(dt_seconds)?;
        Err(unavailable())
    }

    pub fn character_state(&self, _entity_id: &str) -> Result<CharacterState, PhysicsError> {
        Err(unavailable())
    }

    pub fn character_enter_vehicle(
        &mut self,
        _character_id: &str,
        _vehicle_id: &str,
        _seat_index: usize,
    ) -> Result<CharacterState, PhysicsError> {
        Err(unavailable())
    }

    pub fn character_exit_vehicle(
        &mut self,
        _character_id: &str,
        exit_offset_local: [f64; 3],
    ) -> Result<CharacterState, PhysicsError> {
        validate_vec3_finite("exit_offset_local", exit_offset_local)?;
        Err(unavailable())
    }

    pub fn character_trigger_ragdoll(
        &mut self,
        _character_id: &str,
        impact_velocity: [f64; 3],
        config: Option<&RagdollConfig>,
    ) -> Result<RagdollState, PhysicsError> {
        validate_vec3_finite("impact_velocity", impact_velocity)?;
        if let Some(cfg) = config {
            validate_ragdoll_config(cfg)?;
        }
        Err(unavailable())
    }

    pub fn character_ragdoll_state(
        &self,
        _character_id: &str,
    ) -> Result<Option<RagdollState>, PhysicsError> {
        Err(unavailable())
    }

    pub fn character_recover_from_ragdoll(
        &mut self,
        _character_id: &str,
    ) -> Result<CharacterState, PhysicsError> {
        Err(unavailable())
    }
}
