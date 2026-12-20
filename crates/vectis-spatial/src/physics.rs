//! Physics backend boundary trait (`PhysicsWorld`) and deterministic rigid-body / raycast
//! descriptors shared between spatial queries, physics backends (`vectis-physics-jolt`), and
//! the simulation runtime.

use serde::{Deserialize, Serialize};
use vectis_math::{Aabb64, ChunkCoord, DVec3, Quat};
use vectis_protocol::{
    EntityPhysicsSpec, PhysicsBackendInfo, PhysicsBodyState, PhysicsContact, ProtocolError,
};

use crate::SpatialBackend;

/// Opaque handle returned by [`PhysicsWorld::create_body`] for a registered physics body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PhysicsBodyHandle(pub u64);

/// Creation descriptor for registering a static, dynamic, or kinematic rigid body/collider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicsBodyDesc {
    pub entity_id: String,
    pub position: DVec3,
    pub rotation: Quat,
    pub half_extents: DVec3,
    pub spec: EntityPhysicsSpec,
    /// Optional owning spatial chunk (used for cross-chunk residency and migration in M14).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home_chunk: Option<ChunkCoord>,
}

impl PhysicsBodyDesc {
    /// Validate finite transform, unit rotation, positive half-extents, and physics parameters.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.entity_id.is_empty() {
            return Err(ProtocolError::invalid_physics_params(
                None,
                "entity_id",
                "physics body entity_id must not be empty",
            ));
        }
        if !self.position.is_finite() {
            return Err(ProtocolError::invalid_physics_params(
                Some(self.entity_id.clone()),
                "position",
                "body position must be finite",
            ));
        }
        if self.rotation.try_normalize().is_none() {
            return Err(ProtocolError::invalid_physics_params(
                Some(self.entity_id.clone()),
                "rotation",
                "body rotation quaternion must be finite and non-zero",
            ));
        }
        if !self.half_extents.is_finite()
            || self.half_extents.x <= 0.0
            || self.half_extents.y <= 0.0
            || self.half_extents.z <= 0.0
        {
            return Err(ProtocolError::invalid_physics_params(
                Some(self.entity_id.clone()),
                "half_extents",
                "body half_extents must be finite and strictly positive",
            ));
        }
        self.spec.validate(&self.entity_id)
    }
}

/// Exported rigid-body world transform and conservative world AABB.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhysicsBodyTransform {
    pub position: DVec3,
    pub rotation: Quat,
    pub aabb: Aabb64,
}

/// Complete exported rigid-body state for a single entity at a simulation step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicsBodySnapshot {
    pub entity_id: String,
    pub handle: PhysicsBodyHandle,
    pub transform: PhysicsBodyTransform,
    pub state: PhysicsBodyState,
}

/// Raycast hit returned by [`PhysicsWorld::raycast`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicsRaycastHit {
    pub entity_id: String,
    pub handle: PhysicsBodyHandle,
    pub distance: f64,
    pub point: DVec3,
    pub normal: DVec3,
}

/// Detailed spatial raycast hit (including outward world normal) returned by
/// [`crate::ExactBoxSpatialIndex::raycast_with_normals`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetailedRayHit {
    pub entity_id: String,
    pub distance: f64,
    pub point: DVec3,
    pub normal: DVec3,
    pub aabb: Aabb64,
}

/// Summary counters returned by [`PhysicsWorld::step_fixed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PhysicsStepSummary {
    pub step_index: u64,
    pub body_count: usize,
    pub active_dynamic_bodies: usize,
    pub contact_count: usize,
}

/// Stable physics backend boundary extending [`SpatialBackend`] for collider/body lifecycle,
/// fixed-timestep stepping, transform/state/contact export, raycasting, and resource release.
///
/// Object-safe (`Box<dyn PhysicsWorld>`) so runtime workers can swap or disable backends cleanly.
pub trait PhysicsWorld: SpatialBackend {
    /// Metadata describing this physics backend (name, version, precision, determinism).
    fn backend_info(&self) -> PhysicsBackendInfo;

    /// Create and register a rigid body / collider in deterministic persistent-ID order.
    fn create_body(&mut self, desc: &PhysicsBodyDesc) -> Result<PhysicsBodyHandle, ProtocolError>;

    /// Remove and destroy a previously registered body by persistent `EntityId`.
    /// Returns `Ok(true)` if removed or `Ok(false)` if not present.
    fn remove_body(&mut self, entity_id: &str) -> Result<bool, ProtocolError>;

    /// Advance the physics simulation by one fixed timestep (`dt_seconds > 0.0`, e.g. `1.0 / 60.0`).
    fn step_fixed(&mut self, dt_seconds: f64) -> Result<PhysicsStepSummary, ProtocolError>;

    /// Read the latest world transform (position, rotation, world AABB) for a single body.
    fn body_transform(&self, entity_id: &str) -> Option<PhysicsBodyTransform>;

    /// Export full transforms and runtime physics states for all bodies in deterministic
    /// ascending `entity_id` order.
    fn export_body_states(&self) -> Vec<PhysicsBodySnapshot>;

    /// Export latest transforms ONLY for dynamic bodies in deterministic ascending `entity_id` order.
    fn export_dynamic_transforms(&self) -> Vec<(String, PhysicsBodyTransform)>;

    /// Export all active contacts from the latest step in deterministic sorted order.
    fn export_contacts(&self) -> Vec<PhysicsContact>;

    /// Cast a ray against physics colliders, returning hits sorted ascending by `(distance, entity_id)`.
    fn raycast(
        &self,
        origin: DVec3,
        direction: DVec3,
        max_distance: f64,
    ) -> Result<Vec<PhysicsRaycastHit>, ProtocolError>;

    /// Release all bodies, colliders, and backend allocations cleanly (idempotent).
    fn release(&mut self);
}
