use thiserror::Error;

/// Structured errors returned by the Vectis Jolt physics backend.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PhysicsError {
    /// Raised when callers explicitly request the Jolt backend in a build
    /// compiled without the `jolt` Cargo feature (pure-Rust fallback path).
    #[error("physics backend '{backend}' is unavailable in this build: {reason} (hint: {hint})")]
    BackendUnavailable {
        backend: String,
        reason: String,
        hint: String,
    },

    /// Invalid input parameter (NaN/Inf, non-positive dimensions or mass, out-of-range
    /// restitution/friction, zero-length quaternion/direction, invalid timestep, etc.).
    #[error("invalid physics parameter '{field}': {reason}")]
    InvalidParameter { field: String, reason: String },

    /// Attempted to create a body whose persistent `entity_id` already exists in the world.
    #[error("duplicate physics entity_id '{entity_id}'")]
    DuplicateEntity { entity_id: String },

    /// Referenced an `entity_id` that does not exist in the physics world.
    #[error("physics entity_id '{entity_id}' not found")]
    EntityNotFound { entity_id: String },

    /// World reached its configured `max_bodies` capacity.
    #[error("physics world reached max_bodies capacity ({max_bodies})")]
    BodyLimitReached { max_bodies: u32 },

    /// Underlying Jolt shape construction failed.
    #[error("failed to construct Jolt collision shape: {detail}")]
    ShapeCreationFailed { detail: String },

    /// Simulation step reported a Jolt `EPhysicsUpdateError` bitmask.
    #[error("Jolt physics step failed (EPhysicsUpdateError bits = 0x{error_bits:08x}): {detail}")]
    StepFailed { error_bits: u32, detail: String },

    /// Constraint or joint creation/removal failed.
    #[error("physics constraint error: {detail}")]
    ConstraintFailed { detail: String },

    /// Unexpected internal FFI/backend error.
    #[error("internal Jolt backend error: {detail}")]
    InternalError { detail: String },
}

impl PhysicsError {
    pub fn invalid(field: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::InvalidParameter {
            field: field.into(),
            reason: reason.into(),
        }
    }

    pub fn backend_unavailable(reason: impl Into<String>) -> Self {
        Self::BackendUnavailable {
            backend: "jolt".to_string(),
            reason: reason.into(),
            hint: "rebuild with `--features jolt` (default feature of `vectis-physics-jolt`)"
                .to_string(),
        }
    }
}
