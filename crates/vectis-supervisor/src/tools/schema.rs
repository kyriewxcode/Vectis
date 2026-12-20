//! The schemas returned by tools/list are also the validators used by both front ends.
//! They contain only inline definitions, so validation never performs external I/O.
use super::{invalid, Result};
use serde_json::{json, Value};
use std::{collections::BTreeMap, sync::OnceLock};

fn object(fields: Value, required: &[&str]) -> Value {
    json!({"type":"object","properties":fields,"required":required,"additionalProperties":false})
}
fn list(items: Value, minimum: usize) -> Value {
    json!({"type":"array","items":items,"minItems":minimum})
}
fn int(min: i64, max: u64) -> Value {
    json!({"type":"integer","minimum":min,"maximum":max})
}
fn string() -> Value {
    json!({"type":"string","minLength":1})
}
fn flag(d: bool) -> Value {
    json!({"type":"boolean","default":d})
}
fn def(mut value: Value, default: Value) -> Value {
    value["default"] = default;
    value
}
fn one(values: &[&str]) -> Value {
    json!({"type":"string","enum":values})
}
fn number() -> Value {
    json!({"type":"number"})
}
fn vec3() -> Value {
    object(
        json!({"x":number(),"y":number(),"z":number()}),
        &["x", "y", "z"],
    )
}
fn bounds() -> Value {
    object(json!({"min":vec3(),"max":vec3()}), &["min", "max"])
}
fn chunk() -> Value {
    let n = int(i32::MIN.into(), i32::MAX as u64);
    object(json!({"x":n,"z":n}), &["x", "z"])
}
fn query(floating: bool) -> Value {
    let mut forms = vec![
        object(
            json!({"kind":one(&["overlap_all"]),"region":bounds()}),
            &["kind"],
        ),
        object(
            json!({"kind":one(&["overlap_entity"]),"entity_id":string()}),
            &["kind", "entity_id"],
        ),
        object(
            json!({"kind":one(&["region"]),"region":bounds()}),
            &["kind", "region"],
        ),
        object(
            json!({"kind":one(&["raycast"]),"origin":vec3(),"direction":vec3(),
            "max_distance":{"type":"number","exclusiveMinimum":0}}),
            &["kind", "origin", "direction", "max_distance"],
        ),
    ];
    if floating {
        forms.push(object(json!({"kind":one(&["floating"]),"region":bounds(),"entity_id":string(),
            "ground_y":def(number(),json!(0.0)),
            "tolerance":{"type":"number","minimum":0,"default":0.01,"description":"Maximum supported vertical gap in metres."},
            "support_range":{"type":"number","minimum":0,"default":1.0,"description":"Look down this many metres over the footprint, at least tolerance."}
        }),&["kind"]));
    }
    json!({"oneOf":forms})
}
fn view() -> Value {
    let positive = json!({"type":"number","exclusiveMinimum":0});
    let cam = object(
        json!({"position":vec3(),"forward":vec3(),"up":vec3(),"ortho_width":positive,
        "ortho_height":positive,"near_plane":positive,"far_plane":positive}),
        &[
            "position",
            "forward",
            "up",
            "ortho_width",
            "ortho_height",
            "near_plane",
            "far_plane",
        ],
    );
    let arr3 = json!({"type":"array","minItems":3,"maxItems":3,"items":number()});
    let persp = object(
        json!({
            "eye": arr3,
            "target": arr3,
            "up": def(arr3, json!([0.0, 1.0, 0.0])),
            "fov_y_deg": {"type":"number","exclusiveMinimum":0,"exclusiveMaximum":180},
            "near": def(positive.clone(), json!(0.25)),
            "far": def(positive.clone(), json!(8192.0))
        }),
        &["eye", "target", "fov_y_deg"],
    );
    let mut channels = list(
        one(&[
            "rgb",
            "entity_id",
            "albedo",
            "normal",
            "depth",
            "wireframe_bounds",
            "overdraw_lod",
        ]),
        1,
    );
    channels["uniqueItems"] = json!(true);
    let mut extra_channels = list(one(vectis_protocol::EXTRA_DIAGNOSTIC_CHANNELS), 0);
    extra_channels["uniqueItems"] = json!(true);
    let mut schema = object(
        json!({
            "name": {"type":"string","minLength":1,"maxLength":128},
            "camera": cam,
            "perspective_camera": persp,
            "width": int(1, 8192),
            "height": int(1, 8192),
            "channels": channels,
            "extra_channels": extra_channels,
            "exposure": positive,
            "shading_mode": one(vectis_protocol::SHADING_MODES),
            "fxaa": flag(false),
            "hdri_path": string()
        }),
        &["name", "width", "height", "channels"],
    );
    schema["anyOf"] = json!([{"required":["camera"]},{"required":["perspective_camera"]}]);
    schema
}
fn adapter() -> Value {
    let id = object(
        json!({"high":int(i32::MIN.into(),i32::MAX as u64),"low":int(0,u32::MAX as u64)}),
        &["high", "low"],
    );
    json!({"oneOf":[object(json!({"mode":one(&["warp","high_performance"])}),&["mode"]),
        object(json!({"mode":one(&["luid"]),"luid":id}),&["mode","luid"])],"default":{"mode":"high_performance"}})
}
fn weather() -> Value {
    let mut schema = object(
        json!({
            "enabled": flag(false),
            "coverage": {"type":"number","minimum":0,"maximum":1,"default":0.58},
            "transition": object(json!({"target":{"type":"number","minimum":0,"maximum":1},
                "ticks":int(1,u64::MAX)}), &["target","ticks"]),
            "time_seconds": {"type":"number","minimum":0,"default":0,
                "description":"Cloud phase at tick zero, sampled at 60 ticks per second and wrapped every 8192 seconds."},
            "seed": def(int(0, u32::MAX.into()),json!(42))
        }),
        &[],
    );
    schema["description"] = json!("Volumetric clouds and moving sunlight shadows. Frozen at the captured tick for all views and replays.");
    schema
}
fn rendering() -> Value {
    let positive = json!({"type":"number","exclusiveMinimum":0});
    let mut extra_channels = list(one(vectis_protocol::EXTRA_DIAGNOSTIC_CHANNELS), 0);
    extra_channels["uniqueItems"] = json!(true);
    object(
        json!({
            "mesh_shaders": flag(false),
            "virtual_geometry": {"type":"boolean","default":false,"description":"Implies mesh_shaders. Page budget is independent of the indexed scene."},
            "mesh_budget": def(int(1,u64::MAX),json!(vectis_protocol::RenderOptions::default().mesh_budget)),
            "dxr": flag(false),
            "hi_z": flag(false),
            "shadows": flag(false),
            "physical_sky": flag(false),
            "exposure": positive,
            "shading_mode": one(vectis_protocol::SHADING_MODES),
            "fxaa": flag(false),
            "hdri_path": string(),
            "extra_channels": extra_channels,
            "local_lights": flag(true),
            "soft_shadows": flag(false),
            "sun_angular_radius_deg": {"type":"number","exclusiveMinimum":0,"maximum":45},
            "local_shadows": flag(false),
            "ibl_mode": def(one(vectis_protocol::IBL_MODES), json!("split_sum")),
            "ibl_intensity": {"type":"number","minimum":0,"maximum":64},
            "rtao_radius": {"type":"number","minimum":0.05,"maximum":100,"description":"DXR ambient occlusion radius in metres. Requires dxr."}
        }),
        &[],
    )
}
fn physics() -> Value {
    let gravity = json!({"type":"array","minItems":3,"maxItems":3,"items":number(),"default":[0.0,-9.81,0.0]});
    object(
        json!({
            "enabled": flag(false),
            "backend": def(one(&["disabled","jolt"]), json!("disabled")),
            "fixed_dt_hz": def(int(1, 1000), json!(60)),
            "gravity": gravity,
            "substeps": def(int(1, 32), json!(1)),
            "large_world_mode": def(one(&["auto","world_f64","local_origin"]), json!("auto"))
        }),
        &[],
    )
}
fn physics_input_track() -> Value {
    let segment = object(
        json!({
            "name": {"type":"string"},
            "start_tick": int(0, u64::MAX),
            "end_tick": int(0, u64::MAX),
            "throttle": {"type":"number","minimum":-1.0,"maximum":1.0,"default":0.0},
            "brake": {"type":"number","minimum":0.0,"maximum":1.0,"default":0.0},
            "steer": {"type":"number","minimum":-1.0,"maximum":1.0,"default":0.0},
            "handbrake": {"type":"number","minimum":0.0,"maximum":1.0,"default":0.0}
        }),
        &["start_tick", "end_tick"],
    );
    let inline_track = object(
        json!({
            "schema_version": def(int(1, 1), json!(1)),
            "world": {"type":"string"},
            "description": {"type":"string"},
            "vehicle_entity_id": string(),
            "fixed_dt_hz": def(int(1, 1000), json!(60)),
            "total_ticks": int(0, u64::MAX),
            "segments": list(segment, 0)
        }),
        &["vehicle_entity_id", "segments"],
    );
    json!({
        "oneOf": [string(), inline_track],
        "description": "Optional recorded 60 Hz vehicle driving track (file path to JSON track or inline track object)."
    })
}
fn stream() -> Value {
    let sample = json!({"type":"array","minItems":3,"maxItems":3,"items":number()});
    object(
        json!({"track":list(sample,1),"radius":def(int(0,u32::MAX as u64),json!(1)),
        "mode":one(&["replay","bench"]),"seed":int(0,u64::MAX),
        "max_chunks":def(int(1,u64::MAX),json!(16)),
        "cpu_budget":def(int(1,u64::MAX),json!(524288)),
        "gpu_budget":def(int(0,u64::MAX),json!(0)),
        "timeout_ms":def(int(1,u64::MAX),json!(5000))}),
        &["track"],
    )
}

fn contract() -> Vec<Value> {
    let id = json!({"type":"string","pattern":"^[A-Za-z0-9_-]{1,180}$"});
    let mut tools = Vec::new();
    let mut register = |name: &str, description: &str, mut schema: Value| {
        if matches!(name, "build" | "session_run" | "camera_capture") {
            schema["properties"]["timeout_secs"] = def(int(1, u64::MAX), json!(60));
            schema["properties"]["timeout_ms"] = int(1, u64::MAX);
            schema["not"] = json!({"required":["timeout_ms","timeout_secs"]});
        }
        if matches!(name, "session_run" | "camera_capture") {
            schema["properties"]["adapter"] = adapter();
            schema["properties"]["enable_debug_layer"] = flag(true);
            schema["properties"]["enable_gbv"] = flag(false);
            schema["properties"]["world_revision"] = id.clone();
        }
        tools.push(
            json!({"name":format!("vectis_{name}"),"description":description,"inputSchema":schema}),
        );
    };
    register("world_validate","Validate a KDL world and its layers, assets and fields. Diagnostics contain source locations.",
        object(json!({"world_file":string()}),&["world_file"]));
    register("build","Bake one world revision. Incremental by default. Layer-only changes reuse Rust and shared meshes.",
        object(json!({"world_file":string(),"build_dir":string(),"full_rebake":flag(false),"compile_shaders":flag(false)}),
            &["world_file","build_dir"]));
    let mut session = object(
        json!({"build_dir":string(),"snapshot_root":string(),
            "mode":def(one(&["replay","bench"]),json!("replay")),"seed":def(int(0,u64::MAX),json!(42)),
            "target_tick":{"type":"integer","minimum":0,"maximum":u64::MAX,"default":300,"description":"Static default 300. Streaming defaults to the trajectory length."},
            "capture_tick":int(0,u64::MAX),"stream_config":stream(),"replay_log":string(),
            "retention_secs":{"type":"integer","minimum":1,"maximum":u64::MAX/1000,"description":"Default retains until explicit expiry."},
            "load_chunks":list(chunk(),0),"allow_backfill":flag(false),"shader_dir":string(),
            "views":def(list(view(),0),json!([])),"spatial_query":query(false),"weather":weather(),
            "rendering":rendering(),
            "physics":physics(),
            "physics_input_track":physics_input_track(),
            "hold_before_publish_ms":def(int(0,u64::MAX),json!(0)),"hold_before_publish_ready_file":string()
        }),
        &["build_dir", "snapshot_root"],
    );
    session["allOf"] = json!([{"not":{"required":["stream_config","load_chunks"]}},
        {"if":{"required":["replay_log"]},"then":{"required":["stream_config"]}}]);
    register("session_run","Simulate to capture_tick and publish once, optionally capturing views and a spatial query. A stream_config track contains one XYZ sample per tick. Replay pins revision and commit order.",session);
    let mut capture = object(
        json!({"snapshot_root":string(),"snapshot_id":id,
        "action":def(one(&["capture","release","replay","expire"]),json!("capture")),"views":list(view(),0),
        "replay_build_dir":string()}),
        &["snapshot_root", "snapshot_id"],
    );
    capture["allOf"] = json!([
        {"if":{"properties":{"action":{"const":"capture"}}},"then":{"required":["views"],"properties":{"views":{"minItems":1}}}},
        {"if":{"required":["action"],"properties":{"action":{"enum":["release","expire"]}}},"then":{"properties":{"views":{"maxItems":0}}}},
        {"if":{"required":["replay_build_dir"]},"then":{"required":["action"],"properties":{"action":{"const":"replay"}}}}
    ]);
    register("camera_capture","Append an atomic batch to a retained snapshot. Release drops only render assets. Replay creates a new snapshot from the original build and log. Expire ends access.",capture);
    register("pick","Resolve a top-left integer pixel using the specified snapshot and view. Returns field value, source span, source_stale, M23 pixel-to-material/texture/UV/channel provenance, and M28 pixel-to-local-light radiance/shadow/provenance attribution.",
        object(json!({"snapshot_root":string(),"snapshot_id":id,"view_id":string(),"x":int(0,u32::MAX as u64),
            "y":int(0,u32::MAX as u64),"field_path":string()}),&["snapshot_root","snapshot_id","view_id","x","y"]));
    let mut spatial = object(
        json!({"snapshot_root":string(),"snapshot_id":id,
        "query":query(true),"queries":list(query(true),1)}),
        &["snapshot_root", "snapshot_id"],
    );
    spatial["oneOf"] = json!([{"required":["query"]},{"required":["queries"]}]);
    register("spatial_query","One query or an ordered batch against one snapshot BVH. Missing chunks mean incomplete. Mesh bounds are candidates. Floating support uses positive horizontal overlap.",spatial);
    register("ecs_inspect","Filter entities and local lights by entity_id, light_id, chunk and fields. compare_snapshot_id supplies the baseline for before/after changes across entities, lights and world globals, including provenance.",
        object(json!({"snapshot_root":string(),"snapshot_id":id,"entity_id":string(),"light_id":string(),"chunk":chunk(),
            "fields":list(string(),1),"include_world_globals":flag(false),"compare_snapshot_id":id}),
            &["snapshot_root","snapshot_id"]));
    tools
}

struct Registry {
    description: Value,
    validators: BTreeMap<String, jsonschema::Validator>,
}
fn registry() -> &'static Registry {
    static TABLE: OnceLock<Registry> = OnceLock::new();
    TABLE.get_or_init(|| {
        let tools = contract();
        let validators = tools
            .iter()
            .map(|tool| {
                let name = tool["name"].as_str().expect("tool name");
                (
                    name.to_owned(),
                    jsonschema::validator_for(&tool["inputSchema"]).expect("static tool schema"),
                )
            })
            .collect();
        Registry {
            description: json!({"tools":tools}),
            validators,
        }
    })
}
pub fn list_tools() -> Value {
    registry().description.clone()
}
pub fn validate(name: &str, value: &Value) -> Result<()> {
    let validator = registry()
        .validators
        .get(name)
        .ok_or_else(|| invalid(format!("unknown tool {name}")))?;
    if let Err(e) = validator.validate(value) {
        let location = e.instance_path().to_string();
        let summary = e.to_string();
        let message = if summary.len() > 350 {
            format!(
                "invalid value at {location}. Inspect the tool schema for allowed fields and types"
            )
        } else {
            format!("{name}{location}: {summary}")
        };
        return Err(invalid(message).with_details(format!("arguments{location}")));
    }
    Ok(())
}
