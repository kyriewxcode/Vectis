//! `vectis-mcp` — Long-lived stdio JSON-RPC 2.0 MCP Server wrapping `vectis-supervisor`.
//!
//! Strict stdio rule: ONLY JSON-RPC 2.0 protocol messages are written to stdout.
//! All worker stdout/stderr logs are captured in isolated files by `vectis-supervisor`.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use vectis_baker::build_world;
use vectis_protocol::{
    ErrorCode, InspectRequest, PickRequest, ProtocolError, SessionRunRequest, SpatialQueryRequest,
    WorkerPayload, WorkerRequest, WorldBuildRequest,
};
use vectis_supervisor::{
    inspect_snapshot, pick_snapshot, query_snapshot_spatial, RunOptions, Supervisor,
};
use vectis_world::validate_world;

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: String,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
}

fn tool_ok(val: Value) -> Value {
    let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| "{}".to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": val,
        "isError": false
    })
}

fn tool_err(err: &ProtocolError) -> Value {
    let val = serde_json::to_value(err).unwrap_or_else(|_| json!({ "message": err.to_string() }));
    let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| err.to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": val,
        "isError": true
    })
}

fn tools_list_result() -> Value {
    json!({
        "tools": [
            {
                "name": "vectis_world_validate",
                "description": "Validate .vworld and referenced .vlayer KDL files, returning exact source spans on errors.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "world_file": { "type": "string", "description": "Path to world.vworld" }
                    },
                    "required": ["world_file"]
                }
            },
            {
                "name": "vectis_build",
                "description": "Incrementally or fully bake KDL world layers into content-addressed shared meshes, .vchunk tables, and an atomically published world_revision manifest (skips Rust compilation when only layers change).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "world_file": { "type": "string" },
                        "build_dir": { "type": "string" },
                        "full_rebake": { "type": "boolean" },
                        "compile_shaders": { "type": "boolean" }
                    },
                    "required": ["world_file", "build_dir"]
                }
            },
            {
                "name": "vectis_session_run",
                "description": "Run an isolated vectis-worker session for a world_revision up to target_tick, capture Reversed-Z MRT RGB + lossless entity_id views, run optional spatial queries, and atomically publish an immutable snapshot_id.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "build_dir": { "type": "string" },
                        "world_revision": { "type": "string" },
                        "snapshot_root": { "type": "string" },
                        "mode": { "type": "string", "enum": ["replay", "bench"] },
                        "seed": { "type": "integer" },
                        "target_tick": { "type": "integer" },
                        "load_chunks": { "type": "array" },
                        "allow_backfill": { "type": "boolean" },
                        "adapter": { "type": "object" },
                        "views": { "type": "array" },
                        "spatial_query": { "type": "object" },
                        "timeout_secs": { "type": "integer" }
                    },
                    "required": ["build_dir", "snapshot_root"]
                }
            },
            {
                "name": "vectis_pick",
                "description": "Map an integer pixel (x, y) (top-left origin) on a published (snapshot_id, view_id) lossless entity_id buffer back to persistent EntityId, effective field value, and KDL source provenance.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "snapshot_root": { "type": "string" },
                        "snapshot_id": { "type": "string" },
                        "view_id": { "type": "string" },
                        "x": { "type": "integer" },
                        "y": { "type": "integer" },
                        "field_path": { "type": "string" }
                    },
                    "required": ["snapshot_root", "snapshot_id", "view_id", "x", "y"]
                }
            },
            {
                "name": "vectis_spatial_query",
                "description": "Execute exact-box overlap, region, or raycast queries on an immutable snapshot_id, reporting complete=false and missing_chunks if required chunks are not resident.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "snapshot_root": { "type": "string" },
                        "snapshot_id": { "type": "string" },
                        "query": { "type": "object" }
                    },
                    "required": ["snapshot_root", "snapshot_id", "query"]
                }
            },
            {
                "name": "vectis_ecs_inspect",
                "description": "Inspect entity fields, chunk ownership, mesh hash, and source provenance from a published snapshot's static instance table (and future dynamic ECS).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "snapshot_root": { "type": "string" },
                        "snapshot_id": { "type": "string" },
                        "entity_id": { "type": "string" },
                        "chunk": { "type": "object" },
                        "include_world_globals": { "type": "boolean" }
                    },
                    "required": ["snapshot_root", "snapshot_id"]
                }
            }
        ]
    })
}

fn dispatch_tool(supervisor: &Supervisor, name: &str, args: Value) -> Value {
    match name {
        "vectis_world_validate" => {
            let Some(world_file) = args.get("world_file").and_then(Value::as_str) else {
                return tool_err(&ProtocolError::new(
                    ErrorCode::InvalidArgument,
                    "vectis_world_validate requires string argument `world_file`",
                ));
            };
            let report = validate_world(&PathBuf::from(world_file));
            let val = serde_json::to_value(&report).unwrap_or_else(|_| json!({}));
            tool_ok(val)
        }
        "vectis_build" => {
            let req: WorldBuildRequest = match serde_json::from_value(args) {
                Ok(r) => r,
                Err(e) => {
                    return tool_err(&ProtocolError::new(
                        ErrorCode::InvalidArgument,
                        format!("invalid vectis_build arguments: {e}"),
                    ));
                }
            };
            match build_world(&req) {
                Ok(report) => tool_ok(serde_json::to_value(&report).unwrap_or_else(|_| json!({}))),
                Err(err) => tool_err(&err),
            }
        }
        "vectis_session_run" => {
            let timeout_secs = args
                .get("timeout_secs")
                .and_then(Value::as_u64)
                .unwrap_or(60);
            let req: SessionRunRequest = match serde_json::from_value(args) {
                Ok(r) => r,
                Err(e) => {
                    return tool_err(&ProtocolError::new(
                        ErrorCode::InvalidArgument,
                        format!("invalid vectis_session_run arguments: {e}"),
                    ));
                }
            };
            let run_id = supervisor.next_run_id("mcp-session");
            let wreq = WorkerRequest::SessionRun {
                run_id,
                request: Box::new(req),
            };
            let opts = RunOptions {
                timeout: Duration::from_secs(timeout_secs),
            };
            match supervisor.execute(&wreq, &opts) {
                Ok(WorkerPayload::SessionRun { report }) => {
                    tool_ok(serde_json::to_value(&*report).unwrap_or_else(|_| json!({})))
                }
                Ok(_) => tool_err(&ProtocolError::new(
                    ErrorCode::InternalError,
                    "unexpected worker payload for SessionRun",
                )),
                Err(err) => tool_err(&err),
            }
        }
        "vectis_pick" => {
            let req: PickRequest = match serde_json::from_value(args) {
                Ok(r) => r,
                Err(e) => {
                    return tool_err(&ProtocolError::new(
                        ErrorCode::InvalidArgument,
                        format!("invalid vectis_pick arguments: {e}"),
                    ));
                }
            };
            match pick_snapshot(&req) {
                Ok(res) => tool_ok(serde_json::to_value(&res).unwrap_or_else(|_| json!({}))),
                Err(err) => tool_err(&err),
            }
        }
        "vectis_spatial_query" => {
            let req: SpatialQueryRequest = match serde_json::from_value(args) {
                Ok(r) => r,
                Err(e) => {
                    return tool_err(&ProtocolError::new(
                        ErrorCode::InvalidArgument,
                        format!("invalid vectis_spatial_query arguments: {e}"),
                    ));
                }
            };
            match query_snapshot_spatial(&req) {
                Ok(res) => tool_ok(serde_json::to_value(&res).unwrap_or_else(|_| json!({}))),
                Err(err) => tool_err(&err),
            }
        }
        "vectis_ecs_inspect" => {
            let req: InspectRequest = match serde_json::from_value(args) {
                Ok(r) => r,
                Err(e) => {
                    return tool_err(&ProtocolError::new(
                        ErrorCode::InvalidArgument,
                        format!("invalid vectis_ecs_inspect arguments: {e}"),
                    ));
                }
            };
            match inspect_snapshot(&req) {
                Ok(res) => tool_ok(serde_json::to_value(&res).unwrap_or_else(|_| json!({}))),
                Err(err) => tool_err(&err),
            }
        }
        unknown => tool_err(&ProtocolError::new(
            ErrorCode::InvalidArgument,
            format!("unknown MCP tool '{unknown}'"),
        )),
    }
}

fn handle_request(supervisor: &Supervisor, req: JsonRpcRequest) -> Option<JsonRpcResponse> {
    // Notifications have no `id` and must not produce a response.
    let id = req.id?;

    match req.method.as_str() {
        "initialize" => Some(JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "vectis-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                }
            })),
            error: None,
        }),
        "ping" => Some(JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({})),
            error: None,
        }),
        "tools/list" => Some(JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(tools_list_result()),
            error: None,
        }),
        "tools/call" => {
            let Some(name) = req.params.get("name").and_then(Value::as_str) else {
                return Some(JsonRpcResponse {
                    jsonrpc: "2.0",
                    id,
                    result: None,
                    error: Some(JsonRpcError {
                        code: -32602,
                        message: "tools/call missing required `name` parameter".to_string(),
                    }),
                });
            };
            let args = req
                .params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let res = dispatch_tool(supervisor, name, args);
            Some(JsonRpcResponse {
                jsonrpc: "2.0",
                id,
                result: Some(res),
                error: None,
            })
        }
        other => Some(JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32601,
                message: format!("method not found: {other}"),
            }),
        }),
    }
}

fn main() -> ExitCode {
    let supervisor = match Supervisor::discover() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("vectis-mcp startup error: {e}");
            return ExitCode::from(1);
        }
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                eprintln!("vectis-mcp stdin read error: {e}");
                return ExitCode::from(2);
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let response = match serde_json::from_str::<JsonRpcRequest>(trimmed) {
            Ok(req) => handle_request(&supervisor, req),
            Err(e) => Some(JsonRpcResponse {
                jsonrpc: "2.0",
                id: Value::Null,
                result: None,
                error: Some(JsonRpcError {
                    code: -32700,
                    message: format!("parse error: {e}"),
                }),
            }),
        };

        if let Some(resp) = response {
            if let Ok(encoded) = serde_json::to_string(&resp) {
                if writeln!(out, "{encoded}").is_err() || out.flush().is_err() {
                    break;
                }
            }
        }
    }

    ExitCode::SUCCESS
}
