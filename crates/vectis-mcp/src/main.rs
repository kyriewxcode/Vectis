//! The reader stays responsive during baking, simulation and GPU readback.
//! Only complete JSON-RPC lines are written to stdout. Worker logs remain isolated.
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    io::{self, BufRead, Write},
    process::ExitCode,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
};
use vectis_protocol::{ErrorCode, ProtocolError};
use vectis_supervisor::{tools, Supervisor};

struct Running {
    run_id: String,
    cancel: AtomicBool,
}
type Pending = Mutex<HashMap<String, Arc<Running>>>;

fn send(message: Value) {
    let Ok(mut bytes) = serde_json::to_vec(&message) else {
        return;
    };
    bytes.push(b'\n');
    let mut output = io::stdout().lock();
    if let Err(e) = output.write_all(&bytes).and_then(|_| output.flush()) {
        eprintln!("vectis-mcp response: {e}");
    }
}
fn reply(id: Value, result: Value) {
    send(json!({"jsonrpc":"2.0","id":id,"result":result}));
}
fn error(id: Value, code: i32, why: &str) {
    send(json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":why}}));
}
fn answer(result: Result<Value, ProtocolError>, run_id: &str) -> Value {
    let failed = result.is_err();
    let data = result.unwrap_or_else(|e| json!(e));
    let text = data.to_string();
    json!({"content":[{"type":"text","text":text}],"structuredContent":data,"isError":failed,"_meta":{"run_id":run_id}})
}
fn serve(supervisor: &Supervisor) -> io::Result<()> {
    let pending = Pending::default();
    thread::scope(|scope| {
        for line in io::stdin().lock().lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let mut msg: Value = match serde_json::from_str(&line) {
                Ok(v) => v,
                Err(e) => {
                    error(Value::Null, -32700, &format!("parse error: {e}"));
                    continue;
                }
            };
            if msg["jsonrpc"] != "2.0" || !msg["method"].is_string() {
                error(msg["id"].clone(), -32600, "invalid JSON-RPC request");
                continue;
            }
            let Some(id) = msg.get("id").cloned().filter(|v| !v.is_null()) else {
                if msg["method"] == "notifications/cancelled" {
                    if let Some(request) = msg["params"].get("requestId") {
                        if let Some(job) = pending.lock().unwrap().get(&request.to_string()) {
                            job.cancel.store(true, Ordering::Release);
                        }
                    }
                }
                continue;
            };
            if !(id.is_string() || id.is_i64() || id.is_u64()) {
                error(Value::Null, -32600, "id must be a string or integer");
                continue;
            }
            let params = msg["params"].take();
            match msg["method"].as_str().unwrap() {
                "initialize" => reply(
                    id,
                    json!({"protocolVersion":"2024-11-05","capabilities":{"tools":{}},
                    "serverInfo":{"name":"vectis-mcp","version":env!("CARGO_PKG_VERSION")}}),
                ),
                "ping" => reply(id, json!({})),
                "tools/list" => reply(id, tools::list_tools()),
                "tools/call" => {
                    let Some(name) = params["name"].as_str().map(str::to_owned) else {
                        error(id, -32602, "tools/call requires name");
                        continue;
                    };
                    let args = params
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    let key = id.to_string();
                    let job = Arc::new(Running {
                        run_id: supervisor.next_run_id("mcp"),
                        cancel: AtomicBool::new(false),
                    });
                    let active = &pending;
                    {
                        let mut map = active.lock().unwrap();
                        if map.contains_key(&key) {
                            error(Value::Null, -32600, "duplicate active request id");
                            continue;
                        }
                        map.insert(key.clone(), job.clone());
                    }
                    scope.spawn(move || {
                        let result = std::panic::catch_unwind(|| {
                            tools::call(supervisor, job.run_id.clone(), &name, args, &job.cancel)
                        })
                        .unwrap_or_else(|_| {
                            Err(ProtocolError::new(
                                ErrorCode::InternalError,
                                "tool execution panicked",
                            ))
                        });
                        let response = answer(result, &job.run_id);
                        active.lock().unwrap().remove(&key);
                        reply(id, response);
                    });
                }
                other => error(id, -32601, &format!("method not found: {other}")),
            }
        }
        Ok(())
    })
}
fn main() -> ExitCode {
    let result = Supervisor::discover()
        .map_err(|e| e.to_string())
        .and_then(|supervisor| serve(&supervisor).map_err(|e| e.to_string()));
    if let Err(e) = result {
        eprintln!("vectis-mcp: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
