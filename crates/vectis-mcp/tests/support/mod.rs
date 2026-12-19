//! Each test talks to a real long-lived server over newline-delimited JSON-RPC.
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

pub struct Client {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    next: u64,
    pub catalog: Value,
}

pub fn sibling(bin: &str) -> PathBuf {
    let exe = PathBuf::from(env!("CARGO_BIN_EXE_vectis-mcp"));
    let candidate = exe.with_file_name(format!("{bin}{}", std::env::consts::EXE_SUFFIX));
    if !candidate.is_file() {
        let mut cmd = Command::new(env!("CARGO"));
        cmd.args(["build", "--offline", "--locked", "--bin", bin]);
        if !cfg!(debug_assertions) {
            cmd.arg("--release");
        }
        assert!(cmd.status().unwrap().success());
    }
    assert!(candidate.is_file(), "{}", candidate.display());
    candidate
}

impl Client {
    pub fn new() -> Self {
        let worker = std::env::var_os("VECTIS_WORKER_EXE")
            .map(PathBuf::from)
            .unwrap_or_else(|| sibling("vectis-worker"));
        let mut child = Command::new(env!("CARGO_BIN_EXE_vectis-mcp"))
            .env("VECTIS_WORKER_EXE", worker)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut this = Self {
            child,
            input,
            output,
            next: 0,
            catalog: Value::Null,
        };
        let init = this.rpc(
            "initialize",
            json!({"protocolVersion":"2024-11-05","capabilities":{}}),
        );
        assert_eq!(init["serverInfo"]["name"], "vectis-mcp");
        this.send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
        this.catalog = this.rpc("tools/list", json!({}));
        assert_eq!(this.catalog["tools"].as_array().unwrap().len(), 7);
        this
    }
    pub fn send(&mut self, v: Value) {
        writeln!(self.input, "{v}").unwrap();
        self.input.flush().unwrap();
    }
    pub fn start(&mut self, method: &str, params: Value) -> u64 {
        self.next += 1;
        self.send(json!({"jsonrpc":"2.0","id":self.next,"method":method,"params":params}));
        self.next
    }
    pub fn read(&mut self) -> Value {
        let mut line = String::new();
        assert!(
            self.output.read_line(&mut line).unwrap() > 0,
            "unexpected EOF from vectis-mcp"
        );
        let resp: Value = serde_json::from_str(&line).expect("non-protocol stdout");
        assert_eq!(resp["jsonrpc"], "2.0");
        assert!(resp.get("error").is_none(), "{resp}");
        resp
    }
    pub fn rpc(&mut self, method: &str, params: Value) -> Value {
        let id = self.start(method, params);
        let mut resp = self.read();
        assert_eq!(resp["id"], id);
        resp["result"].take()
    }
    pub fn request(&mut self, name: &str, args: Value) -> Value {
        self.rpc(
            "tools/call",
            json!({"name":format!("vectis_{name}"),"arguments":args}),
        )
    }
    pub fn call(&mut self, name: &str, args: Value) -> Value {
        let mut reply = self.request(name, args);
        assert_eq!(
            reply["isError"], false,
            "{name}: {}",
            reply["structuredContent"]
        );
        reply["structuredContent"].take()
    }
}
impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
