use std::path::PathBuf;
use std::time::Duration;

use vectis_protocol::{AdapterSelection, RenderTriangleRequest, WorkerPayload, WorkerRequest};
use vectis_supervisor::{RunOptions, Supervisor};

fn test_supervisor() -> Supervisor {
    let worker_bin = PathBuf::from(env!("CARGO_BIN_EXE_vectis-worker"));
    Supervisor::new(worker_bin).expect("create supervisor with compiled vectis-worker")
}

#[test]
fn worker_forced_kill_returns_worker_exited_and_recovers() {
    let supervisor = test_supervisor();
    let (killed_pid, recovered_pid) = supervisor
        .verify_kill_and_recovery()
        .expect("supervisor should detect forced kill as WORKER_EXITED and recover");
    assert_ne!(killed_pid, recovered_pid);
}

#[test]
fn worker_list_adapters_and_warp_offscreen_render_through_supervisor() {
    let supervisor = test_supervisor();
    let opts = RunOptions {
        timeout: Duration::from_secs(60),
    };

    let adapters_payload = supervisor
        .execute(
            &WorkerRequest::ListAdapters {
                run_id: supervisor.next_run_id("it-adapters"),
                probe_capabilities: false,
                enable_debug_layer: true,
            },
            &opts,
        )
        .expect("ListAdapters via isolated worker");

    match adapters_payload {
        WorkerPayload::Adapters { dxc, adapters } => {
            assert!(dxc.is_some(), "dxc.exe should be discovered");
            assert!(
                !adapters.is_empty(),
                "at least WARP adapter should be listed"
            );
        }
        other => panic!("unexpected payload: {other:?}"),
    }

    let render_payload = supervisor
        .execute(
            &WorkerRequest::RenderTriangle {
                run_id: supervisor.next_run_id("it-warp-tri"),
                request: RenderTriangleRequest {
                    adapter: AdapterSelection::Warp,
                    width: 128,
                    height: 128,
                    output_png: None,
                    shader_dir: None,
                    enable_debug_layer: true,
                    enable_gbv: false,
                },
            },
            &opts,
        )
        .expect("RenderTriangle via isolated worker on WARP");

    match render_payload {
        WorkerPayload::RenderTriangle { report } => {
            assert!(
                report.all_checks_passed,
                "WARP render checks failed: {report:?}"
            );
            assert_eq!(report.bindless_compute_magic_hex, "0x56435453");
            assert!(report.debug_layer_messages.is_empty());
        }
        other => panic!("unexpected payload: {other:?}"),
    }
}
