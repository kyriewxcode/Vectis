"""Run 'python review.py <Vectis checkout>' on Windows. Never writes to checkout sources."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from acceptance import mcp, triangle

KIT = Path(__file__).resolve().parent
LIVE_MCP = "m1_cross_chunk_edit_full_acceptance_over_live_mcp"
EXTERNAL_TESTS = frozenset({
    "review_external_ref_never_makes_a_false_complete_empty_result",
    "review_mrt_cross_chunk_and_depth",
    "review_raycast_missing_chunk_independent_of_direction_scale",
    "review_utf8_stderr_stays_readable",
    "review_syntax_diagnostic_points_to_bad_line",
    "review_bad_type_on_a_known_entity_is_reported",
    "review_published_snapshot_preserves_missing_primary_without_build_files",
    "review_closed_ray_endpoint_requires_the_chunk_containing_the_hit",
    "review_loaded_snapshot_preserves_missing_owner",
    "review_non_resident_secondary_reports_missing_owner",
})


def verify_tests(output, *, external):
    """A cargo zero exit can mean the filter selected no tests. Require positive evidence."""
    passed = []
    summaries = []
    for line in output.splitlines():
        case = re.fullmatch(r"test (\S+) \.\.\. ok", line)
        if case:
            passed.append(case[1])
        summary = re.match(r"test result: ok\. (\d+) passed; 0 failed;", line)
        if summary:
            summaries.append(int(summary[1]))
    expected = EXTERNAL_TESTS if external else {LIVE_MCP}
    minimum = len(EXTERNAL_TESTS) if external else 21
    missing = expected.difference(passed)
    if missing or len(set(passed)) < minimum or sum(summaries) != len(passed):
        raise RuntimeError(
            f"test coverage incomplete: {len(set(passed))} distinct passing tests "
            f"(minimum {minimum}), {len(passed)} passing lines, {sum(summaries)} in totals, "
            f"missing {sorted(missing)}"
        )
    print(f"Verified {len(passed)} passing tests, all required cases present.", flush=True)


def run(repo, scratch):
    work = scratch / "src"
    work.mkdir()
    # Use current source files, including new, uncommitted M1 modules.
    for filename in ("Cargo.toml", "Cargo.lock", "rustfmt.toml", "rust-toolchain.toml",
                     "rust-toolchain", "README.md", "LICENSE-MIT", "LICENSE-APACHE"):
        src = repo / filename
        if src.is_file():
            shutil.copy2(src, work / filename)
    for folder in ("crates", "shaders", "examples", "tests", ".cargo", "assets", "tools"):
        src = repo / folder
        if src.is_dir():
            shutil.copytree(src, work / folder, ignore=shutil.ignore_patterns("target", ".git"))
    target = scratch / "target"
    os.environ["CARGO_TARGET_DIR"] = str(target)
    os.environ.pop("VECTIS_WORKER_EXE", None)
    os.environ["CARGO_TERM_COLOR"] = "never"
    os.environ["TEMP"] = os.environ["TMP"] = str(scratch)
    failures = []

    def check(name, callback):
        try:
            callback()
            print("[PASS]", name, flush=True)
            return True
        except Exception as exc:
            print("[FAIL]", name, str(exc)[:1200], flush=True)
            failures.append(name)
            return False

    def cargo(title, *args, external=None):
        def invoke():
            cmd = ["cargo", *args]
            print("+", " ".join(cmd), flush=True)
            if external is None:
                subprocess.run(cmd, cwd=work, check=True, timeout=900)
                return
            result = subprocess.run(cmd, cwd=work, stdout=subprocess.PIPE, timeout=900)
            sys.stdout.buffer.write(result.stdout)
            sys.stdout.buffer.flush()
            result.check_returncode()
            verify_tests(result.stdout.decode("utf-8", errors="replace"), external=external)
        return check(title, invoke)

    cargo("format", "fmt", "--all", "--", "--check")
    if not cargo("workspace + lock", "check", "--locked", "--workspace", "--all-targets"):
        print("Blocked before runtime checks. No tests counted as passed.", flush=True)
        return 1
    cargo("clippy", "clippy", "--locked", "--workspace", "--all-targets", "--", "-D", "warnings")
    if cargo("binaries", "build", "--locked", "--workspace", "--bins"):
        check("M0 shader mutations and publication",
              lambda: triangle(target / "debug/vectis.exe", work, scratch))
        check("M1 MCP edit and undo",
              lambda: mcp(target / "debug/vectis-mcp.exe", work, scratch))
    else:
        print("[BLOCKED] M0 and M1 binary checks")
    cargo("repository tests", "test", "--locked", "--workspace", "--no-fail-fast",
          "--", "--format", "pretty", external=False)

    # Add tests only to the disposable copy. The original suite ran before this step.
    module = work / "crates/vectis-supervisor/src/lib.rs"
    with module.open("ab") as dest:
        dest.write(b"\n" + (KIT / "checks/supervisor.rs").read_bytes())
    for case, crate in (("world", "world"), ("mrt", "rhi-dx12"), ("app", "app"), ("spatial", "spatial"),
                        ("snapshot_cross_chunk", "app"), ("ray_endpoint", "spatial"),
                        ("confirmed_issues", "app")):
        tests = work / f"crates/vectis-{crate}/tests"
        tests.mkdir(parents=True, exist_ok=True)
        test = tests / f"external_review_{case}.rs"
        if test.exists():
            raise RuntimeError(f"review test file collision: {test}")
        shutil.copy2(KIT / f"checks/{case}.rs", test)
    cargo("additional regression tests", "test", "--locked", "--workspace",
          "--no-fail-fast", "review_", "--", "--format", "pretty", external=True)
    print("FAILED GROUPS: " + ", ".join(failures) if failures else "ALL GROUPS PASSED")
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("This kit requires Windows with DX12 WARP and DXC.")
    if not (args.repo / "crates/vectis-rhi-dx12").is_dir():
        parser.error("Expected the root of the Vectis Cargo workspace.")
    if not shutil.which("cargo"):
        os.environ["PATH"] = str(Path.home() / ".cargo/bin") + os.pathsep + os.environ["PATH"]
    with tempfile.TemporaryDirectory(prefix="vq-") as temp:
        sys.exit(run(args.repo.resolve(), Path(temp).resolve()))
