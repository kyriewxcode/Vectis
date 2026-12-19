// Attach to vectis-supervisor/src/lib.rs as an internal unit test.
#[cfg(test)]
#[test]
fn review_utf8_stderr_stays_readable() {
    let path = std::env::temp_dir().join(format!("vectis-stderr-{}.txt", std::process::id()));
    let log = "中".repeat(683);
    std::fs::write(&path, &log).unwrap();
    let result = std::panic::catch_unwind(|| read_log_tail(&path));
    std::fs::remove_file(&path).unwrap();
    let tail = result.expect("2049-byte UTF-8 stderr must not panic");
    assert!(!tail.is_empty() && tail.len() <= 2048 && log.ends_with(&tail));
}
