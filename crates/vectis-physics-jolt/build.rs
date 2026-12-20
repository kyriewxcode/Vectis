use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cpp/CMakeLists.txt");
    println!("cargo:rerun-if-changed=cpp/vectis_jolt_bridge.h");
    println!("cargo:rerun-if-changed=cpp/vectis_jolt_bridge.cpp");
    println!("cargo:rerun-if-changed=vendor/JoltPhysics/Build/CMakeLists.txt");

    // Expose target triple for runtime BackendMetadata diagnostics.
    if let Ok(target) = env::var("TARGET") {
        println!("cargo:rustc-env=VECTIS_PHYSICS_TARGET={target}");
    }

    // Pure-Rust fallback path: skip CMake/C++ completely when `jolt` feature is disabled.
    if env::var_os("CARGO_FEATURE_JOLT").is_none() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let cpp_dir = manifest_dir.join("cpp");
    let build_dir = out_dir.join("jolt-cmake-build");

    let double_precision = env::var_os("CARGO_FEATURE_DOUBLE_PRECISION").is_some();
    let target = env::var("TARGET").unwrap_or_default();
    let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let crt_static = target_features.split(',').any(|f| f.trim() == "crt-static");

    let mut configure = Command::new("cmake");
    configure
        .arg("-S")
        .arg(&cpp_dir)
        .arg("-B")
        .arg(&build_dir)
        .arg(format!(
            "-DDOUBLE_PRECISION={}",
            if double_precision { "ON" } else { "OFF" }
        ))
        .arg("-DCROSS_PLATFORM_DETERMINISTIC=ON");

    if target.contains("windows-msvc") {
        configure.arg("-A").arg("x64");
        configure.arg(format!(
            "-DUSE_STATIC_MSVC_RUNTIME_LIBRARY={}",
            if crt_static { "ON" } else { "OFF" }
        ));
        // Always link Release CRT (`MultiThreadedDLL` / `MultiThreaded`) to match Rust's MSVC CRT.
        configure.arg(format!(
            "-DCMAKE_MSVC_RUNTIME_LIBRARY={}",
            if crt_static {
                "MultiThreaded"
            } else {
                "MultiThreadedDLL"
            }
        ));
    } else {
        configure.arg("-DCMAKE_BUILD_TYPE=Release");
    }

    let status = configure.status().expect(
        "failed to invoke `cmake` while building vectis-physics-jolt (ensure CMake >= 3.20 is installed and on PATH)",
    );
    assert!(
        status.success(),
        "cmake configure failed for vectis-physics-jolt (exit code: {:?})",
        status.code()
    );

    let mut build = Command::new("cmake");
    build
        .arg("--build")
        .arg(&build_dir)
        .arg("--config")
        .arg("Release")
        .arg("--target")
        .arg("vectis_jolt_bridge")
        .arg("--parallel");

    let status = build
        .status()
        .expect("failed to invoke `cmake --build` for vectis-physics-jolt");
    assert!(
        status.success(),
        "cmake build failed for vectis-physics-jolt (exit code: {:?})",
        status.code()
    );

    let lib_dir = build_dir.join("lib");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    // Link order: bridge depends on Jolt, so bridge must appear before Jolt.
    println!("cargo:rustc-link-lib=static=vectis_jolt_bridge");
    println!("cargo:rustc-link-lib=static=Jolt");

    if !target.contains("windows-msvc") {
        if target.contains("apple") {
            println!("cargo:rustc-link-lib=c++");
        } else if target.contains("linux") {
            println!("cargo:rustc-link-lib=stdc++");
        }
    }
}
