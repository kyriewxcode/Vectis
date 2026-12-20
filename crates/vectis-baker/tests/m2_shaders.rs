//! Real DXC integration. These tests do not require a GPU or a graphics device.
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use vectis_baker::{build_world, load_m1_shaders, load_world_shader};
use vectis_protocol::{ErrorCode, WorldBuildRequest};
use vectis_world::{load_world_manifest, sha256_hex, WorldManifest};

static FIXTURE_COUNTER: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    root: PathBuf,
    shaders: PathBuf,
    request: WorldBuildRequest,
}

impl Fixture {
    fn new() -> Self {
        let seq = FIXTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "Vectis shaders {} {} {}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            seq,
        ));
        fs::create_dir(&root).unwrap();
        let shaders = root.join("shaders");
        fs::create_dir_all(shaders.join("inc")).unwrap();
        let request = WorldBuildRequest {
            world_file: root.join("world.vworld"),
            build_dir: root.join("build"),
            full_rebake: false,
            compile_shaders: true,
        };
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/cross_chunk_edit");
        fs::create_dir(root.join("layers")).unwrap();
        for file in [
            "world.vworld",
            "layers/base_city.vlayer",
            "layers/props_override.vlayer",
        ] {
            fs::copy(base.join(file), root.join(file)).unwrap();
        }
        fs::write(
            shaders.join("probe.hlsl"),
            r#"
#if SPECIAL
#include "inc/common.hlsli"
#else
#define COLOR 0.75
#endif
float4 shade() : SV_Target0 { return float4(COLOR * FACTOR, 0, 0, 1); }
"#,
        )
        .unwrap();
        fs::write(
            shaders.join("inc/common.hlsli"),
            "#include \"inner.hlsli\"\n",
        )
        .unwrap();
        fs::write(shaders.join("inc/inner.hlsli"), "#define COLOR 0.25\n").unwrap();
        let variant = |special| {
            json!({
                "source": "probe.hlsl", "entry":"shade", "target":"ps_6_6",
                "defines": {"SPECIAL": special, "FACTOR": "1.0"}, "options": ["-O2"]
            })
        };
        let table = json!({"plain": variant("0"), "special": variant("1")});
        fs::write(shaders.join("entries.json"), table.to_string()).unwrap();
        Self {
            root,
            shaders,
            request,
        }
    }

    fn manifest(&self) -> WorldManifest {
        load_world_manifest(&self.request.build_dir, None).unwrap()
    }

    fn read_dxil(&self, manifest: &WorldManifest, name: &str) -> Vec<u8> {
        let build = &self.request.build_dir;
        let binding = manifest
            .dependencies
            .iter()
            .find(|d| d.kind == "dxil" && d.name == name)
            .unwrap();
        let bytes = fs::read(build.join(&binding.path)).unwrap();
        assert_eq!(&bytes[..4], b"DXBC");
        assert!(bytes.windows(4).any(|w| w == b"DXIL"));
        assert_eq!(binding.sha256, sha256_hex(&bytes));
        let (compiler, loaded) = load_world_shader(build, manifest, name).unwrap();
        assert!(compiler.path.is_file());
        assert!(!compiler.version_line.is_empty());
        assert_eq!(loaded, bytes);
        bytes
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn m2_shaders_include_graph() {
    let f = Fixture::new();
    let first = build_world(&f.request).unwrap();
    assert!(first.shaders_recompiled);
    assert_eq!((first.shaders_compiled, first.shaders_reused), (2, 0));
    let v1 = f.manifest();
    let plain = f.read_dxil(&v1, "plain");
    let special = f.read_dxil(&v1, "special");
    assert_ne!(plain, special);
    let include = f.shaders.join("inc/inner.hlsli");
    assert!(v1.dependencies.iter().any(|d| d.kind == "hlsl"
        && d.name == "inc/inner.hlsli"
        && d.sha256 == sha256_hex(&fs::read(&include).unwrap())));
    let warm = build_world(&f.request).unwrap();
    assert_eq!(first.world_revision, warm.world_revision);
    assert!(!warm.shaders_recompiled);
    assert_eq!((warm.shaders_compiled, warm.shaders_reused), (0, 2));

    let layer = f.root.join("layers/base_city.vlayer");
    let moved = fs::read_to_string(&layer)
        .unwrap()
        .replace("x=252.0", "x=253.0");
    fs::write(layer, moved).unwrap();
    let edit = build_world(&f.request).unwrap();
    assert_ne!(edit.world_revision, first.world_revision);
    assert!(!edit.rust_rebuilt && !edit.shaders_recompiled);
    assert_eq!((edit.geometries_written, edit.shaders_reused), (0, 2));

    fs::write(&include, "#define COLOR 0.5\n").unwrap();
    let changed = build_world(&f.request).unwrap();
    assert_ne!(changed.world_revision, edit.world_revision);
    assert_eq!((changed.shaders_compiled, changed.shaders_reused), (1, 1));
    let v2 = f.manifest();
    assert_eq!(f.read_dxil(&v2, "plain"), plain);
    assert_ne!(f.read_dxil(&v2, "special"), special);
    assert_eq!(f.read_dxil(&v1, "special"), special);

    let table = f.shaders.join("entries.json");
    let mut entries: Value = serde_json::from_slice(&fs::read(&table).unwrap()).unwrap();
    entries["special"]["defines"]["FACTOR"] = json!("0.75");
    fs::write(&table, entries.to_string()).unwrap();
    let macros = build_world(&f.request).unwrap();
    assert_eq!((macros.shaders_compiled, macros.shaders_reused), (1, 1));
    entries["plain"]["options"] = json!(["-O1"]);
    fs::write(&table, entries.to_string()).unwrap();
    let flags = build_world(&f.request).unwrap();
    assert_eq!((flags.shaders_compiled, flags.shaders_reused), (1, 1));
    assert_ne!(flags.world_revision, macros.world_revision);
}

#[test]
fn m2_shaders_cache_failure() {
    let f = Fixture::new();
    let good = build_world(&f.request).unwrap();
    let original = f.manifest();
    let bytes = f.read_dxil(&original, "special");
    let blob = original
        .dependencies
        .iter()
        .find(|d| d.kind == "dxil" && d.name == "special")
        .unwrap();
    let mut corrupt = bytes.clone();
    *corrupt.last_mut().unwrap() ^= 1;
    fs::write(f.request.build_dir.join(&blob.path), corrupt).unwrap();
    assert!(load_world_shader(&f.request.build_dir, &original, "special").is_err());
    let repair = build_world(&f.request).unwrap();
    assert_eq!((repair.shaders_compiled, repair.shaders_reused), (1, 1));
    assert_eq!(repair.world_revision, good.world_revision);
    assert_eq!(f.read_dxil(&original, "special"), bytes);

    let include = f.shaders.join("inc/inner.hlsli");
    fs::remove_file(&include).unwrap();
    let missing = build_world(&f.request).unwrap_err();
    assert_eq!(missing.code, ErrorCode::ShaderCompileFailed);
    assert!(format!("{missing:?}").contains("inner.hlsli"));
    assert_eq!(f.manifest().world_revision, good.world_revision);

    fs::write(&include, "#define COLOR undefined_symbol\n").unwrap();
    let broken = build_world(&f.request).unwrap_err();
    assert_eq!(broken.code, ErrorCode::ShaderCompileFailed);
    assert!(broken.details.unwrap().contains("undefined_symbol"));
    assert_eq!(f.manifest().world_revision, good.world_revision);
    assert_eq!(f.read_dxil(&original, "special"), bytes);

    let disabled = build_world(&WorldBuildRequest {
        compile_shaders: false,
        ..f.request.clone()
    })
    .unwrap();
    assert!(!disabled.shaders_recompiled);
    assert_eq!((disabled.shaders_compiled, disabled.shaders_reused), (0, 0));
    assert!(load_m1_shaders(&f.request.build_dir, &f.manifest())
        .unwrap()
        .is_none());
}

#[test]
fn m2_shaders_published_m1() {
    let f = Fixture::new();
    fs::remove_file(f.shaders.join("entries.json")).unwrap();
    let report = build_world(&f.request).unwrap();
    assert_eq!(report.shaders_compiled, 5);
    let manifest = f.manifest();
    let (_, vs, ps) = load_m1_shaders(&f.request.build_dir, &manifest)
        .unwrap()
        .unwrap();
    assert_eq!(vs, f.read_dxil(&manifest, "m1_box_vs"));
    assert_eq!(ps, f.read_dxil(&manifest, "m1_box_ps"));
    assert_ne!(vs, ps);
}
