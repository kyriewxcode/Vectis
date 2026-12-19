use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use vectis_baker::build_world;
use vectis_city::{generate, low_camera};
use vectis_protocol::WorldBuildRequest;
use vectis_world::{import_gltf_static, load_asset_catalog, load_baked_chunk, load_world_manifest};

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("vectis-city-{tag}-{}-{id}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut result = BTreeMap::new();
    for item in fs::read_dir(dir).unwrap() {
        let path = item.unwrap().path();
        let name = path.file_name().unwrap();
        if path.is_dir() {
            for (child, bytes) in files(&path) {
                result.insert(Path::new(name).join(child), bytes);
            }
        } else {
            result.insert(name.into(), fs::read(&path).unwrap());
        }
    }
    result
}

#[test]
fn m2_city_reproducible() {
    let root = Scratch::new("repeat");
    let mut previous = BTreeSet::new();
    for n in [256, 1024, 10_000] {
        let a = root.0.join(format!("a{n}"));
        let b = root.0.join(format!("b{n}"));
        fs::create_dir(&a).unwrap();
        let report = generate(&a, n).unwrap();
        assert_eq!(report, generate(&b, n).unwrap());
        assert!(
            files(&a) == files(&b),
            "n={n} produced different source files"
        );
        assert_eq!(report.instances, n);
        assert_eq!(report.chunks, 64);
        assert!(a.join(&report.texture).is_file());
        assert_eq!(
            read_json(&a.join("report.json")),
            serde_json::to_value(&report).unwrap()
        );

        let base = fs::read_to_string(a.join("layers/base_city.vlayer")).unwrap();
        let ids = base
            .lines()
            .filter_map(|line| line.strip_prefix("entity "))
            .map(str::to_owned)
            .collect::<BTreeSet<_>>();
        assert_eq!(ids.len(), n);
        assert!(previous.is_subset(&ids));
        previous = ids;
        assert_eq!(base.lines().filter(|s| s.ends_with(".gltf\"")).count(), n);
        assert!(generate(&a, n).is_err());
        assert!(files(&a) == files(&b));
    }

    let occupied = root.0.join("occupied");
    fs::create_dir(&occupied).unwrap();
    fs::write(occupied.join("world.vworld"), "hand edited").unwrap();
    assert!(generate(&occupied, 256).is_err());
    assert_eq!(
        fs::read_to_string(occupied.join("world.vworld")).unwrap(),
        "hand edited"
    );
    assert_eq!(files(&occupied).len(), 1);
    for n in [0, usize::MAX] {
        assert!(generate(&root.0.join("invalid"), n).is_err());
        assert!(!root.0.join("invalid").exists());
    }
}

#[test]
fn m2_city_bake_fixture() {
    let root = Scratch::new("bake");
    let city = root.0.join("city");
    let report = generate(&city, 256).unwrap();
    let build = root.0.join("build");
    let request = WorldBuildRequest {
        world_file: city.join("world.vworld"),
        build_dir: build.clone(),
        full_rebake: false,
        compile_shaders: false,
    };
    let near = build_world(&request).unwrap();
    assert_eq!((near.total_entities, near.total_chunks), (256, 64));
    let manifest = load_world_manifest(&build, None).unwrap();
    let catalog = load_asset_catalog(&build, &near.world_revision).unwrap();
    assert_eq!(manifest.sun_angle_deg, [35., 55.]);
    assert_eq!(manifest.chunk_size, 256.);
    assert_eq!(catalog.geometries.len(), 3);
    assert_eq!(catalog.textures.len(), 65);
    assert_eq!(
        catalog.assets["assets/landmark.gltf"].submesh_materials,
        catalog.assets["assets/shelter.gltf"].submesh_materials
    );
    let mut houses = BTreeSet::new();
    let mut primaries = BTreeMap::new();
    let mut expected_refs = BTreeSet::new();
    let mut actual_refs = BTreeSet::new();
    for &coord in &manifest.chunks {
        assert!((0..8).contains(&coord.x) && (0..8).contains(&coord.z));
        let chunk = load_baked_chunk(&build, &manifest, coord).unwrap().unwrap();
        let district = format!("assets/district_{}_{}.gltf", coord.x, coord.z);
        let textures = &catalog.assets[&district].texture_hashes;
        assert_eq!(textures.len(), 1);
        assert!(houses.insert(&textures[0]));
        assert!(chunk.instances.iter().any(|inst| inst.asset == district));
        for inst in chunk.instances {
            assert_eq!(inst.home_chunk, coord);
            assert_eq!(catalog.assets[&inst.asset].kind, "gltf");
            assert_eq!(inst.aabb.min.y, 0.);
            assert!(primaries.insert(inst.entity_id.clone(), coord).is_none());
            for &other in &inst.intersected_chunks {
                if other != coord {
                    assert_eq!(inst.asset, "assets/shelter.gltf");
                    assert!(expected_refs.insert((other, coord, inst.entity_id.clone())));
                }
            }
            match inst.entity_id.as_str() {
                "city_A" | "city_B" => {
                    let x = if inst.entity_id == "city_A" {
                        252.
                    } else {
                        261.5
                    };
                    assert_eq!(inst.asset, "assets/landmark.gltf");
                    assert_eq!((inst.aabb.min.x, inst.aabb.max.x), (x - 1., x + 1.));
                    assert_eq!((inst.aabb.min.z, inst.aabb.max.z), (127., 129.));
                    assert!((1.0..100.0).contains(&inst.aabb.max.y));
                }
                _ => assert!(inst.aabb.max.z < 112. || inst.aabb.min.z > 144.),
            }
        }
        for r in chunk.external_refs {
            assert!(actual_refs.insert((coord, r.primary_chunk, r.entity_id)));
        }
    }
    assert_eq!(houses.len(), 64);
    assert_eq!(primaries, manifest.entity_chunk_index);
    assert_eq!(primaries["city_A"].x, 0);
    assert_eq!(primaries["city_B"].x, 1);
    assert_eq!(actual_refs, expected_refs);
    assert_eq!(actual_refs.len(), 56);
    let start = read_json(&city.join("assets/district_0_0.gltf"));
    assert_eq!(
        report.texture,
        format!("assets/{}", start["images"][0]["uri"].as_str().unwrap())
    );

    // Bake an actual lower-detail variant using only the public LOD description.
    let lods = read_json(&city.join("lods.json"));
    let layer_path = city.join("layers/base_city.vlayer");
    let mut layer = fs::read_to_string(&layer_path).unwrap();
    assert_eq!(lods.as_object().unwrap().len(), catalog.assets.len());
    for name in catalog.assets.keys() {
        let pair = &lods[name];
        assert_eq!(pair[0]["asset"].as_str().unwrap(), name);
        let far = pair[1]["asset"].as_str().unwrap();
        let full = import_gltf_static(&city.join(name)).unwrap();
        let simple = import_gltf_static(&city.join(far)).unwrap();
        assert_eq!(full.local_bounds, simple.local_bounds);
        assert!(full.geometry.triangle_count() > simple.geometry.triangle_count());
        for (level, mesh) in [full.geometry, simple.geometry].iter().enumerate() {
            assert_eq!(pair[level]["first_index"], 0);
            assert_eq!(pair[level]["index_count"], mesh.index_count());
        }
        layer = layer.replace(name, far);
    }
    fs::write(layer_path, layer).unwrap();
    let far = build_world(&request).unwrap();
    assert_ne!(near.world_revision, far.world_revision);
    assert_eq!(far.total_entities, 256);
    assert_eq!(far.textures_written, 0);
    let variant = load_world_manifest(&build, None).unwrap();
    assert_eq!(variant.entity_chunk_index, manifest.entity_chunk_index);
}

#[test]
fn m2_city_solid_landmarks() {
    let city = Scratch::new("solids");
    generate(&city.0, 256).unwrap();
    for file in ["landmark.gltf", "landmark_far.gltf"] {
        let mesh = import_gltf_static(&city.0.join("assets").join(file))
            .unwrap()
            .geometry;
        // Weld the integer positions across UV seams. Each directed edge on a
        // closed solid needs exactly one opposing edge, including the diagonals.
        let mut edges = BTreeSet::new();
        let mut volume6 = 0;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = std::array::from_fn(|k| {
                mesh.vertices[tri[k] as usize].position.map(|v| {
                    assert!(matches!(v, -1.0 | 0.0 | 1.0));
                    v as i32
                })
            });
            for (p, q) in [(a, b), (b, c), (c, a)] {
                assert!(edges.insert((p, q)));
            }
            let determinant = a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0]);
            assert!(determinant > 0, "inward or degenerate triangle");
            volume6 += determinant;
        }
        assert!(edges.iter().all(|&(a, b)| edges.contains(&(b, a))));
        assert_eq!(volume6, 6 * 2 * 2 * 2);
    }
}

#[test]
fn m2_city_camera_positions() {
    let root = Scratch::new("tracks");
    generate(&root.0, 10_000).unwrap();
    let low = read_json(&root.0.join("tracks/low.json"));
    let high = read_json(&root.0.join("tracks/high.json"));
    for step in 0..=4 {
        let pos = low_camera(1 + step * 250, 1001);
        assert_eq!(
            serde_json::to_value(pos).unwrap(),
            low["positions"][step as usize]
        );
        assert_eq!(pos[0], if step % 2 == 0 { 128. } else { 1920. });
        assert_eq!(pos[2], pos[0]);
        assert!(high["positions"][step as usize][1].as_f64().unwrap() > 1000.);
    }
    assert_eq!(low_camera(1, 1), low_camera(1000, 1000));
    assert_eq!(low_camera(126, 1001), [1024., 24., 1024.]);
}

#[test]
fn m6_arcade_geometry_and_views() {
    let root = Scratch::new("arcade");
    let city = root.0.join("city");
    let copy = root.0.join("copy");
    for path in [&city, &copy] {
        let report = vectis_city::generate_arcade(path, 10_000).unwrap();
        assert_eq!((report.chunks, report.instances), (64, 10_000));
    }
    assert!(files(&city) == files(&copy));
    assert!(vectis_city::generate_arcade(&city, 10_000).is_err());
    let views = read_json(&city.join("tracks/arcade.json"));
    for name in ["street", "facade", "district"] {
        assert_eq!(views[name]["eye"].as_array().unwrap().len(), 3);
        assert_eq!(views[name]["target"].as_array().unwrap().len(), 3);
    }
    let layer = fs::read_to_string(city.join("layers/base_city.vlayer")).unwrap();
    for name in ["forum", "belvedere", "prism", "terrace"] {
        assert!(layer.contains(&format!("assets/{name}.gltf")));
        let import = |suffix: &str| {
            import_gltf_static(&city.join(format!("assets/{name}{suffix}.gltf"))).unwrap()
        };
        let (near, far) = (import(""), import("_far"));
        assert_eq!(near.local_bounds, far.local_bounds);
        assert!(near.geometry.triangle_count() > 1000);
        assert!(near.geometry.triangle_count() > far.geometry.triangle_count() * 8);
    }
}
