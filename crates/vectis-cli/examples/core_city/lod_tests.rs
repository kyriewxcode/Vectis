use super::*;

#[test]
fn indexed_reduction_keeps_the_perimeter_and_rejects_trivial_savings() -> Result<()> {
    // A fan has just one removable interior vertex. Disjoint triangles in
    // the same group make a two-triangle saving too small for a VMS page.
    let mut g = GeometryAsset::unit_box(&Default::default());
    let mut points = vec![[0., 0.], [2., 0.], [2., 2.], [0., 2.], [1., 1.]];
    g.indices = vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
    for x in 4..16 {
        let i = points.len() as u32;
        let x = x as f32;
        points.extend([[x, 0.], [x + 0.5, 0.], [x, 1.]]);
        g.indices.extend([i, i + 1, i + 2]);
    }
    g.vertices = points
        .into_iter()
        .map(|[x, y]| GltfVertex {
            position: [x, y, 0.],
            normal: [0., 0., 1.],
            tangent: [1., 0., 0., 1.],
            uv0: [x, y],
            uv1: [0.; 2],
            color: [255; 4],
        })
        .collect();
    g.submeshes = vec![GeometrySubmesh {
        first_index: 0,
        index_count: g.indices.len() as u32,
        local_bounds: g.local_bounds,
    }];
    g.vertex_count = g.vertices.len() as u32;
    g.index_count = g.indices.len() as u32;
    let h = build_indexed(&g, |_| true).unwrap();
    assert_eq!(h.nodes.len(), 2);
    assert_eq!(h.nodes[0].parent, Some(1));
    assert_eq!(h.clusters[1].len(), 14 * 3);
    assert!(!h.clusters[1].contains(&4));
    for i in 0..g.vertex_count {
        if i != 4 {
            assert!(h.clusters[1].contains(&i));
        }
    }
    assert_eq!(vectis_baker::cluster_lod::build(&g).unwrap().nodes.len(), 1);
    assert_eq!(build_indexed(&g, |_| false).unwrap().nodes.len(), 1);
    Ok(())
}

// Two instances of the same opaque surface plus a masked copy with nonzero
// base vertex. This exercises directory keys, local indices and flat meshes.
fn sample() -> Result<tempfile::TempDir> {
    let root = tempfile::tempdir()?;
    let dir = root.path();
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for y in 0..=16 {
        for x in 0..=16 {
            vertices.push([
                (x as f32).to_bits(),
                (y as f32).to_bits(),
                0,
                0x80200,
                0x803ff,
                0,
                0,
                u32::MAX,
            ]);
            if x < 16 && y < 16 {
                let i: u32 = y * 17 + x;
                indices.extend([i, i + 1, i + 17, i + 17, i + 1, i + 18]);
            }
        }
    }
    let count = indices.len() as u32;
    let mut inst = Instance::default();
    inst.draws[0].count = count;
    let mut second = inst;
    second.draws[0].first = count;
    second.draws[0].base = vertices.len() as i32;
    second.material_offset = 1;
    fs::write(dir.join("instances.bin"), cast_slice(&[inst, inst, second]))?;
    fs::write(
        dir.join("materials.bin"),
        cast_slice(&[
            Material::default(),
            Material {
                flags: MAT_FLAG_ALPHA_MASK,
                ..Default::default()
            },
        ]),
    )?;
    fs::write(dir.join("bindings.bin"), cast_slice(&[0u32, 1]))?;
    fs::write(dir.join("vertices.bin"), cast_slice(&vertices.repeat(2)))?;
    fs::write(dir.join("indices.bin"), cast_slice(&indices.repeat(2)))?;
    fs::write(dir.join("geometry.json"), "{}")?;
    Ok(root)
}

#[test]
fn leaves_round_trip_and_corrupt_cache_rebuilds() -> Result<()> {
    let tmp = sample()?;
    let dir = tmp.path();
    let path = prepare(dir)?;
    let words = rows::<u32>(dir, "cluster-lod.bin")?;
    let original = rows::<u32>(dir, "indices.bin")?;
    let m: Manifest = serde_json::from_slice(&fs::read(path.with_extension("json"))?)?;
    assert_eq!(
        (
            m.stats.meshes,
            m.stats.instances,
            m.stats.adaptive_instances
        ),
        (2, 3, 2)
    );
    assert!(m.stats.protected_leaves > 0 && m.stats.root_triangles < m.stats.triangles);
    for k in 0..2 {
        let first = words[k * 2] as usize;
        let count = words[k * 2 + 1] as usize;
        let nodes = words[first - 1] as usize;
        assert_eq!(nodes == 0, k == 1);
        let mut leaf_tris = Vec::new();
        for id in 0..count {
            if nodes != 0 {
                let node = nodes + 7 * id;
                let parent = words[node + 5];
                if parent != u32::MAX {
                    assert!((parent as usize) < count);
                    assert!(words[nodes + 7 * parent as usize + 6] > words[node + 6]);
                }
                if words[node + 6] != 0 {
                    continue;
                }
            }
            let b = words[first + id] as usize;
            let nv = words[b + 3] as usize;
            let nt = words[b + 7] as usize;
            let ids = &words[b + 8..b + 8 + nv];
            for &tri in &words[b + 8 + nv..b + 8 + nv + nt] {
                let [a, b, c, _] = tri.to_le_bytes();
                leaf_tris.push([a, b, c].map(|i| ids[i as usize]));
            }
        }
        let mut expected = original[..original.len() / 2].as_chunks::<3>().0.to_vec();
        expected.sort_unstable();
        leaf_tris.sort_unstable();
        assert_eq!(leaf_tris, expected);
    }
    let mut bytes = fs::read(&path)?;
    bytes[32] ^= 1;
    fs::write(&path, &bytes)?;
    assert_eq!(fs::read(prepare(dir)?)?, cast_slice::<_, u8>(&words));
    Ok(())
}

#[test]
fn ambiguous_keys_and_mixed_primitive_triangles_fail() -> Result<()> {
    let tmp = sample()?;
    let dir = tmp.path();
    let mut instances = rows::<Instance>(dir, "instances.bin")?;
    instances[1].draws[0].base += 1;
    fs::write(dir.join("instances.bin"), cast_slice(&instances))?;
    assert!(meshes(dir, 2).is_err());
    let mut vertices = rows::<[u32; 8]>(dir, "vertices.bin")?;
    vertices[0][4] |= 1 << 20;
    fs::write(dir.join("vertices.bin"), cast_slice(&vertices))?;
    assert!(geometry(dir, instances[0].draws[0], 2).is_err());
    Ok(())
}
