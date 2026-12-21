//! Material-separated, winding-preserving meshlets. A 64 KiB page holds up to sixteen 4 KiB
//! clusters, each with a 32-byte header, vertex array, 64 local triangles and magic at 4092.
//! VMS2 stores 60 vertices of 60 bytes. VMS3 appends RGBA8 after the primitive slot,
//! fitting 59 vertices of 64 bytes in the same cluster.
use super::*;

pub const CLUSTER_BYTES: usize = 4096;
pub const CLUSTERS_PER_PAGE: usize = 16;
pub const PAGE_BYTES: usize = CLUSTERS_PER_PAGE * CLUSTER_BYTES;
pub const CLUSTER_MAX_VERTS: usize = 60;
pub const CLUSTER_MAX_TRIS: usize = 64;
pub const CLUSTER_VERTEX_STRIDE: usize = 60;
pub const CLUSTER_MAGIC: &[u8; 4] = b"VMS2";
pub const COLORED_CLUSTER_MAX_VERTS: usize = 59;
pub const COLORED_CLUSTER_VERTEX_STRIDE: usize = 64;
pub const COLORED_CLUSTER_MAGIC: &[u8; 4] = b"VMS3";

const _: () = assert!(
    32 + CLUSTER_VERTEX_STRIDE * CLUSTER_MAX_VERTS + 4 * CLUSTER_MAX_TRIS <= CLUSTER_BYTES - 4
);
const _: () = assert!(
    32 + COLORED_CLUSTER_VERTEX_STRIDE * COLORED_CLUSTER_MAX_VERTS + 4 * CLUSTER_MAX_TRIS
        <= CLUSTER_BYTES - 4
);

fn invalid(message: &str) -> ProtocolError {
    ProtocolError::new(ErrorCode::BakeFailed, message.to_owned())
}

#[derive(Default)]
struct Cluster {
    colored: bool,
    vertices: Vec<u32>,
    triangles: Vec<[u8; 3]>,
}

impl Cluster {
    fn max_verts(&self) -> usize {
        if self.colored {
            COLORED_CLUSTER_MAX_VERTS
        } else {
            CLUSTER_MAX_VERTS
        }
    }

    fn push(&mut self, tri: &[u32]) -> bool {
        let n = self.vertices.len();
        let mut local = [0; 3];
        for (dest, &id) in local.iter_mut().zip(tri) {
            *dest = if let Some(i) = self.vertices.iter().position(|&v| v == id) {
                i as u8
            } else {
                self.vertices.push(id);
                (self.vertices.len() - 1) as u8
            };
        }
        if self.vertices.len() > self.max_verts() || self.triangles.len() == CLUSTER_MAX_TRIS {
            self.vertices.truncate(n);
            return false;
        }
        self.triangles.push(local);
        true
    }

    fn emit(
        &mut self,
        g: &GeometryAsset,
        primitive: u32,
        out: &mut Vec<Vec<u8>>,
    ) -> Result<(), ProtocolError> {
        if self.triangles.is_empty() {
            return Ok(());
        }
        let mut record = Vec::with_capacity(CLUSTER_BYTES);
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &index in &self.vertices {
            let v = g
                .vertices
                .get(index as usize)
                .ok_or_else(|| invalid("meshlet index out of bounds"))?;
            for i in 0..3 {
                lo[i] = lo[i].min(v.position[i]);
                hi[i] = hi[i].max(v.position[i]);
            }
        }
        for (point, count) in [(lo, self.vertices.len()), (hi, self.triangles.len())] {
            record.extend(point.into_iter().flat_map(f32::to_le_bytes));
            record.extend((count as u32).to_le_bytes());
        }
        for index in self.vertices.drain(..) {
            let v = &g.vertices[index as usize];
            record.extend(
                v.position
                    .into_iter()
                    .chain(v.normal)
                    .chain(v.tangent)
                    .chain(v.uv0)
                    .chain(v.uv1)
                    .flat_map(f32::to_le_bytes),
            );
            record.extend(primitive.to_le_bytes());
            if self.colored {
                record.extend(v.color);
            }
        }
        let (stride, magic) = if self.colored {
            (COLORED_CLUSTER_VERTEX_STRIDE, COLORED_CLUSTER_MAGIC)
        } else {
            (CLUSTER_VERTEX_STRIDE, CLUSTER_MAGIC)
        };
        record.resize(32 + stride * self.max_verts(), 0);
        for [a, b, c] in self.triangles.drain(..) {
            record.extend([a, b, c, 0]);
        }
        // Format tag lives beyond the vertex and triangle arrays.
        record.resize(CLUSTER_BYTES - 4, 0);
        record.extend(*magic);
        if out.last().is_none_or(|page| page.len() == PAGE_BYTES) {
            out.push(Vec::new());
        }
        out.last_mut().unwrap().extend(record);
        Ok(())
    }
}

/// Append a cluster whose exact membership was decided by the hierarchy builder.
pub(crate) fn emit_lod_cluster(
    g: &GeometryAsset,
    colored: bool,
    primitive: u32,
    indices: &[u32],
    out: &mut Vec<Vec<u8>>,
) -> Result<(), ProtocolError> {
    let mut cluster = Cluster {
        colored,
        ..Cluster::default()
    };
    for tri in indices.as_chunks::<3>().0 {
        if !cluster.push(tri) {
            return Err(invalid("LOD cluster exceeds VMS capacity"));
        }
    }
    cluster.emit(g, primitive, out)
}

/// Produce one page chain per geometry, shared across all materials and instances.
/// Primitive indices are local material-binding slots, never baked texture IDs.
pub fn encode(g: &GeometryAsset) -> Result<Vec<Vec<u8>>, ProtocolError> {
    let mut pages = Vec::new();
    let mut cluster = Cluster {
        colored: g.vertices.iter().any(|v| v.color != [255; 4]),
        ..Cluster::default()
    };
    let mut first = 0;
    for (p, sub) in g.submeshes.iter().enumerate() {
        let end = first + sub.index_count as usize;
        if first != sub.first_index as usize
            || end > g.indices.len()
            || !sub.index_count.is_multiple_of(3)
        {
            return Err(invalid("invalid meshlet index range"));
        }
        for tri in g.indices[first..end].as_chunks::<3>().0 {
            if !cluster.push(tri) {
                cluster.emit(g, p as u32, &mut pages)?;
                if !cluster.push(tri) {
                    return Err(invalid("triangle does not fit an empty meshlet"));
                }
            }
        }
        cluster.emit(g, p as u32, &mut pages)?;
        first = end;
    }
    if first != g.indices.len() || pages.is_empty() {
        return Err(invalid(
            "meshlet index buffer empty or incompletely partitioned",
        ));
    }
    Ok(pages)
}

/// Statistics from publishing meshlet pages for a build revision.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshletPublishStats {
    pub geometries_reused: usize,
    pub geometries_encoded: usize,
}

fn try_reuse_meshlet_pages(
    dir: &Path,
    geom_hash: &str,
    prev_manifest: &WorldManifest,
) -> Option<Vec<DependencyEntry>> {
    let prefix = format!("{geom_hash}.");
    let mut indexed: Vec<(usize, DependencyEntry)> = Vec::new();
    for dep in &prev_manifest.dependencies {
        if dep.kind != "meshlet_page" {
            continue;
        }
        let Some(rest) = dep.name.strip_prefix(&prefix) else {
            continue;
        };
        let Ok(page_idx) = rest.parse::<usize>() else {
            return None;
        };
        indexed.push((page_idx, dep.clone()));
    }
    if indexed.is_empty() {
        return None;
    }
    indexed.sort_by_key(|(idx, _)| *idx);
    for (expected_idx, (actual_idx, dep)) in indexed.iter().enumerate() {
        if *actual_idx != expected_idx {
            return None;
        }
        let full = dir.join(&dep.path);
        let meta = fs::metadata(&full).ok()?;
        let len = meta.len() as usize;
        if !meta.is_file() || len == 0 || len > PAGE_BYTES || !len.is_multiple_of(CLUSTER_BYTES) {
            return None;
        }
    }
    Some(indexed.into_iter().map(|(_, dep)| dep).collect())
}

pub(super) fn publish(
    dir: &Path,
    primary: &BTreeMap<String, GeometryAsset>,
    required_geometries: &BTreeSet<String>,
    prev_manifest: Option<&WorldManifest>,
    full_rebake: bool,
    deps: &mut Vec<DependencyEntry>,
) -> Result<MeshletPublishStats, ProtocolError> {
    let expected_formats_hash = compute_bake_format_versions_hash();
    let reuse_prev = if !full_rebake {
        prev_manifest.filter(|pm| {
            pm.dependencies.iter().any(|d| {
                d.kind == "format_version"
                    && d.name == "vectis_bake_formats"
                    && d.sha256 == expected_formats_hash
            })
        })
    } else {
        None
    };

    let mut ids: BTreeSet<_> = deps
        .iter()
        .filter(|d| d.kind == "lod_geometry")
        .map(|d| d.sha256.clone())
        .collect();
    ids.extend(primary.keys().cloned());
    ids.extend(required_geometries.iter().cloned());

    let mut stats = MeshletPublishStats::default();
    for hash in ids {
        if let Some(pm) = reuse_prev {
            if let Some(reused) = try_reuse_meshlet_pages(dir, &hash, pm) {
                deps.extend(reused);
                stats.geometries_reused += 1;
                continue;
            }
        }
        let loaded;
        let g = if let Some(g) = primary.get(&hash) {
            g
        } else {
            loaded = load_and_validate_geometry_asset(dir, &hash)?;
            &loaded.asset
        };
        for (index, bytes) in encode(g)?.into_iter().enumerate() {
            let digest = sha256_hex(&bytes);
            let path = Path::new("shared/meshlets").join(format!("{digest}.vpage"));
            let dest = dir.join(&path);
            if !fs::read(&dest).is_ok_and(|cached| cached == bytes) {
                write_atomic_bytes(&dest, &bytes)?;
            }
            deps.push(DependencyEntry {
                kind: "meshlet_page".into(),
                name: format!("{hash}.{index}"),
                path,
                sha256: digest,
            });
        }
        stats.geometries_encoded += 1;
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn word(buf: &[u8], i: usize) -> u32 {
        u32::from_le_bytes(buf[i..i + 4].try_into().unwrap())
    }
    #[test]
    fn colored_clusters_roundtrip_59_vertices_without_changing_vms2() {
        let mut g = GeometryAsset::unit_box(&Default::default());
        // Preserve the original VMS2 fixture, including its pre-fix winding.
        // The canonical box now uses outward winding on all six faces.
        g.indices = (0..6)
            .flat_map(|face| {
                let i = face * 4;
                [i, i + 1, i + 2, i, i + 2, i + 3]
            })
            .collect();
        let legacy = encode(&g).unwrap();
        assert_eq!(
            sha256_hex(&legacy[0]),
            "051cad881b7448be264d59ddfd617ca1b5556527889b31aaceb5fb3af374b360"
        );
        g.vertices.resize(60, g.vertices[0]);
        for (i, v) in g.vertices.iter_mut().enumerate() {
            v.color = [i as u8, 12, 34, 56];
        }
        g.indices = (0..57).chain([0, 57, 58, 58, 59, 0]).collect();
        g.submeshes[0].index_count = g.indices.len() as u32;
        let pages = encode(&g).unwrap();
        assert_eq!(pages[0].len(), 2 * CLUSTER_BYTES);
        assert_eq!(word(&pages[0], 12), 59);
        let mut decoded = Vec::new();
        for record in pages[0].as_chunks::<CLUSTER_BYTES>().0 {
            assert_eq!(&record[4092..], b"VMS3");
            for t in 0..word(record, 28) as usize {
                let base = 3808 + t * 4;
                for &idx in &record[base..base + 3] {
                    let p = 32 + idx as usize * 64;
                    assert_eq!(word(record, p + 56), 0);
                    let rgba = &record[p + 60..p + 64];
                    assert_eq!(&rgba[1..], &[12, 34, 56]);
                    decoded.push(u32::from(rgba[0]));
                }
            }
        }
        assert_eq!(decoded, g.indices);
    }

    #[test]
    fn m6_meshlet_roundtrip() {
        let mut g = GeometryAsset::unit_box(&Default::default());
        // Stress both the local vertex limit (60) and the triangle limit (64) with
        // distinct and degenerate triangles across multiple material ranges.
        for i in 0..3000 {
            let mut v = g.vertices[0];
            v.position = [i as f32, -(i as f32), i as f32 * 2.];
            v.tangent = [0.0, 0.0, 1.0, if i % 2 == 0 { 1.0 } else { -1.0 }];
            v.uv0 = [i as f32 * 0.001, 0.25];
            v.uv1 = [0.75, i as f32 * 0.002];
            g.vertices.push(v);
        }
        let first = g.vertices.len() as u32 - 3000;
        g.indices = (first..first + 3000)
            .chain(std::iter::repeat_n(first + 1, 600))
            .collect();
        g.submeshes = [0, 3000]
            .map(|start| GeometrySubmesh {
                first_index: start,
                index_count: if start == 0 { 3000 } else { 600 },
                local_bounds: g.local_bounds,
            })
            .into();
        let pages = encode(&g).unwrap();
        assert!(pages.len() > 2);
        assert_eq!(pages, encode(&g).unwrap());
        let mut decoded = Vec::new();
        for page in &pages {
            assert!(page.len() <= PAGE_BYTES && page.len() % CLUSTER_BYTES == 0);
            for cluster in page.as_chunks::<CLUSTER_BYTES>().0 {
                assert_eq!(&cluster[CLUSTER_BYTES - 4..], CLUSTER_MAGIC);
                let n = word(cluster, 12);
                let t = word(cluster, 28);
                assert!(
                    (1..=CLUSTER_MAX_VERTS as u32).contains(&n)
                        && (1..=CLUSTER_MAX_TRIS as u32).contains(&t)
                );
                for j in 0..t as usize {
                    let offset = 32 + CLUSTER_VERTEX_STRIDE * CLUSTER_MAX_VERTS + j * 4;
                    for &id in &cluster[offset..offset + 3] {
                        assert!((id as u32) < n);
                        let vertex = 32 + CLUSTER_VERTEX_STRIDE * id as usize;
                        let i = f32::from_bits(word(cluster, vertex)) as u32;
                        let index = i + first;
                        // tangent.w at offset 36 (24 + 12), uv1.x at offset 48, primitive at offset 56
                        let tw = f32::from_bits(word(cluster, vertex + 36));
                        assert_eq!(tw, if i.is_multiple_of(2) { 1.0 } else { -1.0 });
                        let uv1_x = f32::from_bits(word(cluster, vertex + 48));
                        assert_eq!(uv1_x, 0.75);
                        assert_eq!(word(cluster, vertex + 56), u32::from(decoded.len() >= 3000));
                        for axis in [0, 4, 8] {
                            let x = f32::from_bits(word(cluster, vertex + axis));
                            assert!(x >= f32::from_bits(word(cluster, axis)));
                            assert!(x <= f32::from_bits(word(cluster, axis + 16)));
                        }
                        decoded.push(index);
                    }
                }
            }
        }
        assert_eq!(decoded, g.indices);
        g.indices[0] = u32::MAX;
        assert!(encode(&g).is_err());
    }

    #[test]
    fn v05_meshlet_publish_reuses_unchanged_pages_from_prev_manifest() {
        let dir =
            std::env::temp_dir().join(format!("vectis_v05_meshlet_reuse_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let g = GeometryAsset::unit_box(&Default::default());
        let ghash = g.geometry_hash.clone();
        let mut primary = BTreeMap::new();
        primary.insert(ghash.clone(), g.clone());
        let mut required = BTreeSet::new();
        required.insert(ghash.clone());

        let mut deps1 = Vec::new();
        let stats1 = publish(&dir, &primary, &required, None, false, &mut deps1).unwrap();
        assert_eq!(stats1.geometries_encoded, 1);
        assert_eq!(stats1.geometries_reused, 0);
        assert!(!deps1.is_empty());

        let mut prev_deps = deps1.clone();
        prev_deps.push(DependencyEntry {
            kind: "format_version".into(),
            name: "vectis_bake_formats".into(),
            path: PathBuf::from("config/format_versions.json"),
            sha256: compute_bake_format_versions_hash(),
        });
        let prev_manifest = WorldManifest {
            format_version: CHUNK_FORMAT_VERSION,
            world_revision: "rev-prev".into(),
            world_file: PathBuf::from("world.vworld"),
            chunk_size: 256.0,
            units: "meters".into(),
            sun_angle_deg: [35.0, 55.0],
            layer_order: vec!["base".into()],
            chunks: Vec::new(),
            chunk_files: BTreeMap::new(),
            entity_chunk_index: BTreeMap::new(),
            shared_meshes: BTreeMap::new(),
            dependencies: prev_deps,
            provenance_file: PathBuf::from("revisions/rev-prev/provenance.json"),
            physics: None,
            lights: Vec::new(),
            sun_angular_radius_deg: None,
        };

        // Pass an EMPTY `primary` map and no `.vgeom` on disk: reuse MUST succeed without
        // loading `.vgeom` or re-running `encode()`!
        let mut deps2 = Vec::new();
        let stats2 = publish(
            &dir,
            &BTreeMap::new(),
            &required,
            Some(&prev_manifest),
            false,
            &mut deps2,
        )
        .unwrap();
        assert_eq!(stats2.geometries_reused, 1);
        assert_eq!(stats2.geometries_encoded, 0);
        assert_eq!(deps2, deps1);

        // `full_rebake == true` forces re-encode even when prev_manifest matches.
        let mut deps3 = Vec::new();
        let stats3 = publish(
            &dir,
            &primary,
            &required,
            Some(&prev_manifest),
            true,
            &mut deps3,
        )
        .unwrap();
        assert_eq!(stats3.geometries_reused, 0);
        assert_eq!(stats3.geometries_encoded, 1);
        assert_eq!(deps3, deps1);

        // Deleting a cached `.vpage` triggers fallback re-encode automatically.
        fs::remove_file(dir.join(&deps1[0].path)).unwrap();
        let mut deps4 = Vec::new();
        let stats4 = publish(
            &dir,
            &primary,
            &required,
            Some(&prev_manifest),
            false,
            &mut deps4,
        )
        .unwrap();
        assert_eq!(stats4.geometries_reused, 0);
        assert_eq!(stats4.geometries_encoded, 1);
        assert_eq!(deps4, deps1);

        let _ = fs::remove_dir_all(&dir);
    }
}
