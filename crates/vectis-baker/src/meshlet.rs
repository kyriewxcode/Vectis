//! Material-separated, winding-preserving `VMS2` meshlets. Each independently hashed 64 KiB page
//! holds up to sixteen 4 KiB cluster records. Each cluster holds up to 60 60-byte GPU vertices
//! (`position[3], normal[3], tangent[4], uv0[2], uv1[2], primitive`) and 64 triangles:
//! `32 + 60*60 + 64*4 = 3888 <= 4092` bytes, with `b"VMS2"` magic footer at `[4092..4096]`.
use super::*;

pub const CLUSTER_BYTES: usize = 4096;
pub const CLUSTERS_PER_PAGE: usize = 16;
pub const PAGE_BYTES: usize = CLUSTERS_PER_PAGE * CLUSTER_BYTES;
pub const CLUSTER_MAX_VERTS: usize = 60;
pub const CLUSTER_MAX_TRIS: usize = 64;
pub const CLUSTER_VERTEX_STRIDE: usize = 60;
pub const CLUSTER_MAGIC: &[u8; 4] = b"VMS2";

const _: () = assert!(32 + CLUSTER_VERTEX_STRIDE * CLUSTER_MAX_VERTS + 4 * CLUSTER_MAX_TRIS <= CLUSTER_BYTES - 4);

fn invalid(message: &str) -> ProtocolError {
    ProtocolError::new(ErrorCode::BakeFailed, message.to_owned())
}

#[derive(Default)]
struct Cluster {
    vertices: Vec<u32>,
    triangles: Vec<[u8; 3]>,
}

impl Cluster {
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
        if self.vertices.len() > CLUSTER_MAX_VERTS || self.triangles.len() == CLUSTER_MAX_TRIS {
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
        }
        record.resize(32 + CLUSTER_VERTEX_STRIDE * CLUSTER_MAX_VERTS, 0);
        for [a, b, c] in self.triangles.drain(..) {
            record.extend([a, b, c, 0]);
        }
        // Format tag lives beyond the vertex and triangle arrays.
        record.resize(CLUSTER_BYTES - 4, 0);
        record.extend(*CLUSTER_MAGIC);
        if out.last().is_none_or(|page| page.len() == PAGE_BYTES) {
            out.push(Vec::new());
        }
        out.last_mut().unwrap().extend(record);
        Ok(())
    }
}

/// Produce one page chain per geometry, shared across all materials and instances.
/// Primitive indices are local material-binding slots, never baked texture IDs.
pub fn encode(g: &GeometryAsset) -> Result<Vec<Vec<u8>>, ProtocolError> {
    let mut pages = Vec::new();
    let mut cluster = Cluster::default();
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

pub(super) fn publish(
    dir: &Path,
    primary: &BTreeMap<String, GeometryAsset>,
    deps: &mut Vec<DependencyEntry>,
) -> Result<(), ProtocolError> {
    let mut ids: BTreeSet<_> = deps
        .iter()
        .filter(|d| d.kind == "lod_geometry")
        .map(|d| d.sha256.clone())
        .collect();
    ids.extend(primary.keys().cloned());
    for hash in ids {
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
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn word(buf: &[u8], i: usize) -> u32 {
        u32::from_le_bytes(buf[i..i + 4].try_into().unwrap())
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
                        assert_eq!(tw, if i % 2 == 0 { 1.0 } else { -1.0 });
                        let uv1_x = f32::from_bits(word(cluster, vertex + 48));
                        assert_eq!(uv1_x, 0.75);
                        assert_eq!(
                            word(cluster, vertex + 56),
                            u32::from(decoded.len() >= 3000)
                        );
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
}
