//! Optional packed-scene CSM index ranges. Read the dense source one mesh
//! at a time and reuse both the original vertices and the indexed SunVS.
use super::*;
use std::io::{Seek, SeekFrom};

// A mesh too large for scratch, or an exhausted extra index budget, only
// affects shadow acceleration. Its regular indexed draw remains resident.
const MAX_MESH_BYTES: u64 = 64 << 20;
// A larger tail displaced hot geometry in the 1 km core. Keep the shadow
// optimization bounded independently of the overall scene allocation cap.
const MAX_TAIL_BYTES: u64 = 96 << 20;

#[derive(Default)]
pub(in crate::city) struct Shadows {
    pub indices: Vec<u32>,
    draws: BTreeMap<u32, Draw>,
}

fn max_scale(inst: &Instance) -> f32 {
    inst.scale.map(f32::abs).into_iter().fold(0., f32::max)
}

impl Shadows {
    pub(in crate::city) fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }

    pub(in crate::city) fn apply(&self, instances: &mut [Instance]) {
        for inst in instances {
            if let Some(&draw) = self.draws.get(&inst.material_offset) {
                let error = f32::from_bits(draw.reserved) * max_scale(inst);
                if error.is_finite() && error > 0.0 {
                    inst.draws[1] = Draw {
                        reserved: error.to_bits(),
                        ..draw
                    };
                }
            }
        }
    }
}

pub(in crate::city) fn prepare_streaming(
    lod: Option<&Path>,
    vertices: u64,
    triangles: u64,
    bindings: u32,
    unique_instances: &[Instance],
    spare: u64,
) -> Shadows {
    let c = Counts {
        vertices,
        triangles,
        instances: unique_instances.len() as u32,
        materials: 0,
        bindings,
        textures: 0,
    };
    prepare(lod, &c, unique_instances, spare)
}

pub(super) fn prepare(
    lod: Option<&Path>,
    c: &Counts,
    instances: &[Instance],
    spare: u64,
) -> Shadows {
    let Some(path) = lod else {
        return Shadows::default();
    };
    if matches!(
        std::env::var("VECTIS_PACKED_SHADOW_LOD").as_deref(),
        Ok("0" | "off" | "false")
    ) {
        return Shadows::default();
    }
    let budget = spare
        .min(MAX_TAIL_BYTES)
        .min(u32::MAX as u64 - c.triangles * 12);
    if budget < 12 {
        return Shadows::default();
    }
    // .vg-bin contains tagged detail references, not dense record addresses.
    let source = if path.extension().is_some_and(|ext| ext == "vg-bin") {
        path.with_extension("bin")
    } else {
        path.to_owned()
    };
    let result = File::open(&source)
        .map_err(anyhow::Error::from)
        .and_then(|f| read_dense(BufReader::with_capacity(1 << 20, f), c, instances, budget));
    result.unwrap_or_else(|e| {
        eprintln!(
            "[core] Using original shadow indices for {}: {e:#}",
            source.display()
        );
        Shadows::default()
    })
}

fn read_dense(
    mut file: impl Read + Seek,
    c: &Counts,
    instances: &[Instance],
    budget: u64,
) -> Result<Shadows> {
    let bytes = file.seek(SeekFrom::End(0))?;
    ensure!(
        bytes.is_multiple_of(4) && bytes <= u32::MAX as u64,
        "invalid dense LOD length"
    );
    file.rewind()?;
    let mut directory = vec![[0u32; 2]; c.bindings as usize];
    file.read_exact(bytemuck::cast_slice_mut(&mut directory))?;
    validate_lod_directory(&directory, bytes / 4, instances)?;
    let mut sources = BTreeMap::new();
    for inst in instances {
        let draw = inst.draws[0];
        let entry = sources
            .entry(inst.material_offset)
            .or_insert((draw, f32::INFINITY));
        ensure!(
            entry.0 == draw && draw.base >= 0,
            "aliased packed shadow range"
        );
        entry.1 = entry.1.min(max_scale(inst));
    }

    let mut result = Shadows::default();
    let mut scratch = Vec::new();
    let mut roots = Vec::new();
    let mut meshes = sources.into_iter().peekable();
    let mut position = directory.len() * 2;
    while let Some((key, (draw, scale))) = meshes.next() {
        let [first, count] = directory[key as usize];
        let end = meshes.peek().map_or(bytes as usize / 4, |(next, _)| {
            directory[*next as usize][0] as usize - 1
        });
        ensure!(
            first as usize == position + 1 && end >= first as usize + count as usize,
            "invalid dense LOD interval"
        );
        let words = end - position;
        let base = position;
        position = end;
        if words as u64 * 4 > MAX_MESH_BYTES {
            file.seek(SeekFrom::Start(end as u64 * 4))?;
            continue;
        }
        scratch.resize(words, 0u32);
        file.read_exact(bytemuck::cast_slice_mut(&mut scratch))?;
        if scratch[0] == 0 {
            continue; // no hierarchy, draw the original range
        }
        roots.clear();
        let error = extract(&scratch, base, count as usize, draw, c.vertices, &mut roots)?;
        // Even the coarsest cascade (4 m/texel) cannot use larger errors.
        // Avoid allocating a second range for a marginal reduction.
        if error * scale > 3.0
            || roots.len() * 10 > draw.count as usize * 9
            || (result.indices.len() + roots.len()) as u64 * 4 > budget
        {
            continue;
        }
        result.draws.insert(
            key,
            Draw {
                count: roots.len() as u32,
                first: (c.triangles * 3 + result.indices.len() as u64) as u32,
                base: draw.base,
                reserved: error.to_bits(),
            },
        );
        result.indices.extend_from_slice(&roots);
    }
    Ok(result)
}

// core_city/lod.rs: a directory of absolute word offsets, 7 words per
// selection node, then records of [AABB, source vertex IDs, packed triangles].
// A protected material may be a level-zero root beside a deep opaque tree.
fn extract(
    words: &[u32],
    base: usize,
    n: usize,
    draw: Draw,
    vertices: u64,
    out: &mut Vec<u32>,
) -> Result<f32> {
    let nodes = 1 + n;
    let mut start = nodes + 7 * n;
    ensure!(
        start <= words.len() && words[0] as usize == base + nodes,
        "invalid shadow node table"
    );
    let mut leaves = 0usize;
    let mut max_error = 0.0f32;
    for i in 0..n {
        let node = nodes + 7 * i;
        let error = f32::from_bits(words[node + 4]);
        let parent = words[node + 5];
        let level = words[node + 6];
        ensure!(
            error.is_finite() && error >= 0. && (level == 0) == (error == 0.),
            "invalid shadow node error"
        );
        ensure!(
            words[1 + i] as usize == base + start && start + 8 <= words.len(),
            "invalid shadow cluster offset"
        );
        let nv = words[start + 3] as usize;
        let nt = words[start + 7] as usize;
        let end = start + 8 + nv + nt;
        ensure!(
            (3..=64).contains(&nv) && (1..=64).contains(&nt) && end <= words.len(),
            "invalid shadow cluster size"
        );
        if level == 0 {
            leaves += 3 * nt;
        }
        if parent == u32::MAX {
            max_error = max_error.max(error);
            let ids = &words[start + 8..end - nt];
            for tri in &words[end - nt..end] {
                let [a, b, c, _] = tri.to_le_bytes();
                for local in [a, b, c] {
                    let &id = ids
                        .get(local as usize)
                        .context("invalid shadow local index")?;
                    ensure!(
                        u64::from(id) + (draw.base as u64) < vertices,
                        "invalid shadow vertex"
                    );
                    out.push(id);
                }
            }
        } else {
            let p = nodes + 7 * parent as usize;
            ensure!(
                (parent as usize) < n
                    && words[p + 6] > level
                    && f32::from_bits(words[p + 4]) > error,
                "invalid shadow parent"
            );
        }
        start = end;
    }
    ensure!(
        start == words.len()
            && leaves == draw.count as usize
            && !out.is_empty()
            && out.len() <= leaves,
        "invalid shadow coverage"
    );
    Ok(max_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn mesh() -> (Vec<u32>, Counts, [Instance; 2]) {
        let c = Counts {
            vertices: 15,
            triangles: 3,
            instances: 2,
            materials: 1,
            bindings: 1,
            textures: 1,
        };
        let mut instances = [Instance::default(); 2];
        for i in &mut instances {
            i.draws[0] = Draw {
                count: 9,
                base: 9,
                ..Draw::default()
            };
            i.scale = [1.; 3];
        }
        instances[1].scale = [-2., 1., 1.];
        // One 2-triangle leaf, a protected leaf root and a 1-triangle replacement.
        let mut words = vec![3, 3, 6, 27, 40, 52];
        for (error, parent, level) in [(0f32, 2, 0), (0., u32::MAX, 0), (0.25, u32::MAX, 1)] {
            words.extend([0, 0, 0, 0, error.to_bits(), parent, level]);
        }
        for (ids, count) in [([0, 1, 2], 2), ([3, 4, 5], 1), ([2, 1, 0], 1)] {
            words.extend([0, 0, 0, 3, 0, 0, 0, count]);
            words.extend(ids);
            for _ in 0..count {
                words.push(u32::from_le_bytes([0, 1, 2, 0]));
            }
        }
        (words, c, instances)
    }

    #[test]
    fn mixed_roots_share_indices_preserve_winding_and_scale_error() {
        let (words, c, mut instances) = mesh();
        let plan = read_dense(
            Cursor::new(bytemuck::cast_slice(&words)),
            &c,
            &instances,
            24,
        )
        .unwrap();
        assert_eq!(plan.indices, [3, 4, 5, 2, 1, 0]);
        let original = instances[0].draws[0];
        plan.apply(&mut instances);
        for (instance, error) in instances.iter().zip([0.25, 0.5]) {
            assert_eq!(instance.draws[0], original);
            assert_eq!(instance.has_far, 0);
            let d = instance.draws[1];
            assert_eq!((d.first, d.count, d.base), (9, 6, 9));
            assert_eq!(f32::from_bits(d.reserved), error);
        }
    }

    #[test]
    fn never_publish_partial_or_invalid_shadow_ranges() {
        let (words, c, instances) = mesh();
        let read = |data: &[u32], bytes| {
            read_dense(
                Cursor::new(bytemuck::cast_slice(data)),
                &c,
                &instances,
                bytes,
            )
        };
        assert!(read(&words, 23).unwrap().indices.is_empty());
        for (i, value) in [
            (3, 0x80000000),
            (11, 3),
            (24, f32::NAN.to_bits()),
            (60, 6),
            (63, 0xff),
        ] {
            let mut bad = words.clone();
            bad[i] = value;
            assert!(read(&bad, 24).is_err(), "word {i} was not checked");
        }
        assert!(read(&words[..63], 24).is_err());
        assert!(read(&[3, 1, 0, 4], 24).unwrap().indices.is_empty());
    }
}
