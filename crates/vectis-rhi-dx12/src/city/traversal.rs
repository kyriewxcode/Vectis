//! Disjoint top-down paths for the packed cluster classification kernel.
//! Derive links from the actual resident node order on load, including the
//! VG permutation. No rewritten meshlets, cross-mesh edges or disk cache.
use super::*;
use std::{
    cmp::Reverse,
    fs::File,
    io::{Read, Seek, SeekFrom},
};

const NONE: u32 = u32::MAX;
type Node = [u32; 7]; // xyz, radius, accumulated error, parent, level

struct Paths {
    // First root lanes, then extra branches sorted by decreasing parent error.
    starts: Vec<[u32; 2]>,
    child: Vec<u32>,
    roots: u32,
    radius: f32,
}

fn paths(nodes: &[Node], streamed: bool) -> Result<Paths> {
    let n = nodes.len();
    let mut widths = vec![0u32; n];
    let mut leaves = 0;
    let mut radius = 0f32;
    let mut previous = NONE;
    for node in nodes {
        let [x, y, z, r, error, ..] = node.map(f32::from_bits);
        ensure!(
            [x, y, z, r, error].iter().all(|v| v.is_finite())
                && r >= 0.
                && error >= 0.
                && (node[6] == 0) == (error == 0.),
            "bad traversal sphere or error"
        );
        leaves += usize::from(node[6] == 0);
        let priority = if node[5] == NONE {
            NONE
        } else {
            let p = node[5] as usize;
            let parent = nodes.get(p).context("bad traversal parent index")?;
            let [px, py, pz, pr, pe, ..] = parent.map(f32::from_bits);
            let distance = ((x - px).powi(2) + (y - py).powi(2) + (z - pz).powi(2)).sqrt();
            // Strict levels rule out cycles. Nested bounds and errors let
            // each side branch use just its immediate parent's predicate.
            ensure!(
                parent[6] > node[6] && pe > error && distance + r <= pr + 1e-6 * pr.max(1.),
                "non-nested traversal edge"
            );
            widths[p] = 1;
            radius = radius.max((px * px + py * py + pz * pz).sqrt() + pr);
            parent[4]
        };
        ensure!(!streamed || priority <= previous, "unordered VG refinement");
        previous = priority;
    }

    // The dense format stores a replacement as adjacent identical nodes;
    // only its representative is referenced by children. Inherited paths
    // therefore make the exact same switch as the sibling group predicate.
    let mut representative = None;
    for (i, node) in nodes.iter().enumerate() {
        if widths[i] != 0 {
            representative = Some(i);
        } else if node[6] != 0 {
            let p = representative.context("missing replacement representative")?;
            ensure!(*node == nodes[p], "inconsistent replacement group");
            widths[p] += 1;
        } else {
            representative = None;
        }
    }

    // For M coarse members replacing N >= M finer ones, give each member
    // one child. The other N-M children start guarded side branches. Each
    // meshlet is either a start or a continuation exactly once.
    let mut child = vec![NONE; n];
    let mut starts = Vec::with_capacity(leaves);
    let mut roots = 0;
    for (i, node) in nodes.iter().enumerate() {
        let id = i as u32;
        if node[5] == NONE {
            starts.push([id, NONE]);
            roots += 1;
        } else {
            let p = node[5] as usize;
            if widths[p] == 0 {
                starts.push([id, nodes[p][4]]);
            } else {
                widths[p] -= 1;
                child[p + widths[p] as usize] = id;
            }
        }
    }
    ensure!(
        roots > 0 && starts.len() == leaves && radius.is_finite(),
        "incomplete traversal paths"
    );
    if !streamed {
        starts.sort_unstable_by_key(|&[id, priority]| (Reverse(priority), id));
    }
    Ok(Paths {
        starts,
        child,
        roots,
        radius,
    })
}

// Four words per binding, then per-mesh [cluster, parent error] starts
// and one next-child index per cluster. Zero offset retains flat selection.
fn build(path: &Path, bindings: u32, instances: &[Instance], budget: u64) -> Result<Vec<u32>> {
    let mut file = File::open(path)?;
    let bytes = file.metadata()?.len();
    let streamed = path.extension().is_some_and(|ext| ext == "vg-bin");
    let capacity = budget.min(u32::MAX as u64) / 4;
    ensure!(
        u64::from(bindings) * 4 <= capacity
            && bytes >= u64::from(bindings) * 8
            && bytes <= u32::MAX as u64,
        "invalid traversal directory or insufficient budget"
    );
    let mut directory = vec![[0u32; 2]; bindings as usize];
    file.read_exact(bytemuck::cast_slice_mut(&mut directory))?;
    let mut table = vec![0u32; 4 * bindings as usize];
    let mut nodes = Vec::<Node>::new();
    let keys: BTreeSet<_> = instances
        .iter()
        .map(|i| i.draws[0].reserved as usize)
        .collect();
    let mut adaptive = 0;
    for key in keys {
        let &[first, count] = directory.get(key).context("bad traversal key")?;
        ensure!(
            first > 2 * bindings
                && (1..=65535 * 32).contains(&count)
                && (u64::from(first) + u64::from(count)) * 4 <= bytes,
            "invalid traversal directory entry"
        );
        file.seek(SeekFrom::Start(4 * u64::from(first - 1)))?;
        let mut address = [0; 4];
        file.read_exact(&mut address)?;
        let start = u32::from_le_bytes(address);
        if start == 0 {
            continue;
        }
        ensure!(
            start >= 2 * bindings
                && (start == first + count
                    || u64::from(start) + 7 * u64::from(count) < u64::from(first))
                && 4 * u64::from(start) + 28 * u64::from(count) <= bytes,
            "invalid node range at binding {key}"
        );
        file.seek(SeekFrom::Start(4 * u64::from(start)))?;
        nodes.resize(count as usize, [0; 7]);
        file.read_exact(bytemuck::cast_slice_mut(&mut nodes))?;
        let tree =
            paths(&nodes, streamed).with_context(|| format!("traversal at binding {key}"))?;
        let next = table.len() + 2 * tree.starts.len() + tree.child.len();
        ensure!(
            next as u64 <= capacity,
            "traversal exceeds remaining budget"
        );
        let offset = table.len() as u32;
        table[4 * key..4 * key + 4].copy_from_slice(&[
            offset,
            tree.roots,
            tree.starts.len() as u32,
            tree.radius.to_bits(),
        ]);
        table.extend_from_slice(tree.starts.as_flattened());
        table.extend_from_slice(&tree.child);
        adaptive += 1;
    }
    if adaptive == 0 {
        table.clear();
    }
    Ok(table)
}

pub(super) fn load(
    ctx: &mut Dx12Context,
    path: &Path,
    bindings: u32,
    instances: &[Instance],
    srv: D3D12_CPU_DESCRIPTOR_HANDLE,
    budget: u64,
) -> Result<Option<PackedTable>> {
    if matches!(
        std::env::var("VECTIS_GPU_TRAVERSAL").as_deref(),
        Ok("0" | "off" | "false")
    ) {
        return Ok(None);
    }
    let words = match build(path, bindings, instances, budget) {
        Ok(table) if table.is_empty() => return Ok(None),
        Ok(table) => table,
        Err(e) => {
            eprintln!("[core] Flat cluster selection: {e:#}");
            return Ok(None);
        }
    };
    let table = PackedTable::upload(ctx, &words, srv, budget, "packed cluster traversal")?;
    if let Some(data) = &table {
        eprintln!("[core] GPU cluster traversal {} bytes", data.payload);
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Execute the same path and branch gates as ClassifyClusters. Compare actual
    // cluster IDs, not only the triangle count, with independent flat tests.
    fn check_cut(nodes: &[Node], tree: &Paths, count: usize, floor: f32, pixels: f32, depth: f32) {
        let fits = |i: u32| {
            let [_, _, z, r, error, ..] = nodes[i as usize].map(f32::from_bits);
            error <= floor || (depth + z - r > 0.25 && error <= pixels * (depth + z - r))
        };
        let flat: Vec<_> = (0..count as u32)
            .filter(|&i| {
                let p = nodes[i as usize][5];
                fits(i) && (p == NONE || !fits(p))
            })
            .collect();
        let threshold = floor.max((depth - tree.radius - 0.01) * pixels);
        let mut actual = Vec::new();
        for &[mut i, priority] in &tree.starts {
            if priority != NONE {
                if f32::from_bits(priority) <= threshold {
                    break;
                }
                if fits(nodes[i as usize][5]) {
                    continue;
                }
            }
            while !fits(i) {
                i = tree.child[i as usize];
            }
            assert!((i as usize) < count);
            actual.push(i);
        }
        actual.sort_unstable();
        assert_eq!(flat, actual);
    }

    fn scene() -> Vec<Node> {
        let node = |level: u32, parent, error: f32| {
            [
                0,
                0,
                0,
                (1. + level as f32).to_bits(),
                error.to_bits(),
                parent,
                level,
            ]
        };
        vec![
            node(2, NONE, 9.),
            node(0, NONE, 0.), // fixed root inside the adaptive mesh
            node(1, 0, 3.),
            node(1, 0, 3.), // sibling, only cluster 2 has incoming edges
            node(0, 0, 0.),
            node(0, 2, 0.),
            node(0, 2, 0.),
            node(0, 2, 0.),
        ]
    }

    #[test]
    fn forks_and_inherited_lanes_match_flat_cuts() -> Result<()> {
        let mut nodes = scene();
        let tree = paths(&nodes, true)?;
        assert_eq!((tree.roots, tree.starts.len()), (2, 5));
        for (end, floor) in [(2, 9.), (3, 9.), (5, 3.), (7, 3.), (8, 0.)] {
            for pixels in [0., 0.01, 0.2, 0.5, 2.] {
                check_cut(&nodes, &tree, end, floor, pixels, 20.);
            }
        }
        // The all-resident emission order can put children before parents.
        nodes.rotate_left(2);
        for n in &mut nodes {
            if n[5] != NONE {
                n[5] = (n[5] + 6) % 8;
            }
        }
        assert!(paths(&nodes, true).is_err());
        let tree = paths(&nodes, false)?;
        for depth in [0., 10., 20., 100.] {
            check_cut(&nodes, &tree, nodes.len(), 0., 0.2, depth);
        }
        Ok(())
    }

    #[test]
    fn bad_group_or_edge_cannot_be_uploaded() {
        for (i, field, value) in [
            (3, 4, 4f32.to_bits()),   // siblings cannot switch separately
            (2, 5, 2),                // cycle
            (4, 5, 99),               // missing parent
            (6, 3, 100f32.to_bits()), // outside its ancestor
            (0, 4, f32::NAN.to_bits()),
        ] {
            let mut nodes = scene();
            nodes[i][field] = value;
            assert!(paths(&nodes, false).is_err());
        }
    }
}
