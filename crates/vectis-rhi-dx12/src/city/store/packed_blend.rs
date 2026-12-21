//! Compact, mesh-local BLEND draws for immutable packed geometry. Original
//! draw slots, vertex IDs, primitive IDs and source triangle order are retained.
use anyhow::{ensure, Context, Result};
use bytemuck::{cast_slice, cast_slice_mut, Pod, Zeroable};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    time::UNIX_EPOCH,
};
use vectis_math::{camera::dot3, Frustum, Quat32, Vec3};
use vectis_render::scene::{Command, Draw, Instance, Material, MAT_FLAG_ALPHA_BLEND};
use vectis_world::sha256_hex;

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Range {
    // Original first index for a contiguous run, or relative to the compact
    // tail for a mesh with interleaved transparent and opaque primitives.
    first: u32,
    count: u32,
    compact: u32,
    lo: [f32; 3],
    hi: [f32; 3],
}

struct Source {
    key: u32,
    draw: Draw,
    end: usize,
}

#[derive(Default)]
pub struct Plan {
    ranges: BTreeMap<u32, Range>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Copy)]
pub struct Candidate {
    chunk: usize,
    sort_center: [f32; 3],
    center: [f32; 3],
    extent: [f32; 3],
    command: Command,
}

pub fn commands(
    queue: &[Candidate],
    origins: &[[f32; 4]],
    frustum: &Frustum,
) -> Vec<Command> {
    let mut visible: Vec<_> = queue
        .iter()
        .filter_map(|item| {
            let origin = origins[item.chunk];
            let relative = |p: [f32; 3]| std::array::from_fn(|i| origin[i] + p[i]);
            frustum.classify(relative(item.center), item.extent, false)?;
            let depth = dot3(frustum.planes[4], relative(item.sort_center));
            Some((depth, item.command))
        })
        .collect();
    // Same stable back-to-front ordering and ID tie break as scene::blend_commands.
    visible.sort_by(|a, b| b.0.total_cmp(&a.0));
    visible.into_iter().map(|(_, cmd)| cmd).collect()
}

impl Plan {
    pub fn queue(&self, instances: &[(u32, Instance)], tail_first: u32) -> Result<Vec<Candidate>> {
        let mut queue = Vec::with_capacity(instances.len());
        for &(slot, inst) in instances {
            let range = self
                .ranges
                .get(&inst.material_offset)
                .context("missing BLEND range")?;
            if range.count == 0 {
                continue;
            }
            let mut command = inst.command(slot, 0);
            command.count = range.count;
            command.first = if range.compact != 0 {
                tail_first
                    .checked_add(range.first)
                    .context("BLEND draw offset overflow")?
            } else {
                range.first
            };
            let (center, extent) = bounds(&inst, range);
            queue.push(Candidate {
                chunk: inst.chunk as usize,
                sort_center: inst.center,
                center,
                extent,
                command,
            });
        }
        Ok(queue)
    }
}

// Transform all eight corners once. This handles nonuniform and reflected
// scales, and the guard covers f32 cancellation in the shader's transform.
fn bounds(inst: &Instance, range: &Range) -> ([f32; 3], [f32; 3]) {
    let q = Quat32::from_xyzw(inst.rotation);
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut magnitude = 0f32;
    for bits in 0..8 {
        let [x, y, z] = std::array::from_fn(|i| {
            let p = if bits & (1 << i) == 0 {
                range.lo[i]
            } else {
                range.hi[i]
            };
            p * inst.scale[i]
        });
        magnitude = magnitude.max(x.abs() + y.abs() + z.abs());
        let p = q.rotate_vec3(Vec3::new(x, y, z));
        for (i, v) in [p.x, p.y, p.z].into_iter().enumerate() {
            let world = inst.position[i] + v;
            lo[i] = lo[i].min(world);
            hi[i] = hi[i].max(world);
        }
    }
    let center = std::array::from_fn(|i| 0.5 * lo[i] + 0.5 * hi[i]);
    let extent = std::array::from_fn(|i| {
        let pad = 1e-5 * (1. + magnitude + inst.position[i].abs());
        (hi[i] - center[i]).max(center[i] - lo[i]) + pad
    });
    (center, extent)
}

fn read<T: Pod>(file: &mut File, first: u64, count: u32) -> Result<Vec<T>> {
    let stride = size_of::<T>() as u64;
    ensure!(
        first + u64::from(count) <= file.metadata()?.len() / stride,
        "BLEND geometry range exceeds packed file"
    );
    file.seek(SeekFrom::Start(first * stride))?;
    let mut data = vec![T::zeroed(); count as usize];
    file.read_exact(cast_slice_mut(&mut data))?;
    Ok(data)
}

fn extract(
    source: &Source,
    flags: &[u8],
    vb: &mut File,
    ib: &mut File,
    tail: &mut Vec<u32>,
) -> Result<Range> {
    let draw = source.draw;
    ensure!(
        draw.count.is_multiple_of(3) && draw.base >= 0,
        "invalid BLEND source draw"
    );
    let indices = read::<u32>(ib, draw.first.into(), draw.count)?;
    let max = *indices.iter().max().context("empty packed draw")?;
    let vertices = read::<[u32; 8]>(
        vb,
        draw.base as u64,
        max.checked_add(1).context("vertex overflow")?,
    )?;
    let mut range = Range {
        lo: [f32::INFINITY; 3],
        hi: [f32::NEG_INFINITY; 3],
        ..Range::default()
    };
    let mut first = None;
    let start = tail.len();
    for (id, tri) in indices.as_chunks::<3>().0.iter().enumerate() {
        let slots = tri.map(|i| vertices[i as usize][4] >> 20);
        let binding = source.key as usize + slots[0] as usize;
        ensure!(
            slots == [slots[0]; 3] && binding < source.end,
            "invalid packed BLEND primitive"
        );
        if flags[binding] == 0 {
            continue;
        }
        let begin = *first.get_or_insert(id * 3);
        if id * 3 != begin + range.count as usize && range.compact == 0 {
            // Copy the first run only if a later run actually requires a new IB range.
            tail.extend_from_slice(&indices[begin..begin + range.count as usize]);
            range.compact = 1;
        }
        if range.compact != 0 {
            tail.extend_from_slice(tri);
        }
        range.count += 3;
        for &vertex in tri {
            for axis in 0..3 {
                let x = f32::from_bits(vertices[vertex as usize][axis]);
                ensure!(x.is_finite(), "non-finite packed BLEND position");
                range.lo[axis] = range.lo[axis].min(x);
                range.hi[axis] = range.hi[axis].max(x);
            }
        }
    }
    range.first = if range.compact != 0 {
        start.try_into()?
    } else {
        draw.first + first.unwrap_or_default() as u32
    };
    Ok(range)
}

// Local derived cache for trusted immutable packs. Bind it to geometry file
// generations and the exact effective alpha modes and draw ranges, independent
// of instance placement. A cache miss, corruption or read-only folder is safe.
fn fingerprint(dir: &Path, flags: &[u8], sources: &[Source]) -> Result<String> {
    let mut bytes = b"VECTIS_PACKED_BLEND_V1".to_vec();
    for filename in ["vertices.bin", "indices.bin"] {
        let meta = dir.join(filename).metadata()?;
        bytes.extend(meta.len().to_le_bytes());
        bytes.extend(
            meta.modified()?
                .duration_since(UNIX_EPOCH)?
                .as_nanos()
                .to_le_bytes(),
        );
    }
    bytes.extend_from_slice(flags);
    for s in sources {
        bytes.extend_from_slice(cast_slice(&[
            s.key,
            s.end as u32,
            s.draw.first,
            s.draw.count,
            s.draw.base as u32,
        ]));
    }
    Ok(sha256_hex(&bytes))
}

fn cached(path: &Path, key: &str, sources: &[Source]) -> Result<Plan> {
    let mut f = File::open(path)?;
    let mut header = [0u8; 128];
    f.read_exact(&mut header)?;
    ensure!(&header[..64] == key.as_bytes(), "stale BLEND cache");
    let ranges_bytes = sources.len() * size_of::<Range>();
    let length = f
        .metadata()?
        .len()
        .checked_sub(128)
        .context("short BLEND cache")?;
    let maximum: u64 = sources.iter().map(|s| u64::from(s.draw.count) * 4).sum();
    ensure!(
        length >= ranges_bytes as u64
            && length <= ranges_bytes as u64 + maximum
            && length.is_multiple_of(4),
        "invalid BLEND cache size"
    );
    let mut payload = vec![0u32; length as usize / 4];
    f.read_exact(cast_slice_mut(&mut payload))?;
    ensure!(
        sha256_hex(cast_slice(&payload)).as_bytes() == &header[64..],
        "corrupt BLEND cache"
    );
    let entries: &[Range] = cast_slice(&payload[..ranges_bytes / 4]);
    let ranges = sources
        .iter()
        .zip(entries)
        .map(|(s, r)| (s.key, *r))
        .collect();
    payload.drain(..ranges_bytes / 4);
    Ok(Plan {
        ranges,
        indices: payload,
    })
}

fn publish(path: &Path, key: &str, plan: &Plan) -> Result<()> {
    let entries = plan.ranges.values().copied().collect::<Vec<_>>();
    let mut payload = Vec::<u8>::with_capacity(
        size_of_val(entries.as_slice()) + size_of_val(plan.indices.as_slice()),
    );
    payload.extend_from_slice(cast_slice(&entries));
    payload.extend_from_slice(cast_slice(&plan.indices));
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut f = File::options().create_new(true).write(true).open(&tmp)?;
    let result = (|| -> Result<()> {
        f.write_all(key.as_bytes())?;
        f.write_all(sha256_hex(&payload).as_bytes())?;
        f.write_all(&payload)?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

pub fn prepare(
    dir: &Path,
    instances: &[Instance],
    bindings: &[u32],
    materials: &[Material],
) -> Result<Plan> {
    let flags: Vec<u8> = bindings
        .iter()
        .map(|&id| {
            let m = materials
                .get(id as usize)
                .context("missing packed material")?;
            Ok(u8::from(m.flags & MAT_FLAG_ALPHA_BLEND != 0))
        })
        .collect::<Result<_>>()?;
    if !flags.contains(&1) {
        return Ok(Plan::default());
    }
    let mut draws = BTreeMap::new();
    for i in instances {
        ensure!(
            (i.material_offset as usize) < flags.len(),
            "invalid packed material offset"
        );
        let draw = i.draws[0];
        ensure!(
            *draws.entry(i.material_offset).or_insert(draw) == draw,
            "packed BLEND binding aliases different meshes"
        );
    }
    let mut sources = Vec::new();
    let mut draws = draws.into_iter().peekable();
    while let Some((key, draw)) = draws.next() {
        let end = draws.peek().map_or(flags.len(), |(next, _)| *next as usize);
        if flags[key as usize..end].contains(&1) {
            sources.push(Source { key, draw, end });
        }
    }
    let path = dir.join("blend-indices.bin");
    let key = fingerprint(dir, &flags, &sources)?;
    if let Ok(plan) = cached(&path, &key, &sources) {
        eprintln!("[core] Reused BLEND ranges for {} meshes", sources.len());
        return Ok(plan);
    }
    let mut vb = File::open(dir.join("vertices.bin"))?;
    let mut ib = File::open(dir.join("indices.bin"))?;
    let mut plan = Plan::default();
    for s in &sources {
        let range = extract(s, &flags, &mut vb, &mut ib, &mut plan.indices)?;
        plan.ranges.insert(s.key, range);
    }
    ensure!(
        fingerprint(dir, &flags, &sources)? == key,
        "pack changed during BLEND extraction"
    );
    if let Err(err) = publish(&path, &key, &plan) {
        eprintln!("[core] BLEND index cache unavailable, using in-memory ranges: {err:#}");
    }
    eprintln!("[core] Extracted BLEND ranges for {} meshes", sources.len());
    Ok(plan)
}
