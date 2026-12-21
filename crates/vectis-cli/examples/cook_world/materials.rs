//! Unified texture compaction (§2 Mode A & Mode B), BC7 texture health auditing,
//! and deduplicated 96-byte Material packing with UE5/RAGE sanitization.

use crate::gltf_stream::{GltfImage, GltfMaterial, GltfTexture, GltfTextureInfo};
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use vectis_render::scene::{
    Material, MAT_FLAG_ALPHA_BLEND, MAT_FLAG_ALPHA_MASK, MAT_FLAG_DOUBLE_SIDED,
};

pub const NO_TEXTURE: u32 = u32::MAX;

/// Health classification of a cooked BC7 texture derived directly from its DDS mip chain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureHealth {
    #[default]
    Normal,
    /// Entire texture is `(0, 0, 0, 0)` (broken UE5 VT export or blank RGBA decal).
    AllZeroRgba,
    /// Entire texture has `rgb == (0, 0, 0)` with non-zero alpha (e.g. blank JPG base/AO/MR).
    AllZeroRgb,
    /// Tiny `<= 4x4` solid pure-white opaque placeholder (e.g. RAGE decal text/normal-only dummy).
    SolidWhite4x4,
}

/// Pure-integer BC7 single-block pixel-0 RGBA decoder (modes 0..7 per Khronos Data Format Spec).
/// Used to inspect the 1×1 lowest mip (whole-texture mean) and verify sampled mip-0 blocks
/// without decoding full multi-megapixel PNG/JPG images.
pub fn decode_bc7_pixel0(block: &[u8; 16]) -> Option<[u8; 4]> {
    let lo = u64::from_le_bytes(block[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(block[8..16].try_into().unwrap());
    let bits = (lo as u128) | ((hi as u128) << 64);
    let byte0 = block[0];
    if byte0 == 0 {
        return None;
    }
    let mode = byte0.trailing_zeros() as usize;
    let mut pos = mode + 1;
    let take = |pos: &mut usize, n: usize| -> u32 {
        if n == 0 {
            return 0;
        }
        let val = ((bits >> *pos) & ((1u128 << n) - 1)) as u32;
        *pos += n;
        val
    };
    let expand = |val: u32, nbits: usize| -> u8 {
        if nbits >= 8 {
            return (val & 0xFF) as u8;
        }
        let shifted = val << (8 - nbits);
        (shifted | (shifted >> nbits)) as u8
    };
    let interp = |e0: u8, e1: u8, idx: u32, ibits: usize| -> u8 {
        const W2: [u32; 4] = [0, 21, 43, 64];
        const W3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
        const W4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
        let w = match ibits {
            2 => W2[(idx & 3) as usize],
            3 => W3[(idx & 7) as usize],
            4 => W4[(idx & 15) as usize],
            _ => 0,
        };
        (((64 - w) * u32::from(e0) + w * u32::from(e1) + 32) >> 6) as u8
    };

    // (ns, pb, rb, isb, cb, ab, epb, spb, ib, ib2)
    let (ns, pb, rb, isb, cb, ab, epb, spb, ib, ib2) = match mode {
        0 => (3usize, 4usize, 0usize, 0usize, 4usize, 0usize, 1usize, 0usize, 3usize, 0usize),
        1 => (2, 6, 0, 0, 6, 0, 0, 1, 3, 0),
        2 => (3, 6, 0, 0, 5, 0, 0, 0, 2, 0),
        3 => (2, 6, 0, 0, 7, 0, 1, 0, 2, 0),
        4 => (1, 0, 2, 1, 5, 6, 0, 0, 2, 3),
        5 => (1, 0, 2, 0, 7, 8, 0, 0, 2, 2),
        6 => (1, 0, 0, 0, 7, 7, 1, 0, 4, 0),
        7 => (2, 6, 0, 0, 5, 5, 1, 0, 2, 0),
        _ => return None,
    };

    let _partition = take(&mut pos, pb);
    let rotation = take(&mut pos, rb);
    let idx_sel = take(&mut pos, isb);

    let mut r = [0u32; 6];
    let mut g = [0u32; 6];
    let mut b = [0u32; 6];
    let mut a = [255u32; 6];
    let n_ep = ns * 2;
    for slot in r.iter_mut().take(n_ep) {
        *slot = take(&mut pos, cb);
    }
    for slot in g.iter_mut().take(n_ep) {
        *slot = take(&mut pos, cb);
    }
    for slot in b.iter_mut().take(n_ep) {
        *slot = take(&mut pos, cb);
    }
    if ab > 0 {
        for slot in a.iter_mut().take(n_ep) {
            *slot = take(&mut pos, ab);
        }
    }

    // Endpoint p-bits for subset 0 (endpoints 0 & 1).
    let (r0, r1, g0, g1, b0, b1, a0, a1) = if epb == 1 {
        let p0 = take(&mut pos, 1);
        let p1 = take(&mut pos, 1);
        for _ in 2..n_ep {
            let _ = take(&mut pos, 1);
        }
        let cb_p = cb + 1;
        let ab_p = if ab > 0 { ab + 1 } else { 0 };
        (
            expand((r[0] << 1) | p0, cb_p),
            expand((r[1] << 1) | p1, cb_p),
            expand((g[0] << 1) | p0, cb_p),
            expand((g[1] << 1) | p1, cb_p),
            expand((b[0] << 1) | p0, cb_p),
            expand((b[1] << 1) | p1, cb_p),
            if ab > 0 { expand((a[0] << 1) | p0, ab_p) } else { 255 },
            if ab > 0 { expand((a[1] << 1) | p1, ab_p) } else { 255 },
        )
    } else if spb == 1 {
        let p0 = take(&mut pos, 1);
        for _ in 1..ns {
            let _ = take(&mut pos, 1);
        }
        let cb_p = cb + 1;
        (
            expand((r[0] << 1) | p0, cb_p),
            expand((r[1] << 1) | p0, cb_p),
            expand((g[0] << 1) | p0, cb_p),
            expand((g[1] << 1) | p0, cb_p),
            expand((b[0] << 1) | p0, cb_p),
            expand((b[1] << 1) | p0, cb_p),
            255,
            255,
        )
    } else {
        (
            expand(r[0], cb),
            expand(r[1], cb),
            expand(g[0], cb),
            expand(g[1], cb),
            expand(b[0], cb),
            expand(b[1], cb),
            if ab > 0 { expand(a[0], ab) } else { 255 },
            if ab > 0 { expand(a[1], ab) } else { 255 },
        )
    };

    // Pixel 0 is ALWAYS anchor index 0 of subset 0 -> its index has (ib - 1) bits!
    let idx0 = take(&mut pos, ib - 1);
    let (c_idx, c_bits, a_idx, a_bits) = if ib2 > 0 {
        // Skip remaining 15 primary indices of `ib` bits to reach secondary anchor pixel 0 (`ib2 - 1` bits).
        pos += 15 * ib;
        let idx2_0 = take(&mut pos, ib2 - 1);
        if idx_sel == 0 {
            (idx0, ib, idx2_0, ib2)
        } else {
            (idx2_0, ib2, idx0, ib)
        }
    } else {
        (idx0, ib, idx0, ib)
    };

    let mut out = [
        interp(r0, r1, c_idx, c_bits),
        interp(g0, g1, c_idx, c_bits),
        interp(b0, b1, c_idx, c_bits),
        if ab > 0 { interp(a0, a1, a_idx, a_bits) } else { 255 },
    ];
    match rotation {
        1 => out.swap(0, 3),
        2 => out.swap(1, 3),
        3 => out.swap(2, 3),
        _ => {}
    }
    Some(out)
}

#[derive(serde::Deserialize)]
struct CookedTexRecord(u32, String, u32, u32, u64, u64, #[allow(dead_code)] u8);

/// Scan already-cooked `out_dir/textures.json` + `bc7/` DDS tails in parallel to detect
/// broken all-zero textures (e.g. failed UE5 VT exports) and 4×4 solid-white placeholders.
/// Returns an empty `Vec` if `textures.json` does not exist yet or does not match `expected_count`.
pub fn scan_cooked_texture_health(
    out_dir: &Path,
    expected_count: usize,
    threads: usize,
) -> Vec<TextureHealth> {
    let idx_path = out_dir.join("textures.json");
    let Ok(bytes) = std::fs::read(&idx_path) else {
        return Vec::new();
    };
    let Ok(records) = serde_json::from_slice::<Vec<CookedTexRecord>>(&bytes) else {
        return Vec::new();
    };
    if records.len() != expected_count {
        eprintln!(
            "[tex-health] skipping BC7 audit: textures.json has {} entries, expected {expected_count}",
            records.len()
        );
        return Vec::new();
    }

    let start = std::time::Instant::now();
    let workers = threads.min(24).min(records.len()).max(1);
    let next = AtomicUsize::new(0);
    let mut out = vec![TextureHealth::Normal; expected_count];

    let chunks: Vec<Vec<(usize, TextureHealth)>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        let recs_ref = &records;
        let next_ref = &next;
        for _ in 0..workers {
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                let mut blk = [0u8; 16];
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= recs_ref.len() {
                        break;
                    }
                    let rec = &recs_ref[i];
                    let tid = rec.0 as usize;
                    if tid >= expected_count || rec.5 < 16 {
                        continue;
                    }
                    let path = out_dir.join(&rec.1);
                    let Ok(mut f) = File::open(&path) else {
                        continue;
                    };
                    if f.seek(SeekFrom::Start(rec.4 + rec.5 - 16)).is_err()
                        || f.read_exact(&mut blk).is_err()
                    {
                        continue;
                    }
                    let Some(tail) = decode_bc7_pixel0(&blk) else {
                        continue;
                    };

                    if tail[0] == 0 && tail[1] == 0 && tail[2] == 0 {
                        // Verify 4 evenly spaced blocks across mip 0 so dark non-zero textures
                        // (e.g. night emissive masks with sparse bright pixels) never false-trigger!
                        let mip0_blocks = (u64::from(rec.2).div_ceil(4)
                            * u64::from(rec.3).div_ceil(4))
                        .max(1);
                        let mut all_rgb_zero = true;
                        let mut all_alpha_zero = tail[3] == 0;
                        let sample_slots: [u64; 4] = [
                            0,
                            mip0_blocks / 3,
                            (mip0_blocks * 2) / 3,
                            mip0_blocks - 1,
                        ];
                        for &bidx in &sample_slots {
                            let off = rec.4 + bidx * 16;
                            if off + 16 > rec.4 + rec.5 {
                                continue;
                            }
                            if f.seek(SeekFrom::Start(off)).is_ok()
                                && f.read_exact(&mut blk).is_ok()
                            {
                                if let Some(px) = decode_bc7_pixel0(&blk) {
                                    if px[0] != 0 || px[1] != 0 || px[2] != 0 {
                                        all_rgb_zero = false;
                                        break;
                                    }
                                    if px[3] != 0 {
                                        all_alpha_zero = false;
                                    }
                                }
                            }
                        }
                        if all_rgb_zero {
                            let h = if all_alpha_zero {
                                TextureHealth::AllZeroRgba
                            } else {
                                TextureHealth::AllZeroRgb
                            };
                            local.push((tid, h));
                        }
                    } else if rec.2 <= 4
                        && rec.3 <= 4
                        && tail[0] >= 250
                        && tail[1] >= 250
                        && tail[2] >= 250
                        && tail[3] >= 250
                    {
                        local.push((tid, TextureHealth::SolidWhite4x4));
                    }
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });

    let mut zero_rgba = 0usize;
    let mut zero_rgb = 0usize;
    let mut white4 = 0usize;
    for chunk in chunks {
        for (tid, h) in chunk {
            out[tid] = h;
            match h {
                TextureHealth::AllZeroRgba => zero_rgba += 1,
                TextureHealth::AllZeroRgb => zero_rgb += 1,
                TextureHealth::SolidWhite4x4 => white4 += 1,
                TextureHealth::Normal => {}
            }
        }
    }
    eprintln!(
        "[tex-health] audited {} BC7 textures in {:.2}s: {} all-zero RGBA, {} all-zero RGB, {} 4x4 solid-white placeholders",
        expected_count,
        start.elapsed().as_secs_f32(),
        zero_rgba,
        zero_rgb,
        white4
    );
    out
}

/// Mode A (single merged glTF, e.g. `Big_City_LVL.gltf`): exact locked texture compaction
/// per `docs/open_world_streaming.md` §2.
///
/// Returns `(sorted_pairs, lookup)` where `sorted_pairs` is sorted ascending by `(image_idx, srgb)`.
pub fn compact_textures_mode_a(
    materials: &[GltfMaterial],
    textures: &[GltfTexture],
    image_count: usize,
) -> Result<(Vec<(u32, u8)>, HashMap<(u32, u8), u32>)> {
    let mut unique = BTreeSet::<(u32, u8)>::new();
    for (mi, m) in materials.iter().enumerate() {
        for (slot, srgb) in material_texture_slots(m) {
            if let Some(info) = slot {
                let tex = textures.get(info.index as usize).with_context(|| {
                    format!("material {mi}: invalid texture index {}", info.index)
                })?;
                let img = tex.source.with_context(|| {
                    format!("material {mi}: texture {} missing source image", info.index)
                })?;
                ensure!(
                    (img as usize) < image_count,
                    "material {mi}: image index {img} out of bounds ({image_count})"
                );
                unique.insert((img, srgb));
            }
        }
    }
    let sorted_pairs: Vec<(u32, u8)> = unique.into_iter().collect();
    let mut lookup = HashMap::with_capacity(sorted_pairs.len());
    for (id, &pair) in sorted_pairs.iter().enumerate() {
        lookup.insert(pair, id as u32);
    }
    Ok((sorted_pairs, lookup))
}

/// Canonicalize a tile-relative image URI (e.g. `"../textures/64C53681.png"` from `"tiles/tile_0.gltf"`)
/// into a normalized **lowercase** forward-slash relative path from `world_root`
/// (e.g. `"textures/64c53681.png"`) plus its resolved absolute path.
///
/// Matches the exact canonical key locked with `tex-baker` in `docs/open_world_streaming.md` §2.
pub fn resolve_tile_image_uri(
    world_root: &Path,
    gltf_dir: &Path,
    uri: &str,
) -> Result<(String, PathBuf)> {
    let decoded = percent_decode(uri);
    let joined = gltf_dir.join(&decoded);
    let norm = normalize_lexical_path(&joined);
    let norm_root = normalize_lexical_path(world_root);
    let rel = norm
        .strip_prefix(&norm_root)
        .unwrap_or(&norm)
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    Ok((rel, norm))
}

pub fn normalize_lexical_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| input.to_owned())
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Global texture registry for Mode B (`--mode tiles`), mapping canonical
/// `(rel_path_from_root_lowercase, srgb)` in ascending sorted order to global IDs `0..K-1`.
#[derive(Default)]
pub struct GlobalTextureRegistry {
    entries: BTreeMap<(String, u8), PathBuf>,
}

impl GlobalTextureRegistry {
    pub fn insert(&mut self, canonical_rel: String, srgb: u8, abs_path: PathBuf) {
        self.entries
            .entry((canonical_rel, srgb))
            .or_insert(abs_path);
    }

    pub fn merge(&mut self, other: Self) {
        for (k, v) in other.entries {
            self.entries.entry(k).or_insert(v);
        }
    }

    pub fn register_gltf_materials(
        &mut self,
        world_root: &Path,
        gltf_dir: &Path,
        materials: &[GltfMaterial],
        textures: &[GltfTexture],
        images: &[GltfImage],
    ) -> Result<()> {
        for (mi, m) in materials.iter().enumerate() {
            for (slot, srgb) in material_texture_slots(m) {
                if let Some(info) = slot {
                    let tex = textures.get(info.index as usize).with_context(|| {
                        format!("material {mi}: invalid texture index {}", info.index)
                    })?;
                    let img_idx = tex.source.with_context(|| {
                        format!("material {mi}: texture {} missing source image", info.index)
                    })?;
                    let img = images.get(img_idx as usize).with_context(|| {
                        format!("material {mi}: invalid image index {img_idx}")
                    })?;
                    let uri = img.uri.as_deref().with_context(|| {
                        format!("material {mi}: image {img_idx} missing uri")
                    })?;
                    let (rel, abs) = resolve_tile_image_uri(world_root, gltf_dir, uri)?;
                    self.insert(rel, srgb, abs);
                }
            }
        }
        Ok(())
    }

    /// Finalize into sorted `(tex_id, abs_path, srgb)` manifest rows + lookup table.
    pub fn finalize(self) -> (Vec<(u32, String, u8)>, HashMap<(String, u8), u32>) {
        let mut manifest = Vec::with_capacity(self.entries.len());
        let mut lookup = HashMap::with_capacity(self.entries.len());
        for (id, ((rel, srgb), abs)) in self.entries.into_iter().enumerate() {
            let tid = id as u32;
            lookup.insert((rel, srgb), tid);
            manifest.push((tid, abs.to_string_lossy().into_owned(), srgb));
        }
        (manifest, lookup)
    }
}

/// The 5 supported glTF PBR texture slots with their locked `srgb` flags:
/// 0: baseColor (srgb=1), 1: metallicRoughness (srgb=0), 2: normal (srgb=0),
/// 3: occlusion (srgb=0), 4: emissive (srgb=1).
pub fn material_texture_slots(m: &GltfMaterial) -> [(Option<GltfTextureInfo>, u8); 5] {
    let pbr = m.pbr_metallic_roughness.as_ref();
    [
        (pbr.and_then(|p| p.base_color_texture), 1),
        (pbr.and_then(|p| p.metallic_roughness_texture), 0),
        (m.normal_texture.map(|n| n.info()), 0),
        (m.occlusion_texture.map(|o| o.info()), 0),
        (m.emissive_texture, 1),
    ]
}

#[inline]
fn clean_f32(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

/// Canonicalize `-0.0` floats inside `Material` so identical materials hash identically.
pub fn canonicalize_material(mut m: Material) -> Material {
    for v in &mut m.base_color_factor {
        *v = clean_f32(*v);
    }
    for v in &mut m.emissive_and_cutoff {
        *v = clean_f32(*v);
    }
    for v in &mut m.pbr_params {
        *v = clean_f32(*v);
    }
    m
}

/// Deduplicates 96-byte `Material` records by exact canonical byte content.
#[derive(Default)]
pub struct MaterialDeduper {
    pub materials: Vec<Material>,
    map: HashMap<[u8; 96], u32>,
}

impl MaterialDeduper {
    pub fn intern(&mut self, mat: Material) -> u32 {
        let canon = canonicalize_material(mat);
        let key: [u8; 96] = bytemuck::cast(canon);
        if let Some(&id) = self.map.get(&key) {
            return id;
        }
        let id = self.materials.len() as u32;
        self.materials.push(canon);
        self.map.insert(key, id);
        id
    }
}

/// Material sanitization profile matched to the source asset pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialSanitizeMode {
    /// No heuristic adjustment (exact raw glTF 2.0 factors, used by unit tests).
    Raw,
    /// UE5 merged glTF (`CitySample_BigCity_glTF`): normalize candela emissiveStrength,
    /// repair failed all-zero VT exports & unbaked pure-black vehicles/banners/skyline.
    GltfUe5,
    /// RAGE multi-tile glTF (`gta6_fullmap_gltf`): strip redundant `doubleSided` on solid
    /// closed opaque geometry (verified 99.65% CCW outward) and detach any all-zero linear slots.
    TilesRage,
}

/// Compress UE5 physical-candela `emissiveStrength` (`5.5..65504`) into balanced daylight
/// linear HDR so entrances (`MI_CHJ_L1_A1_Entrance_01_1`) and streetlamps glow naturally
/// without blowing out to pure white under ACES daylight exposure.
#[inline]
pub fn normalize_ue5_emissive_strength(s: f64) -> f64 {
    if s > 1.5 {
        1.5 + (1.0 + (s - 1.5) * 0.25).ln() * 0.65
    } else {
        s
    }
}

/// Returns `true` if a RAGE shader genuinely requires double-sided rendering (foliage, cloth,
/// glass, water, decals, fences, signs, explicit `doublesided` / `cutout` / `alpha` shaders).
pub fn rage_shader_needs_double_sided(shader_name: &str) -> bool {
    let s = shader_name.to_ascii_lowercase();
    s.contains("doublesided")
        || s.contains("double_sided")
        || s.contains("cutout")
        || s.contains("alpha")
        || s.contains("decal")
        || s.contains("tree")
        || s.contains("foliage")
        || s.contains("veg")
        || s.contains("leaf")
        || s.contains("grass")
        || s.contains("plant")
        || s.contains("wind")
        || s.contains("cloth")
        || s.contains("fabric")
        || s.contains("glass")
        || s.contains("water")
        || s.contains("wire")
        || s.contains("fence")
        || s.contains("curtain")
        || s.contains("flag")
        || s.contains("tarp")
        || s.contains("paper")
        || s.contains("hair")
        || s.contains("awning")
        || s.contains("canopy")
        || s.contains("net")
        || s.contains("sign")
        || s.contains("billboard")
        || s.contains("cable")
}

fn ue5_fallback_base_color(mat_name: &str, base_tex_uri: Option<&str>) -> ([f32; 3], Option<(f32, f32)>) {
    let mut hint = mat_name.to_ascii_lowercase();
    if let Some(u) = base_tex_uri {
        hint.push(' ');
        hint.push_str(&u.to_ascii_lowercase());
    }
    if hint.contains("backgroundcity") || hint.contains("bgbuildings") {
        ([0.36, 0.37, 0.39], Some((0.05, 0.72)))
    } else if hint.contains("banner") {
        ([0.16, 0.22, 0.32], Some((0.0, 0.75)))
    } else if hint.contains("bark") || hint.contains("tree") {
        ([0.16, 0.11, 0.08], Some((0.0, 0.88)))
    } else if hint.contains("sidewalk") || hint.contains("barricade") || hint.contains("concrete") || hint.contains("sandbag") {
        ([0.30, 0.29, 0.27], Some((0.0, 0.82)))
    } else if hint.contains("fireescape")
        || hint.contains("streetlamp")
        || hint.contains("trafficlight")
        || hint.contains("pole")
        || hint.contains("exhaust")
        || hint.contains("metal")
    {
        ([0.15, 0.16, 0.18], Some((0.72, 0.40)))
    } else if hint.contains("sign") {
        ([0.18, 0.20, 0.23], Some((0.25, 0.45)))
    } else if hint.contains("plywood") || hint.contains("wood") {
        ([0.32, 0.24, 0.16], Some((0.0, 0.80)))
    } else {
        ([0.30, 0.30, 0.31], None)
    }
}

fn ue5_untextured_black_repair(mat_name: &str) -> Option<([f32; 3], f32, f32)> {
    let low = mat_name.to_ascii_lowercase();
    if low == "mi_ocean" {
        // Deep coastal Atlantic ocean linear albedo + smooth water specular for sky reflections.
        return Some(([0.014, 0.042, 0.068], 0.0, 0.08));
    }
    if low.starts_with("mi_veh") {
        // Deterministic varied automotive paint / gunmetal / chrome trim instead of void black.
        let mut h = 2166136261u32;
        for b in low.bytes() {
            h ^= u32::from(b);
            h = h.wrapping_mul(16777619);
        }
        const PALETTE: [([f32; 3], f32, f32); 8] = [
            ([0.18, 0.20, 0.23], 0.65, 0.25), // metallic silver-grey
            ([0.07, 0.09, 0.12], 0.55, 0.28), // midnight navy
            ([0.28, 0.29, 0.30], 0.60, 0.24), // bright silver
            ([0.14, 0.14, 0.15], 0.30, 0.42), // graphite trim
            ([0.22, 0.06, 0.05], 0.55, 0.24), // deep burgundy
            ([0.09, 0.10, 0.10], 0.15, 0.58), // charcoal rubber/bumper
            ([0.36, 0.36, 0.35], 0.45, 0.26), // pearl white
            ([0.08, 0.13, 0.11], 0.55, 0.26), // forest metallic
        ];
        return Some(PALETTE[(h as usize) % PALETTE.len()]);
    }
    if low.contains("wall") || low.contains("bldg") {
        return Some(([0.10, 0.11, 0.13], 0.05, 0.45));
    }
    None
}

/// Pack a glTF material into Vectis's 96-byte GPU `Material` struct using a texture resolver
/// `(texture_index, srgb) -> Result<u32>`.
#[allow(dead_code)]
pub fn pack_material(
    m: &GltfMaterial,
    resolve_tex: impl Fn(u32, u8) -> Result<u32>,
) -> Result<Material> {
    pack_material_sanitized(m, resolve_tex, None, None, MaterialSanitizeMode::Raw)
}

/// Pack & sanitize a glTF material using optional BC7 texture-health info and source profile.
pub fn pack_material_sanitized(
    m: &GltfMaterial,
    resolve_tex: impl Fn(u32, u8) -> Result<u32>,
    tex_health: Option<&[TextureHealth]>,
    base_tex_uri: Option<&str>,
    mode: MaterialSanitizeMode,
) -> Result<Material> {
    let slots = material_texture_slots(m);
    let mut tex_ids = [NO_TEXTURE; 5];
    let mut uv_bits = 0u32;

    for (slot_idx, (info_opt, srgb)) in slots.into_iter().enumerate() {
        if let Some(info) = info_opt {
            tex_ids[slot_idx] = resolve_tex(info.index, srgb)?;
            let coord = info.tex_coord.unwrap_or(0);
            ensure!(coord < 2, "unsupported texCoord {coord} (> 1)");
            uv_bits |= coord << (slot_idx * 2);
        }
    }

    let alpha_mode = m.alpha_mode.as_deref().unwrap_or("OPAQUE");
    let mut flags = match alpha_mode {
        "OPAQUE" => 0,
        "MASK" => MAT_FLAG_ALPHA_MASK,
        "BLEND" => MAT_FLAG_ALPHA_BLEND,
        other => anyhow::bail!("unsupported alphaMode {other:?}"),
    };
    if m.double_sided.unwrap_or(false) {
        let keep_double_sided = match mode {
            MaterialSanitizeMode::TilesRage if alpha_mode == "OPAQUE" => m
                .extras
                .as_ref()
                .and_then(|e| e.shader_name.as_deref())
                .map_or(true, rage_shader_needs_double_sided),
            _ => true,
        };
        if keep_double_sided {
            flags |= MAT_FLAG_DOUBLE_SIDED;
        }
    }

    let raw_emissive_strength = m
        .extensions
        .as_ref()
        .and_then(|e| e.khr_materials_emissive_strength.as_ref())
        .and_then(|s| s.emissive_strength)
        .unwrap_or(1.0);
    ensure!(
        raw_emissive_strength.is_finite() && raw_emissive_strength >= 0.0,
        "invalid emissiveStrength {raw_emissive_strength}"
    );
    let emissive_strength = match mode {
        MaterialSanitizeMode::GltfUe5 => normalize_ue5_emissive_strength(raw_emissive_strength),
        _ => raw_emissive_strength,
    };

    let pbr = m.pbr_metallic_roughness.as_ref();
    let mut base_color = pbr
        .and_then(|p| p.base_color_factor)
        .unwrap_or([1.0, 1.0, 1.0, 1.0]);
    let emissive = m.emissive_factor.unwrap_or([0.0, 0.0, 0.0]);
    let alpha_cutoff = m.alpha_cutoff.unwrap_or(0.5);
    let mut metallic = pbr.and_then(|p| p.metallic_factor).unwrap_or(1.0);
    let mut roughness = pbr.and_then(|p| p.roughness_factor).unwrap_or(1.0);
    let normal_scale = m.normal_texture.and_then(|n| n.scale).unwrap_or(1.0);
    let occ_strength = m.occlusion_texture.and_then(|o| o.strength).unwrap_or(1.0);

    let health_of = |tid: u32| -> TextureHealth {
        if tid == NO_TEXTURE {
            return TextureHealth::Normal;
        }
        tex_health
            .and_then(|h| h.get(tid as usize).copied())
            .unwrap_or(TextureHealth::Normal)
    };
    let is_zero_tex = |tid: u32| {
        matches!(
            health_of(tid),
            TextureHealth::AllZeroRgba | TextureHealth::AllZeroRgb
        )
    };

    if mode != MaterialSanitizeMode::Raw {
        // Detach broken all-zero AO, normal, and metallic-roughness maps so they don't black-out
        // ambient lighting, invert normals to (-1,-1,-1), or collapse roughness to 0.0.
        if is_zero_tex(tex_ids[3]) {
            tex_ids[3] = NO_TEXTURE;
        }
        if is_zero_tex(tex_ids[2]) {
            tex_ids[2] = NO_TEXTURE;
        }
        if is_zero_tex(tex_ids[1]) {
            tex_ids[1] = NO_TEXTURE;
            roughness = roughness.clamp(0.35, 0.65);
            metallic = metallic.min(0.45);
        }
    }

    if mode == MaterialSanitizeMode::GltfUe5 {
        let mat_name = m.name.as_deref().unwrap_or("");
        if alpha_mode != "BLEND" && is_zero_tex(tex_ids[0]) {
            // Broken UE5 all-zero BaseColor VT export -> replace with realistic fallback albedo.
            tex_ids[0] = NO_TEXTURE;
            let (rgb, mr_override) = ue5_fallback_base_color(mat_name, base_tex_uri);
            base_color[0] = rgb[0];
            base_color[1] = rgb[1];
            base_color[2] = rgb[2];
            if let Some((met, rgh)) = mr_override {
                if tex_ids[1] == NO_TEXTURE {
                    metallic = met;
                    roughness = rgh;
                }
            }
        } else if alpha_mode == "OPAQUE"
            && tex_ids[0] == NO_TEXTURE
            && base_color[0].max(base_color[1]).max(base_color[2]) < 0.02
            && emissive[0].max(emissive[1]).max(emissive[2]) <= 0.001
        {
            if let Some((rgb, met, rgh)) = ue5_untextured_black_repair(mat_name) {
                base_color[0] = rgb[0];
                base_color[1] = rgb[1];
                base_color[2] = rgb[2];
                if tex_ids[1] == NO_TEXTURE {
                    metallic = met;
                    roughness = rgh;
                }
            }
        } else if mat_name.eq_ignore_ascii_case("WorldGridMaterial") && tex_ids[0] == NO_TEXTURE {
            base_color = [0.38, 0.38, 0.37, 1.0];
            metallic = 0.0;
            roughness = 0.85;
        }
        // Prevent untextured zero-roughness mirror-black plastic artifacts on UE5 materials.
        if tex_ids[1] == NO_TEXTURE && roughness < 0.06 {
            roughness = 0.25;
        }
    }

    let mat = canonicalize_material(Material {
        base_color_factor: base_color,
        emissive_and_cutoff: [
            (emissive[0] as f64 * emissive_strength) as f32,
            (emissive[1] as f64 * emissive_strength) as f32,
            (emissive[2] as f64 * emissive_strength) as f32,
            alpha_cutoff,
        ],
        pbr_params: [metallic, roughness, normal_scale, occ_strength],
        base_tex: tex_ids[0],
        base_smp: 0,
        mr_tex: tex_ids[1],
        mr_smp: 0,
        normal_tex: tex_ids[2],
        normal_smp: 0,
        occ_tex: tex_ids[3],
        occ_smp: 0,
        emissive_tex: tex_ids[4],
        emissive_smp: 0,
        uv_sets: uv_bits,
        flags,
    });

    ensure!(
        mat.base_color_factor.iter().all(|v| v.is_finite())
            && mat.emissive_and_cutoff.iter().all(|v| v.is_finite())
            && mat.pbr_params.iter().all(|v| v.is_finite()),
        "non-finite material parameter"
    );
    Ok(mat)
}

/// Returns `true` if a raw glTF material is a 100% invisible untextured `BLEND` decal
/// (`alphaMode == "BLEND"`, no baseColor/emissive texture, `alpha <= 0.001`, and zero emissive).
pub fn is_invisible_blend_material(m: &GltfMaterial) -> bool {
    if m.alpha_mode.as_deref() != Some("BLEND") {
        return false;
    }
    let pbr = m.pbr_metallic_roughness.as_ref();
    if pbr.and_then(|p| p.base_color_texture).is_some() || m.emissive_texture.is_some() {
        return false;
    }
    let alpha = pbr.and_then(|p| p.base_color_factor).map_or(1.0, |c| c[3]);
    if alpha > 0.001 {
        return false;
    }
    let emissive = m.emissive_factor.unwrap_or([0.0; 3]);
    emissive.iter().all(|&e| e.abs() <= 0.001)
}

/// Returns `true` if a raw glTF material is an authoring/collision/sky proxy that should
/// never be rasterized in `--mode gltf` (e.g. `M_sky`, `M_sun`, `Transparent_Road`).
pub fn is_proxy_material(m: &GltfMaterial) -> bool {
    let Some(name) = m.name.as_deref() else {
        return false;
    };
    let low = name.to_ascii_lowercase();
    matches!(low.as_str(), "m_sky" | "m_sun" | "mi_sky" | "mi_sun")
        || low.contains("transparent_road")
}

/// Returns `true` if a RAGE tile material should be skipped during `--mode tiles` geometry
/// packing (applied AFTER Pass 1 texture registration so compacted texture IDs stay locked!).
pub fn is_skipped_tile_material(
    m: &GltfMaterial,
    base_tex_health: TextureHealth,
) -> bool {
    let shader = m
        .extras
        .as_ref()
        .and_then(|e| e.shader_name.as_deref())
        .unwrap_or("");
    let sh_low = shader.to_ascii_lowercase();
    // Normal-only decals have no valid color/alpha channel for forward RGB blending and paint
    // solid white 4x4 placeholder rectangles over roads & sidewalks.
    if sh_low.contains("normal_only") {
        return true;
    }
    if m.alpha_mode.as_deref() == Some("BLEND") {
        let pbr = m.pbr_metallic_roughness.as_ref();
        let has_base = pbr.and_then(|p| p.base_color_texture).is_some();
        let has_emissive = m.emissive_texture.is_some();
        if base_tex_health == TextureHealth::AllZeroRgba {
            return true;
        }
        // Drop untextured non-water BLEND boxes (`signs`, `standard_emissive` dummy quads).
        if !has_base && !has_emissive && !sh_low.contains("water") {
            return true;
        }
        // Drop solid-white 4x4 opaque placeholder text decals that cover street signs in flat color.
        let alpha = pbr.and_then(|p| p.base_color_factor).map_or(1.0, |c| c[3]);
        if base_tex_health == TextureHealth::SolidWhite4x4
            && alpha >= 0.99
            && (sh_low.contains("decal_blend_text") || sh_low.contains("decal_normal"))
        {
            return true;
        }
    }
    false
}

/// Pack & deduplicate materials for Mode A (`Big_City_LVL.gltf`), returning
/// `(deduplicated_materials, orig_mat_idx -> dedup_mat_id)`.
#[allow(dead_code)]
pub fn pack_materials_mode_a(
    materials: &[GltfMaterial],
    textures: &[GltfTexture],
    lookup: &HashMap<(u32, u8), u32>,
) -> Result<(Vec<Material>, Vec<u32>)> {
    pack_materials_mode_a_sanitized(materials, textures, &[], lookup, None, MaterialSanitizeMode::Raw)
}

/// Pack, sanitize, and deduplicate materials for Mode A (`Big_City_LVL.gltf`).
pub fn pack_materials_mode_a_sanitized(
    materials: &[GltfMaterial],
    textures: &[GltfTexture],
    images: &[GltfImage],
    lookup: &HashMap<(u32, u8), u32>,
    tex_health: Option<&[TextureHealth]>,
    mode: MaterialSanitizeMode,
) -> Result<(Vec<Material>, Vec<u32>)> {
    let mut deduper = MaterialDeduper::default();
    let mut remap = Vec::with_capacity(materials.len());
    for (mi, m) in materials.iter().enumerate() {
        let base_uri = m
            .pbr_metallic_roughness
            .as_ref()
            .and_then(|p| p.base_color_texture)
            .and_then(|t| textures.get(t.index as usize))
            .and_then(|t| t.source)
            .and_then(|img| images.get(img as usize))
            .and_then(|im| im.uri.as_deref());
        let packed = pack_material_sanitized(
            m,
            |tex_idx, srgb| {
                let img = textures
                    .get(tex_idx as usize)
                    .and_then(|t| t.source)
                    .with_context(|| format!("material {mi}: bad texture {tex_idx}"))?;
                lookup
                    .get(&(img, srgb))
                    .copied()
                    .with_context(|| format!("material {mi}: missing compacted texture ({img}, {srgb})"))
            },
            tex_health,
            base_uri,
            mode,
        )
        .with_context(|| format!("packing material {mi}"))?;
        let dedup_id = deduper.intern(packed);
        remap.push(dedup_id);
    }
    Ok((deduper.materials, remap))
}
