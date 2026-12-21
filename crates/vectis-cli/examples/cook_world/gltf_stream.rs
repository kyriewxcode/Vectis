//! High-throughput streaming glTF 2.0 JSON parser designed for multi-gigabyte
//! scenes (e.g. 2.23 GB `Big_City_LVL.gltf` with ~9.5M nodes) using ~1 GB RAM.

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

/// Compact 96-byte glTF node record (zero per-node heap allocations).
#[derive(Clone, Copy, Debug)]
pub struct CompactNode {
    pub translation: [f64; 3],
    pub rotation: [f64; 4],
    pub scale: [f64; 3],
    pub mesh: i32,
    pub children_start: u32,
    pub children_len: u32,
}

impl Default for CompactNode {
    fn default() -> Self {
        Self {
            translation: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            mesh: -1,
            children_start: 0,
            children_len: 0,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GltfAsset {
    pub version: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GltfScene {
    #[serde(default)]
    pub nodes: Vec<u32>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GltfAttributes {
    #[serde(rename = "POSITION")]
    pub position: Option<u32>,
    #[serde(rename = "NORMAL")]
    pub normal: Option<u32>,
    #[serde(rename = "TANGENT")]
    pub tangent: Option<u32>,
    #[serde(rename = "TEXCOORD_0")]
    pub texcoord_0: Option<u32>,
    #[serde(rename = "TEXCOORD_1")]
    pub texcoord_1: Option<u32>,
    #[serde(rename = "COLOR_0")]
    pub color_0: Option<u32>,
    #[serde(rename = "_COLOR0")]
    pub raw_color_0: Option<u32>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GltfPrimitive {
    pub attributes: GltfAttributes,
    #[serde(default)]
    pub indices: Option<u32>,
    #[serde(default)]
    pub material: Option<u32>,
    #[serde(default = "default_mode")]
    pub mode: u32,
}

fn default_mode() -> u32 {
    4 // TRIANGLES
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GltfMesh {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub primitives: Vec<GltfPrimitive>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
pub struct GltfTextureInfo {
    pub index: u32,
    #[serde(rename = "texCoord")]
    pub tex_coord: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
pub struct GltfNormalTextureInfo {
    pub index: u32,
    #[serde(rename = "texCoord")]
    pub tex_coord: Option<u32>,
    pub scale: Option<f32>,
}

impl GltfNormalTextureInfo {
    pub fn info(self) -> GltfTextureInfo {
        GltfTextureInfo {
            index: self.index,
            tex_coord: self.tex_coord,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
pub struct GltfOcclusionTextureInfo {
    pub index: u32,
    #[serde(rename = "texCoord")]
    pub tex_coord: Option<u32>,
    pub strength: Option<f32>,
}

impl GltfOcclusionTextureInfo {
    pub fn info(self) -> GltfTextureInfo {
        GltfTextureInfo {
            index: self.index,
            tex_coord: self.tex_coord,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GltfPbrMetallicRoughness {
    #[serde(rename = "baseColorFactor")]
    pub base_color_factor: Option<[f32; 4]>,
    #[serde(rename = "baseColorTexture")]
    pub base_color_texture: Option<GltfTextureInfo>,
    #[serde(rename = "metallicFactor")]
    pub metallic_factor: Option<f32>,
    #[serde(rename = "roughnessFactor")]
    pub roughness_factor: Option<f32>,
    #[serde(rename = "metallicRoughnessTexture")]
    pub metallic_roughness_texture: Option<GltfTextureInfo>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GltfEmissiveStrength {
    #[serde(rename = "emissiveStrength")]
    pub emissive_strength: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GltfMaterialExtensions {
    #[serde(rename = "KHR_materials_emissive_strength")]
    pub khr_materials_emissive_strength: Option<GltfEmissiveStrength>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GltfMaterialExtras {
    #[serde(default)]
    pub shader_name: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GltfMaterial {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(rename = "pbrMetallicRoughness")]
    pub pbr_metallic_roughness: Option<GltfPbrMetallicRoughness>,
    #[serde(rename = "normalTexture")]
    pub normal_texture: Option<GltfNormalTextureInfo>,
    #[serde(rename = "occlusionTexture")]
    pub occlusion_texture: Option<GltfOcclusionTextureInfo>,
    #[serde(rename = "emissiveTexture")]
    pub emissive_texture: Option<GltfTextureInfo>,
    #[serde(rename = "emissiveFactor")]
    pub emissive_factor: Option<[f32; 3]>,
    #[serde(rename = "alphaMode")]
    pub alpha_mode: Option<String>,
    #[serde(rename = "alphaCutoff")]
    pub alpha_cutoff: Option<f32>,
    #[serde(rename = "doubleSided")]
    pub double_sided: Option<bool>,
    #[serde(default)]
    pub extensions: Option<GltfMaterialExtensions>,
    #[serde(default)]
    pub extras: Option<GltfMaterialExtras>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
pub struct GltfTexture {
    pub source: Option<u32>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GltfImage {
    pub uri: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GltfBuffer {
    pub uri: Option<String>,
    #[serde(rename = "byteLength")]
    pub byte_length: u64,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
pub struct GltfBufferView {
    pub buffer: u32,
    #[serde(rename = "byteOffset", default)]
    pub byte_offset: u64,
    #[serde(rename = "byteLength")]
    pub byte_length: u64,
    #[serde(rename = "byteStride")]
    pub byte_stride: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum AccessorType {
    #[serde(rename = "SCALAR")]
    Scalar,
    #[serde(rename = "VEC2")]
    Vec2,
    #[serde(rename = "VEC3")]
    Vec3,
    #[serde(rename = "VEC4")]
    Vec4,
    #[serde(rename = "MAT2")]
    Mat2,
    #[serde(rename = "MAT3")]
    Mat3,
    #[serde(rename = "MAT4")]
    Mat4,
}

impl AccessorType {
    pub fn components(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vec2 => 2,
            Self::Vec3 => 3,
            Self::Vec4 | Self::Mat2 => 4,
            Self::Mat3 => 9,
            Self::Mat4 => 16,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct GltfAccessor {
    #[serde(rename = "bufferView")]
    pub buffer_view: Option<u32>,
    #[serde(rename = "byteOffset", default)]
    pub byte_offset: u64,
    #[serde(rename = "componentType")]
    pub component_type: u32,
    #[serde(default)]
    pub normalized: bool,
    pub count: u32,
    #[serde(rename = "type")]
    pub kind: AccessorType,
    #[serde(default)]
    pub sparse: Option<serde_json::Value>,
}

pub struct ParsedGltf {
    pub scene: usize,
    pub scenes: Vec<GltfScene>,
    pub nodes: Vec<CompactNode>,
    pub all_children: Vec<u32>,
    pub node_matrices: HashMap<u32, [f64; 16]>,
    pub meshes: Vec<GltfMesh>,
    pub materials: Vec<GltfMaterial>,
    pub textures: Vec<GltfTexture>,
    pub images: Vec<GltfImage>,
    pub buffers: Vec<GltfBuffer>,
    pub buffer_views: Vec<GltfBufferView>,
    pub accessors: Vec<GltfAccessor>,
}

/// Fast buffered JSON byte scanner over any `Read`.
struct ByteScanner<R> {
    reader: R,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
    eof: bool,
}

impl<R: Read> ByteScanner<R> {
    fn new(reader: R, capacity: usize) -> Self {
        Self {
            reader,
            buf: vec![0u8; capacity],
            pos: 0,
            len: 0,
            eof: false,
        }
    }

    #[inline(never)]
    fn refill(&mut self) -> Result<bool> {
        self.pos = 0;
        self.len = 0;
        if self.eof {
            return Ok(false);
        }
        loop {
            match self.reader.read(&mut self.buf) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(false);
                }
                Ok(n) => {
                    self.len = n;
                    return Ok(true);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }

    #[inline(always)]
    fn peek(&mut self) -> Result<Option<u8>> {
        if self.pos < self.len {
            return Ok(Some(self.buf[self.pos]));
        }
        if self.refill()? {
            Ok(Some(self.buf[self.pos]))
        } else {
            Ok(None)
        }
    }

    #[inline(always)]
    fn next_byte(&mut self) -> Result<u8> {
        if self.pos < self.len {
            let b = self.buf[self.pos];
            self.pos += 1;
            return Ok(b);
        }
        if self.refill()? {
            let b = self.buf[self.pos];
            self.pos += 1;
            Ok(b)
        } else {
            bail!("unexpected EOF in glTF JSON")
        }
    }

    #[inline]
    fn skip_ws(&mut self) -> Result<()> {
        loop {
            while self.pos < self.len {
                match self.buf[self.pos] {
                    b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                    _ => return Ok(()),
                }
            }
            if !self.refill()? {
                return Ok(());
            }
        }
    }

    #[inline]
    fn expect(&mut self, expected: u8) -> Result<()> {
        self.skip_ws()?;
        let got = self.next_byte()?;
        ensure!(
            got == expected,
            "JSON syntax error: expected '{}', got '{}' (0x{got:02x})",
            expected as char,
            got as char
        );
        Ok(())
    }

    /// Skip string payload assuming opening `"` has ALREADY been consumed.
    #[inline]
    fn skip_string_body(&mut self) -> Result<()> {
        loop {
            while self.pos < self.len {
                let b = self.buf[self.pos];
                self.pos += 1;
                if b == b'"' {
                    return Ok(());
                }
                if b == b'\\' {
                    let _ = self.next_byte()?;
                }
            }
            if !self.refill()? {
                bail!("unterminated JSON string");
            }
        }
    }

    /// Read a JSON string into `out` (clears `out` first). Assumes opening `"` not yet consumed.
    fn read_key_into(&mut self, out: &mut Vec<u8>) -> Result<()> {
        out.clear();
        self.expect(b'"')?;
        let mut has_escape = false;
        loop {
            let start = self.pos;
            while self.pos < self.len {
                let b = self.buf[self.pos];
                if b == b'"' {
                    out.extend_from_slice(&self.buf[start..self.pos]);
                    self.pos += 1;
                    if has_escape {
                        // Decode escaped JSON string cleanly via serde_json.
                        let mut quoted = Vec::with_capacity(out.len() + 2);
                        quoted.push(b'"');
                        quoted.extend_from_slice(out);
                        quoted.push(b'"');
                        let decoded: String = serde_json::from_slice(&quoted)?;
                        out.clear();
                        out.extend_from_slice(decoded.as_bytes());
                    }
                    return Ok(());
                }
                if b == b'\\' {
                    has_escape = true;
                    self.pos += 1;
                    if self.pos < self.len {
                        self.pos += 1;
                    } else {
                        out.extend_from_slice(&self.buf[start..self.pos]);
                        let esc = self.next_byte()?;
                        out.push(esc);
                        break;
                    }
                } else {
                    self.pos += 1;
                }
            }
            if self.pos > start && self.pos == self.len {
                out.extend_from_slice(&self.buf[start..self.pos]);
            }
            if !self.refill()? {
                bail!("unterminated JSON key string");
            }
        }
    }

    /// Skip any JSON value without allocating.
    fn skip_value(&mut self) -> Result<()> {
        self.skip_ws()?;
        let first = self.next_byte()?;
        match first {
            b'"' => self.skip_string_body(),
            b'{' | b'[' => {
                let mut depth = 1usize;
                while depth > 0 {
                    while self.pos < self.len {
                        let b = self.buf[self.pos];
                        self.pos += 1;
                        match b {
                            b'"' => self.skip_string_body()?,
                            b'{' | b'[' => depth += 1,
                            b'}' | b']' => {
                                depth -= 1;
                                if depth == 0 {
                                    return Ok(());
                                }
                            }
                            _ => {}
                        }
                    }
                    if depth > 0 && !self.refill()? {
                        bail!("unexpected EOF inside skipped JSON container");
                    }
                }
                Ok(())
            }
            _ => {
                // Number, true, false, null: consume until delimiter.
                loop {
                    while self.pos < self.len {
                        match self.buf[self.pos] {
                            b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']' => return Ok(()),
                            _ => self.pos += 1,
                        }
                    }
                    if !self.refill()? {
                        return Ok(());
                    }
                }
            }
        }
    }

    /// Capture the raw JSON bytes of a single value into `out` (clears `out` first).
    fn capture_value(&mut self, out: &mut Vec<u8>) -> Result<()> {
        out.clear();
        self.skip_ws()?;
        let first = self.next_byte()?;
        out.push(first);
        match first {
            b'"' => {
                loop {
                    let start = self.pos;
                    while self.pos < self.len {
                        let b = self.buf[self.pos];
                        self.pos += 1;
                        if b == b'"' {
                            out.extend_from_slice(&self.buf[start..self.pos]);
                            return Ok(());
                        }
                        if b == b'\\' {
                            if self.pos < self.len {
                                self.pos += 1;
                            } else {
                                out.extend_from_slice(&self.buf[start..self.pos]);
                                let esc = self.next_byte()?;
                                out.push(esc);
                                break;
                            }
                        }
                    }
                    if self.pos == self.len && self.pos > start {
                        out.extend_from_slice(&self.buf[start..self.pos]);
                    }
                    if !self.refill()? {
                        bail!("unterminated string in capture_value");
                    }
                }
            }
            b'{' | b'[' => {
                let mut depth = 1usize;
                let mut in_str = false;
                let mut escape = false;
                while depth > 0 {
                    let start = self.pos;
                    while self.pos < self.len {
                        let b = self.buf[self.pos];
                        self.pos += 1;
                        if in_str {
                            if escape {
                                escape = false;
                            } else if b == b'\\' {
                                escape = true;
                            } else if b == b'"' {
                                in_str = false;
                            }
                        } else {
                            match b {
                                b'"' => in_str = true,
                                b'{' | b'[' => depth += 1,
                                b'}' | b']' => {
                                    depth -= 1;
                                    if depth == 0 {
                                        out.extend_from_slice(&self.buf[start..self.pos]);
                                        return Ok(());
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    out.extend_from_slice(&self.buf[start..self.pos]);
                    if depth > 0 && !self.refill()? {
                        bail!("unexpected EOF in capture_value");
                    }
                }
                Ok(())
            }
            _ => loop {
                let start = self.pos;
                while self.pos < self.len {
                    match self.buf[self.pos] {
                        b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']' => {
                            out.extend_from_slice(&self.buf[start..self.pos]);
                            return Ok(());
                        }
                        _ => self.pos += 1,
                    }
                }
                out.extend_from_slice(&self.buf[start..self.pos]);
                if !self.refill()? {
                    return Ok(());
                }
            },
        }
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32> {
        self.skip_ws()?;
        let mut val: u64 = 0;
        let mut digits = 0usize;
        loop {
            while self.pos < self.len {
                let b = self.buf[self.pos];
                if b.is_ascii_digit() {
                    val = val * 10 + (b - b'0') as u64;
                    digits += 1;
                    self.pos += 1;
                } else {
                    ensure!(digits > 0 && val <= u32::MAX as u64, "invalid u32 in JSON");
                    return Ok(val as u32);
                }
            }
            if !self.refill()? {
                ensure!(digits > 0 && val <= u32::MAX as u64, "invalid u32 at EOF");
                return Ok(val as u32);
            }
        }
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32> {
        self.skip_ws()?;
        let neg = if self.peek()? == Some(b'-') {
            self.next_byte()?;
            true
        } else {
            false
        };
        let u = self.read_u32()? as i64;
        let v = if neg { -u } else { u };
        i32::try_from(v).context("i32 overflow in JSON")
    }

    #[inline]
    fn read_f64(&mut self) -> Result<f64> {
        self.skip_ws()?;
        let mut tmp = [0u8; 64];
        let mut n = 0usize;
        loop {
            while self.pos < self.len {
                let b = self.buf[self.pos];
                if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    ensure!(n < tmp.len(), "numeric literal too long in JSON");
                    tmp[n] = b;
                    n += 1;
                    self.pos += 1;
                } else {
                    let s = std::str::from_utf8(&tmp[..n])?;
                    return s
                        .parse::<f64>()
                        .with_context(|| format!("invalid f64 {s:?}"));
                }
            }
            if !self.refill()? {
                let s = std::str::from_utf8(&tmp[..n])?;
                return s
                    .parse::<f64>()
                    .with_context(|| format!("invalid f64 {s:?}"));
            }
        }
    }

    #[inline]
    fn read_f64_array<const N: usize>(&mut self) -> Result<[f64; N]> {
        self.expect(b'[')?;
        let mut arr = [0.0f64; N];
        for (i, slot) in arr.iter_mut().enumerate() {
            if i > 0 {
                self.expect(b',')?;
            }
            *slot = self.read_f64()?;
        }
        self.expect(b']')?;
        Ok(arr)
    }

    fn read_u32_array(&mut self, out: &mut Vec<u32>) -> Result<()> {
        self.expect(b'[')?;
        self.skip_ws()?;
        if self.peek()? == Some(b']') {
            self.next_byte()?;
            return Ok(());
        }
        loop {
            out.push(self.read_u32()?);
            self.skip_ws()?;
            match self.next_byte()? {
                b',' => continue,
                b']' => return Ok(()),
                other => bail!("expected ',' or ']' in u32 array, got '{}'", other as char),
            }
        }
    }

    fn parse_nodes_array(
        &mut self,
        nodes: &mut Vec<CompactNode>,
        all_children: &mut Vec<u32>,
        node_matrices: &mut HashMap<u32, [f64; 16]>,
        log_progress: bool,
    ) -> Result<()> {
        let start = Instant::now();
        self.expect(b'[')?;
        self.skip_ws()?;
        if self.peek()? == Some(b']') {
            self.next_byte()?;
            return Ok(());
        }
        let mut key_buf = Vec::with_capacity(64);
        let mut name_buf = Vec::with_capacity(128);
        loop {
            self.expect(b'{')?;
            let node_idx = u32::try_from(nodes.len()).context("node count exceeds u32")?;
            let mut node = CompactNode::default();
            let mut proxy_node = false;
            self.skip_ws()?;
            if self.peek()? == Some(b'}') {
                self.next_byte()?;
            } else {
                loop {
                    self.read_key_into(&mut key_buf)?;
                    self.expect(b':')?;
                    match key_buf.as_slice() {
                        b"name" => {
                            self.read_key_into(&mut name_buf)?;
                            if is_proxy_node_name_bytes(&name_buf) {
                                proxy_node = true;
                            }
                        }
                        b"mesh" => node.mesh = self.read_i32()?,
                        b"translation" => node.translation = self.read_f64_array::<3>()?,
                        b"rotation" => node.rotation = self.read_f64_array::<4>()?,
                        b"scale" => node.scale = self.read_f64_array::<3>()?,
                        b"children" => {
                            let c_start = all_children.len();
                            self.read_u32_array(all_children)?;
                            let c_len = all_children.len() - c_start;
                            node.children_start =
                                u32::try_from(c_start).context("children pool overflow")?;
                            node.children_len =
                                u32::try_from(c_len).context("node children_len overflow")?;
                        }
                        b"matrix" => {
                            let m = self.read_f64_array::<16>()?;
                            node_matrices.insert(node_idx, m);
                        }
                        _ => self.skip_value()?,
                    }
                    self.skip_ws()?;
                    match self.next_byte()? {
                        b',' => continue,
                        b'}' => break,
                        other => bail!(
                            "expected ',' or '}}' in node {node_idx}, got '{}'",
                            other as char
                        ),
                    }
                }
            }
            if proxy_node {
                // Drop mesh attachment on UE5 editor proxy nodes (e.g. GroundCollisionCube, TrafficCube_*).
                node.mesh = -2;
            }
            nodes.push(node);
            if log_progress && nodes.len() % 2_000_000 == 0 {
                eprintln!(
                    "[cook] streamed {}M nodes ({}M child refs) in {:.2}s",
                    nodes.len() / 1_000_000,
                    all_children.len() / 1_000_000,
                    start.elapsed().as_secs_f32()
                );
            }
            self.skip_ws()?;
            match self.next_byte()? {
                b',' => continue,
                b']' => break,
                other => bail!(
                    "expected ',' or ']' after node {node_idx}, got '{}'",
                    other as char
                ),
            }
        }
        if log_progress {
            eprintln!(
                "[cook] parsed {} nodes ({} children refs, {} matrix nodes) in {:.2}s",
                nodes.len(),
                all_children.len(),
                node_matrices.len(),
                start.elapsed().as_secs_f32()
            );
        }
        Ok(())
    }
}

/// Zero-allocation check for UE5 authoring/collision proxy node names during node streaming.
#[inline]
pub fn is_proxy_node_name_bytes(name: &[u8]) -> bool {
    if name.len() < 11 {
        return false;
    }
    let contains_ci = |hay: &[u8], needle: &[u8]| {
        hay.windows(needle.len())
            .any(|w| w.eq_ignore_ascii_case(needle))
    };
    contains_ci(name, b"groundcollisioncube") || contains_ci(name, b"trafficcube")
}

/// Stream-parse any glTF 2.0 file cleanly with low peak RAM.
pub fn parse_gltf_streaming(path: &Path, log_progress: bool) -> Result<ParsedGltf> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len = file.metadata()?.len();
    let buf_cap = if file_len > 64 << 20 {
        8 << 20 // 8 MiB buffer for multi-GB files
    } else {
        512 << 10 // 512 KiB for tile glTFs
    };
    let mut sc = ByteScanner::new(file, buf_cap);
    parse_from_scanner(&mut sc, file_len, log_progress)
}

/// Stream-parse ONLY `materials`, `textures`, and `images` from a glTF 2.0 file,
/// skipping `nodes`, `meshes`, `bufferViews`, and `accessors` without allocating.
pub fn parse_gltf_materials_only(
    path: &Path,
) -> Result<(Vec<GltfMaterial>, Vec<GltfTexture>, Vec<GltfImage>)> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut sc = ByteScanner::new(file, 512 << 10);
    let mut materials = Vec::new();
    let mut textures = Vec::new();
    let mut images = Vec::new();

    sc.expect(b'{')?;
    sc.skip_ws()?;
    if sc.peek()? == Some(b'}') {
        sc.next_byte()?;
        return Ok((materials, textures, images));
    }
    let mut key = Vec::with_capacity(64);
    let mut raw = Vec::new();
    loop {
        sc.read_key_into(&mut key)?;
        sc.expect(b':')?;
        match key.as_slice() {
            b"materials" => {
                sc.capture_value(&mut raw)?;
                materials = serde_json::from_slice(&raw).context("parsing glTF materials")?;
            }
            b"textures" => {
                sc.capture_value(&mut raw)?;
                textures = serde_json::from_slice(&raw).context("parsing glTF textures")?;
            }
            b"images" => {
                sc.capture_value(&mut raw)?;
                images = serde_json::from_slice(&raw).context("parsing glTF images")?;
            }
            _ => sc.skip_value()?,
        }
        sc.skip_ws()?;
        match sc.next_byte()? {
            b',' => continue,
            b'}' => break,
            other => bail!(
                "expected ',' or '}}' at top-level glTF object, got '{}'",
                other as char
            ),
        }
    }
    Ok((materials, textures, images))
}

/// Stream-parse from an in-memory reader (used by unit tests).
#[cfg(test)]
pub fn parse_gltf_from_reader<R: Read>(reader: R) -> Result<ParsedGltf> {
    let mut sc = ByteScanner::new(reader, 64 << 10);
    parse_from_scanner(&mut sc, 0, false)
}

fn parse_from_scanner<R: Read>(
    sc: &mut ByteScanner<R>,
    file_len: u64,
    log_progress: bool,
) -> Result<ParsedGltf> {
    let mut asset = GltfAsset::default();
    let mut scene = 0usize;
    let mut scenes = Vec::new();
    let mut nodes = if file_len > 1 << 30 {
        Vec::with_capacity(9_500_000)
    } else {
        Vec::new()
    };
    let mut all_children = if file_len > 1 << 30 {
        Vec::with_capacity(9_500_000)
    } else {
        Vec::new()
    };
    let mut node_matrices = HashMap::new();
    let mut meshes = Vec::new();
    let mut materials = Vec::new();
    let mut textures = Vec::new();
    let mut images = Vec::new();
    let mut buffers = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();

    sc.expect(b'{')?;
    sc.skip_ws()?;
    if sc.peek()? == Some(b'}') {
        sc.next_byte()?;
    } else {
        let mut key = Vec::with_capacity(64);
        let mut raw = Vec::new();
        loop {
            sc.read_key_into(&mut key)?;
            sc.expect(b':')?;
            match key.as_slice() {
                b"asset" => {
                    sc.capture_value(&mut raw)?;
                    asset = serde_json::from_slice(&raw).context("parsing glTF asset")?;
                }
                b"scene" => {
                    scene = sc.read_u32()? as usize;
                }
                b"scenes" => {
                    sc.capture_value(&mut raw)?;
                    scenes = serde_json::from_slice(&raw).context("parsing glTF scenes")?;
                }
                b"nodes" => {
                    sc.parse_nodes_array(&mut nodes, &mut all_children, &mut node_matrices, log_progress)?;
                }
                b"meshes" => {
                    sc.capture_value(&mut raw)?;
                    meshes = serde_json::from_slice(&raw).context("parsing glTF meshes")?;
                }
                b"materials" => {
                    sc.capture_value(&mut raw)?;
                    materials = serde_json::from_slice(&raw).context("parsing glTF materials")?;
                }
                b"textures" => {
                    sc.capture_value(&mut raw)?;
                    textures = serde_json::from_slice(&raw).context("parsing glTF textures")?;
                }
                b"images" => {
                    sc.capture_value(&mut raw)?;
                    images = serde_json::from_slice(&raw).context("parsing glTF images")?;
                }
                b"buffers" => {
                    sc.capture_value(&mut raw)?;
                    buffers = serde_json::from_slice(&raw).context("parsing glTF buffers")?;
                }
                b"bufferViews" => {
                    sc.capture_value(&mut raw)?;
                    buffer_views = serde_json::from_slice(&raw).context("parsing glTF bufferViews")?;
                }
                b"accessors" => {
                    sc.capture_value(&mut raw)?;
                    accessors = serde_json::from_slice(&raw).context("parsing glTF accessors")?;
                }
                _ => {
                    sc.skip_value()?;
                }
            }
            sc.skip_ws()?;
            match sc.next_byte()? {
                b',' => continue,
                b'}' => break,
                other => bail!(
                    "expected ',' or '}}' at top-level glTF object, got '{}'",
                    other as char
                ),
            }
        }
    }

    ensure!(
        asset.version == "2.0",
        "expected glTF 2.0, got {:?}",
        asset.version
    );
    Ok(ParsedGltf {
        scene,
        scenes,
        nodes,
        all_children,
        node_matrices,
        meshes,
        materials,
        textures,
        images,
        buffers,
        buffer_views,
        accessors,
    })
}
