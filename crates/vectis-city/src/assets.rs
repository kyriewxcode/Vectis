//! Hand-built indexed meshes. The material variants in each district share a
//! binary vertex/index buffer. Both levels are standalone glTF 2.0 scenes.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use serde_json::{json, Value};

use super::{save, save_json, SIDE};

pub(super) mod arcade;
pub(super) mod skyline;
type Point = [f32; 3];

#[derive(Default)]
struct Mesh {
    vertices: Vec<[f32; 8]>,
    indices: Vec<u16>,
}

impl Mesh {
    // Vertices are split at hard edges. Faces are counterclockwise from outside.
    fn face(&mut self, points: &[Point], roof: bool) {
        let [x, y, z] = points[0];
        let [a, b, c] = points[1];
        let [d, e, f] = points[2];
        let nx = (b - y) * (f - z) - (c - z) * (e - y);
        let ny = (c - z) * (d - x) - (a - x) * (f - z);
        let nz = (a - x) * (e - y) - (b - y) * (d - x);
        let len = (nx * nx + ny * ny + nz * nz).sqrt();

        let base = self.vertices.len() as u16;
        let uv = [[0., 1.], [1., 1.], [1., 0.], [0., 0.]];
        for (&[x, y, z], [u, v]) in points.iter().zip(uv) {
            // The upper eighth of the atlas is the roof strip.
            let v = if roof {
                0.02 + 0.08 * v
            } else {
                0.125 + 0.875 * v
            };
            self.vertices
                .push([x, y, z, nx / len, ny / len, nz / len, u, v]);
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
        if points.len() == 4 {
            self.indices.extend_from_slice(&[base, base + 2, base + 3]);
        }
    }

    fn walls(&mut self, [x0, y0, z0]: Point, [x1, y1, z1]: Point) {
        let outline = [[x0, z0], [x0, z1], [x1, z1], [x1, z0], [x0, z0]];
        for edge in outline.windows(2) {
            let [x, z] = edge[0];
            let [a, b] = edge[1];
            self.face(&[[x, y0, z], [a, y0, b], [a, y1, b], [x, y1, z]], false);
        }
    }

    fn cuboid(&mut self, [x, y, z]: Point, [a, b, c]: Point) {
        self.walls([x, y, z], [a, b, c]);
        self.face(&[[x, b, z], [x, b, c], [a, b, c], [a, b, z]], true);
        self.face(&[[x, y, z], [a, y, z], [a, y, c], [x, y, c]], true);
    }

    fn house() -> Self {
        let mut mesh = Self::default();
        let h = 0.625;
        mesh.walls([-1., -1., -1.], [1., h, 1.]);
        mesh.face(
            &[
                [-1., -1., -1.],
                [1., -1., -1.],
                [1., -1., 1.],
                [-1., -1., 1.],
            ],
            true,
        );
        // Gable ends and pitched roof.
        for s in [-1., 1.] {
            mesh.face(&[[-s, h, s], [s, h, s], [0., 1., s]], false);
            mesh.face(&[[0., 1., -s], [0., 1., s], [s, h, s], [s, h, -s]], true);
        }
        mesh
    }

    fn tower(near: bool) -> Self {
        let mut mesh = Self::default();
        if near {
            // Split the facade UVs at mid-height for two tiers of glazing.
            mesh.walls([-1., -1., -1.], [1., 0., 1.]);
            mesh.walls([-1., 0., -1.], [1., 1., 1.]);
            mesh.face(
                &[[-1., 1., -1.], [-1., 1., 1.], [1., 1., 1.], [1., 1., -1.]],
                true,
            );
            mesh.face(
                &[
                    [-1., -1., -1.],
                    [1., -1., -1.],
                    [1., -1., 1.],
                    [-1., -1., 1.],
                ],
                true,
            );
        } else {
            mesh.cuboid([-1.; 3], [1.; 3]);
        }
        mesh
    }

    fn shelter(near: bool) -> Self {
        let mut mesh = Self::default();
        mesh.cuboid([-1., 0.82, -1.], [1., 1., 1.]);
        if near {
            for x in [-0.8, 0.8] {
                mesh.cuboid([x - 0.04, -1., -0.8], [x + 0.04, 0.82, -0.58]);
            }
            mesh.cuboid([-0.8, -0.58, -0.58], [0.8, -0.5, 0.18]);
            mesh.cuboid([-0.8, -0.5, -0.58], [0.8, 0., -0.48]);
        } else {
            mesh.cuboid([-0.8, -1., -0.8], [0.8, 0.82, -0.58]);
        }
        mesh
    }

    fn save_buffer(&self, folder: &Path, name: &str) -> io::Result<Buffer> {
        let mut bytes = Vec::new();
        for component in self.vertices.iter().flatten() {
            bytes.extend_from_slice(&component.to_le_bytes());
        }
        for i in &self.indices {
            bytes.extend_from_slice(&i.to_le_bytes());
        }
        let uri = format!("{name}.bin");
        save(&folder.join(&uri), bytes)?;
        Ok(Buffer {
            uri,
            vertices: self.vertices.len(),
            indices: self.indices.len(),
        })
    }
}

struct Buffer {
    uri: String,
    vertices: usize,
    indices: usize,
}

impl Buffer {
    fn save_gltf(&self, folder: &Path, file: &str, image: &str) -> io::Result<Value> {
        let vertex_bytes = self.vertices * 32;
        let index_bytes = self.indices * 2;
        let filtered = skyline::KINDS
            .iter()
            .any(|name| image.strip_suffix(".png") == Some(*name));
        let (metal, rough) = match image {
            "glass.png" => (0.45, 0.23),
            "tree.png" => (0., 0.97),
            "crown.png" => (0.23, 0.51),
            _ => (0.12, 0.72),
        };
        let document = json!({
            "asset": { "version": "2.0", "generator": "vectis-city" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                "indices": 3, "material": 0, "mode": 4
            }] }],
            "materials": [{ "pbrMetallicRoughness": {
                "metallicFactor": metal, "roughnessFactor": rough,
                "baseColorTexture": { "index": 0 }
            } }],
            "textures": [{ "source": 0, "sampler": 0 }],
            "images": [{ "uri": image, "mimeType": "image/png" }],
            "samplers": [{ "minFilter": if filtered{9987}else{9729}, "magFilter": 9729, "wrapS": 33071, "wrapT": 33071 }],
            "buffers": [{ "uri": self.uri, "byteLength": vertex_bytes + index_bytes }],
            "bufferViews": [
                { "buffer": 0, "byteLength": vertex_bytes, "byteStride": 32, "target": 34962 },
                { "buffer": 0, "byteOffset": vertex_bytes, "byteLength": index_bytes, "target": 34963 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": self.vertices, "type": "VEC3",
                  "min": [-1,-1,-1], "max": [1,1,1] },
                { "bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": self.vertices, "type": "VEC3" },
                { "bufferView": 0, "byteOffset": 24, "componentType": 5126, "count": self.vertices, "type": "VEC2" },
                { "bufferView": 1, "componentType": 5123, "count": self.indices, "type": "SCALAR" }
            ]
        });
        save_json(&folder.join(file), &document)?;
        Ok(
            json!({ "asset": format!("assets/{file}"), "first_index": 0, "index_count": self.indices }),
        )
    }
}

fn write_texture(path: &Path, [red, green, blue]: [u8; 3]) -> io::Result<()> {
    let mut pixels = Vec::new();
    for y in 0..64 {
        for x in 0..64 {
            let rgb = if y < 8 {
                [red - 36, green - 50, blue - 48]
            } else if (2..=5).contains(&(x % 8)) && (2..=6).contains(&(y % 8)) {
                [48, 80 + y, 145]
            } else {
                [red, green, blue]
            };
            pixels.extend_from_slice(&rgb);
            pixels.push(255);
        }
    }
    let mut png = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png, 64, 64);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(io::Error::other)?;
        writer.write_image_data(&pixels).map_err(io::Error::other)?;
        writer.finish().map_err(io::Error::other)?;
    }
    save(path, png)
}

pub(super) fn write_assets(out: &Path, skyline: bool, arcade: bool) -> io::Result<()> {
    let folder = out.join("assets");
    let house = Mesh::house().save_buffer(&folder, "house")?;
    let tower = Mesh::tower(true).save_buffer(&folder, "tower")?;
    let simple = Mesh::tower(false).save_buffer(&folder, "simple")?;
    let shelter = Mesh::shelter(true).save_buffer(&folder, "shelter")?;
    let shelter_far = Mesh::shelter(false).save_buffer(&folder, "shelter_far")?;
    let mut lods = BTreeMap::new();
    let mut pair = |name: &str, image: &str, near: &Buffer, far: &Buffer| -> io::Result<()> {
        let near_file = format!("{name}.gltf");
        let far_file = format!("{name}_far.gltf");
        let levels = [
            near.save_gltf(&folder, &near_file, image)?,
            far.save_gltf(&folder, &far_file, image)?,
        ];
        lods.insert(format!("assets/{near_file}"), levels);
        Ok(())
    };
    write_texture(&folder.join("civic.png"), [116, 164, 178])?;
    pair("landmark", "civic.png", &tower, &simple)?;
    pair("shelter", "civic.png", &shelter, &shelter_far)?;
    for z in 0..SIDE {
        for x in 0..SIDE {
            let name = format!("district_{x}_{z}");
            let image = format!("{name}.png");
            write_texture(
                &folder.join(&image),
                [
                    151 + 12 * x as u8,
                    138 + 10 * z as u8,
                    112 + 8 * (x ^ z) as u8,
                ],
            )?;
            pair(&name, &image, &house, &simple)?;
        }
    }
    if skyline {
        for kind in skyline::KINDS {
            let image = format!("{kind}.png");
            skyline::atlas(&folder.join(&image), kind)?;
            let near = skyline::mesh(kind, true).save_buffer(&folder, kind)?;
            let far = skyline::mesh(kind, false).save_buffer(&folder, &format!("{kind}_far"))?;
            pair(kind, &image, &near, &far)?;
        }
    }
    if arcade {
        for (i, name) in arcade::NAMES.into_iter().enumerate() {
            let near = arcade::mesh(i, true).save_buffer(&folder, name)?;
            let far = arcade::mesh(i, false).save_buffer(&folder, &format!("{name}_far"))?;
            pair(
                name,
                ["quartz.png", "crown.png", "glass.png", "loft.png"][i],
                &near,
                &far,
            )?;
        }
    }
    save_json(&out.join("lods.json"), &lods)
}
