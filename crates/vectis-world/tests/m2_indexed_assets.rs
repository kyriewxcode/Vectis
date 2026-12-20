use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::json;
use vectis_world::{decode_png_bytes_rgba8, import_gltf_static, TextureMagFilter};

#[test]
fn m2_indexed_bounds_and_texture_aliases() {
    let directory = std::env::temp_dir().join(format!(
        "vectis-indexed-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&directory).unwrap();
    let mut png_data = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_data, 1, 1);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[3, 7, 13]).unwrap();
        writer.finish().unwrap();
    }
    fs::write(directory.join("image.png"), &png_data).unwrap();
    // An unreferenced vertex in the shared POSITION accessor must not put this
    // triangle in hundreds of additional streaming chunks.
    let mut buffer = Vec::new();
    for p in [
        [0.0f32, 0., 0.],
        [2., 0., 0.],
        [0., 1., 0.],
        [65536., 0., 0.],
    ] {
        for f in p.into_iter().chain([0., 0., 1.]).chain([0., 0.]) {
            buffer.extend(f.to_le_bytes());
        }
    }
    buffer.extend([0, 1, 2]);
    fs::write(directory.join("mesh.bin"), buffer).unwrap();
    let gltf = json!({
        "asset":{"version":"2.0"},
        "scenes":[{"nodes":[0]}],
        "nodes":[{"mesh":0}],
        "meshes":[{"primitives":[
            {"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}, "indices":3,"material":0},
            {"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}, "indices":3,"material":1}
        ]}],
        "materials":[
            {"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}},
            {"pbrMetallicRoughness":{"baseColorTexture":{"index":1}}}
        ],
        "images":[{"uri":"image.png"}],
        "textures":[{"source":0,"sampler":0},{"source":0,"sampler":1}],
        "samplers":[{"magFilter":9728},{"magFilter":9729}],
        "buffers":[{"uri":"mesh.bin","byteLength":131}],
        "bufferViews":[
            {"buffer":0,"byteLength":128,"byteStride":32},
            {"buffer":0,"byteOffset":128,"byteLength":3}
        ],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,0,0],"max":[65536,1,0]},
            {"bufferView":0,"byteOffset":12,"componentType":5126,"count":4,"type":"VEC3"},
            {"bufferView":0,"byteOffset":24,"componentType":5126,"count":4,"type":"VEC2"},
            {"bufferView":1,"componentType":5121,"count":3,"type":"SCALAR"}
        ]
    });
    let file = directory.join("model.gltf");
    fs::write(&file, gltf.to_string()).unwrap();
    let asset = import_gltf_static(&file).unwrap();
    fs::remove_dir_all(directory).unwrap();
    assert_eq!(asset.local_bounds.max.x, 2.0);
    assert_eq!(asset.textures.len(), 1);
    assert_eq!(asset.textures[0].rgba8_pixels, [3, 7, 13, 255]);
    let first = asset.materials[0].base_color_texture.as_ref().unwrap();
    let second = asset.materials[1].base_color_texture.as_ref().unwrap();
    assert_eq!(first.imported_texture_index, second.imported_texture_index);
    assert_eq!(first.sampler.mag_filter, TextureMagFilter::Nearest);
    assert_eq!(second.sampler.mag_filter, TextureMagFilter::Linear);

    *png_data.last_mut().unwrap() ^= 1;
    assert!(decode_png_bytes_rgba8(&png_data, "bad IEND checksum").is_err());
}
