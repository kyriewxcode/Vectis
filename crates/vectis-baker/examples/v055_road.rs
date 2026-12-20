//! Repack Poly Haven Asphalt 02 into the Emerald Square road atlas.
//! Run from the repository root after fetching the CC0 inputs.
use std::{error::Error, fs::File, io::BufWriter, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const N: usize = 4096;
const TILE: usize = N / 4;

fn read(file: &Path, width: usize) -> Result<Vec<u8>> {
    let mut decoder = png::Decoder::new(File::open(file)?);
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info()?;
    let mut bytes = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut bytes)?;
    if (info.width, info.height) != (width as u32, width as u32) {
        return Err(format!("unexpected atlas size: {}", file.display()).into());
    }
    match info.color_type {
        png::ColorType::Rgb => Ok(bytes),
        png::ColorType::Rgba => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect()),
        _ => Err("RGB(A) input required".into()),
    }
}

fn main() -> Result<()> {
    let src = Path::new("artifacts/emerald_square/gltf/Textures");
    let dst = Path::new("out/v055/assets");
    let base = read(&src.join("Road_BaseColor.png"), N / 2)?;
    for (kind, channel) in [
        ("BaseColor", "diff"),
        ("Normal", "nor_gl"),
        ("Specular", "arm"),
    ] {
        let original = read(&src.join(format!("Road_{kind}.png")), N / 2)?;
        let scan = read(&dst.join(format!("asphalt_02_{channel}_4k.png")), N)?;
        // Match the atlas scale at four repeats, prefilter before subsampling.
        let mut tile = vec![[0f32; 3]; TILE * TILE];
        for (i, p) in scan.as_chunks::<3>().0.iter().enumerate() {
            let t = &mut tile[i / N / 4 * TILE + (i % N) / 4];
            for c in 0..3 {
                let f = f32::from(p[c]);
                t[c] += if channel == "diff" { f * f } else { f };
            }
        }
        for p in &mut tile {
            for f in p {
                *f /= 16.;
                if channel == "diff" {
                    *f = f.sqrt();
                }
            }
        }
        let mut output = vec![0u8; N * N * 3];
        for (i, p) in output.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let (x, y) = (i % N, i / N);
            let j = 3 * (y / 2 * (N / 2) + x / 2);
            // The road atlas has two concrete islands. Keep both and their UV gutters.
            let concrete = (y >= N * 51 / 100 && x < N * 65 / 100)
                || (y < N / 5 && x > N * 52 / 100 && x < N * 72 / 100);
            // Lane paint is brighter than the asphalt, including the yellow stripe.
            let paint = (f32::from(base[j].max(base[j + 1])) - 107.) / 52.;
            let weight = if concrete {
                0.
            } else {
                1. - paint.clamp(0., 1.)
            };
            let detail = tile[y % TILE * TILE + x % TILE];
            for c in 0..3 {
                let mut old = f32::from(original[j + c]);
                // The original Specular red channel is empty. Use neutral AO off-road.
                if channel == "arm" && c == 0 {
                    old = 255.;
                }
                p[c] = (old + (detail[c] - old) * weight).round() as u8;
            }
        }
        let file = File::create(dst.join(format!("road_{channel}.png")))?;
        let mut enc = png::Encoder::new(BufWriter::new(file), N as u32, N as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()?.write_image_data(&output)?;
    }
    Ok(())
}
