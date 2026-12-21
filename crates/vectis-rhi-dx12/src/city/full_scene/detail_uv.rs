//! Per-export corrections for tiled base color and normal maps. UV1 overrides
//! require UV1 on every primitive using the selected material; UV0 scale
//! overrides keep UV0 and pack a Q12.4 multiplier into `uv_sets[31:16]`.
use super::Material;
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::io::Read;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    material: u32,
    base: u32,
    normal: u32,
    #[serde(default)]
    uv0_scale: Option<f32>,
}

pub(in crate::city) fn apply(materials: &mut [Material], input: impl Read) -> Result<()> {
    let bindings: Vec<Binding> = serde_json::from_reader(input)?;
    for Binding {
        material,
        base,
        normal,
        uv0_scale,
    } in bindings
    {
        let m = materials
            .get_mut(material as usize)
            .with_context(|| format!("detail UV material {material} out of range"))?;
        ensure!(
            base != u32::MAX && m.base_tex == base && m.normal_tex == normal,
            "detail UV profile does not match textures for material {material}"
        );
        if let Some(scale) = uv0_scale {
            ensure!(
                scale.is_finite() && (0.0625..=4095.9375).contains(&scale),
                "invalid uv0_scale {scale} for material {material}"
            );
            let q = (scale * 16.0).round() as u32;
            ensure!((1..=u16::MAX as u32).contains(&q), "uv0_scale out of Q12.4 range");
            m.uv_sets = (m.uv_sets & 0xffff) | (q << 16);
        } else {
            // Slots 0 and 2 occupy two bits each. Preserve the other three selectors.
            m.uv_sets = (m.uv_sets & !3) | 1;
            if normal != u32::MAX {
                m.uv_sets = (m.uv_sets & !(3 << 4)) | (1 << 4);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_only_the_matching_color_and_normal() {
        let mut mats = [Material {
            uv_sets: 0x144,
            ..Default::default()
        }; 2];
        let input = br#"[{"material":1,"base":0,"normal":0}]"#;
        apply(&mut mats, &input[..]).unwrap();
        assert_eq!([mats[0].uv_sets, mats[1].uv_sets], [0x144, 0x155]);
    }

    #[test]
    fn encodes_uv0_scale_in_high_bits_without_switching_to_uv1() {
        let mut mats = [Material {
            uv_sets: 0x144,
            ..Default::default()
        }; 1];
        let input = br#"[{"material":0,"base":0,"normal":0,"uv0_scale":96}]"#;
        apply(&mut mats, &input[..]).unwrap();
        assert_eq!(mats[0].uv_sets & 0xffff, 0x144);
        assert_eq!(mats[0].uv_sets >> 16, 96 * 16);
    }

    #[test]
    fn rejects_incompatible_pack_or_invalid_scale() {
        let mut mats = [Material::default()];
        let input = br#"[{"material":0,"base":3,"normal":0}]"#;
        assert!(apply(&mut mats, &input[..]).is_err());
        assert!(apply(&mut [], &input[..]).is_err());
        let bad_scale = br#"[{"material":0,"base":0,"normal":0,"uv0_scale":0}]"#;
        assert!(apply(&mut mats, &bad_scale[..]).is_err());
    }
}
