//! Per-export corrections for tiled base color and normal maps. UV1 must
//! already be present in every primitive using the selected material.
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
}

pub(super) fn apply(materials: &mut [Material], input: impl Read) -> Result<()> {
    let bindings: Vec<Binding> = serde_json::from_reader(input)?;
    for Binding {
        material,
        base,
        normal,
    } in bindings
    {
        let m = materials
            .get_mut(material as usize)
            .with_context(|| format!("detail UV material {material} out of range"))?;
        ensure!(
            base != u32::MAX && m.base_tex == base && m.normal_tex == normal,
            "detail UV profile does not match textures for material {material}"
        );
        // Slots 0 and 2 occupy two bits each. Preserve the other three selectors.
        m.uv_sets = (m.uv_sets & !3) | 1;
        if normal != u32::MAX {
            m.uv_sets = (m.uv_sets & !(3 << 4)) | (1 << 4);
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
    fn rejects_incompatible_pack() {
        let mut mats = [Material::default()];
        let input = br#"[{"material":0,"base":3,"normal":0}]"#;
        assert!(apply(&mut mats, &input[..]).is_err());
        assert!(apply(&mut [], &input[..]).is_err());
    }
}
