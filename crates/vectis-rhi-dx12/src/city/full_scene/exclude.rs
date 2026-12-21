//! Per-export exclusion list for duplicate, proxy, or alternate-state instances.
//! Skips listed `short_id`s at load time without rebuilding packed geometry caches.
use anyhow::{ensure, Result};
use serde::Deserialize;
use std::collections::BTreeSet;
use std::io::Read;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExclusionList {
    instances: u32,
    excluded: Vec<u32>,
}

pub(super) fn load(input: impl Read, expected_instances: u32) -> Result<BTreeSet<u32>> {
    let list: ExclusionList = serde_json::from_reader(input)?;
    ensure!(
        list.instances == expected_instances,
        "exclude profile expects {} instances, but pack has {}",
        list.instances,
        expected_instances
    );
    Ok(list.excluded.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_valid_exclusions_and_rejects_mismatch() {
        let input = br#"{"instances":10,"excluded":[3,7,3]}"#;
        let ids = load(&input[..], 10).unwrap();
        assert_eq!(ids, BTreeSet::from([3, 7]));
        assert!(load(&input[..], 11).is_err());
    }
}
