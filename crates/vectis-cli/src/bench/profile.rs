//! Aggregate after GPU resolution, outside the benchmark clock.
use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use vectis_render::metrics::{distribution, Distribution, Frame};

#[derive(Serialize)]
struct Hotspot<'a> {
    name: &'a str,
    samples: usize,
    peak_frame: u64,
    #[serde(flatten)]
    timing: Distribution,
}

#[derive(Default)]
struct Series<'a>(BTreeMap<&'a str, Vec<(u64, f64)>>);

impl<'a> Series<'a> {
    fn push(&mut self, name: &'a str, frame: u64, ms: f64) {
        self.0.entry(name).or_default().push((frame, ms));
    }

    fn ranked(self) -> Result<Vec<Hotspot<'a>>> {
        let mut out = Vec::new();
        for (name, values) in self.0 {
            let peak_frame = values
                .iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .context("empty profile series")?
                .0;
            out.push(Hotspot {
                name,
                samples: values.len(),
                peak_frame,
                timing: distribution(values.into_iter().map(|(_, ms)| ms).collect())?,
            });
        }
        out.sort_by(|a, b| b.timing.p99.total_cmp(&a.timing.p99));
        Ok(out)
    }
}

pub(super) fn report(rows: &[Frame]) -> Result<Value> {
    let mut cpu = Series::default();
    let mut gpu = Series::default();
    let mut waits = Series::default();
    for r in rows {
        let c = r.cpu_stages_ms.context("missing benchmark CPU stages")?;
        cpu.push("bookkeeping", r.frame, c.bookkeeping);
        cpu.push("view", r.frame, c.view);
        cpu.push("streaming", r.frame, c.streaming);
        cpu.push("submit", r.frame, c.submit);
        cpu.push("collect_results", r.frame, c.collect_results);
        waits.push("streaming", r.frame, r.wait_ms);
        waits.push("gpu_queue", r.frame, r.queue_wait_ms);
        for (pass, &ms) in &r.passes {
            gpu.push(pass, r.frame, ms);
        }
    }
    let mut slowest: Vec<_> = rows.iter().collect();
    slowest.sort_by(|a, b| b.frame_ms.total_cmp(&a.frame_ms));
    slowest.truncate(10);
    Ok(json!({
        "frames": rows.len(),
        "cpu_stages_ms": cpu.ranked()?,
        "waits_ms": waits.ranked()?,
        "gpu_passes_ms": gpu.ranked()?,
        "slowest_frames": slowest,
    }))
}

#[test]
fn ranks_observed_passes_and_preserves_frame_ids() {
    let mut rows: Vec<_> = (1..=12)
        .map(|i| Frame {
            frame: 100 + i,
            frame_ms: i as f64,
            cpu_stages_ms: Some(Default::default()),
            passes: BTreeMap::from([("draw".into(), 1.)]),
            ..Default::default()
        })
        .collect();
    rows[3].passes.insert("build".into(), 5.);
    rows[6].queue_wait_ms = 2.;
    let p = report(&rows).unwrap();
    let first = &p["gpu_passes_ms"][0];
    assert_eq!(first["name"], "build");
    assert_eq!(first["samples"], 1);
    assert_eq!(first["peak_frame"], 104);
    assert_eq!(first["p99"], 5.);
    assert_eq!(p["waits_ms"][0]["peak_frame"], 107);
    assert_eq!(p["slowest_frames"].as_array().unwrap().len(), 10);
    assert_eq!(p["slowest_frames"][0]["frame"], 112);
}
