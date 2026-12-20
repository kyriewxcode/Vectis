use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MeshStats {
    /// Actual amplified mesh workgroups before per-cluster frustum rejection.
    pub meshlets: u32,
    pub culled: u32,
    pub triangles: u32,
    pub uploads: u32,
    pub evictions: u32,
    pub reuploads: u32,
    pub read_bytes: u64,
    pub resident_bytes: u64,
    pub pending_bytes: u64,
    pub budget: u64,
    pub fallback_instances: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DxrStats {
    pub rebuilt: bool,
    /// CPU wall time to look up or allocate and record this pass. GPU time
    /// is measured independently in the dxr_build timestamp interval.
    pub record_ms: f64,
    pub instances: u32,
    pub meshes: u32,
    pub acceleration_bytes: u64,
    pub scratch_bytes: u64,
    pub instance_bytes: u64,
    /// Aligned allocation bytes at record time, including earlier frames.
    pub resident_bytes: u64,
}

/// Frame ID is the join key. Neither queue completion order nor polling order
/// can change the CPU sample associated with a timestamp result.
#[derive(Default)]
pub struct Samples {
    pending: BTreeMap<u64, Frame>,
    complete: BTreeMap<u64, Frame>,
}
/// Frustum counts remain available on Frame for CPU/GPU agreement.
/// This describes the actual color/depth streams after optional occlusion.
#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
pub struct OcclusionStats {
    pub history_valid: bool,
    pub early: u32,
    pub candidates: u32,
    pub recovered: u32,
    pub culled: u32,
    pub submitted: u32,
    pub triangles: u32,
    pub near: u32,
}
/// Disjoint benchmark main-thread intervals in ms, excluding explicit waits.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default)]
pub struct CpuStages {
    pub bookkeeping: f64,
    pub view: f64,
    pub streaming: f64,
    pub submit: f64,
    pub collect_results: f64,
}
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Frame {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_stages_ms: Option<CpuStages>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<MeshStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dxr: Option<DxrStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occlusion: Option<OcclusionStats>,
    pub frame: u64,
    pub tick: u64,
    pub cpu_ms: f64,
    pub gpu_ms: f64,
    pub frame_ms: f64,
    pub wait_ms: f64,
    #[serde(default)]
    pub queue_wait_ms: f64,
    pub missing: usize,
    pub cpu_bytes: u64,
    pub gpu_bytes: u64,
    pub chunks: usize,
    pub instances: u32,
    pub visible: u32,
    pub triangles: u32,
    pub near: u32,
    pub camera: [i32; 2],
    pub position: [f64; 3],
    pub passes: BTreeMap<String, f64>,
    pub upload_bytes: u64,
    pub retiring_bytes: u64,
    pub fence: u64,
    pub frequency: u64,
}
impl Samples {
    pub fn start(&mut self, row: Frame) -> Result<()> {
        ensure!(
            !self.pending.contains_key(&row.frame) && !self.complete.contains_key(&row.frame),
            "duplicate CPU frame"
        );
        self.pending.insert(row.frame, row);
        Ok(())
    }
    pub fn resolve(&mut self, id: u64, update: impl FnOnce(&mut Frame)) -> Result<()> {
        let mut row = self
            .pending
            .remove(&id)
            .context("unexpected GPU sample ID")?;
        update(&mut row);
        ensure!(
            row.frame == id
                && row.gpu_ms.is_finite()
                && row.gpu_ms > 0.
                && !row.passes.is_empty()
                && row.passes.values().all(|x| x.is_finite() && *x >= 0.)
                && row.passes.values().sum::<f64>() > 0.,
            "invalid timestamps for frame {id}"
        );
        self.complete.insert(id, row);
        Ok(())
    }
    pub fn finish(self, expected: usize) -> Result<Vec<Frame>> {
        ensure!(
            expected > 0 && self.pending.is_empty() && self.complete.len() == expected,
            "missing frame measurements"
        );
        Ok(self.complete.into_values().collect())
    }
}

#[derive(Serialize, Debug, PartialEq)]
pub struct Distribution {
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}
pub fn distribution(mut samples: Vec<f64>) -> Result<Distribution> {
    ensure!(
        !samples.is_empty() && samples.iter().all(|v| v.is_finite() && *v >= 0.),
        "empty or invalid timing series"
    );
    samples.sort_by(f64::total_cmp);
    let nearest = |percent: usize| samples[(samples.len() * percent).div_ceil(100) - 1];
    Ok(Distribution {
        p50: nearest(50),
        p95: nearest(95),
        p99: nearest(99),
        max: nearest(100),
    })
}
#[derive(Debug, Serialize)]
pub struct Stats {
    pub cpu_ms: Distribution,
    pub gpu_ms: Distribution,
    pub frame_ms: Distribution,
    pub slow_frames: usize,
    pub missing_frames: usize,
    pub max_wait_ms: f64,
    pub cpu_peak: u64,
    pub gpu_peak: u64,
}
impl Stats {
    pub fn summarize(rows: &[Frame]) -> Result<Self> {
        Ok(Self {
            cpu_ms: distribution(rows.iter().map(|r| r.cpu_ms).collect())?,
            gpu_ms: distribution(rows.iter().map(|r| r.gpu_ms).collect())?,
            frame_ms: distribution(rows.iter().map(|r| r.frame_ms).collect())?,
            slow_frames: rows.iter().filter(|f| f.frame_ms > 16.67).count(),
            missing_frames: rows.iter().filter(|f| f.missing > 0).count(),
            max_wait_ms: rows.iter().map(|r| r.wait_ms).fold(0., f64::max),
            cpu_peak: rows.iter().map(|r| r.cpu_bytes).max().unwrap_or_default(),
            gpu_peak: rows.iter().map(|r| r.gpu_bytes).max().unwrap_or_default(),
        })
    }
}

#[test]
fn m4_metrics_quantiles() {
    assert!(distribution(vec![]).is_err());
    assert!(distribution(vec![f64::NAN]).is_err());
    assert_eq!(
        distribution((1..=100).rev().map(f64::from).collect()).unwrap(),
        Distribution {
            p50: 50.,
            p95: 95.,
            p99: 99.,
            max: 100.
        }
    );
    let mut s = Samples::default();
    for (i, t) in [1., 2., 16.67, 16.68].into_iter().enumerate() {
        s.start(Frame {
            frame: i as u64,
            frame_ms: t,
            cpu_ms: t,
            missing: usize::from(i == 1),
            ..Default::default()
        })
        .unwrap();
    }
    for id in [2, 0, 3, 1] {
        s.resolve(id, |r| {
            r.gpu_ms = id as f64 + 1.;
            r.passes.insert("draw".into(), r.gpu_ms);
        })
        .unwrap();
    }
    let rows = s.finish(4).unwrap();
    assert_eq!(rows[2].gpu_ms, 3.);
    let stats = Stats::summarize(&rows).unwrap();
    assert_eq!(stats.frame_ms.p50, 2.);
    assert_eq!((stats.slow_frames, stats.missing_frames), (1, 1));
    let mut s = Samples::default();
    s.start(Frame::default()).unwrap();
    assert!(s.finish(1).is_err());
}
