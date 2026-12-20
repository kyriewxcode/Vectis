#![cfg(windows)]

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result};
use vectis_math::{Camera, DVec3};
use vectis_protocol::{AdapterSelection, DiagnosticChannel as Ch, WorldBuildRequest};
use vectis_render::scene::{Library, Sources};
use vectis_rhi_dx12::city::{
    MeshPageBatch, MeshPageLoaded, MeshPageRequest, MeshPageSource, Renderer, View,
};
use vectis_rhi_dx12::{discover_dxc, enumerate_adapters};
use vectis_world::{load_baked_chunk, load_world_manifest};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

const PAGE_BYTES: u64 = 65536;
const CLUSTER_BYTES: usize = 4096;

#[derive(Default, Debug)]
struct MockTrace {
    requests: Vec<MeshPageRequest>,
    issued_leases: Vec<u64>,
    retired: Vec<(u64, u64)>,
    reclaimed: Vec<u64>,
    active_leases: BTreeMap<u64, u64>,
    pending_retired: VecDeque<(u64, u64, u64)>,
    max_completed_seen: u64,
    storage_signals: u64,
}

struct InMemoryMeshPageSource {
    blobs: BTreeMap<String, Vec<u8>>,
    fence: ID3D12Fence,
    fence_val: u64,
    next_lease: u64,
    delay_ms: u64,
    trace: Arc<Mutex<MockTrace>>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl InMemoryMeshPageSource {
    fn new(
        device: &ID3D12Device,
        meshlets_dir: &std::path::Path,
        delay_ms: u64,
        trace: Arc<Mutex<MockTrace>>,
    ) -> Result<Self> {
        let mut blobs = BTreeMap::new();
        for entry in std::fs::read_dir(meshlets_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) == Some("vpage") {
                let hash = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .context("non-utf8 vpage name")?
                    .to_owned();
                blobs.insert(hash, std::fs::read(&path)?);
            }
        }
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }?;
        Ok(Self {
            blobs,
            fence,
            fence_val: 0,
            next_lease: 1,
            delay_ms,
            trace,
            workers: Vec::new(),
        })
    }
}

impl Drop for InMemoryMeshPageSource {
    fn drop(&mut self) {
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn create_zeroed_upload_page(device: &ID3D12Device) -> Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: PAGE_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut res: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut res,
        )?;
    }
    let res = res.context("CreateCommittedResource(mock mesh page)")?;
    unsafe {
        let mut dst = std::ptr::null_mut();
        res.Map(0, None, Some(&mut dst))?;
        std::ptr::write_bytes(dst as *mut u8, 0, PAGE_BYTES as usize);
        res.Unmap(0, None);
    }
    Ok(res)
}

impl MeshPageSource for InMemoryMeshPageSource {
    fn fetch_pages(
        &mut self,
        device: &ID3D12Device,
        requests: &[MeshPageRequest],
    ) -> Result<MeshPageBatch> {
        let mut pages = Vec::with_capacity(requests.len());
        let mut deferred_writes: Vec<(ID3D12Resource, Vec<u8>)> =
            Vec::with_capacity(requests.len());
        self.fence_val += 1;
        let target_val = self.fence_val;

        {
            let mut tr = self.trace.lock().unwrap();
            for req in requests {
                tr.requests.push(req.clone());
                let payload = self
                    .blobs
                    .get(&req.page_hash)
                    .with_context(|| format!("missing mock page {}", req.page_hash))?
                    .clone();
                let clusters = (payload.len() / CLUSTER_BYTES) as u32;
                let res = create_zeroed_upload_page(device)?;
                let lease_id = self.next_lease;
                self.next_lease += 1;
                tr.issued_leases.push(lease_id);
                tr.active_leases.insert(lease_id, target_val);
                deferred_writes.push((res.clone(), payload));
                pages.push(MeshPageLoaded {
                    resource: res,
                    clusters,
                    aligned_bytes: PAGE_BYTES,
                    lease_id: Some(lease_id),
                });
            }
            tr.storage_signals = target_val;
        }

        // Write real meshlet bytes asynchronously AFTER returning to the renderer, then
        // signal `storage_fence`. This physically proves `graphics_queue.Wait(&fence, val)`
        // blocks the mesh-shader pass until storage completion!
        let fence_clone = self.fence.clone();
        let delay = self.delay_ms;
        let handle = thread::spawn(move || {
            if delay > 0 {
                thread::sleep(Duration::from_millis(delay));
            }
            for (res, payload) in deferred_writes {
                unsafe {
                    let mut dst = std::ptr::null_mut();
                    res.Map(0, None, Some(&mut dst)).expect("map mock page");
                    std::ptr::copy_nonoverlapping(payload.as_ptr(), dst as *mut u8, payload.len());
                    res.Unmap(0, None);
                }
            }
            unsafe {
                fence_clone
                    .Signal(target_val)
                    .expect("signal mock storage fence");
            }
        });
        self.workers.push(handle);

        Ok(MeshPageBatch {
            pages,
            storage_fence: Some((self.fence.clone(), target_val)),
        })
    }

    fn retire_page(&mut self, lease_id: u64, graphics_fence: u64) {
        let mut tr = self.trace.lock().unwrap_or_else(|e| e.into_inner());
        tr.retired.push((lease_id, graphics_fence));
        if let Some(storage_fence) = tr.active_leases.remove(&lease_id) {
            tr.pending_retired
                .push_back((lease_id, storage_fence, graphics_fence));
        }
    }

    fn collect_retired(&mut self, completed_graphics_fence: u64) -> Result<u64> {
        let completed_storage = unsafe { self.fence.GetCompletedValue() };
        let mut tr = self.trace.lock().unwrap_or_else(|e| e.into_inner());
        tr.max_completed_seen = tr.max_completed_seen.max(completed_graphics_fence);
        let mut remaining = VecDeque::new();
        let mut reclaimed_bytes = 0u64;
        while let Some((lease_id, storage_fence, gfx_fence)) = tr.pending_retired.pop_front() {
            if completed_storage >= storage_fence && completed_graphics_fence >= gfx_fence {
                tr.reclaimed.push(lease_id);
                reclaimed_bytes += PAGE_BYTES;
            } else {
                remaining.push_back((lease_id, storage_fence, gfx_fence));
            }
        }
        tr.pending_retired = remaining;
        Ok(reclaimed_bytes)
    }
}

#[test]
fn m17_pluggable_mesh_page_source_wait_parity_and_retirement() -> Result<()> {
    let dxc = discover_dxc()?;
    let adapters = enumerate_adapters(true, Some(&dxc), true)?;
    let Some(adapter) = adapters.iter().find(|a| {
        !a.is_software
            && a.capabilities
                .as_ref()
                .is_some_and(|c| c.supports_mesh_shaders && c.supports_bindless_compute_probe)
    }) else {
        eprintln!("M17 MeshPageSource hardware test skipped: no Mesh Shader hardware adapter");
        return Ok(());
    };
    eprintln!("M17 MeshPageSource HW test on {}", adapter.name);

    let tmp = tempfile::tempdir()?;
    let world_dir = tmp.path().join("arcade");
    let cache_dir = tmp.path().join("cache");
    vectis_city::generate_arcade(&world_dir, 2048).map_err(anyhow::Error::msg)?;
    vectis_baker::build_world(&WorldBuildRequest {
        world_file: world_dir.join("world.vworld"),
        build_dir: cache_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })?;
    let manifest = load_world_manifest(&cache_dir, None)?;
    let lib = Library::open(&cache_dir, &manifest)?;
    let target = manifest
        .chunks
        .iter()
        .find_map(|&c| {
            load_baked_chunk(&cache_dir, &manifest, c)
                .unwrap()
                .unwrap()
                .instances
                .into_iter()
                .find(|i| {
                    ["forum", "belvedere", "terrace"]
                        .iter()
                        .any(|id| i.asset.contains(id))
                })
        })
        .expect("arcade has multi-page detailed building")
        .to_snapshot_record();

    let mut renderer = Renderer::new(
        lib,
        &AdapterSelection::Luid { luid: adapter.luid },
        true,
        true,
        256 << 20,
    )?;
    renderer.update(
        std::slice::from_ref(&target),
        &[target.home_chunk],
        &Sources::default(),
    )?;

    let mut near_view = View::new(
        319,
        211,
        Camera::look_at(
            target.position + DVec3::new(6.0, 0.0, -15.0),
            target.position,
            43.0,
            319.0 / 211.0,
        ),
    )
    .all();
    near_view.lod_pixels = 60.0;
    near_view.mesh_shaders = true;
    near_view.virtual_geometry = true;
    near_view.mesh_budget = 4 << 20;

    // 1. Baseline capture using default V0.2 loose `.vpage` file path.
    let baseline = renderer.capture(&near_view)?;
    baseline.verify()?;
    assert!(baseline.telemetry.near == 1);
    assert!(baseline.ids()?.iter().any(|&id| id != 0));

    // 2. Install delayed in-memory MeshPageSource (25 ms async write before signaling storage fence).
    let trace = Arc::new(Mutex::new(MockTrace::default()));
    let source = InMemoryMeshPageSource::new(
        renderer.device(),
        &cache_dir.join("shared/meshlets"),
        25,
        trace.clone(),
    )?;
    renderer.set_mesh_page_source(Box::new(source))?;
    assert_eq!(renderer.mesh_bytes(), 0);

    let custom = renderer.capture(&near_view)?;
    custom.verify()?;
    let stats = custom.telemetry.mesh.as_ref().unwrap();
    assert!(stats.meshlets > 16 && stats.triangles > 0 && stats.uploads > 4);

    // Pixel-exact parity across ALL color/geometry channels proves storage fence Wait worked!
    for ch in [Ch::Rgb, Ch::EntityId, Ch::Depth, Ch::Normal, Ch::Albedo] {
        assert_eq!(
            custom.data[&ch], baseline.data[&ch],
            "MeshPageSource pixel mismatch on {ch:?}"
        );
    }

    // Verify request metadata (hashes, paths, positive generation, pinned coarse priority).
    {
        let tr = trace.lock().unwrap();
        assert_eq!(tr.requests.len(), stats.uploads as usize);
        assert!(tr.requests.iter().all(|r| r.page_hash.len() == 64
            && r.path.ends_with(format!("{}.vpage", r.page_hash))
            && r.generation >= 1));
        assert!(tr.requests.iter().any(|r| r.priority == i32::MAX));
        assert_eq!(tr.issued_leases.len(), stats.uploads as usize);
        assert!(tr.storage_signals >= 1);
    }

    // 3. Held graphics queue retirement check: switch to realtime (capture = false, 4 pages/frame),
    //    prepare targets first so switching capture mode cleanly retires the capture targets, then
    //    hold the queue across 2 near frames (loading the complete detail chain into frame 201) +
    //    1 far frame (202). None of the pinned detail leases may retire while frame 201 is held!
    let mut far_view = near_view.clone();
    far_view.capture = false;
    far_view.camera = Camera::look_at(
        target.position + DVec3::new(0.0, 0.0, -3000.0),
        target.position,
        43.0,
        319.0 / 211.0,
    );
    let mut near_rt = near_view.clone();
    near_rt.capture = false;
    renderer.prepare(&near_rt)?;
    let retired_before_hold = trace.lock().unwrap().retired.len();

    let gate = renderer.hold()?;
    renderer.submit(200, &near_rt)?;
    let pinned_fence = renderer.submit(201, &near_rt)?;
    renderer.submit(202, &far_view)?;
    // While frame 201 is still held on the GPU, detail pages remain pinned (0 new retired leases).
    {
        let tr = trace.lock().unwrap();
        assert_eq!(
            tr.retired.len(),
            retired_before_hold,
            "in-flight mesh page leases retired early while held: {:?}",
            &tr.retired[retired_before_hold..]
        );
    }
    gate.release()?;
    let results = renderer.drain()?;
    assert_eq!(
        results[1]
            .telemetry
            .mesh
            .as_ref()
            .unwrap()
            .fallback_instances,
        0,
        "frame 201 should have pinned the complete detail chain"
    );
    assert!(
        results[2].telemetry.mesh.as_ref().unwrap().pending_bytes > 0,
        "frame 202 should have kept frame 201's detail pages pending while held"
    );

    // Next far-view frame sees Arc::strong_count == 1 for detail pages -> retires & collects them!
    renderer.submit(203, &far_view)?;
    let drained = renderer.drain()?;
    assert!(drained[0].telemetry.mesh.as_ref().unwrap().evictions > 0);
    {
        let tr = trace.lock().unwrap();
        let newly_retired = &tr.retired[retired_before_hold..];
        assert!(
            !newly_retired.is_empty(),
            "evicted detail page leases were not retired"
        );
        assert!(
            newly_retired
                .iter()
                .all(|&(_, gfx_fence)| gfx_fence >= pinned_fence),
            "retired lease graphics fence too low: {newly_retired:?} vs pinned_fence={pinned_fence}"
        );
        assert!(
            !tr.reclaimed.is_empty(),
            "collect_retired did not reclaim completed leases"
        );
    }

    // 4. Clearing the custom source retires and reclaims ALL remaining pinned coarse leases.
    renderer.clear_mesh_page_source()?;
    assert_eq!(renderer.mesh_bytes(), 0);
    {
        let tr = trace.lock().unwrap();
        assert!(
            tr.active_leases.is_empty(),
            "unretired leases remain: {:?}",
            tr.active_leases
        );
        assert!(
            tr.pending_retired.is_empty(),
            "unreclaimed leases remain: {:?}",
            tr.pending_retired
        );
        assert_eq!(tr.reclaimed.len(), tr.issued_leases.len());
    }

    // Default loose-file path still works cleanly after clearing custom source.
    let restored = renderer.capture(&near_view)?;
    restored.verify()?;
    assert_eq!(restored.data[&Ch::Rgb], baseline.data[&Ch::Rgb]);
    assert_eq!(restored.data[&Ch::EntityId], baseline.data[&Ch::EntityId]);

    let msgs = renderer.messages();
    assert!(msgs.is_empty(), "DX12 GBV/Debug messages: {msgs:#?}");
    Ok(())
}
