//! DXGI flip presentation and an isolated, display-space egui pass. The
//! swapchain has its own fence and retains its source until the copy completes.
use super::*;
use bytemuck::{Pod, Zeroable};
use std::time::{Duration, Instant};
use windows::Win32::{
    Foundation::{BOOL, HWND, RECT},
    Graphics::{Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, Dxgi::*},
};

const BUFFERS: u32 = 3;
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;

// Windowed flip chains must opt in at creation and keep the flag on resize.
fn swap_chain_flags(factory: &IDXGIFactory4) -> DXGI_SWAP_CHAIN_FLAG {
    let mut supported = BOOL::default();
    let result = factory.cast::<IDXGIFactory5>().and_then(|factory| unsafe {
        factory.CheckFeatureSupport(
            DXGI_FEATURE_PRESENT_ALLOW_TEARING,
            std::ptr::from_mut(&mut supported).cast(),
            size_of::<BOOL>() as u32,
        )
    });
    if result.is_ok() && supported.as_bool() {
        DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
    } else {
        DXGI_SWAP_CHAIN_FLAG(0)
    }
}

fn present_params(vsync: bool, flags: DXGI_SWAP_CHAIN_FLAG) -> (u32, DXGI_PRESENT) {
    if vsync {
        (1, DXGI_PRESENT(0))
    } else if flags.contains(DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) {
        (0, DXGI_PRESENT_ALLOW_TEARING)
    } else {
        (0, DXGI_PRESENT(0))
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct HudVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: u32,
}
pub struct Batch {
    pub scissor: [i32; 4],
    pub first: u32,
    pub count: u32,
}
#[derive(Default)]
pub struct Overlay {
    pub image: Vec<u32>,
    pub dims: [u32; 2],
    pub dirty: bool,
    pub verts: Vec<HudVertex>,
    pub batches: Vec<Batch>,
}
struct PresentSlot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    keep: Vec<ID3D12Resource>,
    fence: u64,
}
impl PresentSlot {
    fn new(d: &ID3D12Device) -> Result<Self> {
        let allocator = unsafe { d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }?;
        let list: ID3D12GraphicsCommandList =
            unsafe { d.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }?;
        set_d3d_name(&list, "swapchain composition");
        unsafe { list.Close() }?;
        Ok(Self {
            allocator,
            list,
            keep: Vec::new(),
            fence: 0,
        })
    }
}

pub struct Surface {
    swap: IDXGISwapChain3,
    swap_flags: DXGI_SWAP_CHAIN_FLAG,
    fence: ID3D12Fence,
    serial: u64,
    slots: Vec<PresentSlot>,
    rtv: Heap,
    buffers: Vec<ID3D12Resource>,
    font: Option<ID3D12Resource>,
    pso: ID3D12PipelineState,
    root: ID3D12RootSignature,
    width: u32,
    height: u32,
    screenshot: Option<PathBuf>,
}

impl Surface {
    pub fn new(renderer: &Renderer, hwnd: HWND, width: u32, height: u32) -> Result<Self> {
        ensure!(width > 0 && height > 0, "zero swapchain size");
        let d = renderer.device();
        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))? };
        let swap_flags = swap_chain_flags(&factory);
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            Format: FORMAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: BUFFERS,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: swap_flags.0 as u32,
            ..Default::default()
        };
        let swap: IDXGISwapChain3 = unsafe {
            let swap = factory.CreateSwapChainForHwnd(renderer.queue(), hwnd, &desc, None, None)?;
            factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER)?;
            swap.cast()?
        };
        let root = renderer.pipelines.root.clone();
        let path = renderer.pipelines.shaders.with_file_name("hud.hlsl");
        let shader = |entry, profile| {
            dxil_cache::compile(&vectis_dxc::HlslJob {
                dxc: renderer.dxc(),
                source_path: &path,
                entry_point: entry,
                target_profile: profile,
                include_dir: None,
                options: &["-HV", "2021", "-WX", "-Zi", "-Qembed_debug"].map(String::from),
            })
        };
        let pso = graphics(
            d,
            &root,
            &shader("OverlayVS", "vs_6_6")?,
            &shader("OverlayPS", "ps_6_6")?,
            &[FORMAT],
            false,
            "egui overlay",
        )?;
        let mut surface = Self {
            swap,
            swap_flags,
            fence: unsafe { d.CreateFence(0, D3D12_FENCE_FLAG_NONE) }?,
            serial: 0,
            slots: (0..BUFFERS)
                .map(|_| PresentSlot::new(d))
                .collect::<Result<_>>()?,
            rtv: Heap::new(
                d,
                D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                BUFFERS,
                false,
                "swapchain RTVs",
            )?,
            font: None,
            pso,
            root,
            buffers: Vec::new(),
            width,
            height,
            screenshot: None,
        };
        surface.acquire(d)?;
        Ok(surface)
    }
    fn acquire(&mut self, d: &ID3D12Device) -> Result<()> {
        for i in 0..BUFFERS {
            let target: ID3D12Resource = unsafe { self.swap.GetBuffer(i) }?;
            set_d3d_name(&target, &format!("backbuffer {i}"));
            unsafe { d.CreateRenderTargetView(&target, None, self.rtv.at(i)) };
            self.buffers.push(target);
        }
        Ok(())
    }
    fn wait(&self, signal: u64) -> Result<()> {
        let start = Instant::now();
        while unsafe { self.fence.GetCompletedValue() } < signal {
            ensure!(
                start.elapsed() < Duration::from_secs(10),
                "swapchain fence timeout"
            );
            std::thread::yield_now();
        }
        Ok(())
    }
    pub fn drain(&mut self) -> Result<()> {
        self.wait(self.serial)?;
        for slot in &mut self.slots {
            slot.keep.clear();
        }
        Ok(())
    }
    pub fn resize(&mut self, renderer: &mut Renderer, w: u32, h: u32) -> Result<()> {
        if w == 0 || h == 0 || (self.width, self.height) == (w, h) {
            return Ok(());
        }
        renderer.drain()?;
        self.drain()?;
        self.buffers.clear();
        unsafe {
            self.swap
                .ResizeBuffers(BUFFERS, w, h, FORMAT, self.swap_flags)
        }?;
        self.width = w;
        self.height = h;
        self.acquire(renderer.device())
    }
    /// One explicitly requested post-HUD swapchain sample, outside benchmark and snapshot output.
    pub fn request_screenshot(&mut self, path: PathBuf) {
        self.screenshot = Some(path);
    }
    pub fn present(
        &mut self,
        r: &Renderer,
        pixels: Option<&[u8]>,
        hud: &mut Overlay,
        vsync: bool,
    ) -> Result<()> {
        let d = r.device();
        let i = unsafe { self.swap.GetCurrentBackBufferIndex() };
        let back = &self.buffers[i as usize];
        self.wait(self.slots[i as usize].fence)?;
        let slot = &mut self.slots[i as usize];
        slot.keep.clear();
        let list = &slot.list;
        unsafe {
            slot.allocator.Reset()?;
            list.Reset(&slot.allocator, None)?;
        }
        let copy = D3D12_RESOURCE_STATE_COPY_DEST;
        let present = D3D12_RESOURCE_STATE_PRESENT;
        record_transition(list, back, present, copy);
        if let Some(rgba) = pixels {
            let fp = Footprint::new(d, back);
            ensure!(
                rgba.len() == fp.height * fp.row,
                "diagnostic size differs from swapchain"
            );
            let mut padded = vec![0; fp.len()];
            for (row, dst) in rgba
                .chunks_exact(fp.row)
                .zip(padded.chunks_exact_mut(fp.stride()))
            {
                dst[..row.len()].copy_from_slice(row);
            }
            let src = create_upload_buffer(d, &padded, "diagnostic visualization")?;
            fp.copy(list, back, &src, true);
            slot.keep.push(src);
        } else {
            let targets = r.targets.as_ref().context("missing scene output")?;
            ensure!(
                (self.width, self.height) == (targets.width, targets.height),
                "swapchain size mismatch"
            );
            let rgb = targets.resources.get("rgb").context("missing RGB")?;
            record_transition(
                list,
                rgb,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            unsafe { list.CopyResource(back, rgb) };
            record_transition(
                list,
                rgb,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            );
            slot.keep.push(rgb.clone());
        }
        if hud.verts.is_empty() {
            record_transition(list, back, copy, present);
        } else {
            if hud.dirty || self.font.is_none() {
                ensure!(
                    hud.image.len() == hud.dims[0] as usize * hud.dims[1] as usize
                        && !hud.image.is_empty(),
                    "incomplete font atlas"
                );
                self.font = Some(create_upload_buffer(
                    d,
                    bytemuck::cast_slice(&hud.image),
                    "egui font",
                )?);
                hud.dirty = false;
            }
            let atlas = self.font.as_ref().context("missing egui font")?;
            let verts = create_upload_buffer(d, bytemuck::cast_slice(&hud.verts), "egui vertices")?;
            record_transition(list, back, copy, D3D12_RESOURCE_STATE_RENDER_TARGET);
            unsafe {
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    Width: self.width as f32,
                    Height: self.height as f32,
                    MaxDepth: 1.,
                    ..Default::default()
                }]);
                list.OMSetRenderTargets(1, Some(&self.rtv.at(i)), true, None);
                list.SetDescriptorHeaps(&[
                    Some(r.storage.texture_heap.heap.clone()),
                    Some(r.storage.sampler_heap.heap.clone()),
                ]);
                list.SetGraphicsRootSignature(&self.root);
                list.SetGraphicsRoot32BitConstants(0, 2, hud.dims.as_ptr().cast(), 0);
                list.SetGraphicsRootShaderResourceView(2, addr(&verts));
                list.SetGraphicsRootShaderResourceView(3, addr(atlas));
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.SetPipelineState(&self.pso);
                for batch in &hud.batches {
                    let [left, top, right, bottom] = batch.scissor;
                    list.RSSetScissorRects(&[RECT {
                        left,
                        top,
                        right,
                        bottom,
                    }]);
                    list.DrawInstanced(batch.count, 1, batch.first, 0);
                }
            }
            slot.keep.push(verts);
            slot.keep.push(atlas.clone());
            record_transition(list, back, D3D12_RESOURCE_STATE_RENDER_TARGET, present);
        }
        let mut screenshot = None;
        if let Some(path) = self.screenshot.take() {
            let fp = Footprint::new(d, back);
            let dst = readback(d, fp.len() as u64, "viewport proof")?;
            record_transition(list, back, present, D3D12_RESOURCE_STATE_COPY_SOURCE);
            fp.copy(list, back, &dst, false);
            record_transition(list, back, D3D12_RESOURCE_STATE_COPY_SOURCE, present);
            slot.keep.push(dst.clone());
            screenshot = Some((path, fp, dst));
        }
        unsafe {
            list.Close()?;
            r.queue().ExecuteCommandLists(&[Some(list.cast()?)]);
            let (interval, flags) = present_params(vsync, self.swap_flags);
            let status = self.swap.Present(interval, flags);
            let next = self.serial + 1;
            r.queue()
                .Signal(&self.fence, next)
                .map_err(|e| r.ctx.classify_dx12_error("present fence", e))?;
            self.serial = next;
            slot.fence = next;
            status
                .ok()
                .map_err(|e| r.ctx.classify_dx12_error("Present", e))?;
        }
        if let Some((path, fp, dst)) = screenshot {
            self.wait(self.serial)?;
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let mut png =
                png::Encoder::new(std::fs::File::create_new(&path)?, self.width, self.height);
            png.set_color(png::ColorType::Rgba);
            png.set_depth(png::BitDepth::Eight);
            let mut w = png.write_header()?;
            w.write_image_data(&fp.unpack(&dst)?)?;
            w.finish()?;
        }
        Ok(())
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

#[test]
fn uncapped_present_keeps_interval_zero_even_without_tearing_support() {
    let tearing = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    assert_eq!(
        present_params(false, tearing),
        (0, DXGI_PRESENT_ALLOW_TEARING)
    );
    assert_eq!(
        present_params(false, DXGI_SWAP_CHAIN_FLAG(0)),
        (0, DXGI_PRESENT(0))
    );
    assert_eq!(present_params(true, tearing), (1, DXGI_PRESENT(0)));
}
