use vectis_rhi_dx12::city::{DisplayMode, Renderer, View};
use windows::Win32::Graphics::Direct3D12::*;

/// Sample the interactive counter after the graph, without changing the view
/// into a native capture (which deliberately counts the unfiltered stream).
pub fn counts(renderer: &mut Renderer, view: &View) -> Vec<u32> {
    let mut live = view.clone();
    live.set_display(DisplayMode::Overdraw);
    let device = renderer.device().clone();
    let pixels = (live.width * live.height) as usize;
    let mut staging: Option<ID3D12Resource> = None;
    renderer
        .submit_with(renderer.submitted() + 1, &live, |list, targets| {
            let src = &targets["fragments"];
            // Buffers exported in COMMON can promote to COPY_SOURCE.
            unsafe {
                let mut desc = src.GetDesc();
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        CreationNodeMask: 1,
                        VisibleNodeMask: 1,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut staging,
                )?;
                list.CopyBufferRegion(staging.as_ref().unwrap(), 0, src, 0, desc.Width);
            }
            Ok(())
        })
        .unwrap();
    renderer.drain().unwrap();
    let staging = staging.unwrap();
    unsafe {
        let mut data = std::ptr::null_mut();
        staging.Map(0, None, Some(&mut data)).unwrap();
        let counts = std::slice::from_raw_parts(data.cast::<u32>(), pixels).to_vec();
        staging.Unmap(0, Some(&D3D12_RANGE::default()));
        counts
    }
}
