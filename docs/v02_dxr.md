# V0.2 M9 · DXR 光照与反射

在支持 DXR 1.1 的设备上，`--dxr` 为城市场景的不透明表面启用太阳阴影和一次镜面反射。主视图仍用索引绘制或 Mesh Shaders 生成。点击窗户会选中窗户所属的建筑，即使画面中能看到马路对面的倒影。

## 比较同一机位的画面

在仓库根目录运行以下 PowerShell 命令。每次生成和采集使用新的输出目录。可用 `--adapter-luid` 指定探测结果中的硬件。

```powershell
cargo build --release --workspace --bins --locked
$v = './target/release/vectis.exe'
& $v --list-adapters --probe
$d = 'out/m9'
& $v city generate --arcade --out "$d/arcade" --instances 10000
$opts = @('city','capture','--world',"$d/arcade/world.vworld",
    '--eye','1022,22,968','--target','1040,20,992','--fov','51',
    '--width','960','--height','540','--channels','all','--physical-sky')
& $v @opts --out "$d/raster"
& $v @opts --dxr --out "$d/dxr"
$report = Get-Content "$d/dxr/report.json" -Raw | ConvertFrom-Json
$report.path
$report.draws.dxr
```

首先检查 `path.dxr`。如果适配器缺少 DXR 1.1，或没有请求 RGB 通道，渲染器沿用光栅光照，在 `path.fallback` 说明原因。此时画面不能作为光追证据。比较两张 `rgb.png` 时还应核对同机位的 `entity_id.u32`、深度、法线和基色。文件布局见[七个诊断通道](rendering_and_snapshots.md)。

## 场景更新与资源释放

[加速结构构建](../crates/vectis-rhi-dx12/src/city/raytracing.rs)在 RenderGraph 的 `dxr_build` 阶段执行。

1. 每份驻留的近景网格共用一个对象空间底层加速结构（BLAS）。顶层加速结构（TLAS）包含全部驻留实例，包括相机视锥外可能出现在反射中的物体。CPU 在双精度下计算相对第一个活动区块的位移，再写入单精度实例变换。
2. 构建时按设备返回的大小为各结构划分互不重叠的内存和工作区。底层构建结束后插入 UAV 屏障，顶层构建后再次插入屏障，随后才能从像素着色器查询。
3. 同一渲染目标下，单独移动相机或改变太阳角可以复用整套结构。新增、移除和替换实例会使缓存失效。下一次绘制时重建整套结构。命令提交并成功发出 Fence 信号后才发布新缓存。
4. 在途帧持有其使用的加速结构、构建工作区和实例上传缓冲。每类缓冲最多缓存三份，只有在对应 Fence 完成、旧场景和所有在途帧都释放引用后才能再次写入。下一次重建优先复用能容纳请求的最小空闲缓冲。排空帧队列时回收备用缓冲，当前场景的加速结构继续可读。清空场景并排空在途帧后，`Renderer::dxr_bytes()` 返回 0。继续绘制空场景会构建空 TLAS。

[像素着色器](../shaders/raytracing.hlsli)用 `RayQuery` 测试太阳方向的可见性。反射射线命中后根据实例槽位、三角形编号和重心坐标查找材质、纹理、UV 与法线，对命中点再做一次太阳可见性测试。未命中的反射使用近似地面颜色或天空辐射。程序化地面保持原来的视觉背景语义，启用 `--shadows` 时仍可接收级联阴影。

## 计时与显存

`city capture` 的 `report.json` 在 `draws.dxr` 下记录本帧数据。`city bench` 的 `frames.jsonl` 每行以 `dxr` 保存同一组字段。启用 Hi-Z 的采集可能已在预备帧完成构建。

| 字段 | 含义 |
| --- | --- |
| `rebuilt`、`meshes`、`instances` | 本帧是否重建、BLAS 数、TLAS 实例数 |
| `record_ms` | CPU 查询缓存、准备资源和录制 DXR 命令的耗时。区块读盘和场景更新另计 |
| `acceleration_bytes` | 当前 BLAS 和 TLAS 合并分配的对齐字节数 |
| `scratch_bytes`、`instance_bytes` | 本帧构建使用的工作区和实例上传缓冲容量，含复用的缓冲。无需重建时均为零 |
| `resident_bytes` | 录制时的全部 DXR 分配，含备用容量和前几帧尚未释放的资源。共享分配只统计一次 |

GPU 构建耗时见 `passes.dxr_build`，实际射线查询计入 `passes.opaque`。分析跨块尖峰时，可按 `rebuilt` 分组比较 `record_ms`、`cpu_ms` 和 `upload_bytes`。同一帧可能同时发生区块更新、纹理上传、几何分页与加速结构重建。DXR 的独立分配单列，场景的 `gpu_bytes` 和 `--gpu-budget` 不覆盖它，估计峰值时要关注同一帧的各项占用。

## 复验与限制

```powershell
cargo test --locked -p vectis-render m9
cargo test --locked -p vectis-rhi-dx12 --lib --test m9_dxr m9 -- --nocapture
```

[硬件用例](../crates/vectis-rhi-dx12/tests/m9_dxr.rs)在 128 × 128 的固定机位测试视锥外反射、遮挡、跨区变换、不同实例共用 BLAS、缓存复用和延迟回收。没有匹配的硬件时会打印未覆盖提示。RTX 5080 的一次 GPU-Based Validation 验证中，改变相机后方物体的颜色，镜面中心 RGB 从 `[32, 60, 81]` 变为 `[27, 60, 101]`。移除太阳方向的遮挡物后，中心 RGB 从 `[92, 149, 173]` 变为 `[140, 187, 200]`。开启 DXR 前后，六个非 RGB 通道逐字节相同。同机位同时启用虚拟几何、Hi-Z、级联阴影、物理天空和云层时，七个通道均与相同光照下的索引绘制一致。调试层没有报告警告或错误。

用例还会阻塞直接队列，连续提交三帧，逐帧切换镜中物体的颜色。解除阻塞后检查每帧的反射、拾取和分配字节。第二批提交复用第一批已经完成的分配，最后排空队列并检查备用内存已回收。

当前只追踪驻留区块中的不透明三角形。反射最多一次，距离上限 4096 米，粗糙度达到 0.9 时使用环境光近似。太阳可见性射线最长 8192 米。反射环境未模拟体积云散射和程序化路面细节。主视图退回粗 LOD 时，二次射线仍使用近景几何，两者的细节可能不同。共享 BLAS 的范围限于同一批驻留实例，频繁换区仍有完整重建的开销。
