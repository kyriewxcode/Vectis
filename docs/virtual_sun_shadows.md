# 核心区虚拟阴影贴图

[预览入口](../examples/vice_city/README.md) · [DX12 实现](../crates/vectis-rhi-dx12/src/city/vsm.rs) · [页表与缓存](../crates/vectis-rhi-dx12/src/city/vsm/pages.rs) · [着色器](../shaders/shadows.hlsli) · [对比工具](../tools/packed_city/compare_vsm.py)

## 使用

在仓库根目录执行。需要已有的本地核心区打包资源。启动脚本复用现有二进制，更新源码后先构建一次。

```powershell
cargo build --release --locked -p vectis-cli --example core_city
.\examples\vice_city\view_core.cmd --preset 4 --width 1920 --height 1080
```

按 `G` 切换 HUD 的曲线和详情。详情中 `Updated / needed` 为本帧重画页数和请求页数，`Resident pages` 含不在当前视野内的可复用页。`Draws / triangles` 统计本帧补页的索引绘制，与主视图几何计数分开。同一投影物可能参与多个更新矩形。F7 的主视图过度绘制颜色不会因缓存了太阳阴影而改变。

## 实现和边界

- 静态打包场景默认使用分页太阳阴影。查看器通过 `VECTIS_VSM=0` 切回 CSM，渲染 API 可设置 `View.virtual_shadows = false`。普通流送城市场景、PCSS 软影、DXR 和局部灯光保留各自的原路径。
- 沿用四级太阳投影，半径为 24、96、384、3072 米，每纹素覆盖 3.125、12.5、50、400 厘米。每级用 16 × 16 页的滑动窗口，单页 128 × 128 纹素。深度图集为 4096 × 4096 D32，固定 64 MiB，比旧 3072² 深度图多 28 MiB。四级各有 256 个物理槽位。该项采用固定显存预算，节省的是重复绘制。
- CPU 根据相机侧平面、级联范围和滤波边界保守请求可见区域。页键为层级和有符号世界页坐标，物理地址循环复用。仅合并物理与逻辑空间均连续的脏页。可见性检测针对接收阴影的区域。太阳投影平面的包围盒层次结构保留屏幕外投影物。
- GPU 使用局部深度清除、按矩形裁剪和 `ExecuteIndirect` 绘制。最近级使用原始索引，其他级允许沿用误差不超过 0.75 个阴影纹素的根簇索引。阴影更新的索引列表由 CPU 构造。接收面采用 5 × 5 旋转 PCF，跨页逐点寻址。缺页时整组采样向粗级回退。
- 只有提交成功才发布页表。相机移动复用世界深度，太阳方向、有效阴影 LOD 阈值、场景内容或图集重建会使缓存失效。近两级根据 MASK 底色纹理的加载与淘汰刷新相交页。远两级使用常驻 mip 的透明度，避免近景 VT 更新触发整片远景重画。远处细小镂空可能与旧路径有轻微差异。

## RTX 5080 实测

2026-12-20，核心区 56,704 个实例，1920 × 1080，VT 256 MiB，分簇误差 2 px。相同 Release 程序在隐藏窗口关闭垂直同步。每个机位预热后连续测 32 帧。表中 GPU 为整帧中位耗时，FPS 为实测吞吐。首帧列为进入该机位第一帧的 `sun_depth` 耗时，按表中次序连续切换机位。

| 机位 | CSM GPU ms | VSM GPU ms | CSM FPS | VSM FPS | VSM 首帧重画 / 请求 | 首帧阴影 ms |
|---|---:|---:|---:|---:|---:|---:|
| 斜俯视 | 31.02 | 21.43 | 31.0 | 46.0 | 350 / 350 | 11.78 |
| 商业街 | 5.63 | 2.80 | 169.4 | 290.7 | 292 / 341 | 3.48 |
| 办公区 | 7.81 | 3.34 | 120.0 | 269.3 | 350 / 406 | 4.50 |
| 高楼区 | 15.62 | 8.74 | 63.1 | 110.1 | 209 / 343 | 3.09 |
| 全区俯视 | 35.29 | 25.84 | 27.9 | 38.4 | 298 / 423 | 0.06 |
| 河岸 | 13.72 | 4.82 | 71.7 | 194.0 | 190 / 346 | 3.18 |

预热后 192 帧累计更新 0 页。首个斜俯视机位冷启动仍需 60,872 次阴影绘制，涉及 1.84 亿个三角形，整帧 GPU 为 43.41 ms，原 CSM 为 36.71 ms。页面数量相近时，投影物密度也会影响耗时。

两条路线各向前 32 米再返回，逐帧读取 201 个 GPU 样本。每 50 步保存一张真实着色原图。逐帧读回会影响 CPU 帧间隔，此处只列 GPU 时间。

| 路线 | CSM → VSM 整帧中位 ms | CSM → VSM 整帧 P95 ms | CSM → VSM 阴影 P95 ms | 重画 / 请求页次 | 页复用率 |
|---|---:|---:|---:|---:|---:|
| 高楼区 | 15.40 → 8.32 | 16.97 → 9.46 | 8.14 → 0.015 | 136 / 68,754 | 99.80% |
| 商业街 | 4.90 → 2.78 | 5.96 → 3.81 | 2.98 → 0.523 | 3,647 / 68,742 | 94.69% |

五组固定机位与十组移动截图中，按每个像素 RGB 最大通道差计算的 P99 均为 0，单帧平均绝对通道差低于 0.005（0–255）。斜俯视有 5 个像素的通道差达到 64 以上，最大为 91。高楼区返回原点与起点图逐像素一致，商业街返回图的平均绝对通道差为 0.00077。抽样对比仍可能漏掉其他位置的接缝和细小投影差异。

## 复现

使用新的输出目录。以下示例记录高楼区，将 `--preset 4` 改为 `--preset 2` 可测商业街。

```powershell
$run = 'out/vice_preview/vectis_lod/vsm-' + (Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Path $run | Out-Null
$viewer = '.\examples\vice_city\view_core.cmd'
$previous = $env:VECTIS_VSM
try {
    foreach ($mode in 'csm', 'vsm') {
        $env:VECTIS_VSM = if ($mode -eq 'csm') { '0' } else { '1' }
        & $viewer --capture "$run/$mode"
        & $viewer --width 1920 --height 1080 --smoke --profile-frames 32 > "$run/$mode.stdout"
        & $viewer --width 1920 --height 1080 --preset 4 --walk-rgb --lod-walk "$run/$mode-walk"
    }
} finally {
    $env:VECTIS_VSM = $previous
}
python -B tools/packed_city/compare_vsm.py "$run/csm" "$run/vsm" --profile "$run/vsm.stdout" --walk "$run/vsm-walk" --csm-walk "$run/csm-walk"
cargo test --release --locked -p vectis-rhi-dx12 --lib --test packed_lod
```
