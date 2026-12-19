# Streaming City · 从漫游到像素拾取

[直接看原生画面](../../docs/roadmap/showcase.html) · [验收数据](../../docs/V0.1验收.md) · [Agent 编辑步骤](AGENTS.md) · [生成器说明](../../crates/vectis-city/README.md)

## V0.2 高密度街景

准备好下方 Windows 构建环境后，双击 [view_v02.cmd](view_v02.cmd) 启动 1600 × 900 漫游。首次运行会编译 Release 并在 `out/v02-demo` 生成万实例城市，后续启动复用该世界和构建缓存。左键拖动转向，W A S D 移动，Q / E 升降，Esc 退出。

脚本请求开启虚拟几何、Mesh Shaders、DXR、物理天空、级联阴影、Hi-Z 和体积云。云量在 900 个模拟步内由 30% 变为 72%。设备支持情况、画面对照和性能数据见 [V0.2 验收记录](../../docs/V0.2验收.md)。在仓库根目录运行 `./examples/streaming_city/view_v02.cmd --smoke` 可在隐藏窗口检查 60 帧后自动退出。

## 构建与设备探测

在 Windows 的 PowerShell 中从仓库根目录运行。准备 MSVC Rust、带 DXC 的 Windows SDK、DirectX 图形工具和支持 SM 6.6、Resource Binding Tier 3 的设备。生成器和采集命令使用新目录，同一个世界的增量构建共用一个构建目录。

```powershell
cargo build --release --locked --workspace --bins
$v = './target/release/vectis.exe'
& $v --list-adapters --probe
$d = 'out/city-demo'
$e = 'examples/streaming_city'
```

## 看城市

`--skyline` 在相同地块上增加玻璃幕墙、塔楼、低层住宅和树木。它的资源工作集更大。下面的第二条命令在原生窗口中漫游，关闭窗口后再导出 2560 × 1440 晨光图。

```powershell
& $v city generate --out "$d/skyline" --instances 10000 --skyline
$sky = "$d/skyline/world.vworld"
& $v city view --world $sky --build-dir "$d/sky-build" --shadows --physical-sky --hi-z
& $v city capture --world $sky --out "$d/daybreak" --width 2560 --height 1440 --shadows --physical-sky --hi-z --eye 1500,111,769 --target 1047,84,1032 --fov 36 --sun 146,4 --exposure 1.05 --lod-pixels 23
```

- 按住鼠标左键拖动转向，用 W A S D 平移，Q 下降，E 上升，左 Shift 加速。
- 1 至 7 依次切换实景、实体编号、基色、法线、深度、包围盒和过度绘制。H 切换 HUD，Tab 切换输入焦点。暂停用 P，录制用 R，回放用 L，Esc 退出。
- 手动检查时先确认 HUD 从等待采样变为显示 GPU 时间，再切换七个通道。改变窗口大小，最小化、恢复并切出焦点，检查相机没有跳动或卡住。最后回放录制路线，确认地标与终点相同。

下面的两次运行会在隐藏的原生窗口中自动切换通道和调整尺寸，各运行 60 帧。`--record` 和 `--play` 分开使用。截图包含 HUD，离屏图不含 UI。计时文字会变，复核时比较返回的 `pose`、`tick`、`channels`、`sizes` 和 `debug_messages`。

```powershell
$opts = @('city','view','--world',$sky,'--build-dir',"$d/sky-build",'--hidden','--smoke-frames','60','--shadows','--physical-sky','--hi-z')
& $v @opts --record "$d/fly.json" --screenshot "$d/viewport.png"
& $v @opts --play "$d/fly.json" --screenshot "$d/replay.png"
```

也可以用 Python 3.10+ 一次性从源码生成四张大图、七通道检查图和一张开启 GPU 验证的街景。脚本会新建独立世界，比较间接绘制与 CPU 参考绘制的 11 个文件。显卡型号和驱动可能影响跨机像素值。

```powershell
python -B tools/render_gallery.py --out "$d/gallery-run"
```

## 建快照、拾取与回放

这里使用标准城市。两个世界各有 10,000 个实体，使用各自的构建目录。`views.json` 定义 32 m × 32 m 的俯视机位，检查像素 Q 在基线应命中 `city_A`，其 `position.x` 为 252，来自基础层。`queries.json` 按顺序查询区域重叠和浮空。

```powershell
& $v city generate --out "$d/city" --instances 10000
$w = "$d/city/world.vworld"
$b = "$d/build"
$s = "$d/snapshots"
& $v build --world $w --build-dir $b
$run = & $v run --build-dir $b --snapshot-root $s --views-file "$e/views.json" --tick 300 --adapter warp --json | ConvertFrom-Json
$shot = $run.snapshot
$ref = @('--snapshot-root',$s,'--snapshot',$shot.snapshot_id)
& $v pick @ref --view $shot.views[0].view_id --x 192 --y 256 --field position.x --json
& $v spatial-query @ref --queries-file "$e/queries.json" --json
& $v camera-capture @ref --views-file "$e/views.json" --adapter warp --json
```

追加采集生成新视图 ID。下面只释放本次示例的渲染状态，原有图像和拾取记录仍在。重放使用原来的构建目录、世界版本和匹配的 Worker，成功时会产生新快照。

```powershell
& $v camera-capture @ref --action release --json
$again = & $v camera-capture @ref --action replay --replay-build-dir $b --revision $shot.world_revision --adapter warp --json | ConvertFrom-Json
if ($again.snapshot.logic_hash -ne $shot.logic_hash -or $again.snapshot.snapshot_id -eq $shot.snapshot_id) { throw 'Replay mismatch' }
```

## 自检和性能

WARP 用于正确性检查。性能测试用 `--list-adapters` 输出的硬件 LUID，格式为高位和低位十六进制数，中间用冒号隔开。运行前以本机适配器的 LUID 替换示例值。

```powershell
& $v city verify-gpu --world $w --out "$d/warp" --adapter warp
$luid = '00000000:02b8c556'
foreach ($scenario in 'high','low') {
    foreach ($height in 1080,1440) {
        $width = if ($height -eq 1080) { 1920 } else { 2560 }
        foreach ($cache in 'cold','warm') {
            & $v city bench --world $w --adapter-luid $luid --no-debug-layer --scenario $scenario --cache $cache --width $width --height $height --frames 1001 --out "$d/$scenario-$height-$cache"
            if ($LASTEXITCODE) { throw "Benchmark failed for $scenario $height $cache" }
        }
    }
}
python -B tools/compare_quality.py --world $w --adapter-luid $luid --out "$d/quality"
```

基准单独统计准备、首帧、预热、采样与诊断阶段。cold 使用新进程，warm 在同进程先走一遍轨迹。两者都保留操作系统和驱动缓存。见[计时口径和通道编码](../../docs/rendering_and_snapshots.md)。
