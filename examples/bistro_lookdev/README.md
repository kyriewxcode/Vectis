# Bistro LookDev · V0.4 真实街区与材质参考物场景

[Agent 复验流程](AGENTS.md) · [Bistro 资产清单](../../artifacts/bistro/README.md) · [LookDev 参考物规格](../../artifacts/v04/assets/street_props/README.md) · [相机与布景真值](../../artifacts/bistro/cameras_and_staging.json)

> **场景署名与许可**：主街区几何与 625 张 PBR 贴图来自 Amazon Lumberyard Bistro v5.2（NVIDIA ORCA / `qian-o/GLTF-Assets`，**CC-BY 4.0**）；街角 4 件标定参考物位于 `artifacts/v04/assets/street_props/`。全部输入离线可重建，由 [`tools/gen_v04_bistro_world.py`](../../tools/gen_v04_bistro_world.py) 确定性生成并逐三角形校验。

## 1. 尺度校正与街角布景真值（Y-up，单位：米）

上游 `BistroExterior_no_blend.gltf` 根节点带有 `scale = [0.016, 0.016, 0.016]`（相较 ORCA 官方厘米转米尺度 `0.01` 以及 `BistroInterior` 放大了精确的 `1.6x`）。因此在 [layers/base_bistro.vlayer](layers/base_bistro.vlayer) 中对 `bistro_exterior` 施加精确二进制浮点缩放 `half_extents = (0.625, 0.625, 0.625)`（`0.01 / 0.016 = 5/8`），并显式设置中性染色 `color r=1.0 g=1.0 b=1.0`：

- **尺度复核**：校正后 `Paris_Building_01` 包围盒最小角 `X = -2.0622 m, Y = 0.2268 m` 与 `BistroInterior` 实测 `X = -2.0622 m, Y = 0.2268 m` 完全一致（误差 `< 0.1 mm`）；露天咖啡桌高 `0.8434 m`、咖啡椅高 `1.0259 m`、Vespa 踏板车高 `1.2874 m`、正门高 `2.5342 m`、路灯高 `4.5858 m`。
- **世界包围盒**：`min = [-39.0364, -4.7262, -54.9606] m`，`max = [69.5637, 27.2077, 60.3009] m`，尺寸 `108.6 × 31.934 × 115.262 m`。
- **鹅卵石广场地面高程**：Bistro 街角西侧开阔广场（`Pavement_Cobblestone_Small_BLENDSHADER`）经精确射线-三角形求交验证，地面绝对平齐于 **`y = 0.231617 m`**（全部 4 件参考物 20 个底面采样点贴地误差 `<= 0.0002 mm`）。
- **主日照角**：`sun_angle azimuth=222.0 elevation=58.0`（次日照复验 `azimuth=232.0 elevation=48.0`），经全场景 2.83M 三角形射线校验，4 件参考物及 Bistro 正立面均处于直接日照下无建筑遮挡。

| 实体 ID | 资产路径（相对本目录） | 世界坐标 (`m`) | 偏航角 (`deg`) | 角色 |
| --- | --- | --- | --- | --- |
| `bistro_exterior` | `../../artifacts/bistro/gltf/BistroExterior_no_blend.gltf` | `(0.0, 0.0, 0.0)` (`scale=0.625`) | `0.0` | Amazon Lumberyard Bistro 外景主街区（2,829,226 三角形，OPAQUE+MASK） |
| `prop_gray_sphere` | `../../artifacts/v04/assets/street_props/prop_gray_sphere.gltf` | `(-10.535, 0.231617, -4.784)` | `-93.5` | 18% 漫反射中性灰球（D=0.60 m，H=0.70 m） |
| `prop_metal_sphere` | `../../artifacts/v04/assets/street_props/prop_metal_sphere.gltf` | `(-10.762, 0.231617, -3.965)` | `-99.5` | 镀铬镜面金属球（roughness=0.05，metallic=1.0） |
| `prop_roughness_ladder` | `../../artifacts/v04/assets/street_props/prop_roughness_ladder.gltf` | `(-10.751, 0.231617, -2.509)` | `-107.5` | 6 档金属/非金属双排粗糙度阶梯（0.05..1.00） |
| `prop_m23_matte_panel` | `../../artifacts/v04/assets/street_props/prop_m23_matte_panel.gltf` | `(-11.31, 0.231617, -1.056)` | `-105.5` | M23 哑光参考板（含镜像 UV 接缝与 G=20/217 粗糙度故障开关） |

## 2. 固定机位与下降轨迹

固定机位定义在 [views.json](views.json)（标准 `Vec<CaptureViewRequest>` 格式，`1920×1080`），下降轨迹定义在 [descent_track.json](descent_track.json)（8 个无碰撞路点，最小净空 `1.558 m`）：

| 机位 | 相机位置 `eye` (`m`) | 目标 `target` (`m`) | `fov_y` | 用途 |
| --- | --- | --- | --- | --- |
| `bistro_overview` | `[-18.2, 31.5, -10.4]` | `[-1.2, 3.0, -0.5]` | `48.0°` | 街区高空俯视（屋顶、拱门、弯街与广场参考物） |
| `bistro_eaves_facade` | `[-12.5, 9.8, -4.0]` | `[-0.8, 7.2, -0.4]` | `45.0°` | 屋檐与上层立面斜视（屋瓦、老虎窗、铁艺阳台、爬墙虎、砖墙与接缝） |
| `bistro_street_corner` | `[-16.45, 1.95, -4.45]` | `[-1.2, 2.55, -0.35]` | `50.0°` | 低空人眼街角（Bistro 招牌、雨棚、灯笼/串灯、铁艺/植被镂空与 4 件参考物） |
| `bistro_lookdev_closeup` | `[-15.379, 1.082, -4.156]` | `[-10.863, 0.852, -2.852]` | `42.0°` | 参考物近景特写（曝光 0.5x/1x/2x、双日照、纯贴图日照不变性、M23 像素追因） |

## 3. 离线验证、烘焙与复拍命令

在仓库根目录执行（PowerShell）：

```powershell
# 1. 离线校验场景与确定性重生成（零网络请求）
python -W error -B tools/gen_v04_bistro_world.py --verify
$v = './target/release/vectis.exe'
$w = 'examples/bistro_lookdev/world.vworld'
$b = 'out/bistro-demo/build'
$s = 'out/bistro-demo/snapshots'

# 2. 验证世界并离线烘焙（生成二进制 VGEO/VMSH/VMS2 缓存）
& $v validate --world $w --json
& $v build --world $w --build-dir $b --json

# 3. 拍摄全部 4 个固定机位（使用硬件 LUID，替换为你本机 --list-adapters 的 LUID）
$luid = '00000000:02b8c396'
& $v --adapter-luid $luid run --build-dir $b --snapshot-root $s `
    --views-file examples/bistro_lookdev/views.json --tick 1 --json

# 4. 单机位高质量离屏拍照（PBR / 纯贴图模式 / 曝光 0.5x,1x,2x / 双日照 / FXAA）
& $v --adapter-luid $luid city capture --world $w --out out/bistro-demo/corner-pbr `
    --width 1920 --height 1080 --eye -16.45,1.95,-4.45 `
    --target -1.2,2.55,-0.35 --fov 50.0 `
    --sun 222.0,58.0 --exposure 1.0 --shadows --physical-sky --gpu-budget 4294967296

# 5. M23 故障世界验证与 1080p/1440p 性能轨迹采样见 AGENTS.md 与 tools/verify_v04.py
& $v validate --world examples/bistro_lookdev/world_m23_fault.vworld --json
```

## 4. 目录清单

- [world.vworld](world.vworld) — 干净基线世界（`prop_m23_matte_panel` 为正常哑光 `G=217`）
- [world_m23_fault.vworld](world_m23_fault.vworld) — M23 故障预设世界（叠加 `m23_fault_override.vlayer`）
- [layers/base_bistro.vlayer](layers/base_bistro.vlayer) — Bistro 外景 + 4 件 LookDev 参考物基础层
- [layers/m23_fault_override.vlayer](layers/m23_fault_override.vlayer) — 仅覆盖 `prop_m23_matte_panel` 资产指向 `G=20` 故障变体
- [views.json](views.json) — 4 个标准 `CaptureViewRequest` 透视机位
- [descent_track.json](descent_track.json) — 8 路点高空到街角平滑下降轨迹
- [queries.json](queries.json) — Bistro 立面/招牌及 M23 参考板精确像素探针与空间查询
