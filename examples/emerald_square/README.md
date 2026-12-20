# Emerald Square · V0.5 千万级实景昼夜与多局部光源演示场景

[Agent 光照追源流程](AGENTS.md) · [资产与校验说明](../../artifacts/emerald_square/README.md) · [物理灯具真值](../../artifacts/emerald_square/light_fixtures.json) · [相机与轨迹真值](../../artifacts/emerald_square/cameras_and_staging.json)

> **场景署名与许可**：NVIDIA ORCA Emerald Square v4.1（Nicholas Hull / Kate Anderson / Nir Benty，植被来自 SpeedTree，HDRI 来自 HDRI Haven，**CC BY-NC-SA 3.0 非商业许可**）。全部 `.vworld` / `.vlayer` / 机位 / 漫游轨迹 / 探针均由 [`tools/gen_v05_emerald_world.py`](../../tools/gen_v05_emerald_world.py) 离线确定性生成并几何复验。

## 1. 引擎原生 `#mesh=<idx>` 实例化与世界尺度

Emerald Square 原始 glTF 场景图包含 `5`（Day）/ `6`（Dusk）个顶层街区根节点（均带 `scale = [0.01, 0.01, 0.01]` 厘米转米缩放）与 `1,030` 个纯 TRS 叶子网格实例（共享 `159` 个唯一网格、`2,695,054` 唯一三角形 → **`10,046,405` 实例三角形**，零负缩放、零 `matrix` 节点）：

- **实体实例化**：[layers/base_day.vlayer](layers/base_day.vlayer)（`1030` 实体）与 [layers/base_dusk.vlayer](layers/base_dusk.vlayer)（`1030` 实体）通过 `EmeraldSquare_{Day,Dusk}.gltf#mesh=<idx>` 引用 159 个唯一网格，父节点 `0.01` 缩放已预合成进每个实体的 `position` 与 `half_extents`，旋转采用规范化单位四元数 `rotation qx=... qy=... qz=... qw=...`，统一中性染色 `color r=1.0 g=1.0 b=1.0`。
- **世界包围盒精度复核**：
  - Day 实测包围盒误差：**`0.0006 mm`**（`< 1 mm` 门槛，`[-115.118, -4.928, -115.109]` .. `[115.018, 108.251, 115.059]`）。
  - Dusk 实测包围盒误差：**`0.0006 mm`**（`< 1 mm` 门槛）。
- **显存与预算基线**：336/339 张 RGBA8 贴图含完整 Mip 占约 `6.19 GiB` 显存（CPU 侧解压缩贴图+几何工作集约 `4.48 GiB`），运行与烘焙验证请传递 `--gpu-budget 10737418240 --cpu-budget 8589934592`（`10 GiB` GPU / `8 GiB` CPU）。

## 2. 分层 KDL 局部光源布设（M25 / M26 / M28）

[layers/lights_dusk.vlayer](layers/lights_dusk.vlayer) 从 `artifacts/emerald_square/light_fixtures.json` 精确布设 **`148`** 盏物理局部光源（已过滤重复灯管 `ToyHotel/Light_Tube36`；`79` 盏点光源 + `69` 盏聚光灯）：

| 光源组 | ID 前缀 | 数量 | 类型 | 投射阴影 | 说明 |
| --- | --- | ---: | --- | ---: | --- |
| 公园路灯 | `es_lamp_plaza_01..24` | 24 | `point` | 8（内环） | 暖金路灯；`es_lamp_plaza_01`（`Light_Lamppost_5`，`420 cd`、`18 m`）为 M28 主灯 |
| 建筑壁灯 | `es_sconce_01..15` | 15 | `point` | 0 | ToyHotel（12）与 KwowCoffee（3）沿街暖色壁灯 |
| 街道悬臂路灯 | `es_streetlamp_01..32` | 32 | `spot` | 8（南北峡谷） | 向下聚光灯（`42°/68°`、`900 cd`、`22 m`） |
| 路口信号路灯 | `es_signal_lamp_01..16` | 16 | `spot` | 4（中心路口） | 向下聚光灯（`42°/68°`、`900 cd`、`22 m`） |
| 建筑与公园射灯 | `es_bspot_01..10` | 10 | `spot` | 0 | 公园四角景观射灯 + Sheleg 46.6 m 退台仰射灯 |
| 古树仰照灯 | `es_uplight_01..04` | 4 | `spot` | 4（全投影） | 环绕中心 `White_Oak_13` 的 4 盏对称向心仰照灯 |
| 地面洗墙射灯 | `es_gspot_01..07` | 7 | `spot` | 0 | KwowCoffee / Sheleg / ToyHotel 街角洗墙射灯 |
| 建筑长廊与塔冠灯管 | `es_tube_01..40` | 40 | `point` | 0 | 32 盏核心街区灯管（含 Sheleg 83 m 塔冠 4 盏）+ 8 盏去重 EndCap 轴线端景灯管 |

> **阴影槽配比**：共 `16` 盏投射阴影聚光灯（恰好装满 M26 非 DXR `4×4` 16 槽 Spot 阴影图集）与 `8` 盏投射阴影内环公园点光源（DXR 1.1 全支持，非 DXR 自动上报点光源降级信息）。同脚本还为 Bistro 街角额外生成 `examples/bistro_lookdev/world_dusk_lights.vworld` 与 `lights_bistro.vlayer`（`34` 盏实景街灯/灯笼，零改动 V0.4 `world.vworld`）。

## 3. 固定机位、漫游轨迹与 M28 故障探针

- 固定机位：[views_day.json](views_day.json) 与 [views_dusk.json](views_dusk.json)（6 个 `1920×1080` 无遮挡机位，`near = 0.1 m`、`far = 1000.0 m`：`overview`、`central_plaza`、`street_canyon`、`dusk_lamppost_closeup`、`park_foliage_architecture`、`sheleg_tower_dusk`）。
- 漫游轨迹：[flythrough_track.json](flythrough_track.json)（25 路点平滑轨迹，兼容 `vectis city bench --track`，24 号终点已微调至 `[13.5, 1.25, 8.5]` 以避开 `Building_Toy_31` 入口挑檐，净空 `1.075 m`）。
- M28 故障探针（[queries.json](queries.json)）：机位 `dusk_lamppost_closeup` 像素 **`(840, 950)`** 命中开阔砂地步道 `trampled_sand`（`[-36.548504, 0.0, 49.237815]`，距 `Grass_HighPoly_24` 净空 `1.209 m`），与 `es_lamp_plaza_01`（画面位置 `[1228.26, 434.58]`）直视无遮挡（`shadow_factor = 1.0`），正常态贡献占比 **`75.7%`**，故障态（`intensity = 2500.0`、刺眼绿 `color=(0.10, 1.00, 0.15)`）贡献占比 **`94.9%`**。

## 4. 离线校验、启动与复拍命令

```powershell
# 1. 零漂移复验场景生成、世界 AABB (< 1 mm) 与 M28 光照探针
python -W error -B tools/gen_v05_emerald_world.py --verify

# 2. 离线数学与夹具自检
python -W error -B tools/verify_v05.py --self-test

# 3. 交互式视口预览（支持 day / dusk 与 --smoke）
examples\emerald_square\view_v05.cmd day
examples\emerald_square\view_v05.cmd dusk
examples\emerald_square\view_v05.cmd dusk --smoke

# 4. 离线校验与构建（需 Wave 2A Rust 侧 #mesh=<idx> 与 KDL light 就绪后执行）
$v = './target/release/vectis.exe'
& $v validate --world examples/emerald_square/world_day.vworld --json
& $v validate --world examples/emerald_square/world_dusk.vworld --json
& $v build --world examples/emerald_square/world_dusk.vworld --build-dir out/emerald-dusk/build --json
```

## 5. 目录清单

- [world_day.vworld](world_day.vworld) — 日景主世界（`symmetrical_garden_4k.hdr` + FBX 太阳角）
- [world_dusk.vworld](world_dusk.vworld) — 黄昏主世界（`night_sky.hdr` + 148 盏局部光源）
- [world_dusk_m28_fault.vworld](world_dusk_m28_fault.vworld) — M28 故障预设世界（叠加 `m28_lamp_fault_override.vlayer`）
- [layers/base_day.vlayer](layers/base_day.vlayer) / [layers/base_dusk.vlayer](layers/base_dusk.vlayer) — 1,030 实例化实体基础层
- [layers/lights_dusk.vlayer](layers/lights_dusk.vlayer) — 148 盏物理局部光源层
- [layers/m28_lamp_fault_override.vlayer](layers/m28_lamp_fault_override.vlayer) — M28 `es_lamp_plaza_01` 偏绿过曝故障覆写层
- [views_day.json](views_day.json) / [views_dusk.json](views_dusk.json) — 6 机位标准 `CaptureViewRequest`
- [flythrough_track.json](flythrough_track.json) — 25 路点性能漫游轨迹
- [queries.json](queries.json) — M28 光照追源像素探针与空间查询
- [view_v05.cmd](view_v05.cmd) — 一键 Day/Dusk 交互视口启动脚本
