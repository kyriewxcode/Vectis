# Emerald Square 的 V0.5 Agent 光照追源与修复闭环（M28）

适用于 V0.5 千万级实景黄昏广场（Emerald Square Dusk）的端到端离线校验、增量构建、像素级局部光源追源（`vectis_pick` + `vectis_ecs_inspect`）、非破坏性光源覆写修复、**零几何/零贴图/零区块重写**断言与撤销复原。先读 [场景说明](README.md) 与 [V0.5 开发计划](../../artifacts/v05/V0.5开发计划.md)。

> **原则**：始终在 `out/` 下的独立可变工作副本中修改 `layers/m28_lamp_fault_override.vlayer`，保留仓库内 `examples/emerald_square/` 只读干净；增量复验必须复用同一 `build_dir` 与只读冻结历史快照目录。

## 1. 启动 MCP 服务与故障基线构建

启动 `target/release/vectis-mcp.exe`，按 JSON-RPC 2.0 顺序发送 `initialize` → `notifications/initialized` → `tools/list`。

1. 调用 `vectis_world_validate` 校验可编辑副本 `world_dusk_m28_fault.vworld`：确认 `valid == true`、`entity_count == 1030`、局部光源数 `148`。
2. 调用 `vectis_build`（`full_rebake=false`，指定持久化 `build_dir`），记录基线 `world_revision_1` 与 `logic_hash_1`。
3. 调用 `vectis_session_run`（`seed=42`, `target_tick=1`, `mode="replay"`, `views` 传入 [views_dusk.json](views_dusk.json) 中的 `dusk_lamppost_closeup`，开启 `local_shadows` 与 `hdri_path` 指向 `night_sky.hdr`），记录 `snapshot_id_1`、`view_id_1` 与 RGB PNG SHA-256。

## 2. 像素级光照追源（`vectis_pick` + `vectis_ecs_inspect`）

按 [queries.json](queries.json) 点选被异常绿光污染的步道像素与路灯本体：

| 探针键 | 机位 | 像素 `(x, y)` (`1920×1080`) | 命中实体 | 预期故障态关键证据 |
| --- | --- | --- | --- | --- |
| `m28_lamp_ground_pick` | `dusk_lamppost_closeup` | `(840, 950)` | `es_park_parkgrass_2_001` (`trampled_sand`) | `light_provenance.dominant_local_light_id == "es_lamp_plaza_01"`；首位贡献者 `shadow_factor > 0.5`（直视无遮挡 `1.0`）、`contribution_share > 0.90`；`intensity_provenance.layer == "m28_lamp_fault_override"`、`intensity == 2500.0`、`color == [0.10, 1.00, 0.15]` |
| `m28_lamppost_fixture_pick`（可选） | `dusk_lamppost_closeup` | `(1260, 880)` | `es_park_light_lamppost_5_024` (`Painted_Metal1`) | 直接命中 `Light_Lamppost_5` 物理灯杆，与 `es_lamp_plaza_01.fixture_entity` 一致 |

并调用 `vectis_ecs_inspect`（过滤 `light_id="es_lamp_plaza_01"`）核对光源完整状态与精确 `.vlayer` 源码行列号。

## 3. 覆写修复与零几何/零贴图/零区块重写增量烘焙

1. **移除故障覆写**：编辑副本中 `layers/m28_lamp_fault_override.vlayer`，删除 `override "es_lamp_plaza_01" { ... }` 块（仅保留 `schema_version 1`）。
2. **原目录增量烘焙**：调用 `vectis_world_validate` 与 `vectis_build`（`full_rebake=false`，复用同一 `build_dir`）。
   - **强制断言**：
     - `geometries_written == 0`
     - `shared_meshes_written == 0`
     - `materials_written == 0`
     - `textures_written == 0`
     - `updated_chunks == []`
     - `rust_rebuilt == false`
     - `world_revision_2 != world_revision_1` 且 `logic_hash_2 != logic_hash_1`
3. **同机位复拍 `snapshot_id_2`**：
   - 画面中刺眼绿光消失、恢复暖金广场街灯；
   - 同像素 `(840, 950)` 调用 `vectis_pick` 返回 `dominant_local_light_id == "es_lamp_plaza_01"`、`intensity_provenance.layer == "lights_dusk"`、`intensity == 420.0`、`color == [1.0, 0.72, 0.34]`、`shadow_factor > 0.5`；
   - 调用 `vectis_ecs_inspect` 传入 `compare_snapshot_id=snapshot_id_1` 确认光源差异精准聚焦在 `es_lamp_plaza_01` 的 `intensity` 与 `color` 字段；
   - 历史快照 `snapshot_id_1` 仍可读且继续返回 `2500.0`。

## 4. 撤销修复与逐字节确定性复原

1. **还原覆写层**：将 `layers/m28_lamp_fault_override.vlayer` 精确还原为初始故障内容。
2. **再次增量烘焙**：复用同一 `build_dir` 执行 `vectis_build`，再次满足零几何/零贴图/零区块重写，且 `world_revision_3 == world_revision_1`、`logic_hash_3 == logic_hash_1`。
3. **复拍 `snapshot_id_3` 并终检**：
   - `snapshot_id_3` 的 `dusk_lamppost_closeup` RGB PNG SHA-256 与基线 `snapshot_id_1` 逐字节一致；
   - 历史快照 `snapshot_id_2`（修复态）持续可读且仍返回 `420.0`。
