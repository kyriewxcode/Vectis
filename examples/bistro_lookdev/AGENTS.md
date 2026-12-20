# Bistro LookDev 的 V0.4 Agent 复验流程（M22 / M23）

适用于 V0.4 真实街区（Amazon Lumberyard Bistro）与街角 LookDev 参考物的端到端离线重建、固定机位复拍、像素级材质追因、粗糙度通道故障修复、增量烘焙复用验证及撤销复原。先读 [运行指南](README.md) 与 [V0.4 开发计划](../../artifacts/v04/V0.4开发计划.md)。

> **原则**：始终在 `out/` 下的可编辑副本中修改覆盖层（或保留原始 `examples/bistro_lookdev/` 干净不动）；旧快照目录与构建缓存保持只读/增量复用以验证零几何重写。

## 1. 启动 MCP 服务与发现 Schema

启动 `target/release/vectis-mcp.exe`，通过 stdio 发送一行一条 JSON-RPC 2.0：`initialize` → `notifications/initialized` → `tools/list`。以会话实际返回的 Schema 为准（亦可用 `vectis tools` 查看）。

```json
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"vectis_world_validate","arguments":{"world_file":"examples/bistro_lookdev/world_m23_fault.vworld"}}}
```

## 2. 故障基线：校验、烘焙与双机位冻结快照

以 `world_m23_fault.vworld`（或其 `out/` 下的可编辑副本，注意将 `.vlayer` 内相对资产路径正确指向仓库 `artifacts/`）为输入：

1. 调用 `vectis_world_validate`，确认 `valid == true`、`entity_count == 5`。
2. 调用 `vectis_build`（`full_rebake=false`，指定持久化 `build_dir`）。记录 `world_revision` 及首次烘焙的 `geometries_written`、`materials_written`、`textures_written`。
3. 调用 `vectis_session_run`（`seed=42`, `target_tick=1`, `mode="replay"`, `rendering={"shadows":true,"physical_sky":true}`，`views` 传入 [views.json](views.json) 中的 `bistro_street_corner` 与 `bistro_lookdev_closeup`）。记录基线 `snapshot_id_1`、两个 `view_id` 及 `bistro_lookdev_closeup` 的 RGB 图像 SHA-256。

## 3. 像素级材质与来源追因（`vectis_pick`）

对冻结快照 `snapshot_id_1` 按 [queries.json](queries.json) 精确像素坐标分别点选**真实 Bistro 建筑像素**与**故障 LookDev 参考板像素**：

| 探针键 | 机位 | 像素 `(x, y)` (`1920×1080`) | 预期命中实体 | 预期关键证据 |
| --- | --- | --- | --- | --- |
| `bistro_facade_pick` | `bistro_street_corner` | `(520, 260)` | `bistro_exterior` | 命中 `MASTER_Concrete` 砖石/灰泥立面；`material_provenance` 给出 `submesh_index`、`material_hash`、`uv0`、`Textures/MASTER_Concrete_BaseColor.png` + `_Normal.png` + `_Specular.png` 与采样 RGBA8 纹素 |
| `bistro_sign_pick`（可选） | `bistro_street_corner` | `(910, 460)` | `bistro_exterior` | 命中 `Bistro_Sign_Main` 招牌横幅（`Textures/Bistro_Sign_Main_*.png`） |
| `m23_panel_pick` | `bistro_lookdev_closeup` | `(1457, 561)` | `prop_m23_matte_panel` | `provenance.layer == "m23_fault_override"`（`field_path="asset"`）；`material_provenance` 指向 `prop_m23_panel_orm_faulty_linear.png`，`G`（roughness）纹素为 **`20`**（`0.0784`，异常高亮反光），`R=255`、`B=0` |
| `m23_panel_pick_mirrored`（可选） | `bistro_lookdev_closeup` | `(1564, 561)` | `prop_m23_matte_panel` | 镜像右半区（`w = -1.0`），同样命中 `G = 20` 故障纹素 |

检查要点：
- `pick_bistro.hit == true`，`material_provenance.material_hash` 与 `textures` 非空，且 `entity_id == "bistro_exterior"`。
- `pick_faulty.hit == true`，`entity_id == "prop_m23_matte_panel"`，KDL 来源定位到 `layers/m23_fault_override.vlayer` 的 `asset` 覆盖行，纹理槽位明确报告 `metallic_roughness` 通道角色（`G = roughness`）读数为 `20`。

## 4. 修正粗糙度故障、增量烘焙与原位复验

1. **编辑修复**：移除 `layers/m23_fault_override.vlayer` 中的 `override "prop_m23_matte_panel" { ... }` 块（仅保留 `schema_version 1`）。
2. **复用同一 `build_dir` 增量烘焙**：调用 `vectis_world_validate` 与 `vectis_build`（`full_rebake=false`）。
   - **硬断言**：`incremental == true`，且 **`geometries_written == 0`、`shared_meshes_written == 0`**（因为 `prop_m23_matte_panel.gltf` 与故障变体共享位一致的 `prop_m23_matte_panel.bin`，2.83M 三角形的 Bistro 与全部参考物几何均完全复用零重写！）。
3. **同机位复拍**：调用 `vectis_session_run` 仅重拍 `bistro_lookdev_closeup`，得到 `snapshot_id_2`。
4. **复验像素与视觉变化**：
   - 在 `snapshot_id_2` 同一像素 `(1457, 561)` 调用 `vectis_pick`：`provenance.layer` 恢复为 `"base_bistro"`，`source_uri` 变为 `prop_m23_panel_orm_linear.png`，采样 `metallic_roughness` 通道 **`G == 217`**（`0.8510`，恢复哑光），`R == 255`、`B == 0` 不变。
   - `snapshot_id_2` 的 `bistro_lookdev_closeup` RGB 图像与 `snapshot_id_1` 在面板区域存在可见高光衰减差异。

## 5. 撤销修复与历史快照不可变性验证

1. **撤销**：将 `layers/m23_fault_override.vlayer` 精确还原为初始故障内容。
2. **增量烘焙与复拍**：复用同一 `build_dir` 再次 `vectis_build`（仍满足 **`geometries_written == 0`、`shared_meshes_written == 0`**），得到 `world_revision_3 == world_revision_1`；再运行 `vectis_session_run` 生成 `snapshot_id_3`。
3. **三项终检**：
   - `snapshot_id_3` 在 `(1457, 561)` 拾取恢复为 `G == 20` 与 `prop_m23_panel_orm_faulty_linear.png`，且 `bistro_lookdev_closeup` RGB 与 `snapshot_id_1` 一致。
   - **历史快照仍可查询**：对旧快照 `snapshot_id_1`（故障态）和 `snapshot_id_2`（修复态）再次调用 `vectis_pick`，依然精确返回各自冻结时的 `G=20` 与 `G=217` 读数，绝不被后续编辑污染。

## 6. M22 纯贴图日照不变性与 M23 性能基准

- **纯贴图日照不变性（M22）**：在 `bistro_street_corner` 下以 `shading_mode="pure_texture"` 分别使用日照 `222.0,58.0` 与 `232.0,48.0` 拍摄，两帧像素差必须严格为 **`0.0`**。
- **LookDev 曝光与重打光（M22）**：在 `bistro_lookdev_closeup` 下分别以曝光 `0.5` / `1.0` / `2.0`、双日照（`222.0,58.0` 与 `232.0,48.0`）及 FXAA 开关对比拍摄。
- **Bistro 下降轨迹性能（M23）**：沿 [descent_track.json](descent_track.json)（从 `bistro_overview` 下降至 `bistro_street_corner`）分别测量 `1920×1080` 与 `2560×1440` 的冷/暖轨迹（关闭 Debug Layer 与同步读回）。完整自动化门禁见 [`tools/verify_v04.py`](../../tools/verify_v04.py)。
