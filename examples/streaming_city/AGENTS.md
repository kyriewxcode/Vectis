# Streaming City 的 Agent 复验流程

适用于本例的万实例编辑。先读[运行指南](README.md)与[实机基准报告](../../docs/V0.1验收.md)。用标准 `city generate --instances 10000` 生成自己的可编辑副本。默认轨迹、生成器、基础层和已有验收档案保持原状。

## 连接和输入

启动 `target/release/vectis-mcp.exe`，通过 stdio 的 JSON-RPC 2.0 依次发送 `initialize`、`notifications/initialized`、`tools/list`。每条 JSON 占一行，用 `tools/call` 调用工具。使用当前会话发现的 Schema。可用 `vectis tools` 查看等价定义。下例以仓库为工作目录，实际自动化可传入绝对路径。

```json
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"vectis_world_validate","arguments":{"world_file":"out/city-demo/city/world.vworld"}}}
```

1. 调用 `vectis_world_validate`，再以 `world_file` 和 `build_dir` 调用 `vectis_build`。保存构建报告和 `world_revision`。
2. 调用 `vectis_session_run`。传 `build_dir`、`snapshot_root`、本次 `world_revision`、`seed=42`、`target_tick=300`、`mode="replay"`、`adapter={"mode":"warp"}`，将 [views.json](views.json) 的数组原样放入 `views`。每次记录 `snapshot_id`、`view_id`、`logic_hash`、`sun_angle_deg`、RGB、整数 ID 与包围盒图。应有 64 个驻留区块。
3. 用 `vectis_pick` 的 `snapshot_root`、`snapshot_id`、`view_id`、`x`、`y` 和 `field_path` 查字段。Q 为 (192,256)，P 为 (320,256)。基线 Q 命中 `city_A`，X 为 252，P 为空。检查 `source_stale`，文件变化后重新读取来源。
4. 对同一快照，将 [queries.json](queries.json) 的数组作为 `vectis_spatial_query` 的 `queries`。检查 `complete` 和 `missing_chunks`。用 `vectis_ecs_inspect` 检查邻居 `city_B`，传 `entity_id`、`fields` 和可选 `compare_snapshot_id` 比较两个版本。追加视图只用 `vectis_camera_capture` 的 `action="capture"` 和 `views`，新视图沿用原快照时刻。

## 编辑、修复和复验

只在本次生成的 `layers/props_override.vlayer` 的 `schema_version 1` 后添加以下内容。

```kdl
lighting {
    sun_angle azimuth=65.0 elevation=42.0
}
override "city_A" {
    position x=260.0
}
```

- 复用构建目录，增量烘焙并创建新快照。确认区块 (0,0) 和 (1,0) 都更新，共享网格写入为 0。P 应命中原实体，Q 为空。分别拾取 `position.x`、`position.z`，确认 X 来自覆盖层，Z 仍来自基础层。
- 在区域查询中确认 A 与 B 的 AABB 沿 X 重叠 0.5 m。复杂网格的 `aabb_candidate` 只表示候选。缺块时要先补齐数据，再判断是否解决。
- 去掉本次新增的 `override "city_A"` 块，保留 `lighting`。再次增量构建，检查 Q 命中、P 为空、X 为 252、太阳仍为 65° / 42°，区域内无重叠候选。
- 用新构建目录和 `full_rebake=true` 做全量对照。两份快照 ID 应不同，修复版的世界版本、逻辑哈希和同机位三项文件内容应与全量结果一致。

## 自动化证据

[实时 MCP 测试](../../crates/vectis-mcp/tests/m5_city.rs) 接受 `VECTIS_CITY_WORLD` 和 `VECTIS_CITY_EVIDENCE`，分别指向可编辑世界文件与专用输出目录。省略时运行小样例。先构建工作区所有二进制，确保测试找到同一配置下的 Worker。

在仓库根目录执行 `python -B -u tools/verify_roadmap.py M5 --out out/m5-review --agent` 可做完整交互验收。按顺序等候 `layout`、`repair`、`verify` 的 `*-observation.json`，逐项读取真实证据后再将相应对象写入同目录的 `*-decision.json`。布局对象包含 `entity_id`、`axis`、`value`、`sun`，修复对象包含 `entity_id` 和 `action`，复核对象包含 `verdict` 和具体 `reason`。遇到不符时保留失败证据。省略 `--agent` 只会进行脚本回归。
