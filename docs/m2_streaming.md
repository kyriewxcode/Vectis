# M2 城市流式加载与回放

## 在 Windows 上复现

在工程根目录运行下列命令。生成和报告目录需要为空或尚未创建。两次烘焙使用同一个缓存目录。

```powershell
cargo build --locked --release --workspace --bins
$cli = ".\target\release\vectis.exe"
& $cli city generate --out out\city --instances 1024
& $cli city stream --world out\city\world.vworld --build-dir out\cache --out out\before --ticks 1000
& $cli run --build-dir out\cache --snapshot-root out\snapshots --no-capture --stream-config out\before\stream-config.json --replay-log out\before\bench-log.json
```

查看 `out/city/report.json` 的 `texture` 字段，在生成的城市目录中换掉对应 PNG 的像素。用以下命令再跑一次。

```powershell
& $cli city stream --world out\city\world.vworld --build-dir out\cache --out out\after --ticks 1000
```

第二次的 `revision` 和 `texture_hashes` 应改变，`mesh_hashes` 应保持一致，`mesh_writes` 应为零。若要在切换版本后再回放第一次的日志，请把第一次报告内的 `revision` 传给 `run --revision`。

## 如何读报告

| 文件 | 记录 |
| --- | --- |
| `report.json` | 世界版本、实体和区块总数、几何与纹理哈希、几何写入数、CPU 预算、四轮峰值和排空后用量、两轮实际完成顺序。全部校验成功后才发布。 |
| `hashes.jsonl` | 每步一行。计划回放比较 `first` 与 `second`，按实录回放比较 `bench` 与 `replay`。压测允许比计划晚提交。 |
| `events.jsonl` | 压测中主线程按步收到的读盘、就绪、提交、驱逐和释放事件。纹理读盘量包含元数据与像素文件，释放量按解码像素计算。 |
| `bench-log.json` | 版本、种子、预算和每步相机位置、请求、取消预取、驱逐、提交及逻辑哈希。 |
| `stream-config.json` | 可直接交给 Worker 的完整相机轨迹和回放配置。 |
| `failure-events.jsonl` | 某轮模拟失败时已收到的事件和失败位置。 |

`city stream` 按低空轨迹走两轮对角往返。视距为 1 个区块，边界裁剪，最多 9 块。轨迹只经过城市的一部分。可传 `--cpu-budget` 调整默认的 524288 字节上限。预算极低或步数太少可能无法观察到真实的驱逐回载，命令会报告失败。

## 任意世界的 Worker 配置

先用新版 `vectis build` 烘焙。静态 `run` 仍接受 `--load-chunks`、`--tick` 和 `--seed`。传入 `--stream-config` 时，以下 JSON 决定这些信息。轨迹每个元素是世界坐标米数，顺序为 X、Y、Z，一个元素对应一个 60 Hz 模拟步。

```json
{
  "mode": "bench",
  "seed": 42,
  "radius": 1,
  "max_chunks": 4,
  "cpu_budget": 524288,
  "gpu_budget": 0,
  "timeout_ms": 10000,
  "track": [[128, 24, 128], [136, 24, 128], [260, 24, 128], [268, 24, 128]]
}
```

压测只提交在步边界就绪的既有请求，第一步允许空集。会话将 `stream-log.json` 和 `stream-events.json` 与快照一起发布。将配置的 `mode` 改为 `replay`，加 `--replay-log <stream-log.json>` 可复现提交时序。省略日志会按工作集计划提交。版本、输入、预算、步序、驻留变化或哈希不匹配会中止，超时包含步号和区块。逻辑哈希覆盖输入、随机状态、有效全局配置、实际可见区块、去重实体、几何与子网格材质绑定。完成顺序、计时和运行编号不参与计算。

## 预算和验证范围

- `streaming.json` 在烘焙时记录每块的实例负载、所需资产和跨块边界。读取前预留完整块，解码完成后核对实际负载。几何、材质和纹理按种类及内容哈希去重。CPU 统计包括在途预留、已就绪与可见负载、仍被上传持有的源数据，排除分配器、临时解析缓冲、索引和日志开销。
- 调度先按相机的向下取整块坐标和距离选块，同距按优先级、坐标排序。每个跨区实体在逻辑集合只出现一次。相邻块继续持有同一资产时，驱逐主块仍能使用它。
- 计划回放用单个后台线程和两套发单顺序控制真实完成顺序。压测使用三个后台线程。60 Hz 指固定模拟步长，命令不测 GPU 帧时。上传和回收接口接受渲染器提供的字节数和单调完成信号。M2 无图形流式验收只检验 CPU 负载。当前 Worker 出图仍使用 M1 盒体诊断通道。
- 新快照在 JSON 顶层保存 `spatial_dependencies`。已冻结的依赖数据支持移走构建缓存后查询。旧版全驻留快照可直接查询，旧版部分驻留快照由监管器按原版本恢复，无法恢复时返回错误。
- `run_spatial_query` 和新版快照的 BVH 查询以世界距离处理射线，覆盖闭区间两端。为保持原有底层 API 的约定，直接从没有依赖信息的旧记录构建 `ExactBoxSpatialIndex` 时仍沿用旧的射线覆盖规则。
