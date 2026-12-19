# DX12 渲染与快照接口

[运行示例](../examples/streaming_city/README.md) · [Agent 复验](../examples/streaming_city/AGENTS.md) · [V0.1 实测](V0.1验收.md)

## 从场景到屏幕

区块在 XZ 平面分区，边界按左闭右开处理，Y 向上，单位为米。世界和区块原点使用 f64，在相机附近做差后转换为 f32。视图使用 Reversed-Z，深度清到 0。坐标约定和投影见 [camera.rs](../crates/vectis-math/src/camera.rs)。

GPU Scene 将可共享的几何、纹理、材质和区块实例分别驻留。实例 ID 与短编号分开，短编号只在对应映射表内有效。Rust 的 [scene.rs](../crates/vectis-render/src/scene.rs) 和 [city.hlsl](../shaders/city.hlsl) 共享以下布局。数值是字节偏移，未列出的字段和完整类型以源码为准。

| 数据 | 步长 | 关键偏移 |
| --- | ---: | --- |
| Vertex | 36 | 位置 0，法线 12，UV 24，primitive 32 |
| Material | 32 | 因子 0，金属度 16，粗糙度 20，纹理 24，采样器 28 |
| Instance | 112 | 区块 12，短编号 28，中心 32，半长 48，颜色 64，两级绘制参数 80 |
| Command | 28 | 槽位 0，LOD 4，D3D12 索引绘制参数 8，顶点基址 20 |
| ViewData | 256 | 矩阵 0，六个平面 64，LOD 160，太阳 176，计数 192。结构体按 16 字节对齐 |

Compute 根据当前视锥与投影尺寸输出紧凑的 `ExecuteIndirect` 命令，`--reference` 由 CPU 生成可见集，随后在同一设备上绘制。渲染图跟踪资源状态和 UAV 依赖。释放逻辑引用后，槽位、描述符及上传内存等到相应 Fence 完成才能复用。

可选的 `--hi-z` 用上一帧深度预测遮挡候选。先绘制当帧的确定可见部分并生成六级最小深度金字塔，再以当帧深度复测候选。对投影有疑问的实例保留绘制。`--shadows` 使用 3072 × 3072 的四级联深度图集，`--physical-sky` 使用 192 × 96 单次散射查找表和大气透视。这三个选项相互独立，默认均关闭。

## 七个通道

`city capture --channels all` 写出 `channels.json`，也能用逗号分隔通道名。左上角为 (0,0)，x 向右、y 向下。GPU 行填充已去除。原始文件为紧排行主序、小端数值，像素索引为 `y * width + x`。只读所请求的诊断数据。

| 通道 | 产物 | 读取规则 |
| --- | --- | --- |
| rgb | rgb.png | GGX 光照，经曝光与 ACES 拟合曲线后转 sRGB，可含天空和程序化地面 |
| entity_id | entity_id.u32 | 每像素 4 字节无符号短编号，0 为未命中，映射见 draws.json 或视图元数据 |
| albedo | albedo.f32x4、albedo.png | 光照前线性 RGBA，A 表示覆盖，未覆盖为 0，预览转 sRGB |
| normal | normal.f32x4、normal.png | 世界空间单位向量 XYZ，A 表示覆盖，未覆盖为 0，预览为 0.5 × N + 0.5 |
| depth | depth_m.f32、depth.png | 沿相机前向的距离，单位米。无效或未覆盖写 0。预览采用对数映射，近亮远暗 |
| wireframe_bounds | wireframe_bounds.png | 青色区块，黄色实体 AABB，紫色 BVH 节点 |
| overdraw_lod | fragments.u32、overdraw_lod.png | 默认统计深度测试前的双面片元，排除背景与 UI。图例为 0、1、2、3、4–6、7+。`--lod-colors` 改看实际 LOD，橙色近、蓝色远 |

实体 ID 用整数精确比较。`city verify-gpu` 对照两机位的可见 ID、LOD、像素拾取、RGB 和 Fence 回收。已知距离的深度测试误差要求小于 0.001 m。基准固定视角另行诊断，比较 ID 和 RGB，允许 RGB 每通道至多 1 个 8 位色阶。跨驱动复验时保留实际偏差。

## V0.2 渲染选择和天气

`--mesh-shaders`、`--virtual-geometry`、`--dxr`、`--clouds` 默认关闭。`city capture`、`city view`、`city bench` 和 `run` 使用同一组选项。虚拟几何自动请求 Mesh Shaders。设备探测、缺少页面的旧版本、参考绘制与诊断通道都会影响有效路径。查看报告的 `path` 或快照的 `views[].render_path`，其中 `fallback` 列出回退原因。

MCP 的 `vectis_session_run` 与 CLI 的 `vectis tool vectis_session_run` 接受下列可选字段。省略时保持默认光栅绘制。

```json
{
  "rendering": {
    "mesh_shaders": true, "virtual_geometry": true, "mesh_budget": 16777216,
    "dxr": true, "shadows": true, "physical_sky": true, "hi_z": true
  },
  "weather": {
    "enabled": true, "coverage": 0.25, "time_seconds": 12, "seed": 42,
    "transition": { "target": 0.75, "ticks": 600 }
  }
}
```

云层在 1,050–2,450 米之间。噪声场按世界 X、Z 方向每秒 12、4 米平移，在水平面每 32,768 米重复。相机位置先用 f64 取周期余量，跨区后继续从同一云场取样。沿观察射线积分散射和透射，再用太阳方向的光学厚度估算云影。关闭环境或将覆盖率设为零时不叠加云层。当前天气包括云量变化、云层移动及云影，未模拟降雨和积水。

RenderGraph 的 `cloud_lattice` 在每帧开始时计算 16³ 和 32³ 两个周期噪声网格，缓存与直接计算相同的随机数，在采样点做 FP32 插值。更高频的四层细节仍按需计算。透视相机位于云底以上时，`cloud_integrate` 按原生像素向下积分。它把线性光照写成散射项 S 加背景系数 A 乘以入射颜色，S 和 A 存入 RGBA16F。建筑和背景只在视线完整穿过云层时共享该像素的积分。射线被前景截断、向上看或使用正交投影时，按实际距离直接积分。每帧都使用当前机位与天气，未使用前帧图像、插帧或分辨率缩放。

开启云层的 RGB 视图增加一张 32 × 1280 的 RGBA32F 纹理和一张与视图等大的 RGBA16F 纹理。按像素有效载荷合计，1080p 约 16.45 MiB，1440p 约 28.75 MiB。这些附件与其他帧附件一样，独立于流式场景和几何页预算。可在逐帧 `passes` 中复核两项 GPU 时间。

`coverage` 与 `transition.target` 范围为 0 至 1。上例在 600 步内做平滑插值，采集第 300 步时云量为 0.5，天气时间为 17 秒。原始请求保留在重放输入中，快照冻结已采样的值，追加机位不再推进时间。单帧命令用 `--weather-tick 300` 复现该步。修改 `--weather-seed` 可更换云场，`--weather-time` 设置起始秒数。录制的视口轨迹只含相机输入，播放同一段天气需要传入相同选项。

## 计时和内存

`frames.jsonl` 每行按帧号关联单调时钟与 DX12 时间戳。`frame_ms` 是相邻提交循环的墙钟间隔，含调度、流式等待与队列等待。`cpu_ms` 扣除 `wait_ms` 与 `queue_wait_ms`。`gpu_ms` 和 `passes` 按 GPU 队列时间戳频率换算，三帧环形异步收取。CPU 和 GPU 可重叠，二者直接相加会重复计时。离屏测量不含显示器刷新或窗口合成。

低空飞行沿每轴往返 7,168 米，预取未来最多 18 步的区块。短轨迹取首次达到半个区块距离的步数，避免跳过下一个区块。`missing` 统计进入当前区块时尚未就绪的必需块，调度器等待读取并提交后才更新 GPU Scene。`missing_frames` 统计有这类等待的帧数。检查 [flight.rs](../crates/vectis-cli/src/flight.rs) 与 `events.jsonl` 可区分预取、就绪、提交、上传及 Fence 后释放。CPU 预算覆盖流式工作集与预留，GPU 预算覆盖场景分配、暂存和待回收资源，独立帧附件不计入。排空后池的固定分配会保留到渲染器销毁。V0.2 另记 Meshlet 页与 DXR 资源。报告中的 `scene_pages_dxr_peak_bytes` 取采样期间同一帧三个计数之和的最大值，排除附件、每帧页表和驱动分配。

## 冻结、追加采集与回放

`vectis tools` 输出 CLI 和 MCP 共用的七份 Schema，`vectis tool vectis_NAME --input -` 读取对应工具的 JSON 参数。会话用 `target_tick` 控制目标时刻。流式会话可指定 `stream_config`、`replay_log` 和 `capture_tick`，截取指定轨迹前缀。显式 `load_chunks` 和 `stream_config` 互斥。

发布时冻结世界版本、依赖、来源、提交日志、回放输入、Worker 指纹以及渲染包索引。默认保留到显式过期，`retention_secs` 可设正秒数。每批追加视图原子发布，返回新 `view_id`。读取历史快照时，以其来源记录和版本为准。`source_stale=true` 提示当前磁盘文件与当时版本有差异。

| camera-capture 动作 | 效果 |
| --- | --- |
| capture | 从保留的同一时刻状态采集一个或多个视图，原图不变 |
| release | 释放渲染包，原有图和查询仍可用。再追加返回 `RENDER_STATE_EXPIRED` |
| replay | 按原版本与日志创建新快照。可用 `--replay-build-dir` 指定原构建的迁移位置，匹配原 Worker 与依赖 |
| expire | 终止整个快照的访问。过期或找不到时返回 `SNAPSHOT_EXPIRED` |

空间批量查询按请求顺序返回。精确盒体使用 `exact_box`，复杂模型的包围盒相交标为 `aabb_candidate`。浮空查询检查地面及 XZ 有正面积重叠的支撑顶面，比较区间为 [底面 − support_range, 底面 + tolerance]，单位米。`complete=false` 时结合 `missing_chunks` 查看缺失范围。字段对比用 `compare_snapshot_id` 指定基线。

长操作交给受监管的 Worker。客户端可在同一连接发送 `ping` 和 `notifications/cancelled`。`CANCELLED`、`WORKER_TIMEOUT`、`WORKER_EXITED`、`DEVICE_REMOVED` 分别表示取消、超时、进程退出和设备移除。发布与取消竞争时只返回一次最终结果。保留 `run_id`、错误位置和可用的 DRED 信息，重试时使用新的请求 ID。
