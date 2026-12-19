# Vectis — AI-First 3D 游戏引擎架构蓝图与 V0.1 实施计划

> [!IMPORTANT]
> **V0.1 要验证两件事。** M1 让 Coding Agent 从画面中的一个像素找到生效的世界源码，修改一栋建筑，再用同一机位和空间查询验证结果。M5 把这条流程扩展到万级实例城市，并证明受限预算下确实发生了区块卸载和回载。
>
> 本计划延续 `/grill-me` 访谈确定的产品方向。第 6 节给出各阶段的交付与验收条件，第 5 节单独列出本机已验证的能力。

---

## 1. 产品定位与核心设计决策

Vectis 是面向开发者与 AI Coding 用户的开源 **Agent-First 3D 引擎**。人和 Agent 共同编辑可审阅的源码，使用同一套命令构建、运行和验证世界。远期目标是支持 GTA6 级开放世界的规模与复杂度，V0.1 聚焦 **Streaming City** 的编辑验证、渲染与流式加载。

| 决策维度 | V0.1 选择 | 工程边界 |
| --- | --- | --- |
| 开源许可 | MIT / Apache-2.0 双许可 | Cargo 声明 `MIT OR Apache-2.0` |
| 内核与图形 | 原生 Rust、Windows、DirectX 12 Ultimate 技术路线 | HLSL 经 DXC 编译为 DXIL。V0.2 分别探测 Mesh Shaders 和 DXR 支持，保留现有绘制路径 |
| 开发态世界 | 分层纯文本 `.vworld` / `.vlayer` | 持久实体 ID、字段级覆盖、源码定位和可撤销编辑 |
| 资产管线 | 标准 glTF 2.0 输入、独立共享资产、空间分块 | 外部 DCC 和生成工具提供资产。引擎不绑定生成服务或程序化城建工具 |
| 运行时数据 | 静态实例表与纯 Rust 玩法逻辑 | 动态对象按需引入 ECS 和反射。V0.1 不要求脚本 VM 或代码热更 |
| Agent 协作 | CLI 与 MCP 共享工具契约，Worker 隔离运行 | M1 贯通一条编辑验证流程，M5 覆盖完整工具集 |
| 观测与验证 | 离屏图像、实体 ID、空间查询、逻辑快照 | 同一快照关联画面与语义。正确性回放和实时压测分别验收 |
| 人类交互 | 原生 DX12 视口、`winit` 与轻量 `egui` HUD | 支持漫游、回放、切换诊断通道和性能分析 |
| 物理与扩展 | V0.1 纯 Rust 空间查询与 BVH | V0.3 评估 Jolt FFI 与 DirectStorage，V0.4 评估 OpenUSD 双向互通 |

---

## 2. 系统总体架构

```mermaid
flowchart TB
    Agent["Coding Agent"] <-->|"工具调用与结果"| MCP["vectis-mcp · stdio"]
    Human["开发者"] <-->|"命令与结果"| CLI["vectis-cli"]
    subgraph Authoring["开发态源码"]
        Layers[".vworld / .vlayer"]
        Assets["DCC 导出的 glTF 与外部依赖"]
        Shaders["HLSL"]
        Game["Rust 玩法代码"]
    end

    Agent -->|"编辑覆盖层"| Layers
    Human -->|"编辑源码"| Layers
    MCP <--> Contract["共享请求、响应与错误定义"]
    CLI <--> Contract
    Contract <--> Supervisor["构建与 Worker 监管"]

    subgraph Pipeline["增量构建"]
        Baker["vectis-baker"]
        Manifest["版本清单与字段来源索引"]
        Chunks[".vchunk 实例与引用"]
        Shared["共享网格、材质、纹理与 DXIL"]
    end

    Layers --> Baker
    Assets --> Baker
    Shaders --> Baker
    Supervisor -->|"构建"| Baker
    Baker --> Manifest
    Baker --> Chunks
    Baker --> Shared

    subgraph Runtime["隔离 Worker"]
        Stream["分块加载与资源预算"]
        World["固定步进、静态实例表与动态状态"]
        Spatial["空间查询与 BVH"]
        Render["RenderGraph 与 DX12"]
        Snapshot["快照、视图与 ID 映射"]
        Stream --> World
        World --> Spatial
        World --> Render
        World --> Snapshot
        Spatial --> Snapshot
        Render --> Snapshot
    end

    Supervisor -->|"启动与监控"| World
    Game --> World
    Manifest --> Stream
    Manifest --> Snapshot
    Chunks --> Stream
    Shared --> Stream
    Stream -->|"上传与延迟回收"| Render
    Snapshot -->|"发布完整结果"| Supervisor
    Render --> Window["视口与调试 HUD"]
    Window <-->|"漫游与回放"| Human
```

**数据流约定。** 构建产物按版本发布。Worker 读取一次运行指定的版本，生成同一模拟步的画面和查询结果。监管进程只公布完整快照，Agent 可据此定位到源文件、图层和字段。人类视口与无头运行共用世界、相机和渲染代码。

---

## 3. 核心子系统设计

### 3.1 大世界坐标、分层源码与增量烘焙

**坐标和深度。** CPU 端世界位置与空间查询使用 `DVec3 (f64)`，网格坐标为 `(i32, i32)`。区块边长默认 256 米，每轴按 `floor(position / size)` 定位，边界采用左闭右开区间。负坐标与恰好落在边界上的点必须有单测。

静态实例保留区块局部变换。每帧先用 `f64` 计算区块原点与相机之差，转换为 `f32` 后上传，避免因移动相机而逐个重写静态实例。位置抖动与深度冲突分开验证。深度使用浮点 Reversed-Z，统一投影、深度比较与 Hi-Z 规则，另查共面几何。[深度精度与 Reversed-Z](https://developer.nvidia.com/blog/visualizing-depth-precision/)

**源码语义。** M1 在 RON 与 KDL 中选定一种语法，固定 Schema 和格式版本。世界文件按从低到高的优先级列出图层。

| 文件 | 职责 |
| --- | --- |
| `world.vworld` | 网格、单位、天空与光照默认值、图层顺序 |
| `layers/base_city.vlayer` | 声明持久 `EntityId`、资产引用和实例属性 |
| `layers/props_override.vlayer` | 以 `EntityId` 覆盖具体字段或用 `remove` 隐藏实体。允许覆盖全局字段 `lighting.sun_angle` |

合并时仅替换显式给出的字段。重复声明 ID、引用未知实体、字段类型错误或对已移除实体继续覆盖均返回源码位置。删除覆盖项后恢复下层值。索引以 `world_revision + EntityId + 字段路径` 记录最终生效的文件、图层和文本范围，全局字段使用独立的世界级键。源文件已变化时，Agent 重新定位后再编辑。

**烘焙与版本发布。**

- `.vchunk` 存放分区索引、持久 ID、局部变换、包围体和资产引用。网格、LOD、材质与纹理独立存储，跨区块复用。大型物体只存一个主实例，相交区块保留引用。引用仍在使用时保持主实例可用，查询按持久 ID 去重。
- 依赖清单覆盖图层、glTF、外部缓冲区与图像、HLSL 包含文件、导入参数、工具和格式版本。只改外部纹理时复用未变化的几何。只改动态太阳角度时更新世界配置并复用几何。[glTF 2.0 外部图像引用](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.pdf#page=52)
- 比较合并前后的实例及其覆盖范围。移动、删除或撤销时，对新旧归属及受影响的相交块取并集，更新对应索引。产物校验通过后一次发布新清单，失败时保留上一可用版本并显式报错。

### 3.2 运行时数据、确定性与回放

静态建筑直接存入区块实例表。`EntityId` 在编辑、跨区移动和重烤时保持稳定。运行时句柄、GPU 槽位和图像短编号各自管理生命周期，均不得充当持久 ID。

动态对象出现频繁组件增删、跨区迁移和多系统调度需求后，再引入精简 Archetype ECS。系统依赖显式声明，同优先级按稳定键排序。M1 先提供字段 Schema、读路径和快照导出。引入 `#[derive(Reflect)]` 时将运行时接口与派生宏拆分为两个 crate。[Rust 过程宏参考](https://doc.rust-lang.org/stable/reference/procedural-macros.html)

模拟采用固定 60 Hz 步进，显式记录随机种子、输入和相机轨迹。`tick` 指模拟步，渲染帧独立编号。区块读盘完成与区块对逻辑可见是两个事件。

| 运行模式 | 区块提交规则 | 验收依据 |
| --- | --- | --- |
| `replay` 正确性回放 | 按计划或录制日志在指定 tick 提交加载与驱逐，同一步按区块 ID 排序。未就绪就等待，超时报告失败 | 同一构建、配置、世界版本和输入下，扰乱 I/O 完成顺序后逐步比较逻辑状态哈希 |
| `bench` 实时压测 | 异步完成后在步边界提交，记录请求、读盘、上传、可见与驱逐事件 | 统计完整帧时、缺块、等待和预算。保留提交日志供 `replay` 重现 |

逻辑哈希使用稳定排序和固定序列化规则，覆盖实体有效字段、有效全局配置、逻辑驻留集合与随机状态。排除耗时、句柄、内存地址、运行编号和源码位置。图像另按固定机位和容差比较。

### 3.3 DX12 渲染与离屏诊断

**设备与故障处理。** `vectis-rhi-dx12` 使用 `windows` crate。通过 `EnumAdapterByGpuPreference` 按高性能优先枚举，支持 `--list-adapters`、`--adapter-luid` 和 `--adapter warp`。记录实际适配器、驱动和运行时信息。系统重启后重新枚举 [LUID](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-getadapterluid)。

- Bindless 路径检查 SM 6.6+ 和 Resource Binding Tier 3，按需启用 `ResourceDescriptorHeap` 与 `SamplerDescriptorHeap` 的根签名标志。WARP 执行同样的能力探测。CI 独立运行 CPU 测试，缺少 GPU 能力时报告未覆盖的用例。[DirectX 动态资源规范](https://microsoft.github.io/DirectX-Specs/d3d/HLSL_SM_6_6_DynamicResources.html)
- 开发态启用 Debug Layer，按需运行 GPU-Based Validation。为 RenderGraph Pass 和资源命名。设备移除时收集最近完成的操作、可疑 Pass、可用的页错误信息和 DRED 面包屑。报告区分线索和已确认的原因。[微软 DRED 说明](https://learn.microsoft.com/en-us/windows/win32/direct3d12/use-dred)

**渲染路径。** M0 先验证离屏三角形，M1 用基础着色绘制盒体并输出 RGB 与实体 ID。M3 将已驻留的实例、包围体、材质索引和网格元数据写入 GPU Scene。Compute 执行视锥剔除与 LOD 选择，紧凑写入间接绘制参数，再通过 `ExecuteIndirect` 提交。保留 CPU 参考实现与仅视锥剔除的对照路径。

M4 实现基础 PBR、太阳光和 Tone Mapping。依据性能数据评估 Hi-Z、级联阴影和物理天空，分别提供开关。启用历史 Hi-Z 时，用上一帧变换与深度筛选候选，绘制首批可见物体后，用本帧深度复测遮挡候选并补绘。切镜、瞬移和历史失效时回退到保守路径。[双阶段遮挡剔除示例](https://advances.realtimerendering.com/s2021/Karis_Nanite_SIGGRAPH_Advances_2021_final.pdf#page=75)

**诊断通道。** RenderGraph、CLI、MCP 和 HUD 共用一份通道清单，按请求生成。多视角抓图共享逻辑快照，每个机位有独立的 `view_id`。

| 通道 | 输出与用途 |
| --- | --- |
| `rgb` | 最终画面及相机元数据 |
| `entity_id` | 无损整数 ID 缓冲和短编号映射。0 表示背景，可见实体从 1 开始编号 |
| `albedo` / `normal` / `depth` | 基色、世界空间法线、线性深度及对应可视化 |
| `wireframe_bounds` | 区块边界、实体和 BVH 包围盒 |
| `overdraw_lod` | 按选项输出过度绘制热力图或 LOD 分布 |

### 3.4 CLI、MCP 与同一步快照

`vectis-cli` 与常驻 stdio 服务 `vectis-mcp` 复用协议类型和执行逻辑。监管进程启动隔离 Worker，处理超时、取消、异常退出与重启。MCP 标准输出只传协议消息，子进程日志与诊断文件独立保存。Worker 异常退出时当前请求返回 `WORKER_EXITED`，未完成快照不可见，同一 MCP 连接可发起新运行。

**快照契约。** 在指定模拟步结束时冻结逻辑状态和加载范围，诊断采集关闭渲染插值与镜头抖动。GPU 回读完成且请求的全部产物就绪后，发布不可变 `snapshot_id`。后续操作必须显式引用快照，过期返回 `SNAPSHOT_EXPIRED`。

Worker 退出后，已发布的图像、ID 映射、字段来源和查询报告在保留期内仍可读取。追加机位需要该快照的渲染状态。若状态已释放，返回 `RENDER_STATE_EXPIRED`，按原记录重放并生成新快照。禁止用当前世界替代历史快照。

| 标识 | 绑定内容 |
| --- | --- |
| `world_revision` | 已发布的世界清单、资产版本与字段来源索引 |
| `run_id` | 一次运行的构建版本、配置、种子、输入与模式 |
| `snapshot_id` | `world_revision`、`run_id`、`tick`、逻辑哈希、驻留范围与查询数据 |
| `view_id` | 所属快照、相机、分辨率、通道文件与本视图 ID 映射 |

**从像素回到源码。** 使用同一视图和深度判定生成 RGB 与整数 ID 图。M1 只验收不透明物体，采用单采样，关闭后处理缩放。按原始图像左上角为原点的整数像素坐标读取短编号，再依次解析持久 `EntityId`、字段路径和最终生效的图层位置。背景返回无命中，坐标越界或快照与视图不匹配时明确报错。

| 工具 | 输入与结果 |
| --- | --- |
| `vectis_world_validate` | 校验 Schema、图层、资产引用和坐标，错误携带文件、范围及字段 |
| `vectis_build` | 按依赖变化编译 Rust、DXC 或烘焙世界。仅修改图层时跳过 Rust 编译，返回新版本和受影响区块 |
| `vectis_session_run` | 指定世界版本、运行模式、种子、轨迹与采集步。支持一次请求完成运行、抓图和查询，返回快照与统计摘要 |
| `vectis_camera_capture` | 对指定快照和一组机位生成通道产物，返回视图编号、路径、尺寸与相机参数 |
| `vectis_pick` | 输入 `snapshot_id`、`view_id`、像素坐标与字段路径，返回持久实体 ID、有效值和源码位置 |
| `vectis_spatial_query` | 对指定快照执行射线、区域、浮空或重叠查询，返回 `complete`、`missing_chunks`、`hits` 和检测精度 |
| `vectis_ecs_inspect` | 按持久 ID、区块或组件读取字段、来源与差异。静态实例与后续动态 ECS 共用查询入口 |

M1 先开放构建、组合运行和像素定位。Agent 用现有文本编辑能力修改 `.vlayer`，对照版本后重新构建。M5 补齐独立工具、批量查询与异常路径。

### 3.5 资源生命周期、流式加载与空间查询

`vectis-streaming` 通过 `StreamingIo` 调度后台读盘和解码，按距离、优先级与预算决定预取和驱逐。跟踪 CPU、显存、上传中和待回收字节。区块按“请求 → 读取 → 上传 → 就绪 → 提交 → 摘除 → 回收”推进。取消或重载时通过请求代次丢弃过期结果。

区块从活动集合摘除后，分批清理空间索引和资源引用。共享资源引用归零，且所有使用它的 GPU 队列都已完成对应 Fence 后，才复用显存、实例槽位和描述符。待回收字节仍计入预算。[基于 Fence 的资源管理](https://learn.microsoft.com/en-us/windows/win32/direct3d12/fence-based-resource-management)

`vectis-spatial` 先实现盒体精确相交，再用 `f64` BVH 加速候选筛选。复杂网格的 AABB 重叠只标记为候选，确认穿模需要进一步几何测试。跨区查询缺块时返回 `complete=false` 和缺失块列表，禁止据此断言“无碰撞”。需要完整范围时，在下一次采集前补载并生成新快照。保留 `SpatialBackend` 和 `PhysicsWorld` 接口边界，待实际接入物理后端时验证兼容性。

---

## 4. Cargo Workspace 目录规划

按可运行的里程碑创建 crate。M0 从 CLI、最小 Worker 和 DX12 封装开始，以下目录表示后续职责划分。小规模阶段允许多个职责共用一个 crate。

```text
Vectis/
├── Cargo.toml                     # Workspace，MIT OR Apache-2.0
├── LICENSE-MIT
├── LICENSE-APACHE
├── README.md
├── shaders/
│   ├── common/                    # Rust 与 HLSL 数据布局、相机、Bindless
│   ├── cull/                      # 视锥、LOD、可选 Hi-Z
│   ├── pbr/                       # 基础着色、日照与可选光照效果
│   └── debug/                     # 整数 ID、深度、法线、线框与 HUD
├── crates/
│   ├── vectis-math/               # WorldPos、ChunkCoord、AABB、Frustum
│   ├── vectis-world/              # Layer 合并、字段来源、静态实例与分块格式
│   ├── vectis-baker/              # 依赖图、资产烘焙、DXC 与版本清单
│   ├── vectis-spatial/            # 盒体、BVH 与空间查询
│   ├── vectis-streaming/          # 异步加载、提交日志、驻留与预算
│   ├── vectis-rhi-dx12/           # 选卡、能力探测、资源与 Fence、DRED
│   ├── vectis-render/             # RenderGraph、GPU Scene、诊断与回读
│   ├── vectis-app/                # Worker 入口、固定步进、回放、视口和 HUD
│   ├── vectis-protocol/           # CLI 与 MCP 共用类型、通道、错误和快照清单
│   ├── vectis-cli/                # 命令行 vectis
│   └── vectis-mcp/                # stdio 服务与 Worker 监管
└── examples/
    ├── cross_chunk_edit/          # M1 两栋建筑的编辑、定位与撤销
    └── streaming_city/            # M2–M5 城市资产、飞行轨迹与压测配置
```

按需新增 `vectis-ecs`、`vectis-reflect` 与 `vectis-reflect-derive`。协议类型不依赖 DX12 或 ECS 实现，使工具和纯 CPU 测试可以独立构建。

## 5. 本机开发环境与验证范围

| 项目 | 本机结果 | M0 后续动作 |
| --- | --- | --- |
| GPU | DXGI 枚举出两个 LUID 不同的 RTX 5080 同名条目，另有 AMD Radeon 核显 | 每次启动记录实际选卡。枚举条目数不能直接推断物理显卡数量 |
| DX12 与 WARP | 两个 RTX 5080 条目、AMD 核显和 WARP 均通过 SM 6.6、Resource Binding Tier 3 与计算回读测试 | 用 Rust 实现设备探测，补测采样器和图形管线 |
| 编译环境 | Visual Studio 2022 Community、MSVC、Windows SDK `10.0.26100.0` 与 `dxc.exe` 可用 | 自动发现 SDK 和 DXC，并记录工具版本 |
| Rust | 本次检查未在 PATH 中发现 `rustup`、`rustc` 和 `cargo` | 初始化前复查，缺失时安装 stable `x86_64-pc-windows-msvc` 工具链 |

本机测试使用独立的临时 C++ 程序，DXC 编译 `cs_6_6`，通过 `ResourceDescriptorHeap[0]` 写入 4 字节并等待 Fence，回读值均为 `0x56435453`。该程序独立于引擎，V0.1 不引入 C++ 物理库。离屏绘制、其他 CI 环境和城市帧率仍待验证。

---

## 6. V0.1 里程碑与验收

### M0 · 最小可运行工程

初始化 Git、双许可、Rust Workspace、`rustfmt`、`clippy` 和基础 CI。打通 DXC、选卡、离屏绘制与 Worker 监管。

**通过条件**　`cargo check --workspace` 和 `cargo test --workspace` 通过，`vectis --version` 与 `vectis --list-adapters` 可用。目标设备可离屏绘制三角形并读回指定前景和背景像素。故意终止 Worker 后，监管进程能启动下一次运行。

### M1 · Agent 跨区编辑、定位与撤销

用 `examples/cross_chunk_edit` 实现第一条 MCP 验收路径。预加载 X 轴相邻的两个 256 米区块，以 `x = 256` 为边界。两栋不透明盒形建筑 A、B 的 X、Z 半宽均为 1 米，中心 Z 均为 128，竖直范围重叠，屋顶高度不同。A 的初始中心 X 为 252，B 为 261.5。固定正交俯视相机，画面覆盖两栋楼，场景背景的 ID 为 0。

每次运行固定种子和输入，在第 300 个模拟步结束时采集。将原位置 `(x=252, z=128)` 和目标位置 `(x=260, z=128)` 投影到像素 Q、P，确保取样点避开边缘和重叠区域。

| 操作 | 必须成立的断言 |
| --- | --- |
| 1. 构建基线并采集 | A、B 无重叠。Agent 用 Q 查出 A 的持久 ID 和 Base 中的 `position.x`，P 为背景。保存逻辑哈希、RGB、ID 映射和空间结果 |
| 2. Agent 按查到的 ID 在覆盖层将 A 的 `position.x` 改为 260 | 新旧区块均更新，旧块无 A，新块仅一份 A。持久 ID 不变，共享网格复用，未触发 Rust 编译 |
| 3. 重新采集并查询 Q、P | Q 变为背景，P 命中 A。`position.x` 指向 Override，`position.z` 仍指向 Base。A 的 X 范围为 [259, 261]，B 为 [260.5, 262.5]，盒体沿 X 重叠 0.5 米 |
| 4. 用相同修改全量重烤 | 全量和增量的规范化实例清单、区块归属与空间查询一致 |
| 5. Agent 根据命中字段撤销覆盖并复测 | Q 再次命中原来的 A，P 恢复背景，A 回原区块，`position.x` 来源恢复为 Base，重叠消失，逻辑哈希恢复基线 |

**异常验收**　另做两次独立测试。第一轮禁用补载并缺少一个区块，跨区查询必须报告 `complete=false` 和正确的缺块 ID。第二轮在快照发布前终止 Worker，当前请求返回 `WORKER_EXITED`，半成品不可查询。同一 MCP 连接以新 `run_id` 重跑基线，逻辑哈希一致。

**开发反馈耗时**　从保存 `.vlayer` 计时到拿到可定位结果，分别记录构建、启动、模拟、回读和查询耗时。M1 使用简单着色和盒体相交即可完成验收。

### M2 · glTF、异步流式与空间 BVH

烘焙 8×8 区块城市，建立共享资源、依赖清单、异步加载、预算管理、BVH 与回放日志。使用同一条跨区轨迹运行至少 1,000 个模拟步。

**通过条件**　仅修改外部纹理后对应资源更新，几何保持复用。随机扰动读盘完成顺序，`replay` 各步逻辑哈希一致。`bench` 在受限预算下出现可核对的驱逐和回载。反复跨界后资源占用趋稳，卸载一个区块不会破坏相邻区块仍使用的资产。

### M3 · GPU 驱动绘制与多视角诊断

完成 GPU Scene、视锥剔除、LOD、`ExecuteIndirect`、基础材质和第 3.3 节的完整诊断通道。

**通过条件**　固定小场景中，GPU 视锥剔除结果与 CPU 参考集合一致。离屏多机位采集可按像素查回同一持久实体。延迟 GPU 完成并反复卸载区块，验证在途资源不会提前复用。目标验证用例无未处理的 DX12 Debug Layer 错误或警告。

### M4 · Streaming City 万级城市与两类压测

在 RTX 5080 上使用至少 10,000 个 glTF 建筑和街景实例。接入自由相机、轨迹回放、PBR 与轻量 HUD，展示帧时、GPU Pass 耗时、驻留字节、区块数和剔除前后实例数。

8×8 个 256 米区块的城市边长约 2.05 公里，高空可见范围可能覆盖全城。两类测试使用同一份资产清单，分别给出结果。

| 场景 | 控制条件 | 通过条件 |
| --- | --- | --- |
| 高空全景 | 允许全量驻留，固定独立网格数、贴图体积、画质和轨迹，记录可见实例与三角形数 | 验证万级提交和视图正确性。启用 Hi-Z 时，用高楼后横移、切镜和瞬移与仅视锥路径对照，检查漏画 |
| 低空跨区 | 近景工作集 3×3 块，初始驻留上限 16 块，另设 CPU 与显存字节预算。沿对角线往返两轮 | 起点块确实被驱逐并再次加载。用不能全程常驻的独有纹理核对实际读取与上传字节。报告缺块帧、最长等待、峰值和回收后占用 |

**性能口径**　分别跑 1080p 与 1440p 的冷启动和预热回放，保存构建、驱动、缓存状态、预算、渲染配置和采样时长。正式性能采样关闭同步抓图与 GPU 验证，诊断采集另计。记录 CPU、GPU 和整帧耗时，报告 P50、P95、P99、最大帧时及超过 16.67 毫秒的帧数。

保留 120 FPS 目标，单帧预算约 8.33 毫秒。以预热后整帧 P99 ≤ 8.33 毫秒为挑战目标，先建立可重复的基线，再确定各分辨率的发布门槛。仅有平均帧率或全程没有回载的结果无法通过流式验收。

### M5 · 完整 MCP 工具与端到端回归

补齐第 3.4 节全部工具、错误场景和报告，使用真实 Coding Agent 执行 `examples/streaming_city`。

**通过条件**　Agent 修改街区布局和太阳角度，增量烘焙后回放 300 个模拟步，采集同一步的鸟瞰图、实体 ID 图和线框图。通过空间查询发现预置的建筑重叠，从像素定位到生效字段，修正后在同机位复验，确认其他改动仍然保留。报告关联修改前后的世界版本、快照和检测结果，另附 M4 独立压测结果。M1 的跨区、撤销、缺块和 Worker 恢复用例持续运行。

---

## 7. V0.2+ 演进路线

| 阶段 | 目标 | 接入前需要验证 |
| --- | --- | --- |
| V0.2 · 高品质几何与光照 | Mesh Shaders、Meshlet 集群剔除、虚拟几何、DXR 光照与反射、动态天气和体积云 | 与现有 GPU Scene 和 RenderGraph 对照画面、帧时、显存与设备覆盖率 |
| V0.3 · 物理、载具与硬件流式 | 评估独立 `vectis-physics-jolt` FFI 后端、刚体、载具悬挂、角色与布娃娃。评估 `DirectStorageIo` 和 GPU 解压 | 大世界精度、跨区对象生命周期、回放差异、压缩布局、队列同步和回退路径 |
| V0.4 · 内容生态与高密度仿真 | OpenUSD 双向互通、交通路网与行人仿真，按需评估 Neuro-Symbolic AI 扩展 | 图层往返、字段来源、实体身份、动态 ECS 调度与并行回放一致性 |

### 7.1 V0.2 开发与验收

M6–M11 已通过功能验收。RTX 5080 上 8 组全效果暖测均达到整帧 P99 ≤ 8.33 ms 的挑战目标，每组 1,001 帧的[性能复验](../V0.2性能复验.md)中最高为 5.644 ms。可在 Windows 上[启动街景](../../examples/streaming_city/view_v02.cmd)，或查看 [V0.2 功能验收记录](../V0.2验收.md)。几何分页和光追资源的计费范围分别见 [Meshlet 页面](../v02_meshlets.md) 和 [DXR 加速结构](../v02_dxr.md)。

沿用 [Streaming City](../../examples/streaming_city/README.md) 的高低空轨迹和[七个诊断通道](../rendering_and_snapshots.md)。以 [V0.1 实测](../V0.1验收.md) 为基线，保留 `ExecuteIndirect` 绘制和 CPU 参考路径。新增效果可独立切换，报告记录设备能力、实际启用的路径和回退原因。

标准城市的 10,000 个实例只复用 5 份独立网格。M6 另建一段高密度街景，固定近景和远景机位，供后续验证集群剔除、几何分页和反射。两套场景分别报告结果。

| 里程碑 | 开发内容 | 验收重点 |
| --- | --- | --- |
| M6 · Meshlet 烘焙与设备探测 | 将静态网格按材质和 LOD 划分为 Meshlet，生成局部索引与包围体。分别探测 Mesh Shaders、DXR | 重建三角形后与原网格逐项核对，检查无遗漏、无重复、绕序与材质一致。缺少新特性的设备仍可运行原场景 |
| M7 · Mesh Shaders 与集群剔除 | 在 GPU Scene 中复用实例和材质，用 Mesh Shaders 绘制可见集群 | 同机位、同 LOD 对照原路径的深度和实体 ID，检查快速切镜与遮挡变化时有无漏画，记录剔除数量和 GPU 耗时 |
| M8 · 虚拟几何 | 按屏幕误差选择细节层级，在显存预算内按页加载与回收几何 | 低空往返时验证实际驱逐与回载。细节页未就绪时使用更粗层级，检查接缝、空洞与显存峰值 |
| M9 · DXR 光照与反射 | 在 RenderGraph 接入光追效果，随区块加载和卸载更新加速结构 | 用街景和玻璃幕墙机位对照开关前后画面，核对反射、资源回收和 GPU 耗时。像素拾取仍指向主视图表面 |
| M10 · 动态天气与体积云 | 在物理天空和级联阴影基础上加入天气变化与云层，快照保存天气参数、时间与种子 | 固定模拟步回放，核对同一时刻的多机位天气与光照，检查切镜后残影 |
| M11 · 城市整体验收 | 分别测试单项效果与组合画质，重跑高低空压测和 Agent 编辑复验 | 对照 1080p、1440p 冷暖组的整帧 P99、显存峰值与缺块等待。确认像素定位、跨区编辑和撤销仍可复现 |

V0.3 将通过 [`PhysicsWorld`](../../crates/vectis-spatial/src/lib.rs#L33) 评估 Jolt 后端。
