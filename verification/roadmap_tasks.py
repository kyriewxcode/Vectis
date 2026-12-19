"""Ordered V0.1 increments following the three existing spatial BVH changes.

No imports or I/O. The runner may send a single goal with its named tests. The
acceptance harness uses the CLI and file layouts below as public interfaces.
"""

REPORT_CONTRACTS = {
    "M2": (
        "实现 vectis city stream --world W --out D --build-dir B --ticks 1000，增量复用 B。"
        "D/report.json 含 revision、chunks、instances、mesh_hashes 与 texture_hashes（去重 SHA256 数组）、"
        "mesh_writes、cpu_budget、cpu_peak、cpu_final、start=[x,z]、read_orders（两次实际读完的区块坐标序列）。"
        "D/hashes.jsonl 每行 tick（1 起）和 first、second、bench、replay 四个逻辑哈希。"
        "D/events.jsonl 每行 tick、chunk=[x,z]、op（read、commit、evict 等）、asset（纹理哈希）、bytes。"
    ),
    "M3": (
        "提供 vectis city verify-gpu --world W --out D --adapter warp。D/report.json 含实际 adapter（AdapterInfo）、"
        "debug_messages（未处理的警告或错误数组）、snapshot_id、fence（submitted、held、completed、reclaimed_bytes）和 views。"
        "每视图含 view_id、width、height、cpu 和 gpu（各为 [持久ID,LOD整数] 对的数组）、"
        "channels（七个通道名到 D 内相对文件路径，entity_id 为紧排小端 u32，其余给 PNG）、"
        "short_id_to_entity 及 pick（x、y、entity_id）。两机位必须能拾取同一栋建筑。"
    ),
    "M4": (
        "实现 vectis city bench --world W --out D --adapter-luid L --scenario high|low --width X --height Y --cache cold|warm。"
        "D/report.json 含 adapter（AdapterInfo）、revision、build、quality、scenario、width、height、cache、warmup_frames、"
        "instances、meshes、texture_bytes、gpu_validation、sync_capture、cpu_budget、gpu_budget、cpu_final、gpu_final、"
        "start=[x,z]、stats。输出 M4 计时模块的 frames.jsonl。低空另存与 M2 同格式的 events.jsonl，增加真实 upload 和纹理 release。"
    ),
    "M5": (
        "用 vectis-mcp 的 stdio tools/call 运行 10000 实例项目，正交俯视 (256,100,128)，宽高 32 米，512² 像素，tick 300。"
        "保存 build 报告、snapshot_id、view_id、RGB、entity_id、wireframe_bounds、pick、区域重叠和太阳角。"
        "在 crates/vectis-mcp/tests/m5_city.rs 添加独立测试 m5_city_mcp_live，VECTIS_CITY_WORLD 指定世界文件，"
        "VECTIS_CITY_EVIDENCE 指定独占输出目录。"
    ),
}

_GENERATE = (
    "实现 vectis city generate --out D --instances N，至少支持 256、1024、10000，生成 D/world.vworld、"
    "layers/base_city.vlayer、layers/props_override.vlayer 和真实 .gltf、外部 .bin、PNG。"
    "D/report.json 含 instances、chunks、texture（可修改的一张外部 PNG 相对路径）。"
)
_STATS = (
    "stats 的 cpu_ms、gpu_ms、frame_ms 各为 {p50,p95,p99,max}，使用最近秩，另存 slow_frames（整帧 >16.67ms）、"
    "missing_frames、max_wait_ms、cpu_peak、gpu_peak。"
)

_RULE = (
    "本项须接入实际代码并新增指定名称的普通 Rust #[test]。保留所有旧接口和测试，禁止隐藏、禁用、改写旧断言、"
    "硬编码结果或伪造设备与性能数据。无法实测须明确报告。"
)


def _task(key, title, goal, *checks):
    return dict(id=key, milestone=key[:2].upper(), title=title,
                goal=goal + _RULE, tests=[f"{key}_{check}" for check in checks])


TASKS = [
    _task("m2_resources", "共享网格驻留与计费",
          "先在 vectis-world 的独立模块基于 WorldManifest、BakedChunk 和 SharedMeshAsset 实现可复用的 CPU 驻留表，"
          "直接读取现有 shared/meshes/<hash>.vmesh，不依赖 glTF、GPU、旧快照修复或新增第三方库。"
          "按世界版本和区块登记所需资源，每种内容哈希只保留一份数据。一个区块内重复引用只计一次，重复加载同一块不增加持有者。"
          "按实际载入的顶点、索引字节计费，公开只读统计与按块释放接口。缺文件、哈希或计数不符时整批回滚。"
          "用真实 baker 在临时项目烘焙相邻两块共享盒体，断言只读一次、卸载第一块仍可读取、最后一块释放后归零。"
          "再破坏第二个输入验证失败不影响已有数据，记录复用与计费口径。",
          "shared_mesh", "rollback"),
    _task("m2_gltf", "读取 glTF 静态几何",
          "在 vectis-baker 增加可单独调用的 glTF 2.0 静态导入接口。优先支持本地 .gltf 和外部 .bin，"
          "读取默认场景节点层级、矩阵或 TRS、三角形 primitive、POSITION、NORMAL、TEXCOORD_0、索引与材质引用，"
          "按说明处理缺省属性。检查 accessor、偏移、步长、分量类型、长度和索引范围，明确拒绝暂不支持的几何及扩展。"
          "应用变换并正确换算法线，反射变换保持表面方向。返回可烘焙数据、局部边界与依赖，现有 builtin:box 继续可用。"
          "用测试写出非立方体和带平移、缩放的父子节点，独立核对顶点、三角形数及边界。截断 buffer、坏索引和非法引用必须返回带来源的错误。"
          "仓库只存可复现的小型源材料或生成代码。",
          "transforms", "bad_input"),
    _task("m2_materials", "分离材质、纹理与网格",
          "承接静态 glTF 导入器，支持不透明 metallic-roughness 材质、baseColorFactor、baseColorTexture、UV、"
          "外部 PNG 的解码与采样信息，记录 sRGB 和线性数据区别。建立独立内容寻址的几何、材质、纹理产物及版本化引用表，"
          "几何身份只随几何输入和导入设置变化，不能包含贴图文件名、材质值或实体 ID。区分磁盘字节和解码后字节。"
          "保留已有 SharedMeshAsset 的读取路径和旧世界加载能力，明确不支持的数据并报错。"
          "用两份引用相同顶点但贴图不同的 glTF，验收几何仅一份、贴图可独立读取、同图重复引用不重复分配。"
          "只修改 PNG 后验证纹理身份变化、几何字节及身份保持不变，损坏 PNG 不产生可发布资产。",
          "texture_swap", "dedup"),
    _task("m2_bake", "增量烘焙真实 glTF 世界",
          "将导入和材质产物接入 validate_world、build_world 及现有 build 命令。按世界根解析 glTF 相对路径和其本地依赖，"
          "保留 builtin:box，未知资源不得悄悄替换成盒体。定义从资产局部边界到 KDL position、half_extents 的一致变换，"
          "从有效几何计算世界 AABB、主块与相交块，分块仅引用共享资源，来源索引可定位资产字段。"
          "版本清单覆盖外部 buffer、图像、导入配置和格式版本，报告真实写入和复用。先验证全部产物，再原子切换 latest_revision，"
          "不可先删除旧指针。测试只换 PNG 或太阳角度均不重写几何，变更顶点更新相关引用，跨块移动、删除和撤销与全量烘焙一致。"
          "模拟中途 I/O 失败后仍可读上一版。",
          "dependencies", "atomic_publish", "incremental"),
    _task("m2_shaders", "按依赖编译和复用 DXIL",
          "修正 build_world 中只依据 compile_shaders 参数填写 shaders_recompiled 的行为，复用已有 dxc 发现和编译接口。"
          "为着色器入口、目标、宏、编译选项、工具版本与递归 include 内容建立依赖记录，明确所选世界版本使用的 DXIL。"
          "接入 CLI 和 MCP 的构建请求，保持原有默认值，纯图层改动跳过未变的 Rust、几何及着色器。"
          "更新共享 include 只重编受影响的入口，缓存内容损坏时重新生成或明确报错。失败不得覆盖上次有效版本。"
          "在临时目录用小型 HLSL 和真实 DXC 验证首次编译、二次复用和嵌套依赖失效，核对 DXIL 头及哈希。"
          "用缺失 include 和编译错误覆盖诊断路径，保留 M0、M1 原始着色器。",
          "include_graph", "cache_failure"),
    _task("m2_city", "生成可复现的 8×8 城市样例",
          _GENERATE +
          "样例生成器独立于引擎内核，按固定种子铺设 64 个 256 米区块，坐标 0 至 7，N 为唯一持久实体数。"
          "用自制建筑、屋顶和街景三角网格，提供至少两种不同几何、近远两档 LOD、共享材质和每块独占的纹理，"
          "保留生成说明与可回放的高低空轨迹源。在 z=128 预留无其他遮挡物的街区，city_A、city_B 为可验证实心长方体 glTF，"
          "中心 X 分别 252、261.5，水平半宽 1，地面同高，屋顶低于 100。太阳初值 35、55，覆盖层初始空。"
          "验证相同参数输出相同、所有资产真实可烘焙、跨块引用无重复，禁止预置验收结果或覆盖用户已有文件。",
          "reproducible", "bake_fixture"),
    _task("m2_async", "异步读取与请求代次",
          "以现有驻留表为基础建立 StreamingIo 和后台读取实现，可使用 vectis-streaming 新 crate。"
          "将版本号、区块、请求代次和优先级贯穿有界队列，实际读取 .vchunk 和其引用的几何、材质与纹理。"
          "划分请求、读取、解码、待上传、就绪和错误状态，主线程在显式提交之前不可看见新实体。"
          "合并同一资源的并发请求，保留每个等待者。取消后重新请求同一块时，旧代次或旧版本的晚到结果不得污染新状态。"
          "实际记录读盘字节和完成顺序，支持可控地扰动完成顺序。用临时烘焙项目与同步屏障覆盖乱序、取消、丢失文件、"
          "并发共享和工作线程关闭，断言错误可以重试，队列容量回收，测试无需固定睡眠。",
          "generation", "shared_io", "shutdown"),
    _task("m2_budget", "按视距和资源预算调度区块",
          "在异步读取层实现确定性的预取、工作集选择、拒载、驱逐和延迟回收接口。"
          "相机按 floor 映射区块，工作集按距离、优先级和稳定坐标排序，超预算优先驱逐不再需要的资源。"
          "显式统计驻留区块数、CPU、显存、上传中和待回收字节，对共享资源只计一份，在途和待回收项仍占相应预算。"
          "提供平台无关的上传确认与完成信号接口，M2 无图形模式只验 CPU，实际显存留给 M3 实测。"
          "对于跨块实体，保留使用中的主实例和资源引用，按持久 ID 去重。"
          "用小容量往返轨迹验证共享资源不中断、起点被驱逐后重新读盘、重复循环占用有界，单块超预算或永远不能满足时返回明确错误。",
          "round_trip", "pinned", "over_budget"),
    _task("m2_replay", "记录并重放跨区提交顺序",
          "把现有仅推进随机数的主循环扩展为可由轨迹驱动的 60 Hz 模拟。保留旧静态 run 模式，"
          "新增配置承载相机轨迹、固定种子、预算和模式，记录每步输入、请求、读盘、就绪、可见、驱逐以及失败事件。"
          "bench 在步边界提交就绪区块，replay 按计划或已录日志在指定 tick 提交并按区块排序，必要时等待，超时明确失败。"
          "同一步的提交应保持一致，计算哈希时使用实际驻留集合、有效实体、全局配置与随机状态，排除耗时和运行时标识。"
          "用真实异步后端在不同完成顺序下逐步对比，另以 bench 提交日志重放并核对每步哈希。"
          "拒绝版本不符、缺步或互相矛盾的日志，提供首个差异的定位信息。",
          "out_of_order", "bench_log", "timeout"),
    _task("m2_stream", "核验千步城市流式加载",
          REPORT_CONTRACTS["M2"] +
          "同轨迹执行两轮不同完成顺序的 replay，再做受限 bench 及按其日志回放，分别逐步比较哈希。"
          "起点独有纹理应释放后重读，共享资产持续可用。只改 PNG 后应更新纹理并复用几何。失败不得留下成功报告。",
          "thousand_ticks", "reload"),
    _task("m3_camera", "相机相对变换与 CPU 可见集",
          "在 vectis-math 及渲染模块补齐自由相机的透视投影、正交兼容路径和 Reversed-Z 深度约定。"
          "静态实例使用区块局部 f32 变换，每次视图只更新以 f64 算出的相机相对区块原点。"
          "实现保守的 CPU 视锥测试和按投影尺寸选择 LOD 的参考路径，明确近平面相交、屏幕边缘、阈值相等和单级资源的行为。"
          "读取 M2 城市样例中实际可绘制的近远网格及每档三角形范围，禁止只修改 LOD 标签。"
          "用同一模型在原点和远离原点的坐标做像素位置对照，再用独立角点计算覆盖六个平面、镜后对象、负坐标、跨块建筑和非法投影。"
          "提供稳定的持久 ID 与所选 LOD 列表供后续 GPU 比对。",
          "precision", "planes", "lod"),
    _task("m3_graph", "建立可验证的渲染通道依赖",
          "在 vectis-render 或等价独立模块引入最小 RenderGraph。按通道声明读取、写入、导入与导出资源，"
          "生成稳定的执行顺序、必要的 DX12 状态转换和 UAV 依赖，拒绝未初始化读取、冲突写入和循环依赖。"
          "先接入一条真实离屏绘制与回读路径，按需创建 RGB、整数 ID 和深度附件，不请求的诊断通道不做回读。"
          "保留旧 M1 盒体与 M0 验收，图中的资源和 pass 名称实际写入 DX12 调试标记。"
          "用纯 CPU 测试验证同输入的执行顺序一致、屏障与资源生命周期正确。"
          "在 WARP 运行小画面，比对前景 ID、背景 0、近处遮挡和非对齐宽度的回读，失败包含具体通道名称。",
          "dependencies", "barriers", "readback"),
    _task("m3_scene", "上传真实网格和共享材质",
          "在 DX12 设备上建立可增量更新的 GPU Scene，使用 M2 发布的共享几何、纹理及材质与区块局部实例表。"
          "注册网格顶点和索引范围、所有 LOD、实例包围体、材质和纹理索引，明确 Rust 与 HLSL 的字段偏移、步长及对齐。"
          "复用已验证的 SM 6.6 与 Binding Tier 3 探测，正确绑定资源堆和采样器堆，缺能力时给出结构化诊断。"
          "先用 CPU 参考可见集绘制真实不透明 glTF，复用图形通道同时输出 RGB 和整数 ID。"
          "用非盒体、不同 UV 的贴图和共享网格多实例覆盖实际纹理采样及空白轮廓。"
          "核对同资源只上传一次，相机移动只更新相机或区块数据，实体短编号与持久 ID 分离。",
          "layout", "shared_upload", "silhouette"),
    _task("m3_cull", "GPU 视锥剔除与 LOD 选择",
          "用真实 HLSL Compute 扫描 GPU Scene 的已提交实例，按当前视图进行视锥剔除和 LOD 选择，"
          "输出紧凑的可见实例索引与绘制参数源数据。清零计数器、处理非线程组整数倍的尾部、空场景和输出容量不足，"
          "确保对应 UAV 同步正确，避免前一帧数据泄漏。默认渲染不得在 CPU 先求完可见集再写回 GPU。"
          "保留显式参考模式，诊断时异步回读 GPU 实际结果并将实例号映射到持久 ID，排序后逐项比对 CPU 的 ID 和 LOD。"
          "用固定场景验证六面边界、远近切换、同一场景不同相机、重复运行与全剔除。"
          "让明显位于视锥外的实体真实减少提交数，缺设备时不得用 CPU 对照数据填充 GPU 结果。",
          "gpu_parity", "tail_reset"),
    _task("m3_indirect", "执行 GPU 生成的间接绘制",
          "用上一项的 Compute 结果直接构造 DX12 间接命令和计数缓冲，建立匹配的根签名及命令签名，"
          "通过 ExecuteIndirect 执行不同索引起点、基准顶点、LOD 和材质的绘制。资源在 UAV 与 INDIRECT_ARGUMENT 等状态间正确切换。"
          "将此路径接入真实城市渲染，保留可切换的 CPU 参考绘制，但禁止默认路径等待可见数回读或按实例逐个提交命令。"
          "让实例短编号随实际绘制保留正确映射，多视图互不污染。"
          "用真实 WARP 对比参考图、无损 ID、可见个数及三角形数，覆盖无可见物、同网格多实例、不同 LOD 和连续切换镜头。"
          "保存可检查的实际间接命令数量，不能把总实例数当成可见数。",
          "draw_parity", "empty_frame"),
    _task("m3_retire", "按 GPU Fence 延迟回收",
          "把 M2 生命周期与 DX12 真实提交相连。对每个资源、实例槽和描述符记录最后使用它的队列与 Fence 值，"
          "将逻辑卸载与物理回收拆开，所有引用释放且全部有关队列到达对应值后才允许复用。"
          "在等待中重新加载同一资源时保留正确代次，待回收字节仍占预算，上传临时缓冲也必须等复制完成。"
          "用可控测试队列验证多队列不同完成顺序，再在真实设备上用可释放的同步点暂缓提交完成，反复卸载与加载同块。"
          "记录提交值、等待期间的已完成值、实际完成值和回收字节，确认描述符未提前复用，完成后内存趋稳。"
          "失败路径有超时和清理，不故意触发设备超时或重置。",
          "queues", "delayed_release", "reload"),
    _task("m3_buffers", "采集基色、法线与线性深度",
          "补齐 DiagnosticChannel 中已有的 Albedo、Normal 和 Depth，统一 RenderGraph、CLI、Worker 及 MCP 会话请求的通道定义。"
          "基色为光照前材质颜色，法线为世界空间单位向量，深度从同一帧 Reversed-Z 按正确相机参数还原为米。"
          "提供数值回读及 PNG 可视化，说明坐标系、颜色空间、编码、背景和无效值。"
          "确保原始左上角像素在 RGB、ID 与各诊断图位置一致，支持只选一个通道和同一快照多机位。"
          "用法线朝向不同的斜面、两个已知距离及重叠表面验证，改变太阳方向不应改写基色或法线。"
          "覆盖不同宽高比、行对齐以及空背景，未请求的附件不生成文件。",
          "linear_depth", "material_channels"),
    _task("m3_overlays", "绘制包围盒和过度绘制热图",
          "实现 wireframe_bounds 和 overdraw_lod 两个诊断通道。从当前逻辑驻留区块、实例 AABB 和已建立的 f64 BVH "
          "提取只读调试边，投影到同视图并裁剪，区分区块、实体和树节点，可限制树深度。"
          "用实际片元计数产生过度绘制热图，另可选择按 Compute 实际选中的 LOD 分色，图例和计数规则写入元数据。"
          "只在请求时运行额外 pass，不改变正常 RGB、ID、深度或逻辑哈希。"
          "用局部重叠和独立模型比较热点、单层区与背景，已知屏幕边界必须出现线框。"
          "同场景在两种距离上确认 LOD 分布变化，验证多个视图与不同帧之间计数器不会残留。",
          "bounds", "heatmap", "lod_colors"),
    _task("m3_verify", "离屏多视角和硬件自检",
          REPORT_CONTRACTS["M3"] +
          "用新烘焙样例与两种不同机位。实测 held < submitted <= completed，随后回收正数字节。"
          "启用 Debug Layer，收集可用 DRED 线索，不隐藏警告。缺能力、漏采、拾取错误或可见集不一致须失败。"
          "测试真实输出内容及故意破坏映射时的拒绝路径。",
          "multi_view", "invalid_mapping"),
    _task("m4_pbr", "日光、材质与色调映射",
          "在现有 GPU 驱动路径加入基础 PBR、太阳方向光和色调映射，正确处理 glTF 基色纹理、金属度和粗糙度。"
          "用线性空间计算光照，按声明的传递函数输出画面。读取世界清单中实际太阳角度，换角度只需变更配置并重用静态几何。"
          "保留诊断通道的物理含义，提供质量设置和参考画面选择。"
          "建立固定相机和几种可分辨的材质样片，核对太阳转动后受光侧变化、不同粗糙度的高光差异及亮暗区域有限值，"
          "同时检查基色、ID、空间查询和已驻留网格不变。"
          "以图像数值区间和方向性断言替代单设备依赖的逐字节截图，明确曝光、输出颜色空间和比较容差。",
          "sun", "roughness"),
    _task("m4_viewport", "接通原生漫游与轨迹回放",
          "通过 winit 创建原生 DX12 窗口和可调整尺寸的交换链，提供 vectis city view --world W 入口。"
          "沿用无头模式的相机、区块调度、GPU Scene、PBR 绘制和提交链，在实际窗口中支持鼠标转向、键盘漫游以及轨迹录制、回放、暂停与退出。"
          "按固定步进记录输入和相机，渲染帧独立编号。窗口失焦或最小化不累计异常时间，调整尺寸时等候在途资源再重建。"
          "默认命令和测试不得自动打开窗口。提供可显式启动的短时真实视口检查入口和操作说明。"
          "普通测试用事件驱动验证不同帧率回放相机一致、输入焦点恢复与尺寸变化处理，单独标明仍需人工查看的窗口表现。",
          "camera_track", "resize"),
    _task("m4_metrics", "采集每帧 CPU 与 GPU 时间",
          "为共享帧循环加入 CPU 单调计时与 DX12 时间戳查询，按设备队列频率换算各真实 pass 和 GPU 总耗时。"
          "多帧环形回读，按帧号对齐 CPU 与 GPU 数据，采样中不逐帧强制等待 GPU，不把 CPU 等待当成 GPU 耗时。"
          "区分准备、预热、采样与诊断。frames.jsonl 每采样帧含 frame、tick、cpu_ms、gpu_ms、frame_ms、wait_ms、"
          "missing（缺块数）、cpu_bytes、gpu_bytes、chunks、visible、triangles、camera（相机块 [x,z]）、passes（通道名到毫秒）。"
          + _STATS +
          "用手算的短序列验证分位数、阈值、乱序回收与缺失样本。另在真实 DX12 小场景验证时间戳覆盖已执行通道，空采样或计时失败应明确报错。",
          "quantiles", "timestamp_ring"),
    _task("m4_hud", "提供调试 HUD 和诊断切换",
          "在视口接入轻量 egui HUD，显示帧率和帧时、GPU pass 耗时、驻留区块数、CPU 与显存字节、上传及待回收字节和剔除前后实例数。"
          "数据由实际采样器提供，延迟或缺失时显示未就绪。提供键盘切换七个通道、暂停回放和隐藏 HUD 的操作说明。"
          "将输入焦点与漫游控制解耦，HUD 仅绘制在窗口合成层，导出的诊断图和像素拾取不包含 UI。"
          "公开一个能显示最近真实统计的离屏数据模型，测试从记录的不同帧切换、采样延迟、无可见物、热键映射及焦点冲突。"
          "给出可手动运行的窗口检查步骤，基准采样默认关闭 HUD。",
          "telemetry", "input"),
    _task("m4_high", "万级实例高空全景基准",
          "使用 city generate 的真实 10000 个 glTF 建筑及街景实例，建立可由基准命令调用的高空全景场景。"
          "固定实际网格数、唯一纹理字节、质量、曝光和轨迹，允许 64 块全量驻留。"
          "以能覆盖全城的视图验证万级实例提交及真实可见数，至少一帧完整俯瞰，记录绘制三角形、GPU 间接命令和每帧时序。"
          "另跑固定视角诊断与仅视锥路径对照，确认非空画面、远近 LOD 和抽样 ID 一致。"
          "根据实测评估 Hi-Z、级联阴影和物理天空，已实现的功能各给独立开关，未实现要明确标注。若启用 Hi-Z，"
          "旧深度剔除候选需由本帧深度复测补绘，测试高楼横移、切镜和瞬移无漏画。"
          "小规模测试验证采样真实计数和诊断隔离。",
          "overview", "quality"),
    _task("m4_low", "低空受限预算往返压测",
          "让真实渲染循环运行低空轨迹。初始近景工作集为 3×3 块，边缘裁剪，最多驻留 16 块，"
          "另设可执行的 CPU 和显存字节上限。相机从 (0,0) 到 (7,7) 再返回，沿对角线完成两次完整往返。"
          "轨迹和速度应保证实际预取、超预算驱逐和重新加载。区块独有纹理不可被永远保留，追踪其内容哈希、实际读盘字节、"
          "GPU 上传、最后一次 Fence 完成后的资源释放与再次上传，检查相邻区块引用的共享几何持续可用。"
          "逐帧记录缺块、等待、预算和相机块，结束后排空在途工作，报告峰值和回收后占用。"
          "验证低容量真实往返和不能满足预算时的失败路径，禁止仅记录逻辑卸载而不释放物理资源。",
          "evict_reload", "pressure"),
    _task("m4_bench", "统一高低空和冷暖帧时报告",
          REPORT_CONTRACTS["M4"] +
          "至少 120 个实测帧。cold 空进程缓存，warm 同进程预热，禁同步抓图和 GPU 验证。首帧另计，不清系统缓存。"
          "报告 P99 与 8.33ms 差距，列明 1080p、1440p 八种组合，缺样失败。",
          "report", "cache_modes"),
    _task("m5_diagnostics", "修复历史画面与诊断回归",
          "进入集成前集中处理基线的 M0 画面验证、KDL 定位和 UTF-8 日志问题，已有修复只加复核。"
          "保持原始三角形着色器不变，根据实际分辨率选取非对称的内部和背景像素，Y 翻转、颜色错误必须返回 VERIFICATION_FAILED。"
          "先完成真实像素与调试验证，再原子发布 PNG，任何失败保留上次正确文件。所有入口明确拒绝同时启用 GBV 和禁用 Debug Layer。"
          "监管进程取最多 2048 字节日志尾部时从合法 UTF-8 边界开始。KDL 语法错误按解析器实际跨度换算字节位置和 Unicode 行列。"
          "新增测试覆盖奇数宽高、发布失败、中文多字节截断和 CRLF。"
          "沿用外部变异及已有测试，不得调整其夹具和判断标准。",
          "png", "flags", "utf8", "kdl_span"),
    _task("m5_completeness", "补齐跨块快照和射线边界",
          "清理 M1 剩余的独立回归。射线先用数值稳定的办法归一化，求交与完整性检查共用方向，闭区间含起点和终点。"
          "跨块物体主块未加载时按实际查询范围补载，或返回 complete=false 及缺失主块。仅驻留远端无关块时，"
          "查询次块也要列出缺失主块，不能把所有查询都判为不完整。"
          "新快照持久化所需依赖，内联、公开接口、直接反序列化、独立 JSON 往返及构建缓存移走后结果一致。"
          "保留旧 SnapshotManifest 字面量与旧 JSON 兼容，旧快照全驻留无需回查，部分驻留确实无法恢复时显式报错。"
          "用同一射线不同量级、边界精确命中、远端和无关查询验证，独立回归与原 BVH 三项须同时继续通过。",
          "boundary", "remote_ref", "serde", "offline"),
    _task("m5_freeze", "冻结快照来源与重放依据",
          "发布阶段一并保存视图、整数 ID 映射、有效字段与来源、查询数据、构建和世界版本、固定种子、输入轨迹及提交日志。"
          "只在指定 tick 结束、全部请求产物完成后原子发布，禁止覆写已发布的同名快照。"
          "Worker 退出并移走 build_dir 后，保留期内仍能读取画面、查询和定位字段。"
          "当前源码变动后报告 source_stale，禁止用新源码或最新清单替换历史值。过期快照返回 SNAPSHOT_EXPIRED。"
          "在真实 Worker 中采集两个不同版本，移走缓存后对照同像素的两个来源。"
          "另在发布前终止进程，验证半成品不可查、旧结果仍完整，错误的 snapshot_id、view_id 组合或越界像素均明确失败。",
          "provenance", "immutable", "expired"),
    _task("m5_capture", "为历史快照追加机位",
          "新增 vectis_camera_capture 及相应 CLI 子命令。输入 snapshot_id、一个或多个机位、尺寸和通道，"
          "只使用该快照对应的已保留渲染状态，允许多次追加，保持原快照与已有视图不可变。"
          "可保留具备重建该状态能力的不可变资产包，显式管理引用、保留期及释放。追加成功后返回关联视图 ID、"
          "产物路径和相机参数，并能用 vectis_pick 解析新增视图。"
          "状态已释放时返回 RENDER_STATE_EXPIRED，提供按原版轨迹重放并创建新快照的入口。"
          "测试移动当前世界后继续采集原快照，确保不会改用最新版本。"
          "验证不同视图拾取同一实体、批量采集失败原子性、过期重放版本校验及原图保持不变。",
          "same_tick", "released", "atomic_batch"),
    _task("m5_contract", "补齐七项工具与批量查询",
          "按真实参数和默认值统一 CLI 与 stdio MCP 的校验、构建、会话、采集、拾取、空间查询和实体检查共七个工具。"
          "让 tools/list 的输入 Schema、错误码和实际实现一致，保持已有请求可用。扩展会话轨迹和采集步，"
          "支持同一快照多条件批量查询、按区块或字段筛选以及跨版本字段差异，新增有容差与支撑范围说明的浮空查询。"
          "保留精确盒体判定，对复杂网格将仅 AABB 相交标为候选，缺块禁止宣称无碰撞。"
          "用真实 JSON-RPC 连接检查所有工具可发现并执行，核验返回顺序、错误位置和 CLI 等价输出。"
          "覆盖未知参数、非法范围、过期和部分驻留，禁止把诊断日志写入协议标准输出。",
          "tools", "batch", "diff", "precision"),
    _task("m5_recovery", "取消、超时与同连接恢复",
          "让 MCP 在长时间构建、回放和采集期间仍能处理取消与健康检查。保留受监管 Worker 隔离，"
          "将请求 ID 与运行 ID 对应，分别处理超时、显式取消、异常退出和设备移除，返回结构化错误和可获得的 DRED 信息。"
          "仅清理本次未发布的暂存区和子进程，保证一个请求只发送一个最终响应，不能误杀相邻请求。"
          "使用现有发布前测试钩子和实际 MCP 子进程，先终止 Worker 验证 WORKER_EXITED，再在同一连接以新 run_id 成功重跑并核对逻辑哈希。"
          "另测超时、取消与提交同时发生时的清理行为，确认无假成功和残留进程。"
          "继续运行原 M1 的定位、跨区移动、全量对照、撤销和缺块用例。",
          "restart", "cancel", "timeout"),
    _task("m5_city", "执行城市编辑、定位与复验",
          REPORT_CONTRACTS["M5"] +
          "在副本用 Q 拾取 city_A，经 props_override 将 X 从 252 改为 260，太阳角改为 65、42。"
          "新旧块均更新，P 命中同一 ID，X 来自覆盖层，Z 来自基础层。与 city_B 沿 X 重叠 0.5 米。"
          "撤销问题字段，保留太阳改动，同机位与全量重烤对照。无环境变量时用小样例。提供 Agent 指引，关联 M4 报告，缺真实会话不得宣称全面通过。",
          "mcp_live", "evidence"),
]
