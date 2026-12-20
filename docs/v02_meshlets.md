# GPU 驱动的 Meshlet 剔除与虚拟几何分页

## 实时调试视图

运行 `vectis city view --world <场景.vworld> --mesh-shaders --hi-z`，可加 `--debug-view 8` 直接进入几何簇视图。也可用 `--virtual-geometry` 启用分页。主键盘和数字小键盘都能切换，按 `H` 隐藏或恢复 HUD。驾驶窗口也支持相同的数字键。

| 按键 | 显示内容 |
| --- | --- |
| 1 | 正常着色 |
| 2 | 实体 ID 伪彩色 |
| 3 | 基础色，含材质与实例颜色 |
| 4 | 世界空间法线，含法线贴图 |
| 5 | 对数线性深度，近亮远暗 |
| 6 | 实例的世界轴对齐包围盒，按场景深度遮挡。驾驶窗口叠加碰撞线 |
| 7 | 主绘制剔除后、像素深度测试前的片元计数，遵循单面、双面材质和透明裁剪。蓝 1、青 2、黄 3、橙 4–6、红 ≥7 |
| 8 | 需要实际启用 Mesh Shader。按实例和原始 Meshlet 序号着色，剔除后压实顺序变化不会改变颜色 |
| 9 | 启用自动层次时，青、蓝、紫、金、橙、粉分别表示 L0、L1、L2、L3、L4 和 L5 以上。其余模型沿用手工近远档颜色，灰色表示单档 |

按 7 时，主绘制使用片元计数着色器。开启 Hi-Z 后，索引和 Mesh Shader 两条路径都包含首轮可见实例与当帧复测恢复的实例。Mesh Shader 路径还执行与正常着色相同的簇级视锥与 Hi-Z 剔除。单面材质剔除背面，双面材质保留两面。每个通过透明裁剪的片元计数一次，遮挡物后方未被整簇剔除的三角形仍可贡献计数。热力图不测量实际 PBR 着色次数。

交互模式复用一组 RGB、深度和片元计数资源。只有按 7 时才清空并累加片元计数。切换时保留 Hi-Z 历史和驻留几何页，不读取整帧像素。为保证跨路径回归的可比性，离线 `city capture` 的 `fragments.u32` 继续统计实例视锥剔除与 LOD 选择后、Hi-Z 和簇剔除前的双面索引几何覆盖量。

在上述 `city view` 命令后加 `--hidden --smoke-frames 190 --cycle-debug` 可复测每帧切换时的帧间隔。不要同时指定 `--debug-view`。输出的 `channel_ms` 统计第 10 帧之后的窗口绘制间隔，排除启动和测试调整窗口尺寸的阶段。该模式关闭垂直同步，不测键盘到屏幕的端到端延迟。

## 自动多级 Cluster LOD

`city view` 和 `city capture` 可加 `--cluster-lod`，自动请求 Mesh Shader。默认 `--lod-error 2` 表示目标投影误差 2 像素，设为 0 强制使用簇的原始层。可与 `--hi-z`、`--virtual-geometry` 一起用，单独开启无需提供 `lods.json`。

```powershell
.\target\release\vectis.exe city view --world out/ue_city/junction.vworld --build-dir out/ue_city/junction_bake --eye 320,3,352 --target 304,11,323 --fov 59 --cpu-budget 4294967296 --gpu-budget 1610612736 --mesh-budget 201326592 --virtual-geometry --hi-z --cluster-lod --debug-view 9
```

视口按 `[` 减半误差、`]` 加倍误差、`0` 在原始层和启动阈值之间切换。按 `1` 检查实际着色，按 `7` 看过度绘制。误差值为选级估计，无法保证任何两张图的像素差上限。

1. [层次生成器](../crates/vectis-baker/src/cluster_lod.rs)用 Rust `meshopt 0.7` 的 `build_meshlets` 在各 primitive 内分簇。每簇最多 64 个三角形，VMS2 最多 60 个顶点，带 RGBA8 顶点色的 VMS3 最多 59 个。用 `partition_clusters_with_positions` 将相邻组按约 4 组一批合并。
2. `simplify_with_attributes_and_locks` 每轮目标约为原三角形的一半，考虑法线、两套 UV 和顶点色。按位置建立邻接，但保留各顶点自己的属性。若子网格中至少 1/8 的顶点是相同位置的额外副本，允许恰好成对且方向相反的接缝两侧同步折叠。按原始顶点 ID 锁定未配对边和非流形边，简化后逐边核对。拒绝退化面和边界变化。通常至少减面 25%，密集接缝的组若同时减少 Meshlet 数量，可放宽到 12.5%。重新分簇，最多做 8 轮。每个替换组共享包围球、累积误差与父组判定，允许同一模型不同区域选不同层。同一几何的所有近远绑定按材质槽取并集。任意绑定使用 MASK 或 BLEND 的槽只分簇，保留原三角形，其余槽仍可简化。如果整份几何都受保护或没有生成替换组，则沿用原始页链。
3. [派生缓存](../crates/vectis-cli/src/cluster_cache.rs)首次加载在构建目录的 `shared/cluster_lod/` 生成索引，内容页复用 `shared/meshlets/`。不改世界清单。v4 索引按源页链、逐槽保护标记和生成器版本区分，记录同组首簇、页包围盒和记录数。暖启动只校验元数据，读取实际页时再校验内容哈希、长度和局部索引。
4. 关闭虚拟分页时，GPU 放大着色器逐节点检查自身误差是否达标、父组是否超标。透视下使用包围球最近深度和实例最大缩放，跨近裁面时保留细节。Hi-Z 深度预绘和主绘制使用相同选级，避免用原始轮廓遮挡简化后的空隙。阴影及 DXR 几何仍沿用原有路径。

## Vice City 核心区分组 LOD

[核心区查看器](../examples/vice_city/README.md#核心区) 使用同一简化器，保留原始顶点缓冲。[离线处理](../crates/vectis-cli/examples/core_city/lod.rs) 按材质绑定起点共享几何。每个簇保存局部包围盒、原始顶点索引和局部三角形。用原始位置和属性进行简化，MASK、BLEND 只分簇。索引记录不复制顶点，允许减面至少 1/16 且簇数不增加的替换组。外边界和退化面检查与 VMS 一致。根簇和选级数据常驻，细节按 64 KiB 页加载。

2026-12-20 本机样本覆盖 7,108 个网格和 56,704 个实例。调整前后，可切换的独立叶簇从 801,050 增至 923,014，总数 1,403,616，其中 222,087 个受材质保护。按实例展开的可切换叶簇从 2,877,588 增至 3,211,403，总数 4,452,446。展开计数反映重复摆放，不代表屏幕覆盖率。整表从 979 MiB 增至 1,086 MiB，分页的常驻部分从 489 MiB 降至 488 MiB，细节文件从 11,859 页增加到 13,605 页。

RTX 5080，1920 × 1080。以下为 F9 视图在相同机位、Hi-Z 和几何流送均开启、收敛后无缺页和回退时的主绘制 `mesh.triangles`。两组均关闭额外的阴影 LOD。这里没有统计阴影绘制，也不据此推算帧率。

| 机位 | 锁定原始层 | 自动 2 px | 减少 | 2 px 请求细节页 |
| --- | ---: | ---: | ---: | ---: |
| 斜俯视 | 93,654,191 | 54,629,440 | 41.67% | 1,244 |
| 商业街 | 2,141,954 | 1,410,667 | 34.14% | 1,144 |
| 办公区 | 5,820,436 | 3,539,545 | 39.19% | 923 |
| 高楼区 | 20,607,068 | 12,348,472 | 40.08% | 1,176 |
| 全景俯视 | 158,365,964 | 90,922,108 | 42.59% | 1,187 |

复测时请用新的目录。`--lod-walk` 会记录 201 帧实际 GPU 层级分布。另用 [verify_lod.py](../tools/packed_city/verify_lod.py) 在同一组实例上复算投影误差，统计起点和前进 32 米时球心都在视锥内、起点已选中且跨过细化阈值的父组。本次为 427 个实例上的 632 个组。该计算在遮挡剔除前进行。实际可见簇数还受 Hi-Z 历史影响。

```powershell
$dir = 'out/vice_preview/vectis_lod/check-core-01'
$env:VECTIS_PACKED_SHADOW_LOD = '0'
.\examples\vice_city\view_core.cmd --debug-view 9 --lod-error 0 --capture "$dir/zero"
.\examples\vice_city\view_core.cmd --debug-view 9 --lod-error 2 --capture "$dir/auto"
Remove-Item Env:VECTIS_PACKED_SHADOW_LOD
.\examples\vice_city\view_core.cmd --preset 4 --width 1920 --height 1080 --lod-walk "$dir/walk"
python -B tools/packed_city/verify_lod.py out/vice_preview/city/road "$dir/zero" "$dir/auto" "$dir/walk"
```

## 在同一机位对照两种路径

在 Windows 仓库根目录使用 PowerShell。选择尚未生成过的输出目录。以下示例使用高密度街区的街景机位，另外两个机位在生成目录的 `tracks/arcade.json`。

```powershell
cargo build --release --locked --workspace --bins
$v = './target/release/vectis.exe'
& $v --list-adapters --probe
& $v city generate --arcade --instances 10000 --out out/mesh-city
$shot = @('city', 'capture', '--world', 'out/mesh-city/world.vworld',
    '--eye', '1027,5,950', '--target', '1019,14,995', '--fov', '55', '--channels', 'all')
& $v @shot --out out/mesh-reference --reference
& $v @shot --out out/mesh-paged --virtual-geometry --hi-z --mesh-budget 16777216
Get-FileHash out/mesh-reference/entity_id.u32, out/mesh-paged/entity_id.u32
(Get-Content out/mesh-paged/report.json -Raw | ConvertFrom-Json).draws.mesh
```

- `--mesh-shaders` 尝试在主视图用放大着色器和网格着色器绘制。常驻集合中的模型同时加载近、远两档 Meshlet。
- `--mesh-shaders --hi-z` 在实例剔除后，对每个 Meshlet 额外测试当帧深度。实例的两阶段 Hi-Z 和簇剔除共用一份深度金字塔。
- `--virtual-geometry` 包含上述开关，并按投影尺寸请求细节页。`--mesh-budget` 指定这些页及粗层级页的总预算，单位为字节，默认 16 MiB。
- `--reference` 使用 CPU 可见集和索引绘制。设备缺少 Mesh Shader 支持、旧版世界没有 Meshlet，或请求仅含线框和过度绘制时，查看 `report.json` 的 `path` 了解实际路径和回退原因。
- 对照同一 LOD 时先检查 `fallback_instances` 和 `debug_messages`，然后核对实体 ID、深度和 RGB。若预算迫使模型退到粗层级，轮廓和像素可能变化，实体的持久 ID 保持不变。

## 资产和绘制

[烘焙器](../crates/vectis-baker/src/meshlet.rs)按几何哈希和 LOD 处理网格，保持每个 primitive 的三角形顺序、绕序和局部材质槽。当前 `VMS2` 每簇最多 60 个顶点和 64 个三角形，顶点步长 60 字节。渲染器兼容旧版 `VMS1` 的 64 顶点和 36 字节步长。每条记录占 4096 字节，包含局部 AABB、计数、顶点、压缩为 3 字节并补齐到 4 字节的局部索引，以及末尾的格式标记。每页容纳 16 条记录，末页按实际条数保存。

`meshlet_page` 依赖将 `<几何哈希>.<页号>` 映射到 `shared/meshlets/<内容哈希>.vpage`，重烤时复用相同内容的页。多个 glTF 资产可共享同一份几何，各实例在着色时用自己的材质绑定表查询贴图。读页时核验哈希、格式、计数和局部索引。

## GPU 驱动的簇剔除

1. 实例剔除和 LOD 选择仍生成索引命令，供深度预绘、诊断和参考路径使用。`mesh_args` 计算通道从可见命令生成独立的 20 字节间接命令，包含实例槽、选中的 LOD 和三个调度维度。启用 Hi-Z 时分别消费首轮命令和当帧复测恢复的命令。
2. [DX12 后端](../crates/vectis-rhi-dx12/src/city/mesh.rs)通过 `ExecuteIndirect` 按 GPU 计数调用 `DispatchMesh`。每个放大着色器工作组处理 32 个簇。每个 LOD 的调度上限为 65,535 组，实际可用数量仍受页预算和描述符堆容量限制。
3. [放大着色器](../shaders/mesh.hlsli)先将各簇的局部包围盒按实例旋转和缩放变换，测试视锥。开启 Hi-Z 后，再用保守扩展的世界轴对齐包围盒查询当帧深度金字塔。部分越出视口时只检查屏内矩形，跨近远裁面或深度不足时保留该簇。用 32 位掩码按原序压实可见簇，只有存活的簇启动网格着色器。
4. [太阳阴影](../shaders/shadows.hlsli)仍采用索引绘制。沿阴影方向检验投影能否触及视锥侧面以内的接收点，保留屏外投影物。外层级联跳过完全落在前一级非混合区域内的重复绘制，预留法线偏移和 PCF / PCSS 滤波范围。

## 按需流送与自顶向下遍历

启用 `--cluster-lod --virtual-geometry` 且场景没有手工近远档时，走[按需流送](../crates/vectis-rhi-dx12/src/city/mesh/stream.rs)。只用 `--cluster-lod` 可对照原来的整链驻留。具有手工近远档的场景保留原有整实例切换策略。

1. 烘焙时按广度优先重排，根簇在前，同父的各替换组连续。一个组可跨多个 64 KiB 页，每页容纳 16 个 4 KiB 簇。可见性和细节选择以组为单位，磁盘读取、显存分配和回收以页为单位。
2. CPU 按实例自顶向下遍历，包围球离开视锥或误差达标就停止下降。对没有层次的网格以及同页连续的固定根簇，以变换后的页包围盒筛除屏外页。固定根簇的批次不跨页，也不跨过可替换的组。GPU 只遍历提交的簇清单，继续执行实例剔除、当帧 Hi-Z、簇级视锥测试与间接绘制。主绘制和深度预绘共用一份选择结果。
3. 先确保可见根组和无简化替代的可见页驻留。其余按树深、投影误差排序，先覆盖粗层。只有可见子组的全部必要页都齐备才替换父组。相机移动或预算紧张时可退回完整父组。若预算连可见保底页都容不下，会报告所需字节。旧帧占用页时先等待对应队列，防止覆盖在用的资源。
4. 默认文件后端在专用线程预读细节，每批最多 16 页。交互视口中，如果网格预算能容纳已加载单元引用的全部几何页，首次加载会预置各方向的根页。细节按需读取，后台线程可以在这个预算内提前创建独立上传缓冲，由提交线程发布描述符。离开视野的页可复用，退出活动单元后再根据帧引用回收。若工作集超过预算，恢复按当前视野加载保底页和仅在 CPU 预读细节的路径。此时保底页不足仍需同步等待，细节页的分配按约 0.8 ms 软限额分帧执行，单次分配无法中断。捕获和固定机位多通道截图会等待预算内的细节页。相机、误差、场景版本和预算不变且已收敛时可直接复用上帧选择。
5. 视口 JSON 中 `mesh` 给出最后一帧，`cluster_stream` 给出整个回放的计数。后者的 `visited_groups / total_groups` 仅对重新遍历的帧累计，`reused_cuts` 另计直接复用的帧。同页连续固定根簇的合并测试按一次访问计。`resident_bytes` 包括为后台创建的上传缓冲预留的页，每批最多 1 MiB。

### 转向回放计时

同时使用 `--play`、`--smoke-frames` 和 `--frame-trace <新文件.json>` 可以保持原分辨率、正常异步流送和当前显示通道，取消短测的自动缩放和切换通道。回放结束后才写文件。每条记录包含同一提交帧的 `step_ms`（从开始绘制到完成场景流送）、`submit_ms`（CPU 调用渲染器到提交返回）、`present_ms`、`draw_ms`（进入绘制到提交显示返回）和按帧号匹配的 `gpu_ms`。CPU 与 GPU 可能并行，不应相加。`vt` 依次为容量、驻留、请求和缺页数，来自最近完成的反馈，可能滞后数帧。`mesh` 包含当帧几何页上传和回收计数。隐藏窗口回放不等待显示器刷新，计时不包括两次绘制之间的消息循环。

## 驻留和性能统计

[缓存](../crates/vectis-rhi-dx12/src/city/mesh.rs)以页为单位读取、分配和回收。手工近远档以整个实例为单位，使用 `lod_pixels` 和投影尺寸比较。粗层级随已加载的场景驻留，没有远景模型的资产保留原模型。手工近远档和自定义页源的实时模式每帧最多同步读取四个新细节页。捕获模式按预算一次加载选中的模型。细节页尚未齐备时，同一实例的所有集群统一使用粗层级，以免出现拼接空洞。预算无法容纳必要的粗层级时，渲染器返回错误。

读取时先检查页预算，再由录制线程和最多四个可复用的工作线程并行读取、校验并创建独立的资源。录制线程等到本批操作完成后，按请求顺序发布描述符。并行度不会增大每帧的细节页限额。页表内容一致时多帧共享同一份只读缓冲，只有上一次使用它的帧都已完成后才能覆盖。

`draws.mesh` 中的帧统计按以下口径记录。

| 指标 | 含义 |
| --- | --- |
| `meshlets`、`culled`、`triangles` | 完成实例和簇层次选择后的候选簇数、剔除总数和主视图提交的三角形数（背面剔除前）。实际网格工作组数为 `meshlets - culled` |
| `occluded_meshlets` | `culled` 中被当帧 Hi-Z 剔除的簇数。视锥剔除数为 `culled - occluded_meshlets`。视口 HUD 的 `Rejected` 行分别显示两项 |
| `lod_histogram`、`lod_skipped` | 已通过视锥和遮挡测试的层次簇数（L0 至 L4、L5 以上，排除只有单档的独立根簇），以及本次选级跳过的节点数 |
| `lod_changes` | 仅在按需流送的 9 号视图统计。按实例槽和父组比较连续帧实际提交的选择，分别计变细和变粗的组数。进入或离开视锥不计，场景实例集合更新时重置。统计点在 GPU Hi-Z 前，包含页到达或回退导致的切换 |
| `backfaces` | 网格着色器提前剔除的确定背向三角形数，临界和跨屏情况另由像素着色器按材质处理 |
| `traversal_groups`、`hierarchy_groups` | 实际访问组数、可见实例的总层次组数。直接复用时访问数为零 |
| `requested_pages`、`required_pages`、`missing_pages` | 包含中间层的目标页、保底页、未到位页。跨实例同一页只计一次 |
| `fallback_groups`、`page_table_bytes` | 子组未到齐时使用的父组数、当前活动间接表字节数 |
| `fallback_instances` | 视锥内请求近景但仍使用粗层级的实例数，在 Hi-Z 剔除前统计 |
| `uploads`、`evictions`、`reuploads` | 本帧新分配的页数、实际释放的页数、其中曾释放后再次读入的页数。重新读入也计入上传 |
| `read_bytes` | 页文件实际读取的字节数，末页可小于 64 KiB |
| `resident_bytes`、`pending_bytes`、`budget` | 按每页 64 KiB 对齐的实际分配量、其中等待 GPU 完成的字节数和总预算 |

每个页使用独立的 GPU 可读上传堆资源。三个帧槽各自持有页表和所需页的引用，直到该槽的 Fence 完成。清空场景并排空队列后可用 `Renderer::mesh_bytes()` 检查页分配是否归零。上表的页预算单独记账。逐帧页表、既有索引场景、阴影与 Hi-Z 附件及 DXR 加速结构均在其范围之外。阴影、离线过度绘制和参考绘制仍使用索引几何。

## 复验

按整链驻留时，City Sample 路口在 RTX 5080 上实测，325 份独立几何有 190 份生成了多级簇，最高到 L4。其余模型保留原有页链。固定机位、Hi-Z 开启、1621 × 913 的主视图统计如下，列中的三角形数包含网格着色器随后剔除的背面。

| 目标误差 | 提交三角形 | 层次簇 L0 / L1 / L2 / L3 / L4 | 页驻留 |
| --- | ---: | --- | ---: |
| 0 px | 1,347,900 | 21,699 / 0 / 0 / 0 / 0 | 96 MiB |
| 2 px | 1,251,698 | 18,595 / 1,731 / 151 / 24 / 0 | 96 MiB |
| 16 px（观察用） | 1,141,223 | 14,309 / 4,531 / 580 / 45 / 16 | 96 MiB |

47 米移动回放共 360 帧，逐帧切换 9 个视图，跳过前 10 帧后的帧间隔为 P50 2.20 ms、P95 3.32 ms、P99 4.74 ms。此项仅测该机位路径的窗口绘制间隔。另在 [平面网格回归](../crates/vectis-cli/src/cluster_cache/gpu_test.rs) 中，七个机位的实体 ID 和深度均与索引路径逐字节相同，三角形数依次为 2048、1248、624、312、624、1248、2048。

```powershell
cargo test --locked -p vectis-baker --lib -- m6_meshlet_roundtrip cluster_lod
cargo test --locked -p vectis-cli --bin vectis -- cluster_cache --nocapture
cargo test --locked -p vectis-rhi-dx12 --test material_faces
cargo test --locked -p vectis-rhi-dx12 --test m3_gpu -- m4_hiz live_heat
cargo test --locked -p vectis-rhi-dx12 --test m7_mesh -- --nocapture
```

[硬件测试](../crates/vectis-rhi-dx12/tests/m7_mesh.rs)启用 DX12 Debug Layer 和 GPU 验证，核对同机位画面、六个连续移动机位、不同材质的共享几何、等数量实例替换、强制低预算、飞远后返回、在途页和清空场景后的回收。无支持设备时输出未覆盖提示。

RTX 5080 上，测试建筑使用 69 个 VMS2 簇，视锥剔除 25 个，输出 1,320 个三角形。启用 Hi-Z 后额外剔除 4 个簇，输出 1,200 个三角形。64 KiB 预算下仅保留粗层级，恢复预算并完成一次远近往返后重新读取 5 个细节页，共 282,624 字节。
