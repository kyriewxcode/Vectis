# V0.2 几何管线与分页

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
& $v @shot --out out/mesh-paged --virtual-geometry --mesh-budget 16777216
Get-FileHash out/mesh-reference/entity_id.u32, out/mesh-paged/entity_id.u32
(Get-Content out/mesh-paged/report.json -Raw | ConvertFrom-Json).draws.mesh
```

- `--mesh-shaders` 尝试在主视图用放大着色器和网格着色器绘制。常驻集合中的模型同时加载近、远两档 Meshlet。
- `--virtual-geometry` 包含上述开关，并按投影尺寸请求细节页。`--mesh-budget` 指定这些页及粗层级页的总预算，单位为字节，默认 16 MiB。
- `--reference` 使用 CPU 可见集和索引绘制。设备缺少 Mesh Shader 支持、旧版世界没有 Meshlet，或请求仅含线框和过度绘制时，查看 `report.json` 的 `path` 了解实际路径和回退原因。
- 对照同一 LOD 时先检查 `fallback_instances` 和 `debug_messages`，然后核对实体 ID、深度和 RGB。若预算迫使模型退到粗层级，轮廓和像素可能变化，实体的持久 ID 保持不变。

## 资产和绘制

[烘焙器](../crates/vectis-baker/src/meshlet.rs)按几何哈希和 LOD 处理网格，保持每个 primitive 的三角形顺序、绕序和局部材质槽。单个 Meshlet 最多容纳 64 个顶点和 64 个三角形。每条记录占 4096 字节，包含局部 AABB、顶点和三角形计数、36 字节步长的顶点、压缩为 3 个字节并补齐到 4 字节的局部索引，以及末尾的 `VMS1` 格式标记。每页容纳 16 条记录，末页按实际条数保存。

`meshlet_page` 依赖将 `<几何哈希>.<页号>` 映射到 `shared/meshlets/<内容哈希>.vpage`，重烤时复用相同内容的页。多个 glTF 资产可共享同一份几何，各实例在着色时用自己的材质绑定表查询贴图。读页时核验哈希、格式、计数和局部索引。

[网格着色器](../shaders/mesh.hlsli)复用实例剔除后的命令流。启用 Hi-Z 时分别消费第一轮可见命令和当帧复测补绘命令。放大着色器为每个选中实例的每个集群发出一个工作组。网格着色器把集群 AABB 变换到相机相对空间，剔除视锥外集群，并与索引管线共用顶点变换和像素着色。单个 LOD 最多支持 65,535 个集群。

## 驻留和性能统计

[缓存](../crates/vectis-rhi-dx12/src/city/mesh.rs)以页为单位读取、分配和回收。LOD 选择以整个实例为单位，使用 `lod_pixels` 和投影尺寸比较。粗层级随已加载的场景驻留，没有远景模型的资产保留原模型。实时模式每帧最多同步读取四个新细节页。捕获模式按预算一次加载选中的模型。细节页尚未齐备时，同一实例的所有集群统一使用粗层级，以免出现拼接空洞。预算无法容纳必要的粗层级时，渲染器返回错误。

读取时先检查页预算，再由录制线程和最多四个可复用的工作线程并行读取、校验并创建独立的资源。录制线程等到本批操作完成后，按请求顺序发布描述符。并行度不会增大每帧的细节页限额。页表内容一致时多帧共享同一份只读缓冲，只有上一次使用它的帧都已完成后才能覆盖。

`draws.mesh` 中的帧统计按以下口径记录。

| 指标 | 含义 |
| --- | --- |
| `meshlets`、`culled`、`triangles` | GPU 收到的集群数、集群视锥剔除数和剔除后实际输出的三角形数 |
| `fallback_instances` | 视锥内请求近景但仍使用粗层级的实例数，在 Hi-Z 剔除前统计 |
| `uploads`、`evictions`、`reuploads` | 本帧新分配的页数、实际释放的页数、其中曾释放后再次读入的页数。重新读入也计入上传 |
| `read_bytes` | 页文件实际读取的字节数，末页可小于 64 KiB |
| `resident_bytes`、`pending_bytes`、`budget` | 按每页 64 KiB 对齐的实际分配量、其中等待 GPU 完成的字节数和总预算 |

每个页使用独立的 GPU 可读上传堆资源。三个帧槽各自持有页表和所需页的引用，直到该槽的 Fence 完成。清空场景并排空队列后可用 `Renderer::mesh_bytes()` 检查页分配是否归零。上表的页预算单独记账。逐帧页表、既有索引场景、阴影与 Hi-Z 附件及 DXR 加速结构均在其范围之外。阴影、Hi-Z 深度预绘、过度绘制诊断及参考绘制仍使用索引几何。

## 复验

```powershell
cargo test --locked -p vectis-baker --lib m6_meshlet_roundtrip
cargo test --locked -p vectis-rhi-dx12 --test m7_mesh -- --nocapture
```

[硬件测试](../crates/vectis-rhi-dx12/tests/m7_mesh.rs)启用 DX12 Debug Layer 和 GPU 验证，核对同机位画面、不同材质的共享几何、强制低预算、飞远后返回、在途页和清空场景后的回收。无支持设备时输出未覆盖提示。RTX 5080 实测的单个高密度建筑有 65 个集群，其中 21 个被剔除，绘制 1,408 个三角形。64 KiB 预算下仅保留粗层级，恢复预算并完成一次远近往返后重新读取 5 个细节页，共 266,240 字节。
