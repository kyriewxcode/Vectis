# 静态城区预览

`core_city` 使用 Vectis 的 DX12 渲染器。默认按需加载 Meshlet 细节页，保留原始顶点、索引、根簇和误差层级。纹理独立使用 VT 或预选精度。这个预览没有世界分区流送、物理、交通或游戏脚本。普通 `.vworld` 场景的高清贴图接入见 [HD 贴图说明](../../docs/hd_textures.md)。

## 打包和启动

需要 Windows、DX12、项目使用的 DXC、Rust 和 Python 3.11 或以上。以下 PowerShell 命令从仓库根目录执行。请把 `$source` 设为本地输入文件，并为每次不同的导出使用独立目录。

```powershell
python -m pip install numpy Pillow ispc_texcomp==1.0.1
$source = 'D:\assets\city.gltf'
$pack = 'out\packed_city'
python tools/packed_city/geometry.py $source $pack --focus -125 4 -308 --focus 37 4 28
python tools/packed_city/texture_pack.py $source $pack
python tools/packed_city/resident.py $pack --budget-mib 2510

cargo build --release --no-default-features -p vectis-cli --example core_city
$viewer = '.\target\release\examples\core_city.exe'
$env:VECTIS_VT_MIB = '256'
& $viewer $pack --smoke --debug
& $viewer $pack --capture "$pack\shots-01"
& $viewer $pack
Remove-Item Env:VECTIS_VT_MIB
```

- `--focus X Y Z` 可重复指定优先保留高清贴图的位置。省略时使用世界包围盒中心。调整焦点后需要重跑几何和驻留步骤，无需重新压缩。
- `--uv0-scale 材质索引 U V` 仅调整指定材质使用的第一套 UV。默认沿用导出比例。请将人工调节版另存并与原版同机位对照。
- `texture_pack.py --dds-dir 目录` 可以复用同一份导出的 BC7 DDS。目录下应有 `srgb` 和 `linear` 子目录，文件名与 PNG 同名。只校验 DDS 结构、尺寸和格式，复用前应确认缓存对应相同的图片内容。
- 启用 VT 时直接使用 `texture_pack.py` 生成的 `textures.json` 和完整 BC7 mip 链，可跳过 `resident.py`。文件应位于索引的目录树内，复用的 DDS 也可放在相邻的 `hd_bc/`。默认读取几何目录下的索引。若多个 UV 版本共用相同顺序的贴图，可用 `VECTIS_VT_INDEX` 指定索引文件。
- 直接运行查看器且未设置 `VECTIS_VT_MIB` 或将其设为 0 时读取 `textures.bin`。只有这条路径受 `resident.py --budget-mib` 和焦点影响，按 64 KiB 对齐估算显存。查看器的场景预算 `--budget-mib` 默认 6550，还要为帧缓冲及其他应用留出显存。
- 查看器从本地受信任的目录读取 `geometry.json`、`vertices.bin`、`indices.bin`、`bindings.bin`、`instances.bin` 和 `materials.bin`。请使用同一份输入和对应版本的工具生成全部文件。运行前清除已设置的 `VECTIS_HD_MANIFEST`。
- `--capture` 默认将原五个机位的 1920×1080 原图与统计写到新的空目录。`--preset 6 --capture <目录>` 单独导出河岸。启用 VT 时每个机位另存 `vt.json`。RGB 捕获校验 CPU 和 GPU 的可见集合与间接绘制容量。`--smoke` 以隐藏窗口实际呈现各个机位，启用 VT 后会等待页面加载或缓存饱和。需要调试层时加 `--debug`。
- `VECTIS_PACKED_DETAIL_UV` 可指定可选的 [JSON 材质表](../../examples/vice_city/core_detail_uv.json)。每项记录材质索引 `material` 和打包前的底色、法线贴图索引 `base`、`normal`。只有两项贴图索引都匹配时才会将这两个槽切到 UV1，错配时报错。使用前应检查所有引用该材质的图元都有适于平铺的 `TEXCOORD_1`。默认沿用原 UV 选择，Vice City 核心区脚本单独启用。

## 虚拟几何体

默认先校验或构建 `cluster-lod.bin`。每个材质绑定范围的实例共享一次分簇和简化结果，MASK 和 BLEND 材质保留叶簇。流送缓存包含以下三个文件。

- `cluster-lod.vg-bin` 保存常驻根簇、所有节点的包围球和简化误差。
- `cluster-lod.vg-pages` 按父节点误差降序存放 64 KiB 的细节页。相同切换误差的子簇跨页时，最后一页到达前使用父簇，避免只显示部分子簇。
- `cluster-lod.vg-json` 记录每个共享网格的根簇数、页范围、误差和来源校验信息。

比较烘焙器改动时，先把旧的 `cluster-lod.bin` 与 `cluster-lod.json` 复制到另一个目录。对同一个场景包执行 `python -B tools/packed_city/compare_lod.py <旧目录> <新目录> --pack <场景包>`。脚本检查节点边界、父组、误差和原始三角形总数，按实例展开统计固定簇和最粗层。该统计在摄像机剔除前计算。比较两份实际流送截图可以使用 `python -B tools/packed_city/compare_vg.py <旧截图目录> <新截图目录> --streaming-baseline --require-streaming`。

打包场景默认开启双阶段亚像素剔除。`VECTIS_PACKED_SUBPIXEL=0` 可关闭两阶段。主视图中，`mesh.subpixel_meshlets` 是 `mesh.culled` 中提前剔除的整簇，`mesh.triangles` 统计余下的三角形，送往光栅器的数量等于 `mesh.triangles - mesh.backfaces - mesh.subpixel`。阴影、透明物体和深度预绘不计入该数。

CPU 按视锥内各实例的最大投影误差估算共享网格的页需求。GPU 按实例选级，并执行簇级视锥和 Hi-Z 测试。交互视口每批异步读入最多 32 页。捕获会等待选中的细节页到位。原始几何仍服务于透明、阴影和索引回退，完整几何的占用不会降到页池大小。另设的 `--mesh-budget-mib` 默认 1024 MiB，限制细节页缓存。预算不足时保留父簇。要求 0 像素误差时必须能装下视野所需的所有细节页。

`--resident-lod` 用同一套分簇结果完整驻留。`--indexed` 绕过分簇，设备不支持 Mesh Shader 时也使用索引渲染。近景阴影保留原始索引，远处级联可按阴影纹素误差使用根簇索引。将环境变量 `VECTIS_PACKED_SHADOW_LOD` 设为 `0` 可禁用这项优化。

```powershell
& $viewer $pack --prepare-only
& $viewer $pack --smoke --profile-frames 32 --width 1920 --height 1080
& $viewer $pack --indexed --capture "$pack\indexed"
& $viewer $pack --capture "$pack\streamed"
python tools/packed_city/compare_vg.py "$pack\indexed" "$pack\streamed" --require-streaming
```

`--profile-frames` 在隐藏窗口关闭垂直同步，预热并等待两个页池稳定后，每个机位向标准输出写一行 JSON，包含计时段吞吐量、GPU 中位数、P95 和末帧数据。`--preset` 可限定单机位。对比脚本核对相机和图像，读取 `mesh.triangles` 作为主视图 Mesh Shader 提交量。`triangles` 和 `occlusion.triangles` 分别是视锥剔除和实例 Hi-Z 后的原始三角形计数，不包含簇级简化。

## 核心区太阳阴影

打包场景默认使用四级虚拟阴影贴图。设置环境变量 `VECTIS_VSM=0` 可切回 CSM。阴影使用独立的 4096 × 4096 深度图集。计数器 `vsm` 记录每帧请求、重画、替换、驻留的页数，以及更新矩形、绘制和三角形数。阴影页未命中时在使用前同步录制补页命令，无需回读 GPU 请求。

`--smoke --profile-frames 32` 的 `entry` 记录每次切机位的第一个 GPU 样本。`warm_vsm_updates` 汇总随后预热完成的计时段内重画的页数。`--lod-walk <目录> --walk-rgb` 复用原往返路线，输出真实着色画面和每帧的阴影计时。`compare_vsm.py` 可比较固定机位、暖帧和移动画面，见[实测数据与复现步骤](../../docs/virtual_sun_shadows.md)。

## 视口

HUD 读取同一条 DX12 直接队列已完成的时间戳。GPU 是这一帧从首个渲染阶段开始到末个阶段结束的跨度，可能包含 GPU 调度等待。Frame 是相邻两帧末尾的时间差，还包含中间的提交空档。fps 取 1000 除以 Frame（毫秒），表示渲染完成速率，不能用来推断显示器实际刷新率。首帧或帧号不连续时显示 `--`，这类样本不计入曲线分位数。比较持续性能时使用上面的 `--profile-frames`，它按整段实测时间计算吞吐量。

按 1 到 6 切换斜俯视、商业街、办公区、高楼区、俯视和河岸。预设针对中心位于原点、边长约 1 km 的示例区域。按住鼠标左键转向，WASD 移动，Q 下降，E 上升，Shift 加速，Esc 退出。F1 到 F7 分别选择 RGB、实体 ID、底色、法线、深度、包围盒和过度绘制。F8 查看 Meshlet，F9 查看 LOD，F10 查看纹素密度。按 `[` / `]` 减半或加倍 LOD 屏幕误差，按 `0` 在锁定全精度和自动选级间切换。G 切换详细 HUD 和曲线，H 显隐。窗口有焦点且 HUD 可见时持续刷新。隐藏面板后，在静止且几何和贴图都加载稳定时停止重绘。

## 材质检查

```powershell
python -B tools/packed_city/audit_materials.py $pack out/material-audit --index "$pack/textures.json"
python -B tools/packed_city/test_audit_materials.py
$env:VECTIS_MATERIAL_AUDIT = "$PWD/out/material-audit/audit.json"
& $viewer $pack --inspect 42 --debug-view 10
```

可加 `--profile <json>` 传入查看器启用的 UV 覆盖表。检查程序直接读取打包后的半精度 UV、实例缩放及每个材质的底色槽。按面积等效密度 `sqrt(贴图宽 × 高 × UV 三角形面积 / 世界三角形面积)` 分组，另列长短轴比超过 8 的拉伸面积。面积包含多次实例化、重叠和不可见表面。F10 以当前画面的导数计算同一指标，LOD 简化和屏幕导数可使局部结果略有差异。报告检查 VT 源文件是否存在、mip 长度和 DDS 头，无法判断每张图的美术内容、贴图通道语义或所有视角的接缝。详情见 [Vice City 检查示例](../../examples/vice_city/README.md#检查其他材质)。

## 输入和渲染边界

- 单场景、索引三角形、纯平移根节点 0、直接挂载带正缩放的 TRS 网格实例。外部本地二进制缓冲和 PNG，纹理尺寸为 4 至 16384 的二次幂。采样为线性、三线性 mip、重复寻址。无蒙皮、动画和 glTF 扩展。
- 每顶点 32 字节。保留浮点位置，压缩法线和切线，UV0 和 UV1 使用半精度，顶点色支持归一化 RGBA8。每网格最多 4096 个图元，顶点和索引缓冲各自须小于 4 GiB。
- 支持 OPAQUE、MASK 和按实例排序的 BLEND。相交透明面可能存在排序误差。采用光栅阴影，打包路径不启用 DXR 或 RTAO。默认保留所有导出的物件，包括独立的悬空物件和缺少配套水面着色器的水下植被。
