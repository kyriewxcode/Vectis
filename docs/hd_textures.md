# DX12 城市场景的高清 BC7 贴图

已有烘焙场景可以通过环境变量加载另一套分辨率更高的 DDS。渲染器仍用原贴图的内容哈希绑定材质。开启 VT 的流送视口直接从版本目录里的 `assets.json` 取贴图标识和色彩空间，跳过旧版 `.vtex` 和 `.rgba8` 的读取与校验。其他路径仍可能读取这些文件，请保留它们。

本文的高清清单适用于 `.vworld` 场景。[静态城区预览](../tools/packed_city/README.md)使用独立的 `textures.json` 或固定精度的 `textures.bin`，运行时请清除 `VECTIS_HD_MANIFEST`。

## 启用和关闭

假设场景目录为 `D:\assets\district`，DDS 放在 `D:\assets\hd_bc`，在 PowerShell 中运行以下命令。示例将 GPU 和 CPU 预算各设为 6 GiB，请按场景和设备调整。

```powershell
$scene = 'D:\assets\district'
$env:VECTIS_HD_MANIFEST = "$scene\hd_map.txt"
vectis city view --world "$scene\core.vworld" --build-dir "$scene\bake" --gpu-budget 6442450944 --cpu-budget 6442450944
```

- `VECTIS_HD_MANIFEST` 指向 UTF-8 清单。启动时会输出 `HD BC7: N mapped images`，其中 N 为映射条数。只有用到贴图时才会读取其 DDS 数据。
- `VECTIS_HD_ROOT` 可选。默认使用清单所在目录的 `../hd_bc`。若缓存另存于其他目录，在启动前设置 `$env:VECTIS_HD_ROOT = 'E:\textures'`。这两个环境变量中的相对路径均相对进程工作目录解析。
- 退出后执行 `Remove-Item Env:VECTIS_HD_MANIFEST, Env:VECTIS_HD_ROOT -ErrorAction SilentlyContinue`，再次启动即可对比普通贴图。清单未设置或为空字符串时，渲染器使用烘焙的 RGBA8 和原有的 CPU mip 生成路径。

## 清单和 DDS 约定

每行写入烘焙目录 `shared/textures/<哈希>.vtex` 的 64 位十六进制文件名和相对于 DDS 根目录的路径，用空白分隔。路径可含空格，不能是绝对路径或包含 `..`。空行和以 `#` 开头的注释会被忽略。

```text
0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef srgb/wall.dds
abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789 linear/wall normal.dds
```

启动时会检查清单格式、重复哈希和文件是否存在。启用后，每张加载的场景贴图都必须有映射。缺项或 DDS 校验失败会报错。更换清单或贴图后需重新启动。

| 烘焙色彩空间 | 常见贴图 | DDS 的 DXGI 格式 |
| --- | --- | --- |
| `srgb` | 底色、自发光 | `BC7_UNORM_SRGB` (99) |
| `linear` | 法线、金属度、粗糙度、遮蔽 | `BC7_UNORM` (98) |

DDS 需使用 DX10 扩展头，存放一张二维纹理，每边 1 至 16384 像素。应从原图生成完整的 mip 链，按从大到小的顺序紧密排列至 1×1。每个 4×4 块占 16 字节，不足 4×4 的尾级也占一个块。文件长度必须与头部和全部 mip 的总字节数一致。BC7 是有损格式。

整图常驻时，原本使用各向异性过滤的采样器在高清模式下由 8× 提升至 16×。禁用 mip 的采样器仍固定采样第 0 级。上传统计按压缩块字节数计算，显存预算还包含资源对齐和临时上传缓冲区。

## BC7 虚拟纹理

启用高清清单后，设置 `$env:VECTIS_VT_MIB = '256'` 即可开启按需分页。该值为高清页池的上限，取整至 8 至 1024 MiB 间的整数，0 关闭。[Vice City 预览](../examples/vice_city/README.md)的两个启动脚本默认设置为 256。低清 mip、页表和反馈另外分配。

- 软件 VT 使用重复寻址的 2 次幂 BC7 贴图，每边为 4 至 16384 个纹素。通常从最长边不超过 64 的 mip 开始常驻，细长图在短边到达 4 时提前停止切分。每页包含 128 × 128 个有效纹素和四周各 4 个纹素的重复边界。着色器按原尺寸和 UV 导数选择 mip，跨层混合，高清页最多采样 8 次以处理斜视角。
- 商业街的 `view.cmd` 默认通过 `VECTIS_CITY_CACHE` 指定启动缓存目录。清单、根目录、DDS 文件长度或最后写入时间、烘焙版本、贴图绑定和色彩空间参与常驻 mip 缓存校验。命中后从一个文件读入常驻 mip，高清页仍按需访问原 DDS。如果编辑 DDS 时保留了文件长度和时间戳，请清理目录里的 `vt-tails-*.bin` 后再启动。
- 未命中时并行读取 DDS，检查格式、尺寸、文件长度和色彩空间，并读取常驻 mip。非默认采样器使用整张 DDS。设置 `VECTIS_CITY_CACHE=0` 可关闭启动包。流送调度器的 CPU 占用统计不含渲染器的映射、暂存和分页数据。
- 像素着色器反馈命中页及缺页。交互时从磁盘异步读取，按最近使用情况替换缓存中的页。未就绪时采样已有的较粗层。遮罩深度、阴影和光追等不产生独立的高清页需求，极细的遮罩边缘可能有差异。VT 额外引入深度预处理和反馈开销。
- `requested` 和 `missing` 统计最近一次反馈涉及的独立高清页。`resident` 包含前面视角留下的页，`evictions` 是累计换出页数。当需求超过 `capacity` 时，部分页面会继续使用低清层。`texture_bytes` 包含实际分配的页池、常驻贴图、页表和反馈，`staging_bytes` 单列上传和读回缓冲。
- 使用商业街启动包时，VT 在预算内按需创建图集。每张图集最多放 4,096 页，首次收到对应高清页时才分配。全部页池的空间仍计入场景预算。退出时 `atlas_budget_bytes` 表示按设备对齐后可用的页池总额，`atlas_bytes` 表示已经分配的部分。

在 Windows 下运行 `cargo test -j 3 -p vectis-rhi-dx12 --lib city::mips::` 可离线检查清单、DDS 格式、mip 链与行对齐，不需要 GPU 或场景文件。
