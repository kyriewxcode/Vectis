# Vice City 本机预览

两个启动脚本都从本地 `out/vice_preview/` 读取已有资源。仓库不附带场景数据。可在仓库根目录执行命令，或直接双击脚本。

| 入口 | 范围 | 按键 |
| --- | --- | --- |
| [view.cmd](view.cmd) | 约 168 米宽的商业街。使用高清 BC7 贴图、Mesh Shader、Hi-Z 和自动 Cluster LOD | 1 正常着色，7 过度绘制，8 Meshlet，9 LOD，0 切换原始层，方括号调误差，H 显隐 HUD |
| [view_core.cmd](view_core.cmd) | 约 1 平方公里核心区。使用分簇 LOD、Hi-Z、虚拟纹理和虚拟太阳阴影 | 1–6 切机位，F1–F10 切通道，G 切换曲线与详细信息，H 显隐 HUD |

按住鼠标左键拖动转向，WASD 移动，Q/E 下降或上升，Shift 加速，Esc 退出。两套预览均为静态场景，边界外无城市模型。核心区保留了导出数据里的悬空物件和缺水面的河床。

两个预览窗口默认关闭垂直同步，前台渲染不限帧。核心区按 H 隐藏 HUD 后仍会持续绘制。系统支持时允许画面撕裂，窗口失去焦点或最小化后可暂停重绘。

## 原尺寸虚拟纹理

两个脚本默认开启虚拟纹理（VT）。核心区全部 19,793 张贴图都可以取到导出尺寸的第 0 级 mip。其中 19,550 张按页读取，另外 243 张小图或窄图从原尺寸开始常驻。商业街另有 4,915 张高清贴图。两套预览都复用本地 BC7 文件，保留原图尺寸，BC7 压缩仍有损失。

高清页缓存默认上限为 256 MiB。快速转向时可能短暂显示较粗的 mip，页面到齐后会自动重绘。若可见页面长期超过上限，可在启动前调大缓存。设置为 0 会恢复核心区的固定精度包或商业街的整图常驻模式。

```powershell
$env:VECTIS_VT_MIB = '512'
.\examples\vice_city\view_core.cmd
Remove-Item Env:VECTIS_VT_MIB
```

2026-12-20 在 RTX 5080 上使用默认缓存、1920 × 1080 截图。核心区按斜俯视、商业街、办公区、高楼区、俯视顺序，预热后分别请求 622、3,730、1,451、728、1,092 页，五个机位均无缺页。每个机位的 `vt.json` 记录了页面和显存统计。商业街独立预览的统计见退出时输出的 `vt`。

| 截图路径 | 高清页池上限 | 常驻贴图 | 页表和反馈 | 满池贴图合计 |
| --- | ---: | ---: | ---: | ---: |
| 核心区 | 255 MiB | 160 MiB | 3.81 MiB | 418.81 MiB |
| 商业街独立预览 | 255 MiB | 48 MiB | 2.50 MiB | 305.50 MiB |

核心区完整 BC7 mip 链约 13.42 GiB，旧包按 64 KiB 对齐估算约 2,510 MiB，仅 4,057 张保留原尺寸。表中统计 DX12 贴图、页表及反馈的分配，不包含暂存、几何和帧缓冲。交互模式有多个在途帧，页表和反馈会比单帧截图占用更多显存。详见[采样和限制](../../docs/hd_textures.md)。

## 商业街

`view.cmd` 在控制台打印启动阶段和累计耗时。`First frame presented` 表示第一帧已提交给交换链。镜头内的高清页会继续补齐。程序退出时的 JSON 包含 `first_present_ms`，从执行视口命令开始计算，不含脚本编译可执行文件或进程退出耗时。

开启 VT 时，脚本默认在 `out/vice_preview/vectis_lod/startup/` 下缓存几何和材质、常驻 mip、首批网格页。本机这版商业街三个文件共约 851 MiB。热启动并行准备设备和街区数据，几何包通过只读文件映射校验和上传，随后释放映射。首帧使用常驻 mip，高清页照常从 DDS 流送。缓存目录只存派生数据，可在退出后删除，或设 `$env:VECTIS_CITY_CACHE = '0'` 对照原加载路径。着色器和 Cluster LOD 缓存独立生效。

生成启动包、首次编译和重建 LOD 都会增加耗时。先正常启动并退出一次，再测热启动。以下命令用 512 MiB 高清页池连续启动 5 次，逐次从启动 `cmd.exe` 前计时到收到首帧提交日志。测试保留渲染、HUD 和交换链，窗口隐藏，不读回截图。任一次耗时达到 2 秒就返回非零退出码。该计时不含桌面合成和显示器扫描时间。

```powershell
$env:VECTIS_VT_MIB = '512'
.\examples\vice_city\view.cmd
python -B .\examples\vice_city\measure_startup.py --runs 5 --limit-ms 2000
```

2026-12-20 本机 RTX 5080、1080p 复测。计时截止到首帧提交，首帧后继续加载高清页。

| VT 上限及实测条件 | 低于 2 秒 | 中位数 | 最慢 |
| --- | ---: | ---: | ---: |
| 512 MiB，核心区预览退出后 | 10/10 | 1.16 秒 | 1.31 秒 |
| 256 MiB，核心区预览退出后 | 5/5 | 1.09 秒 | 1.16 秒 |
| 512 MiB，其他渲染任务并行期间 | 8/10 | 1.48 秒 | 3.90 秒 |
| 256 MiB，其他渲染任务并行期间 | 2/5 | 2.15 秒 | 2.41 秒 |

这些是热启动实测。更新 LOD 算法后一次重建了全部 753 份索引，启动共用 33.95 秒。着色器修改也可能触发重新编译。

脚本将着色器编译结果保存在 `out/vice_preview/vectis_lod/dxil/`。第一次遇到新组合时会编译，后续启动复用。源文件、引用的本地着色器、编译参数或 DXC 版本变化会使相关缓存失效。设 `$env:VECTIS_CITY_DXIL_CACHE = '0'` 可关闭。几何层次有独立缓存，`Cluster LOD` 日志的 `built` 表示当次重建数量，`cached` 表示复用数量。

默认从街面打开，目标误差为 2 像素。使用 `plaza_hd/core.vworld`、`plaza_hd/hd_map.txt` 和 `hd_bc/`。独立缓存写入 `out/vice_preview/vectis_lod/plaza/`。首次加载需要生成网格页和层次。后续启动通过 `--use-baked` 使用最新已发布版本，忽略对源文件的编辑。改动源资产后先重新烘焙，并确保高清贴图映射与新版本一致。

```powershell
.\target\release\vectis.exe build --world out/vice_preview/plaza_hd/core.vworld --build-dir out/vice_preview/vectis_lod/plaza
.\examples\vice_city\view.cmd --debug-view 9 --lod-error 2
```

可在一次加载中拍摄九张同机位、1920 × 1080 的视口截图。选择新的或空的输出目录。此模式保持初始机位和尺寸，先预热，再逐帧读取各视图，最后一帧为正常着色。读回截图的帧耗时不适合做速度对比。

```powershell
.\examples\vice_city\view.cmd --hidden --no-hud --smoke-frames 18 --debug-shots out/vice_preview/vectis_lod/shots-01
```

## 商业街网格页流送

本入口已同时开启 `--cluster-lod --virtual-geometry --hi-z`。CPU 自顶向下选择可见的替换组，DX12 按实例的紧凑列表间接调度，GPU 继续剔除被遮挡的簇。普通交互会先画可用的粗层，后台预读细节。按 9 查看层级，灰色是没有简化替代的几何。HUD 的页数是每页 64 KiB 的网格数据，详见[遍历和驻留统计](../../docs/v02_meshlets.md)。

### 移动时怎么判断 LOD 切换

按 `8` 检查簇的身份，按 `9` 查看当前层级。青色 L0、蓝色 L1、紫色 L2、金色 L3、橙色 L4、粉色 L5 及以上。灰色的簇只有一个版本，即使同一模型的其他部分有多层也不会变色。画面中显示 `Leaves locked` 时按 `0` 恢复自动选级。误差阈值默认 2 px，`[` 减半，`]` 加倍。

在 9 号视图中向前走，观察左侧两棵棕榈树的树干和 HUD 的 `Groups/frame`。同一实例的同一个父组由粗层切到子组时计入 `finer`，反向计入 `coarser`，组进入或离开视野不计。此项在当帧 Hi-Z 剔除前统计，互动时也包含网格页加载造成的切换。可见层级分布统计通过 GPU 剔除的簇。没有跨过投影误差阈值时，相机移动也可能不变色。

2026-12-20 的商业街实测中，原来 753 份几何只有 225 份生成多级簇。v3 按材质槽保护 MASK 和 BLEND 后，有 529 份生成多级簇，最高 L6。另有 17 份全透明或全遮罩几何仍使用原始页链。启用 256 MiB 虚拟纹理缓存，街面起点稳定后共提交 1,042,672 个三角形。采用转向预载之前，街面起点需要 4,078 页（254.875 MiB）。

可用下面的本地 401 帧轨迹，或用 `--record` 录制自己的往返轨迹。指定一个新的或空的截图目录。需要的帧数至少等于轨迹样本数。`--lod-shots` 等待目标网格细节，保持原分辨率，在首尾和四分点共截取 5 张图。每帧的相机、选级和回退统计写入截图目录下的 `lod.json`。首帧可能还在载入虚拟纹理。

```powershell
.\examples\vice_city\view.cmd --hidden --no-hud --smoke-frames 401 --play out/vice_preview/vectis_lod/lod-walk-32m.json --lod-shots out/vice_preview/vectis_lod/walk-next
```

RTX 5080 上以 1920 × 1080、固定朝向、2 px 目标误差前进 32 米，发生 380 次细化，沿原路返回发生 380 次粗化。停留时切换次数为零，401 帧均未发生网格页不足导致的回退。次数按每帧的组变化累加，不能等同于可见物体数量。

### 原地转向时的卡顿排查

商业街的网格预算为 2 GiB。交互视口在预算足够时预先加载当前单元各方向的根页，已使用的细节页在同一活动集内保留，后台线程读取后续细节并创建上传缓冲。首次启动需要读取更多根页。超过预算时按视野加载，仍可能等待同步读取。VT（虚拟纹理）和 VG（虚拟几何）是独立开关。

在 RTX 5080 上用同一条 840 帧轨迹，固定位置、1920 × 1080、不开 HUD。分别以每帧 2°、4° 往返，取第 121–300、361–540、601–780 帧共 540 个转向样本。下表为隐藏窗口从开始绘制到提交显示返回的 CPU 耗时，包含等待，排除启动和静止帧。VG 关闭时保留 Mesh Shader 和自动 LOD，几何整链常驻。

| 模式 | 中位数 | P95 | 超过 16.67 ms | 网格页峰值 |
| --- | ---: | ---: | ---: | ---: |
| 旧 LOD 视图，VT 和 VG 开启 | 53.28 ms | 171.90 ms | 521 | 299.7 MiB |
| 旧 LOD 视图，仅 VG | 42.93 ms | 145.41 ms | 507 | 299.7 MiB |
| 旧 LOD 视图，仅 VT | 2.27 ms | 4.65 ms | 0 | 595.3 MiB |
| 旧 LOD 视图，均关闭 | 2.98 ms | 4.46 ms | 0 | 595.3 MiB |
| 修复后 LOD 视图，VT 和 VG 开启 | 2.18 ms | 4.50 ms | 0 | 505.8 MiB |
| 修复后 RGB 视图，VT 和 VG 开启 | 2.65 ms | 5.50 ms | 0 | 506.1 MiB |

修复后两组使用脚本默认启动缓存，转向中几何页重传均为零。单独不使用启动打包缓存的一次 LOD 回放测得 P95 为 9.03 ms，9 帧超过 16.67 ms。后台负载及缓存状态影响绝对耗时。快速转头时仍可能短暂显示粗层。回到起点收敛后均为 1,042,672 个三角形，缺页为零。

另一次复测使用并行更新的简化器，生成层级的网格数为 699/753。该版本在同一条轨迹上的 LOD 视图 P95 为 5.34 ms，RGB 为 4.74 ms。两次回到原位后均为 911,866 个三角形。几何数据已变化，这组结果单列。RGB 转向期间 442/540 帧至少有一组临时使用父级，收敛后为零。网格页峰值约 561 MiB。

在本机复拍可用下列命令，输出文件名需要尚未使用。换用 `--debug-view 9` 可测量层级视图。

```powershell
.\examples\vice_city\view.cmd --hidden --no-hud --debug-view 1 --smoke-frames 840 --play out/vice_preview/vectis_lod/turn-840.json --frame-trace out/vice_preview/vectis_lod/turn-next.json
```

### 旧版整链与按需流送对比

以下为改用逐材质槽保护之前的 v2 数据。2026-12-20 在 RTX 5080 上的 1920 × 1080 实测。使用相同的相机、2 px 目标误差、高清 BC7 和阴影，未开启虚拟纹理。两次采样均已等到目标细节齐备。

| 街面起点 | 旧版整链 | 按需流送 |
| --- | ---: | ---: |
| 网格页数 | 8,324 | 3,922 |
| 网格页驻留 | 520.25 MiB | 245.125 MiB |
| 进入簇级剔除的候选数 | 71,183 | 56,937 |
| 当帧 Hi-Z 剔除的簇 | 27,121 | 27,121 |
| 最终提交三角形 | 1,156,627 | 1,156,627 |

这里仅统计网格页的分配量。活动间接表另占 725,188 字节，完整索引场景、纹理、上传中间量和帧缓冲未计入。减少候选数量不直接代表帧率增幅。

回放前进约 12 米、转头约 62 度、返回原位，共 540 个输入样本，运行 600 帧。重选时访问 4,619,416 / 7,167,386 组，174 帧复用已选结果。83 帧使用了暂时的粗层替代，结束时缺页数与回退组数均为零。全程回收 3,985 页，重新上传 3,209 页。无替代的可见页仍需同步读取，快速转向可能等待磁盘。

原始图和回放结束图的 RGB、实体 ID、底色、深度、包围盒、过度绘制 PNG 均逐字节相同。法线和层级图在 (1538, 555) 各差一个像素。按广度优先重排后，Meshlet 序号着色也有变化。

本机保留了该版本的回放，镜头轨迹绑定世界版本。复拍时请指定新的输出目录。使用其他 `--play` 轨迹时，`--smoke-frames` 至少留出末尾 12 帧，供细节到齐和九通道截图。

```powershell
.\examples\vice_city\view.cmd --hidden --no-hud --smoke-frames 600 --play out/vice_preview/vectis_lod/roundtrip.json --debug-shots out/vice_preview/vectis_lod/replay-01
```

## 核心区

核心区默认开启[虚拟阴影贴图](../../docs/virtual_sun_shadows.md)。按 `G` 查看 **VIRTUAL SUN SHADOWS**。相机静止且纹理加载稳定后，`Updated` 和阴影绘制次数应归零。移动或转动镜头会复用世界坐标相同的阴影页。设置 `$env:VECTIS_VSM = '0'` 后重新启动可对照旧版 CSM，设为 `'1'` 恢复分页。独立商业街入口仍使用原阴影路径。

核心区默认使用 GPU Mesh Shader 分组 LOD 和 Hi-Z。初次运行按材质槽构建 `city/road/cluster-lod.bin`，复用原始静态顶点。默认保留根层级并按需加载细节页，`--resident-lod` 可将整张簇表常驻显存。纹理仍按 VT 页流送。`--indexed` 跳过生成和加载，回到索引渲染。没有 Mesh Shader 支持的设备回退到索引路径。

核心区的 RGB 默认使用[可见性缓冲和 GPU 层次遍历](../../docs/packed_visibility.md)。`G` 可切换面板。`Visited / candidates` 显示层次遍历实际访问的簇数和可用候选数。`Subpixel meshlets` 是读取顶点前剔除的整簇数。`Triangles` 是剩余簇输出的三角形数，扣除背面、未命中采样点和软件处理的三角形后得到 `Hardware triangles`。透明绘制单列为 `Blend draws / tris`。`F7` 显示几何覆盖次数，不能直接换算为 RGB 材质求值次数。按 0 只锁定 LOD 层级。要单独测试亚像素剔除，启动前将 `$env:VECTIS_PACKED_SUBPIXEL='0'` 设为关闭，改为 `'1'` 后重启即可恢复。详见[分簇与实测](../../docs/v02_meshlets.md#vice-city-核心区分组-lod)。

```powershell
cargo build --locked --release -p vectis-cli --example core_city
.\examples\vice_city\view_core.cmd --prepare-only
.\examples\vice_city\view_core.cmd --preset 4 --debug-view 9 --width 1920 --height 1080
.\examples\vice_city\view_core.cmd --preset 4 --lod-walk out/vice_preview/vectis_lod/walk-core-01 --width 1920 --height 1080
```

`--prepare-only` 可选，单独生成或校验缓存，不创建设备。缓存依据输入文件长度和修改时间、生成器源码与 Cargo.lock 失效，载入前校验表的 SHA-256。`--lod-walk` 以起始朝向水平前进 32 米再返回，保存 201 帧逐层计数和五张分层截图。默认 `--lod-error 2`，单位为屏幕像素。数字 0 锁定原始精度，保留 Meshlet 剔除。与同机位的 0 像素结果比较可单独衡量选级收益。

默认显示实时 HUD，包含帧率、帧时间、GPU 耗时、视锥剔除后可见实例数、三角形数、场景分配量和各渲染阶段耗时。开启 VT 后还会显示高清页驻留量、需求和缺页。按 G 改看性能曲线，按 H 显隐。可用 `--no-hud` 隐藏面板启动，`--debug` 单独启用 DX12 调试层。

| 按键 | 用途 |
| --- | --- |
| 1、2、3、4、5、6 | 斜俯视、商业街、办公区、高楼区、全景俯视、河岸草坪 |
| F1、F2、F3、F4 | 正常着色、实体 ID、底色、法线 |
| F5、F6、F7 | 深度、包围盒、剔除后且深度测试前的过度绘制 |
| F8、F9 | Meshlet、LOD 分层，需启用 Mesh Shader |
| F10 | 底色贴图每米纹素数，索引和 Mesh Shader 路径均支持 |

### 检查其他材质

按 F10 看密度，F1 回到正常画面。红色低于 32 纹素/m，橙色为 32 到 64，绿色为 64 到 256，蓝色为 256 以上。粉色表示采样面积退化，灰色表示没有底色贴图。VT 开启时按源尺寸计算，关闭时按实际绑定的纹理尺寸计算。先停稳并查看 HUD 内 VIRTUAL TEXTURES 的缺页数。若已归零，但近处仍然发糊且 F10 大片红色，就值得检查 UV 和贴图分辨率。用 F3 看底色，F4 看法线。

```powershell
.\examples\vice_city\audit_materials.cmd
Invoke-Item .\out\vice_preview\material-audit\index.html
.\examples\vice_city\view_core.cmd --inspect 7323 --debug-view 10
```

检查脚本需要 Python 和 NumPy，读取 `city/road`、`city/textures.json` 和当前 UV 覆盖配置。它会更新本机 [检查表](../../out/vice_preview/material-audit/index.html)、CSV 和 JSON。修改场景包或 UV 覆盖配置后请重跑。报告里点击「定位」可选中命令，复制到仓库根目录运行。相机指向该材质的一块代表性三角形，可能被其他模型遮挡。去掉 `--debug-view 10` 可直接看 RGB，加 `--capture <新目录>` 可导出同机位截图。

优先复拍的表面每米低于 64 纹素，另一套 UV 至少为当前密度的 4 倍且达到 128 纹素/m。这些表面在同一材质上合计至少 1 m² 且覆盖至少 10% 的该材质面积。阈值用于筛查。隐藏表面、远景、水下地形、纯色材质和遮罩需要单独判断，不能按密度批量切换 UV。
| `[`、`]`、`0` | 减半误差、加倍误差、切换原始层和自动选级 |

F9 的灰色为固定簇，青色为可切换的 L0，其余颜色代表实际选中的粗层。见[核心区五机位实测和移动复验](../../docs/v02_meshlets.md#vice-city-核心区分组-lod)。

例如 `view_core.cmd --debug-view 7` 直接打开过度绘制视图。用 `--debug-shots` 指定新的空目录，可在商业街机位导出带面板的调试通道、曲线和无面板对照。`--capture` 默认导出原有五个机位的无面板图片。加 `--preset 6` 可直接进入河岸，配合上述两种导出模式只拍这个机位。详细面板右上角的 XYZ 是当前相机位置。分开查看 MESH STREAMING 和 VIRTUAL TEXTURES 中的缺页数，可以区分几何和纹理的加载情况。

**批量对比**　核心区默认使用 [core_detail_uv.json](core_detail_uv.json) 的 48 项覆盖，包括河岸的 4 项以及[本机 127 组对照](../../out/vice_preview/uv-review-127/index.html)中通过复拍的 44 项。83 项保留原配置。试验只改变底色和法线的坐标选择。图集、透明表面、混合用途材质和有明显退化风险的表面需人工复核。报告中的面积为包含实例和遮挡的累计三角形面积。

复拍清单是一个 JSON 对象，键为材质编号，值为检查表中的六个相机参数（相机 XYZ、目标 XYZ）。每批只加载一次场景，关闭投影，逐机位保存 RGB、材质 ID、统计和 VT 状态。ID 图以 RGB 低字节在前保存材质编号加一，透明混合表面不能据此可靠分离。可使用本机留存的 `poses.json` 重拍首轮样本。用 `selected.json` 可重拍 44 个已采用的样本，其中包括补拍机位。

```powershell
.\examples\vice_city\view_core.cmd --indexed --width 960 --height 540 --audit-batch out/vice_preview/uv-review-127/selected.json --capture out/vice_preview/uv-recheck
```

**河岸贴图对照**　原导出在这块草坪与树池上用一张 1024² 贴图铺约 80 m。第二套 UV 让底色和法线在此处每约 3 m 重复一次。效果适用于全场景中使用这些材质的表面。不会改动原文件或增大 VT 页池。可用以下命令在同一机位对比，目录需为空或尚未创建。`VECTIS_CORE_DETAIL=0` 关闭全部覆盖。

```powershell
.\examples\vice_city\view_core.cmd --preset 6
.\examples\vice_city\view_core.cmd --preset 6 --capture out/vice_preview/river-detail
$env:VECTIS_CORE_DETAIL = '0'
.\examples\vice_city\view_core.cmd --preset 6 --capture out/vice_preview/river-original
Remove-Item Env:VECTIS_CORE_DETAIL
```

使用 `city/road/` 中的打包几何和 `city/textures.json` 指向的原尺寸贴图。请保留 `city/bc/` 和 `hd_bc/`。详见[静态城区预览](../../tools/packed_city/README.md)。

`view_core.cmd` 与商业街脚本共用 DXIL 缓存目录，两个着色器入口各自生成缓存。直接启动默认窗口为 1600 × 900，支持用 `--width` 和 `--height` 指定尺寸。`--smoke` 在隐藏窗口实际呈现六个机位，打印首帧和各机位等待 VT 稳定的时间。首帧从进入查看器计到首次提交给交换链，不含编译可执行文件的时间。`--capture` 单独导出 1920 × 1080 画面和统计。

```powershell
$env:VECTIS_VT_MIB = '512'
.\examples\vice_city\view_core.cmd --smoke --width 1920 --height 1080
.\examples\vice_city\view_core.cmd --debug --capture out/vice_preview/vectis_lod/core-01
Remove-Item Env:VECTIS_VT_MIB
```

2026-12-20 在 RTX 5080 上按上面的 512 MiB 设置测试。首次启动时可用独立显存 821 MiB，首帧 17.36 秒。之后四次复用着色器缓存，首帧 4.44 至 7.80 秒，中位数 6.43 秒。后台 UE 导出和系统文件缓存均会影响计时。五个机位依次切换后累计驻留 6,299 页，五次稳定时均无缺页。场景资源约 3,705 MiB，已包含高清页池和常驻贴图，未包含帧缓冲等其他分配。
