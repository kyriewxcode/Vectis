# 按世界版本保存 DXIL

在工程根目录执行以下命令。第一次构建会生成五个 DXIL 程序，再次构建会复用未变化的程序。

```powershell
vectis --json build --world examples/cross_chunk_edit/world.vworld --build-dir out/cross_chunk --compile-shaders
```

MCP 的 `vectis_build` 接受相同的 `world_file`、`build_dir` 和 `compile_shaders: true`。CLI 和 MCP 默认都关闭着色器烘焙。关闭时不会启动 DXC，发布的清单也不会继承先前版本的着色器。需要烘焙的每次构建都应传入开关。

| 报告字段 | 含义 |
| --- | --- |
| `shaders_compiled` | 本次真正调用 DXC 生成 DXIL 的入口数 |
| `shaders_reused` | 输入相同且通过记录和字节码校验的入口数 |
| `shaders_recompiled` | `shaders_compiled > 0` |

## 入口配置

默认使用引擎的 [shaders/entries.json](../shaders/entries.json)，包含 M0 三角形、计算探针和 M1 盒体 MRT 的全部入口。若世界文件旁存在 `shaders/entries.json`，则该表完整替换默认集合。一个世界可以用同一源文件生成多个宏变体。例如，在 `shaders/probe.hlsl` 内定义像素着色器 `shade`，并在入口表内写入下列内容。

```json
{
  "probe": {
    "source": "probe.hlsl",
    "entry": "shade",
    "target": "ps_6_6",
    "defines": { "FACTOR": "0.25" },
    "options": ["-O2"]
  }
}
```

源文件和递归包含文件均应位于当前 `shaders/` 下。DXC 使用 HLSL 2021 和 `-WX`。可选优化或布局参数包括 `-O0` 至 `-O3`、`-Od`、`-Ges`、`-Gis`、`-Zpr`、`-Zpc` 和 `-enable-16bit-types`。编译器依次从 `VECTIS_DXC`、`PATH`、Windows SDK 查找。

## 依赖与读取

启用烘焙时，DXC 的 `-M` 依赖扫描在每个入口使用相同的目标、宏、搜索目录和编译选项，取得当前条件编译分支实际使用的递归依赖。每个输入都按内容计算 SHA-256。输入键还包含 DXC 的路径、版本、SDK 版本、可执行文件摘要、源码相对路径、入口名、目标和完整参数。命中缓存时无需生成 DXIL。新编译的入口在写入缓存前重新检查依赖以发现构建期间的编辑。

`revisions/<revision>/manifest.json` 的 `dependencies` 列出 `hlsl` 源文件，每个程序名对应一份 `shader_program` 输入记录和一份 `dxil` 二进制。两类产物均按自己的内容哈希保存到 `shared/shaders/`。构建时使用的 `*.cache` 只是输入键到记录摘要的索引。运行已发布版本无需读取该索引。

Worker 在世界声明了 `m1_box_vs` 和 `m1_box_ps` 且用户没有显式指定 `shader_dir` 时使用该版本保存的字节码。未声明这对程序的世界沿用 M1 原有的即时编译方式。其他程序可用 `vectis_baker::load_world_shader` 按清单和名称读取。读取时会核验记录、SHA-256、DXBC 容器和 DXIL 数据段。缓存损坏可通过重新构建修复。编译或验证失败不会切换 `latest_revision.json`。
