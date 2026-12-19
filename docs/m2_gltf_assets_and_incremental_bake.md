# M2 glTF 2.0 静态资产导入、材质/纹理分离与增量烘焙

本文档记录 M2 第 5–7 项的设计边界与格式约定。

## 1. 静态 glTF 2.0 导入器（`vectis-world::gltf_import` / `vectis-baker` 重导出）

- 独立调用入口：`import_gltf_static` 与 `import_gltf_static_with_settings`。
- 支持范围：
  - 本地 `.gltf`（`asset.version == "2.0"`）+ 外部相对路径 `.bin` 缓冲 + 外部相对路径 `.png` 图像。
  - 默认场景（`scene` 或唯一 `scenes[0]`）节点树遍历，校验循环引用与多父节点。
  - 支持列主序 4x4 仿射 `matrix` 或 `translation`/`rotation`/`scale`（禁止同时出现，拒绝退化奇异矩阵与投影矩阵）。
  - 三角形 primitive（`mode == 4`）、`POSITION`（`VEC3/FLOAT`）、可选 `NORMAL`（缺失时按设置生成面法线）、可选 `TEXCOORD_0`（`VEC2` `FLOAT` 或归一化 `UNSIGNED_BYTE`/`UNSIGNED_SHORT`，缺失默认 `[0, 0]`）、可选 `indices`（`UNSIGNED_BYTE`/`UNSIGNED_SHORT`/`UNSIGNED_INT`，缺失按顺序索引）。
  - 法线使用线性部分逆转置 `(A^-1)^T = cofactor(A) / det(A)` 换算并归一化；负行列式反射变换自动翻转三角形绕序 `[i0, i2, i1]`，保持正面朝向与法线一致。
- 严格校验与显式拒绝：
  - 截断 `.bin`、越界索引、非法 accessor/bufferView/buffer/mesh/material/node/scene 引用、非法 `byteStride`/偏移对齐、非有限浮点、非三角形图元、`sparse`、蒙皮/变形目标/动画、任何未声明支持的扩展（`extensionsRequired`/`extensionsUsed`/`extensions`）、非 `OPAQUE` 材质、未支持贴图槽（法线/遮挡/自发光/金属粗糙度贴图）、非 `texCoord == 0`、`data:`/远程 URI 及非 PNG 或损坏 PNG，均返回带来源路径的错误。

## 2. 独立内容寻址产物与字节口径（`vectis-world::assets`）

构建目录 `build_dir` 下新增独立内容寻址存储，同时完全保留既有 `shared/meshes/<mesh_hash>.vmesh` 与旧世界加载路径：

- `shared/geometries/<geometry_hash>.vgeom`：几何身份仅由 `GltfImportSettings`、`vertices`（pos+normal+uv0）、`indices` 和 `submeshes` 范围决定，**不包含**贴图文件名、材质值/哈希、`.gltf` 路径或实体 ID。
- `shared/materials/<material_hash>.vmat`：不透明 metallic-roughness 材质，显式区分 `base_color_factor_color_space = Linear` 与 `base_color_texture.color_space = Srgb`，记录采样器（`mag_filter`/`min_filter`/`wrap_s`/`wrap_t`）。
- `shared/textures/<texture_hash>.vtex` + `<texture_hash>.rgba8`：独立可读的解码 RGBA8 纹理产物，显式区分原始压缩 PNG 磁盘字节（`source_png_disk_bytes`）、产物磁盘字节（`artifact_disk_bytes`）与解码像素字节（`decoded_bytes = width * height * 4`），按像素内容与色彩空间/像素格式内容寻址。
- `revisions/<world_revision>/assets.json`：版本化资产引用表（`AssetCatalogManifest`），将逻辑 `asset_id` 映射到 `geometry_hash`、`shared_mesh_hash`、各 submesh `material_hash` 及去重 `texture_hashes`。
- `SharedAssetCache`：按内容哈希共享 `Arc` 分配，同图/同几何重复引用不重复磁盘读取、不重复内存分配与计费。

## 3. 世界边界变换、增量烘焙与原子发布

- **资产局部边界到世界空间变换**：统一采用 `v_world = position + v_local * half_extents`（与 `shaders/m1/box_mrt.hlsl` 完全一致）。对 `builtin:box`（`[-1, 1]^3`）完全等价于 `[position - half_extents, position + half_extents]`；对任意 glTF 网格，世界 AABB、主块 `home_chunk` 与 `intersected_chunks` 均由有效几何局部边界计算。
- **资产路径解析与兼容说明**：按 `.vworld` 所在根目录解析相对 `.gltf` 路径并保留 `builtin:box`；未知 builtin、未知协议、缺失 `.gltf`、不支持扩展名及任意未知资产名在 `validate_world` 与 `build_world` 中一律报错并定位到 KDL `asset` 字段，绝不静默退回盒体。仅保留显式 `asset:<ident>` 虚拟占位标识以兼容既有的 M2 驻留集成测试（`vectis-app`）。
- **依赖与原子发布**：`WorldManifest.dependencies` 覆盖 `.vworld`、`.vlayer`、`.gltf`、外部 `.bin`、外部 `.png`、`import_config` 与 `format_version`。发布前全量校验 `manifest.json`、`provenance.json`、`assets.json`、全部共享产物与 `.vchunk`，随后通过同目录临时文件 `sync_all` + `fs::rename` 原子替换 `latest_revision.json`（绝不先删除旧指针）。
