# M2 共享网格 CPU 驻留与计费口径

本文档记录 `vectis-world::residency`（`SharedMeshResidency`）的资源复用、持有者管理、字节计费口径以及整批回滚约束。

## 1. 模块位置与输入边界

- 独立模块：`crates/vectis-world/src/residency.rs`（通过 `vectis_world` 根模块重导出）。
- 仅依赖既有数据结构：`WorldManifest`、`BakedChunk`、`SharedMeshAsset`、`ChunkCoord` 与 `ProtocolError`。
- 直接读取构建目录中的 `shared/meshes/<hash>.vmesh`（以及通过 `load_baked_chunk` 读取 `manifest.chunk_files` 中的 `.vchunk`），不依赖 glTF、GPU、旧快照修复或新增第三方依赖。
- 实际代码接入：
  - `vectis-baker::build_unit_box_mesh` 复用 `vectis_world::compute_shared_mesh_hash`，保证烘焙端与驻留校验端使用唯一内容哈希定义。
  - `vectis-app`（`vectis-worker` 的 `execute_session_run`）先载入全部请求常驻 `.vchunk`，再按非驻留主块坐标合并 `external_refs` 回填请求（每个主块至多读取一次且仅保留匹配实体），最后通过 `SharedMeshResidency::acquire_baked_chunks_with_backfill` 仅登记实际常驻区块与实际回填实体所需的共享网格。

## 2. 复用与持有者口径

1. **内容哈希去重键**：
   - 驻留表按 `SharedMeshAsset::mesh_hash`（SHA-256 内容哈希）索引；每种内容哈希在 CPU 内存中至多保留一份 `Arc<SharedMeshAsset>` 数据，不随实例数量、区块数量或世界版本数量重复存储。
   - 若同一构建目录中不同 `asset_id` 对应相同 `mesh_hash`，按内容哈希复用同一份数据。
2. **持有者粒度（世界版本 + 区块）**：
   - 持有者键为 `ChunkResidencyKey { world_revision, chunk }`。
   - **单块内去重**：同一 `BakedChunk` 内多个实例引用同一 `mesh_hash` 时，登记前按 `BTreeSet` 去重，该区块对该网格仅计 1 个持有者。
   - **同块幂等重载**：重复加载已经登记的 `(world_revision, chunk)`（且所需哈希集合一致）时，不触发磁盘读取、不增加持有者计数、不改变字节统计（仅在 `ChunkAcquireReport::already_resident_chunks` 中回报）。
   - **跨块 / 跨版本复用**：相邻区块或不同 `world_revision` 的区块引用同一已驻留 `mesh_hash` 时，直接复用内存数据，`disk_load_count` 不增加，`cache_reuse_count` 加 1，该网格持有者集合新增对应 `(world_revision, chunk)` 键。
   - **部分加载与跨块回填范围**：通过 `acquire_baked_chunks_with_backfill` 为常驻区块附带其实际拉取的跨块回填实体时，持有者仍严格归属实际常驻区块 `(world_revision, resident_chunk)`，不将非驻留主块整块登记到驻留表，也不读取或校验非回填实体引用的无关网格；释放常驻区块时一并释放对应回填网格引用，且不影响后续按需完整载入该主块。
3. **按块释放与归零**：
   - `release_chunk(world_revision, chunk)`（及 `release_chunk_key`、`release_revision`）移除对应区块持有者。
   - 只要网格剩余持有者数 `>= 1`，数据继续保留可读且维持计费；当最后一个持有者释放、持有者数降为 `0` 时，立即从驻留表驱逐该网格并扣除对应顶点、索引字节；所有区块释放后常驻网格数、持有者数及字节计费全部归零。

## 3. 计费口径

- **计费对象**：按实际载入 CPU 内存并驻留的唯一内容哈希网格的几何缓冲区负载计费：
  - `vertex_bytes = asset.vertices.len() * size_of::<[f32; 6]>()`（每个顶点 `[px, py, pz, nx, ny, nz]` 固定 `24` 字节）。
  - `index_bytes = asset.indices.len() * size_of::<u32>()`（每个 `u32` 索引固定 `4` 字节）。
  - `total_bytes = vertex_bytes + index_bytes`。
  - 以现有内置单位盒体（24 顶点、36 索引）为例：单份驻留固定计费 `24 * 24 = 576` 顶点字节 + `36 * 4 = 144` 索引字节 = `720` 总字节。
- **不计入项**：
  - `.vmesh` 磁盘 JSON 文本长度（空格、缩进、键名）；
  - `Vec` 预留空容量（载入校验后执行 `shrink_to_fit`）、`String` 元数据及 `BTreeMap`/`BTreeSet`/`Arc` 控制块开销。
- **共享不重复计费**：同一 `mesh_hash` 被多个实例、多个区块或多个世界版本持有时，只计费一次；仅在首次从磁盘载入时累加，仅在最后持有者释放驱逐时扣减。
- **只读统计接口**：通过 `SharedMeshResidency::stats()` 返回 `MeshResidencyStats`（常驻网格数、常驻区块数、总持有者数、顶点/索引/总字节、磁盘载入次数、缓存复用次数、驱逐次数），并通过 `mesh_info()` / `resident_meshes()` / `resident_chunks()` 提供只读明细查询。

## 4. 校验与整批回滚规则

单块与多块批次登记均采用两阶段（暂存校验 -> 原子提交）：

1. 校验 `WorldManifest` 与 `BakedChunk` 版本、`chunk_size`、区块声明归属、`inst.home_chunk` 及 `manifest.shared_meshes` / `manifest.dependencies` 中的哈希一致性；若同 `(world_revision, chunk)` 声明与已驻留或同批次内的哈希集合冲突则直接拒绝。
2. 仅对当前未驻留且未在当前批次暂存的 `mesh_hash` 读取 `shared/meshes/<hash>.vmesh`：
   - 缺文件（`.vchunk` 或 `.vmesh`）返回 `ErrorCode::IoError`；
   - 非法 JSON 返回 `ErrorCode::InternalError`；
   - 声明 `mesh_hash` 不符、按 `SHARED_MESH_HASH_DOMAIN` 重算内容 SHA-256 不符、`vertex_count != vertices.len()`、`index_count != indices.len()`、非有限浮点或索引越界，均返回 `ErrorCode::VerificationFailed`。
3. 任一区块或网格失败时，直接丢弃暂存数据并立即返回错误；驻留表中既有网格数据、持有者集合及全部统计计数保持完全不变（整批回滚）。
