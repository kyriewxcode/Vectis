//! Packed static scenes. Upload shared vertices and indices in bounded batches.
//! The cluster hierarchy is resident, refinement records and BC7 tiles can stream.
use super::*;
use std::fs::File;
use std::io::{BufReader, Read};

#[path = "full_scene/detail_uv.rs"]
pub(in crate::city) mod detail_uv;
#[path = "full_scene/exclude.rs"]
mod exclude;
#[path = "full_scene/shadow_lod.rs"]
pub(in crate::city) mod shadow_lod;

#[derive(serde::Deserialize)]
struct Counts {
    vertices: u64,
    triangles: u64,
    instances: u32,
    materials: u32,
    bindings: u32,
    textures: u32,
}

pub(in crate::city) const BLOCK: usize = 32 << 20;
pub(in crate::city) fn load_records<T: Pod>(dir: &Path, name: &str, count: u32) -> Result<Vec<T>> {
    let mut file = File::open(dir.join(name))?;
    ensure!(
        file.metadata()?.len() == u64::from(count) * size_of::<T>() as u64,
        "invalid {name} length"
    );
    let mut rows = vec![T::zeroed(); count as usize];
    file.read_exact(bytemuck::cast_slice_mut(&mut rows))?;
    Ok(rows)
}

pub(in crate::city) fn upload_static(
    ctx: &mut Dx12Context,
    path: &Path,
    bytes: u64,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource> {
    upload_with_tail(ctx, path, bytes, state, &[], &[])
}

pub(in crate::city) fn upload_with_tail(
    ctx: &mut Dx12Context,
    path: &Path,
    file_bytes: u64,
    state: D3D12_RESOURCE_STATES,
    shadows: &[u8],
    blend: &[u8],
) -> Result<ID3D12Resource> {
    let file = File::open(path)?;
    let bytes = file_bytes
        .checked_add(shadows.len() as u64)
        .and_then(|n| n.checked_add(blend.len() as u64))
        .context("buffer length overflow")?;
    ensure!(
        file_bytes > 0 && bytes <= u32::MAX as u64 && file.metadata()?.len() == file_bytes,
        "invalid static buffer {}",
        path.display()
    );
    let mut file = file.chain(shadows).chain(blend);
    let d = ctx.device.clone();
    let dst = match allocate(
        &d,
        &buffer_desc(bytes),
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COMMON,
        "packed city geometry",
    ) {
        Err(e) if !shadows.is_empty() => {
            eprintln!("[core] Shadow index allocation unavailable, using original geometry: {e:#}");
            return upload_with_tail(ctx, path, file_bytes, state, &[], blend);
        }
        result => result?,
    };
    // The same vertex buffer serves the depth, color, transparency and
    // shadow passes. Prefer it to less frequently accessed data under local
    // memory pressure. This is an eviction hint, not a residency requirement.
    if state.contains(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) {
        if let (Ok(device), Ok(resource)) =
            (d.cast::<ID3D12Device1>(), dst.cast::<ID3D12Pageable>())
        {
            unsafe {
                let _ =
                    device.SetResidencyPriority(1, &Some(resource), &D3D12_RESIDENCY_PRIORITY_HIGH);
            }
        }
    }
    let mut block = vec![0; BLOCK];
    let mut pos = 0;
    while pos < bytes {
        let len = (bytes - pos).min(BLOCK as u64);
        let data = &mut block[..len as usize];
        file.read_exact(data)?;
        let src = create_upload_buffer(&d, data, "packed geometry staging")?;
        unsafe {
            let pool: ID3D12CommandAllocator =
                d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList =
                d.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &pool, None)?;
            // The buffer promotes from COMMON on copy and decays at the fence.
            list.CopyBufferRegion(&dst, pos, &src, 0, len);
            pos += len;
            if pos == bytes {
                record_transition(&list, &dst, D3D12_RESOURCE_STATE_COPY_DEST, state);
            }
            list.Close()?;
            let cl: ID3D12CommandList = list.cast()?;
            ctx.queue.ExecuteCommandLists(&[Some(cl)]);
            let fence = ctx.fence_value + 1;
            ctx.queue.Signal(&ctx.fence, fence)?;
            ctx.fence_value = fence;
            ctx.wait_until(fence, 60_000)?;
        }
    }
    Ok(dst)
}

// The dense mesh directory has one pair of u32s per binding. Only the first
// binding of a mesh is a key. Validate the referenced ranges before DispatchMesh.
pub(in crate::city) fn validate_lod_directory(
    directory: &[[u32; 2]],
    words: u64,
    instances: &[Instance],
) -> Result<()> {
    let start = directory.len() as u64 * 2;
    for inst in instances {
        let key = inst.material_offset;
        let &[first, count] = directory
            .get(key as usize)
            .context("missing packed LOD key")?;
        ensure!(
            u64::from(first) > start
                && u64::from(first) + u64::from(count) <= words
                && (1..=65535 * 32).contains(&count),
            "invalid packed LOD range for key {key}"
        );
    }
    Ok(())
}

impl Storage {
    fn load_packed_lod(
        &mut self,
        ctx: &mut Dx12Context,
        path: &Path,
        bindings: u32,
        instances: &mut [Instance],
    ) -> Result<Vec<[u32; 2]>> {
        let mut file = File::open(path)?;
        let bytes = file.metadata()?.len();
        ensure!(
            bytes.is_multiple_of(4) && bytes > u64::from(bindings) * 8 && bytes <= u32::MAX as u64,
            "invalid packed LOD table size"
        );
        ensure!(
            bytes <= self.budget - self.stats.bytes,
            "packed LOD table exceeds remaining scene budget"
        );
        let mut directory = vec![[0; 2]; bindings as usize];
        file.read_exact(bytemuck::cast_slice_mut(&mut directory))?;
        validate_lod_directory(&directory, bytes / 4, instances)?;
        if let Some(index) = &mut self.packed_pages {
            index.validate(&directory, instances)?;
        }
        let table = upload_static(ctx, path, bytes, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE)?;
        let allocation = size(&ctx.device, &table);
        self.reserve(allocation)?;
        self.stats.upload_bytes += bytes;
        self.packed_lod = Some(mesh::Flight::packed(table, allocation));
        let kind = if self.packed_pages.is_some() {
            "roots and hierarchy"
        } else {
            "all clusters"
        };
        eprintln!("[core] Resident LOD data ({kind}) {} MiB", allocation >> 20);
        self.packed_capacity = mesh::Capacity::from_counts(
            instances
                .iter()
                .map(|inst| u64::from(directory[inst.material_offset as usize][1])),
        );
        let micro = if visibility::micro_supported(&ctx.device) {
            visibility::micro_directory(&directory, instances).unwrap_or_else(|| {
                eprintln!("[core] Micro hit directory exceeds 32-bit IDs, retaining hardware rasterization");
                Vec::new()
            })
        } else {
            Vec::new()
        };
        // The micro directory uses the high 20 bits. Preserve alpha flags
        // even in hardware-only mode so visibility can skip opaque UV loads.
        for inst in instances {
            inst.pad = (inst.pad & 0xffff_f000)
                | self
                    .binding_alpha
                    .get(&inst.material_offset)
                    .copied()
                    .unwrap_or(0);
        }
        Ok(micro)
    }

    pub(in crate::city) fn read_city_textures(
        &mut self,
        ctx: &mut Dx12Context,
        dir: &Path,
        count: u32,
    ) -> Result<()> {
        let d = ctx.device.clone();
        let mut file = if self.vt.is_none() {
            Some(BufReader::with_capacity(
                4 << 20,
                File::open(dir.join("textures.bin"))?,
            ))
        } else {
            None
        };
        let mut full = if self.vt.is_some() {
            let started = std::time::Instant::now();
            let index = std::env::var_os("VECTIS_VT_INDEX")
                .map(PathBuf::from)
                .unwrap_or_else(|| dir.join("textures.json"));
            let sources = vt_source::load_packed(&index, count)?;
            eprintln!(
                "VT: keeping all {} original BC7 sources, reading mip tails",
                sources.len()
            );
            let tails = vt_source::read_tails(&sources)?;
            eprintln!(
                "[core] VT index and tails read in {:.3}s",
                started.elapsed().as_secs_f64()
            );
            Some(sources.into_iter().zip(tails))
        } else {
            None
        };
        let mut bytes = Vec::new();
        let mut copies = Vec::new();
        let mut raw = Vec::new();
        for i in 0..count {
            let (tex, allocation_bytes) = if let Some(vt) = &mut self.vt {
                let (source, tail) = full
                    .as_mut()
                    .and_then(Iterator::next)
                    .context("missing packed VT source")?;
                let desc = vt::tail_desc(&source);
                raw = tail;
                vt.bind(i, Some(source))?;
                vt.allocate_tail(&d, &desc)?
            } else {
                let file = file.as_mut().context("missing resident texture file")?;
                let mut header = [0u32; 4];
                file.read_exact(bytemuck::cast_slice_mut(&mut header))?;
                let [w, h, srgb, length] = header;
                ensure!(
                    w.is_power_of_two()
                        && h.is_power_of_two()
                        && (4..=16384).contains(&w)
                        && (4..=16384).contains(&h)
                        && srgb <= 1
                        && length <= 1 << 27,
                    "invalid BC7 record {i}"
                );
                raw.resize(length as usize, 0);
                file.read_exact(&mut raw)?;
                let fmt = if srgb != 0 {
                    DXGI_FORMAT_BC7_UNORM_SRGB
                } else {
                    DXGI_FORMAT_BC7_UNORM
                };
                let mut desc = texture_desc(w, h, fmt, D3D12_RESOURCE_FLAG_NONE);
                desc.MipLevels = (w.max(h).ilog2() + 1) as u16;
                let tex = allocate(
                    &d,
                    &desc,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    "resident BC7",
                )?;
                let allocation_bytes = size(&d, &tex);
                (tex, allocation_bytes)
            };
            self.reserve(allocation_bytes)?;
            let mip = mips::bc7(&d, &tex, &raw, &mut bytes)?;
            let descriptor = self.descriptors.take(1)?.start;
            ensure!(descriptor == i, "non-contiguous city texture descriptors");
            unsafe {
                d.CreateShaderResourceView(&tex, None, self.texture_heap.at(i));
            }
            copies.push(TextureCopy {
                target: tex.clone(),
                levels: mip.levels,
            });
            let hash = format!("city-{i}");
            let upload = Transfer {
                op: "upload",
                hash: hash.clone(),
                bytes: mip.payload,
                chunk: ChunkCoord { x: 0, z: 0 },
                descriptor,
                allocation_bytes,
                generation: i as u64 + 1,
                fence: 0,
                completed: None,
            };
            self.textures.insert(
                hash,
                Image {
                    texture: tex,
                    upload,
                },
            );
            self.stats.texture_uploads += 1;
            self.stats.upload_bytes += mip.payload;
            if bytes.len() >= BLOCK || i + 1 == count {
                let source = create_upload_buffer(&d, &bytes, "resident mip upload")?;
                let staging = size(&d, &source);
                self.reserve(staging)?;
                self.stats.uploading += staging;
                self.staged.push(Upload {
                    source,
                    copies: std::mem::take(&mut copies),
                });
                self.flush_staged_immediate(ctx)?;
                bytes.clear();
            }
            if (i + 1) % 4000 == 0 || i + 1 == count {
                eprintln!("Textures {} / {}", i + 1, count);
            }
        }
        if let Some(mut file) = file {
            ensure!(
                file.read(&mut [0])? == 0,
                "unexpected trailing texture data"
            );
        }
        Ok(())
    }

    fn fill_scene(
        &mut self,
        ctx: &mut Dx12Context,
        dir: &Path,
        c: &Counts,
        lod: Option<&Path>,
    ) -> Result<()> {
        let d = ctx.device.clone();
        let mut mats = load_records::<Material>(dir, "materials.bin", c.materials)?;
        if let Some(path) = std::env::var_os("VECTIS_PACKED_DETAIL_UV").filter(|p| !p.is_empty()) {
            detail_uv::apply(
                &mut mats,
                File::open(&path).with_context(|| format!("opening {path:?}"))?,
            )?;
        }
        let excluded = if let Some(path) =
            std::env::var_os("VECTIS_PACKED_EXCLUDE").filter(|p| !p.is_empty())
        {
            exclude::load(
                File::open(&path).with_context(|| format!("opening {path:?}"))?,
                c.instances,
            )?
        } else {
            BTreeSet::new()
        };
        let ids = load_records::<u32>(dir, "bindings.bin", c.bindings)?;
        let mut all_instances = load_records::<Instance>(dir, "instances.bin", c.instances)?;
        self.material_anisotropy = 16;
        let sampler = self.sampler(&d, TextureSamplerDesc::default())?;
        ensure!(ids.iter().all(|&x| x < c.materials), "invalid binding");
        for m in &mut mats {
            ensure!(
                [
                    m.base_tex,
                    m.mr_tex,
                    m.normal_tex,
                    m.occ_tex,
                    m.emissive_tex
                ]
                .iter()
                .all(|&x| x == u32::MAX || x < c.textures),
                "material texture out of range"
            );
            m.base_smp = sampler;
            m.mr_smp = sampler;
            m.normal_smp = sampler;
            m.occ_smp = sampler;
            m.emissive_smp = sampler;
        }
        let mut offsets = BTreeSet::new();
        offsets.insert(ids.len() as u32);
        let mut seen_ids = BTreeSet::new();
        let mut active_instances =
            Vec::with_capacity(all_instances.len().saturating_sub(excluded.len()));
        let mut excluded_hits = 0usize;
        for (raw_slot, inst) in all_instances.iter_mut().enumerate() {
            // The packed format has no authored far draw. Only a successfully
            // uploaded shadow range may populate this slot.
            inst.draws[1] = Draw::default();
            if lod.is_some() {
                inst.draws[0].reserved = inst.material_offset;
            }
            let draw = &inst.draws[0];
            ensure!(
                inst.material_offset < c.bindings
                    && inst.chunk == 0
                    && inst.has_far == 0
                    && draw.base >= 0
                    && (draw.base as u64) < c.vertices
                    && u64::from(draw.first) + u64::from(draw.count) <= c.triangles * 3,
                "invalid city draw {raw_slot}"
            );
            offsets.insert(inst.material_offset);
            ensure!(seen_ids.insert(inst.short_id), "duplicate instance id");
            if excluded.contains(&inst.short_id) {
                excluded_hits += 1;
                continue;
            }
            let slot = active_instances.len() as u32;
            active_instances.push(*inst);
            self.records
                .insert(format!("n{}", inst.short_id), (slot, *inst));
        }
        ensure!(
            excluded_hits == excluded.len(),
            "exclude profile lists {} unknown instance IDs",
            excluded.len() - excluded_hits
        );
        ensure!(
            !active_instances.is_empty(),
            "exclude profile removed every instance"
        );
        if excluded_hits != 0 {
            eprintln!(
                "[core] Excluded {} / {} overlapping or proxy instances",
                excluded_hits, c.instances
            );
        }
        let offsets: Vec<_> = offsets.into_iter().collect();
        for ab in offsets.windows(2) {
            let flags = ids[ab[0] as usize..ab[1] as usize]
                .iter()
                .fold(0, |f, &i| f | mats[i as usize].flags)
                & (MAT_FLAG_ALPHA_MASK | MAT_FLAG_ALPHA_BLEND);
            if flags != 0 {
                self.binding_alpha.insert(ab[0], flags);
            }
            if flags & MAT_FLAG_ALPHA_MASK != 0 {
                let mut textures: Vec<_> = ids[ab[0] as usize..ab[1] as usize]
                    .iter()
                    .map(|&id| &mats[id as usize])
                    .filter(|m| m.flags & MAT_FLAG_ALPHA_MASK != 0 && m.base_tex != u32::MAX)
                    .map(|m| m.base_tex)
                    .collect();
                textures.sort_unstable();
                textures.dedup();
                self.packed_cutouts.insert(ab[0], textures);
            }
        }
        let vb_size = c.vertices.checked_mul(32).context("vertex size overflow")?;
        let ib_size = c.triangles.checked_mul(12).context("index size overflow")?;
        ensure!(
            vb_size + ib_size < self.budget
                && vb_size <= u32::MAX as u64
                && ib_size <= u32::MAX as u64,
            "geometry exceeds budget"
        );
        eprintln!(
            "Uploading {} vertices, {} indices",
            c.vertices,
            c.triangles * 3
        );
        let geometry = std::time::Instant::now();
        let vb = upload_static(
            ctx,
            &dir.join("vertices.bin"),
            vb_size,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        )?;
        // Reserve the mandatory IB first. Optional shadow indices get only
        // the space left after the resident LOD, active slots and textures.
        let allocation = |bytes| unsafe {
            d.GetResourceAllocationInfo(0, &[buffer_desc(bytes)])
                .SizeInBytes
        };
        let blend = packed_blend::prepare(dir, &all_instances, &ids, &mats)?;
        let blend_bytes = bytemuck::cast_slice(&blend.indices);
        let required = ib_size + blend_bytes.len() as u64;
        ensure!(
            required <= u32::MAX as u64,
            "packed BLEND indices exceed DX12 index view"
        );
        let mandatory_ib = allocation(required);
        self.reserve(size(&d, &vb) + mandatory_ib)?;
        let micro = if let Some(path) = lod {
            self.load_packed_lod(ctx, path, c.bindings, &mut active_instances)?
        } else {
            Vec::new()
        };
        self.arenas[MATERIAL].push(&mats)?;
        self.arenas[BINDING].push(&ids)?;
        self.stats.instance_uploads = active_instances.len() as u64;
        self.stats.material_uploads = c.materials as u64;
        self.rebuild_active_slots(&d)?;
        self.resident = self.library.chunks.clone();
        let textures = std::time::Instant::now();
        self.read_city_textures(ctx, dir, c.textures)?;
        let texture_time = textures.elapsed();
        eprintln!(
            "[core] Textures ready in {:.3}s including reads",
            texture_time.as_secs_f64()
        );
        let spare = (self.budget - self.stats.bytes).min(u32::MAX as u64 - required);
        let shadows = shadow_lod::prepare(lod, c, &all_instances, spare);
        let tail = bytemuck::cast_slice(&shadows.indices);
        let expanded = required + tail.len() as u64;
        let fits = allocation(expanded) <= mandatory_ib + spare;
        let ib = upload_with_tail(
            ctx,
            &dir.join("indices.bin"),
            ib_size,
            D3D12_RESOURCE_STATE_INDEX_BUFFER,
            if fits { tail } else { &[] },
            blend_bytes,
        )?;
        let uploaded = unsafe { ib.GetDesc().Width };
        if uploaded > required {
            self.reserve(size(&d, &ib) - mandatory_ib)?;
            shadows.apply(&mut active_instances);
            for (slot, record) in self.records.values_mut() {
                record.draws[1] = active_instances[*slot as usize].draws[1];
            }
        }
        if let Some(path) = lod {
            let base = self.view_base + lighting::LIGHT_VIEWS;
            if let Some(data) = traversal::load(
                ctx,
                path,
                c.bindings,
                &all_instances,
                self.texture_heap.at(base + TRAVERSAL_SRV),
                self.budget - self.stats.bytes,
            )? {
                self.reserve(data.bytes)?;
                self.stats.upload_bytes += data.payload;
                self.packed_traversal = Some(data);
            }
            if let Some(data) = cones::load(
                ctx,
                dir,
                path,
                &all_instances,
                &mats,
                &ids,
                self.texture_heap.at(base + CONES_SRV),
                self.budget - self.stats.bytes,
            )? {
                self.reserve(data.bytes)?;
                self.stats.upload_bytes += data.payload;
                self.packed_cones = Some(data);
            }
        }
        // The optional directory must not displace geometry, shadows or textures.
        if !micro.is_empty() {
            let base = self.view_base + lighting::LIGHT_VIEWS;
            if let Some(table) = PackedTable::upload(
                ctx,
                micro.as_flattened(),
                self.texture_heap.at(base + MICRO_SRV),
                self.budget - self.stats.bytes,
                "micro triangle IDs",
            )? {
                self.reserve(table.bytes)?;
                self.stats.upload_bytes += table.payload;
                eprintln!("[core] Micro hit directory {} KiB", table.bytes >> 10);
                self.packed_micro = Some(table);
            }
        }
        // Compact BLEND ranges follow the optional shadow indices. Their base
        // must use the actual allocation after a possible shadow fallback.
        let blend_first = ((uploaded - blend_bytes.len() as u64) / 4) as u32;
        self.packed_blend = Some(blend.queue(&self.blend_instances, blend_first)?);
        self.arenas[INSTANCE].push(&active_instances)?;
        self.packed_geometry = Some([vb, ib]);
        self.stats.geometry_uploads = 1;
        self.stats.upload_bytes += vb_size + uploaded;
        eprintln!(
            "[core] Geometry uploaded in {:.3}s, {} KiB shadow and {} KiB extra BLEND indices",
            (geometry.elapsed() - texture_time).as_secs_f64(),
            (uploaded - required) >> 10,
            blend_bytes.len() >> 10,
        );
        eprintln!(
            "Ready: {} instances, {} MiB scene allocations",
            self.records.len(),
            self.stats.bytes >> 20
        );
        Ok(())
    }
}

impl Renderer {
    /// Open an offline packed static scene for indexed rendering. This layout
    /// is independent of streamed .vworld revisions. Use only local trusted packs.
    pub fn open_packed_scene(dir: &Path, budget: u64, debug: bool) -> Result<Self> {
        Self::open_packed_scene_with_lod(dir, budget, debug, None)
    }

    /// Attach a trusted, index-only cluster table built for this specific pack.
    /// Its allocation counts toward the scene budget. Indexed draws remain available
    /// for shadows, transparency, reference views and devices without mesh shaders.
    pub fn open_packed_scene_with_lod(
        dir: &Path,
        budget: u64,
        debug: bool,
        lod: Option<&Path>,
    ) -> Result<Self> {
        let c: Counts = serde_json::from_reader(File::open(dir.join("geometry.json"))?)?;
        ensure!(
            c.vertices > 0
                && c.vertices <= u32::MAX as u64 / 32
                && c.triangles > 0
                && c.triangles <= u32::MAX as u64 / 12
                && (1..=500_000).contains(&c.instances)
                && (1..=200_000).contains(&c.textures)
                && (1..=200_000).contains(&c.materials)
                && (1..=4_000_000).contains(&c.bindings),
            "invalid packed scene counts"
        );
        let catalog = world::AssetCatalogManifest {
            format_version: 0,
            world_revision: "resident".into(),
            importer_version: 0,
            import_settings: Default::default(),
            assets: Default::default(),
            geometries: Default::default(),
            materials: Default::default(),
            textures: Default::default(),
        };
        let library = Library {
            root: dir.into(),
            catalog,
            far: Default::default(),
            cluster_lods: Default::default(),
            cluster_pages: Default::default(),
            mesh_keys: Default::default(),
            mesh_pages: Vec::new(),
            chunks: vec![ChunkCoord { x: 0, z: 0 }],
            chunk_size: 1024.,
            sun: [123., 51.],
            ids: Default::default(),
        };
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/city_packed.hlsl");
        let mut r = Self::with_shader(
            library,
            &AdapterSelection::default(),
            debug,
            false,
            budget,
            path,
        )?;
        let lod = lod.filter(|_| {
            r.adapter()
                .capabilities
                .as_ref()
                .is_some_and(|c| c.supports_mesh_shaders)
        });
        let s = &mut r.storage;
        let d = &r.ctx.device;
        for (slot, arena) in [
            (
                INSTANCE,
                Arena::new::<Instance>(d, c.instances.into(), "packed instances")?,
            ),
            (
                MATERIAL,
                Arena::new::<Material>(d, c.materials.into(), "packed materials")?,
            ),
            (
                BINDING,
                Arena::new::<u32>(d, c.bindings.into(), "packed bindings")?,
            ),
        ] {
            s.stats.bytes -= size(d, &s.arenas[slot].buf);
            s.reserve(size(d, &arena.buf))?;
            s.arenas[slot] = arena;
        }
        s.view_base = c.textures;
        let extra = if let Some(path) = lod.filter(|p| p.extension().is_some_and(|e| e == "vg-bin"))
        {
            let base = c.textures + lighting::LIGHT_VIEWS + VIEW_EXTRA_SRVS + vt::DESCRIPTORS;
            let index = mesh::packed::Index::open(path, base)?;
            let descriptors = index.descriptors();
            s.packed_pages = Some(index);
            descriptors
        } else {
            0
        };
        s.texture_heap = Heap::new(
            d,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            c.textures + lighting::LIGHT_VIEWS + VIEW_EXTRA_SRVS + vt::DESCRIPTORS + extra,
            true,
            "packed texture table",
        )?;
        s.descriptors = FreeList::new(c.textures);
        if vt::enabled() {
            let vt = vt::Runtime::new(
                d,
                &s.texture_heap,
                c.textures + lighting::LIGHT_VIEWS + VIEW_EXTRA_SRVS,
                c.textures,
            )?;
            s.reserve(vt.atlas_budget_bytes())?;
            s.vt = Some(vt);
        }
        s.fill_scene(&mut r.ctx, dir, &c, lod)?;
        Ok(r)
    }
}

#[test]
fn packed_lod_directory_uses_binding_offsets_and_limits_batches() {
    let mut directory = [[7, 2], [0, 0], [121, 4]];
    let mut instances = [Instance::default(); 3];
    instances[1].material_offset = 2;
    assert!(validate_lod_directory(&directory, 320, &instances).is_ok());
    // Word six holds the node pointer. Empty slots may not be referenced,
    // nor may any range overrun the table or 65535 groups of 32 meshlets.
    for entry in [[6, 1], [7, 0], [319, 2], [u32::MAX, 5]] {
        directory[2] = entry;
        assert!(validate_lod_directory(&directory, 320, &instances).is_err());
    }
    directory[2] = [121, 65535 * 32 + 1];
    assert!(validate_lod_directory(&directory, 3_000_000, &instances).is_err());
    instances[1].material_offset = 3;
    assert!(validate_lod_directory(&directory, 320, &instances).is_err());
}
