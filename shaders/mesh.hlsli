// Expand instance draws to compute jobs. u2 is private to the packet builder.
StructuredBuffer<Command> meshDraws : register(t9);
ByteAddressBuffer drawCount : register(t10);
static const uint CLUSTER_BATCH = 32;

// Dense tables use the geometry key. Sparse tables have a per-instance cut,
// with (cluster | (level+1)<<24, descriptor) pairs after the slot directory.
uint meshTableEntry(uint slot, uint key) {
#ifdef VECTIS_PACKED_SCENE
    return key * 2u;
#else
    return pageTable[0] == 0xffffffffu ? 1u + slot * 2u : key * 2u;
#endif
}

#ifdef VECTIS_PACKED_SCENE
// Each mesh keeps a prefix ordered by descending parent error. The first
// unavailable page sets an inclusive error floor, including sibling groups
// that straddle a page boundary. All instances still choose their own cut.
uint2 packedCut(uint key, uint total) {
    if (packedCutSrv == 0) return uint2(total, 0);
    ByteAddressBuffer cut = ResourceDescriptorHeap[packedCutSrv];
    return cut.Load2(key * 8u);
}
uint packedWord(uint base, uint word) {
    [branch] if ((base & 0x80000000u) == 0u) return pageTable[base + word];
    uint page = (base & 0x7fffffffu) >> 14;
    ByteAddressBuffer detail = ResourceDescriptorHeap[NonUniformResourceIndex(packedPageBase + page)];
    return detail.Load(4u * ((base & 16383u) + word));
}
bool lodFits(Instance inst, uint node, float floorError);
#include "cluster_traversal.hlsli"
#include "cones.hlsli"
#endif

// One persistent list of 32-wide batches per instance stream. Reuse it for
// the diagnostic depth and colour draws. Dispatches never depend on CPU readback.
ByteAddressBuffer jobs : register(t11);
RWByteAddressBuffer visible : register(u11); // hardware count, tile tasks, then uint2 records
RWByteAddressBuffer indirectArgs : register(u12);
static const uint ROW = 512;
static const uint MESH_LIMIT = 65535u;
uint3 grid(uint n) { return uint3(min(n, ROW), (n + ROW - 1u) / ROW, 1u); }

[numthreads(1,1,1)]
void ResetJobs() { fragments.Store(0, 0); }

[numthreads(1,1,1)]
void BeginClusters() {
    visible.Store4(0, 0);
    indirectArgs.Store3(0, grid(jobs.Load(0)));
}

// Emit exact 1D ranges. No padded workgroup can reach a page-table read.
// The first DWORD is the ExecuteIndirect count, even for an empty stream.
[numthreads(1,1,1)]
void PrepareMesh() {
    uint n = visible.Load(0);
    uint packets = min(drawSlot, (n + MESH_LIMIT - 1u) / MESH_LIMIT);
    indirectArgs.Store(0, packets);
    for (uint i = 0u; i < packets; ++i) {
        uint start = i * MESH_LIMIT;
        uint count = min(n-start, MESH_LIMIT);
        indirectArgs.Store2(4u + 20u*i, uint2(start, count));
        indirectArgs.Store3(12u + 20u*i, uint3(count, 1u, 1u));
    }
}

#ifdef VECTIS_MICRO
#include "micro.hlsli"
#endif

[numthreads(64,1,1)]
void BuildClusterArgs(uint3 id : SV_DispatchThreadID) {
    if (id.x >= drawCount.Load(0)) return;
    Command cmd = meshDraws[id.x];
    Instance inst = instances[cmd.slot];
    uint key = cmd.lod == 0 ? inst.nearMesh.reserved : inst.farMesh.reserved;
    uint n = pageTable[meshTableEntry(cmd.slot, key) + 1];
#ifdef VECTIS_PACKED_SCENE
    uint2 limit = packedCut(key, n);
    n = limit.x;
    [branch] if (packedAux.x != 0u) {
        uint lanes = traversalWork(inst, key, limit);
        if (lanes != 0u && lanes * 2u <= n) {
            // The packed draw's low bit remains the LOD selector. Carry
            // exact work size to the last compute group without another search.
            cmd.lod |= lanes << 1u;
            n = lanes;
        }
    }
#endif
    uint groups = (n + CLUSTER_BATCH - 1) / CLUSTER_BATCH;
    uint start;
    fragments.InterlockedAdd(0, groups, start);
    for (uint i=0u; i<groups; ++i)
        fragments.Store3(4u + (start+i)*12u, uint3(cmd.slot,cmd.lod,i*CLUSTER_BATCH));
}

#ifdef VECTIS_PACKED_SCENE

// Reflection in Y preserves the half-integer sample grid, including odd
// viewports. Expand by four raster steps for snapping and projection error.
bool missesSamples(float2 lo, float2 hi) {
    float2 halfSize = 0.5 * counts.zw;
    float2 first = floor(lo * halfSize + (halfSize + (0.5 - 1.0 / 64.0)));
    float2 last  = floor(hi * halfSize + (halfSize + (0.5 + 1.0 / 64.0)));
    return any(first == last);
}

// Project an enclosing interval before fetching any vertex. For p = c+d,
// p.xy/p.w - c.xy/c.w = (d.xy - (c.xy/c.w)*d.w)/(c.w+d.w).
// Bound numerator and denominator independently. Never decide near a clip
// plane. Both the depth-only and the colour pass use the same predicate.
bool tinyBounds(float3 center, float3 extent, out uint tile) {
    tile = 0xffffffffu;
    float4 q = float4(center, 1);
    float w = dot(rows[3], q);
    float dw = dot(abs(rows[3].xyz), extent);
    float z = dot(rows[2], q);
    float dz = dot(abs(rows[2].xyz), extent);
    if (w - dw <= 1e-5 || z <= dz || z + dz >= w - dw) return false;
    float2 mid = float2(dot(rows[0], q), dot(rows[1], q)) / w;
    float2 r = float2(dot(abs(rows[0].xyz), extent), dot(abs(rows[1].xyz), extent));
    float2 h = (r + abs(mid) * dw) / (w - dw);
    if (!all(abs(mid) + h < 1.0)) return false;
#ifdef VECTIS_MICRO
    tile = microTile(mid, h);
#endif
    return missesSamples(mid - h, mid + h);
}
#endif

// All children of a replacement group evaluate the same parent predicate.
// Nested spheres and monotone accumulated error make this a cut of the tree:
// a group is emitted iff it fits the pixel budget and its parent does not.
bool lodFits(Instance inst, uint node, float floorError) {
    float error = asfloat(pageTable[node + 4]);
    if (error <= floorError) return true;
    if (clusterLodError <= 0.0) return false;
    float3 scales = abs(inst.scale);
    float scale = max(scales.x, max(scales.y, scales.z));
    float distanceZ = 1.0;
    if (lodConfig.w == 1.0) {
        float3 local = asfloat(uint3(pageTable[node], pageTable[node+1], pageTable[node+2]));
        float3 rel = origins[inst.chunk].xyz + (inst.position + quatRotate(inst.rotation, local * inst.scale));
        distanceZ = dot(planes[4].xyz, rel) - scale * asfloat(pageTable[node+3]);
        if (distanceZ <= lodConfig.z) return false;
    }
    return (0.5 * lodConfig.x * scale) * error <= clusterLodError * distanceZ;
}

bool selectedCluster(Instance inst, uint nodes, uint cluster, float floorError) {
    if (nodes == 0u) return true;
    uint node = nodes + cluster * 7u;
    uint parent = pageTable[node + 5];
    if (!lodFits(inst, node, floorError)) return false;
    if (parent == 0xffffffffu) return true;
    return !lodFits(inst, nodes + parent * 7u, floorError);
}

uint denseTier(uint firstPage, uint cluster) {
    uint nodes = pageTable[firstPage - 1u];
    if (nodes == 0u) return 0u;
    uint node = nodes + cluster * 7u;
    uint lod = pageTable[node + 6u];
    return (lod != 0u || pageTable[node + 5u] != 0xffffffffu) ? lod + 1u : 0u;
}

// Each wave reserves a contiguous range of hardware work. There is no
// per-instance mesh dispatch and no assumption about the native wave size.
[numthreads(32,1,1)]
void ClassifyClusters(uint lane : SV_GroupIndex, uint3 id : SV_GroupID) {
    uint job = id.y * ROW + id.x;
    if (job >= jobs.Load(0)) return;
    uint3 item = jobs.Load3(4u + job * 12u);
    uint slot = item.x;
    uint lod = item.y;
    uint key = (lod & 1u) == 0u ? instances[slot].nearMesh.reserved : instances[slot].farMesh.reserved;
    uint entry = meshTableEntry(slot, key);
    uint firstPage = pageTable[entry];
    uint count = pageTable[entry + 1];
    float floorError = 0.0;
#ifdef VECTIS_PACKED_SCENE
    uint2 limit = packedCut(key, count);
    count = limit.x;
    floorError = asfloat(limit.y);
    bool sparse = false;
    uint lanes = lod >> 1u;
    uint work = lanes != 0u ? lanes : count;
    uint visited = 0u;
    uint coneReason = 0u;
#else
    bool sparse = pageTable[0] == 0xffffffffu;
    uint work = count;
#endif
    uint first = item.z;
    uint cluster = first + lane;
    bool live = false, hidden = false, tiny = false;
    uint tile = 0xffffffffu;
    Instance inst = instances[slot];
    uint nodes = 0;
    if (!sparse) nodes = pageTable[firstPage - 1u];
    bool selected = false;
    if (cluster < work) {
#ifdef VECTIS_PACKED_SCENE
        [branch] if (lanes != 0u) {
            selected = walkCluster(inst, key, nodes, count, floorError, first + lane, cluster, visited);
        } else
#endif
        {
            selected = selectedCluster(inst, nodes, cluster, floorError);
        }

    }
    if (selected) {
#ifdef VECTIS_PACKED_SCENE
        // Packed records use absolute u32 offsets. The two float3 bounds
        // surround nv and nt, followed by original indices and local triangles.
        uint base = pageTable[firstPage + cluster];
        float3 lo = asfloat(uint3(packedWord(base,0), packedWord(base,1), packedWord(base,2)));
        float3 hi = asfloat(uint3(packedWord(base,4), packedWord(base,5), packedWord(base,6)));
#else
        uint descriptor, sourceId;
        if (sparse) {
            sourceId = pageTable[firstPage + cluster * 2] & 0x00ffffffu;
            descriptor = pageTable[firstPage + cluster * 2 + 1];
        } else {
            sourceId = cluster;
            descriptor = pageTable[firstPage + cluster/16];
        }
        ByteAddressBuffer packed = ResourceDescriptorHeap[NonUniformResourceIndex(descriptor)];
        uint base = (sourceId%16)*4096;
        float3 lo = asfloat(packed.Load3(base)), hi = asfloat(packed.Load3(base+16));
#endif
        float3 lc = (lo + hi) * 0.5 * inst.scale;
        float3 le = (hi - lo) * 0.5 * inst.scale;
        float3 center = origins[inst.chunk].xyz + (inst.position + quatRotate(inst.rotation, lc));
        float3x3 rot = quatToMat3(inst.rotation);
        float3 ax = float3(rot[0][0], rot[1][0], rot[2][0]);
        float3 ay = float3(rot[0][1], rot[1][1], rot[2][1]);
        float3 az = float3(rot[0][2], rot[1][2], rot[2][2]);
        bool rejected = false;
        [unroll] for (uint i=0; i<6; ++i) {
            float4 plane = planes[i], ap = abs(plane);
            precise float d = dotOrdered(plane.xyz, center) + plane.w;
            precise float r = (abs(dotOrdered(plane.xyz, ax)) * le.x
                             + abs(dotOrdered(plane.xyz, ay)) * le.y)
                             + abs(dotOrdered(plane.xyz, az)) * le.z;
            precise float tol = 1e-5*(1+dotOrdered(ap.xyz,abs(center))+ap.w+r);
            rejected = rejected || d+r < -tol;
        }
#if defined(VECTIS_CLUSTER_HIZ) || defined(VECTIS_PACKED_SCENE)
        if (!rejected) {
            float3 extent = abs(ax) * le.x + abs(ay) * le.y + abs(az) * le.z;
            // Be conservative about the different f32 operation order when
            // transforming an AABB versus each indexed vertex.
            extent += 1e-5 * (1.0 + abs(center) + extent + abs(inst.position));
#ifdef VECTIS_PACKED_SCENE
            coneReason = coneReject(inst, key, cluster, center, extent);
            rejected = coneReason != 0u;
            if (!rejected && packedSubpixel != 0u && tinyBounds(center, extent, tile)) {
                rejected = true;
                tiny = true;
            }
#endif
#if defined(VECTIS_CLUSTER_HIZ)
            if (!rejected && occludedBounds(center, extent, false)) {
                rejected = true;
                hidden = true;
            }
#endif
        }
#endif
        live = !rejected;
    }
    bool hw = live;
#ifdef VECTIS_MICRO
    // Low bits are the OR of the material flags across this binding range.
    if (live && tile != 0xffffffffu && (inst.pad & 5u) == 0u)
        hw = !binCluster(tile, slot, cluster);
#endif
    uint rank = WavePrefixCountBits(hw);
    uint size = WaveActiveCountBits(hw);
    uint start = 0u;
    if (WaveIsFirstLane() && size != 0u) visible.InterlockedAdd(0, size, start);
    start = WaveReadLaneFirst(start);
    if (hw) visible.Store2(16u + (start + rank)*8u, uint2(slot,cluster | ((lod & 1u) << 31u)));

#ifndef VECTIS_LOD_DEPTH
    uint tested = WaveActiveCountBits(selected);
    uint culled = WaveActiveCountBits(selected && !live);
    uint occluded = WaveActiveCountBits(hidden);
    uint skipped = WaveActiveCountBits(first + lane < work && !selected);
#ifdef VECTIS_PACKED_SCENE
    uint smalls = WaveActiveCountBits(tiny);
    uint visits = WaveActiveSum(visited);
    uint cones = WaveActiveCountBits(coneReason == 1u);
    uint excluded = WaveActiveCountBits(coneReason == 2u);
    if (lane == 0u && first == 0u && lanes != 0u) {
        meshStats.InterlockedAdd(56, count);
        meshStats.InterlockedAdd(60, lanes);
        meshStats.InterlockedAdd(40, count - lanes);
    }
#endif
    if (WaveIsFirstLane()) {
        if (tested != 0u) meshStats.InterlockedAdd(0, tested);
        if (culled != 0u) meshStats.InterlockedAdd(4, culled);
        if (occluded != 0u) meshStats.InterlockedAdd(12, occluded);
        if (skipped != 0u) meshStats.InterlockedAdd(40, skipped);
#ifdef VECTIS_PACKED_SCENE
        if (smalls != 0u) meshStats.InterlockedAdd(52, smalls);
        if (visits != 0u) meshStats.InterlockedAdd(64, visits);
        if (cones != 0u) meshStats.InterlockedAdd(68, cones);
        if (excluded != 0u) meshStats.InterlockedAdd(72, excluded);
#endif
    }
#endif
}

groupshared float2 clusterNdc[64];
groupshared uint clusterFlags;
#ifdef VECTIS_VIS_WRITE
// Visibility only needs interpolants that participate in alpha masking.
struct HitVertex {
    float4 clip : SV_Position;
    float2 uv0 : TEXCOORD0;
    float2 uv1 : TEXCOORD1;
    nointerpolation uint mid : MATERIAL;
    float alpha : COLOR;
};
#endif
struct TriangleVisibility {
    bool reject : SV_CullPrimitive;
#ifdef VECTIS_VIS_WRITE
    nointerpolation uint2 identity : VIS_ID;
#endif
};
// Divide once per vertex. The sentinel keeps any clipped triangle, including
// near-plane intersections, in the hardware clipper. Use bit tests for NaNs
// and infinities even when DXC enables fast math.
float2 cullNdc(float4 p) {
    uint4 bits = asuint(p);
    bool valid = bits.w > asuint(1e-6f) && bits.w < asuint(1e20f) &&
                 bits.z > 0u && bits.z < bits.w && all(asuint(abs(p.xy)) <= bits.ww);
    return valid ? p.xy / p.w : 2.0;
}

// 0: keep, 1: back face, 2: no single-sample center within the triangle bounds.
uint rejectReason(uint3 indices) {
    float2 a = clusterNdc[indices.x], b = clusterNdc[indices.y], c = clusterNdc[indices.z];
    float2 hi = max(a, max(b, c));
    if (any(hi > 1.0)) return 0u;
    float2 halfSize = 0.5 * counts.zw;
    if ((clusterFlags & MAT_FLAG_DOUBLE_SIDED) == 0u) {
        float2 u = (b - a) * halfSize, v = (c - a) * halfSize;
        float area = u.x * v.y - u.y * v.x;
        float margin = (dot(abs(u) + abs(v), float2(1,1)) + 1.0) * (1.0 / 64.0);
        if (area < -margin) return 1u;
    }
#ifdef VECTIS_PACKED_SCENE
    if (packedSubpixel != 0u) {
        float2 lo = min(a, min(b, c));
        if (missesSamples(lo, hi)) return 2u;
    }
#endif
    return 0u;
}

[outputtopology("triangle")]
[numthreads(64,1,1)]
void DrawClusters(uint lane : SV_GroupIndex, uint3 group : SV_GroupID,
#ifdef VECTIS_VIS_WRITE
                  out vertices HitVertex verts[64],
#else
                  out vertices Interpolants verts[64],
#endif
                  out indices uint3 tris[64],
                  out primitives TriangleVisibility visibility[64]) {
    uint index = group.x;
    uint2 workItem = visible.Load2(16u + (drawSlot + index)*8u);
    uint slot = workItem.x;
    Instance inst = instances[slot];
    uint cluster = workItem.y & 0x7fffffffu;
    uint lod = workItem.y >> 31u;
    uint key = lod == 0u ? inst.nearMesh.reserved : inst.farMesh.reserved;
    uint firstPage = pageTable[meshTableEntry(slot, key)];
    uint tier;
#ifdef VECTIS_PACKED_SCENE
    tier = denseTier(firstPage, cluster);
    uint base = pageTable[firstPage + cluster];
    uint nv = packedWord(base,3), nt = packedWord(base,7);
#else
    uint descriptor;
    if (pageTable[0] == 0xffffffffu) {
        uint record = pageTable[firstPage + cluster*2];
        descriptor = pageTable[firstPage + cluster*2+1];
        cluster = record & 0x00ffffffu;
        tier = record >> 24;
    } else {
        descriptor = pageTable[firstPage + cluster/16];
        tier = denseTier(firstPage, cluster);
    }
    ByteAddressBuffer packed = ResourceDescriptorHeap[descriptor];
    uint base = (cluster%16)*4096;
    uint magic = packed.Load(base + 4092);
    bool isVms2 = magic == 0x32534d56u;
    bool isVms3 = magic == 0x33534d56u;
    uint nv = packed.Load(base + 12), nt = packed.Load(base + 28);
#endif
    SetMeshOutputCounts(nv, nt);
    uint level = tier != 0u ? tier - 1u : 0u;
#if !defined(VECTIS_LOD_DEPTH) || defined(VECTIS_VIS_WRITE)
    if (lane == 0) {
        meshStats.InterlockedAdd(8, nt);
        if (tier != 0u) meshStats.InterlockedAdd(16u + min(level,5u)*4u, 1u);
    }
#endif
    if (lane < nv) {
#ifdef VECTIS_PACKED_SCENE
        uint vertexId = (uint)inst.nearMesh.base + packedWord(base,8u + lane);
#ifdef VECTIS_VIS_WRITE
        // Opaque visibility only needs position and the primitive binding
        // for face culling. Alpha-tested bindings additionally need UVs and alpha.
        Vertex v = (Vertex)0;
        PackedCityVertex raw = packedCityVertices[vertexId];
        v.position = raw.position;
        v.primitive = raw.tangentSegment >> 20;
        [branch] if ((inst.pad & 5u) != 0u) {
            v.color = raw.rgba;
            v.uv0 = f16tof32(uint2(raw.tex0, raw.tex0 >> 16));
            v.uv1 = f16tof32(uint2(raw.tex1, raw.tex1 >> 16));
        }
#else
        Vertex v = fetchVertex(vertexId);
#endif
#else
        Vertex v;
        v.color = 0xffffffffu;
        if (isVms2 || isVms3) {
            uint p = base + 32 + (isVms3 ? 64 : 60) * lane;
            v.position = asfloat(packed.Load3(p));
            v.normal = asfloat(packed.Load3(p + 12));
            v.tangent = asfloat(packed.Load4(p + 24));
            v.uv0 = asfloat(packed.Load2(p + 40));
            v.uv1 = asfloat(packed.Load2(p + 48));
            v.primitive = packed.Load(p + 56);
            if (isVms3) v.color = packed.Load(p + 60);
        } else {
            uint p = base + 32 + 36 * lane;
            v.position = asfloat(packed.Load3(p));
            v.normal = asfloat(packed.Load3(p + 12));
            v.tangent = float4(1.0, 0.0, 0.0, 1.0);
            v.uv0 = asfloat(packed.Load2(p + 24));
            v.uv1 = v.uv0;
            v.primitive = packed.Load(p + 32);
        }
#endif
        Interpolants o = transformVertex(inst, v);
        clusterNdc[lane] = cullNdc(o.clip);
        if (lane == 0) {
            clusterFlags = materials[o.mid].flags;
#ifdef VECTIS_PACKED_SCENE
            if (coneSingleSided(inst, inst.nearMesh.reserved, cluster)) clusterFlags &= ~MAT_FLAG_DOUBLE_SIDED;
#endif
        }
#ifdef VECTIS_VIS_WRITE
        HitVertex hv;
        hv.clip = o.clip;
        hv.uv0 = o.uv0;
        hv.uv1 = o.uv1;
        hv.mid = o.mid;
        hv.alpha = o.tint.a;
        verts[lane] = hv;
#else
        // Use the original meshlet index, independent of compacted dispatch order.
        if (viewportMode() == 7u) o.sid = (inst.shortId * 0x9e3779b9u) ^ cluster;
        if (viewportMode() == 8u) o.sid = tier != 0u ? level + 3u : (inst.hasFar != 0u ? lod : 2u);
        verts[lane] = o;
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    uint reason = 0u;
    if (lane < nt) {
#ifdef VECTIS_PACKED_SCENE
        uint tri = packedWord(base,8u + nv + lane);
#else
        uint triBase = base + 32 + (isVms3 ? 64 * 59 : (isVms2 ? 60 * 60 : 36 * 64));
        uint tri = packed.Load(triBase + 4 * lane);
#endif
        uint3 indices = uint3(tri, tri >> 8, tri >> 16) & 255;
        reason = rejectReason(indices);
        TriangleVisibility result;
#ifdef VECTIS_VIS_WRITE
        // Slot zero is valid. Reserve the all-zero clear value for the sky.
        result.identity = uint2((slot + 1u) | (lane << 24u), base);
#endif
        result.reject = reason != 0u;
        visibility[lane] = result;
        tris[lane] = indices;
    }
#if !defined(VECTIS_LOD_DEPTH) || defined(VECTIS_VIS_WRITE)
    uint backs = WaveActiveCountBits(reason == 1u);
    if (WaveIsFirstLane() && backs != 0) meshStats.InterlockedAdd(44, backs);
#ifdef VECTIS_PACKED_SCENE
    uint tiny = WaveActiveCountBits(reason == 2u);
    if (WaveIsFirstLane() && tiny != 0) meshStats.InterlockedAdd(48, tiny);
#endif
#endif
}
