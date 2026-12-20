// GPU-generated ExecuteIndirect packets: slot, selected LOD, DispatchMesh(x,y,z).
// u2 is scratch for this compute pass only, separate from overdraw fragments.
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
#endif

[numthreads(64,1,1)]
void BuildClusterArgs(uint3 id : SV_DispatchThreadID) {
    if (id.x >= drawCount.Load(0)) return;
    Command cmd = meshDraws[id.x];
    Instance inst = instances[cmd.slot];
    uint key = cmd.lod == 0 ? inst.nearMesh.reserved : inst.farMesh.reserved;
    uint n = pageTable[meshTableEntry(cmd.slot, key) + 1];
#ifdef VECTIS_PACKED_SCENE
    n = packedCut(key, n).x;
#endif
    uint groups = (n + CLUSTER_BATCH - 1) / CLUSTER_BATCH;
    // ARG_STRIDE in city/mesh.rs. Each command independently covers one instance.
    uint offset = id.x * 20;
    fragments.Store2(offset, uint2(cmd.slot, cmd.lod));
    fragments.Store3(offset + 8, uint3(groups, 1, 1));
}

struct ClusterPayload {
    uint slot;
    uint firstPage;
    uint clusters[CLUSTER_BATCH];
};
groupshared ClusterPayload payload;
groupshared uint liveMask;
groupshared uint hiddenMask;
groupshared uint lodMask;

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

// One lane per meshlet. The masks preserve source order even on devices
// where the group spans several waves. No history-only occlusion decisions.
[numthreads(32,1,1)]
void Amplify(uint lane : SV_GroupIndex, uint3 id : SV_GroupID) {
    uint key = drawLod == 0 ? instances[drawSlot].nearMesh.reserved : instances[drawSlot].farMesh.reserved;
    uint entry = meshTableEntry(drawSlot, key);
    uint firstPage = pageTable[entry];
    uint count = pageTable[entry + 1];
    float floorError = 0.0;
#ifdef VECTIS_PACKED_SCENE
    uint2 limit = packedCut(key, count);
    count = limit.x;
    floorError = asfloat(limit.y);
    bool sparse = false;
#else
    bool sparse = pageTable[0] == 0xffffffffu;
#endif
    uint first = id.x * CLUSTER_BATCH;
    uint cluster = first + lane;
    if (lane == 0) {
        payload.slot = drawSlot;
        payload.firstPage = firstPage;
        liveMask = 0;
        hiddenMask = 0;
        lodMask = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    uint bit = 1u << lane;
    Instance inst = instances[drawSlot];
    uint nodes = 0;
    if (!sparse) nodes = pageTable[firstPage - 1u];
    bool selected = false;
    if (cluster < count) {
        selected = selectedCluster(inst, nodes, cluster, floorError);
        if (!selected) InterlockedOr(lodMask, bit);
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
#if defined(VECTIS_CLUSTER_HIZ)
        if (!rejected) {
            float3 extent = abs(ax) * le.x + abs(ay) * le.y + abs(az) * le.z;
            // Be conservative about the different f32 operation order when
            // transforming an AABB versus each indexed vertex.
            extent += 1e-5 * (1.0 + abs(center) + extent + abs(inst.position));
            if (occludedBounds(center, extent, false)) {
                rejected = true;
                InterlockedOr(hiddenMask, bit);
            }
        }
#endif
        if (!rejected) InterlockedOr(liveMask, bit);
    }
    GroupMemoryBarrierWithGroupSync();
    uint live = countbits(liveMask);
    if ((liveMask & bit) != 0)
        payload.clusters[countbits(liveMask & (bit - 1u))] = cluster;
    if (lane == 0) {
#ifndef VECTIS_LOD_DEPTH
        uint tested = min(CLUSTER_BATCH, count - first) - countbits(lodMask);
        meshStats.InterlockedAdd(0, tested);
        meshStats.InterlockedAdd(4, tested - live);
        meshStats.InterlockedAdd(12, countbits(hiddenMask));
        if (lodMask != 0) meshStats.InterlockedAdd(40, countbits(lodMask));
#endif
    }
    DispatchMesh(live, 1, 1, payload);
}

groupshared float4 clusterClip[64];
groupshared uint clusterFlags;
struct TriangleVisibility { bool reject : SV_CullPrimitive; };

// Leave near-plane intersections and subpixel winding ambiguity to the
// rasterizer. Its SV_IsFrontFace result is the final authority in the PS.
bool definitelyBackFacing(uint3 indices) {
    if ((clusterFlags & MAT_FLAG_DOUBLE_SIDED) != 0u) return false;
    float4 a = clusterClip[indices.x], b = clusterClip[indices.y], c = clusterClip[indices.z];
    if (min(min(a.w, b.w), c.w) <= 0.0 || a.z >= a.w || b.z >= b.w || c.z >= c.w) return false;
    if (any(abs(a.xy) > a.w) || any(abs(b.xy) > b.w) || any(abs(c.xy) > c.w)) return false;
    float2 u = (b.xy / b.w - a.xy / a.w) * (0.5 * counts.zw);
    float2 v = (c.xy / c.w - a.xy / a.w) * (0.5 * counts.zw);
    float area = u.x * v.y - u.y * v.x;
    float margin = (dot(abs(u) + abs(v), float2(1,1)) + 1.0) * (1.0 / 64.0);
    return area < -margin;
}

[outputtopology("triangle")]
[numthreads(64,1,1)]
void DrawClusters(uint lane : SV_GroupIndex, uint3 group : SV_GroupID,
                  in payload ClusterPayload data,
                  out vertices Interpolants verts[64], out indices uint3 tris[64],
                  out primitives TriangleVisibility visibility[64]) {
    Instance inst = instances[data.slot];
    uint cluster = data.clusters[group.x];
    uint tier;
#ifdef VECTIS_PACKED_SCENE
    tier = denseTier(data.firstPage, cluster);
    uint base = pageTable[data.firstPage + cluster];
    uint nv = packedWord(base,3), nt = packedWord(base,7);
#else
    uint descriptor;
    if (pageTable[0] == 0xffffffffu) {
        uint record = pageTable[data.firstPage + cluster*2];
        descriptor = pageTable[data.firstPage + cluster*2+1];
        cluster = record & 0x00ffffffu;
        tier = record >> 24;
    } else {
        descriptor = pageTable[data.firstPage + cluster/16];
        tier = denseTier(data.firstPage, cluster);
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
#ifndef VECTIS_LOD_DEPTH
    if (lane == 0) {
        meshStats.InterlockedAdd(8, nt);
        if (tier != 0u) meshStats.InterlockedAdd(16u + min(level,5u)*4u, 1u);
    }
#endif
    if (lane < nv) {
#ifdef VECTIS_PACKED_SCENE
        Vertex v = fetchVertex((uint)inst.nearMesh.base + packedWord(base,8u + lane));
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
        clusterClip[lane] = o.clip;
        if (lane == 0) clusterFlags = materials[o.mid].flags;
        // Use the original meshlet index, independent of compacted dispatch order.
        if (viewportMode() == 7u) o.sid = (inst.shortId * 0x9e3779b9u) ^ cluster;
        if (viewportMode() == 8u) o.sid = tier != 0u ? level + 3u : (inst.hasFar != 0u ? drawLod : 2u);
        verts[lane] = o;
    }
    GroupMemoryBarrierWithGroupSync();
    bool rejected = false;
    if (lane < nt) {
#ifdef VECTIS_PACKED_SCENE
        uint tri = packedWord(base,8u + nv + lane);
#else
        uint triBase = base + 32 + (isVms3 ? 64 * 59 : (isVms2 ? 60 * 60 : 36 * 64));
        uint tri = packed.Load(triBase + 4 * lane);
#endif
        uint3 indices = uint3(tri, tri >> 8, tri >> 16) & 255;
        rejected = definitelyBackFacing(indices);
        TriangleVisibility result;
        result.reject = rejected;
        visibility[lane] = result;
        tris[lane] = indices;
    }
#ifndef VECTIS_LOD_DEPTH
    uint backs = WaveActiveCountBits(rejected);
    if (WaveIsFirstLane() && backs != 0) meshStats.InterlockedAdd(44, backs);
#endif
}
