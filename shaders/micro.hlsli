// Tile sizes are determined by a histogram. The hardware list grows up,
// temporary software candidates grow down in the same allocation. Every
// surviving cluster takes exactly one slot, even when all map to one tile.
RWByteAddressBuffer bins : register(u13);
static const uint TILE = 16u;
uint2 tileCount() { return (counts.zw + TILE - 1u) / TILE; }
uint numTiles() { uint2 n = tileCount(); return n.x * n.y; }
uint poolLimit() { return min(numTiles() * 128u, 1u << 24u); }
uint candidateOffset(uint index) { return 16u + (drawLod - 1u - index)*8u; }
uint clusterOffset(uint index) { return numTiles()*4u + index*8u; }

[numthreads(8,8,1)]
void ClearMicro(uint3 id : SV_DispatchThreadID) {
    if (all(id.xy < counts.zw))
        microBuffer.Store2((id.x + id.y * counts.z) * 8u, 0u);
}

[numthreads(8,8,1)]
void ClearTiles(uint3 id : SV_DispatchThreadID) {
    uint2 n = tileCount();
    if (all(id.xy < n)) bins.Store((id.x + id.y*n.x)*4u, 0u);
}

// All geometry is in front of the near plane and strictly inside the
// viewport. Keep clip intersections, wide bounds and tile seams in hardware.
uint microTile(float2 mid, float2 h) {
    float2 halfSize = 0.5 * counts.zw;
    float2 center = (1.0 + mid) * halfSize;
    float2 extent = h * halfSize + 1.0/64.0;
    uint2 a = uint2(floor(center - extent + 0.5));
    uint2 b = uint2(floor(center + extent + 0.5));
    if (any(b <= a) || any(b-a > 4u) || any((a/TILE) != ((b-1u)/TILE))) return 0xffffffffu;
    return a.x/TILE + (a.y/TILE)*tileCount().x;
}

bool binCluster(uint tile, uint slot, uint cluster) {
    uint base = 0u;
    uint n = WaveActiveCountBits(true);
    if (WaveIsFirstLane()) visible.InterlockedAdd(4u, n, base);
    uint index = WaveReadLaneFirst(base) + WavePrefixCountBits(true);
    if (index >= poolLimit()) {
        meshStats.InterlockedAdd(84u, 1u);
        return false;
    }
    uint identity = (instances[slot].pad & 0xfffff000u) + (cluster << 7u);
    visible.Store2(candidateOffset(index), uint2(tile, identity));
    bins.InterlockedAdd(tile*4u, 1u);
    return true;
}

// Each occupied tile gets one contiguous span. Scatter advances the cursor
// in-place, so the next phase only needs the sorted list and global count.
[numthreads(8,8,1)]
void PrepareTiles(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= tileCount())) return;
    uint tile = id.x + id.y*tileCount().x;
    if (tile == 0u) {
        uint total = min(visible.Load(4u), poolLimit());
        indirectArgs.Store3(0,grid((total+63u)/64u));
        indirectArgs.Store3(12,grid(total));
    }
    uint n = bins.Load(tile*4u);
    if (n == 0u) return;
    uint start;
    visible.InterlockedAdd(8u,n,start);
    bins.Store(tile*4u,start);
    meshStats.InterlockedAdd(92u, 1u);
}

[numthreads(64,1,1)]
void ScatterTiles(uint lane : SV_GroupIndex, uint3 id : SV_GroupID) {
    uint i = (id.y*ROW + id.x)*64u + lane;
    if (i >= min(visible.Load(4u), poolLimit())) return;
    uint2 candidate = visible.Load2(candidateOffset(i));
    uint dst;
    bins.InterlockedAdd(candidate.x*4u, 1u, dst);
    bins.Store2(clusterOffset(dst), candidate);
}

uint denseTier(uint firstPage, uint cluster);
groupshared float3 tileVertices[64];
groupshared uint tileFlags;
float edge2(float2 a, float2 b) { return a.x*b.y - a.y*b.x; }
// Bottom-up raster coordinates, with directed edges in CCW order.
bool topLeft(float2 edge) { return edge.y < 0.0 || (edge.y == 0.0 && edge.x < 0.0); }

// Each lane owns one primitive. Coordinates are snapped to 8 subpixel bits
// relative to the tile so edge signs and top-left ties remain exact.
uint rasterTileTriangle(uint3 indices, uint identity, uint2 origin) {
    float3 a = tileVertices[indices.x], b = tileVertices[indices.y], c = tileVertices[indices.z];
    float area = edge2(b.xy-a.xy, c.xy-a.xy);
    if (area == 0.0) return 2u;
    if (area < 0.0) {
        if ((tileFlags & MAT_FLAG_DOUBLE_SIDED) == 0u) return 1u;
        float3 temp = b; b = c; c = temp;
        area = -area;
        identity |= 64u;
    }
    int2 lo = max(0, int2(ceil(min(a.xy,min(b.xy,c.xy))-0.5)));
    int2 hi = min(int2(min(TILE, counts.zw-origin))-1, int2(floor(max(a.xy,max(b.xy,c.xy))-0.5)));
    bool3 top = bool3(topLeft(c.xy-b.xy),topLeft(a.xy-c.xy),topLeft(b.xy-a.xy));
    bool hit = false;
    for (int y=lo.y; y<=hi.y; ++y)
    for (int x=lo.x; x<=hi.x; ++x) {
        float2 p = float2(x,y) + 0.5;
        float3 edges = float3(edge2(b.xy-p,c.xy-p),edge2(c.xy-p,a.xy-p),edge2(a.xy-p,b.xy-p));
        if (any(edges < 0.0) || any((edges == 0.0) & !top)) continue;
        float z = saturate(dot(edges, float3(a.z,b.z,c.z))/area);
        uint2 pixel = origin + uint2(x,y);
        uint addr = (pixel.x + (counts.w - 1u - pixel.y)*counts.z)*8u;
        uint64_t key = (uint64_t(asuint(z)) << 32u) | uint64_t(identity);
        uint64_t prior;
        microBuffer.InterlockedMax64(addr, key, prior);
        hit = true;
    }
    return hit ? 3u : 2u;
}

[numthreads(64,1,1)]
void RasterTiles(uint lane : SV_GroupIndex, uint3 id : SV_GroupID) {
    uint task = id.y * ROW + id.x;
    if (task >= min(visible.Load(4u),poolLimit())) return;
    uint2 item = bins.Load2(clusterOffset(task));
    uint tile = item.x;
    uint2 origin = uint2(tile % tileCount().x, tile / tileCount().x) * TILE;
    ByteAddressBuffer directory = ResourceDescriptorHeap[packedAux.w];
    uint slot = directory.Load((item.y >> 12u)*8u);
    Instance inst = instances[slot];
    uint cluster = (item.y - (inst.pad & 0xfffff000u)) >> 7u;
    uint key = inst.nearMesh.reserved;
    uint first = pageTable[key*2u];
    uint base = pageTable[first + cluster];
    uint nv = packedWord(base, 3u), nt = packedWord(base, 7u);
    if (lane < nv) {
        uint vertex = uint(inst.nearMesh.base) + packedWord(base, 8u+lane);
        float3 local = packedCityVertices[vertex].position;
        float3 rel = origins[inst.chunk].xyz + (inst.position + quatRotate(inst.rotation, local * inst.scale));
        float4 q = float4(rel,1);
        float3 ndc = float3(dot(rows[0],q),dot(rows[1],q),dot(rows[2],q))/dot(rows[3],q);
        float2 px = (ndc.xy+1.0) * (0.5*counts.zw) - float2(origin);
        tileVertices[lane] = float3(round(px*256.0)/256.0, ndc.z);
        if (lane == 0u) {
            uint primitive = packedCityVertices[vertex].tangentSegment >> 20u;
            tileFlags = materials[bindings[inst.materialOffset + primitive]].flags;
            if (coneSingleSided(inst,key,cluster)) tileFlags &= ~MAT_FLAG_DOUBLE_SIDED;
            meshStats.InterlockedAdd(8u, nt);
            meshStats.InterlockedAdd(88u, 1u);
            uint tier = denseTier(first, cluster);
            if (tier != 0u) meshStats.InterlockedAdd(16u+min(5u,tier-1u)*4u, 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint reason = 0u;
    if (lane < nt) {
        uint tri = packedWord(base, 8u+nv+lane);
        uint3 indices = uint3(tri,tri>>8u,tri>>16u) & 255u;
        uint identity = item.y + lane;
        reason = rasterTileTriangle(indices, identity, origin);
    }
    uint back = WaveActiveCountBits(reason == 1u);
    uint empty = WaveActiveCountBits(reason == 2u);
    uint hits = WaveActiveCountBits(reason == 3u);
    if (WaveIsFirstLane()) {
        if (back != 0u) meshStats.InterlockedAdd(44u, back);
        if (empty != 0u) meshStats.InterlockedAdd(48u, empty);
        if (hits != 0u) meshStats.InterlockedAdd(76u, hits);
    }
}
