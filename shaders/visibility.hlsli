#ifdef VECTIS_VIS_WRITE
// The hardware depth test selects one sample per pixel. Store a page-relative
// cluster record and its triangle lane, which remain pinned until retire.
uint4 VisibilityPS(HitVertex i, bool front : SV_IsFrontFace,
                   nointerpolation uint2 identity : VIS_ID) : SV_Target0 {
    Material m = materials[i.mid];
    if (cullBackFace(m.flags, front)) discard;
    alphaMaskDiscard(m, i.uv0, i.uv1, i.alpha);
    return uint4(identity.x | (front ? 0u : 0x80000000u), identity.y, asuint(i.clip.z), 0u);
}
#endif

#ifdef VECTIS_VIS_RESOLVE
// Homogeneous edge functions also work for triangles straddling w=0.
// Preserve perspective correction for both UV gradients at silhouette pixels.
float3 visWeights(float3 x, float3 y) {
    float3 w = cross(x,y);
    float det = dot(w, 1.0);
    return abs(det) > 1e-24 ? w / det : float3(1,0,0);
}

Interpolants visibleSample(float2 screen, out bool front, out uint2 id) {
    // Helper lanes can be one pixel outside an odd-sized viewport.
    uint2 pixel = min(uint2(screen), counts.zw - 1u);
    Texture2D<uint4> hits = ResourceDescriptorHeap[packedAux.z];
    uint3 hit = hits.Load(int3(pixel, 0)).xyz;
#ifdef VECTIS_MICRO
    uint2 sw = microBuffer.Load2((pixel.y * counts.z + pixel.x) * 8u);
    [branch] if (sw.y > hit.z) {
        ByteAddressBuffer directory = ResourceDescriptorHeap[packedAux.w];
        uint2 bucket = directory.Load2((sw.x >> 12u) * 8u);
        hit.x = (bucket.x + 1u) | ((sw.x & 63u) << 24u) | ((sw.x & 64u) << 25u);
        hit.y = pageTable[bucket.y + ((sw.x >> 7u) & 31u)];
        hit.z = sw.y;
        meshStats.InterlockedAdd(80, 1u);
    }
#endif
    id = hit.xy;
    // Discard alone does not terminate pixel helper lanes. Never use the
    // clear sentinel as a packed slot or a bindless page index.
#ifdef VECTIS_PACKED_SCENE
    uint slotLimit = vsmConfig.w != 0u ? vsmConfig.w : max(counts.x, counts.y);
#else
    uint slotLimit = max(counts.x, counts.y);
#endif
    if ((hit.x & 0xffffffu) == 0u || (hit.x & 0xffffffu) > slotLimit) {
        id = 0;
        front = true;
        return (Interpolants)0;
    }
    uint slot = (hit.x & 0xffffffu) - 1u;
    uint lane = (hit.x >> 24u) & 63u;
    front = (hit.x & 0x80000000u) == 0u;
    uint base = hit.y;
    uint tri = packedWord(base, 8u + packedWord(base,3u) + lane);
    uint3 local = uint3(tri,tri >> 8u,tri >> 16u) & 255u;
    Instance inst = instances[slot];
    uint start = uint(inst.nearMesh.base);
    Interpolants a = transformVertex(inst,fetchVertex(start + packedWord(base,8u+local.x)));
    Interpolants b = transformVertex(inst,fetchVertex(start + packedWord(base,8u+local.y)));
    Interpolants c = transformVertex(inst,fetchVertex(start + packedWord(base,8u+local.z)));
    float2 step = float2(2,-2) / counts.zw;
    float2 ndc = screen * step + float2(-1,1);
    float3 w = float3(a.clip.w,b.clip.w,c.clip.w);
    float3 x = float3(a.clip.x,b.clip.x,c.clip.x) - ndc.x*w;
    float3 y = float3(a.clip.y,b.clip.y,c.clip.y) - ndc.y*w;
    float3 bary = visWeights(x,y);
    float2 signXY = 1.0 - 2.0 * float2(pixel & 1u);
    float3 dbx = (visWeights(x - signXY.x*step.x*w,y) - bary)*signXY.x;
    float3 dby = (visWeights(x,y - signXY.y*step.y*w) - bary)*signXY.y;
    float4 uvA = float4(a.uv0,a.uv1), uvB = float4(b.uv0,b.uv1), uvC = float4(c.uv0,c.uv1);
    visDx = (uvB-uvA)*dbx.y + (uvC-uvA)*dbx.z;
    visDy = (uvB-uvA)*dby.y + (uvC-uvA)*dby.z;
    float4 uv = uvA + (uvB-uvA)*bary.y + (uvC-uvA)*bary.z;
    Interpolants i = a;
    i.clip = float4(screen,asfloat(hit.z),1.0);
    i.world = a.world*bary.x + b.world*bary.y + c.world*bary.z;
    i.normal = a.normal*bary.x + b.normal*bary.y + c.normal*bary.z;
    i.tangent = a.tangent*bary.x + b.tangent*bary.y + c.tangent*bary.z;
    i.tint = a.tint*bary.x + b.tint*bary.y + c.tint*bary.z;
    i.uv0 = uv.xy;
    i.uv1 = uv.zw;
    return i;
}
#endif
