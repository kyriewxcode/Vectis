// V0.5 M26 Shadows: 3-axis snapped CSM, PCSS soft solar shadows, and 4x4 non-DXR spot shadow atlas.
// Included by shaders/city.hlsl after cbuffer View, scene buffers, and math/alphaMask helpers.

static const uint V05_FLAG_SOFT_SHADOWS = 1u << 0u;
static const uint V05_FLAG_LOCAL_SHADOWS = 1u << 1u;
static const uint V05_FLAG_CAPTURE = 1u << 2u;
static const uint V05_FLAG_CLUSTER_ORTHO = 1u << 3u;
static const uint V05_FLAG_LOCAL_LIGHTS_ACTIVE = 1u << 4u;
static const uint V05_IBL_FLAG_SPLIT_SUM = 1u << 0u;

static const float V05_GOLDEN_ANGLE = 2.39996323;
static const float CSM_BLEND_START = 0.87;

float ignHash(float2 screenPos) {
    return frac(52.9829189 * frac(dot(floor(screenPos), float2(0.06711056, 0.00583715))));
}

float2 vogelDisk(uint idx, uint count, float phi) {
    float r = sqrt((float(idx) + 0.5) / float(count));
    float theta = float(idx) * V05_GOLDEN_ANGLE + phi;
    float s, c;
    sincos(theta, s, c);
    return float2(c, s) * r;
}

// Sunlight in camera-relative light space. All three axes (east, north, sun Z)
// are snapped in f64 on the CPU before conversion to float. Depth grows toward the sun.
float2 lightPoint(float3 p) {
    return float2(dot(p, lightEast.xyz), dot(p, lightNorth.xyz));
}

float lightDepth(float3 p) {
    return 0.5 + (dot(p, sun.xyz) - v05SunShadow.x) / 32768.0;
}

float2 lightClip(float3 p, uint level) {
    float4 c = cascades[level];
    return (lightPoint(p) - c.xy) * c.z;
}

float2 tileOrigin(uint level) {
    return float2(level & 1u, level >> 1u);
}

#ifdef VECTIS_PACKED_SCENE
// The logical 2048x2048 window starts at a texel corner. Increasing virtual
// Y points south, whereas lightPoint returns north as its second component.
float2 vsmTexel(float3 p, uint level) {
    return (lightPoint(p) - vsmOrigin[level].xy) * float2(1.0, -1.0) / cascades[level].w;
}

float vsmDepth(float3 p, uint level) {
    // Cached pages survive camera motion. Both sides must compare in world Z.
    float worldDepth = dot(p, sun.xyz) + vsmOrigin[level].z;
    return 0.5 + worldDepth / 32768.0;
}

uint2 vsmUnpackXY(uint packed) {
    return uint2(packed & 0xffffu, packed >> 16u);
}
#endif

// Sweep the caster towards possible receivers, clipping the interval of
// distances against the four side planes. An offscreen caster can still
// shadow visible pixels. SkyPS also draws ground beyond the far clip plane.
bool shadowCanReachView(float3 center, float3 extent, float guard) {
    float enter = 0.0, leave = 3.4e38;
    // Enclose both axes of the filter footprint in world coordinates.
    float3 padded = extent + 1.415 * guard + 1e-5 * (1.0 + abs(center));
    [unroll] for (uint i = 0u; i < 4u; ++i) {
        float4 plane = planes[i];
        float d = dot(plane.xyz, center) + plane.w + dot(abs(plane.xyz), padded);
        float slope = dot(plane.xyz, sun.xyz);
        // Ignore nearly parallel planes rather than risk a false rejection.
        if (slope > 1e-5) leave = min(leave, d / slope);
        if (slope < -1e-5) enter = max(enter, d / slope);
    }
    return enter <= leave + 1e-4 * max(1.0, enter);
}

[numthreads(64, 1, 1)]
void SunCull(uint3 id : SV_DispatchThreadID) {
    if (id.x >= counts.x) return;
    uint slot = activeSlots[id.x];
    Instance inst = instances[slot];
    float3 p = inst.center + origins[inst.chunk].xyz;
    float2 center = lightPoint(p);
    float2 size = float2(
        dot(inst.extent, abs(lightEast.xyz)),
        dot(inst.extent, abs(lightNorth.xyz))
    );
    float taps = (v05Diag.z & V05_FLAG_SOFT_SHADOWS) != 0u
        ? max(2.5, v05SunShadow.w) : 2.0;
    [unroll] for (uint level = 0u; level < 4u; ++level) {
        float4 c = cascades[level];
        if (any((abs(center - c.xy) - size) * c.z > 1.00001)) continue;
        float guard = (taps + 2.0) * c.w + min(1.45 * c.w, 0.65);
        if (!shadowCanReachView(p, inst.extent, guard)) continue;
        // A receiver strictly inside the previous cascade's unblended core
        // never samples this tile. Keep the full footprint of the coarser
        // tile's normal offset, blocker/filter taps, bilinear and rounding.
        if (level > 0u) {
            float4 inner = cascades[level - 1u];
            if (all((abs(center - inner.xy) + size + guard) * inner.z < CSM_BLEND_START))
                continue;
        }
        uint i;
        stats.InterlockedAdd(0, 1, i);
        // At most four commands per resident slot, one per atlas tile.
#ifdef VECTIS_PACKED_SCENE
        // Packed far draws contain only shadow indices. Keep the near tile
        // exact and limit the world-space root error to a fraction of a
        // shadow texel. This test is independent of camera visibility/Hi-Z.
        float rootError = asfloat(inst.farMesh.reserved);
        bool useFar = level > 0u && clusterLodError > 0.0 && inst.farMesh.count != 0u
            && rootError > 0.0 && rootError <= min(clusterLodError, 0.75) * c.w;
#else
        bool useFar = inst.hasFar != 0u && max(size.x, size.y) < 3.0 * c.w;
#endif
        DrawRange draw = inst.nearMesh;
        if (useFar) draw = inst.farMesh;
        Command outCmd = { slot, (level << 1u) | (uint)useFar, draw.count, 1u, draw.first, draw.base, 0u };
        commands[i] = outCmd;
    }
}

struct SunVertex {
    nointerpolation uint residentMask : TEXCOORD2;
    float4 clip : SV_Position;
    float4 edges : SV_ClipDistance0;
    float2 uv0 : TEXCOORD0;
    float2 uv1 : TEXCOORD1;
    float alpha : COLOR;
    nointerpolation uint mid : MATERIAL;
};

SunVertex SunVS(uint id : SV_VertexID) {
    Instance inst = instances[drawSlot];
    uint level = drawLod >> 1u;
    uint first = (drawLod & 1u) != 0u ? inst.farMesh.base : inst.nearMesh.base;
    Vertex v = fetchVertex(first + id);
    float3 p = origins[inst.chunk].xyz
        + (inst.position + quatRotate(inst.rotation, v.position * inst.scale));
    SunVertex o;
    o.residentMask = 0u;
#ifdef VECTIS_PACKED_SCENE
    [branch] if (vsmConfig.x != 0u) {
        // The indirect command encodes a dirty rectangle instead of a cascade.
        uint4 rect = vsmRects[level];
        uint cascade = rect.x;
        o.residentMask = uint(cascade >= vsmConfig.z);
        float2 local = vsmTexel(p, cascade) - float2(vsmUnpackXY(rect.y) << 7u);
        float2 physical = float2(vsmUnpackXY(rect.z) << 7u) + local;
        float2 extent = float2(vsmUnpackXY(rect.w) << 7u);
        // Clip in rectangle-local texels. Neighboring physical pages can belong
        // to other cascades and may not be rewritten during this frame.
        o.edges = float4(local, extent - local);
        o.clip = float4(physical * float2(1.0 / 2048.0, -1.0 / 2048.0) + float2(-1.0, 1.0),
                        vsmDepth(p, cascade), 1.0);
    } else
#endif
    {
        float2 xy = lightClip(p, level);
        o.edges = float4(1.0 + xy, 1.0 - xy);
        o.clip = float4(0.5 * xy + (tileOrigin(level) - 0.5) * float2(1.0, -1.0), lightDepth(p), 1.0);
    }
    o.uv0 = v.uv0;
    o.uv1 = v.uv1;
    o.alpha = vertexColor(v).a;
    o.mid = bindings[inst.materialOffset + v.primitive];
    return o;
}

void SunPS(SunVertex i) {
    alphaMaskDiscard(materials[i.mid], i.uv0, i.uv1, i.alpha, i.residentMask != 0u);
}

// Clamped bilinear depth comparison strictly inside [tileMin, tileMax].
float sampleShadowBilinear(
    Texture2D<float> atlas,
    float2 px,
    float compare,
    int2 tileMin,
    int2 tileMax
) {
    float2 f = frac(px);
    int2 p00 = clamp(int2(floor(px)), tileMin, tileMax);
    int2 p10 = clamp(p00 + int2(1, 0), tileMin, tileMax);
    int2 p01 = clamp(p00 + int2(0, 1), tileMin, tileMax);
    int2 p11 = clamp(p00 + int2(1, 1), tileMin, tileMax);
    float s00 = compare >= atlas.Load(int3(p00, 0)) ? 1.0 : 0.0;
    float s10 = compare >= atlas.Load(int3(p10, 0)) ? 1.0 : 0.0;
    float s01 = compare >= atlas.Load(int3(p01, 0)) ? 1.0 : 0.0;
    float s11 = compare >= atlas.Load(int3(p11, 0)) ? 1.0 : 0.0;
    return lerp(lerp(s00, s10, f.x), lerp(s01, s11, f.x), f.y);
}

void sunReceiverAndBias(
    float3 p,
    float3 n,
    uint level,
    out float3 receiver,
    out float bias,
    out float stepSize,
    out float sinTheta
) {
    stepSize = cascades[level].w;
    float facing = saturate(dot(n, sun.xyz));
    sinTheta = sqrt(max(1.0 - facing * facing, 0.0));
    // Clamp world normal bias on large cascades (r >= 384 m) to prevent peter-panning.
    float maxNormalBias = (level == 0u) ? 0.12 : ((level == 1u) ? 0.22 : ((level == 2u) ? 0.32 : 0.65));
    float normalBias = min((0.35 + 1.10 * sinTheta) * stepSize, maxNormalBias);
    receiver = p + n * normalBias;
    float slopeTan = min(sinTheta / max(facing, 0.05), 4.0);
    bias = stepSize * (0.42 + 0.55 * slopeTan) / 32768.0;
}

void csmReceiverAndCompare(
    float3 p, float3 n, uint level, out float3 receiver,
    out float compare, out float stepSize, out float sinTheta
) {
    float bias;
    sunReceiverAndBias(p, n, level, receiver, bias, stepSize, sinTheta);
    compare = lightDepth(receiver) + bias;
}

#ifdef VECTIS_PACKED_SCENE
// Return a zero-based physical page or an invalid sentinel. Check before
// looking up the packed four-ID vector, including at logical window edges.
uint vsmPage(uint level, int2 texel) {
    if (any(uint2(texel) >= 2048u)) return 0xffffffffu;
    uint2 page = uint2(texel) >> 7u;
    uint i = level * 256u + page.y * 16u + page.x;
    return vsmTable[i >> 2u][i & 3u] - 1u;
}

int2 vsmPageBase(uint page) {
    return int2(page & 31u, page >> 5u) * 128;
}

// Only the two-texel border needs per-tap translation. Negative visibility
// requests a retry of the complete filter on a coarser level.
float vsmBorderPCF(Texture2D<float> atlas, uint level, float2 texel, float compare, float2x2 rot) {
    float sum = 0.0;
    float weight = 0.0;
    [loop] for (int y = -2; y <= 2; ++y) {
        [loop] for (int x = -2; x <= 2; ++x) {
            float2 grid = float2(x, y);
            int2 tap = int2(floor(texel + mul(rot, grid * 0.62)));
            uint page = vsmPage(level, tap);
            if (page >= 1024u) return -1.0;
            int2 coord = vsmPageBase(page) + (tap & 127);
            float w = exp(-0.28 * dot(grid, grid));
            sum += w * (compare >= atlas.Load(int3(coord, 0)) ? 1.0 : 0.0);
            weight += w;
        }
    }
    return sum / weight;
}

float vsmVisibility(float3 p, float3 n, uint level, float2 screenPos) {
    Texture2D<float> atlas = ResourceDescriptorHeap[lighting.x];
    float s, c;
    sincos(ignHash(screenPos) * (2.0 * PI), s, c);
    float2x2 rot = float2x2(c, -s, s, c);
    [loop] for (uint l = level; l < 4u; ++l) {
        float3 receiver;
        float bias, stepSize, sinTheta;
        sunReceiverAndBias(p, n, l, receiver, bias, stepSize, sinTheta);
        float2 texel = vsmTexel(receiver, l);
        int2 center = int2(floor(texel));
        uint page = vsmPage(l, center);
        if (page >= 1024u) continue;
        float compare = vsmDepth(receiver, l) + bias;
        int2 local = center & 127;
        // The furthest rotated tap is sqrt(8)*0.62 < 2 texels from the center.
        [branch] if (any(local < 2) || any(local > 125)) {
            float border = vsmBorderPCF(atlas, l, texel, compare, rot);
            if (border >= 0.0) return border;
            continue;
        }
        // All 25 taps address one page. Round in logical space before applying
        // the integer translation so a relocated tile doesn't shift the filter.
        int2 offset = vsmPageBase(page) + local - center;
        float sum = 0.0;
        float weight = 0.0;
        [unroll] for (int y = -2; y <= 2; ++y) {
            [unroll] for (int x = -2; x <= 2; ++x) {
                float2 grid = float2(x, y);
                float w = exp(-0.28 * dot(grid, grid));
                int2 coord = int2(floor(texel + mul(rot, grid * 0.62))) + offset;
                sum += w * (compare >= atlas.Load(int3(coord, 0)) ? 1.0 : 0.0);
                weight += w;
            }
        }
        return sum / weight;
    }
    return 1.0;
}
#endif

// 5x5 rotated Gaussian-weighted PCF clamped strictly within the cascade's atlas tile.
float visibilityPCF(float3 p, float3 n, uint level, float2 screenPos) {
#ifdef VECTIS_PACKED_SCENE
    [branch] if (vsmConfig.x != 0u) return vsmVisibility(p, n, level, screenPos);
#endif
    float3 receiver;
    float compare, stepSize, sinTheta;
    csmReceiverAndCompare(p, n, level, receiver, compare, stepSize, sinTheta);
    float2 xy = lightClip(receiver, level);
    int2 tileMin = int2(tileOrigin(level)) * int(lighting.w);
    int2 tileMax = tileMin + int2(int(lighting.w) - 1, int(lighting.w) - 1);
    float2 px = (tileOrigin(level) + xy * float2(0.5, -0.5) + 0.5) * float(lighting.w) - 0.5;
    Texture2D<float> atlas = ResourceDescriptorHeap[lighting.x];
    float angle = ignHash(screenPos) * (2.0 * PI);
    float sA, cA;
    sincos(angle, sA, cA);
    float2x2 rot = float2x2(cA, -sA, sA, cA);
    float value = 0.0;
    float wSum = 0.0;
    [unroll] for (int y = -2; y <= 2; ++y) {
        [unroll] for (int x = -2; x <= 2; ++x) {
            float2 grid = float2(x, y);
            float w = exp(-0.28 * dot(grid, grid));
            float2 off = mul(rot, grid * 0.62);
            int2 coord = clamp(int2(floor(px + off + 0.5)), tileMin, tileMax);
            float closest = atlas.Load(int3(coord, 0));
            value += w * (compare >= closest ? 1.0 : 0.0);
            wSum += w;
        }
    }
    return value / max(wSum, 1e-6);
}

// M26 PCSS: 16-tap IGN Vogel blocker search (clamped to tile, early-out 1.0 when 0 blockers)
// -> contact-hardening penumbra [0.75, 10.0] texels -> 16-tap variable-radius Vogel PCF.
float visibilityPCSS(float3 p, float3 n, uint level, float2 screenPos) {
    float3 receiver;
    float compare, stepSize, sinTheta;
    csmReceiverAndCompare(p, n, level, receiver, compare, stepSize, sinTheta);
    float2 xy = lightClip(receiver, level);
    int2 tileMin = int2(tileOrigin(level)) * int(lighting.w);
    int2 tileMax = tileMin + int2(int(lighting.w) - 1, int(lighting.w) - 1);
    float2 px = (tileOrigin(level) + xy * float2(0.5, -0.5) + 0.5) * float(lighting.w) - 0.5;
    Texture2D<float> atlas = ResourceDescriptorHeap[lighting.x];

    float phi = ignHash(screenPos) * (2.0 * PI);
    float tanSun = max(v05SunShadow.y, 1e-5);
    float maxTexels = max(v05SunShadow.w, 1.0);
    float searchRadius = clamp((2.0 * 32.0 * tanSun) / stepSize, 2.5, maxTexels);

    float blockerSum = 0.0;
    uint blockerCount = 0u;
    [loop] for (uint k = 0u; k < 16u; ++k) {
        float2 off = vogelDisk(k, 16u, phi) * searchRadius;
        int2 coord = clamp(int2(floor(px + off + 0.5)), tileMin, tileMax);
        float d = atlas.Load(int3(coord, 0));
        if (d > compare) {
            blockerSum += d;
            blockerCount += 1u;
        }
    }
    if (blockerCount == 0u) {
        return 1.0;
    }

    float avgBlocker = blockerSum / float(blockerCount);
    float receiverDepth = lightDepth(receiver);
    float dBlockerM = max((avgBlocker - receiverDepth) * 32768.0, 0.0);
    float worldPenumbraM = 2.0 * dBlockerM * tanSun;
    float filterRadius = clamp(worldPenumbraM / stepSize, 0.75, maxTexels);

    float phi2 = phi + 1.04719755;
    float pcfCompare = compare + (0.06 * filterRadius * stepSize * (0.25 + 0.75 * sinTheta)) / 32768.0;
    float lit = 0.0;
    [loop] for (uint j = 0u; j < 16u; ++j) {
        float2 off = vogelDisk(j, 16u, phi2) * filterRadius;
        lit += sampleShadowBilinear(atlas, px + off, pcfCompare, tileMin, tileMax);
    }
    return lit * (1.0 / 16.0);
}

float sunlightLevel(float3 p, float3 n, uint level, float2 screenPos, bool soft) {
    return soft
        ? visibilityPCSS(p, n, level, screenPos)
        : visibilityPCF(p, n, level, screenPos);
}

float sunlight(float3 p, float3 n, float2 screenPos) {
    if (lighting.x == 0xffffffff) return 1.0;
    bool soft = (v05Diag.z & V05_FLAG_SOFT_SHADOWS) != 0u;
    float2 uv = lightPoint(p);
    uint chosen = 4u;
    float edgeM = 0.0;
    [unroll] for (uint level = 0u; level < 4u; level++) {
        float2 a = abs(uv - cascades[level].xy) * cascades[level].z;
        float m = max(a.x, a.y);
        if (chosen == 4u && m < 0.985) {
            chosen = level;
            edgeM = m;
        }
    }
    if (chosen >= 4u) return 1.0;
    float visibility = sunlightLevel(p, n, chosen, screenPos, soft);
    if (edgeM > CSM_BLEND_START) {
        float next = chosen < 3u ? sunlightLevel(p, n, chosen + 1u, screenPos, soft) : 1.0;
        visibility = lerp(visibility, next, smoothstep(CSM_BLEND_START, 0.985, edgeM));
    }
    return visibility;
}

// ---------------------------------------------------------------------------
// M26 Non-DXR 4x4 2048x2048 Spot Shadow Atlas (512x512 per tile, up to 16 spots)
// ---------------------------------------------------------------------------

// 112-byte GPU record matching crates/vectis-rhi-dx12/src/city/local_lights.rs::SpotShadowMat.
struct SpotShadowMat {
    float4 rows[4];
    float4 originNear; // xyz = camera-relative spot position, w = near
    float4 dirFar;     // xyz = unit spot direction, w = far (range)
    float4 biasTile;   // x = shadow_bias, y = tileX (0..3), z = tileY (0..3), w = tan(outer)
};

[numthreads(64, 1, 1)]
void SpotShadowCullCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= counts.x) return;
    if (v05LocalShadow.y == 0xffffffff) return;
    uint spotCount = min(v05LocalShadow.z, 16u);
    if (spotCount == 0u) return;

    uint slot = activeSlots[id.x];
    Instance inst = instances[slot];
    float3 center = inst.center + origins[inst.chunk].xyz;
    float radius = length(inst.extent);

    StructuredBuffer<SpotShadowMat> spotMats = ResourceDescriptorHeap[v05LocalShadow.y];
    for (uint s = 0u; s < spotCount; ++s) {
        SpotShadowMat m = spotMats[s];
        float3 v = center - m.originNear.xyz;
        float vLenSq = dot(v, v);
        float range = m.dirFar.w;
        float maxDist = range + radius;
        if (vLenSq > maxDist * maxDist) continue;

        float v1Len = dot(v, m.dirFar.xyz);
        if (v1Len < -radius || v1Len > maxDist) continue;

        float tanOuter = m.biasTile.w;
        float cosOuter = rsqrt(1.0 + tanOuter * tanOuter);
        float sinOuter = tanOuter * cosOuter;
        float perp = sqrt(max(vLenSq - v1Len * v1Len, 0.0));
        if (cosOuter * perp - v1Len * sinOuter > radius) continue;

        uint outIdx;
        stats.InterlockedAdd(0, 1, outIdx);
        DrawRange draw = inst.nearMesh;
        Command outCmd = { slot, s << 1u, draw.count, 1u, draw.first, draw.base, 0u };
        commands[outIdx] = outCmd;
    }
}

SunVertex SpotShadowVS(uint id : SV_VertexID) {
    Instance inst = instances[drawSlot];
    uint s = drawLod >> 1u;
    uint first = (drawLod & 1u) != 0u ? inst.farMesh.base : inst.nearMesh.base;
    Vertex v = fetchVertex(first + id);
    float3 p = origins[inst.chunk].xyz
        + (inst.position + quatRotate(inst.rotation, v.position * inst.scale));
    float4 p4 = float4(p, 1.0);

    StructuredBuffer<SpotShadowMat> spotMats = ResourceDescriptorHeap[v05LocalShadow.y];
    SpotShadowMat m = spotMats[s];
    float4 clip = float4(
        dot(m.rows[0], p4),
        dot(m.rows[1], p4),
        dot(m.rows[2], p4),
        dot(m.rows[3], p4)
    );

    SunVertex o;
    o.residentMask = 0u;
    // Clip strictly to the spot's own frustum before atlas tile placement.
    o.edges = float4(clip.w + clip.x, clip.w - clip.x, clip.w + clip.y, clip.w - clip.y);
    float tileX = m.biasTile.y;
    float tileY = m.biasTile.z;
    o.clip = float4(
        0.25 * clip.x + (-0.75 + 0.5 * tileX) * clip.w,
        0.25 * clip.y + (0.75 - 0.5 * tileY) * clip.w,
        clip.z,
        clip.w
    );
    o.uv0 = v.uv0;
    o.uv1 = v.uv1;
    o.alpha = vertexColor(v).a;
    o.mid = bindings[inst.materialOffset + v.primitive];
    return o;
}

float sampleSpotShadow(float3 p, float3 n, uint spotSlot, float nl, float2 screenPos) {
    if (v05LocalShadow.x == 0xffffffff || v05LocalShadow.y == 0xffffffff) return 1.0;
    if (spotSlot >= v05LocalShadow.z) return 1.0;

    StructuredBuffer<SpotShadowMat> spotMats = ResourceDescriptorHeap[v05LocalShadow.y];
    SpotShadowMat m = spotMats[spotSlot];
    float biasM = max(m.biasTile.x, 0.002);
    float3 rec = p + n * clamp(biasM * (1.5 + 2.0 * (1.0 - nl)), 0.005, 0.08);
    float4 rec4 = float4(rec, 1.0);
    float4 clip = float4(
        dot(m.rows[0], rec4),
        dot(m.rows[1], rec4),
        dot(m.rows[2], rec4),
        dot(m.rows[3], rec4)
    );
    if (clip.w <= m.originNear.w * 0.5) return 1.0;

    float3 ndc = clip.xyz / clip.w;
    if (any(abs(ndc.xy) > 0.999) || ndc.z <= 0.0 || ndc.z >= 1.0) return 1.0;

    int tileSz = int(v05LocalShadow.w);
    int2 tileMin = int2(int(m.biasTile.y), int(m.biasTile.z)) * tileSz;
    int2 tileMax = tileMin + int2(tileSz - 1, tileSz - 1);
    float2 px = float2(tileMin) + float2(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5) * float(tileSz) - 0.5;

    float nearP = m.originNear.w;
    float farP = m.dirFar.w;
    float dz = biasM * (1.2 + 2.5 * (1.0 - nl));
    float deltaNdcZ = (dz * nearP * farP) / max(clip.w * clip.w * max(farP - nearP, 0.01), 1e-4);
    float compare = ndc.z + clamp(deltaNdcZ, 1e-5, 0.025);

    Texture2D<float> atlas = ResourceDescriptorHeap[v05LocalShadow.x];
    float phi = ignHash(screenPos + float2(float(spotSlot) * 19.3, float(spotSlot) * 11.7)) * (2.0 * PI);
    float lit = 0.0;
    [loop] for (uint k = 0u; k < 9u; ++k) {
        float2 off = vogelDisk(k, 9u, phi) * 1.6;
        lit += sampleShadowBilinear(atlas, px + off, compare, tileMin, tileMax);
    }
    return lit * (1.0 / 9.0);
}
