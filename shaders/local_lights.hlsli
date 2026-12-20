// V0.5 M25 GPU 3D Clustered Local Lights (32x32x16) and bindless diagnostic UAV clear.
// Included by shaders/city.hlsl after shadows.hlsli, evalDirectGGX, and optional raytracing.hlsli.

static const uint LIGHT_FLAG_SPOT = 1u << 0u;
static const uint LIGHT_FLAG_CAST_SHADOWS = 1u << 1u;
static const uint LIGHT_SHADOW_SLOT_NONE = 0xFFu;

static const uint CLUSTER_TILE_SIZE = 32u;
static const uint CLUSTER_SLICES_Z = 16u;
static const uint CLUSTER_MAX_LIGHTS = 64u;
static const uint CLUSTER_STRIDE_BYTES = 132u; // u32 count + 64 * u16 indices

// 64-byte GPU record matching crates/vectis-render/src/scene.rs::GpuLocalLight.
struct GpuLocalLight {
    float4 posInvRangeSq;   // xyz = light_pos - cam_pos, w = 1 / range^2
    float4 colorRange;      // rgb = color * intensity, w = range
    float4 dirCosOuter;     // xyz = unit spot direction, w = cos(outer_rad)
    float4 spotShadowFlags; // x = 1/max(cos_in-cos_out,1e-4), y = source_radius, z = shadow_bias, w = asfloat(flags | (slot<<8) | (idx<<16))
};

groupshared GpuLocalLight gsClusterLights[64];

[numthreads(4, 4, 4)]
void LightCullCS(
    uint3 dispatchId : SV_DispatchThreadID,
    uint groupIdx : SV_GroupIndex
) {
    uint tilesX = uint(v05Cluster.y);
    uint tilesY = uint(v05Cluster.z);
    uint slicesZ = uint(v05Cluster.w);
    uint activeLights = v05Lights.w;
    bool validCluster = dispatchId.x < tilesX && dispatchId.y < tilesY && dispatchId.z < slicesZ;

    // Camera orthonormal basis in camera-relative world space.
    float halfW = length(rightRay.xyz);
    float halfH = length(upRay.xyz);
    float3 camR = rightRay.xyz / max(halfW, 1e-8);
    float3 camU = upRay.xyz / max(halfH, 1e-8);
    float3 camF = planes[4].xyz;

    float3 aabbMin = float3(0.0, 0.0, 0.0);
    float3 aabbMax = float3(0.0, 0.0, 0.0);
    float3 cCenter = float3(0.0, 0.0, 0.0);
    float cRadius = 0.0;

    if (validCluster) {
        float px0 = float(dispatchId.x * CLUSTER_TILE_SIZE);
        float px1 = min(px0 + float(CLUSTER_TILE_SIZE), float(counts.z));
        float py0 = float(dispatchId.y * CLUSTER_TILE_SIZE);
        float py1 = min(py0 + float(CLUSTER_TILE_SIZE), float(counts.w));

        float ndcX0 = (2.0 * px0 / float(counts.z)) - 1.0;
        float ndcX1 = (2.0 * px1 / float(counts.z)) - 1.0;
        float ndcY1 = 1.0 - (2.0 * py0 / float(counts.w)); // top (+Y)
        float ndcY0 = 1.0 - (2.0 * py1 / float(counts.w)); // bottom (-Y)

        float nearP = v05ClusterZ.x;
        float farP = v05ClusterZ.y;
        float z0, z1;
        bool isOrtho = (v05Diag.z & V05_FLAG_CLUSTER_ORTHO) != 0u;
        if (isOrtho) {
            float t0 = float(dispatchId.z) / float(slicesZ);
            float t1 = float(dispatchId.z + 1u) / float(slicesZ);
            z0 = lerp(nearP, farP, t0);
            z1 = lerp(nearP, farP, t1);
            aabbMin = float3(ndcX0 * halfW, ndcY0 * halfH, z0) - float3(1e-3, 1e-3, 1e-3);
            aabbMax = float3(ndcX1 * halfW, ndcY1 * halfH, z1) + float3(1e-3, 1e-3, 1e-3);
        } else {
            float ratio = farP / max(nearP, 1e-5);
            z0 = nearP * pow(ratio, float(dispatchId.z) / float(slicesZ));
            z1 = nearP * pow(ratio, float(dispatchId.z + 1u) / float(slicesZ));
            float xMin = min(ndcX0 * z0, ndcX0 * z1) * halfW;
            float xMax = max(ndcX1 * z0, ndcX1 * z1) * halfW;
            float yMin = min(ndcY0 * z0, ndcY0 * z1) * halfH;
            float yMax = max(ndcY1 * z0, ndcY1 * z1) * halfH;
            aabbMin = float3(xMin, yMin, z0) - float3(1e-3, 1e-3, 1e-3);
            aabbMax = float3(xMax, yMax, z1) + float3(1e-3, 1e-3, 1e-3);
        }
        cCenter = 0.5 * (aabbMin + aabbMax);
        cRadius = length(0.5 * (aabbMax - aabbMin));
    }

    StructuredBuffer<GpuLocalLight> lightsBuf = ResourceDescriptorHeap[v05Lights.x];
    uint packed[32];
    [unroll] for (uint initIdx = 0u; initIdx < 32u; ++initIdx) {
        packed[initIdx] = 0u;
    }
    uint count = 0u;

    for (uint batchBase = 0u; batchBase < activeLights; batchBase += 64u) {
        uint batchCount = min(64u, activeLights - batchBase);
        if (groupIdx < batchCount) {
            gsClusterLights[groupIdx] = lightsBuf[batchBase + groupIdx];
        }
        GroupMemoryBarrierWithGroupSync();

        if (validCluster && count < CLUSTER_MAX_LIGHTS) {
            for (uint i = 0u; i < batchCount; ++i) {
                GpuLocalLight L = gsClusterLights[i];
                float3 lp = L.posInvRangeSq.xyz;
                float range = L.colorRange.w;
                float3 lv = float3(dot(lp, camR), dot(lp, camU), dot(lp, camF));

                float3 closest = clamp(lv, aabbMin, aabbMax);
                float3 diff = lv - closest;
                if (dot(diff, diff) > range * range) {
                    continue;
                }

                uint flags = asuint(L.spotShadowFlags.w);
                if ((flags & LIGHT_FLAG_SPOT) != 0u) {
                    float3 sd = L.dirCosOuter.xyz;
                    float3 spotV = float3(dot(sd, camR), dot(sd, camU), dot(sd, camF));
                    float cosOuter = L.dirCosOuter.w;
                    float sinOuter = sqrt(max(1.0 - cosOuter * cosOuter, 0.0));
                    float3 v = cCenter - lv;
                    float vLenSq = dot(v, v);
                    float v1Len = dot(v, spotV);
                    float perp = sqrt(max(vLenSq - v1Len * v1Len, 0.0));
                    float distClosest = cosOuter * perp - v1Len * sinOuter;
                    bool angleCull = distClosest > cRadius;
                    bool frontCull = v1Len > (cRadius + range);
                    bool backCull = v1Len < -cRadius;
                    if (angleCull || frontCull || backCull) {
                        continue;
                    }
                }

                uint lightIdx = batchBase + i;
                uint wordIdx = count >> 1u;
                if ((count & 1u) == 0u) {
                    packed[wordIdx] = lightIdx & 0xFFFFu;
                } else {
                    packed[wordIdx] |= (lightIdx & 0xFFFFu) << 16u;
                }
                count += 1u;
                if (count >= CLUSTER_MAX_LIGHTS) {
                    break;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (validCluster) {
        RWByteAddressBuffer clusterUav = ResourceDescriptorHeap[v05Lights.z];
        uint clusterIdx = (dispatchId.z * tilesY + dispatchId.y) * tilesX + dispatchId.x;
        uint byteOffset = clusterIdx * CLUSTER_STRIDE_BYTES;
        clusterUav.Store(byteOffset, count);
        uint wordsToWrite = (count + 1u) >> 1u;
        for (uint w = 0u; w < wordsToWrite; ++w) {
            clusterUav.Store(byteOffset + 4u + w * 4u, packed[w]);
        }
    }
}

[numthreads(8, 8, 1)]
void ClearDiagCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= counts.zw)) return;
    if (v05Diag.x != 0xffffffff) {
        RWTexture2D<float4> localDirUav = ResourceDescriptorHeap[v05Diag.x];
        localDirUav[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
    }
    if (v05Diag.y != 0xffffffff) {
        RWTexture2D<float4> shadowMaskUav = ResourceDescriptorHeap[v05Diag.y];
        shadowMaskUav[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
    }
}

struct LocalLightingResult {
    float3 radiance;
    float localShadowVis;
    uint shadowCastingTouched;
};

LocalLightingResult evalClusteredLocalLights(
    float3 base,
    float metallic,
    float roughness,
    float specAaVar,
    float3 n,
    float3 v,
    float3 p,
    float2 screenPos
) {
    LocalLightingResult res;
    res.radiance = float3(0.0, 0.0, 0.0);
    res.localShadowVis = 1.0;
    res.shadowCastingTouched = 0u;

    if ((v05Diag.z & V05_FLAG_LOCAL_LIGHTS_ACTIVE) == 0u
        || v05Lights.w == 0u
        || v05Lights.x == 0xffffffff
        || v05Lights.y == 0xffffffff) {
        return res;
    }

    uint tilesX = uint(v05Cluster.y);
    uint tilesY = uint(v05Cluster.z);
    uint slicesZ = uint(v05Cluster.w);
    uint tileX = min(uint(screenPos.x) / CLUSTER_TILE_SIZE, tilesX - 1u);
    uint tileY = min(uint(screenPos.y) / CLUSTER_TILE_SIZE, tilesY - 1u);

    float viewZ = dot(p, planes[4].xyz);
    uint sliceZ;
    if ((v05Diag.z & V05_FLAG_CLUSTER_ORTHO) != 0u) {
        float t = saturate((viewZ - v05ClusterZ.x) * v05ClusterZ.z);
        sliceZ = min(uint(floor(t * float(slicesZ))), slicesZ - 1u);
    } else {
        float zClamped = clamp(viewZ, v05ClusterZ.x, v05ClusterZ.y);
        float zSliceF = floor(log(zClamped) * v05ClusterZ.z + v05ClusterZ.w);
        sliceZ = min(uint(max(zSliceF, 0.0)), slicesZ - 1u);
    }

    ByteAddressBuffer clusterBuf = ResourceDescriptorHeap[v05Lights.y];
    StructuredBuffer<GpuLocalLight> lightsBuf = ResourceDescriptorHeap[v05Lights.x];

    uint clusterIdx = (sliceZ * tilesY + tileY) * tilesX + tileX;
    uint byteOffset = clusterIdx * CLUSTER_STRIDE_BYTES;
    uint count = min(clusterBuf.Load(byteOffset), CLUSTER_MAX_LIGHTS);
    bool doLocalShadows = (v05Diag.z & V05_FLAG_LOCAL_SHADOWS) != 0u;

    float shadowWeightedSum = 0.0;
    float shadowWeightTotal = 0.0;

    for (uint i = 0u; i < count; ++i) {
        uint word = clusterBuf.Load(byteOffset + 4u + (i >> 1u) * 4u);
        uint lightIdx = ((i & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);
        if (lightIdx >= v05Lights.w) continue;

        GpuLocalLight L = lightsBuf[lightIdx];
        float3 toLight = L.posInvRangeSq.xyz - p;
        float distSq = dot(toLight, toLight);
        float range = L.colorRange.w;
        if (distSq >= range * range || distSq < 1e-12) continue;

        float dist = sqrt(distSq);
        float3 lDir = toLight / dist;
        float nl = saturate(dot(n, lDir));
        if (nl <= 0.0) continue;

        // Frostbite / glTF KHR_lights_punctual smooth window attenuation.
        float factor = distSq * L.posInvRangeSq.w;
        float falloff = saturate(1.0 - factor * factor);
        float sourceRadius = L.spotShadowFlags.y;
        float denom = max(distSq, max(sourceRadius * sourceRadius, 0.01));
        float atten = (falloff * falloff) / denom;

        uint packedFlags = asuint(L.spotShadowFlags.w);
        float spot = 1.0;
        if ((packedFlags & LIGHT_FLAG_SPOT) != 0u) {
            float cosTheta = dot(-lDir, L.dirCosOuter.xyz);
            float tSpot = saturate((cosTheta - L.dirCosOuter.w) * L.spotShadowFlags.x);
            spot = tSpot * tSpot;
            if (spot <= 0.0) continue;
        }

        float3 unshadowedRad = L.colorRange.rgb * (atten * spot);
        float shadowFactor = 1.0;
        if (doLocalShadows && (packedFlags & LIGHT_FLAG_CAST_SHADOWS) != 0u) {
            uint lightSalt = packedFlags >> 16u;
            #ifdef VECTIS_DXR
            shadowFactor = rayLocalLight(
                p,
                n,
                L.posInvRangeSq.xyz,
                sourceRadius,
                L.spotShadowFlags.z,
                screenPos,
                lightSalt
            );
            res.shadowCastingTouched += 1u;
            float wLuma = max(dot(unshadowedRad * nl, float3(0.2126, 0.7152, 0.0722)), 1e-6);
            shadowWeightedSum += shadowFactor * wLuma;
            shadowWeightTotal += wLuma;
            #else
            uint shadowSlot = (packedFlags >> 8u) & 0xFFu;
            if (shadowSlot < 16u && shadowSlot < v05LocalShadow.z) {
                shadowFactor = sampleSpotShadow(p, n, shadowSlot, nl, screenPos);
                res.shadowCastingTouched += 1u;
                float wLuma = max(dot(unshadowedRad * nl, float3(0.2126, 0.7152, 0.0722)), 1e-6);
                shadowWeightedSum += shadowFactor * wLuma;
                shadowWeightTotal += wLuma;
            }
            #endif
        }

        if (shadowFactor > 0.0) {
            res.radiance += evalDirectGGX(
                base,
                metallic,
                roughness,
                specAaVar,
                n,
                v,
                lDir,
                unshadowedRad * shadowFactor
            );
        }
    }

    if (res.shadowCastingTouched > 0u && shadowWeightTotal > 0.0) {
        res.localShadowVis = saturate(shadowWeightedSum / shadowWeightTotal);
    }
    return res;
}
