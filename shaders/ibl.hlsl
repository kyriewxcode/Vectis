// SM 6.6 Bindless Split-Sum IBL precomputation compute shaders (V0.5 M27).
//
// Entry points (compiled as cs_6_6 with -HV 2021 -WX -O3 -Gis):
//   - EquirectToCubeCS    : equirectangular Texture2D -> env_cube mip 0 (512x512x6 R16G16B16A16F)
//   - CubeMipDownsampleCS : solid-angle-weighted 2x2 cube mip downsample (mips 1..9)
//   - IblIrradianceCS     : 1/PI-normalized cosine-weighted hemisphere irradiance (64x64x6)
//   - IblPrefilterCS      : Karis GGX FIS prefiltered specular cubemap (256x256x6 x 6 mips)
//   - IblBrdfLutCS        : 1024-sample Karis Split-Sum (scale, bias) LUT (256x256 R16G16F)

static const float PI = 3.14159265358979323846;
static const float TWO_PI = 6.28318530717958647692;
static const float MAX_RADIANCE = 65000.0;

cbuffer IblParams : register(b0) {
    uint srcSrv;
    uint dstUav;
    uint smpIdx;
    uint dstSize;
    uint srcSize;
    uint srcMipCount;
    float roughness;
    uint sampleCount;
};

float3 sanitizeRgb(float3 c) {
    float3 clean = select(isfinite(c), c, float3(0.0, 0.0, 0.0));
    return clamp(clean, 0.0, MAX_RADIANCE);
}

// Direct3D 12 TextureCube face convention:
//   face 0 (+X): (+1, -v, -u)
//   face 1 (-X): (-1, -v, +u)
//   face 2 (+Y): (+u, +1, +v)
//   face 3 (-Y): (+u, -1, -v)
//   face 4 (+Z): (+u, -v, +1)
//   face 5 (-Z): (-u, -v, -1)
// where u, v in [-1, 1] increase left-to-right (+x) and top-to-bottom (+y).
float3 cubeFaceDirection(uint face, float2 uv) {
    float u = uv.x;
    float v = uv.y;
    float3 dir;
    switch (face) {
        case 0u: dir = float3( 1.0,  -v,  -u); break;
        case 1u: dir = float3(-1.0,  -v,   u); break;
        case 2u: dir = float3(   u, 1.0,   v); break;
        case 3u: dir = float3(   u,-1.0,  -v); break;
        case 4u: dir = float3(   u,  -v, 1.0); break;
        default: dir = float3(  -u,  -v,-1.0); break;
    }
    return normalize(dir);
}

// Matches shaders/city.hlsl::dirToEquirectUv identically so skybox & IBL share
// exact world-space orientation.
float2 dirToEquirectUv(float3 d) {
    float3 n = normalize(d);
    float u = atan2(n.z, n.x) / TWO_PI + 0.5;
    float v = acos(clamp(n.y, -1.0, 1.0)) / PI;
    return float2(u, v);
}

float cubeTexelSolidAngleWeight(uint2 coord, uint size) {
    float2 uv = ((float2(coord) + 0.5) / float(size)) * 2.0 - 1.0;
    float invLen2 = 1.0 / (1.0 + dot(uv, uv));
    return invLen2 * sqrt(invLen2);
}

// Duff et al. (2017) branchless singularity-free orthonormal basis.
void buildOrthonormalBasis(float3 n, out float3 t, out float3 b) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bx = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * bx, -s * n.x);
    b = float3(bx, s + n.y * n.y * a, -n.y);
}

float radicalInverseVdC(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

float2 hammersley(uint i, uint n) {
    return float2(float(i) / float(n), radicalInverseVdC(i));
}

float distributionGGX(float NdotH, float r) {
    float a = r * r;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * max(denom * denom, 1e-11));
}

float3 importanceSampleGGX(float2 xi, float3 n, float3 t, float3 b, float r) {
    float a = r * r;
    float a2 = a * a;
    float phi = TWO_PI * xi.x;
    float cosTheta = sqrt(max((1.0 - xi.y) / max(1.0 + (a2 - 1.0) * xi.y, 1e-7), 0.0));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    float3 hLocal = float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    return normalize(hLocal.x * t + hLocal.y * b + hLocal.z * n);
}

[numthreads(8, 8, 1)]
void EquirectToCubeCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dstSize || id.y >= dstSize || id.z >= 6u) {
        return;
    }
    Texture2D<float4> srcTex = ResourceDescriptorHeap[srcSrv];
    RWTexture2DArray<float4> dstTex = ResourceDescriptorHeap[dstUav];
    SamplerState smp = SamplerDescriptorHeap[smpIdx];

    // 2x2 stratified sub-texel supersampling suppresses aliasing on sharp HDR
    // sun discs while preserving uniform (1, 1, 1) skies identically.
    static const float2 SUB_OFFSETS[4] = {
        float2(0.25, 0.25),
        float2(0.75, 0.25),
        float2(0.25, 0.75),
        float2(0.75, 0.75)
    };
    float invSize = 1.0 / float(dstSize);
    float3 sum = float3(0.0, 0.0, 0.0);
    [unroll] for (uint k = 0u; k < 4u; ++k) {
        float2 st = (float2(id.xy) + SUB_OFFSETS[k]) * invSize;
        float2 uv = st * 2.0 - 1.0;
        float3 dir = cubeFaceDirection(id.z, uv);
        float2 eqUv = dirToEquirectUv(dir);
        sum += sanitizeRgb(srcTex.SampleLevel(smp, eqUv, 0.0).rgb);
    }
    dstTex[uint3(id.xy, id.z)] = float4(sanitizeRgb(sum * 0.25), 1.0);
}

[numthreads(8, 8, 1)]
void CubeMipDownsampleCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dstSize || id.y >= dstSize || id.z >= 6u) {
        return;
    }
    Texture2DArray<float4> srcArray = ResourceDescriptorHeap[srcSrv];
    RWTexture2DArray<float4> dstArray = ResourceDescriptorHeap[dstUav];

    uint2 baseCoord = id.xy * 2u;
    uint maxCoord = srcSize - 1u;
    float3 sum = float3(0.0, 0.0, 0.0);
    float wSum = 0.0;
    [unroll] for (uint dy = 0u; dy < 2u; ++dy) {
        [unroll] for (uint dx = 0u; dx < 2u; ++dx) {
            uint2 c = min(baseCoord + uint2(dx, dy), uint2(maxCoord, maxCoord));
            float w = cubeTexelSolidAngleWeight(c, srcSize);
            float3 val = sanitizeRgb(srcArray.Load(int4(int2(c), int(id.z), 0)).rgb);
            sum += val * w;
            wSum += w;
        }
    }
    float3 avg = sum / max(wSum, 1e-6);
    dstArray[uint3(id.xy, id.z)] = float4(sanitizeRgb(avg), 1.0);
}

[numthreads(8, 8, 1)]
void IblIrradianceCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dstSize || id.y >= dstSize || id.z >= 6u) {
        return;
    }
    TextureCube<float4> envCube = ResourceDescriptorHeap[srcSrv];
    RWTexture2DArray<float4> dstArray = ResourceDescriptorHeap[dstUav];
    SamplerState smp = SamplerDescriptorHeap[smpIdx];

    float2 uv = ((float2(id.xy) + 0.5) / float(dstSize)) * 2.0 - 1.0;
    float3 N = cubeFaceDirection(id.z, uv);
    float3 T;
    float3 B;
    buildOrthonormalBasis(N, T, B);

    float envFaceSize = float(max(srcSize, 1u));
    float envMaxMip = float(srcMipCount > 0u ? srcMipCount - 1u : 0u);
    float saTexel = (4.0 * PI) / (6.0 * envFaceSize * envFaceSize);

    uint count = max(sampleCount, 1u);
    float3 sum = float3(0.0, 0.0, 0.0);
    // Cosine-weighted hemisphere importance sampling (pdf = cosTheta / PI):
    //   E(N) = (1 / PI) * integral L(w) * (N . w) dw = E_pdf[L(w)]
    // Uniform L(w) = (1, 1, 1) yields E(N) = (1, 1, 1) identically.
    for (uint i = 0u; i < count; ++i) {
        float2 xi = hammersley(i, count);
        float phi = TWO_PI * xi.x;
        float cosTheta = sqrt(max(1.0 - xi.y, 1e-6));
        float sinTheta = sqrt(max(xi.y, 0.0));
        float3 localL = float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
        float3 L = normalize(localL.x * T + localL.y * B + localL.z * N);

        float pdf = cosTheta / PI;
        float saSample = 1.0 / (float(count) * pdf + 1e-6);
        float mipLevel = clamp(0.5 * log2(saSample / saTexel), 0.0, envMaxMip);
        sum += sanitizeRgb(envCube.SampleLevel(smp, L, mipLevel).rgb);
    }
    float3 irradiance = sum / float(count);
    dstArray[uint3(id.xy, id.z)] = float4(sanitizeRgb(irradiance), 1.0);
}

[numthreads(8, 8, 1)]
void IblPrefilterCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dstSize || id.y >= dstSize || id.z >= 6u) {
        return;
    }
    TextureCube<float4> envCube = ResourceDescriptorHeap[srcSrv];
    RWTexture2DArray<float4> dstArray = ResourceDescriptorHeap[dstUav];
    SamplerState smp = SamplerDescriptorHeap[smpIdx];

    float2 uv = ((float2(id.xy) + 0.5) / float(dstSize)) * 2.0 - 1.0;
    float3 N = cubeFaceDirection(id.z, uv);
    float3 R = N;
    float3 V = R;

    float envFaceSize = float(max(srcSize, 1u));
    float envMaxMip = float(srcMipCount > 0u ? srcMipCount - 1u : 0u);

    // Mip 0 (roughness == 0): exact mirror reflection matched to dstSize mip of envCube.
    if (roughness <= 1e-4) {
        float baseMip = clamp(log2(envFaceSize / float(max(dstSize, 1u))), 0.0, envMaxMip);
        float3 mirror = sanitizeRgb(envCube.SampleLevel(smp, R, baseMip).rgb);
        dstArray[uint3(id.xy, id.z)] = float4(mirror, 1.0);
        return;
    }

    float3 T;
    float3 B;
    buildOrthonormalBasis(N, T, B);
    float saTexel = (4.0 * PI) / (6.0 * envFaceSize * envFaceSize);

    uint count = max(sampleCount, 1u);
    float3 prefilteredColor = float3(0.0, 0.0, 0.0);
    float totalWeight = 0.0;
    for (uint i = 0u; i < count; ++i) {
        float2 xi = hammersley(i, count);
        float3 H = importanceSampleGGX(xi, N, T, B, roughness);
        float VdotH = max(dot(V, H), 0.0);
        float3 L = normalize(2.0 * VdotH * H - V);
        float NdotL = dot(N, L);
        if (NdotL > 0.0) {
            float NdotH = max(dot(N, H), 0.0);
            float D = distributionGGX(NdotH, roughness);
            float pdf = (D * NdotH) / max(4.0 * VdotH, 1e-6) + 1e-6;
            float saSample = 1.0 / (float(count) * pdf + 1e-6);
            float mipLevel = clamp(0.5 * log2(saSample / saTexel), 0.0, envMaxMip);
            float3 sampleCol = sanitizeRgb(envCube.SampleLevel(smp, L, mipLevel).rgb);
            prefilteredColor += sampleCol * NdotL;
            totalWeight += NdotL;
        }
    }
    float3 result = totalWeight > 1e-6
        ? (prefilteredColor / totalWeight)
        : sanitizeRgb(envCube.SampleLevel(smp, R, envMaxMip).rgb);
    dstArray[uint3(id.xy, id.z)] = float4(sanitizeRgb(result), 1.0);
}

[numthreads(8, 8, 1)]
void IblBrdfLutCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dstSize || id.y >= dstSize) {
        return;
    }
    RWTexture2D<float2> dstLut = ResourceDescriptorHeap[dstUav];

    // Texel-center mapping matches direct SampleLevel(brdfSmp, float2(NdotV, roughness), 0)
    // and avoids NdotV == 0 / roughness == 0 singularities without UV remapping.
    float NdotV = (float(id.x) + 0.5) / float(dstSize);
    float r = (float(id.y) + 0.5) / float(dstSize);

    float3 V = float3(sqrt(max(1.0 - NdotV * NdotV, 0.0)), 0.0, NdotV);
    float3 N = float3(0.0, 0.0, 1.0);
    float3 T = float3(1.0, 0.0, 0.0);
    float3 B = float3(0.0, 1.0, 0.0);

    float a = r * r;
    float a2 = a * a;
    uint count = max(sampleCount, 1u);
    float scale = 0.0;
    float bias = 0.0;

    // Karis 2013 Split-Sum integration with Heitz height-correlated Smith GGX
    // visibility matching shaders/city.hlsl direct PBR and glTF 2.0 PBR spec.
    for (uint i = 0u; i < count; ++i) {
        float2 xi = hammersley(i, count);
        float3 H = importanceSampleGGX(xi, N, T, B, r);
        float VdotH = max(dot(V, H), 0.0);
        float3 L = normalize(2.0 * VdotH * H - V);
        float NdotL = max(L.z, 0.0);
        float NdotH = max(H.z, 0.0);
        if (NdotL > 0.0 && NdotH > 1e-7) {
            float denom = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2)
                        + NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
            float vis = 0.5 / max(denom, 1e-12);
            float GVis = (4.0 * vis * NdotL * VdotH) / NdotH;
            float Fc = pow(max(1.0 - VdotH, 0.0), 5.0);
            scale += (1.0 - Fc) * GVis;
            bias += Fc * GVis;
        }
    }
    float invCount = 1.0 / float(count);
    float2 res = float2(scale, bias) * invCount;
    res = select(isfinite(res), saturate(res), float2(0.0, 0.0));
    dstLut[id.xy] = res;
}
