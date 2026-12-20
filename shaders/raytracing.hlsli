// The TLAS origin is the home chunk of the first active slot. The renderer
// stores each BLAS in object space and instances it with nonuniform scale.
// Only secondary rays use this frame of reference. Primary depth and picking
// continue to come from the original rasterized surface.
RaytracingAccelerationStructure rayScene : register(t6);
StructuredBuffer<uint> rayIndices : register(t7);

float3 sceneOrigin() {
    return origins[instances[activeSlots[0]].chunk].xyz;
}

// Keep rays outside their own surface even at the far edge of a large cell
// group, without detaching nearby contact shadows.
RayDesc surfaceRay(float3 p, float3 n, float3 direction, float limit) {
    float3 local = p - sceneOrigin();
    float bias = max(.001, max(max(abs(local.x), abs(local.y)), abs(local.z)) * 2.e-6);
    RayDesc ray;
    ray.Origin = local + n * bias;
    ray.Direction = direction;
    ray.TMin = bias;
    ray.TMax = limit;
    return ray;
}

RayDesc surfaceRayBiased(float3 p, float3 n, float3 direction, float limit, float extraBias) {
    float3 local = p - sceneOrigin();
    float baseBias = max(.001, max(max(abs(local.x), abs(local.y)), abs(local.z)) * 2.e-6);
    float originBias = max(baseBias, extraBias);
    RayDesc ray;
    ray.Origin = local + n * originBias;
    ray.Direction = direction;
    ray.TMin = baseBias;
    ray.TMax = limit;
    return ray;
}

// Non-opaque candidate test for inline DXR 1.1. Blended surfaces are color-only.
// Only invoked on BLASes where GEOMETRY_FLAG_OPAQUE was cleared (zero cost for opaque BLASes).
bool dxrCandidateOpaque(uint instSlot, uint primIdx, float2 bc) {
    Instance hit = instances[instSlot];
    DrawRange draw = hit.nearMesh;
    uint first = draw.first + 3u * primIdx;
    Vertex a = fetchVertex(draw.base + rayIndices[first]);
    Material mat = materials[bindings[hit.materialOffset + a.primitive]];
    if ((mat.flags & MAT_FLAG_ALPHA_BLEND) != 0u) {
        return false;
    }
    if ((mat.flags & MAT_FLAG_ALPHA_MASK) == 0u) {
        return true;
    }
    Vertex b = fetchVertex(draw.base + rayIndices[first + 1u]);
    Vertex c = fetchVertex(draw.base + rayIndices[first + 2u]);
    float3 w = float3(1.0 - bc.x - bc.y, bc.x, bc.y);
    // Preserve a constant vertex alpha exactly at the MASK cutoff.
    float va = vertexColor(a).a;
    float alpha = mat.baseColorFactor.a *
        (va + bc.x * (vertexColor(b).a - va) + bc.y * (vertexColor(c).a - va));
    if (mat.baseTex != 0xffffffff) {
        float2 uv0 = a.uv0 * w.x + b.uv0 * w.y + c.uv0 * w.z;
        float2 uv1 = a.uv1 * w.x + b.uv1 * w.y + c.uv1 * w.z;
        float2 uv = selectUv(mat.uvSets, 0u, uv0, uv1);
        Texture2D<float4> tex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.baseTex)];
        SamplerState smp = SamplerDescriptorHeap[NonUniformResourceIndex(mat.baseSmp)];
        alpha *= tex.SampleLevel(smp, uv, 0.0).a;
    }
    return alpha >= mat.emissiveAndCutoff.w;
}

// Cosine-weighted hemisphere around the geometric normal. Use the closest
// accepted hit for distance falloff, including alpha-tested leaves and fences.
float rayOcclusion(float3 p, float3 n, float2 pixel, float radius) {
    float3 tangent = fallbackTangent(n);
    float3 bitangent = cross(n, tangent);
    float phi = 2.0 * PI * ignHash(pixel);
    uint count = (v05Diag.z & V05_FLAG_CAPTURE) != 0u ? 16u : 4u;
    float blocked = 0.0;
    [loop]
    for (uint k = 0; k < count; ++k) {
        float2 d = vogelDisk(k, count, phi);
        float3 dir = tangent * d.x + bitangent * d.y + n * sqrt(saturate(1.0 - dot(d, d)));
        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
        q.TraceRayInline(rayScene, RAY_FLAG_NONE, 0xff, surfaceRay(p, n, dir, radius));
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                if (dxrCandidateOpaque(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(),
                                       q.CandidateTriangleBarycentrics())) {
                    q.CommitNonOpaqueTriangleHit();
                }
            }
        }
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            blocked += 1.0 - smoothstep(0.0, radius, q.CommittedRayT());
        }
    }
    return saturate(1.0 - blocked / float(count));
}

float raySun(float3 p, float3 n) {
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(rayScene, RAY_FLAG_NONE, 0xff, surfaceRay(p, n, sun.xyz, 8192.));
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (dxrCandidateOpaque(
                    q.CandidateInstanceID(),
                    q.CandidatePrimitiveIndex(),
                    q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }
    return q.CommittedStatus() == COMMITTED_NOTHING ? 1. : 0.;
}

// M26 inline DXR 1.1 cone-sampled soft solar shadows (4 interactive / 8 capture)
// with full alpha-MASK candidate transparency support.
float raySunSoft(float3 p, float3 n, float2 screenPos) {
    uint sampleCount = clamp(uint(v05SunShadow.z + 0.5), 1u, 16u);
    float tanRadius = max(v05SunShadow.y, 0.0);
    if (sampleCount <= 1u || tanRadius <= 1e-6) {
        return raySun(p, n);
    }
    float3 upRef = abs(sun.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tAxis = normalize(cross(upRef, sun.xyz));
    float3 bAxis = cross(sun.xyz, tAxis);
    float phi = ignHash(screenPos) * (2.0 * PI);
    float lit = 0.0;
    for (uint s = 0u; s < sampleCount; ++s) {
        float2 disk = vogelDisk(s, sampleCount, phi) * tanRadius;
        float3 dir = normalize(sun.xyz + disk.x * tAxis + disk.y * bAxis);
        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
            RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
        q.TraceRayInline(rayScene, RAY_FLAG_NONE, 0xff, surfaceRay(p, n, dir, 8192.0));
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                if (dxrCandidateOpaque(
                        q.CandidateInstanceID(),
                        q.CandidatePrimitiveIndex(),
                        q.CandidateTriangleBarycentrics())) {
                    q.CommitNonOpaqueTriangleHit();
                }
            }
        }
        if (q.CommittedStatus() == COMMITTED_NOTHING) {
            lit += 1.0;
        }
    }
    return lit / float(sampleCount);
}

// M26 inline DXR 1.1 local light visibility (point + spot) with soft disk sampling
// and full alpha-MASK transparency support.
float rayLocalLight(
    float3 p,
    float3 n,
    float3 lightPosRel,
    float sourceRadius,
    float shadowBias,
    float2 screenPos,
    uint lightSalt
) {
    float3 toLight = lightPosRel - p;
    float dist = length(toLight);
    if (dist <= max(shadowBias + sourceRadius, 0.001)) {
        return 1.0;
    }
    float3 lDir = toLight / dist;
    float tMax = max(dist - shadowBias - sourceRadius, 0.001);
    uint sampleCount = (sourceRadius > 1e-4)
        ? (((v05Diag.z & V05_FLAG_CAPTURE) != 0u) ? 4u : 2u)
        : 1u;

    if (sampleCount <= 1u) {
        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
            RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
        q.TraceRayInline(
            rayScene,
            RAY_FLAG_NONE,
            0xff,
            surfaceRayBiased(p, n, lDir, tMax, shadowBias)
        );
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                if (dxrCandidateOpaque(
                        q.CandidateInstanceID(),
                        q.CandidatePrimitiveIndex(),
                        q.CandidateTriangleBarycentrics())) {
                    q.CommitNonOpaqueTriangleHit();
                }
            }
        }
        return q.CommittedStatus() == COMMITTED_NOTHING ? 1.0 : 0.0;
    }

    float3 upRef = abs(lDir.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tAxis = normalize(cross(upRef, lDir));
    float3 bAxis = cross(lDir, tAxis);
    float coneTan = min(sourceRadius / max(dist, 0.01), 0.35);
    float phi = ignHash(screenPos + float2(float(lightSalt) * 13.7, float(lightSalt) * 7.3)) * (2.0 * PI);

    float lit = 0.0;
    for (uint s = 0u; s < sampleCount; ++s) {
        float2 disk = vogelDisk(s, sampleCount, phi) * coneTan;
        float3 dir = normalize(lDir + disk.x * tAxis + disk.y * bAxis);
        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
            RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
        q.TraceRayInline(
            rayScene,
            RAY_FLAG_NONE,
            0xff,
            surfaceRayBiased(p, n, dir, tMax, shadowBias)
        );
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                if (dxrCandidateOpaque(
                        q.CandidateInstanceID(),
                        q.CandidatePrimitiveIndex(),
                        q.CandidateTriangleBarycentrics())) {
                    q.CommitNonOpaqueTriangleHit();
                }
            }
        }
        if (q.CommittedStatus() == COMMITTED_NOTHING) {
            lit += 1.0;
        }
    }
    return lit / float(sampleCount);
}

float3 rayEnvironment(float3 ray) {
    if (v04Views.z != 0xffffffff) {
        if ((v05IblParams.w & V05_IBL_FLAG_SPLIT_SUM) != 0u && v05Ibl.w != 0xffffffff) {
            return sampleEnvCube(ray, 0.0) * rightRay.w;
        }
        return sampleEnv(ray, 0.0) * rightRay.w;
    }
    if (ray.y < 0.) return float3(.105, .115, .125) * (.3 + saturate(sun.y));
    if (lighting.y != 0xffffffff) return skyLookup(ray);
    return lerp(float3(.86, 1.04, 1.23), float3(.105, .35, .84), saturate(2.3 * ray.y));
}

// One specular bounce. Fetch the actual hit triangle, its material and its
// texture. The secondary hit is lit with the same directional light and a
// visibility ray; it does not recursively launch another reflection.
float3 rayReflection(float3 p, float3 n, float3 v, float roughness, float3 daylight) {
    float3 r = reflect(-v, n);
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(rayScene, RAY_FLAG_NONE, 0xff, surfaceRay(p, n, r, 4096.));
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (dxrCandidateOpaque(
                    q.CandidateInstanceID(),
                    q.CandidatePrimitiveIndex(),
                    q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }
    if (q.CommittedStatus() == COMMITTED_NOTHING) return rayEnvironment(r);

    Instance hit = instances[q.CommittedInstanceID()];
    DrawRange draw = hit.nearMesh;
    uint first = draw.first + 3u * q.CommittedPrimitiveIndex();
    Vertex a = fetchVertex(draw.base + rayIndices[first]);
    Vertex b = fetchVertex(draw.base + rayIndices[first + 1u]);
    Vertex c = fetchVertex(draw.base + rayIndices[first + 2u]);
    float2 bc = q.CommittedTriangleBarycentrics();
    float3 w = float3(1. - bc.x - bc.y, bc);
    float3 localNormal = (w.x * a.normal + w.y * b.normal + w.z * c.normal) / hit.scale;
    float3 normal = quatRotate(hit.rotation, localNormal);
    normal *= rsqrt(max(1.e-16, dot(normal, normal)));
    if (dot(normal, r) > 0.) normal = -normal;

    Material mat = materials[bindings[hit.materialOffset + a.primitive]];
    float2 uv0 = a.uv0 * w.x + b.uv0 * w.y + c.uv0 * w.z;
    float2 uv1 = a.uv1 * w.x + b.uv1 * w.y + c.uv1 * w.z;
    float3 color = hit.tint * mat.baseColorFactor.rgb *
        (w.x * vertexColor(a).rgb + w.y * vertexColor(b).rgb + w.z * vertexColor(c).rgb);
    float distance = q.CommittedRayT();
    float mip = log2(1. + distance * (.005 + .06 * roughness));
    if (mat.baseTex != 0xffffffff) {
        Texture2D<float4> tex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.baseTex)];
        SamplerState smp = SamplerDescriptorHeap[NonUniformResourceIndex(mat.baseSmp)];
        float2 uv = selectUv(mat.uvSets, 0u, uv0, uv1);
        color *= tex.SampleLevel(smp, uv, mip).rgb;
    }
    float metallic = mat.pbrParams.x;
    if (mat.mrTex != 0xffffffff) {
        Texture2D<float4> mrTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.mrTex)];
        SamplerState mrSmp = SamplerDescriptorHeap[NonUniformResourceIndex(mat.mrSmp)];
        float2 mrUv = selectUv(mat.uvSets, 1u, uv0, uv1);
        metallic *= mrTex.SampleLevel(mrSmp, mrUv, mip).b;
    }
    metallic = saturate(metallic);
    float3 emissive = mat.emissiveAndCutoff.rgb;
    if (mat.emissiveTex != 0xffffffff) {
        Texture2D<float4> emTex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.emissiveTex)];
        SamplerState emSmp = SamplerDescriptorHeap[NonUniformResourceIndex(mat.emissiveSmp)];
        float2 emUv = selectUv(mat.uvSets, 4u, uv0, uv1);
        emissive *= emTex.SampleLevel(emSmp, emUv, mip).rgb;
    }
    float3 surface = q.WorldRayOrigin() + distance * r + sceneOrigin();
    float diffuse = saturate(dot(normal, sun.xyz));
    if (diffuse > 0.) diffuse *= raySun(surface, normal);
    float3 ambient = lerp(float3(.15, .135, .12), float3(.38, .48, .64), saturate(.5 + .5 * normal.y));
    float3 radiance = color * (ambient + daylight * (diffuse / PI) * (1. - metallic)) + emissive;
    return eye.w > 0. ? aerial(radiance, r, distance) : radiance;
}
