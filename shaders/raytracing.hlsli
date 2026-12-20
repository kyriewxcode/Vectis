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

float raySun(float3 p, float3 n) {
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(rayScene, RAY_FLAG_NONE, 0xff, surfaceRay(p, n, sun.xyz, 8192.));
    while(q.Proceed()) {}
    return q.CommittedStatus() == COMMITTED_NOTHING ? 1. : 0.;
}

float3 rayEnvironment(float3 ray) {
    if(ray.y < 0.) return float3(.105,.115,.125) * (.3 + saturate(sun.y));
    if(lighting.y != 0xffffffff) return skyLookup(ray);
    return lerp(float3(.86,1.04,1.23), float3(.105,.35,.84), saturate(2.3*ray.y));
}

// One specular bounce. Fetch the actual hit triangle, its material and its
// texture. The secondary hit is lit with the same directional light and a
// visibility ray; it does not recursively launch another reflection.
float3 rayReflection(float3 p, float3 n, float3 v, float roughness, float3 daylight) {
    float3 r = reflect(-v, n);
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(rayScene, RAY_FLAG_NONE, 0xff, surfaceRay(p, n, r, 4096.));
    while(q.Proceed()) {}
    if(q.CommittedStatus() == COMMITTED_NOTHING) return rayEnvironment(r);

    Instance hit = instances[q.CommittedInstanceID()];
    DrawRange draw = hit.nearMesh;
    uint first = draw.first + 3*q.CommittedPrimitiveIndex();
    Vertex a = vertices[draw.base + rayIndices[first]];
    Vertex b = vertices[draw.base + rayIndices[first+1]];
    Vertex c = vertices[draw.base + rayIndices[first+2]];
    float2 bc = q.CommittedTriangleBarycentrics();
    float3 w = float3(1.-bc.x-bc.y, bc);
    float3 localNormal = (w.x*a.normal + w.y*b.normal + w.z*c.normal) / hit.scale;
    float3 normal = quatRotate(hit.rotation, localNormal);
    normal *= rsqrt(max(1.e-16, dot(normal, normal)));
    if(dot(normal, r)>0.) normal = -normal;
    Material mat = materials[bindings[hit.materialOffset + a.primitive]];
    float3 color = hit.tint * mat.factor.rgb;
    float distance = q.CommittedRayT();
    if(mat.tex != 0xffffffff) {
        Texture2D<float4> tex = ResourceDescriptorHeap[NonUniformResourceIndex(mat.tex)];
        SamplerState smp = SamplerDescriptorHeap[NonUniformResourceIndex(mat.smp)];
        float2 uv = a.uv*w.x + b.uv*w.y + c.uv*w.z;
        float mip = log2(1.+distance*(.005+.06*roughness));
        color *= tex.SampleLevel(smp, uv, mip).rgb;
    }
    float3 surface = q.WorldRayOrigin() + distance*r + sceneOrigin();
    float diffuse = saturate(dot(normal,sun.xyz));
    if(diffuse>0.) diffuse *= raySun(surface, normal);
    float3 ambient = lerp(float3(.15,.135,.12),float3(.38,.48,.64),saturate(.5+.5*normal.y));
    float3 radiance = color * (ambient + daylight*(diffuse/PI)*(1.-mat.metallic));
    return eye.w > 0. ? aerial(radiance, r, distance) : radiance;
}
