// Packed city only. cones.rs writes one word per material binding followed
// by per-mesh records in exactly the cluster order of the active LOD file.
// Only the opaque mesh / depth passes use this table. BLEND still draws in
// the separate, sorted indexed pass.
uint coneRecord(uint key, uint cluster) {
    [branch] if (packedAux.y == 0u) return 0u;
    ByteAddressBuffer table = ResourceDescriptorHeap[packedAux.y];
    uint start = table.Load(key * 4u);
    [branch] if (start == 0u) return 0u;
    return table.Load((start + cluster) * 4u);
}

// A near plane through a closed solid can expose its interior. Use the full
// instance bounds here, not just the bounds of its back-facing meshlet.
bool coneSafeView(Instance inst) {
    float smallest = min(inst.scale.x, min(inst.scale.y, inst.scale.z));
    float largest = max(inst.scale.x, max(inst.scale.y, inst.scale.z));
    if (smallest < 1e-5 || largest > smallest * 128.0) return false;
    float3 c = origins[inst.chunk].xyz + inst.center;
    float3 forward = planes[4].xyz;
    float closest = dot(c, forward) - dot(inst.extent, abs(forward));
    return closest > lodConfig.z + 1e-4 * (1.0 + length(c) + length(inst.extent));
}

bool coneSingleSided(Instance inst, uint key, uint cluster) {
    uint record = coneRecord(key, cluster);
    return (record & 0x80000000u) != 0u && coneSafeView(inst);
}

uint coneReject(Instance inst, uint key, uint cluster, float3 center, float3 extent) {
    uint packed = coneRecord(key, cluster) & 0x7fffffffu;
    if (packed == 1u) return 2u;
    [branch] if (packed == 0u || !coneSafeView(inst)) return 0u;
    // The cone encloses the *geometric* normals in local space. Inverse TRS
    // on a view vector is dual to inverse-transpose on the normals.
    float3 axis = normalize(float3(int3(packed << uint3(24, 16, 8)) >> 24));
    float cutoff = float(packed >> 24u) * (1.0 / 127.0);
    float4 inverseRot = float4(-inst.rotation.xyz, inst.rotation.w);
    bool perspective = lodConfig.w == 1.0;
    float3 toEye = quatRotate(inverseRot, perspective ? -center : -planes[4].xyz) / inst.scale;
    // For any point in the cluster the local direction differs by at most
    // this radius. Orthographic rays are parallel and require no expansion.
    float radius = perspective ? length(extent) / min(inst.scale.x, min(inst.scale.y, inst.scale.z)) : 0.0;
    return dot(axis, toEye) < -cutoff * length(toEye) - radius ? 1u : 0u;
}
