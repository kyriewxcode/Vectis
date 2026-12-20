// Static city preview layout. Retain full precision local positions.
struct PackedCityVertex {
    float3 position;
    uint normalSign, tangentSegment, tex0, tex1, rgba;
};
StructuredBuffer<PackedCityVertex> packedCityVertices : register(t3);
float3 unpackOct10(uint bits) {
    float2 p = float2(bits & 1023u, (bits >> 10) & 1023u) / 511.5 - 1.0;
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(p.yx)) * float2(p.x < 0 ? -1 : 1, p.y < 0 ? -1 : 1);
    return normalize(n);
}
Vertex fetchVertex(uint id) {
    PackedCityVertex p = packedCityVertices[id];
    Vertex v;
    v.position = p.position;
    v.normal = unpackOct10(p.normalSign);
    v.tangent = float4(unpackOct10(p.tangentSegment), (p.normalSign & (1u<<20)) ? -1.0 : 1.0);
    v.primitive = p.tangentSegment >> 20;
    v.color = p.rgba;
    v.uv0 = f16tof32(uint2(p.tex0, p.tex0 >> 16));
    v.uv1 = f16tof32(uint2(p.tex1, p.tex1 >> 16));
    return v;
}
