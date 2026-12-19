// M0 Bindless SM 6.6 Graphics Shader
// Validates:
// - DXC compilation for vs_6_6 and ps_6_6
// - ResourceDescriptorHeap (StructuredBuffer SRV + Texture2D SRV)
// - SamplerDescriptorHeap (SamplerState)

struct DrawConstants {
    uint vertex_srv_index;
    uint texture_srv_index;
    uint sampler_index;
    uint reserved;
};

ConstantBuffer<DrawConstants> g_draw : register(b0);

struct VertexData {
    float2 position_ndc;
    float2 uv;
};

struct VsOutput {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

VsOutput vs_main(uint vertex_id : SV_VertexID) {
    StructuredBuffer<VertexData> vertices = ResourceDescriptorHeap[g_draw.vertex_srv_index];
    VertexData v = vertices[vertex_id];

    VsOutput output;
    output.position = float4(v.position_ndc, 0.5, 1.0);
    output.uv = v.uv;
    return output;
}

float4 ps_main(VsOutput input) : SV_Target0 {
    Texture2D<float4> albedo = ResourceDescriptorHeap[g_draw.texture_srv_index];
    SamplerState samp = SamplerDescriptorHeap[g_draw.sampler_index];
    return albedo.Sample(samp, input.uv);
}
