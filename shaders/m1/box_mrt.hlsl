// M1 Bindless SM 6.6 Opaque Box MRT Shader (Reversed-Z + Lossless R32_UINT entity_id)
// Single-sample opaque pass guaranteeing identical camera, projection, rasterization,
// and depth test between RT0 (RGB) and RT1 (entity_id).

struct BindlessIndices {
    uint vertex_srv_index;
    uint chunk_srv_index;
    uint instance_srv_index;
    uint frame_cbv_index;
};

ConstantBuffer<BindlessIndices> g_bindless : register(b0);

struct FrameConstants {
    float4 view_proj_row0;
    float4 view_proj_row1;
    float4 view_proj_row2;
    float4 view_proj_row3;
    float4 sun_dir_and_ambient; // xyz = normalized direction toward sun, w = ambient
};

struct BoxVertex {
    float3 position;
    float3 normal;
};

struct GpuChunkHeader {
    float4 origin_rel; // xyz = (chunk_origin - camera_origin) in f32, w = 0
};

struct GpuBoxInstance {
    float3 local_position;
    uint chunk_index;
    float3 half_extents;
    uint short_id; // 0 = background, 1..N = visible entities in this view
    float3 color_rgb;
    float pad;
    float4 rotation; // unit quaternion xyzw
};

float3 quatRotate(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

struct VsOutput {
    float4 clip_pos : SV_Position;
    float3 world_normal : NORMAL0;
    float3 color_rgb : COLOR0;
    nointerpolation uint short_id : TEXCOORD0;
};

struct PsOutput {
    float4 rgb : SV_Target0;
    uint entity_id : SV_Target1;
};

VsOutput vs_main(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID) {
    StructuredBuffer<BoxVertex> vertices = ResourceDescriptorHeap[g_bindless.vertex_srv_index];
    StructuredBuffer<GpuChunkHeader> chunks = ResourceDescriptorHeap[g_bindless.chunk_srv_index];
    StructuredBuffer<GpuBoxInstance> instances = ResourceDescriptorHeap[g_bindless.instance_srv_index];
    ConstantBuffer<FrameConstants> frame = ResourceDescriptorHeap[g_bindless.frame_cbv_index];

    BoxVertex v = vertices[vertex_id];
    GpuBoxInstance inst = instances[instance_id];
    GpuChunkHeader ch = chunks[inst.chunk_index];

    float3 rel_pos = ch.origin_rel.xyz + (inst.local_position + quatRotate(inst.rotation, v.position * inst.half_extents));
    float4 p4 = float4(rel_pos, 1.0);

    VsOutput out_v;
    out_v.clip_pos = float4(
        dot(frame.view_proj_row0, p4),
        dot(frame.view_proj_row1, p4),
        dot(frame.view_proj_row2, p4),
        dot(frame.view_proj_row3, p4)
    );
    out_v.world_normal = normalize(quatRotate(inst.rotation, v.normal));
    out_v.color_rgb = inst.color_rgb;
    out_v.short_id = inst.short_id;
    return out_v;
}

PsOutput ps_main(VsOutput input) {
    ConstantBuffer<FrameConstants> frame = ResourceDescriptorHeap[g_bindless.frame_cbv_index];

    float3 n = normalize(input.world_normal);
    float3 l = normalize(frame.sun_dir_and_ambient.xyz);
    float ndotl = saturate(dot(n, l));
    float ambient = frame.sun_dir_and_ambient.w;
    float shade = saturate(ambient + (1.0 - ambient) * ndotl);

    PsOutput out_p;
    out_p.rgb = float4(saturate(input.color_rgb * shade), 1.0);
    out_p.entity_id = input.short_id;
    return out_p;
}
