// M0 Bindless SM 6.6 Compute Probe Shader
// Writes 0x56435453 ("VCTS") via ResourceDescriptorHeap[uav_index].

struct ProbeConstants {
    uint uav_index;
    uint magic;
    uint reserved0;
    uint reserved1;
};

ConstantBuffer<ProbeConstants> g_probe : register(b0);

[numthreads(1, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x == 0 && tid.y == 0 && tid.z == 0) {
        RWByteAddressBuffer out_buf = ResourceDescriptorHeap[g_probe.uav_index];
        out_buf.Store(0, g_probe.magic);
    }
}
