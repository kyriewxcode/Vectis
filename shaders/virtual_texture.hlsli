// Software VT for repeating BC7 material maps. A real mip chain beginning at
// tailMip remains bound to each material's original Texture2D descriptor.
// Only the finer levels live in 128-square pages with a four-texel gutter.

void vtRequest(uint id) {
    // Send one atomic per distinct page per wave, including hits (LRU).
    // SM 6.6 WaveMatch ignores helper lanes. Handle 32, 64 and 128 lanes.
    uint4 peers = WaveMatch(id);
    uint leader = peers.x ? firstbitlow(peers.x) :
                  peers.y ? firstbitlow(peers.y) + 32 :
                  peers.z ? firstbitlow(peers.z) + 64 : firstbitlow(peers.w) + 96;
    if (WaveGetLaneIndex() == leader) {
        RWByteAddressBuffer requests = ResourceDescriptorHeap[vtConfig.y];
        requests.InterlockedOr((id >> 5) * 4, 1u << (id & 31u));
    }
}

// Principal axes of the pixel footprint in *source texels*. Derivatives must
// precede frac() and page lookup, especially across the repeating UV seam.
float vtFootprint(float2 dx, float2 dy, out float2 axis) {
    float xx = dot(dx, dx), xy = dot(dx, dy), yy = dot(dy, dy);
    float major2 = 0.5 * ((xx + yy) + length(float2(xx - yy, 2.0 * xy)));
    float major = sqrt(major2);
    float minor = abs(dx.x * dy.y - dx.y * dy.x) / max(major, 1e-8);
    float2 dir = xx >= yy ? float2(major2 - yy, xy) : float2(xy, major2 - xx);
    dir *= rsqrt(max(dot(dir, dir), 1e-16));
    // Integrate the excess width beyond the minor-axis filter only.
    axis = (dx * dir.x + dy * dir.y) * saturate(1.0 - minor / max(major, 1e-8));
    return log2(max(1.0, max(minor, major * (1.0 / 8.0))));
}

float4 vtAtlas(SamplerState smp, uint slot, uint srgb, float2 local, float2 axis) {
    uint srv = vtConfig.z + (slot >> 12) * 2u + srgb;
    Texture2D<float4> atlas = ResourceDescriptorHeap[NonUniformResourceIndex(srv)];
    uint w, h;
    atlas.GetDimensions(w, h);
    float2 invSize = rcp(float2(w, h));
    float2 origin = float2(slot & 63u, (slot >> 6) & 63u) * 136.0;
    float2 center = local + 4.0;
    // A trilinear pair's finer mip can cover almost twice the desired width.
    // Cap the whole footprint symmetrically, not just the taps at a seam:
    // eight taps over eight texels put their outer centers at +/-3.5, leaving
    // another half texel for bilinear filtering inside the four-texel gutter.
    float width = length(axis);
    axis *= 8.0 / max(8.0, width);
    uint taps = min(8u, 1u + uint(width));
    float4 sum = 0.0;
    [loop] for (uint k = 0; k < taps; ++k) {
        float2 pos = center + axis * ((float(k) + 0.5) / float(taps) - 0.5);
        float2 bounded = clamp(pos, 0.501, 135.499);
        sum += atlas.SampleLevel(smp, (origin + bounded) * invSize, 0.0);
    }
    return sum / float(taps);
}

float4 sampleVirtual(Texture2D<float4> tail, SamplerState smp, uint texId,
                     float2 uv, bool feedback) {
    ByteAddressBuffer meta = ResourceDescriptorHeap[vtConfig.x];
    uint4 image = meta.Load4(texId * 16u);
    uint tailMip = image.z & 65535u;
    uint srgb = (image.z >> 16) & 1u;
    float2 dx = ddx(uv), dy = ddy(uv);
    if (image.w == 0u || tailMip == 0u) return tail.SampleGrad(smp, uv, dx, dy);

    float2 axis;
    float lod = vtFootprint(dx * image.xy, dy * image.xy, axis);
    if (lod >= float(tailMip)) return tail.SampleGrad(smp, uv, dx, dy);
    uint first = uint(lod);
    float blend = frac(lod);
    uint base = image.w - 1u;
    uint2 extent = image.xy;
    [loop] for (uint i = 0; i < first; ++i) {
        uint2 grid = (extent + 127u) >> 7;
        base += grid.x * grid.y;
        extent >>= 1;
    }

    float2 wrapped = frac(uv);
    float4 fine = 0.0;
    bool haveFine = false;
    // Resolve the desired trilinear pair. On a miss walk only the coarser
    // levels, without requesting the entire pyramid. Always end in the tail.
    [loop] for (uint level = first; level < tailMip; ++level) {
        uint2 grid = (extent + 127u) >> 7;
        float2 texel = wrapped * float2(extent);
        uint2 tile = min(uint2(texel) >> 7, grid - 1u);
        uint id = base + tile.y * grid.x + tile.x;
        if (feedback && (level == first || (level == first + 1u && blend > 0.0))) {
            vtRequest(id);
        }
        uint entry = meta.Load(vtConfig.w + id * 4u);
        if (entry != 0u) {
            float4 c = vtAtlas(smp, entry - 1u, srgb, texel - tile * 128u, axis * exp2(-float(level)));
            if (level != first) return haveFine ? lerp(fine, c, blend) : c;
            if (blend == 0.0) return c;
            fine = c;
            haveFine = true;
        } else if (haveFine) {
            // A missing neighbor must not blur a fully resident detailed page.
            return fine;
        }
        base += grid.x * grid.y;
        extent >>= 1;
    }
    float4 fallback = tail.SampleGrad(smp, uv, dx, dy);
    return haveFine ? lerp(fine, fallback, blend) : fallback;
}
