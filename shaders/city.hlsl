// SM 6.6. See vectis-render/src/scene.rs for byte offsets and strides.
struct DrawRange { uint count, first; int base; uint reserved; };
struct Instance {
    float3 position; uint chunk;
    float3 scale; uint shortId;
    float3 center; uint materialOffset;
    float3 extent; uint hasFar;
    float3 tint; uint pad;
    DrawRange nearMesh, farMesh;
    float4 rotation;
};
// 64-byte GPU vertex matching vectis-render::scene::Vertex and VMS3 meshlet clusters.
struct Vertex {
    float3 position;
    float3 normal;
    float4 tangent;
    float2 uv0;
    float2 uv1;
    uint primitive;
    uint color;
};
float4 vertexColor(Vertex v) {
    return float4((v.color >> uint4(0, 8, 16, 24)) & 255u) / 255.0;
}
// 96-byte 16-byte-aligned glTF 2.0 PBR material matching vectis-render::scene::Material.
static const uint MAT_FLAG_ALPHA_MASK = 1u;
static const uint MAT_FLAG_DOUBLE_SIDED = 2u;
static const uint MAT_FLAG_ALPHA_BLEND = 4u;
struct Material {
    float4 baseColorFactor;
    float4 emissiveAndCutoff; // xyz = emissiveFactor * emissiveStrength, w = alphaCutoff
    float4 pbrParams;         // x = metallic, y = roughness, z = normalScale, w = occlusionStrength
    uint baseTex, baseSmp, mrTex, mrSmp;
    uint normalTex, normalSmp, occTex, occSmp;
    uint emissiveTex, emissiveSmp, uvSets, flags;
};
struct Command {
    uint slot, lod;
    uint count, instances, first;
    int base;
    uint start;
};

cbuffer View : register(b0) {
    // DXC requires consistent explicit packing throughout a cbuffer. These
    // offsets preserve the View ABI with either optional extension enabled.
    float4 rows[4] : packoffset(c0);
    float4 planes[6] : packoffset(c4);
    float4 lodConfig : packoffset(c10);
    float4 sun : packoffset(c11);
    uint4 counts : packoffset(c12); // active, command capacity, width, height
    float4 eye : packoffset(c13);
    float4 rightRay : packoffset(c14); // w = HDRI lighting gain
    float4 upRay : packoffset(c15); // w = RTAO radius (m)
    uint4 lighting : packoffset(c16); // shadow atlas SRV, sky SRV, sky UAV, shadow tile size
    float4 lightEast : packoffset(c17);
    float4 lightNorth : packoffset(c18);
    float4 cascades[4] : packoffset(c19);
    uint4 cloudGrid : packoffset(c23); // transfer SRV / UAV, lattice SRV / UAV
    float4 oldRows[4] : packoffset(c24);
    float4 eyeShift : packoffset(c28); // current eye in the previous frame, history usable
    uint4 hiz : packoffset(c29); // occluder depth SRV and pyramid level count
    uint4 weather : packoffset(c30);
    uint4 v04Views : packoffset(c31); // hdr SRV, fxaaSrc SRV, env SRV, env sampler
    uint4 v04Flags : packoffset(c32); // shadingMode, fxaa sampler, envMaxMip, dxrHasAlpha
    uint4 v05Lights : packoffset(c33); // [localLightsSrv, clusterSrv, clusterUav, activeLightCount]
    float4 v05Cluster : packoffset(c34); // [tileSizePx(32), tilesX, tilesY, slicesZ(16)]
    float4 v05ClusterZ : packoffset(c35); // [near, far, logScale/invRange, logBias]
    uint4 v05Diag : packoffset(c36); // [localDirectUav, shadowMaskUav, v05Flags, frameSeed]
    float4 v05SunShadow : packoffset(c37); // [snappedSunZ, tanSunRadius, softSamples, pcssMaxTexels]
    uint4 v05LocalShadow : packoffset(c38); // [spotAtlasSrv, spotMatsSrv, spotShadowCount, tileSize(512)]
    uint4 v05Ibl : packoffset(c39); // [irradianceSrv, prefilteredSrv, brdfLutSrv, envCubeSrv]
    uint4 v05IblParams : packoffset(c40); // [iblMaxMip(5), brdfSmp, cubeSmp, iblFlags]
    float clusterLodError : packoffset(c41.x); // allowed projected simplification error in pixels
    uint packedCutSrv : packoffset(c41.y);
    uint packedPageBase : packoffset(c41.z);
    uint packedSubpixel : packoffset(c41.w); // subpixel applies to single-sample packed meshes
#ifdef VECTIS_VT
    uint4 vtConfig : packoffset(c42); // metadata SRV, request UAV, first atlas SRV, page table byte offset
#endif
#ifdef VECTIS_PACKED_SCENE
    // Reserve c42 for VT even when virtual textures are disabled.
    uint4 vsmConfig : packoffset(c43);      // enabled, dirty rectangle count, streamed mask levels, reserved
    float4 vsmOrigin[4] : packoffset(c44);  // relative east/min, north/max, absolute eye sun Z
    uint4 vsmTable[256] : packoffset(c48);  // four 16x16 levels, four page IDs per vector
    uint4 vsmRects[1024] : packoffset(c304); // level, virtual XY, physical XY, extent in pages
    uint4 packedAux : packoffset(c1328); // traversal, cone, visibility and micro directory SRVs
#endif
};
// High byte reserved for interactive DisplayMode. Zero for all native captures.
uint viewportMode() { return v05Diag.z >> 24; }
cbuffer Root : register(b1) {uint drawSlot, drawLod;};
StructuredBuffer<Instance> instances : register(t0);
StructuredBuffer<uint> activeSlots : register(t1);
StructuredBuffer<float4> origins : register(t2);
#ifdef VECTIS_PACKED_SCENE
#include "packed_vertex.hlsli"
#else
StructuredBuffer<Vertex> vertices : register(t3);
Vertex fetchVertex(uint id) { return vertices[id]; }
#endif
StructuredBuffer<Material> materials : register(t4);
StructuredBuffer<uint> bindings : register(t5);
RWByteAddressBuffer stats : register(u0); // actual commands, triangles, dropped, near count
RWStructuredBuffer<Command> commands : register(u1);
RWByteAddressBuffer fragments : register(u2);
RWByteAddressBuffer earlyStats : register(u3);
RWStructuredBuffer<Command> earlyDraws : register(u4);
RWStructuredBuffer<Command> candidates : register(u5);
RWByteAddressBuffer pyramid : register(u6);
RWByteAddressBuffer lateStats : register(u7);
RWStructuredBuffer<Command> lateDraws : register(u8);

#if defined(VECTIS_MESH)
StructuredBuffer<uint> pageTable : register(t8);
RWByteAddressBuffer meshStats : register(u9);
#ifdef VECTIS_MICRO
RWByteAddressBuffer microBuffer : register(u10);
#endif
#endif

[numthreads(1,1,1)]
void Reset() {
    stats.Store4(0, uint4(0,0,0,0));
    stats.Store(16,0);
    #if defined(VECTIS_MESH)
    meshStats.Store4(0,0);
    meshStats.Store4(16,0);
    meshStats.Store4(32,0);
    meshStats.Store4(48,0);
    meshStats.Store4(64,0);
    meshStats.Store4(80,0);
    #endif
}
[numthreads(8,8,1)]
void ClearHeat(uint3 p:SV_DispatchThreadID) {
    if(all(p.xy < counts.zw)) fragments.Store((p.y*counts.z+p.x)*4,0);
}
float dotOrdered(float3 a,float3 b) {
    precise float s=(a.x*b.x+a.y*b.y)+a.z*b.z;
    return s;
}

[numthreads(64,1,1)]
void Cull(uint3 p:SV_DispatchThreadID) {
    if(p.x>=counts.x) return;
    uint slot=activeSlots[p.x];
    Instance inst=instances[slot];
    float3 c=origins[inst.chunk].xyz+inst.center;
    float3 e=inst.extent;
    precise float closest=0;
    [unroll] for(uint i=0;i<6;++i) {
        float4 plane=planes[i], a=abs(plane);
        precise float d=dotOrdered(plane.xyz,c)+plane.w;
        precise float r=dotOrdered(a.xyz,e);
        precise float tol=1e-6*(1+dotOrdered(a.xyz,abs(c))+a.w+r);
        if(d+r < -tol) return;
        if(i==4) closest=d-r;
    }
    precise float divisor=lodConfig.w==1 ? closest+lodConfig.z : 1;
    precise float span=max(max(e.x,e.y),e.z)*lodConfig.x;
    bool farLevel=inst.hasFar!=0 && closest>0 && span<divisor*lodConfig.y;
    #if defined(VECTIS_MESH)
    // Make Hi-Z, diagnostics and the opaque pass agree on the actual level.
    if (pageTable[0] != 0xffffffffu && inst.hasFar != 0)
        farLevel = farLevel || pageTable[inst.nearMesh.reserved*2+1] == 0;
    #endif
    // A separate reservation counter keeps ExecuteIndirect bounded even when
    // output capacity is zero. No contended compare/exchange retry loop.
    uint offset;
    stats.InterlockedAdd(16,1,offset);
    if(offset>=counts.y) {stats.InterlockedAdd(8,1); return;}
    stats.InterlockedAdd(0,1);
    DrawRange mesh=inst.nearMesh;
    if(farLevel) mesh=inst.farMesh;
    Command cmd={slot,(uint)farLevel,mesh.count,1,mesh.first,mesh.base,0};
    commands[offset]=cmd;
    stats.InterlockedAdd(4,mesh.count/3);
    if(!farLevel) stats.InterlockedAdd(12,1);
}

// A prediction from the previous frame may only defer a draw. Only this
// frame's early depth can reject it. Each texel stores the *minimum* reversed
// Z of its whole tile. An uncovered sample (zero) prevents occlusion.
uint2 tileDims(uint level) {
    uint step = 4u << level;
    return (counts.zw + step - 1) / step;
}
uint tileOffset(uint level) {
    uint base=0;
    for(uint l=0;l<level;++l) {
        uint2 dim=tileDims(l);
        base+=dim.x*dim.y;
    }
    return base;
}
uint tileAddress(uint offset, uint w, uint2 pos) {
    return (offset + pos.y*w + pos.x)*4;
}
[numthreads(8,8,1)]
void HizReduce(uint3 id:SV_DispatchThreadID) {
    uint level=drawSlot;
    uint2 dim=tileDims(level);
    if(any(id.xy>=dim))return;
    float depth=1;
    if(level==0) {
        Texture2D<float> source=ResourceDescriptorHeap[hiz.x];
        [unroll] for(uint y=0;y<4;++y)
        [unroll] for(uint x=0;x<4;++x) {
            uint2 pos=min(id.xy*4+uint2(x,y),counts.zw-1);
            float z = source.Load(int3(pos,0));
#ifdef VECTIS_MICRO
            // Combine both rasterizers per sample BEFORE the reversed-Z
            // minimum. An uncovered sample must keep the tile open.
            z = max(z, asfloat(microBuffer.Load((pos.y*counts.z+pos.x)*8u + 4u)));
#endif
            depth = min(depth, z);
        }
    } else {
        uint offset=tileOffset(level-1);
        uint2 childDim=tileDims(level-1);
        [unroll] for(uint j=0;j<2;++j)
        [unroll] for(uint i=0;i<2;++i) {
            uint2 child=min(id.xy*2+uint2(i,j),childDim-1);
            depth=min(depth,asfloat(pyramid.Load(tileAddress(offset,childDim.x,child))));
        }
    }
    pyramid.Store(tileAddress(tileOffset(level),dim.x,id.xy),asuint(depth));
}

bool occludedBounds(float3 center,float3 extent,bool old) {
    if(old)center+=eyeShift.xyz;
    float2 lo=1,hi=-1;
    float closest=0;
    [unroll] for(uint i=0;i<8;++i) {
        float3 signCorner=float3(i&1,(i>>1)&1,(i>>2)&1)*2-1;
        float4 pt=float4(center+extent*signCorner,1);
        float4 clip;
        [unroll] for(uint j=0;j<4;++j) clip[j]=dot(old ? oldRows[j] : rows[j],pt);
        // With positive w throughout the box the extrema are at corners.
        // Only a depth-plane crossing makes this projection unsafe.
        if(clip.w<=0 || clip.z<=0 || clip.z>=clip.w) return false;
        float3 ndc=clip.xyz/clip.w;
        lo=min(lo,ndc.xy);
        hi=max(hi,ndc.xy);
        closest=max(closest,ndc.z);
    }
    // Clip the projected rectangle, not the 3D box. A previous-frame
    // projection may be wholly offscreen, so never query an empty rectangle.
    if(any(lo >= 1.0) || any(hi <= -1.0)) return false;
    lo=max(lo,-1.0);
    hi=min(hi,1.0);
    float2 a=(float2(lo.x,-hi.y)*.5+.5)*counts.zw;
    float2 b=(float2(hi.x,-lo.y)*.5+.5)*counts.zw;
    // Expand by a pixel and require a strict depth separation.
    uint2 start=(uint2)max(0.,floor(a)-1);
    uint2 end=min(counts.zw-1,(uint2)ceil(b)+1);
    uint level=0;
    while(level+1<hiz.y && any((end-start)>(12u<<level))) ++level;
    start>>=(level+2);
    end>>=(level+2);
    if(any(end-start>8))return false;
    uint offset=tileOffset(level);
    uint stride=tileDims(level).x;
    for(uint y=start.y;y<=end.y;++y)
    for(uint x=start.x;x<=end.x;++x) {
        float z=asfloat(pyramid.Load(tileAddress(offset,stride,uint2(x,y))));
        if(z<=closest+max(1.e-7,closest*1.e-5))return false;
    }
    return true;
}
bool occluded(uint slot,bool old) {
    Instance inst=instances[slot];
    return occludedBounds(origins[inst.chunk].xyz+inst.center,inst.extent,old);
}
[numthreads(1,1,1)]
void HizReset() {
    earlyStats.Store4(0,0);
    lateStats.Store4(0,0);
}
[numthreads(64,1,1)]
void HizFirst(uint3 p:SV_DispatchThreadID) {
    if(p.x>=stats.Load(0))return;
    Command cmd=commands[p.x];
    uint index;
    if(eyeShift.w!=0 && occluded(cmd.slot,true)) {
        earlyStats.InterlockedAdd(8,1,index);
        candidates[index]=cmd;
        return;
    }
    earlyStats.InterlockedAdd(0,1,index);
    earlyDraws[index]=cmd;
    earlyStats.InterlockedAdd(4,cmd.count/3);
    if(cmd.lod==0)earlyStats.InterlockedAdd(12,1);
}
[numthreads(64,1,1)]
void HizRetest(uint3 p:SV_DispatchThreadID) {
    if(p.x>=earlyStats.Load(8))return;
    Command cmd=candidates[p.x];
    if(occluded(cmd.slot,false))return;
    uint index;
    lateStats.InterlockedAdd(0,1,index);
    lateDraws[index]=cmd;
    lateStats.InterlockedAdd(4,cmd.count/3);
    if(cmd.lod==0)lateStats.InterlockedAdd(12,1);
}

static const float PI = 3.14159265;

float3 quatRotate(float4 q, float3 v) {
    float3 t = 2. * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}
float3x3 quatToMat3(float4 q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;
    return float3x3(
        1. - 2. * (yy + zz), 2. * (xy - wz),      2. * (xz + wy),
        2. * (xy + wz),      1. - 2. * (xx + zz), 2. * (yz - wx),
        2. * (xz - wy),      2. * (yz + wx),      1. - 2. * (xx + yy)
    );
}

float uv0Scale(uint uvSets) {
    uint q = uvSets >> 16u;
    return q != 0u ? float(q) * (1.0 / 16.0) : 1.0;
}

float2 selectUv(uint uvSets, uint slotIndex, float2 uv0, float2 uv1) {
    uint sel = (uvSets >> (slotIndex * 2u)) & 3u;
    return sel == 1u ? uv1 : uv0 * uv0Scale(uvSets);
}

#ifdef VECTIS_VT
#include "virtual_texture.hlsli"
#endif

#ifdef VECTIS_VIS_RESOLVE
static float4 visDx, visDy;
#endif
float4 sampleMaterial(uint texId, uint samplerId, float2 uv, bool feedback, bool useUv1 = false, float uvScale = 1.0) {
    Texture2D<float4> image = ResourceDescriptorHeap[NonUniformResourceIndex(texId)];
    SamplerState smp = SamplerDescriptorHeap[NonUniformResourceIndex(samplerId)];
#ifdef VECTIS_VIS_RESOLVE
    float2 dx = useUv1 ? visDx.zw : visDx.xy * uvScale;
    float2 dy = useUv1 ? visDy.zw : visDy.xy * uvScale;
#else
    float2 dx = ddx(uv), dy = ddy(uv);
#endif
#ifdef VECTIS_VT
    if (vtConfig.x != 0u) return sampleVirtual(image, smp, texId, uv, feedback, dx, dy);
#endif
#ifdef VECTIS_VIS_RESOLVE
    return image.SampleGrad(smp, uv, dx, dy);
#else
    return image.Sample(smp, uv);
#endif
}

float3 fallbackTangent(float3 n) {
    float3 helper = abs(n.x) < 0.9 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
    float3 t = helper - n * dot(n, helper);
    return t * rsqrt(max(dot(t, t), 1e-16));
}

// Strict glTF 2.0 alphaMode == "MASK" discard test: alpha < alphaCutoff discards,
// alpha == alphaCutoff (e.g. 153/255 == 0.6f) is KEPT.
void alphaMaskDiscard(Material m, float2 uv0, float2 uv1, float vertexAlpha, bool residentMask = false) {
    if ((m.flags & MAT_FLAG_ALPHA_BLEND) != 0u) discard;
    if ((m.flags & MAT_FLAG_ALPHA_MASK) != 0u) {
        float alpha = m.baseColorFactor.a * vertexAlpha;
        if (m.baseTex != 0xffffffff) {
            float2 uv = selectUv(m.uvSets, 0u, uv0, uv1);
            // Coarse VSM pages must be independent of the camera's streamed mip set.
            // Nearby shadows use the exact color mapping without generating feedback.
#if defined(VECTIS_PACKED_SCENE) && defined(VECTIS_VT)
            if (residentMask && vtConfig.x != 0u) {
                Texture2D<float4> tail = ResourceDescriptorHeap[NonUniformResourceIndex(m.baseTex)];
                SamplerState smp = SamplerDescriptorHeap[NonUniformResourceIndex(m.baseSmp)];
                alpha *= tail.Sample(smp, uv).a;
            } else
#endif
            alpha *= sampleMaterial(m.baseTex, m.baseSmp, uv, false, ((m.uvSets >> 0u) & 3u) == 1u, uv0Scale(m.uvSets)).a;
        }
        if (alpha < m.emissiveAndCutoff.w) {
            discard;
        }
    }
}

#include "shadows.hlsli"

struct Interpolants {
    float4 clip : SV_Position;
    float3 world : WORLD;
    float3 normal : NORMAL;
    float4 tangent : TANGENT;
    float2 uv0 : TEXCOORD0;
    float2 uv1 : TEXCOORD1;
    nointerpolation uint mid : MATERIAL;
    nointerpolation uint sid : ENTITY;
    float4 tint : COLOR;
};

Interpolants transformVertex(Instance inst, Vertex v) {
    float3 rel = origins[inst.chunk].xyz + (inst.position + quatRotate(inst.rotation, v.position * inst.scale));
    float4 p = float4(rel, 1);
    Interpolants o;
    o.clip = float4(dot(rows[0], p), dot(rows[1], p), dot(rows[2], p), dot(rows[3], p));
    o.world = rel;
    float3 nRaw = quatRotate(inst.rotation, v.normal / inst.scale);
    o.normal = nRaw * rsqrt(max(dot(nRaw, nRaw), 1e-16));
    float3 tRaw = quatRotate(inst.rotation, v.tangent.xyz * inst.scale);
    float tLen2 = dot(tRaw, tRaw);
    o.tangent = float4(tLen2 > 1e-16 ? tRaw * rsqrt(tLen2) : fallbackTangent(o.normal), v.tangent.w < 0.0 ? -1.0 : 1.0);
    o.uv0 = v.uv0;
    o.uv1 = v.uv1;
    o.mid = bindings[inst.materialOffset + v.primitive];
    o.sid = inst.shortId;
    o.tint = float4(inst.tint, 1.0) * vertexColor(v);
    return o;
}

Interpolants VS(uint id : SV_VertexID) {
    Instance inst = instances[drawSlot];
    // SV_VertexID is the index value. The IA base vertex shifts bound vertex
    // streams only, so account for the base explicitly in manual vertex fetch.
    uint baseVertex = drawLod == 0 ? inst.nearMesh.base : inst.farMesh.base;
    Interpolants o = transformVertex(inst, fetchVertex(baseVertex + id));
    if (viewportMode() == 8u) o.sid = inst.hasFar != 0u ? drawLod : 2u;
    return o;
}

// A draw may contain both single- and double-sided primitives. The importer
// fixes reflected node winding at bake time and instances have positive scales.
bool cullBackFace(uint flags, bool isFrontFace) {
    return !isFrontFace && (flags & MAT_FLAG_DOUBLE_SIDED) == 0u;
}

#if defined(VECTIS_MESH)
#include "mesh.hlsli"
#if defined(VECTIS_VIS_WRITE) || defined(VECTIS_VIS_RESOLVE)
#include "visibility.hlsli"
#endif
#endif

// Hi-Z occluders and depth-only captures must match the main camera's coverage.
void MaskDepthPS(Interpolants i, bool isFrontFace : SV_IsFrontFace) {
    Material m = materials[i.mid];
    if (cullBackFace(m.flags, isFrontFace)) discard;
    alphaMaskDiscard(m, i.uv0, i.uv1, i.tint.a);
}

// Live heat follows the camera. Native fragments.u32 retains both faces.
void CountPS(Interpolants i, bool isFrontFace : SV_IsFrontFace) {
    Material m = materials[i.mid];
    if (viewportMode() == 6u && cullBackFace(m.flags, isFrontFace)) discard;
    alphaMaskDiscard(m, i.uv0, i.uv1, i.tint.a);
    uint2 p = uint2(i.clip.xy);
    fragments.InterlockedAdd(4 * (p.y * counts.z + p.x), 1);
}

// Single scattering in two exponential layers. Distances here are kilometres.
float4 HeatPS(float4 p : SV_Position) : SV_Target0 {
    uint count = fragments.Load(4 * (uint(p.y) * counts.z + uint(p.x)));
    float3 rgb = count == 0 ? float3(9,14,24) : count == 1 ? float3(21,96,151) :
                 count == 2 ? float3(33,192,182) : count == 3 ? float3(255,210,54) :
                 count <= 6 ? float3(255,113,31) : float3(240,33,65);
    return float4(rgb / 255.0, 1);
}

// A low-resolution sky-view LUT is computed once per frame in linear HDR.
static const float Planet = 6360.;
static const float Top = 6460.;
static const float3 BetaR = float3(.005802, .013558, .033100);
static const float BetaM = .0042;
float throughShell(float3 p, float3 d) {
    float k = dot(p, d);
    return sqrt(max(0., k * k + (Top * Top - dot(p, p)))) - k;
}
float2 density(float3 p) {
    float altitude = max(length(p) - Planet, 0.);
    return exp(-altitude / float2(8., 1.2));
}
float3 transmittance(float2 optical) {
    return exp(-BetaR * optical.x - BetaM * 1.1 * optical.y);
}
float3 integrateSky(float3 ray, float3 dir) {
    float3 origin = float3(0, Planet + clamp(eye.y * .001, .002, 32.), 0);
    float limit = throughShell(origin, ray);
    float2 viewOD = 0;
    float3 air = 0;
    float3 mist = 0;
    float t = 0;
    [loop] for (uint i = 1; i <= 16; i++) {
        float end = limit * (i * i / 256.);
        float3 p = origin + ray * (.5 * (t + end));
        float2 segment = density(p) * (end - t);
        float k = dot(p, dir);
        bool occluded = k < 0 && k * k > dot(p, p) - Planet * Planet;
        if (!occluded) {
            float dist = throughShell(p, dir);
            float2 sunOD = 0;
            float u = 0;
            [loop] for (uint j = 1; j <= 8; j++) {
                float next = dist * (j * j / 64.);
                sunOD += density(p + dir * (.5 * (next + u))) * (next - u);
                u = next;
            }
            float3 light = transmittance(viewOD + .5 * segment + sunOD);
            air += light * segment.x;
            mist += light * segment.y;
        }
        viewOD += segment;
        t = end;
    }
    float cosA = clamp(dot(ray, dir), -1., 1.);
    float phaseR = 3. * (1. + cosA * cosA) / (16. * PI);
    float g = .76;
    float phaseM = (1. - g * g) / (4. * PI * pow(max(.01, 1. + g * g - 2. * g * cosA), 1.5));
    return 22. * (BetaR * air * phaseR + BetaM * mist * phaseM);
}

[numthreads(8,8,1)]
void Atmosphere(uint3 i : SV_DispatchThreadID) {
    RWTexture2D<float4> radiance = ResourceDescriptorHeap[lighting.z];
    uint w, h;
    radiance.GetDimensions(w, h);
    if (i.x >= w || i.y >= h) return;
    float2 uv = float2(i.xy) / float2(w - 1, h - 1);
    float y = uv.y * uv.y;
    float az = uv.x * PI;
    float3 ray = float3(cos(az) * sqrt(1 - y * y), y, sin(az) * sqrt(1 - y * y));
    float3 direction = float3(length(sun.xz), sun.y, 0);
    radiance[i.xy] = float4(integrateSky(ray, direction), 1);
}

float3 skyLookup(float3 ray) {
    Texture2D<float4> skyTable = ResourceDescriptorHeap[lighting.y];
    uint w, h;
    skyTable.GetDimensions(w, h);
    float cosA = dot(ray.xz, sun.xz) / max(1e-6, length(ray.xz) * length(sun.xz));
    float2 pos = float2(acos(clamp(cosA, -1., 1.)) / PI, sqrt(saturate(ray.y))) * float2(w - 1, h - 1);
    int2 i = min(int2(pos), int2(w - 2, h - 2));
    float2 t = pos - i;
    return lerp(lerp(skyTable.Load(int3(i, 0)).rgb, skyTable.Load(int3(i + int2(1, 0), 0)).rgb, t.x),
        lerp(skyTable.Load(int3(i + int2(0, 1), 0)).rgb, skyTable.Load(int3(i + 1, 0)).rgb, t.x), t.y);
}

float2 dirToEquirectUv(float3 d) {
    float3 n = normalize(d);
    float u = atan2(n.z, n.x) / (2.0 * PI) + 0.5;
    float v = acos(clamp(n.y, -1.0, 1.0)) / PI;
    return float2(u, v);
}

float3 sampleEnv(float3 d, float mip) {
    Texture2D<float4> envTex = ResourceDescriptorHeap[v04Views.z];
    SamplerState envSmp = SamplerDescriptorHeap[v04Views.w];
    return envTex.SampleLevel(envSmp, dirToEquirectUv(d), mip).rgb;
}

float3 sampleEnvCube(float3 d, float mip) {
    TextureCube<float4> envCube = ResourceDescriptorHeap[v05Ibl.w];
    SamplerState cubeSmp = SamplerDescriptorHeap[v05IblParams.z];
    return envCube.SampleLevel(cubeSmp, d, mip).rgb;
}

#include "weather.hlsli"

float3 aerial(float3 surface, float3 ray, float distance) {
    if (lighting.y == 0xffffffff)
        return lerp(surface, float3(.86, 1.04, 1.23), 1. - exp(-distance * .0007));
    // The sky table integrates to space. A finite, downward-looking segment
    // does not receive the whole horizon's forward-scattered solar radiance.
    // Approximate the urban aerosol column using density at mid-segment height.
    float d = max(distance, 0.);
    float column = d * exp(-max(0., eye.y + ray.y * .5 * d) / 1200.);
    float3 horizon = skyLookup(ray);
    float luminance = dot(horizon, float3(.2126, .7152, .0722));
    float3 scattered = horizon / (1. + luminance * 1.15);
    float3 haze = lerp(scattered, horizon, smoothstep(2000., 12000., d));
    float3 atten = exp(-column * float3(.000185, .000206, .000245));
    return lerp(haze, surface, atten);
}

float3 toSrgb(float3 c) {
    c = saturate(c);
    return select(c <= 0.0031308, 12.92 * c, 1.055 * pow(c, 1. / 2.4) - 0.055);
}
float3 tone(float3 c) {
    c = max(c * sun.w, 0.);
    return toSrgb((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14));
}

float3 evalDirectGGX(
    float3 base,
    float metallic,
    float roughness,
    float specAaVar,
    float3 n,
    float3 v,
    float3 l,
    float3 radiance
) {
    float nl = saturate(dot(n, l));
    if (nl <= 0.0) return float3(0.0, 0.0, 0.0);
    float3 lv = l + v;
    float lvLenSq = dot(lv, lv);
    if (lvLenSq < 1e-16) return float3(0.0, 0.0, 0.0);
    float3 h = lv * rsqrt(max(lvLenSq, 1e-8));
    float nv = max(saturate(dot(n, v)), 0.001);
    float nh = saturate(dot(n, h));
    float vh = saturate(dot(v, h));
    float a = max(roughness * roughness, 0.0025);
    float a2 = clamp(a * a + specAaVar, 6.25e-6, 1.0);
    float denom = nh * nh * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * max(denom * denom, 1e-11));
    float G = 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 0.0001);
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), base, metallic);
    float3 F = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
    float3 diffuse = base * (1.0 - metallic) * (1.0 - F) / PI;
    return (diffuse + F * D * G) * nl * radiance;
}

#ifdef VECTIS_DXR
#include "raytracing.hlsli"
#endif

#include "local_lights.hlsli"

struct ShadeTerms {
    float3 direct;
    float3 ambient;
    float3 reflection;
    float3 emissive;
    float3 localDirect;
    float4 shadowMask;
};

ShadeTerms shade(
    float3 base,
    float metallic,
    float roughness,
    float ao,
    float3 emissive,
    float specAaVar,
    float3 n,
    float3 v,
    float3 p,
    float2 screenPos
) {
    float3 l = sun.xyz;
    float nl = saturate(dot(n, l));
    float nv = max(saturate(dot(n, v)), 0.001);
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), base, metallic);

    float3 hemiAmbient = lerp(float3(.15, .135, .12), float3(.38, .48, .64), saturate(.5 + .5 * n.y));
#ifdef VECTIS_DXR
    float visibility = nl > 0.0
        ? (((v05Diag.z & V05_FLAG_SOFT_SHADOWS) != 0u) ? raySunSoft(p, n, screenPos) : raySun(p, n))
        : 1.0;
#else
    float visibility = nl > 0.0 ? sunlight(p, n, screenPos) : 1.0;
#endif
    visibility *= cloudShadow(p);

    float3 daylight = float3(3.75, 3.4, 3.05);
    if (lighting.y != 0xffffffff) {
        float t = smoothstep(.03, .77, l.y);
        daylight = lerp(float3(4.2, 1.27, .55), float3(4.1, 3.66, 3.25), t) * smoothstep(-.01, .12, l.y);
        hemiAmbient *= float3(.72, .83, .96) * (.12 + .88 * smoothstep(-.04, .33, l.y));
    } else {
        // Keep el=0 (l.y==0) at full strength for V0.2 horizontal-sun tests while
        // smoothly zeroing direct sun when strictly below the horizon (e.g. night tests).
        daylight *= smoothstep(-0.08, -0.001, l.y);
    }

    float3 sunDirect = evalDirectGGX(base, metallic, roughness, specAaVar, n, v, l, daylight * visibility);
    LocalLightingResult localRes = evalClusteredLocalLights(
        base,
        metallic,
        roughness,
        specAaVar,
        n,
        v,
        p,
        screenPos
    );

    float3 diffuseEnv = hemiAmbient;
    float3 reflected;
    if (v04Views.z != 0xffffffff) {
        if ((v05IblParams.w & V05_IBL_FLAG_SPLIT_SUM) != 0u && v05Ibl.x != 0xffffffff) {
            // M27 Energy-conserving Fdez-Aguera multiscatter Split-Sum IBL.
            TextureCube<float4> irradCube = ResourceDescriptorHeap[v05Ibl.x];
            TextureCube<float4> prefiltCube = ResourceDescriptorHeap[v05Ibl.y];
            Texture2D<float2> brdfLut = ResourceDescriptorHeap[v05Ibl.z];
            SamplerState brdfSmp = SamplerDescriptorHeap[v05IblParams.y];
            SamplerState cubeSmp = SamplerDescriptorHeap[v05IblParams.z];

            float3 irradiance = irradCube.SampleLevel(cubeSmp, n, 0.0).rgb;
            float3 rDir = reflect(-v, n);
            float3 prefiltered = prefiltCube.SampleLevel(cubeSmp, rDir, roughness * float(v05IblParams.x)).rgb;
            float2 brdf = brdfLut.SampleLevel(brdfSmp, float2(nv, roughness), 0.0).rg;

            float3 FssEss = f0 * brdf.x + brdf.y;
            float Ess = brdf.x + brdf.y;
            float Ems = max(1.0 - Ess, 0.0);
            float3 Favg = f0 + (1.0 - f0) / 21.0;
            float3 FmsEms = (FssEss * Favg / max(1.0 - Ems * Favg, 1e-5)) * Ems;
            float3 kS = FssEss + FmsEms;
            reflected = prefiltered * kS;
            diffuseEnv = irradiance * max(1.0 - kS, 0.0);
        } else {
            // Legacy V0.4 equirectangular approximation (--ibl-mode legacy).
            float maxMip = float(v04Flags.z);
            float3 rawDiff = sampleEnv(n, max(maxMip - 2.0, 0.0));
            diffuseEnv = (rawDiff / (1.0 + rawDiff / 2.5)) * (0.65 / PI);
            float3 rDir = reflect(-v, n);
            float3 rawSpec = sampleEnv(rDir, roughness * maxMip);
            float specCap = lerp(24.0, 1.8, roughness * roughness);
            float3 envSpec = rawSpec / (1.0 + rawSpec / specCap);
            float3 fresnel = f0 + (max(1.0 - roughness, f0) - f0) * pow(1.0 - nv, 5.0);
            float envAtten = lerp(1.0, 0.45, roughness * roughness);
            reflected = envSpec * fresnel * envAtten;
        }
        diffuseEnv *= rightRay.w;
        reflected *= rightRay.w;
    } else if (lighting.y != 0xffffffff) {
        // Analytical physical-sky specular reflection when physical sky is active without HDRI IBL:
        // soft-cap sky radiance to match hemiAmbient energy and attenuate strongly on rough
        // dielectrics so smooth glass/water/metals reflect crisp sky while rough asphalt stays matte.
        float3 rDir = reflect(-v, n);
        float3 rawSky = skyLookup(float3(rDir.x, max(rDir.y, 0.02), rDir.z));
        float3 skyRefl = rawSky / (1.0 + rawSky * 0.85);
        float3 groundRefl = hemiAmbient * 0.55;
        float upMask = smoothstep(-0.12, 0.18, rDir.y);
        float3 envRefl = lerp(groundRefl, skyRefl, upMask);
        float smoothness = saturate(1.0 - roughness);
        float specWeight = smoothness * smoothness;
        float3 roughAvg = lerp(groundRefl, hemiAmbient * 0.95, 0.55);
        envRefl = lerp(roughAvg, envRefl, specWeight);
        float3 f90 = max(float3(specWeight, specWeight, specWeight), f0);
        float3 fresnel = f0 + (f90 - f0) * pow(1.0 - nv, 5.0);
        float envAtten = lerp(0.28, 0.85, specWeight);
        reflected = envRefl * fresnel * envAtten;
    } else {
        reflected = hemiAmbient * f0 * 0.45;
    }

#ifdef VECTIS_DXR
    float strength = 1. - smoothstep(.12, .9, roughness);
    if (strength > 0. && dot(n, v) > 0.) {
        float3 fresnel = f0 + (max(1. - roughness, f0) - f0) * pow(1. - nv, 5.);
        reflected = lerp(reflected, rayReflection(p, n, v, roughness, daylight) * fresnel, strength);
    }
#endif

    ShadeTerms outTerms;
    outTerms.direct = sunDirect + localRes.radiance;
    // Per glTF 2.0 / M21 / M27 contract: effective AO modulates indirect diffuse ambient ONLY.
    outTerms.ambient = diffuseEnv * base * (1.0 - metallic) * ao;
    outTerms.reflection = reflected;
    outTerms.emissive = emissive;
    outTerms.localDirect = localRes.radiance;
    outTerms.shadowMask = float4(
        nl > 0.0 ? visibility : 0.0,
        localRes.localShadowVis,
        float(localRes.shadowCastingTouched),
        1.0
    );
    return outTerms;
}

#if defined(HDR) || defined(ID) || defined(ALBEDO) || defined(NORMALS) || defined(DIRECT) || defined(AMBIENT) || defined(REFLECTION) || defined(EMISSIVE) || defined(AO)
#define VECTIS_HAS_RTV 1
struct Output {
#ifdef HDR
    float4 hdr : HDR;
#endif
#ifdef ID
    uint sid : ID;
#endif
#ifdef ALBEDO
    float4 albedo : ALBEDO;
#endif
#ifdef NORMALS
    float4 normal : NORMALS;
#endif
#ifdef DIRECT
    float4 direct : DIRECT;
#endif
#ifdef AMBIENT
    float4 ambient : AMBIENT;
#endif
#ifdef REFLECTION
    float4 reflection : REFLECTION;
#endif
#ifdef EMISSIVE
    float4 emissive : EMISSIVE;
#endif
#ifdef AO
    float ao : AO;
#endif
};
#endif

#if defined(VECTIS_HAS_RTV) || defined(VECTIS_LOCAL_DIRECT_UAV) || defined(VECTIS_SHADOW_MASK_UAV)
#if defined(VECTIS_DIAG_EARLY_Z) || (defined(VECTIS_VT) && defined(VECTIS_BLEND))
[earlydepthstencil]
#endif
#ifdef VECTIS_HAS_RTV
#ifdef VECTIS_VIS_RESOLVE
Output PS(float4 screen : SV_Position, out float depth : SV_Depth) {
    bool isFrontFace;
    uint2 hitID;
    Interpolants i = visibleSample(screen.xy, isFrontFace, hitID);
    depth = i.clip.z;
    if (hitID.x == 0u) { discard; return (Output)0; }
#else
Output PS(Interpolants i, bool isFrontFace : SV_IsFrontFace) {
#endif
    Output o = (Output)0;
#else
void PS(Interpolants i, bool isFrontFace : SV_IsFrontFace) {
#endif
    Material m = materials[i.mid];
    if (cullBackFace(m.flags, isFrontFace)) discard;
    // A single indexed draw may contain both solid and blended primitives.
#ifdef VECTIS_BLEND
    if ((m.flags & MAT_FLAG_ALPHA_BLEND) == 0u) discard;
#else
    if ((m.flags & MAT_FLAG_ALPHA_BLEND) != 0u) discard;
#endif
    float s0 = uv0Scale(m.uvSets);
    float3 base = m.baseColorFactor.rgb * i.tint.rgb;
    float alpha = m.baseColorFactor.a * i.tint.a;
    if (m.baseTex != 0xffffffff) {
        float2 baseUv = selectUv(m.uvSets, 0u, i.uv0, i.uv1);
        float4 s = sampleMaterial(m.baseTex, m.baseSmp, baseUv, true, ((m.uvSets >> 0u) & 3u) == 1u, s0);
        base *= s.rgb;
        alpha *= s.a;
    }
    // VT reuses the diagnostic depth prepass in ordinary color views. A
    // coplanar opaque surface could otherwise admit a masked hole via EQUAL.
    #if !defined(VECTIS_VIS_RESOLVE) && (!defined(VECTIS_DIAG_EARLY_Z) || defined(VECTIS_VT))
    if ((m.flags & MAT_FLAG_ALPHA_MASK) != 0u && alpha < m.emissiveAndCutoff.w) {
        discard;
    }
    #endif

    // Reconstruct world-space shading normal (OpenGL +Y tangent space, T.w handedness, double-sided flip).
    float3 geomN = i.normal * rsqrt(max(dot(i.normal, i.normal), 1e-16));
    float3 tOrth = i.tangent.xyz - geomN * dot(geomN, i.tangent.xyz);
    float tLen2 = dot(tOrth, tOrth);
    float3 T = tLen2 > 1e-12 ? tOrth * rsqrt(tLen2) : fallbackTangent(geomN);
    float3 B = cross(geomN, T) * (i.tangent.w < 0.0 ? -1.0 : 1.0);
    if (!isFrontFace && (m.flags & MAT_FLAG_DOUBLE_SIDED) != 0u) {
        geomN = -geomN;
        T = -T;
        B = -B;
    }
    float3 n = geomN;
    if (m.normalTex != 0xffffffff) {
        float2 normUv = selectUv(m.uvSets, 2u, i.uv0, i.uv1);
        float3 nTs = sampleMaterial(m.normalTex, m.normalSmp, normUv, true, ((m.uvSets >> 4u) & 3u) == 1u, s0).xyz * 2.0 - 1.0;
        nTs.xy *= m.pbrParams.z;
        float3 worldN = nTs.x * T + nTs.y * B + nTs.z * geomN;
        float wLen2 = dot(worldN, worldN);
        n = wLen2 > 1e-12 ? worldN * rsqrt(wLen2) : geomN;
    }

#if defined(VECTIS_DISPLAY) && defined(HDR)
    // Live views share one color attachment. Keep alpha-test holes and the
    // actual material normals, but skip lighting, exposure and AA for data.
    uint mode = viewportMode();
    if (mode != 0u) {
        float3 color = 0;
        if (mode == 1u) {
            uint seed = i.sid * 0x9e3779b1u;
            uint h = (seed << 7) | (seed >> 25);
            color = float3(uint3(h,h >> 8,h >> 16) & 255u) / 255.0;
        } else if (mode == 2u) {
            color = toSrgb(saturate(base));
        } else if (mode == 3u) {
            color = n * 0.5 + 0.5;
        } else if (mode == 4u) {
            float zn = lodConfig.z, zf = planes[5].w;
            float d = lodConfig.w == 1 ? zn / (i.clip.z * (1.0 - zn/zf) + zn/zf)
                                       : zf - i.clip.z * (zf - zn);
            color = max(1.0/255.0, 1.0 - log(1.0 + d) / log(1.0 + zf));
        } else if (mode == 5u) {
            color = 0.07 + 0.35 * toSrgb(saturate(base)) * (0.6 + 0.4 * n.y);
        } else if (mode == 10u) {
            uint id = i.mid + 1u;
            color = float3(uint3(id, id >> 8, id >> 16) & 255u) / 255.0;
        } else if (mode == 9u) {
            // Source texels per metre. Derive the area ratio on the visible
            // triangle before wrapping, independent of distance and VT residency.
            float2 uv = selectUv(m.uvSets, 0u, i.uv0, i.uv1);
            float2 dx = ddx_fine(uv), dy = ddy_fine(uv);
            float area = length(cross(ddx_fine(i.world), ddy_fine(i.world)));
            color = float3(0.42, 0.44, 0.47);
            if (m.baseTex != 0xffffffffu) {
                uint2 size;
#ifdef VECTIS_VT
                if (vtConfig.x != 0u) {
                    ByteAddressBuffer meta = ResourceDescriptorHeap[vtConfig.x];
                    size = meta.Load2(m.baseTex * 16u);
                } else
#endif
                {
                    Texture2D<float4> tex = ResourceDescriptorHeap[NonUniformResourceIndex(m.baseTex)];
                    tex.GetDimensions(size.x, size.y);
                }
                float texels = abs(dx.x * dy.y - dx.y * dy.x) * size.x * size.y;
                float density = sqrt(texels / max(area, 1e-20));
                color = texels == 0 || area == 0 ? float3(0.94, 0.19, 0.84) :
                        density < 32 ? float3(1.0, 0.21, 0.19) :
                        density < 64 ? float3(1.0, 0.67, 0.12) :
                        density < 256 ? float3(0.13, 0.87, 0.52) : float3(0.21, 0.61, 1.0);
            }
            color *= 0.68 + 0.32 * dot(toSrgb(saturate(base)), float3(0.299,0.587,0.114));
        } else if (mode == 7u) {
            uint h = i.sid;
            h = (h ^ (h >> 16)) * 0x7feb352du;
            h = (h ^ (h >> 15)) * 0x846ca68bu;
            h ^= h >> 16;
            color = (0.18 + 0.82 * float3(uint3(h,h >> 8,h >> 16) & 255u) / 255.0)
                    * (0.8 + 0.2 * dot(n, float3(0.48,0.8,-0.36)));
        } else if (mode == 8u) {
            // A mesh without an authored fallback is distinct from a near LOD.
            float3 tint = i.sid == 2u ? float3(183,195,204) :
                          i.sid == 0u ? float3(255,147,42) : float3(55,173,255);
            // 0..2 are authored near/far/single. Hierarchical cuts start at 3.
            if (i.sid >= 3u) {
                tint = i.sid == 3u ? float3(46,222,182) : i.sid == 4u ? float3(66,157,255) :
                       i.sid == 5u ? float3(181,116,255) : i.sid == 6u ? float3(255,200,63) :
                       i.sid == 7u ? float3(255,115,57) : float3(247,68,123);
            }
            float shade = 0.6 + 0.4 * dot(n, float3(0.48,0.8,-0.36));
            float value = dot(toSrgb(saturate(base)), float3(0.299,0.587,0.114));
            color = tint / 255.0 * shade * (0.6 + 0.4 * value);
        }
        o.hdr = float4(color, 1);
        return o;
    }
#endif

    // Geometric specular AA: zero effect on flat cards where ddx(n)==0 && ddy(n)==0.
    float3 dndu = ddx(n);
    float3 dndv = ddy(n);
#ifdef VECTIS_VIS_RESOLVE
    // Neighbouring samples may belong to completely unrelated surfaces.
    if (any(QuadReadAcrossX(hitID) != hitID)) dndu = 0;
    if (any(QuadReadAcrossY(hitID) != hitID)) dndv = 0;
#endif
    float specAaVar = min(0.5 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.18);

    float ao = 1.0;
    if (m.occTex != 0xffffffff) {
        float2 occUv = selectUv(m.uvSets, 3u, i.uv0, i.uv1);
        float occSample = sampleMaterial(m.occTex, m.occSmp, occUv, true, ((m.uvSets >> 6u) & 3u) == 1u, s0).r;
        ao = lerp(1.0, occSample, saturate(m.pbrParams.w));
    }

#if defined(VECTIS_DXR) && (defined(HDR) || defined(AMBIENT) || defined(AO))
    if (upRay.w > 0.0 && v04Flags.x == 0u) {
        ao *= rayOcclusion(i.world, geomN, i.clip.xy, upRay.w);
    }
#endif
#if defined(HDR) || defined(DIRECT) || defined(AMBIENT) || defined(REFLECTION) || defined(EMISSIVE) || defined(VECTIS_LOCAL_DIRECT_UAV) || defined(VECTIS_SHADOW_MASK_UAV)
    ShadeTerms terms;
    float3 hdrColor;
    if (v04Flags.x == 1u) {
        // PureTextureUnlit: pure linear baseColor, zero sun/shadow/fog/clouds/exposure/tonemap.
        terms.direct = 0.0;
        terms.ambient = 0.0;
        terms.reflection = 0.0;
        terms.emissive = base;
        terms.localDirect = 0.0;
        terms.shadowMask = float4(1.0, 1.0, 0.0, 1.0);
        hdrColor = base;
    } else {
        float metallic = m.pbrParams.x;
        float roughness = m.pbrParams.y;
        if (m.mrTex != 0xffffffff) {
            float2 mrUv = selectUv(m.uvSets, 1u, i.uv0, i.uv1);
            float4 mrSample = sampleMaterial(m.mrTex, m.mrSmp, mrUv, true, ((m.uvSets >> 2u) & 3u) == 1u, s0);
            roughness *= mrSample.g;
            metallic *= mrSample.b;
        }
        metallic = saturate(metallic);
        roughness = saturate(roughness);

        float3 emissive = m.emissiveAndCutoff.rgb;
        if (m.emissiveTex != 0xffffffff) {
            float2 emUv = selectUv(m.uvSets, 4u, i.uv0, i.uv1);
            emissive *= sampleMaterial(m.emissiveTex, m.emissiveSmp, emUv, true, ((m.uvSets >> 8u) & 3u) == 1u, s0).rgb;
        }

        float3 v = lodConfig.w == 1 ? normalize(-i.world) : -planes[4].xyz;
        terms = shade(base, metallic, roughness, ao, emissive, specAaVar, n, v, i.world, i.clip.xy);
        hdrColor = terms.direct + terms.ambient + terms.reflection + terms.emissive;
        if (eye.w > 0 && lodConfig.w == 1) {
            hdrColor = aerial(hdrColor, -v, length(i.world));
        }
        hdrColor = cloudySky(
            hdrColor,
            -v,
            lodConfig.w == 1 ? 0 : i.world + v * dot(i.world, -v),
            max(0., dot(i.world, -v)),
            i.clip.xy
        );
    }
#endif

#ifdef VECTIS_LOCAL_DIRECT_UAV
    if (v05Diag.x != 0xffffffff) {
        RWTexture2D<float4> localDirUav = ResourceDescriptorHeap[v05Diag.x];
        localDirUav[uint2(i.clip.xy)] = float4(terms.localDirect, 1.0);
    }
#endif
#ifdef VECTIS_SHADOW_MASK_UAV
    if (v05Diag.y != 0xffffffff) {
        RWTexture2D<float4> shadowMaskUav = ResourceDescriptorHeap[v05Diag.y];
        shadowMaskUav[uint2(i.clip.xy)] = terms.shadowMask;
    }
#endif

#ifdef HDR
#ifdef VECTIS_BLEND
    o.hdr = float4(hdrColor, saturate(alpha));
#else
    o.hdr = float4(hdrColor, 1.0);
#endif
#endif
#ifdef ID
    o.sid = i.sid;
#endif
#ifdef ALBEDO
    o.albedo = float4(base, 1.0);
#endif
#ifdef NORMALS
    o.normal = float4(n, 1.0);
#endif
#ifdef DIRECT
    o.direct = float4(terms.direct, 1.0);
#endif
#ifdef AMBIENT
    #ifdef AO_IN_AMBIENT
    o.ambient = float4(terms.ambient, ao);
    #else
    o.ambient = float4(terms.ambient, 1.0);
    #endif
#endif
#ifdef REFLECTION
    o.reflection = float4(terms.reflection, 1.0);
#endif
#ifdef EMISSIVE
    o.emissive = float4(terms.emissive, 1.0);
#endif
#ifdef AO
    o.ao = ao;
#endif
#ifdef VECTIS_HAS_RTV
    return o;
#endif
}
#endif

float4 SkyVS(uint i : SV_VertexID) : SV_Position {
    return float4(float2((i << 1) & 2, i & 2) * 2 - 1, 0, 1);
}
// Antialiased pavement and road paint in meters. This is a visual ground
// only. It contributes neither a fabricated entity ID nor an occluding depth.
float band(float d, float halfWidth, float pixel) {
    return 1. - smoothstep(halfWidth - pixel, halfWidth + pixel, abs(d));
}
float3 streetSurface(float2 xz, float2 avenue, float2 aa) {
    bool alongX = avenue.y < avenue.x;
    float crossRoad = min(avenue.x, avenue.y);
    float along = max(avenue.x, avenue.y);
    float pixel = max(aa.x, aa.y) * .56;
    float distanceFade = 1. - smoothstep(1., 6., pixel);
    float3 asphalt = float3(.062, .074, .084);
    float3 cement = float3(.268, .28, .274);
    float2 paver = abs(frac(xz / 2. + .5) - .5) * 2.;
    float joint = band(min(paver.x, paver.y), .018, pixel);
    cement *= 1. - joint * .22 * (1. - smoothstep(.14, .55, pixel));
    float curb = band(crossRoad - 6.34, .18, pixel);
    float3 surface = lerp(cement, asphalt, band(crossRoad, 6.1, pixel));
    surface += curb * .105 * distanceFade;
    float dash = abs(frac((alongX ? xz.x : xz.y) / 6. + .5) - .5) * 6.;
    float lane = band(crossRoad - 3., .075, pixel) * band(dash, 1.25, pixel);
    float edge = band(crossRoad - 5.75, .085, pixel);
    float outside = smoothstep(9. - pixel, 9. + pixel, along);
    float stripe = abs(frac(crossRoad + .5) - .5);
    float crossing = band(along - 7.65, 1., pixel) * band(stripe, .23, pixel) * band(crossRoad, 5.75, pixel);
    float paint = saturate(crossing + max(edge, lane) * outside);
    float fine = 1. - smoothstep(.13, .62, pixel);
    surface = lerp(surface, float3(.71, .70, .63), paint * fine);
    float center = band(crossRoad - .135, .055, pixel);
    return lerp(surface, float3(.92, .55, .13), center * outside * fine);
}
// Analytic / HDRI display background written in pre-exposure linear HDR.
// Alpha is 0.0 to distinguish background from covered entity pixels (alpha == 1.0).
float4 SkyPS(float4 p : SV_Position) : SV_Target0 {
    float2 ndc = float2(2, -2) * p.xy / counts.zw + float2(-1, 1);
    float3 offset = ndc.x * rightRay.xyz + ndc.y * upRay.xyz;
    float3 ray = normalize(planes[4].xyz + offset * lodConfig.w);
    if (v04Views.z != 0xffffffff && lighting.y == 0xffffffff) {
        if ((v05IblParams.w & V05_IBL_FLAG_SPLIT_SUM) != 0u && v05Ibl.w != 0xffffffff) {
            return float4(sampleEnvCube(ray, 0.0), 0.0);
        }
        return float4(sampleEnv(ray, 0.0), 0.0);
    }
    float3 pos = eye.xyz + offset * (1 - lodConfig.w);
    float3 sky = lerp(float3(.86, 1.04, 1.23), float3(.105, .35, .84), saturate(2.3 * ray.y));
    sky += float3(1, .78, .4) * pow(saturate(dot(ray, sun.xyz)), 128);
    float dist = pos.y / max(-ray.y, 1e-5);
    float2 xz = pos.xz + ray.xz * dist;
    float2 cell = abs(frac(xz / 16 + .5) - .5) * 16;
    float2 aa = max(fwidth(xz), 0.01);
    float grid = saturate(1. - min(cell.x / aa.x, cell.y / aa.y));
    float2 avenue = abs(frac(xz / 256 + .5) - .5) * 256;
    float road = 1. - smoothstep(4.2, 5.2, min(avenue.x, avenue.y));
    float3 ground = lerp(float3(.49, .5, .46) * (1 - .12 * grid), float3(.19, .215, .22), road);
    if (lighting.y != 0xffffffff) {
        sky = skyLookup(ray);
        sky += float3(14, 11, 7) * smoothstep(.999979, .999992, dot(ray, sun.xyz)) * smoothstep(-.015, 0., ray.y);
        ground = streetSurface(xz, avenue, aa);
        float light = smoothstep(.015, .32, sun.y);
        ground *= lerp(float3(.34, .26, .27), float3(1.09, 1.03, .94), light);
    }
#ifdef VECTIS_PACKED_SCENE
    // A neutral underlay makes the boundaries of exported geometry visible.
    ground = float3(.12, .15, .17);
#endif
    if (ray.y < 0 && pos.y >= 0) {
        float3 rel = ray * dist + offset * (1 - lodConfig.w);
        float visibility = sunlight(rel, float3(0, 1, 0), p.xy);
        visibility *= cloudShadow(rel);
        ground *= lerp(float3(.19, .25, .38), float3(1, 1, 1), visibility);
        sky = lighting.y != 0xffffffff ? aerial(ground, ray, dist) : lerp(ground, sky, 1. - exp(-dist * 0.0007));
    }
    sky = cloudySky(sky, ray, offset * (1 - lodConfig.w), ray.y < 0 && pos.y >= 0 ? dist : 50000., p.xy);
    return float4(sky, 0.0);
}

// Post-pass 1: pre-exposure linear HDR -> exposure -> Narkowicz ACES -> IEC sRGB.
// In PureTextureUnlit mode (v04Flags.x == 1), bypasses exposure and ACES completely.
float4 TonemapPS(float4 p : SV_Position) : SV_Target0 {
    Texture2D<float4> hdrTex = ResourceDescriptorHeap[v04Views.x];
    float4 hdr = hdrTex.Load(int3(int2(p.xy), 0));
    if (viewportMode() != 0u) return float4(hdr.rgb, 1.0);
    float3 outRgb;
    if (v04Flags.x == 1u) {
        outRgb = hdr.a <= 0.0
            ? float3(16.0 / 255.0, 24.0 / 255.0, 40.0 / 255.0)
            : toSrgb(saturate(hdr.rgb));
    } else if (eye.w == 0.0 && hdr.a <= 0.0) {
        outRgb = float3(16.0 / 255.0, 24.0 / 255.0, 40.0 / 255.0);
    } else {
        outRgb = tone(hdr.rgb);
    }
#ifdef FXAA_LUMA
    float luma = dot(outRgb, float3(0.299, 0.587, 0.114));
    return float4(outRgb, luma);
#else
    return float4(outRgb, 1.0);
#endif
}

// Post-pass 2 (opt-in --fxaa): FXAA 3.11 Quality (12-step PC preset) reading sRGB+luma.
float4 FxaaPS(float4 p : SV_Position) : SV_Target0 {
    Texture2D<float4> src = ResourceDescriptorHeap[v04Views.y];
    if (viewportMode() != 0u) return float4(src.Load(int3(int2(p.xy), 0)).rgb, 1.0);
    SamplerState smp = SamplerDescriptorHeap[v04Flags.y];
    float2 invRes = 1.0 / float2(counts.zw);
    float2 uv = p.xy * invRes;

    float4 rgbyM = src.SampleLevel(smp, uv, 0.0);
    float lumaM = rgbyM.a;
    float lumaS = src.SampleLevel(smp, uv + float2(0.0, invRes.y), 0.0).a;
    float lumaN = src.SampleLevel(smp, uv - float2(0.0, invRes.y), 0.0).a;
    float lumaE = src.SampleLevel(smp, uv + float2(invRes.x, 0.0), 0.0).a;
    float lumaW = src.SampleLevel(smp, uv - float2(invRes.x, 0.0), 0.0).a;

    float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
    float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
    float lumaRange = lumaMax - lumaMin;

    static const float EDGE_THRESHOLD_MIN = 0.0625;
    static const float EDGE_THRESHOLD_MAX = 0.125;
    static const float SUBPIXEL_QUALITY = 0.75;

    if (lumaRange < max(EDGE_THRESHOLD_MIN, lumaMax * EDGE_THRESHOLD_MAX)) {
        return float4(rgbyM.rgb, 1.0);
    }

    float lumaNW = src.SampleLevel(smp, uv + float2(-invRes.x, -invRes.y), 0.0).a;
    float lumaNE = src.SampleLevel(smp, uv + float2( invRes.x, -invRes.y), 0.0).a;
    float lumaSW = src.SampleLevel(smp, uv + float2(-invRes.x,  invRes.y), 0.0).a;
    float lumaSE = src.SampleLevel(smp, uv + float2( invRes.x,  invRes.y), 0.0).a;

    float lumaNS = lumaN + lumaS;
    float lumaWE = lumaW + lumaE;
    float subpixelAvg = (2.0 * (lumaNS + lumaWE) + (lumaNW + lumaNE + lumaSW + lumaSE)) / 12.0;
    float subpixelOffset1 = clamp(abs(subpixelAvg - lumaM) / lumaRange, 0.0, 1.0);
    float subpixelOffset2 = (-2.0 * subpixelOffset1 + 3.0) * subpixelOffset1 * subpixelOffset1;
    float subpixelOffset = subpixelOffset2 * subpixelOffset2 * SUBPIXEL_QUALITY;

    float edgeHorz =
        abs(-2.0 * lumaW + lumaNW + lumaSW) +
        abs(-2.0 * lumaM + lumaN + lumaS) * 2.0 +
        abs(-2.0 * lumaE + lumaNE + lumaSE);
    float edgeVert =
        abs(-2.0 * lumaN + lumaNW + lumaNE) +
        abs(-2.0 * lumaM + lumaW + lumaE) * 2.0 +
        abs(-2.0 * lumaS + lumaSW + lumaSE);
    bool isHorz = (edgeHorz >= edgeVert);

    float luma1 = isHorz ? lumaN : lumaW;
    float luma2 = isHorz ? lumaS : lumaE;
    float grad1 = abs(luma1 - lumaM);
    float grad2 = abs(luma2 - lumaM);
    bool is1Steeper = grad1 >= grad2;
    float gradScaled = 0.25 * max(grad1, grad2);

    float stepLen = isHorz ? invRes.y : invRes.x;
    float lumaLocalAvg;
    if (is1Steeper) {
        stepLen = -stepLen;
        lumaLocalAvg = 0.5 * (luma1 + lumaM);
    } else {
        lumaLocalAvg = 0.5 * (luma2 + lumaM);
    }

    float2 curUv = uv;
    if (isHorz) {
        curUv.y += stepLen * 0.5;
    } else {
        curUv.x += stepLen * 0.5;
    }

    float2 offset = isHorz ? float2(invRes.x, 0.0) : float2(0.0, invRes.y);
    float2 uv1 = curUv - offset;
    float2 uv2 = curUv + offset;
    float lumaEnd1 = src.SampleLevel(smp, uv1, 0.0).a - lumaLocalAvg;
    float lumaEnd2 = src.SampleLevel(smp, uv2, 0.0).a - lumaLocalAvg;
    bool reached1 = abs(lumaEnd1) >= gradScaled;
    bool reached2 = abs(lumaEnd2) >= gradScaled;
    bool reachedBoth = reached1 && reached2;

    static const float QUALITY[10] = { 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0 };
    [unroll] for (int it = 0; it < 10; ++it) {
        if (!reachedBoth) {
            float q = QUALITY[it];
            if (!reached1) {
                uv1 -= offset * q;
                lumaEnd1 = src.SampleLevel(smp, uv1, 0.0).a - lumaLocalAvg;
                reached1 = abs(lumaEnd1) >= gradScaled;
            }
            if (!reached2) {
                uv2 += offset * q;
                lumaEnd2 = src.SampleLevel(smp, uv2, 0.0).a - lumaLocalAvg;
                reached2 = abs(lumaEnd2) >= gradScaled;
            }
            reachedBoth = reached1 && reached2;
        }
    }

    float dist1 = isHorz ? (uv.x - uv1.x) : (uv.y - uv1.y);
    float dist2 = isHorz ? (uv2.x - uv.x) : (uv2.y - uv.y);
    bool isDir1 = dist1 < dist2;
    float distFinal = min(dist1, dist2);
    float edgeThickness = max(dist1 + dist2, 1e-6);
    float pixelOffset = -distFinal / edgeThickness + 0.5;

    bool isLumaCenterSmaller = lumaM < lumaLocalAvg;
    bool correctVariation = ((isDir1 ? lumaEnd1 : lumaEnd2) < 0.0) != isLumaCenterSmaller;
    float finalOffset = correctVariation ? pixelOffset : 0.0;
    finalOffset = max(finalOffset, subpixelOffset);

    float2 finalUv = uv;
    if (isHorz) {
        finalUv.y += finalOffset * stepLen;
    } else {
        finalUv.x += finalOffset * stepLen;
    }
    return float4(src.SampleLevel(smp, finalUv, 0.0).rgb, 1.0);
}

#if defined(VECTIS_WIRE)
struct WireVertex {
    float3 position;
    uint color;
};
StructuredBuffer<WireVertex> wireVertices : register(t9);
struct WireOut {
    float4 position : SV_Position;
    float4 color : COLOR0;
};
WireOut BoundsVS(uint id : SV_VertexID, uint iid : SV_InstanceID) {
    Instance inst = instances[activeSlots[iid]];
    // Four edges along each axis, two vertices per edge.
    uint axis = id / 8u;
    uint edge = (id >> 1) & 3u;
    float3 corner = float3(id & 1u, edge & 1u, edge >> 1) * 2.0 - 1.0;
    if (axis == 1u) corner = corner.yxz;
    if (axis == 2u) corner = corner.zyx;
    float4 p = float4(origins[inst.chunk].xyz + inst.center + corner * inst.extent, 1);
    WireOut o;
    o.position = float4(dot(rows[0], p), dot(rows[1], p), dot(rows[2], p), dot(rows[3], p));
    if (o.position.w > 0) o.position.z = min(o.position.w, o.position.z * 1.0005 + o.position.w * 2e-5);
    o.color = float4(0.12, 0.91, 0.82, 0.82);
    return o;
}
WireOut WireVS(uint id : SV_VertexID) {
    WireVertex v = wireVertices[id];
    float4 p = float4(v.position, 1);
    float4 clip = float4(dot(rows[0], p), dot(rows[1], p), dot(rows[2], p), dot(rows[3], p));
    // Scale-invariant Reversed-Z pull so flush collider edges never z-fight solid geometry.
    if (clip.w > 0.0) {
        clip.z = min(clip.w, clip.z * 1.0005 + clip.w * 2e-5);
    }
    WireOut o;
    o.position = clip;
    float4 rgba = float4(
        float(v.color & 255u) / 255.0,
        float((v.color >> 8u) & 255u) / 255.0,
        float((v.color >> 16u) & 255u) / 255.0,
        float((v.color >> 24u) & 255u) / 255.0
    );
    rgba.a *= asfloat(drawSlot);
    o.color = rgba;
    return o;
}
float4 WirePS(WireOut i) : SV_Target0 {
    return i.color;
}
#endif
