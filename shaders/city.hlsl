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
struct Vertex { float3 position, normal; float2 uv; uint primitive; };
struct Material { float4 factor; float metallic, roughness; uint tex, smp; };
struct Command {
    uint slot, lod;
    uint count, instances, first;
    int base;
    uint start;
};

cbuffer View : register(b0) {
    float4 rows[4], planes[6], lodConfig, sun;
    uint4 counts; // active, command capacity, width, height
    float4 eye, rightRay, upRay;
    uint4 lighting; // shadow atlas SRV, sky SRV, sky UAV, shadow tile size
    float4 lightEast, lightNorth, cascades[4];
    uint4 cloudGrid; // transfer SRV / UAV, lattice SRV / UAV
    float4 oldRows[4], eyeShift; // current eye in the previous frame, history usable
    uint4 hiz; // occluder depth SRV and pyramid level count
    uint4 weather;
};
cbuffer Root : register(b1) {uint drawSlot, drawLod;};
StructuredBuffer<Instance> instances : register(t0);
StructuredBuffer<uint> activeSlots : register(t1);
StructuredBuffer<float4> origins : register(t2);
StructuredBuffer<Vertex> vertices : register(t3);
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
#endif

[numthreads(1,1,1)]
void Reset() {
    stats.Store4(0, uint4(0,0,0,0));
    stats.Store(16,0);
    #if defined(VECTIS_MESH)
    meshStats.Store4(0,0);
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
    farLevel = farLevel || (inst.hasFar != 0 && pageTable[inst.nearMesh.reserved*2+1] == 0);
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
            depth=min(depth,source.Load(int3(pos,0)));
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

bool occluded(uint slot,bool old) {
    Instance inst=instances[slot];
    float3 center=origins[inst.chunk].xyz+inst.center;
    if(old)center+=eyeShift.xyz;
    float2 lo=1,hi=-1;
    float closest=0;
    [unroll] for(uint i=0;i<8;++i) {
        float3 signCorner=float3(i&1,(i>>1)&1,(i>>2)&1)*2-1;
        float4 pt=float4(center+inst.extent*signCorner,1);
        float4 clip;
        [unroll] for(uint j=0;j<4;++j) clip[j]=dot(old ? oldRows[j] : rows[j],pt);
        if(clip.w<=0 || clip.z<=0 || clip.z>=clip.w || any(abs(clip.xy)>=clip.w))
            return false; // includes near-plane crossings and viewport edges
        float3 ndc=clip.xyz/clip.w;
        lo=min(lo,ndc.xy);
        hi=max(hi,ndc.xy);
        closest=max(closest,ndc.z);
    }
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

// Sunlight in camera-relative light space. Cascade origins are snapped on the CPU
// before conversion to float. Depth grows toward the sun, as for the view camera.
float2 lightPoint(float3 p) {return float2(dot(p,lightEast.xyz),dot(p,lightNorth.xyz));}
float lightDepth(float3 p) {return .5+dot(p,sun.xyz)/32768.;}
float2 lightClip(float3 p,uint level) {
    float4 c=cascades[level];
    return (lightPoint(p)-c.xy)*c.z;
}
float2 tileOrigin(uint level) {return float2(level&1,level>>1);}

[numthreads(64,1,1)]
void SunCull(uint3 id:SV_DispatchThreadID) {
    if(id.x>=counts.x)return;
    uint slot=activeSlots[id.x];
    Instance inst=instances[slot];
    float3 p=inst.center+origins[inst.chunk].xyz;
    float2 center=lightPoint(p);
    float2 size=float2(dot(inst.extent,abs(lightEast.xyz)),dot(inst.extent,abs(lightNorth.xyz)));
    [unroll] for(uint level=0;level<4;++level) {
        float4 c=cascades[level];
        if(any((abs(center-c.xy)-size)*c.z>1.00001))continue;
        uint i;
        stats.InterlockedAdd(0,1,i);
        // At most four commands per resident slot, one per atlas tile.
        bool useFar=inst.hasFar!=0 && max(size.x,size.y)<3*c.w;
        DrawRange draw=inst.nearMesh;
        if(useFar)draw=inst.farMesh;
        Command outCmd={slot,(level<<1)|(uint)useFar,draw.count,1,draw.first,draw.base,0};
        commands[i]=outCmd;
    }
}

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

struct SunVertex {
    float4 clip:SV_Position;
    float4 edges:SV_ClipDistance0;
};
SunVertex SunVS(uint id:SV_VertexID) {
    Instance inst=instances[drawSlot];
    uint level=drawLod>>1;
    uint first=(drawLod&1)?inst.farMesh.base:inst.nearMesh.base;
    float3 p=origins[inst.chunk].xyz+(inst.position+quatRotate(inst.rotation,vertices[first+id].position*inst.scale));
    float2 xy=lightClip(p,level);
    SunVertex o;
    o.edges=float4(1+xy,1-xy);
    o.clip=float4(0.5*xy+(tileOrigin(level)-0.5)*float2(1,-1),lightDepth(p),1);
    return o;
}

float visibilityPCF(float3 p,float3 n,uint level) {
    float stepSize=cascades[level].w;
    float facing=saturate(dot(n,sun.xyz));
    float3 receiver=p+n*((1.25-facing)*stepSize);
    float2 xy=lightClip(receiver,level);
    float2 px=(tileOrigin(level)+xy*float2(.5,-.5)+.5)*lighting.w-.5;
    float compare=lightDepth(receiver)+stepSize*(.45+1.5*(1.-facing))/32768.;
    Texture2D<float> atlas=ResourceDescriptorHeap[lighting.x];
    // Separable tent footprint. Keep the kernel inside the chosen tile.
    int2 center=int2(floor(px+.5));
    float2 f=px-center;
    float value=0;
    [unroll] for(int y=-1;y<=1;y++) [unroll] for(int x=-1;x<=1;x++){
        float2 weight=1.5-abs(float2(x,y)-f);
        float closest=atlas.Load(int3(center+int2(x,y),0));
        value+=weight.x*weight.y*(compare>=closest);
    }
    return value/((2.5-abs(f.x))*(2.5-abs(f.y)));
}

float sunlight(float3 p,float3 n) {
    if(lighting.x==0xffffffff)return 1;
    float2 uv=lightPoint(p);
    [unroll] for(uint level=0;level<4;level++) {
        float2 a=abs(uv-cascades[level].xy)*cascades[level].z;
        float m=max(a.x,a.y);
        if(m<.985) {
            float visibility=visibilityPCF(p,n,level);
            if(m>.87) {
                float next=1;
                if(level<3) next=visibilityPCF(p,n,level+1);
                visibility=lerp(visibility,next,smoothstep(.87,.985,m));
            }
            return visibility;
        }
    }
    return 1;
}

struct Interpolants {
    float4 clip : SV_Position;
    float3 world : WORLD;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0;
    nointerpolation uint mid : MATERIAL;
    nointerpolation uint sid : ENTITY;
    nointerpolation float3 tint : COLOR;
};

Interpolants transformVertex(Instance inst, Vertex v) {
    float3 rel=origins[inst.chunk].xyz+(inst.position+quatRotate(inst.rotation,v.position*inst.scale));
    float4 p=float4(rel,1);
    Interpolants o;
    o.clip=float4(dot(rows[0],p),dot(rows[1],p),dot(rows[2],p),dot(rows[3],p));
    o.world=rel;
    o.normal=normalize(quatRotate(inst.rotation,v.normal/inst.scale));
    o.uv=v.uv;
    o.mid=bindings[inst.materialOffset+v.primitive];
    o.sid=inst.shortId;
    o.tint=inst.tint;
    return o;
}

Interpolants VS(uint id : SV_VertexID) {
    Instance inst=instances[drawSlot];
    // SV_VertexID is the index value. The IA base vertex shifts bound vertex
    // streams only, so account for the base explicitly in manual vertex fetch.
    uint baseVertex=drawLod==0 ? inst.nearMesh.base : inst.farMesh.base;
    return transformVertex(inst,vertices[baseVertex+id]);
}

#if defined(VECTIS_MESH)
#include "mesh.hlsli"
#endif

// Count rasterized fragments before depth. This pass binds no DSV or color target.
void CountPS(Interpolants i) {
    uint2 p=uint2(i.clip.xy);
    fragments.InterlockedAdd(4*(p.y*counts.z+p.x),1);
}

static const float PI=3.14159265;
// Single scattering in two exponential layers. Distances here are kilometres.
// A low-resolution sky-view LUT is computed once per frame in linear HDR.
static const float Planet=6360.;
static const float Top=6460.;
static const float3 BetaR=float3(.005802,.013558,.033100);
static const float BetaM=.0042;
float throughShell(float3 p,float3 d) {
    float k=dot(p,d);
    return sqrt(max(0.,k*k+(Top*Top-dot(p,p))))-k;
}
float2 density(float3 p) {
    float altitude=max(length(p)-Planet,0.);
    return exp(-altitude/float2(8.,1.2));
}
float3 transmittance(float2 optical) {
    return exp(-BetaR*optical.x-BetaM*1.1*optical.y);
}
float3 integrateSky(float3 ray,float3 dir) {
    float3 origin=float3(0,Planet+clamp(eye.y*.001,.002,32.),0);
    float limit=throughShell(origin,ray);
    float2 viewOD=0;
    float3 air=0;
    float3 mist=0;
    float t=0;
    [loop] for(uint i=1;i<=16;i++){
        float end=limit*(i*i/256.);
        float3 p=origin+ray*(.5*(t+end));
        float2 segment=density(p)*(end-t);
        float k=dot(p,dir);
        bool occluded=k<0 && k*k>dot(p,p)-Planet*Planet;
        if(!occluded) {
            float dist=throughShell(p,dir);
            float2 sunOD=0;
            float u=0;
            [loop] for(uint j=1;j<=8;j++){
                float next=dist*(j*j/64.);
                sunOD+=density(p+dir*(.5*(next+u)))*(next-u);
                u=next;
            }
            float3 light=transmittance(viewOD+.5*segment+sunOD);
            air+=light*segment.x;
            mist+=light*segment.y;
        }
        viewOD+=segment;
        t=end;
    }
    float cosA=clamp(dot(ray,dir),-1.,1.);
    float phaseR=3.*(1.+cosA*cosA)/(16.*PI);
    float g=.76;
    float phaseM=(1.-g*g)/(4.*PI*pow(max(.01,1.+g*g-2.*g*cosA),1.5));
    return 22.*(BetaR*air*phaseR+BetaM*mist*phaseM);
}

[numthreads(8,8,1)]
void Atmosphere(uint3 i:SV_DispatchThreadID) {
    RWTexture2D<float4> radiance=ResourceDescriptorHeap[lighting.z];
    uint w,h;
    radiance.GetDimensions(w,h);
    if(i.x>=w||i.y>=h)return;
    float2 uv=float2(i.xy)/float2(w-1,h-1);
    float y=uv.y*uv.y;
    float az=uv.x*PI;
    float3 ray=float3(cos(az)*sqrt(1-y*y),y,sin(az)*sqrt(1-y*y));
    float3 direction=float3(length(sun.xz),sun.y,0);
    radiance[i.xy]=float4(integrateSky(ray,direction),1);
}

float3 skyLookup(float3 ray) {
    Texture2D<float4> skyTable=ResourceDescriptorHeap[lighting.y];
    uint w,h;
    skyTable.GetDimensions(w,h);
    float cosA=dot(ray.xz,sun.xz)/max(1e-6,length(ray.xz)*length(sun.xz));
    float2 pos=float2(acos(clamp(cosA,-1.,1.))/PI,sqrt(saturate(ray.y)))*float2(w-1,h-1);
    int2 i=min(int2(pos),int2(w-2,h-2));
    float2 t=pos-i;
    return lerp(lerp(skyTable.Load(int3(i,0)).rgb,skyTable.Load(int3(i+int2(1,0),0)).rgb,t.x),
        lerp(skyTable.Load(int3(i+int2(0,1),0)).rgb,skyTable.Load(int3(i+1,0)).rgb,t.x),t.y);
}

#include "weather.hlsli"

float3 aerial(float3 surface,float3 ray,float distance) {
    if(lighting.y==0xffffffff)
        return lerp(surface,float3(.86,1.04,1.23),1.-exp(-distance*.0007));
    // The sky table integrates to space. A finite, downward-looking segment
    // does not receive the whole horizon's forward-scattered solar radiance.
    // Approximate the urban aerosol column using density at mid-segment height.
    float d=max(distance,0.);
    float column=d*exp(-max(0.,eye.y+ray.y*.5*d)/1200.);
    float3 horizon=skyLookup(ray);
    float luminance=dot(horizon,float3(.2126,.7152,.0722));
    float3 scattered=horizon/(1.+luminance*1.15);
    float3 haze=lerp(scattered,horizon,smoothstep(2000.,12000.,d));
    float3 atten=exp(-column*float3(.000185,.000206,.000245));
    return lerp(haze,surface,atten);
}

float3 toSrgb(float3 c) {
    c=saturate(c);
    return select(c<=0.0031308,12.92*c,1.055*pow(c,1./2.4)-0.055);
}
float3 tone(float3 c) {
    c=max(c*sun.w,0.);
    return toSrgb((c*(2.51*c+0.03))/(c*(2.43*c+0.59)+0.14));
}
#ifdef VECTIS_DXR
#include "raytracing.hlsli"
#endif

float3 shade(float3 base, float metallic,float roughness, float3 n,float3 v,float3 p) {
    float3 l=sun.xyz;
    float3 h=(l+v)*rsqrt(max(dot(l+v,l+v),1e-8));
    float nl=saturate(dot(n,l)),nv=max(saturate(dot(n,v)),0.001);
    float nh=saturate(dot(n,h)),vh=saturate(dot(v,h));
    float a=max(roughness*roughness,0.0025),a2=a*a;
    float denom=nh*nh*(a2-1)+1;
    float D=a2/(PI*max(denom*denom,1e-11));
    float G=0.5/max(nl*sqrt(nv*nv*(1-a2)+a2)+nv*sqrt(nl*nl*(1-a2)+a2),0.0001);
    float3 f0=lerp(float3(0.04,0.04,0.04),base,metallic);
    float3 F=f0+(1-f0)*pow(1-vh,5);
    float3 diffuse=base*(1-metallic)*(1-F)/PI;
    float3 ambient=lerp(float3(.15,.135,.12),float3(.38,.48,.64),saturate(.5+.5*n.y));
#ifdef VECTIS_DXR
    float visibility=nl>0.?raySun(p,n):1.;
#else
    float visibility=nl>0.?sunlight(p,n):1.;
#endif
    visibility*=cloudShadow(p);
    float3 daylight=float3(3.75,3.4,3.05);
    if(lighting.y!=0xffffffff) {
        float t=smoothstep(.03,.77,l.y);
        daylight=lerp(float3(4.2,1.27,.55),float3(4.1,3.66,3.25),t)*smoothstep(-.01,.12,l.y);
        ambient*=float3(.72,.83,.96)*(.12+.88*smoothstep(-.04,.33,l.y));
    }
#ifdef VECTIS_DXR
    float3 reflected=ambient*f0*.45;
    float strength=1.-smoothstep(.12,.9,roughness);
    if(strength>0. && dot(n,v)>0.) {
        float3 fresnel=f0+(max(1.-roughness,f0)-f0)*pow(1.-nv,5);
        reflected=lerp(reflected,rayReflection(p,n,v,roughness,daylight)*fresnel,strength);
    }
    return (diffuse+F*D*G)*nl*visibility*daylight+ambient*base*(1.-metallic)+reflected;
#else
    return (diffuse+F*D*G)*nl*visibility*daylight+ambient*(base*(1-metallic)+f0*.45);
#endif
}

#if defined(RGB) || defined(ID) || defined(ALBEDO) || defined(NORMALS)
struct Output {
#ifdef RGB
    float4 rgb : RGB;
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
};
Output PS(Interpolants i) {
    Output o;
    Material m=materials[i.mid];
    float3 base=m.factor.rgb*i.tint;
    if(m.tex!=0xffffffff) {
        Texture2D<float4> image=ResourceDescriptorHeap[NonUniformResourceIndex(m.tex)];
        SamplerState smp=SamplerDescriptorHeap[NonUniformResourceIndex(m.smp)];
        base*=image.Sample(smp,i.uv).rgb;
    }
    float3 n=normalize(i.normal);
#ifdef RGB
    float3 v=lodConfig.w==1 ? normalize(-i.world) : -planes[4].xyz;
    float3 color=shade(base,m.metallic,m.roughness,n,v,i.world);
    if(eye.w>0 && lodConfig.w==1) {
        color=aerial(color,-v,length(i.world));
    }
    color=cloudySky(color,-v,lodConfig.w==1 ? 0 : i.world+v*dot(i.world,-v),max(0.,dot(i.world,-v)),i.clip.xy);
    o.rgb=float4(tone(color),1);
#endif
#ifdef ID
    o.sid=i.sid;
#endif
#ifdef ALBEDO
    o.albedo=float4(base,1);
#endif
#ifdef NORMALS
    o.normal=float4(n,1);
#endif
    return o;
}
#endif

float4 SkyVS(uint i:SV_VertexID):SV_Position {
    return float4(float2((i<<1)&2,i&2)*2-1,0,1);
}
// Antialiased pavement and road paint in meters. This is a visual ground
// only. It contributes neither a fabricated entity ID nor an occluding depth.
float band(float d,float halfWidth,float pixel) {
    return 1.-smoothstep(halfWidth-pixel,halfWidth+pixel,abs(d));
}
float3 streetSurface(float2 xz,float2 avenue,float2 aa) {
    bool alongX=avenue.y<avenue.x;
    float crossRoad=min(avenue.x,avenue.y);
    float along=max(avenue.x,avenue.y);
    float pixel=max(aa.x,aa.y)*.56;
    float distanceFade=1.-smoothstep(1.,6.,pixel);
    float3 asphalt=float3(.062,.074,.084);
    float3 cement=float3(.268,.28,.274);
    float2 paver=abs(frac(xz/2.+.5)-.5)*2.;
    float joint=band(min(paver.x,paver.y),.018,pixel);
    cement*=1.-joint*.22*(1.-smoothstep(.14,.55,pixel));
    float curb=band(crossRoad-6.34,.18,pixel);
    float3 surface=lerp(cement,asphalt,band(crossRoad,6.1,pixel));
    surface+=curb*.105*distanceFade;
    float dash=abs(frac((alongX?xz.x:xz.y)/6.+.5)-.5)*6.;
    float lane=band(crossRoad-3.,.075,pixel)*band(dash,1.25,pixel);
    float edge=band(crossRoad-5.75,.085,pixel);
    float outside=smoothstep(9.-pixel,9.+pixel,along);
    float stripe=abs(frac(crossRoad+.5)-.5);
    float crossing=band(along-7.65,1.,pixel)*band(stripe,.23,pixel)*band(crossRoad,5.75,pixel);
    float paint=saturate(crossing+max(edge,lane)*outside);
    float fine=1.-smoothstep(.13,.62,pixel);
    surface=lerp(surface,float3(.71,.70,.63),paint*fine);
    float center=band(crossRoad-.135,.055,pixel);
    return lerp(surface,float3(.92,.55,.13),center*outside*fine);
}
// Analytic display background, deliberately excluded from depth and object attachments.
float4 SkyPS(float4 p:SV_Position):SV_Target0 {
    float2 ndc=float2(2,-2)*p.xy/counts.zw+float2(-1,1);
    float3 offset=ndc.x*rightRay.xyz+ndc.y*upRay.xyz;
    float3 ray=normalize(planes[4].xyz+offset*lodConfig.w);
    float3 pos=eye.xyz+offset*(1-lodConfig.w);
    float3 sky=lerp(float3(.86,1.04,1.23),float3(.105,.35,.84),saturate(2.3*ray.y));
    sky+=float3(1,.78,.4)*pow(saturate(dot(ray,sun.xyz)),128);
    float dist=pos.y/max(-ray.y,1e-5);
    float2 xz=pos.xz+ray.xz*dist;
    float2 cell=abs(frac(xz/16+.5)-.5)*16;
    float2 aa=max(fwidth(xz),0.01);
    float grid=saturate(1.-min(cell.x/aa.x,cell.y/aa.y));
    float2 avenue=abs(frac(xz/256+.5)-.5)*256;
    float road=1.-smoothstep(4.2,5.2,min(avenue.x,avenue.y));
    float3 ground=lerp(float3(.49,.5,.46)*(1-.12*grid),float3(.19,.215,.22),road);
    if(lighting.y!=0xffffffff) {
        sky=skyLookup(ray);
        sky+=float3(14,11,7)*smoothstep(.999979,.999992,dot(ray,sun.xyz))*smoothstep(-.015,0.,ray.y);
        ground=streetSurface(xz,avenue,aa);
        float light=smoothstep(.015,.32,sun.y);
        ground*=lerp(float3(.34,.26,.27),float3(1.09,1.03,.94),light);
    }
    if(ray.y<0 && pos.y>=0) {
        float3 rel=ray*dist+offset*(1-lodConfig.w);
        float visibility=sunlight(rel,float3(0,1,0));
        visibility*=cloudShadow(rel);
        ground*=lerp(float3(.19,.25,.38),float3(1,1,1),visibility);
        sky=lighting.y!=0xffffffff?aerial(ground,ray,dist):lerp(ground,sky,1.-exp(-dist*0.0007));
    }
    sky=cloudySky(sky,ray,offset*(1-lodConfig.w),ray.y<0 && pos.y>=0 ? dist : 50000.,p.xy);
    return float4(tone(sky),1);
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
