// Advected cumulus in a finite slab, all distances in metres. The weather
// constant holds coverage, a stable seed, and a camera-relative wind phase
// (XZ). Only RGB is composited. There is no screen-space or frame history.
static const float CloudBase = 1050.;
static const float CloudTop = 2450.;

float4 cloudRandom(uint4 bits) {
    bits ^= bits >> 16;
    bits *= 0x7feb352du;
    bits ^= bits >> 15;
    bits *= 0x846ca68bu;
    bits ^= bits >> 16;
    return float4(bits >> 8) * (1. / 16777216.);
}

// Precompute the two small octaves that are reused by every density, sun
// and shadow ray. Store the same 24-bit random values as the direct path,
// leaving all interpolation in FP32. The larger octaves stay procedural.
[numthreads(8,8,1)]
void CloudLattice(uint3 id:SV_DispatchThreadID) {
    uint cells = id.y < 1024 ? 32 : 16;
    uint row = id.y < 1024 ? id.y : id.y-1024;
    if(id.x>=cells || row>=cells*cells) return;
    uint3 a=uint3(id.x,row/cells,row%cells);
    uint3 b=(a+1)&(cells-1);
    uint4 ids = uint4(a.x,b.x,a.x,b.x)*73856093u
              + uint4(a.z,a.z,b.z,b.z)*19349663u + weather.y;
    RWTexture2D<float4> field=ResourceDescriptorHeap[cloudGrid.w];
    field[id.xy]=cloudRandom(ids+a.y*83492791u);
}

// Value noise on a lattice that tiles every 32768 m in both horizontal
// axes. Wrap both neighbours (including negative cells) to avoid tile seams.
float cloudNoise(float3 p, uint cells) {
    float3 q = p * (float(cells) / 32768.);
    uint3 a = asuint(int3(floor(q))) & (cells - 1);
    uint3 b = (a + 1) & (cells - 1);
    float3 t = frac(q);
    t = t*t*(3.-2.*t);
    float4 samples;
    if(cells<=32) {
        Texture2D<float4> field=ResourceDescriptorHeap[cloudGrid.z];
        uint row=(cells==32 ? 0 : 1024)+a.z;
        samples=lerp(field.Load(int3(a.x,row+a.y*cells,0)),
                     field.Load(int3(a.x,row+b.y*cells,0)),t.y);
    } else {
        uint4 ids = uint4(a.x,b.x,a.x,b.x)*73856093u
                  + uint4(a.z,a.z,b.z,b.z)*19349663u + weather.y;
        samples=lerp(cloudRandom(ids + a.y*83492791u),
                     cloudRandom(ids + b.y*83492791u), t.y);
    }
    float2 row = lerp(samples.xz, samples.yw, t.x);
    return lerp(row.x, row.y, t.z);
}

float3 cloudPoint(float3 relative) {
    return relative + float3(asfloat(weather.z), eye.y, asfloat(weather.w));
}

// A rounded upper envelope and a nearly flat condensation level. Coarse
// structure is shared by view rays, secondary light rays and ground shadows.
float cloudShape(float3 p) {
    float h = saturate((p.y-CloudBase)/(CloudTop-CloudBase));
    float envelope = smoothstep(0.,.12,h)*(1.-smoothstep(.3,1.,h));
    float large = cloudNoise(p,16);
    float billows = cloudNoise(p+float3(47.,197.,211.),32);
    float threshold = lerp(.84,.24,asfloat(weather.x));
    return .61*large+.39*billows - threshold - .72*(1.-envelope);
}

float cloudDensity(float3 p) {
    float shape = cloudShape(p);
    if(shape < -.19) return 0.;
    // Shear successive detail octaves to break up axis-aligned billows.
    // Integer multiples of X and Z preserve the periodic world boundary.
    float3 d = float3(p.x+p.z,p.y*1.33,p.z-p.x);
    float detail = .23*(cloudNoise(p,64)-.5)
                 + .14*(cloudNoise(d,128)-.5)
                 + .08*(cloudNoise(p,256)-.5)
                 + .045*(cloudNoise(d,512)-.5);
    return smoothstep(.012,.117,shape+detail) * saturate(6.*asfloat(weather.x));
}

// Three quadrature samples approximate the optical depth toward the sun.
// For shadows on the city the interval starts at the cloud base. Inside a
// cloud we integrate only the column above the current scattering sample.
float cloudSun(float3 p) {
    float h = max(CloudBase,p.y);
    float inv = rcp(max(.08,sun.y));
    float lengthToTop = max(0.,CloudTop-h)*inv;
    p += sun.xyz*((h-p.y)*inv);
    float3 stepRay = sun.xyz*(lengthToTop/3.);
    float rho = 0.;
    [unroll] for(uint i=0;i<3;i++) {
        rho += smoothstep(-.035,.21,cloudShape(p+stepRay*(.5+i)));
    }
    return exp(-rho*lengthToTop*.00155*saturate(6.*asfloat(weather.x)));
}

float cloudShadow(float3 relative) {
    if(weather.x==0 || eye.w<=0 || sun.y<=.0 || eye.y+relative.y>=CloudTop) return 1.;
    float transmittanceToSun = cloudSun(cloudPoint(relative));
    return lerp(1., .19+.81*transmittanceToSun, smoothstep(0.,.08,sun.y));
}

// A ray segment transforms incident linear RGB B into S + A*B. In addition
// to residual transmission, A includes light scattered from the air between
// each sample and the eye. Neither S nor A depends on the surface behind it.
float4 integrateCloud(float3 background, float3 ray, float3 offset, float maxDistance, bool split) {
    float3 origin = cloudPoint(offset);
    // Clip against both the layer and opaque foreground. This works while
    // looking up from below, flying through the layer, or looking down on it.
    float start = 0., end = min(38000., maxDistance);
    if(abs(ray.y) < 1.e-6) {
        if(origin.y<=CloudBase || origin.y>=CloudTop) return float4(background,1.);
    } else {
        float2 slab = (float2(CloudBase,CloudTop)-origin.y)/ray.y;
        start = max(start,min(slab.x,slab.y));
        end = min(end,max(slab.x,slab.y));
    }
    if(end<=start) return float4(background,1.);

    float day = smoothstep(-.12,.19,sun.y);
    float3 direct = lerp(float3(2.05,.51,.12),float3(1.24,1.19,1.11),
                         smoothstep(.01,.38,sun.y))*smoothstep(-.1,.08,sun.y);
    float mu = clamp(dot(ray,sun.xyz),-1.,1.);
    // Henyey-Greenstein lobe plus broad multiply-scattered light.
    float g = .63;
    float phase = .55+.45*(1.-g*g)*pow(1.+g*g-2.*g*mu,-1.5);
    uint samples = uint(clamp(ceil((end-start)/96.),16.,56.));
    float ds = (end-start)/float(samples);
    float3 scattering = 0.;
    float airWeight = 0.;
    float transmission = 1.;
    [loop] for(uint i=0;i<samples;i++) {
        float distance = start+(.5+i)*ds;
        float3 p = origin+ray*distance;
        float rho = cloudDensity(p);
        if(rho<=.0001) continue;
        float h = saturate((p.y-CloudBase)/(CloudTop-CloudBase));
        float3 ambient = lerp(float3(.08,.115,.18),float3(.51,.63,.78),h)*(.12+.88*day);
        float edge = .38+.62*exp(-cloudDensity(p+sun.xyz*103.)*1.96);
        float3 irradiance = ambient+direct*(phase*cloudSun(p)*edge+.072);
        // Finite air between the camera and clouds softens the horizon.
        float air = 1.-exp(-distance*.000028);
        irradiance = lerp(irradiance,background,air);
        float opacity = 1.-exp(-rho*ds*.0065*(1.-smoothstep(18000.,38000.,distance)));
        if(split) airWeight += transmission*opacity*air;
        scattering += transmission*opacity*irradiance;
        transmission *= 1.-opacity;
        if(transmission < .003) break;
    }
    return float4(scattering+transmission*background,transmission+airWeight);
}

// Cache the complete downward column once per native perspective pixel.
// No scene depth, material information, or previous frame enters the grid.
[numthreads(8,8,1)]
void CloudIntegrate(uint3 id:SV_DispatchThreadID) {
    if(any(id.xy>=counts.zw) || weather.x==0 || eye.y<=CloudBase || lodConfig.w!=1) return;
    float2 pixel=id.xy+.5;
    float2 ndc=float2(2,-2)*pixel/counts.zw+float2(-1,1);
    float3 ray=normalize(planes[4].xyz+ndc.x*rightRay.xyz+ndc.y*upRay.xyz);
    RWTexture2D<float4> field=ResourceDescriptorHeap[cloudGrid.y];
    float4 transfer=float4(0.,0.,0.,1.);
    if(ray.y<0.) transfer=integrateCloud(0.,ray,0.,38000.,true);
    field[id.xy]=transfer;
}

float3 cloudySky(float3 background, float3 ray, float3 offset, float maxDistance, float2 pixel) {
    if(weather.x==0 || eye.w<=0) return background;
    // Only share fully traversed columns. A foreground surface within the
    // layer must clip the integration to its own distance.
    if(lodConfig.w==1 && eye.y>CloudBase && ray.y<-.0001 &&
       eye.y-CloudBase <= -ray.y*maxDistance) {
        Texture2D<float4> field=ResourceDescriptorHeap[cloudGrid.x];
        float4 transfer=field.Load(int3(int2(pixel),0));
        return transfer.rgb+transfer.a*background;
    }
    return integrateCloud(background,ray,offset,maxDistance,false).rgb;
}
