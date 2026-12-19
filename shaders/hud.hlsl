// egui uses premultiplied sRGBA. The swapchain already contains display-referred RGB.
struct UI { float2 pos; float2 uv; uint rgba; };
StructuredBuffer<UI> stream : register(t0);
StructuredBuffer<uint> font : register(t1);
cbuffer Dimensions : register(b1) { uint width, height; };
struct UIOut { float4 p:SV_Position; float2 uv:TEXCOORD0; float4 color:COLOR; };
float4 unpackColor(uint v){return float4(v&255,(v>>8)&255,(v>>16)&255,v>>24)/255.;}
UIOut OverlayVS(uint id:SV_VertexID){
    UI v=stream[id];
    UIOut o={float4(v.pos,0,1),v.uv,unpackColor(v.rgba)};
    return o;
}
float4 fetch(int2 p){
    p=clamp(p,0,int2(width,height)-1);
    return unpackColor(font[uint(p.y)*width+uint(p.x)]);
}
float4 OverlayPS(UIOut i):SV_Target0{
    float2 p=i.uv*float2(width,height)-0.5;
    int2 b=int2(floor(p)); float2 t=frac(p);
    return i.color*lerp(lerp(fetch(b),fetch(b+int2(1,0)),t.x),
                        lerp(fetch(b+int2(0,1)),fetch(b+1),t.x),t.y);
}
