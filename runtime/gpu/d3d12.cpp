// The title's Direct3D 8 calls drawn with Direct3D 12
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>

#include <imgui.h>
#include <backends/imgui_impl_dx12.h>
#include <backends/imgui_impl_win32.h>

#include "app/app.h"
#include "core/diag.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/backend_common.h"
#include "gpu/leiasr.h"
#include "gpu/xr.h"
#include "gpu/movies.h"
#include "gpu/textimage.h"
#include "gpu/capture.h"
#include "gpu/render_hooks.h"
#include "gpu/shader_builds.h"
#include "gpu/shaders.h"
#include "gpu/stereo.h"
#include "gpu/texture.h"
#include "gpu/texturedumper.h"
#include "gpu/vertex.h"
#include "kernel/kernel.h"

using Microsoft::WRL::ComPtr;

namespace gpu {

namespace {

constexpr int kFrames = 3;
constexpr uint64_t kStaleFrames = 8;  // frames a target may go unused and still be read back
constexpr uint64_t kUploadSize = 64ull << 20;
// a draw starting with less than this left in the frame's ring waits for the GPU and starts the ring over
constexpr uint64_t kUploadReserve = 8ull << 20;
constexpr uint32_t kSrvCount = 3 * 32768;
constexpr uint32_t kSamplerCount = 2048;
constexpr uint32_t kRtvCount = 1024;
constexpr uint32_t kDsvCount = 256;
constexpr uint32_t kQueries = 8192;  // occlusion queries in flight, several frames of counted draws
constexpr uint32_t kNoQuery = ~0u;
// s.vsc holds the 192 vertex shader constants in hardware order: D3D register + 96 (backend_common.cpp keeps its own)
constexpr int kVsConstantBias = 96;
// D3D12Backend::post_: the upscaled frame and its FXAA input, each eye's finished view, both side by side for a weaver
enum { kPostFrame, kPostFxaa, kPostEye, kPostPair = kPostEye + 2, kPosts };
constexpr uint32_t kNearView = kRtvCount + kFrames + kPosts;  // NearProbe::target's view
constexpr uint32_t kRtvHeapSize = kNearView + 1;
constexpr uint32_t kOutRtv = kRtvHeapSize;  // past all of ours: HDR OUTPUT's frame and panel targets

// D3D12's own copy of the shared kBlitHlsl (pass_hlsl.h): adds FXAA (opts2) for the eye / weaver post passes
const char* kBlitHlsl12 = R"(
#ifdef COLOUR
cbuffer B : register(b1) { float4 uvrect; float4 opts; float4 opts2; float4 mix[3]; };
#else
cbuffer B : register(b1) { float4 uvrect; float4 opts; float4 opts2; };
#endif
Texture2D img : register(t0);
Texture2D lut : register(t1);
SamplerState ls : register(s0);
SamplerState ps : register(s1);
float luma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }
float3 tap(float2 uv) { return img.SampleLevel(ls, uv, 0).rgb; }
// FXAA (opts2.x), after Timothy Lottes' fast approximate anti-aliasing: where the local luma contrast is high, blend
// along the edge's direction, found from the diagonal neighbours; t is the source's texel size (opts2.yz)
float3 fxaa(float2 uv, float2 t) {
    float3 m = tap(uv);
    float lm = luma(m);
    float lnw = luma(tap(uv + float2(-t.x, -t.y))), lne = luma(tap(uv + float2(t.x, -t.y)));
    float lsw = luma(tap(uv + float2(-t.x, t.y))), lse = luma(tap(uv + float2(t.x, t.y)));
    float lo = min(lm, min(min(lnw, lne), min(lsw, lse))), hi = max(lm, max(max(lnw, lne), max(lsw, lse)));
    if (hi - lo < max(0.0312, hi * 0.125)) return m;
    float2 d = float2(-((lnw + lne) - (lsw + lse)), (lnw + lsw) - (lne + lse));
    float reduce = max((lnw + lne + lsw + lse) * (0.25 * 0.125), 1.0 / 128.0);
    d = clamp(d / (min(abs(d.x), abs(d.y)) + reduce), -8.0, 8.0) * t;
    float3 a = 0.5 * (tap(uv + d * (1.0 / 3.0 - 0.5)) + tap(uv + d * (2.0 / 3.0 - 0.5)));
    float3 b = a * 0.5 + 0.25 * (tap(uv - d * 0.5) + tap(uv + d * 0.5));
    float lb = luma(b);
    return lb < lo || lb > hi ? a : b;
}
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = uvrect.xy + t * uvrect.zw;
    return o;
}
float4 psmain(O i) : SV_Target {
    float4 c = 0;
    int n = max((int)opts.z, 1);
    float2 px = fwidth(i.uv);
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            float2 uv = i.uv + px * ((float2(x, y) + 0.5) / n - 0.5);
            c += opts2.x > 0 ? float4(fxaa(uv, opts2.yz), img.SampleLevel(ls, uv, 0).a) : img.SampleLevel(ls, uv, 0);
        }
    c /= n * n;
    c.rgb *= opts.w;
    if (opts.x > 0) c.rgb = float3(lut.Sample(ps, float2(c.r, 0.5)).r, lut.Sample(ps, float2(c.g, 0.5)).g, lut.Sample(ps, float2(c.b, 0.5)).b);
#ifdef COLOUR
    // a colour matrix on linear colour, FrameColour's rows (as the shared kBlitHlsl does)
    float3x3 m = float3x3(mix[0].xyz, mix[1].xyz, mix[2].xyz);
    c.rgb = pow(saturate(mul(m, pow(saturate(c.rgb), 2.2))), 1 / 2.2);
#endif
    return float4(c.rgb, opts.y > 0 ? c.a : 1);
}
)";
// kBlitHlsl12 with BlitOptions::colour's matrix
const char* BlitColourHlsl12() {
    static const std::string kSource = std::string("#define COLOUR\n") + kBlitHlsl12;
    return kSource.c_str();
}

// AMD FidelityFX Super Resolution 1 (MIT, ffx_fsr1.h), the FP32 path written for a pixel shader: easu upscales the
// frame to the output's size along its local edges (12 taps, deringed by the 4 nearest), rcas sharpens it, with the
// gamma lookup after (opts.x). easu: c0 to c3 are FsrEasuCon's; rcas: c0.x the sharpness as exp2(-stops), c0.zw the
// viewport's top left in the target
const char* kFsrHlsl = R"(
cbuffer F : register(b1) { float4 c0; float4 c1; float4 c2; float4 c3; float4 opts; };
Texture2D img : register(t0);
Texture2D lut : register(t1);
SamplerState ls : register(s0);
SamplerState ps : register(s1);
struct O { float4 p : SV_Position; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float3 grade(float3 c) {
    if (opts.x > 0) c = float3(lut.Sample(ps, float2(c.r, 0.5)).r, lut.Sample(ps, float2(c.g, 0.5)).g, lut.Sample(ps, float2(c.b, 0.5)).b);
    return c;
}
void easuSet(inout float2 dir, inout float len, float w, float la, float lb, float lc, float ld, float le) {
    float dc = ld - lc, cb = lc - lb;
    float lenX = max(abs(dc), abs(cb));
    lenX = lenX > 0 ? 1.0 / lenX : 0;
    float dirX = ld - lb;
    dir.x += dirX * w;
    lenX = saturate(abs(dirX) * lenX);
    len += lenX * lenX * w;
    float ec = le - lc, ca = lc - la;
    float lenY = max(abs(ec), abs(ca));
    lenY = lenY > 0 ? 1.0 / lenY : 0;
    float dirY = le - la;
    dir.y += dirY * w;
    lenY = saturate(abs(dirY) * lenY);
    len += lenY * lenY * w;
}
void easuTap(inout float3 ac, inout float aw, float2 off, float2 dir, float2 len, float lob, float clp, float3 c) {
    float2 v = float2(off.x * dir.x + off.y * dir.y, off.x * -dir.y + off.y * dir.x) * len;
    float d2 = min(dot(v, v), clp);
    float wb = 2.0 / 5.0 * d2 - 1, wa = lob * d2 - 1;
    wb *= wb;
    wa *= wa;
    wb = 25.0 / 16.0 * wb - (25.0 / 16.0 - 1.0);
    float w = wb * wa;
    ac += c * w;
    aw += w;
}
float4 easu(O i) : SV_Target {
    float2 pp = floor(i.p.xy) * c0.xy + c0.zw;
    float2 fp = floor(pp);
    pp -= fp;
    float2 p0 = fp * c1.xy + c1.zw, p1 = p0 + c2.xy, p2 = p0 + c2.zw, p3 = p0 + c3.xy;
    float4 bczzR = img.GatherRed(ls, p0), bczzG = img.GatherGreen(ls, p0), bczzB = img.GatherBlue(ls, p0);
    float4 ijfeR = img.GatherRed(ls, p1), ijfeG = img.GatherGreen(ls, p1), ijfeB = img.GatherBlue(ls, p1);
    float4 klhgR = img.GatherRed(ls, p2), klhgG = img.GatherGreen(ls, p2), klhgB = img.GatherBlue(ls, p2);
    float4 zzonR = img.GatherRed(ls, p3), zzonG = img.GatherGreen(ls, p3), zzonB = img.GatherBlue(ls, p3);
    float4 bczzL = bczzB * 0.5 + (bczzR * 0.5 + bczzG), ijfeL = ijfeB * 0.5 + (ijfeR * 0.5 + ijfeG);
    float4 klhgL = klhgB * 0.5 + (klhgR * 0.5 + klhgG), zzonL = zzonB * 0.5 + (zzonR * 0.5 + zzonG);
    float bL = bczzL.x, cL = bczzL.y, iL = ijfeL.x, jL = ijfeL.y, fL = ijfeL.z, eL = ijfeL.w;
    float kL = klhgL.x, lL = klhgL.y, hL = klhgL.z, gL = klhgL.w, oL = zzonL.z, nL = zzonL.w;
    float2 dir = 0;
    float len = 0;
    easuSet(dir, len, (1 - pp.x) * (1 - pp.y), bL, eL, fL, gL, jL);
    easuSet(dir, len, pp.x * (1 - pp.y), cL, fL, gL, hL, kL);
    easuSet(dir, len, (1 - pp.x) * pp.y, fL, iL, jL, kL, nL);
    easuSet(dir, len, pp.x * pp.y, gL, jL, kL, lL, oL);
    float dirR = dot(dir, dir);
    bool zro = dirR < 1.0 / 32768.0;
    dirR = zro ? 1 : rsqrt(dirR);
    dir.x = zro ? 1 : dir.x;
    dir *= dirR;
    len = len * 0.5;
    len *= len;
    float stretch = dot(dir, dir) / max(abs(dir.x), abs(dir.y));
    float2 len2 = float2(1 + (stretch - 1) * len, 1 - 0.5 * len);
    float lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
    float clp = 1.0 / lob;
    float3 f = float3(ijfeR.z, ijfeG.z, ijfeB.z), g = float3(klhgR.w, klhgG.w, klhgB.w);
    float3 j = float3(ijfeR.y, ijfeG.y, ijfeB.y), k = float3(klhgR.x, klhgG.x, klhgB.x);
    float3 mn = min(min(f, g), min(j, k)), mx = max(max(f, g), max(j, k));
    float3 ac = 0;
    float aw = 0;
    easuTap(ac, aw, float2(0, -1) - pp, dir, len2, lob, clp, float3(bczzR.x, bczzG.x, bczzB.x));
    easuTap(ac, aw, float2(1, -1) - pp, dir, len2, lob, clp, float3(bczzR.y, bczzG.y, bczzB.y));
    easuTap(ac, aw, float2(-1, 1) - pp, dir, len2, lob, clp, float3(ijfeR.x, ijfeG.x, ijfeB.x));
    easuTap(ac, aw, float2(0, 1) - pp, dir, len2, lob, clp, j);
    easuTap(ac, aw, float2(0, 0) - pp, dir, len2, lob, clp, f);
    easuTap(ac, aw, float2(-1, 0) - pp, dir, len2, lob, clp, float3(ijfeR.w, ijfeG.w, ijfeB.w));
    easuTap(ac, aw, float2(1, 1) - pp, dir, len2, lob, clp, k);
    easuTap(ac, aw, float2(2, 1) - pp, dir, len2, lob, clp, float3(klhgR.y, klhgG.y, klhgB.y));
    easuTap(ac, aw, float2(2, 0) - pp, dir, len2, lob, clp, float3(klhgR.z, klhgG.z, klhgB.z));
    easuTap(ac, aw, float2(1, 0) - pp, dir, len2, lob, clp, g);
    easuTap(ac, aw, float2(1, 2) - pp, dir, len2, lob, clp, float3(zzonR.z, zzonG.z, zzonB.z));
    easuTap(ac, aw, float2(0, 2) - pp, dir, len2, lob, clp, float3(zzonR.w, zzonG.w, zzonB.w));
    return float4(min(mx, max(mn, ac / aw)), 1);
}
float3 load(int2 p, int2 size) { return img.Load(int3(clamp(p, int2(0, 0), size - 1), 0)).rgb; }
float4 rcas(O i) : SV_Target {
    int2 size;
    img.GetDimensions(size.x, size.y);
    int2 sp = int2(floor(i.p.xy - c0.zw));
    float3 b = load(sp + int2(0, -1), size), d = load(sp + int2(-1, 0), size), e = load(sp, size);
    float3 f = load(sp + int2(1, 0), size), h = load(sp + int2(0, 1), size);
    float bL = b.b * 0.5 + (b.r * 0.5 + b.g), dL = d.b * 0.5 + (d.r * 0.5 + d.g), eL = e.b * 0.5 + (e.r * 0.5 + e.g);
    float fL = f.b * 0.5 + (f.r * 0.5 + f.g), hL = h.b * 0.5 + (h.r * 0.5 + h.g);
    // noise: a lone pixel unlike its ring is sharpened half as much
    float nz = 0.25 * (bL + dL + fL + hL) - eL;
    float range = max(max(max(bL, dL), max(eL, fL)), hL) - min(min(min(bL, dL), min(eL, fL)), hL);
    nz = saturate(abs(nz) / max(range, 1.0 / 65536.0));
    nz = -0.5 * nz + 1;
    float3 mn4 = min(min(b, d), min(f, h)), mx4 = max(max(b, d), max(f, h));
    float3 hitMin = min(mn4, e) / (4 * mx4 + 1.0 / 65536.0);
    float3 hitMax = (1 - max(mx4, e)) / min(4 * mn4 - 4, -1.0 / 65536.0);
    float3 lobeC = max(-hitMin, hitMax);
    float lobe = max(-(0.25 - 1.0 / 16.0), min(max(lobeC.r, max(lobeC.g, lobeC.b)), 0)) * c0.x;
    lobe *= nz;
    float3 c = (lobe * (b + d + f + h) + e) / (4 * lobe + 1);
    return float4(grade(saturate(c)), 1);
}
)";

// The distance of what is nearest, past the closest few percent of the picture, from the depth buffer: what the stereo
// convergence has to keep near the screen. c.x / (depth + c.y) is a texel's clip w. Quarter octaves from a quarter up
const char* kNearHlsl = R"(
cbuffer B : register(b1) { float4 c; float4 unused; };
Texture2D<float> img : register(t0);
static const int kBins = 44;
static const int2 kGrid = int2(64, 36);
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 t = float2((id << 1) & 2, id & 2);
    return float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
}
float4 psmain() : SV_Target {
    int bins[kBins];
    int i;
    [loop] for (i = 0; i < kBins; i++) bins[i] = 0;
    float2 size;
    img.GetDimensions(size.x, size.y);
    [loop] for (int n = 0; n < kGrid.x * kGrid.y; n++) {
        float2 at = (float2(n % kGrid.x, n / kGrid.x) + 0.5) / kGrid;
        float w = c.x / max(img.Load(int3(at * size, 0)) + c.y, 1e-9);
        int b = (int)floor((log2(max(w, 1e-6)) + 2) * 4);
        if (b < kBins) bins[max(b, 0)]++;
    }
    int sum = 0;
    [loop] for (i = 0; i < kBins; i++) {
        sum += bins[i];
        if (sum > kGrid.x * kGrid.y * 3 / 100) return exp2((i + 0.5) / 4.0 - 2);
    }
    return 0;
}
)";

D3D12_BLEND Blend(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return D3D12_BLEND_ZERO;
        case 1: return D3D12_BLEND_ONE;
        case 0x300: return alpha ? D3D12_BLEND_SRC_ALPHA : D3D12_BLEND_SRC_COLOR;
        case 0x301: return alpha ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_INV_SRC_COLOR;
        case 0x302: return D3D12_BLEND_SRC_ALPHA;
        case 0x303: return D3D12_BLEND_INV_SRC_ALPHA;
        case 0x304: return D3D12_BLEND_DEST_ALPHA;
        case 0x305: return D3D12_BLEND_INV_DEST_ALPHA;
        case kBlendDestColor: return alpha ? D3D12_BLEND_DEST_ALPHA : D3D12_BLEND_DEST_COLOR;
        case 0x307: return alpha ? D3D12_BLEND_INV_DEST_ALPHA : D3D12_BLEND_INV_DEST_COLOR;
        case 0x308: return D3D12_BLEND_SRC_ALPHA_SAT;
        case 0x8001: case 0x8003: return D3D12_BLEND_BLEND_FACTOR;
        case 0x8002: case 0x8004: return D3D12_BLEND_INV_BLEND_FACTOR;
        default: return D3D12_BLEND_ONE;
    }
}

// D3DBLENDOP, GL values
D3D12_BLEND_OP BlendOp(uint32_t v) {
    switch (v) {
        case 0x800A: return D3D12_BLEND_OP_SUBTRACT;
        case 0x800B: return D3D12_BLEND_OP_REV_SUBTRACT;
        case 0x8007: return D3D12_BLEND_OP_MIN;
        case 0x8008: return D3D12_BLEND_OP_MAX;
        default: return D3D12_BLEND_OP_ADD;
    }
}

D3D12_COMPARISON_FUNC Cmp(uint32_t v) { return D3D12_COMPARISON_FUNC(CmpFunc(v)); }

// D3DSTENCILOP, GL values
D3D12_STENCIL_OP StencilOp(uint32_t v) {
    switch (v) {
        case 0: return D3D12_STENCIL_OP_ZERO;
        case 0x1E01: return D3D12_STENCIL_OP_REPLACE;
        case 0x1E02: return D3D12_STENCIL_OP_INCR_SAT;
        case 0x1E03: return D3D12_STENCIL_OP_DECR_SAT;
        case 0x150A: return D3D12_STENCIL_OP_INVERT;
        case 0x8507: return D3D12_STENCIL_OP_INCR;
        case 0x8508: return D3D12_STENCIL_OP_DECR;
        default: return D3D12_STENCIL_OP_KEEP;
    }
}

// D3DTADDRESS: 1 wrap, 2 mirror, 3 clamp, 4 border, 5 clamp to edge
D3D12_TEXTURE_ADDRESS_MODE Address(uint32_t v) {
    switch (v) {
        case 2: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
        case 3: case 5: return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        case 4: return D3D12_TEXTURE_ADDRESS_MODE_BORDER;
        default: return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    }
}

// rows of a texture upload start D3D12_TEXTURE_DATA_PITCH_ALIGNMENT apart
uint32_t UploadPitch(uint32_t row_bytes) { return (row_bytes + 255) & ~255u; }

D3D12_RESOURCE_DESC BufferDesc(uint64_t bytes) {
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = bytes;
    bd.Height = 1;
    bd.DepthOrArraySize = 1;
    bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return bd;
}

// one level, one sample: callers set Flags where they differ
D3D12_RESOURCE_DESC Texture2DDesc(DXGI_FORMAT fmt, uint64_t w, uint32_t h) {
    D3D12_RESOURCE_DESC td{};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w;
    td.Height = h;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    return td;
}

// the variant of a shader that reads multisampled textures
std::string Multisampled(const char* hlsl) { return std::string("#define MS\n") + hlsl; }

D3D12_SHADER_RESOURCE_VIEW_DESC DepthViewDesc(bool ms) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = kDepthRead;
    sv.ViewDimension = ms ? D3D12_SRV_DIMENSION_TEXTURE2DMS : D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (!ms) sv.Texture2D.MipLevels = 1;
    return sv;
}

struct Target : TargetBase {
    ComPtr<ID3D12Resource> res;
    uint32_t view = 0;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    ComPtr<ID3D12Resource> fb;  // copy read by draws that sample the target they render to
    D3D12_RESOURCE_STATES fb_state = D3D12_RESOURCE_STATE_COPY_DEST;
    uint64_t written = 0;  // the renderer's write count when last drawn or cleared
    uint32_t samples = 1;  // above 1 on the screen sized targets under MSAA
    float wscale = 0;      // a depth target's zparams.x from the last w buffer draw that wrote it, 0 when none has
};

constexpr uint32_t kNoView = ~0u;

// the hooks' picture: one of MakePicture's, which owns its resource, or a target's lent out, which only reads
struct Pic : Picture {
    ID3D12Resource* res = nullptr;
    D3D12_RESOURCE_STATES* state = nullptr;
    uint32_t view = kNoView;
    uint32_t samples = 1;
    ComPtr<ID3D12Resource> own;
    D3D12_RESOURCE_STATES own_state = D3D12_RESOURCE_STATE_COPY_DEST;
    // ReadTexel's copies, a fence each, 0 for none
    ComPtr<ID3D12Resource> texel[kFrames];
    uint64_t fence[kFrames] = {};
    uint32_t next = 0;
};

constexpr DXGI_FORMAT kStencilRead = DXGI_FORMAT_X32_TYPELESS_G8X24_UINT;  // of a depth target

D3D12_SHADER_RESOURCE_VIEW_DESC PictureViewDesc(const Pic* p) {
    bool ms = p && p->samples > 1;
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = p ? p->fmt : kBgra;
    sv.ViewDimension = ms ? D3D12_SRV_DIMENSION_TEXTURE2DMS : D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (ms) return sv;  // a multisampled view takes the plane from its format
    sv.Texture2D.MipLevels = 1;
    sv.Texture2D.PlaneSlice = sv.Format == kStencilRead ? 1 : 0;
    return sv;
}

// by PassBlend
constexpr D3D12_BLEND kPassSrc[] = {D3D12_BLEND_ONE, D3D12_BLEND_ONE, D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_ZERO,
                                    D3D12_BLEND_ONE};
constexpr D3D12_BLEND kPassDest[] = {D3D12_BLEND_ZERO, D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_INV_SRC_ALPHA,
                                     D3D12_BLEND_SRC_COLOR, D3D12_BLEND_ONE};

struct Tex {
    ComPtr<ID3D12Resource> res;
    TextureDesc d;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    uint64_t sig = 0;
    uint64_t whole = 0;  // hash of every byte uploaded, the capture's stale check
    uint64_t frame = 0;
    uint64_t epoch = 0;  // the lock epoch at the last change check
    uint64_t diag_hash = 0;  // XBE_LOG: the whole bytes at the frame's last bind, to report a refill without a lock
    bool diag_told = false;
    uint64_t palette = 0;  // hash of the colours a P8 texture was decoded with
    uint8_t flags = 0;  // RenderHooks::Decoded's
    const Tex* swap = nullptr;  // the texture pack's image drawn in its place
    uint64_t pack_key = 0;      // its pack image is still loading
    uint32_t pack_gen = 0;      // texturedumper::Generation the key was taken at, 0 after new bytes
    uint64_t text = 0;          // the hash its sharp text picture is kept under, 0 none
};

// Shrink's settings past the source and the size
struct ShrinkOptions {
    uint32_t taps = 1;
    // into: a copy from an earlier call to draw over again, in state into_state
    ID3D12Resource* into = nullptr;
    D3D12_RESOURCE_STATES into_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
    float mul = 1;
};

// a draw's four texture stages: BindStageTexturesAndTargets fills them, the constants, views and samplers read them
struct DrawTextures : StageInfo {
    D3D12_SHADER_RESOURCE_VIEW_DESC sv[4];
    ID3D12Resource* res[4];
};

// what the last draw set on the command list, so the next one sets only what differs; anything else that sets them
// clears it
struct DrawBinds {
    ID3D12PipelineState* pso = nullptr;
    D3D_PRIMITIVE_TOPOLOGY topology = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
    bool rasterizer = false;  // viewport and scissor hold
    D3D12_VIEWPORT viewport{};
    D3D12_RECT scissor{};
    bool output = false;  // blend and stencil hold
    float blend[4] = {};
    uint32_t stencil = 0;
    D3D12_GPU_VIRTUAL_ADDRESS vsc = 0;  // root constant buffers
    D3D12_GPU_VIRTUAL_ADDRESS dc = 0;
    uint32_t views = UINT32_MAX;  // root descriptor table slots
    uint32_t samplers = UINT32_MAX;
};

class D3D12Backend final : public Backend, public RenderContext {
public:
    ~D3D12Backend() override;
    bool Init(uint32_t width, uint32_t height) override;
    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
               uint32_t stencil) override;
    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override;
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects, uint32_t dst_points,
              float src_kx, float src_ky) override;
    void Present(const Surface& front) override;
    void Command(const State& s, uint32_t id, const float* p, uint32_t n) override;
    void WaitGpuFrame(uint64_t n) override;
    void Sync(uint32_t data, uint32_t size) override;
    bool ReadPicture(uint32_t data, kernel::HostPicture& out) override;
    void SyncLate(uint32_t data) override;
    bool DeliverLate(uint32_t data) override;
    void RecordLate(uint32_t data) override;
    void Flush() override;
    void SetGamma(const uint8_t* ramp) override;
    void ClearReport() override { counted_.clear(); }
    // done once the list being recorded, the next fence value, has run
    void GetReport(uint32_t report) override { reports_.push_back({report, counted_, fence_value_ + 1}); }
    bool Lost() override { return dev_ && FAILED(dev_->GetDeviceRemovedReason()); }

    app::Renderer Api() const override { return app::Renderer::D3D12; }
    Picture* MakePicture(uint32_t w, uint32_t h, DXGI_FORMAT fmt, const void* pixels, uint32_t pitch) override;
    void ReleasePicture(Picture* p) override;
    Picture* ReadTarget(TargetBase& t) override;
    Picture* CopyTarget(TargetBase& t) override;
    Picture* ReadStencil(TargetBase& t) override;
    bool Redraw(const std::string& pixel_hlsl, Picture& out) override;
    bool ReadTexel(Picture& p, uint32_t x, uint32_t y, void* texel) override;
    bool RunPass(const PassInfo& p, Picture& out) override;
    bool RunPass(const PassInfo& p, TargetBase& out) override;
    void Capture(TargetBase& t, const char* tag, float mul) override;
    float Scale() const override { return scale_; }
    void GuestSize(uint32_t& w, uint32_t& h) const override {
        w = guest_w_;
        h = guest_h_;
    }
    uint64_t Presents() const override { return presents_; }

private:
    struct Frame {
        ComPtr<ID3D12CommandAllocator> alloc;
        ComPtr<ID3D12CommandAllocator> alloc_right;  // the right eye's list (right_cl_)
        ComPtr<ID3D12Resource> upload;
        uint8_t* map = nullptr;
        uint64_t used = 0;
        uint64_t fence = 0;
        std::vector<ComPtr<ID3D12Resource>> garbage;
        uint32_t srv = 0;
    };
    struct Alloc {
        ID3D12Resource* res;
        uint64_t off;
        uint8_t* cpu;
        D3D12_GPU_VIRTUAL_ADDRESS gpu;
    };

    Alloc Upload(uint64_t size, uint64_t align = 256);
    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    uint32_t AllocSrvSlots(uint32_t n);
    D3D12_CPU_DESCRIPTOR_HANDLE Cpu(ID3D12DescriptorHeap* h, uint32_t i, uint32_t inc) {
        auto c = h->GetCPUDescriptorHandleForHeapStart();
        c.ptr += size_t(i) * inc;
        return c;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE Gpu(ID3D12DescriptorHeap* h, uint32_t i, uint32_t inc) {
        auto g = h->GetGPUDescriptorHandleForHeapStart();
        g.ptr += uint64_t(i) * inc;
        return g;
    }
    // once the GPU is past this frame
    void Release(ComPtr<ID3D12Resource> r) { CurrentFrame().garbage.push_back(std::move(r)); }
    void Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want);
    void Begin();
    void Submit(bool wait);
    void WaitFence(uint64_t value);
    void SetFullViewport(uint32_t w, uint32_t h);
    void SetBlitTarget(D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t w, uint32_t h);
    void Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], const BlitOptions& o, uint32_t samples = 1);
    // stereoscopic 3D: the eyes a call that writes this colour surface runs for. Without one it draws depth as a light
    // sees it, a shadow map, which is the same for both eyes
    int Eyes(const Surface& rt) const { return stereo::g_on && rt.header ? 2 : 1; }
    // The right eye's draws, recorded with the left's, run from a list of their own after the left's run of draws: drawn
    // in turn, the eyes' targets changed twice a draw, which costs the graphics card more than the draws at 4K. The
    // lists are joined (FlushRightEye) before anything the right eye's draws use changes: a barrier on the left list
    // (Transition), a clear, a copy, a depth copy, a submit or Present. The right list touches the right eye's targets
    // and what the left eye's draw has just bound (shared_), nothing else.
    // XBE_EYE_RUNS=0 draws the eyes in turn, to compare; 1 draws them in runs in a headset too, where it is untested
    bool BatchEyes() const {
        static const char* const runs = std::getenv("XBE_EYE_RUNS");
        return right_cl_ && !hooks_ && (runs ? *runs != '0' : stereo_mode_ != stereo::kOpenXR);
    }
    void SwapToRightEye();
    void FlushRightEye();
    ComPtr<ID3D12GraphicsCommandList> right_cl_;
    Target* right_rt_ = nullptr;  // the binds of the list not being recorded, swapped with bound_rt_ ...
    Target* right_ds_ = nullptr;
    DrawBinds right_binds_;
    bool right_open_ = false;     // right_cl_ reset this frame and recording
    bool right_pending_ = false;  // right_cl_ has draws the left list's next commands must not overtake
    bool recording_right_ = false;
    // the title's textures as the left eye's draw bound them, for the right eye's: one made or refilled between the two
    // (a texture pack's image just loaded, a movie's frame) would be uploaded on the right list, after left draws that
    // already read it
    struct SharedTexture {
        bool bound = false;
        TexInfo info;
        D3D12_SHADER_RESOURCE_VIEW_DESC sv;
        ID3D12Resource* res;
    };
    SharedTexture shared_[4];
    // perf diagnostic: timestamps at a frame's start, at Present and after Present's passes, per frame slot
    void GpuMark(int mark);
    void ReadGpuMarks();
    ComPtr<ID3D12QueryHeap> gpu_marks_;
    ComPtr<ID3D12Resource> gpu_marks_rb_;
    const uint64_t* gpu_marks_map_ = nullptr;
    double gpu_tick_ms_ = 0;
    bool gpu_marks_set_[kFrames] = {};
    void DrawEye(const State& s, uint32_t prim, uint32_t count, const Assembled& a);
    void MakeRightEye(const State& s);
    void CopyEye(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects, uint32_t dst_points,
                 float src_kx, float src_ky);
    Target* RightEyeOf(uint32_t data);
    std::unordered_map<uint64_t, Target>::iterator FindSampled(uint64_t key);
    void CopyLeftEye(uint64_t key, Target& right);
    void FillStereoConstants(const State& s, const Assembled& a, const DrawTextures& stages, const PsoKey& k,
                             GuestExtent size, DrawConstants& c);
    void ApplyStereo();
    void NoteProjection(const State& s, const DrawShaders& sh, const PsoKey& k, GuestExtent size,
                        const DrawConstants& c);
    void ProbeNear();
    void UpdateConvergence();
    void DrawStereoFrame(Pic* const eyes[2], uint32_t bi, D3D12_RESOURCE_STATES& bs, bool shot);
    void PublishToHeadset(int left, int right);
    bool WeaveEyes(int left, int right, D3D12_CPU_DESCRIPTOR_HANDLE bb);
    uint32_t EnsureBlitSamplers();
    void DrawFullScreen(ID3D12PipelineState* pso, D3D12_GPU_VIRTUAL_ADDRESS cb, uint32_t srv_slot,
                        std::optional<uint32_t> sampler_slot = {});
    ID3D12Resource* Feedback(Target& t);
    // what a read of a target takes and its state: the target itself, or a multisampled one's resolved copy
    struct Readable {
        ID3D12Resource* res;
        D3D12_RESOURCE_STATES* state;
    };
    Readable ReadableResource(Target& t);
    void Resolve(Target& t) {
        if (t.range != 1 && hooks_) hooks_->Resolve(*this, t);
    }
    // the hooks' pictures and passes
    Picture* Lend(ID3D12Resource* res, D3D12_RESOURCE_STATES* state, const Target& t);
    void FillPicture(Pic& p, const void* pixels, uint32_t pitch);
    Picture* EnsureStencilPicture(const Target& t);
    Pic* ShownPicture(Target* t);
    void ReleasePictures();
    bool DrawPass(const PassInfo& p, D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t w, uint32_t h, DXGI_FORMAT fmt,
                  uint32_t samples = 1);
    ID3D12PipelineState* EnsurePassPipeline(const PassInfo& p, DXGI_FORMAT rtv, uint32_t samples);
    // Draw, in call order, each callee right after its caller
    bool DepthCopy(const State& s);
    ID3D12PipelineState* EnsureDepthCopyPipeline(bool ms_src, uint32_t samples);
    bool DepthPass(ID3D12Resource* src, bool ms, D3D12_CPU_DESCRIPTOR_HANDLE dsv, uint32_t w, uint32_t h,
                   uint32_t samples);
    bool CopyDepth(Target& t);
    bool AssembleDraw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices,
                      Assembled& a);
    bool BindTargets(const State& s);
    void EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh);
    bool BindStageTexturesAndTargets(const State& s, DrawTextures& stages);
    ID3D12Resource* BindTexture(const State& s, int stage, DrawTextures& stages);
    ID3D12Resource* BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box,
                                      DrawTextures& stages);
    ID3D12Resource* BindDepthBits(const TextureDesc& d, Target& z, int stage, DrawTextures& stages);
    // a texture drawn level by level: its level targets in one host texture, by level 0's address
    struct TargetMips {
        ComPtr<ID3D12Resource> res;
        D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_RENDER_TARGET;
        uint32_t w = 0;
        uint32_t h = 0;
        DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
        std::vector<uint32_t> views;  // an RTV per level
        uint64_t written = 0;         // the newest level write it holds
    };
    std::unordered_map<uint32_t, TargetMips> target_mips_;
    ID3D12Resource* BindTargetMips(const TextureDesc& d, Target& t, D3D12_SHADER_RESOURCE_VIEW_DESC& sv);
    bool CreateTargetMips(TargetMips& m, const Target& t, uint32_t levels);
    void ReleaseTargetMips(TargetMips& m);
    bool StaleTexture(const State& s, int stage, const TextureDesc& d);
    ID3D12Resource* BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                     DrawTextures& stages);
    bool CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key);
    void UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p, const uint32_t* colours,
                       bool same);
    void UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px, uint32_t pitch);
    void LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint32_t* colours);
    void LatchPackImage(Tex& tx);
    void CreatePackTexture(Tex& r, const texturedumper::Image& img);
    const Tex* MovieFrame(const TextureDesc& d);
    void ReleasePackTextures();
    void EnsurePixelShader(const PixelKey& pk, DrawShaders& sh);
    void BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k);
    ID3D12PipelineState* EnsurePipeline(const PsoKey& k, bool wait);
    void PostPipeline(const PsoKey& k, uint64_t hash);
    void TakeBuiltPipelines();
    ComPtr<ID3D12PipelineState> CreatePipeline(const PsoKey& k);
    void FillPipelineDesc(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps, D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) const;
    void ExpandPoints(D3D12_GRAPHICS_PIPELINE_STATE_DESC& d, bool sprite);
    float TargetScale() const;  // host pixels per console pixel of the bound target
    uint8_t* UploadVertexConstants(const State& s);
    void UploadConstants(const State& s, const DrawShaders& sh, const PsoKey& k, const DrawTextures& stages,
                         GuestExtent size, DrawConstants& c);
    void CaptureTextures(const State& s, const DrawTextures& stages);
    void SetTextureViewsAndSamplers(const State& s, const Assembled& a, DrawTextures& stages);
    uint32_t EnsureViewSet(const DrawTextures& stages);
    uint32_t EnsureStageSamplers(const State& s, const DrawTextures& stages, bool clamp, bool fixed);
    void SetViewportScissor(const State& s, uint32_t gw);
    void SetBlendFactorStencilRef(const State& s, uint32_t ref);
    void UpdateTargetUsed(uint32_t data);
    void LatchDepthWrite(Target& t);
    void DrawGeometry(const Assembled& a);
    void UploadVertexBuffers(const Assembled& a);
    void UploadIndexBuffer(const Assembled& a);
    // visibility tests
    bool EnsureQueries();
    bool CountsDraw(const State& s) const { return cap_.file || s.simple[kMCountEnable >> 2]; }
    uint32_t BeginCountedDraw(const State& s);
    void EndCountedDraw(const State& s, uint32_t query);
    float SamplesPerPixel() const;
    void DeliverReports();
    // shaders by source hash: Compile returns the bytecode and sets hash
    ID3DBlob* Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash);
    // Blit's pipeline
    ID3D12PipelineState* EnsureBlitPipeline(const BlitOptions& o, uint32_t samples);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC FullScreenPipelineDesc(ID3DBlob* vs, ID3DBlob* ps, DXGI_FORMAT rtv,
                                                              uint32_t samples = 1) const;
    // Init, in order, each callee right after its caller
    bool CreateDevice();
    bool CreateSwapChain(HWND hwnd);
    void CreateHeaps();
    uint32_t CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE t, uint32_t n, bool visible, ComPtr<ID3D12DescriptorHeap>& out);
    void CreateBackBufferViews();
    bool CreateRootSignature();
    void CreateFrames();
    void CreateGammaLut();
    void LoadSettings();
    uint32_t Samples(uint32_t want);
    // Present, in call order, each callee right after its caller; DrawFrame runs the two after it
    void FinishCapture(const Surface& front);
    void CapCounts();
    void ResizeSwap();
    bool ResizeBackBuffers(uint32_t w, uint32_t h, DXGI_FORMAT fmt, DXGI_COLOR_SPACE_TYPE space);
    void UploadGammaRamp();
    void DrawFrame(Pic* const eyes[2], uint32_t bi);
    bool EnsureOutTargets();
    void DrawHdr10Frame(Pic* shown, D3D12_CPU_DESCRIPTOR_HANDLE bb, bool shot);
    void BlitFrame(Pic& shown, D3D12_CPU_DESCRIPTOR_HANDLE bb);
    // BlitFrame's FSR 1 steps: post_[i] at w x h, kept between frames, its view at kRtvCount + kFrames + i
    ID3D12Resource* PostTarget(int i, uint32_t w, uint32_t h);
    // DrawFrame, before the overlays: frame_box_ of a picture
    void CopyScreenshot(ID3D12Resource* src, D3D12_RESOURCE_STATES& state);
    void SaveScreenshot();                                               // the next Present, before its frame
    void NearPass(ID3D12Resource* depth, D3D12_CPU_DESCRIPTOR_HANDLE rtv, const float p[8]);
    void FsrPass(const char* entry, ID3D12Resource* src, DXGI_FORMAT fmt, const float c[20]);
    void BuildUi();
    void DrawUi();
    void ReleaseOldTextures();
    void ResetFrame();
    void CountFps();
    void ApplySettings();
    ComPtr<ID3D12Resource> Shrink(ID3D12Resource* src, D3D12_RESOURCE_STATES& st, DXGI_FORMAT fmt, uint32_t w,
                                  uint32_t h, const ShrinkOptions& o = {});
    bool ReadBack(ID3D12Resource* res, uint32_t w, uint32_t h, std::vector<uint8_t>& out);
    void CapStep(const Surface& rt);
    // a resource CapSave shrinks to w x h and writes, in state *state, colour times mul
    struct CapImage {
        ID3D12Resource* res;
        D3D12_RESOURCE_STATES* state;
        DXGI_FORMAT fmt;
        uint32_t w;
        uint32_t h;
        float mul = 1;
    };
    void CapSave(const CapImage& img, const char* name);
    void CapSave(Target& t, const char* name);
    // a surface's place in targets_: its key, console size and entry, end when it has none
    struct TargetSlot {
        uint32_t data;
        uint64_t key;
        uint32_t gw;
        uint32_t gh;
        std::unordered_map<uint64_t, Target>::iterator it;
        bool sized;  // the entry is there at the surface's size
    };
    Target* FindTarget(const Surface& s, bool depth) override;
    Target* EnsureTarget(const Surface& s, bool depth);
    // EnsureTarget's steps, in call order
    TargetSlot FindTargetSlot(const Surface& s, bool depth, uint64_t alt);
    uint64_t SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const;
    bool TargetStale(uint32_t data) const;
    void ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it);
    bool CreateTargetResource(Target& t, const Surface& s);
    bool CreateTargetView(Target& t);
    // UploadTarget, then its step
    void UploadTarget(Target& t, const Surface& s);
    ComPtr<ID3D12Resource> CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h);
    // Clear's arguments past the state
    struct ClearArgs {
        uint32_t count;
        const uint8_t* rects;
        uint32_t flags;
        uint32_t color;
        float z;
        uint32_t stencil;
    };
    void ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<D3D12_RECT>& rs);
    void ClearChannels(Target& t, const float col[4], uint8_t mask, const std::vector<D3D12_RECT>& rs);
    ID3D12PipelineState* EnsureClearPipeline(DXGI_FORMAT rtv, uint8_t mask, uint32_t samples);
    // Copy's guest lists: count src_rects, dst_points 0 or one per rect
    struct CopyList {
        uint32_t count;
        uint32_t src_rects;
        uint32_t dst_points;
        float kx = 1, ky = 1;  // Copy's src_kx, src_ky
    };
    void CopyByDraw(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state, Target& dst_t,
                    const CopyList& l);
    void CopyByRegion(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state, Target& dst_t,
                      const CopyList& l);
    // the target as a guest sized BGRA copy source, and the shrunk copy that holds it when it is not one already
    struct CopySource {
        ID3D12Resource* res;
        ComPtr<ID3D12Resource> down;
    };
    CopySource PrepareCopySource(Target& t, const ShrinkOptions& o);
    // RecordLate's steps, under late_lock_
    struct Late;
    void ResetLate(Late& l, const Target& t);
    ID3D12Resource* PrepareLateSource(Target& t, Late& l);
    void RecordLateCopy(Late& l, uint32_t slot, ID3D12Resource* src);

    ComPtr<IDXGIFactory4> factory_;
    ComPtr<ID3D12Device> dev_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<IDXGISwapChain3> swap_;
    ComPtr<ID3D12Resource> bb_[kFrames];
    ComPtr<ID3D12Fence> fence_;
    HANDLE event_ = nullptr;
    bool ready_ = false;  // Init got as far as ImGui's renderer
    uint64_t fence_value_ = 0;
    Frame frames_[kFrames];
    uint64_t frame_ = 0;
    // texture view sets made since the descriptor ring last started over, by a hash of their resources and views, to
    // their first slot; resources freed in that time go to the frame's garbage, so no other one takes their address
    std::unordered_map<uint64_t, uint32_t> view_sets_;
    uint64_t view_sets_frame_ = UINT64_MAX;
    // the constants last uploaded in this command list, reused while a draw's are the same; 0 after a submit
    decltype(State::vsc) last_vsc_{};
    D3D12_GPU_VIRTUAL_ADDRESS last_vsc_gpu_ = 0;
    DrawConstants last_dc_{};
    D3D12_GPU_VIRTUAL_ADDRESS last_dc_gpu_ = 0;
    ComPtr<ID3D12GraphicsCommandList> cl_;
    ComPtr<ID3D12DescriptorHeap> srv_heap_;
    ComPtr<ID3D12DescriptorHeap> smp_heap_;
    ComPtr<ID3D12DescriptorHeap> rtv_heap_;
    ComPtr<ID3D12DescriptorHeap> dsv_heap_;
    ComPtr<ID3D12DescriptorHeap> ui_heap_;
    uint32_t srv_inc_ = 0;
    uint32_t smp_inc_ = 0;
    uint32_t rtv_inc_ = 0;
    uint32_t dsv_inc_ = 0;
    std::vector<uint32_t> free_rtv_;
    std::vector<uint32_t> free_dsv_;
    ComPtr<ID3D12RootSignature> root_;
    ShaderBuilds shaders_;
    std::unordered_map<uint64_t, uint64_t> shader_src_;  // vertex and pixel program keys to source hash
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> psos_;
    // async shaders: a draw whose pipeline is on the build threads is skipped until it is back
    std::unordered_set<uint64_t> building_;
    std::mutex built_lock_;
    std::vector<std::pair<uint64_t, ComPtr<ID3D12PipelineState>>> built_;  // under built_lock_
    std::atomic<bool> built_ready_{false};
    bool unfinished_ = false;  // this frame skipped a draw
    std::chrono::steady_clock::time_point shown_t_{};  // the last frame shown
    std::unordered_map<uint64_t, uint32_t> samplers_;
    uint32_t smp_used_ = 0;
    std::unordered_map<uint64_t, Target> targets_;
    std::unordered_map<uint32_t, Target> depth_bits_;  // BindDepthBits' copies, by depth buffer address
    uint64_t writes_ = 0;                               // targets drawn or cleared, for Target::written
    std::unordered_map<uint32_t, uint64_t> target_used_;  // target address to the frame it was last used
    std::array<UsedTarget, 4> recent_used_{};
    uint32_t recent_used_next_ = 0;
    WriteLatch write_latch_;  // LatchTargetWrite's last look at a bound target
    DrawBinds binds_;
    std::unordered_map<uint64_t, Tex> textures_;  // by data address, a P8 texture's with its palette's above
    std::unordered_map<uint64_t, Tex> pack_textures_;  // texture pack images by key, kept for the run
    Tex movie_tex_;              // the upscaled movie frame drawn in place of the playing movie's (gpu/movies.h)
    uint32_t movie_frame_ = 0;   // its Bink frame number, 0 none
    struct TextImage {
        Tex tex;
        uint64_t frame = 0;  // last drawn or asked for
    };
    static constexpr size_t kTextImagesKept = 96;  // 2 MB each for a 512x64 line
    std::unordered_map<uint64_t, TextImage> text_images_;  // gpu::text_image's pictures, by the surface bytes' hash
    uint64_t TextImageFor(const TextureDesc& d, const uint8_t* p);
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> blit_psos_;
    RenderHooks* hooks_ = nullptr;
    std::vector<std::unique_ptr<Pic>> pictures_;  // MakePicture's
    std::deque<Pic> lent_;                        // targets lent to the hooks since the last present
    Picture* stencil_ = nullptr;                  // ReadStencil's, one of pictures_
    // the draw Drawn is told of, for Redraw
    struct LastDraw {
        const Assembled* geometry = nullptr;
        const PsoKey* key = nullptr;
    } last_draw_;
    // one frame capture: every draw in a text file, each target as the frame leaves it, the textures it read
    CaptureLog cap_;
    struct CapTex {
        ComPtr<ID3D12Resource> res;
        DXGI_FORMAT fmt;
        uint32_t data;
        uint32_t w;
        uint32_t h;
    };
    std::vector<CapTex> cap_tex_;
    ComPtr<ID3D12Resource> lut_;
    D3D12_RESOURCE_STATES lut_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
    uint8_t ramp_[768] = {};
    bool ramp_dirty_ = false;
    bool gamma_ = false;
    Target* bound_rt_ = nullptr;
    Target* bound_ds_ = nullptr;
    Target* draw_rt_ = nullptr;  // the draw's targets, the bound ones go when a texture's copy is drawn
    Target* draw_ds_ = nullptr;
    uint32_t msaa_ = 1;      // samples the screen sized targets take
    uint32_t msaa_set_ = 0;  // the setting they came from
    uint32_t guest_w_ = 640;
    uint32_t guest_h_ = 480;
    uint32_t bb_w_ = 0;
    uint32_t bb_h_ = 0;
    struct Post {
        ComPtr<ID3D12Resource> res;
        uint32_t w = 0, h = 0;
        D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_RENDER_TARGET;
    } post_[kPosts];
    // the picture one view fills: the backbuffer, or an eye's part of it
    uint32_t view_w_ = 0;
    uint32_t view_h_ = 0;
    int eye_ = 0;             // whose targets are drawn: 0 the left eye's and everything's in 2D, 1 the right eye's
    uint64_t tick_ = 0;       // Target::tick
    uint32_t stereo_mode_ = stereo::kOff;  // as last applied
    float convergence_ = 0;   // the distance on the screen now
    bool skip_draw_ = false;  // FillStereoConstants: this draw is left out (the boost lens in the headset)
    bool menu_ = false;       // the frame's 2D covered the whole width: what follows is a menu, not markers
    uint32_t anchor_seen_ = ~0u;  // State::anchor_count when the 2D since began
    uint32_t pieces_since_ = 0;   // small 2D draws since the title last placed a marker
    float anchor_w_ = 0;          // the draw's marker distance, found for the left eye
    std::unique_ptr<leiasr::Weaver> weaver_;
    std::unique_ptr<xr::Output> xr_;
    bool xr_pending_ = false;  // the headset session is still to be opened (not while a relaunch hands over)  // the headset, in stereo::kOpenXR
    ID3D12Resource* weaver_input_ = nullptr;  // post_[kPostPair]'s texture as the weaver last got it
    bool on_3d_display_ = true;
    // the frame's depth buffer and what turns its depth into distance, then the nearest distance read back
    struct NearProbe {
        uint64_t key = 0;  // targets_ key, 0: no scene drawn this frame
        float scale = 0;
        float offset = 0;
        float origin = 0;  // how far the model was that gave them: the nearest rounds best
        ComPtr<ID3D12Resource> target;
        D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_RENDER_TARGET;
        ComPtr<ID3D12Resource> rb;
        const uint8_t* map = nullptr;
        uint64_t fence[kFrames] = {};
        float nearest = 0;  // 0: nothing close
    } near_;
    // the geometry of the draw being made, shared by the eyes
    struct Geometry {
        uint64_t fence = ~0ull;  // fence_value_ when uploaded: a submit since then took the upload ring back
        D3D12_VERTEX_BUFFER_VIEW vbv[16];
        D3D12_INDEX_BUFFER_VIEW ibv;
    } geometry_;
    D3D12_BOX frame_box_{};               // the frame's rectangle in the backbuffer, BlitFrame's last
    ComPtr<ID3D12Resource> shot_;         // F12: the frame copied out of the backbuffer, saved at the next present
    uint32_t shot_w_ = 0, shot_h_ = 0;
    // HDR OUTPUT: the window's display, the back buffers asked for and had, the frame and panel drawn first
    HdrWatch hdr_watch_;
    HdrDisplay hdr_;
    bool hdr_want_ = false;
    bool hdr_out_ = false;
    ComPtr<ID3D12Resource> out_[2];
    D3D12_RESOURCE_STATES out_state_[2] = {};
    uint32_t out_w_ = 0;
    uint32_t out_h_ = 0;
    float scale_ = 1.0f;
    // surfaces locked without a wait: copies in flight, the newest finished one goes to guest memory
    struct Late {
        ComPtr<ID3D12Resource> rb[kFrames];
        ComPtr<ID3D12Resource> down;
        D3D12_RESOURCE_STATES down_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
        uint64_t fence[kFrames] = {};
        uint64_t frame[kFrames] = {};
        uint64_t delivered = 0;
        uint32_t gw = 0;
        uint32_t gh = 0;
        uint32_t row_pitch = 0;
        uint32_t next = 0;
    };
    std::unordered_map<uint32_t, Late> late_;
    std::mutex late_lock_;                      // DeliverLate runs on the title's thread
    std::atomic<uint64_t> presents_seen_{0};    // presents_ for DeliverLate
    std::atomic<uint64_t> present_fence_[kFrames + 1] = {};  // by presents_, for WaitGpuFrame
    Assembled asm_;  // kept between draws for its buffers
    // visibility tests: an occlusion query per counted draw, summed into report memory once the GPU is done
    struct Query {
        uint32_t index;
        float samples_per_pixel;  // host samples one console pixel covers
    };
    struct Report {
        uint32_t va;
        std::vector<Query> queries;
        uint64_t fence;
    };
    ComPtr<ID3D12QueryHeap> query_heap_;
    ComPtr<ID3D12Resource> query_rb_;
    const uint64_t* query_counts_ = nullptr;
    uint32_t query_next_ = 0;
    std::vector<Query> counted_;  // since the last ClearReport
    std::deque<Report> reports_;
    bool tearing_ = false;
    uint64_t presents_ = 0;
    double fps_ = 0;
    std::chrono::steady_clock::time_point fps_t_ = std::chrono::steady_clock::now();
    uint64_t fps_n_ = 0;
};

// Under Proton/Wine (Steam Deck, Linux) the shader compiler is Wine's own d3dcompiler_47 unless Microsoft's sits
// beside the exe, and Wine's fails on these shaders (black screen). Log which one loaded; Wine's version or null.
static const char* WineVersion() {
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    auto get = ntdll ? reinterpret_cast<const char* (*)()>(GetProcAddress(ntdll, "wine_get_version")) : nullptr;
    return get ? get() : nullptr;
}

static void LogShaderCompiler() {
    wchar_t path[MAX_PATH] = L"?";
    if (HMODULE m = GetModuleHandleW(L"d3dcompiler_47.dll")) GetModuleFileNameW(m, path, MAX_PATH);
    std::u8string u = std::filesystem::path(path).u8string();
    const char* wine = WineVersion();
    LOGR("d3d12: shader compiler %s%s%s", reinterpret_cast<const char*>(u.c_str()), wine ? ", Wine " : "",
         wine ? wine : "");
}

// once, under Wine only: say how to get a shader compiler that works instead of leaving a black screen
static void WarnShaderCompilerUnderWine() {
    static std::atomic<bool> warned{false};
    if (!WineVersion() || warned.exchange(true)) return;
    // no owner window: the window's thread may be waiting on this one
    MessageBoxW(nullptr,
                L"Shaders could not be compiled, so the screen may stay black.\n\n"
                L"Under Proton or Wine (Steam Deck, Linux) the game needs Microsoft's d3dcompiler_47.dll beside "
                L"the game's exe (it comes in the release zip: re-extract it if it is missing), or install "
                L"d3dcompiler_47 into the game's prefix with Protontricks.",
                app::kGame.short_title, MB_ICONWARNING | MB_TOPMOST);
}

bool D3D12Backend::Init(uint32_t width, uint32_t height) {
    g_reversed_depth = true;
    guest_w_ = width;
    guest_h_ = height;
    HWND hwnd = static_cast<HWND>(app::Window());
    if (!CreateDevice()) return false;
    if (!CreateSwapChain(hwnd)) return false;
    CreateHeaps();
    CreateBackBufferViews();
    if (!CreateRootSignature()) return false;
    CreateFrames();
    CreateGammaLut();
    {
        // a renderer swapped in starts while the window thread runs ImGui
        std::lock_guard lock(app::UiLock());
        // drawn twice a frame in stereoscopic 3D, each time from buffers of its own
        ready_ = ImGui_ImplDX12_Init(dev_.Get(), kFrames * 2, DXGI_FORMAT_B8G8R8A8_UNORM, ui_heap_.Get(),
                                     ui_heap_->GetCPUDescriptorHandleForHeapStart(),
                                     ui_heap_->GetGPUDescriptorHandleForHeapStart());
    }
    LoadSettings();
    LogShaderCompiler();
    Begin();
    if (hooks_) hooks_->Reset(*this);
    LOGI("d3d12: %ux%u guest, %ux%u window, render scale %.3f", width, height, bb_w_, bb_h_, scale_);
    return true;
}

// another renderer may take the window next: the GPU finishes and ImGui lets go first
D3D12Backend::~D3D12Backend() {
    DropBuilds();
    if (ready_) {
        Flush();
        std::lock_guard lock(app::UiLock());
        ImGui_ImplDX12_Shutdown();
    }
    if (event_) CloseHandle(event_);
}

bool D3D12Backend::CreateDevice() {
    if (GetEnvironmentVariableW(L"XBE_D3D12_DEBUG", nullptr, 0)) {
        ComPtr<ID3D12Debug> dbg;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) dbg->EnableDebugLayer();
    }
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_)))) return false;
    // dedicated GPU first on hybrid laptops
    ComPtr<IDXGIFactory6> f6;
    ComPtr<IDXGIAdapter1> adapter;
    if (SUCCEEDED(factory_.As(&f6))) {
        f6->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
    }
    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_))) &&
        FAILED(D3D12CreateDevice((adapter = nullptr).Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_)))) {
        LOGE("d3d12: no device");
        return false;
    }
    DXGI_ADAPTER_DESC1 ad{};
    if (adapter) adapter->GetDesc1(&ad);
    LOGR("D3D12 adapter: %ls", adapter ? ad.Description : L"default");
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_));
    ComPtr<IDXGIFactory5> f5;
    BOOL tear = FALSE;
    if (SUCCEEDED(factory_.As(&f5))) f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tear, sizeof(tear));
    tearing_ = tear;
    return true;
}

bool D3D12Backend::CreateSwapChain(HWND hwnd) {
    RECT rc;
    GetClientRect(hwnd, &rc);
    bb_w_ = std::max<LONG>(rc.right - rc.left, 1);
    bb_h_ = std::max<LONG>(rc.bottom - rc.top, 1);
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = bb_w_;
    sd.Height = bb_h_;
    sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = kFrames;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    ComPtr<IDXGISwapChain1> sc1;
    if (FAILED(factory_->CreateSwapChainForHwnd(queue_.Get(), hwnd, &sd, nullptr, nullptr, &sc1))) {
        LOGE("d3d12: no swap chain");
        return false;
    }
    factory_->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    sc1.As(&swap_);
    return true;
}

uint32_t D3D12Backend::CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE t, uint32_t n, bool visible,
                                  ComPtr<ID3D12DescriptorHeap>& out) {
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = t;
    hd.NumDescriptors = n;
    hd.Flags = visible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&out));
    return dev_->GetDescriptorHandleIncrementSize(t);
}

void D3D12Backend::CreateBackBufferViews() {
    for (int i = 0; i < kFrames; i++) {
        swap_->GetBuffer(i, IID_PPV_ARGS(&bb_[i]));
        dev_->CreateRenderTargetView(bb_[i].Get(), nullptr, Cpu(rtv_heap_.Get(), kRtvCount + i, rtv_inc_));
    }
}

void D3D12Backend::CreateHeaps() {
    srv_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSrvCount, true, srv_heap_);
    smp_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, kSamplerCount, true, smp_heap_);
    static_assert(kOutRtv >= kRtvCount + kFrames);
    rtv_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kOutRtv + 2, false, rtv_heap_);
    dsv_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, kDsvCount, false, dsv_heap_);
    CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true, ui_heap_);
    for (uint32_t i = kRtvCount; i-- > 0;) free_rtv_.push_back(i);
    for (uint32_t i = kDsvCount; i-- > 0;) free_dsv_.push_back(i);
}

bool D3D12Backend::CreateRootSignature() {
    D3D12_DESCRIPTOR_RANGE ranges[2] = {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = 4;
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    ranges[1].NumDescriptors = 4;
    D3D12_ROOT_PARAMETER params[4] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[1].Descriptor.ShaderRegister = 1;
    for (int i = 0; i < 2; i++) {
        params[2 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2 + i].DescriptorTable.NumDescriptorRanges = 1;
        params[2 + i].DescriptorTable.pDescriptorRanges = &ranges[i];
        params[2 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    }
    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 4;
    rsd.pParameters = params;
    rsd.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    ComPtr<ID3DBlob> rs;
    ComPtr<ID3DBlob> err;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs, &err))) return false;
    dev_->CreateRootSignature(0, rs->GetBufferPointer(), rs->GetBufferSize(), IID_PPV_ARGS(&root_));
    return true;
}

void D3D12Backend::CreateFrames() {
    for (auto& f : frames_) {
        dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&f.alloc));
        dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&f.alloc_right));
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
        D3D12_RESOURCE_DESC bd = BufferDesc(kUploadSize);
        dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                      IID_PPV_ARGS(&f.upload));
        f.upload->Map(0, nullptr, reinterpret_cast<void**>(&f.map));
    }
    dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_));
    event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, frames_[0].alloc.Get(), nullptr, IID_PPV_ARGS(&cl_));
    // without its own list and allocators the right eye is drawn in turn with the left (BatchEyes)
    bool right = std::all_of(std::begin(frames_), std::end(frames_), [](const Frame& f) { return f.alloc_right; });
    if (right && SUCCEEDED(dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, frames_[0].alloc_right.Get(),
                                                   nullptr, IID_PPV_ARGS(&right_cl_))))
        right_cl_->Close();
    else
        right_cl_ = nullptr;
}

// gamma ramp as a 256 x 1 lookup
void D3D12Backend::CreateGammaLut() {
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, 256, 1);
    dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                  IID_PPV_ARGS(&lut_));
}

// the most samples the adapter has for the scene's formats, up to want
uint32_t D3D12Backend::Samples(uint32_t want) {
    uint32_t n = std::clamp(want, 1u, 8u);
    auto has = [&](DXGI_FORMAT f) {
        D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS q{f, n};
        return SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &q, sizeof(q))) &&
               q.NumQualityLevels;
    };
    while (n > 1 && !(has(kBgra) && has(kDepthFormat))) n--;
    LOGR("MSAA: %ux (asked %u)", n, want);
    return n;
}

void D3D12Backend::LoadSettings() {
    scale_ = app::RenderScale(guest_h_);
    msaa_set_ = app::Get().msaa;
    msaa_ = Samples(msaa_set_);
    texturedumper::Update();
    hooks_ = g_render_hooks.get();
    if (hooks_) hooks_->Settings();
}

void D3D12Backend::Begin() {
    ID3D12DescriptorHeap* heaps[] = {srv_heap_.Get(), smp_heap_.Get()};
    cl_->SetDescriptorHeaps(2, heaps);
    cl_->SetGraphicsRootSignature(root_.Get());
    bound_rt_ = bound_ds_ = nullptr;
    binds_ = {};
}

void D3D12Backend::Submit(bool wait) {
    assert(!recording_right_ && "a submit from inside the right eye's draw: the lists are swapped");
    FlushRightEye();
    last_vsc_gpu_ = 0;
    last_dc_gpu_ = 0;
    cl_->Close();
    ID3D12CommandList* lists[] = {cl_.Get()};
    queue_->ExecuteCommandLists(1, lists);
    queue_->Signal(fence_.Get(), ++fence_value_);
    Frame& f = CurrentFrame();
    f.fence = fence_value_;
    if (wait) {
        WaitFence(fence_value_);
        f.alloc->Reset();
        if (right_cl_) f.alloc_right->Reset();
        f.garbage.clear();
        f.used = 0;
        f.srv = 0;
        view_sets_.clear();
        cl_->Reset(f.alloc.Get(), nullptr);
        Begin();
    }
}

// the GPU is idle after it: every report asked for so far is written, as a title waiting on one expects
void D3D12Backend::Flush() {
    Submit(true);
    DeliverReports();
}

void D3D12Backend::WaitFence(uint64_t value) {
    fence_->SetEventOnCompletion(value, event_);
    WaitForSingleObject(event_, INFINITE);
}

void D3D12Backend::SetFullViewport(uint32_t w, uint32_t h) {
    D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    D3D12_RECT scissor{0, 0, LONG(w), LONG(h)};
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &scissor);
    binds_ = {};
}

// one w x h colour target for a Blit, the draw's bound targets forgotten
void D3D12Backend::SetBlitTarget(D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t w, uint32_t h) {
    cl_->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    SetFullViewport(w, h);
}

D3D12Backend::Alloc D3D12Backend::Upload(uint64_t size, uint64_t align) {
    Frame& f = CurrentFrame();
    g_perf.upload += size;
    uint64_t o = (f.used + align - 1) & ~(align - 1);
    if (o + size <= kUploadSize) {
        f.used = o + size;
        return {f.upload.Get(), o, f.map + o, f.upload->GetGPUVirtualAddress() + o};
    }
    // too big for the ring: a buffer of its own, released with the frame
    g_perf.overflow++;
    ComPtr<ID3D12Resource> r;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
    constexpr uint64_t kOwnAlign = 0x10000;  // a committed buffer's size granularity
    D3D12_RESOURCE_DESC bd = BufferDesc((size + kOwnAlign - 1) & ~(kOwnAlign - 1));
    dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                  IID_PPV_ARGS(&r));
    uint8_t* p = nullptr;
    r->Map(0, nullptr, reinterpret_cast<void**>(&p));
    f.garbage.push_back(r);
    return {r.Get(), 0, p, r->GetGPUVirtualAddress()};
}

uint32_t D3D12Backend::AllocSrvSlots(uint32_t n) {
    Frame& f = CurrentFrame();
    const uint32_t per = kSrvCount / kFrames;
    if (f.srv + n > per) {
        LOG_FIRST(4, "d3d12: descriptor ring wrapped within a frame");
        f.srv = 0;
        view_sets_.clear();
    }
    uint32_t i = uint32_t(frame_ % kFrames) * per + f.srv;
    f.srv += n;
    return i;
}

void D3D12Backend::Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want) {
    if (cur == want) return;
    // the right eye's waiting draws expect the state they were recorded in, whether the new one writes or reads
    if (!recording_right_) FlushRightEye();
    g_perf.barriers[eye_ ? 1 : 0]++;
    if ((cur | want) & (D3D12_RESOURCE_STATE_DEPTH_WRITE | D3D12_RESOURCE_STATE_DEPTH_READ)) g_perf.depth_barriers++;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = cur;
    b.Transition.StateAfter = want;
    cl_->ResourceBarrier(1, &b);
    cur = want;
}

// a resized target gives back its view and its resources
void D3D12Backend::ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it) {
    if (bound_rt_ == &it->second || bound_ds_ == &it->second) bound_rt_ = bound_ds_ = nullptr;
    if (right_rt_ == &it->second || right_ds_ == &it->second) right_rt_ = right_ds_ = nullptr;
    (it->second.depth ? free_dsv_ : free_rtv_).push_back(it->second.view);
    CurrentFrame().garbage.push_back(it->second.res);
    if (it->second.fb) CurrentFrame().garbage.push_back(it->second.fb);
    targets_.erase(it);
}

// the host texture of a new target, at render scale or the hooks'
bool D3D12Backend::CreateTargetResource(Target& t, const Surface& s) {
    float sc = scale_;
    // the scene, its depth and the colour surfaces drawn with that depth; the title's own maps stay as they are
    if (t.gw == guest_w_ && t.gh == guest_h_) t.samples = msaa_;
    if (hooks_) hooks_->MakeTarget(s, t.depth, t.gw, t.gh, sc, t.samples, t.fmt);
    t.w = std::max(1u, uint32_t(std::lround(t.gw * sc)));
    t.h = std::max(1u, uint32_t(std::lround(t.gh * sc)));
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_UNKNOWN, t.w, t.h);
    td.SampleDesc.Count = t.samples;
    D3D12_CLEAR_VALUE cv{};
    if (t.depth) {
        td.Format = kDepthTypeless;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        cv.Format = kDepthFormat;
        cv.DepthStencil.Depth = kDepthFar;
        t.state = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    } else {
        td.Format = t.fmt;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        cv.Format = td.Format;
        t.state = D3D12_RESOURCE_STATE_RENDER_TARGET;
    }
    return SUCCEEDED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, t.state, &cv,
                                                   IID_PPV_ARGS(&t.res)));
}

// a view from the free pool, cleared; false when the pool is empty
bool D3D12Backend::CreateTargetView(Target& t) {
    auto& pool = t.depth ? free_dsv_ : free_rtv_;
    if (pool.empty()) return false;
    t.view = pool.back();
    pool.pop_back();
    if (t.depth) {
        D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = kDepthFormat;
        dv.ViewDimension = t.samples > 1 ? D3D12_DSV_DIMENSION_TEXTURE2DMS : D3D12_DSV_DIMENSION_TEXTURE2D;
        dev_->CreateDepthStencilView(t.res.Get(), &dv, Cpu(dsv_heap_.Get(), t.view, dsv_inc_));
        cl_->ClearDepthStencilView(Cpu(dsv_heap_.Get(), t.view, dsv_inc_),
                                   D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, kDepthFar, 0, 0, nullptr);
    } else {
        dev_->CreateRenderTargetView(t.res.Get(), nullptr, Cpu(rtv_heap_.Get(), t.view, rtv_inc_));
        float black[4] = {0, 0, 0, 0};
        cl_->ClearRenderTargetView(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), black, 0, nullptr);
    }
    return true;
}

// a smaller depth surface laid on the depth buffer's memory is a target of its own
uint64_t D3D12Backend::SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const {
    uint64_t key = TargetMapKey(data, depth) | (eye_ ? kKeyRightEye : 0);
    bool small_depth = depth && (gw != guest_w_ || gh != guest_h_);
    if (!small_depth) return key;
    return key | uint64_t(gw) << kKeyWidthShift | uint64_t(gh) << kKeyHeightShift;
}

// alt: the hooks' bits of the key
D3D12Backend::TargetSlot D3D12Backend::FindTargetSlot(const Surface& s, bool depth, uint64_t alt) {
    TargetSlot slot;
    slot.data = mem::VirtualFromPhysical(s.data);
    SurfaceSize(s, slot.gw, slot.gh);
    slot.key = SizedTargetKey(slot.data, depth, slot.gw, slot.gh) | alt;
    slot.it = targets_.find(slot.key);
    slot.sized = slot.it != targets_.end() && slot.it->second.gw == slot.gw && slot.it->second.gh == slot.gh;
    return slot;
}

// the surface's target at its size, null when there is none
Target* D3D12Backend::FindTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint64_t alt = 0;
    if (hooks_ && !hooks_->TargetKey(s, depth, alt)) return nullptr;
    TargetSlot slot = FindTargetSlot(s, depth, alt);
    if (!slot.sized) {
        // the right eye's is made from the left eye's the first time it is asked for
        if (eye_ && targets_.count(slot.key & ~kKeyRightEye)) return EnsureTarget(s, depth);
        return nullptr;
    }
    UpdateTargetUsed(slot.data);
    return &slot.it->second;
}

// the right eye's colour target at an address, null when there is none
Target* D3D12Backend::RightEyeOf(uint32_t data) {
    auto it = targets_.find(TargetMapKey(data, false) | kKeyRightEye);
    return it == targets_.end() ? nullptr : &it->second;
}

// the target a texture reads, for the right eye its own unless only one was drawn since: a shadow map serves both
std::unordered_map<uint64_t, Target>::iterator D3D12Backend::FindSampled(uint64_t key) {
    auto it = targets_.find(key);
    if (!(key & kKeyRightEye)) return it;
    auto left = targets_.find(key & ~kKeyRightEye);
    if (left == targets_.end()) return it;
    return it == targets_.end() || left->second.tick > it->second.tick ? left : it;
}

// a new right eye's target starts as the left eye's picture, whatever was drawn before it was needed
void D3D12Backend::CopyLeftEye(uint64_t key, Target& right) {
    auto it = targets_.find(key & ~kKeyRightEye);
    if (it == targets_.end()) return;
    Target& left = it->second;
    if (left.w != right.w || left.h != right.h || left.fmt != right.fmt) return;
    Transition(left.res.Get(), left.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(right.res.Get(), right.state, D3D12_RESOURCE_STATE_COPY_DEST);
    cl_->CopyResource(right.res.Get(), left.res.Get());
    right.drawn = left.drawn;
    right.range = left.range;
    right.tick = ++tick_;
    bound_rt_ = bound_ds_ = nullptr;
}

// the surface's target, made again at its size when that changed
Target* D3D12Backend::EnsureTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint64_t alt = 0;
    if (hooks_ && !hooks_->TargetKey(s, depth, alt)) return nullptr;
    TargetSlot slot = FindTargetSlot(s, depth, alt);
    UpdateTargetUsed(slot.data);
    if (slot.sized) return &slot.it->second;
    if (slot.it != targets_.end()) ReleaseTarget(slot.it);
    Target t;
    t.depth = depth;
    t.gw = slot.gw;
    t.gh = slot.gh;
    if (!CreateTargetResource(t, s)) return nullptr;
    g_perf.targets++;
    // an empty pool drops the new resource with t
    if (!CreateTargetView(t)) return nullptr;
    t.data = slot.data;
    t.bytes = GuestPitch(slot.gw) * slot.gh;
    if (depth) t.bytes = slot.gw * slot.gh * 4;
    t.epoch = DirtyEpoch(slot.data);
    t.sig = MemSig(slot.data, t.bytes);
    auto& ref = targets_[slot.key] = std::move(t);
    if (eye_) CopyLeftEye(slot.key, ref);
    return &ref;
}

void D3D12Backend::UpdateTargetUsed(uint32_t data) {
    for (const UsedTarget& u : recent_used_) {
        if (u.data == data && u.frame == frame_) return;
    }
    target_used_[data] = frame_;
    recent_used_[recent_used_next_++ % recent_used_.size()] = {data, frame_};
}

// the memory holds the GPU's depth until the next lock of it
void D3D12Backend::LatchDepthWrite(Target& t) {
    t.written = ++writes_;
    t.epoch = DirtyMarks();
}

bool D3D12Backend::BindTargets(const State& s) {
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = s.rs[kRsZEnable] || s.rs[kRsStencilEnable] ? EnsureTarget(s.zs, true) : nullptr;
    if (rt && ds && (rt->w != ds->w || rt->h != ds->h || rt->samples != ds->samples)) ds = nullptr;
    if (!rt && !ds) return false;
    if (rt) {
        if (LatchTargetWrite(write_latch_, *rt)) UploadTarget(*rt, s.rt);
        Transition(rt->res.Get(), rt->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        rt->drawn = true;
        rt->tick = ++tick_;
        rt->written = ++writes_;
    }
    if (ds) {
        Transition(ds->res.Get(), ds->state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        ds->drawn = true;
        ds->tick = ++tick_;
    }
    if (rt != bound_rt_ || ds != bound_ds_) {
        D3D12_CPU_DESCRIPTOR_HANDLE rh = rt ? Cpu(rtv_heap_.Get(), rt->view, rtv_inc_) : D3D12_CPU_DESCRIPTOR_HANDLE{};
        D3D12_CPU_DESCRIPTOR_HANDLE dh = ds ? Cpu(dsv_heap_.Get(), ds->view, dsv_inc_) : D3D12_CPU_DESCRIPTOR_HANDLE{};
        cl_->OMSetRenderTargets(rt ? 1 : 0, rt ? &rh : nullptr, FALSE, ds ? &dh : nullptr);
        g_perf.rebinds++;
        bound_rt_ = rt;
        bound_ds_ = ds;
    }
    return true;
}

constexpr uint64_t kDepthCopyKey = ~0ull;  // DepthPass' pipelines in blit_psos_

// DepthPass' pipeline, kept in blit_psos_: writes depth only, always passing; null when it can't be made
ID3D12PipelineState* D3D12Backend::EnsureDepthCopyPipeline(bool ms_src, uint32_t samples) {
    auto& pso = blit_psos_[kDepthCopyKey ^ (uint64_t(samples) << 1 | uint64_t(ms_src))];
    if (pso) return pso.Get();
    std::string hlsl = ms_src ? Multisampled(kDepthHlsl) : kDepthHlsl;
    uint64_t h;
    ID3DBlob* vs = Compile(hlsl, "vs", "vs_5_0", h);
    ID3DBlob* ps = Compile(hlsl, "psmain", "ps_5_0", h);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC p{};
    p.pRootSignature = root_.Get();
    p.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    p.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
    p.SampleMask = UINT_MAX;
    p.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    p.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    p.RasterizerState.DepthClipEnable = TRUE;
    p.DepthStencilState.DepthEnable = TRUE;
    p.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    p.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    p.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    p.DSVFormat = kDepthFormat;
    p.SampleDesc.Count = samples;
    if (FAILED(dev_->CreateGraphicsPipelineState(&p, IID_PPV_ARGS(&pso)))) return nullptr;
    return pso.Get();
}

// src's depth, multisampled when ms, drawn over the whole depth view dsv
bool D3D12Backend::DepthPass(ID3D12Resource* src, bool ms, D3D12_CPU_DESCRIPTOR_HANDLE dsv, uint32_t w, uint32_t h,
                             uint32_t samples) {
    ID3D12PipelineState* pso = EnsureDepthCopyPipeline(ms, samples);
    if (!pso) return false;
    cl_->OMSetRenderTargets(0, nullptr, FALSE, &dsv);
    bound_rt_ = bound_ds_ = nullptr;
    SetFullViewport(w, h);
    uint32_t slot = AllocSrvSlots(1);
    D3D12_SHADER_RESOURCE_VIEW_DESC sv = DepthViewDesc(ms);
    dev_->CreateShaderResourceView(src, &sv, Cpu(srv_heap_.Get(), slot, srv_inc_));
    Alloc cb = Upload(256, 256);
    DrawFullScreen(pso, cb.gpu, slot);
    return true;
}

// a depth buffer drawn as colour into another depth buffer's memory: copied as depth
bool D3D12Backend::DepthCopy(const State& s) {
    TextureDesc d;
    if (!s.rt.header || !s.textures[0] || !Describe(s.textures[0], d) || Format(d.format).depth || d.cube ||
        d.depth != 1) {
        return false;
    }
    auto si = targets_.find(SizedTargetKey(d.data, true, d.width, d.height));
    if (si == targets_.end()) return false;
    Target& src = si->second;
    uint32_t gw;
    uint32_t gh;
    SurfaceSize(s.rt, gw, gh);
    // titles shrink a shadow map this way for their light shafts: kept as depth and drawn as colour
    bool shrunk = PlainCopy(s) && (gw != guest_w_ || gh != guest_h_);
    Target* made = shrunk ? EnsureTarget(s.rt, true) : FindTarget(s.rt, true);
    if (!made || made == &src) return false;
    Target& dst = *made;
    Readable from = ReadableResource(src);
    if (!from.res) return false;
    FlushRightEye();  // they may still have to draw the source, which can be in its state already
    if (cap_.file && !eye_) fprintf(cap_.file, "%04u depth copy %08X to %08X\n", cap_.i++, src.data, dst.data);
    Transition(from.res, *from.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(dst.res.Get(), dst.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    D3D12_CPU_DESCRIPTOR_HANDLE dsv = Cpu(dsv_heap_.Get(), dst.view, dsv_inc_);
    if (!DepthPass(from.res, false, dsv, dst.w, dst.h, dst.samples)) return false;
    dst.drawn = true;
    dst.tick = ++tick_;
    LatchDepthWrite(dst);
    return !shrunk;
}

// BGRA pixels into a new w x h texture, left as a shader resource
ComPtr<ID3D12Resource> D3D12Backend::CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w,
                                                        uint32_t h) {
    ComPtr<ID3D12Resource> tex;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, w, h);
    dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                  IID_PPV_ARGS(&tex));
    uint32_t row = UploadPitch(w * 4);
    Alloc a = Upload(uint64_t(row) * h, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    for (uint32_t y = 0; y < h; y++) std::memcpy(a.cpu + size_t(y) * row, &px[size_t(y) * pitch], w * 4);
    D3D12_TEXTURE_COPY_LOCATION dst{tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION src{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    src.PlacedFootprint.Offset = a.off;
    src.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, w, h, 1, row};
    cl_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(tex.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return tex;
}

// CPU pixels of a color surface into its host target, scaled
void D3D12Backend::UploadTarget(Target& t, const Surface& s) {
    g_perf.rtups++;
    TextureDesc d;
    if (!Describe(s.header, d) || Format(d.format).depth) return;
    std::vector<uint8_t> px;
    uint32_t pitch;
    // after a Sync only the pixels the CPU changed go over the picture, which stays at render scale
    bool over = !t.drawn && d.width == t.gw && d.height == t.gh && t.read.size() == size_t(t.gw) * t.gh * 4;
    if (over) {
        LOG_FIRST(4, "d3d12: CPU pixels drawn over target %08X", t.data);
        pitch = t.gw * 4;
        px = LatchCpuChanges(t);
    } else {
        DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), nullptr, px, pitch);
    }
    // the display kept through a relaunch comes back as the host drew it
    uint32_t w = d.width;
    uint32_t h = d.height;
    const void* pixels = kernel::HostPtr(d.data);
    const kernel::HostPicture* kept = d.linear ? kernel::KeptHostDisplay(pixels, d.pitch, w, h) : nullptr;
    if (kept) {
        px = kept->px;
        w = kept->w;
        h = kept->h;
        pitch = w * 4;
        over = false;
    }
    ComPtr<ID3D12Resource> tex = CreatePixelTexture(px, pitch, w, h);
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    SetBlitTarget(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), t.w, t.h);
    float uv[4] = {0, 0, 1, 1};
    float mul = 1 / t.range;
    Blit(tex.Get(), kBgra, uv, {.alpha = true, .mul = mul, .rtv = t.fmt, .over = over}, t.samples);
    CurrentFrame().garbage.push_back(tex);
    t.epoch = DirtyEpoch(t.data);
    t.sig = MemSig(t.data, t.bytes);
}

// samplers_ key of the full screen passes' samplers, apart from the stage samplers' hashed keys
constexpr uint64_t kBlitSamplerKey = 0xB117;

// four clamp samplers: linear at slot 0, point at slots 1 to 3
uint32_t D3D12Backend::EnsureBlitSamplers() {
    uint64_t key = kBlitSamplerKey;
    auto it = samplers_.find(key);
    uint32_t si;
    if (it == samplers_.end()) {
        if (smp_used_ + 4 > kSamplerCount) {
            samplers_.clear();
            smp_used_ = 0;
        }
        si = smp_used_;
        smp_used_ += 4;
        for (int i = 0; i < 4; i++) {
            D3D12_SAMPLER_DESC sd{};
            sd.Filter = i == 0 ? D3D12_FILTER_MIN_MAG_MIP_LINEAR : D3D12_FILTER_MIN_MAG_MIP_POINT;
            sd.AddressU = sd.AddressV = sd.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            sd.MaxLOD = D3D12_FLOAT32_MAX;
            dev_->CreateSampler(&sd, Cpu(smp_heap_.Get(), si + i, smp_inc_));
        }
        samplers_[key] = si;
    } else {
        si = it->second;
    }
    return si;
}

// the full screen triangle: cb at b0 and b1, views at srv_slot; without a sampler slot EnsureBlitSamplers gives it
void D3D12Backend::DrawFullScreen(ID3D12PipelineState* pso, D3D12_GPU_VIRTUAL_ADDRESS cb, uint32_t srv_slot,
                                  std::optional<uint32_t> sampler_slot) {
    binds_ = {};
    cl_->SetPipelineState(pso);
    cl_->SetGraphicsRootConstantBufferView(0, cb);
    cl_->SetGraphicsRootConstantBufferView(1, cb);
    cl_->SetGraphicsRootDescriptorTable(2, Gpu(srv_heap_.Get(), srv_slot, srv_inc_));
    // without a slot the passes take the blit samplers, looked up at this point as they always were
    uint32_t si = sampler_slot ? *sampler_slot : EnsureBlitSamplers();
    cl_->SetGraphicsRootDescriptorTable(3, Gpu(smp_heap_.Get(), si, smp_inc_));
    cl_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    cl_->DrawInstanced(3, 1, 0, 0);
}

// samples: those of the bound target
void D3D12Backend::Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], const BlitOptions& o,
                        uint32_t samples) {
    uint32_t slot = AllocSrvSlots(2);
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = fmt;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2D.MipLevels = 1;
    dev_->CreateShaderResourceView(src, &sv, Cpu(srv_heap_.Get(), slot, srv_inc_));
    sv.Format = kBgra;
    dev_->CreateShaderResourceView(lut_.Get(), &sv, Cpu(srv_heap_.Get(), slot + 1, srv_inc_));
    uint32_t si = EnsureBlitSamplers();
    Alloc cb = Upload(256, 256);
    D3D12_RESOURCE_DESC sd = src->GetDesc();
    float c[24] = {uvrect[0], uvrect[1], uvrect[2], uvrect[3],
                   o.gamma ? 1.0f : 0.0f, o.alpha ? 1.0f : 0.0f, float(o.taps), o.mul,
                   o.fxaa ? 1.0f : 0.0f, 1.0f / float(sd.Width), 1.0f / float(sd.Height), 0.0f};
    if (o.colour) std::memcpy(c + 12, o.colour, 12 * sizeof(float));  // kBlitHlsl12's COLOUR rows
    std::memcpy(cb.cpu, c, sizeof(c));
    DrawFullScreen(EnsureBlitPipeline(o, samples), cb.gpu, slot, si);
}

// on this thread
ID3DBlob* D3D12Backend::Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash) {
    hash = shaders_.Register(src, entry, profile);
    return shaders_.Code(hash);
}

// a full screen pass's pipeline: solid, no culling, one target, writing all channels; callers set the blend
D3D12_GRAPHICS_PIPELINE_STATE_DESC D3D12Backend::FullScreenPipelineDesc(ID3DBlob* vs, ID3DBlob* ps, DXGI_FORMAT rtv,
                                                                        uint32_t samples) const {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    d.pRootSignature = root_.Get();
    d.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    d.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
    d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.RasterizerState.DepthClipEnable = TRUE;
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = 1;
    d.RTVFormats[0] = rtv;
    d.SampleDesc.Count = samples;
    return d;
}

ID3D12PipelineState* D3D12Backend::EnsureBlitPipeline(const BlitOptions& o, uint32_t samples) {
    uint64_t flags = uint64_t(o.over) | uint64_t(o.colour != nullptr) << 1;
    auto& pso = blit_psos_[uint64_t(o.rtv) | flags << 32 | uint64_t(samples) << 40];
    if (pso) return pso.Get();
    uint64_t h;
    const char* hlsl = o.colour ? BlitColourHlsl12() : kBlitHlsl12;
    ID3DBlob* vs = Compile(hlsl, "vs", "vs_5_0", h);
    ID3DBlob* ps = Compile(hlsl, "psmain", "ps_5_0", h);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, o.rtv, samples);
    if (o.over) {
        auto& blend = d.BlendState.RenderTarget[0];
        // premultiplied colour, the target keeps its alpha
        blend.BlendEnable = TRUE;
        blend.SrcBlend = D3D12_BLEND_ONE;
        blend.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        blend.SrcBlendAlpha = D3D12_BLEND_ZERO;
        blend.DestBlendAlpha = D3D12_BLEND_ONE;
        blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }
    dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso));
    return pso.Get();
}

Picture* D3D12Backend::MakePicture(uint32_t w, uint32_t h, DXGI_FORMAT fmt, const void* pixels, uint32_t pitch) {
    if (free_rtv_.empty()) return nullptr;
    auto p = std::make_unique<Pic>();
    p->w = w;
    p->h = h;
    p->fmt = fmt;
    p->state = &p->own_state;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(fmt, w, h);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, p->own_state, nullptr,
                                             IID_PPV_ARGS(&p->own)))) {
        return nullptr;
    }
    p->res = p->own.Get();
    p->view = free_rtv_.back();
    free_rtv_.pop_back();
    dev_->CreateRenderTargetView(p->res, nullptr, Cpu(rtv_heap_.Get(), p->view, rtv_inc_));
    FillPicture(*p, pixels, pitch);
    pictures_.push_back(std::move(p));
    return pictures_.back().get();
}

// pixels, or black without any
void D3D12Backend::FillPicture(Pic& p, const void* pixels, uint32_t pitch) {
    if (!pixels) {
        Transition(p.res, *p.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        float black[4] = {0, 0, 0, 0};
        cl_->ClearRenderTargetView(Cpu(rtv_heap_.Get(), p.view, rtv_inc_), black, 0, nullptr);
        return;
    }
    uint32_t bytes = p.w * TexelBytes(p.fmt);
    uint32_t row = UploadPitch(bytes);
    Alloc a = Upload(uint64_t(row) * p.h, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    const auto* from = static_cast<const uint8_t*>(pixels);
    for (uint32_t y = 0; y < p.h; y++) std::memcpy(a.cpu + size_t(y) * row, from + size_t(y) * pitch, bytes);
    D3D12_TEXTURE_COPY_LOCATION dst{p.res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION src{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    src.PlacedFootprint.Offset = a.off;
    src.PlacedFootprint.Footprint = {p.fmt, p.w, p.h, 1, row};
    cl_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
}

void D3D12Backend::ReleasePicture(Picture* p) {
    auto it = std::find_if(pictures_.begin(), pictures_.end(), [&](const auto& o) { return o.get() == p; });
    if (it == pictures_.end()) return;
    free_rtv_.push_back((*it)->view);
    Release(std::move((*it)->own));
    for (auto& t : (*it)->texel) Release(std::move(t));
    pictures_.erase(it);
}

void D3D12Backend::ReleasePictures() {
    stencil_ = nullptr;
    while (!pictures_.empty()) ReleasePicture(pictures_.back().get());
}

Picture* D3D12Backend::Lend(ID3D12Resource* res, D3D12_RESOURCE_STATES* state, const Target& t) {
    if (!res) return nullptr;
    Pic& p = lent_.emplace_back();
    p.w = t.w;
    p.h = t.h;
    p.fmt = t.depth ? kDepthRead : t.fmt;
    p.res = res;
    p.state = state;
    return &p;
}

Picture* D3D12Backend::ReadTarget(TargetBase& base) {
    Target& t = static_cast<Target&>(base);
    Readable r = ReadableResource(t);
    return Lend(r.res, r.state, t);
}

Picture* D3D12Backend::CopyTarget(TargetBase& base) {
    Target& t = static_cast<Target&>(base);
    return Lend(Feedback(t), &t.fb_state, t);
}

// an R8 picture of the target's size, kept for the next call
Picture* D3D12Backend::EnsureStencilPicture(const Target& t) {
    if (stencil_ && (stencil_->w != t.w || stencil_->h != t.h)) {
        ReleasePicture(stencil_);
        stencil_ = nullptr;
    }
    if (!stencil_) stencil_ = MakePicture(t.w, t.h, DXGI_FORMAT_R8_UNORM, nullptr, 0);
    return stencil_;
}

Picture* D3D12Backend::ReadStencil(TargetBase& base) {
    Target& t = static_cast<Target&>(base);
    if (!t.depth || !EnsureStencilPicture(t)) return nullptr;
    bool ms = t.samples > 1;
    Pic src;
    src.fmt = kStencilRead;
    src.res = t.res.Get();
    src.state = &t.state;
    src.samples = t.samples;
    bool ok = RunPass({.hlsl = ms ? kStencilMsHlsl.c_str() : kStencilHlsl, .in = {&src}}, *stencil_);
    // left readable it would pass for copied in Feedback
    if (ms) Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    return ok ? stencil_ : nullptr;
}

bool D3D12Backend::Redraw(const std::string& pixel_hlsl, Picture& out) {
    Pic& to = static_cast<Pic&>(out);
    const Target* bound = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!last_draw_.key || !bound || to.view == kNoView || to.w != bound->w || to.h != bound->h) return false;
    PsoKey k = RedrawKey(*last_draw_.key, to.fmt);
    k.ps = shaders_.Register(pixel_hlsl, "main", "ps_5_0");
    ID3D12PipelineState* pso = EnsurePipeline(k, true);
    if (!pso) return false;
    Transition(to.res, *to.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = Cpu(rtv_heap_.Get(), to.view, rtv_inc_);
    cl_->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    cl_->SetPipelineState(pso);
    binds_.pso = pso;
    DrawGeometry(*last_draw_.geometry);
    // the draw's own targets again, for another Redraw's size check and the next draw
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), bound_rt_ ? bound_rt_->view : 0, rtv_inc_);
    D3D12_CPU_DESCRIPTOR_HANDLE dh = Cpu(dsv_heap_.Get(), bound_ds_ ? bound_ds_->view : 0, dsv_inc_);
    cl_->OMSetRenderTargets(bound_rt_ ? 1 : 0, bound_rt_ ? &rh : nullptr, FALSE, bound_ds_ ? &dh : nullptr);
    return true;
}

bool D3D12Backend::ReadTexel(Picture& picture, uint32_t x, uint32_t y, void* texel) {
    Pic& p = static_cast<Pic&>(picture);
    if (!p.own || x >= p.w || y >= p.h) return false;
    ComPtr<ID3D12Resource>& buffer = p.texel[p.next];
    uint64_t& fence = p.fence[p.next];
    if (fence > fence_->GetCompletedValue()) return false;
    bool got = false;
    if (fence) {
        D3D12_RANGE range{0, TexelBytes(p.fmt)};
        D3D12_RANGE none{0, 0};
        void* from = nullptr;
        got = SUCCEEDED(buffer->Map(0, &range, &from));
        if (got) std::memcpy(texel, from, TexelBytes(p.fmt));
        if (got) buffer->Unmap(0, &none);
        fence = 0;
    }
    if (!buffer) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd = BufferDesc(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                 nullptr, IID_PPV_ARGS(&buffer)))) {
            return got;
        }
    }
    D3D12_TEXTURE_COPY_LOCATION dst{buffer.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint.Footprint = {p.fmt, 1, 1, 1, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT};
    D3D12_TEXTURE_COPY_LOCATION src{p.res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_BOX box{x, y, 0, x + 1, y + 1, 1};
    Transition(p.res, *p.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cl_->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
    fence = fence_value_ + 1;  // the next Submit signals it
    p.next = (p.next + 1) % kFrames;
    return got;
}

// kept in blit_psos_; null when it can't be made
ID3D12PipelineState* D3D12Backend::EnsurePassPipeline(const PassInfo& p, DXGI_FORMAT rtv, uint32_t samples) {
    const uint32_t tail[3] = {uint32_t(rtv), uint32_t(p.blend), samples};
    auto& pso = blit_psos_[Hash(tail, sizeof(tail), PassSourceHash(p))];
    if (pso) return pso.Get();
    uint64_t h;
    ID3DBlob* vs = Compile(p.hlsl, p.vs, "vs_5_0", h);
    ID3DBlob* ps = Compile(p.hlsl, p.ps, "ps_5_0", h);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, rtv, samples);
    auto& b = d.BlendState.RenderTarget[0];
    b.BlendEnable = p.blend != PassBlend::None;
    b.SrcBlend = kPassSrc[size_t(p.blend)];
    b.DestBlend = kPassDest[size_t(p.blend)];
    b.SrcBlendAlpha = D3D12_BLEND_ZERO;
    b.DestBlendAlpha = D3D12_BLEND_ONE;
    b.BlendOp = b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) return nullptr;
    return pso.Get();
}

// into rtv, whose resource the caller made a render target
bool D3D12Backend::DrawPass(const PassInfo& p, D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t w, uint32_t h,
                            DXGI_FORMAT fmt, uint32_t samples) {
    ID3D12PipelineState* pso = EnsurePassPipeline(p, fmt, samples);
    if (!pso) return false;
    uint32_t slot = AllocSrvSlots(4);
    for (uint32_t i = 0; i < 4; i++) {
        const Pic* in = static_cast<const Pic*>(p.in[i]);
        if (in) Transition(in->res, *in->state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        D3D12_SHADER_RESOURCE_VIEW_DESC sv = PictureViewDesc(in);
        dev_->CreateShaderResourceView(in ? in->res : nullptr, &sv, Cpu(srv_heap_.Get(), slot + i, srv_inc_));
    }
    Alloc cb = Upload(kPassBytes, 256);
    if (p.bytes) std::memcpy(cb.cpu, p.constants, std::min(p.bytes, kPassBytes));
    SetBlitTarget(rtv, w, h);
    if (p.rect[2]) {
        D3D12_RECT r{p.rect[0], p.rect[1], p.rect[2], p.rect[3]};
        cl_->RSSetScissorRects(1, &r);
    }
    DrawFullScreen(pso, cb.gpu, slot);
    return true;
}

bool D3D12Backend::RunPass(const PassInfo& p, Picture& out) {
    Pic& to = static_cast<Pic&>(out);
    if (to.view == kNoView) return false;
    Transition(to.res, *to.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    return DrawPass(p, Cpu(rtv_heap_.Get(), to.view, rtv_inc_), to.w, to.h, to.fmt);
}

bool D3D12Backend::RunPass(const PassInfo& p, TargetBase& out) {
    Target& t = static_cast<Target&>(out);
    if (t.depth) return false;
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (!DrawPass(p, Cpu(rtv_heap_.Get(), t.view, rtv_inc_), t.w, t.h, t.fmt, t.samples)) return false;
    t.drawn = true;
    t.written = ++writes_;
    return true;
}

ID3D12Resource* D3D12Backend::Feedback(Target& t) {
    bool ms = t.samples > 1;
    // any write takes a multisampled target out of this state, so in it the last copy still holds
    D3D12_RESOURCE_STATES copied = t.depth ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                                           : D3D12_RESOURCE_STATE_RESOLVE_SOURCE;
    if (t.fb && ms && t.state == copied) {
        Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        return t.fb.Get();
    }
    if (!t.fb) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC td = t.res->GetDesc();
        if (!ms || !t.depth) td.Flags = D3D12_RESOURCE_FLAG_NONE;
        td.SampleDesc.Count = 1;
        td.Alignment = 0;  // the multisampled one is larger
        t.fb_state = ms && t.depth ? D3D12_RESOURCE_STATE_DEPTH_WRITE : D3D12_RESOURCE_STATE_COPY_DEST;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, t.fb_state, nullptr,
                                                 IID_PPV_ARGS(&t.fb)))) {
            return nullptr;
        }
    }
    if (ms && t.depth) {
        if (!CopyDepth(t)) {
            Release(std::move(t.fb));
            return nullptr;
        }
    } else if (ms) {
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
        Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_RESOLVE_DEST);
        cl_->ResolveSubresource(t.fb.Get(), 0, t.res.Get(), 0, t.fmt);
    } else {
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
        Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_COPY_DEST);
        cl_->CopyResource(t.fb.Get(), t.res.Get());
    }
    Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return t.fb.Get();
}

// a multisampled t's depth drawn into its single sample copy
bool D3D12Backend::CopyDepth(Target& t) {
    if (free_dsv_.empty()) return false;
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    // the next free view, only borrowed: recording the pass copies it
    D3D12_CPU_DESCRIPTOR_HANDLE dsv = Cpu(dsv_heap_.Get(), free_dsv_.back(), dsv_inc_);
    D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
    dv.Format = kDepthFormat;
    dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    dev_->CreateDepthStencilView(t.fb.Get(), &dv, dsv);
    return DepthPass(t.res.Get(), true, dsv, t.w, t.h, 1);
}

D3D12Backend::Readable D3D12Backend::ReadableResource(Target& t) {
    if (t.samples == 1) return {t.res.Get(), &t.state};
    return {Feedback(t), &t.fb_state};
}

// the key's vertex attributes, ATTR0 to ATTR15 in register order; returns how many
uint32_t FillInputLayout(const PsoKey& k, D3D12_INPUT_ELEMENT_DESC el[16]) {
    uint32_t n = 0;
    for (uint32_t r = 0; r < 16; r++) {
        if (!((k.regs >> r) & 1)) continue;
        uint32_t e = k.elements[r];
        el[n++] = {"ATTR", r, DXGI_FORMAT(e & 0xFF), (e >> 8) & 0xFF, e >> 16,
                   D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0};
    }
    return n;
}

D3D12_PRIMITIVE_TOPOLOGY_TYPE TopologyType(uint32_t topo) {
    switch (topo) {
        case 0: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
        case 1: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
        default: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    }
}

// a D3DCMP test on reversed depth: less and greater trade places
D3D12_COMPARISON_FUNC ReversedCmp(uint32_t v) {
    static const uint8_t mirror[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    return D3D12_COMPARISON_FUNC(mirror[Cmp(v) - 1] + 1);
}

void FillDepthStencilDesc(const PsoKey& k, D3D12_DEPTH_STENCIL_DESC& ds) {
    ds.DepthEnable = k.zen;
    ds.DepthWriteMask = k.zwrite ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    ds.DepthFunc = ReversedCmp(k.zfunc);
    ds.StencilEnable = k.sten;
    ds.StencilReadMask = UINT8(k.smask);
    ds.StencilWriteMask = UINT8(k.swmask);
    D3D12_DEPTH_STENCILOP_DESC so{StencilOp(k.sfail), StencilOp(k.szfail), StencilOp(k.spass), Cmp(k.sfunc)};
    ds.FrontFace = ds.BackFace = so;
}

// everything of the pipeline but its input layout
void D3D12Backend::FillPipelineDesc(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps,
                                    D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) const {
    d.pRootSignature = root_.Get();
    d.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    d.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
    auto& b = d.BlendState.RenderTarget[0];
    b.BlendEnable = k.blend;
    b.SrcBlend = Blend(k.src, false);
    b.DestBlend = Blend(k.dst, false);
    b.BlendOp = BlendOp(k.op);
    b.SrcBlendAlpha = Blend(k.src, true);
    b.DestBlendAlpha = Blend(k.dst, true);
    b.BlendOpAlpha = BlendOp(k.op);
    b.RenderTargetWriteMask = UINT8(k.wmask);
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = k.fill == kFillWireframe ? D3D12_FILL_MODE_WIREFRAME : D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = k.cull ? D3D12_CULL_MODE_BACK : D3D12_CULL_MODE_NONE;
    d.RasterizerState.FrontCounterClockwise = k.ccw;
    d.RasterizerState.DepthBias = k.zbias;
    d.RasterizerState.SlopeScaledDepthBias = k.zslope;
    d.RasterizerState.DepthClipEnable = !k.unclipped;
    d.RasterizerState.MultisampleEnable = k.samples > 1;
    FillDepthStencilDesc(k, d.DepthStencilState);
    d.PrimitiveTopologyType = TopologyType(k.topo);
    d.NumRenderTargets = k.has_rt ? 1 : 0;
    d.RTVFormats[0] = k.has_rt ? DXGI_FORMAT(k.rtfmt) : DXGI_FORMAT_UNKNOWN;
    d.DSVFormat = k.has_ds ? kDepthFormat : DXGI_FORMAT_UNKNOWN;
    d.SampleDesc.Count = k.samples;
}

// a point is drawn as its whole console pixel, or a sprite as its square, by a geometry shader, solid, front facing
// and never culled
void D3D12Backend::ExpandPoints(D3D12_GRAPHICS_PIPELINE_STATE_DESC& d, bool sprite) {
    uint64_t hash;
    ID3DBlob* gs = Compile(sprite ? SpriteHlsl() : PointHlsl(), "main", "gs_5_0", hash);
    if (!gs) return;
    d.GS = {gs->GetBufferPointer(), gs->GetBufferSize()};
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.RasterizerState.FrontCounterClockwise = FALSE;
}

float D3D12Backend::TargetScale() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!t || !t->gw) return 1;
    return float(t->w) / float(t->gw);
}

// null when it can't be made, or while the build threads make it
ID3D12PipelineState* D3D12Backend::EnsurePipeline(const PsoKey& k, bool wait) {
    if (built_ready_) TakeBuiltPipelines();
    uint64_t h = Hash(&k, sizeof(k));
    auto it = psos_.find(h);
    if (it != psos_.end()) return it->second.Get();
    if (app::Get().async_shaders && !wait && !cap_.file) {
        PostPipeline(k, h);
        return nullptr;
    }
    PerfScope perf_compile{g_perf.compile};
    g_perf.psos++;
    return (psos_[h] = CreatePipeline(k)).Get();
}

void D3D12Backend::PostPipeline(const PsoKey& k, uint64_t hash) {
    unfinished_ = true;
    if (!building_.insert(hash).second) return;
    PostBuild([this, k, hash] {
        ComPtr<ID3D12PipelineState> pso = CreatePipeline(k);
        std::lock_guard lock(built_lock_);
        built_.emplace_back(hash, std::move(pso));
        built_ready_ = true;
    });
}

void D3D12Backend::TakeBuiltPipelines() {
    std::lock_guard lock(built_lock_);
    built_ready_ = false;
    for (auto& [hash, pso] : built_) {
        // one a waiting draw made meanwhile stays, command lists hold it
        psos_.emplace(hash, std::move(pso));
        building_.erase(hash);
    }
    built_.clear();
}

// any thread
ComPtr<ID3D12PipelineState> D3D12Backend::CreatePipeline(const PsoKey& k) {
    ID3DBlob* vs = shaders_.Code(k.vs);
    ID3DBlob* ps = shaders_.Code(k.ps);
    if (!vs || !ps) return nullptr;
    D3D12_INPUT_ELEMENT_DESC el[16];
    uint32_t n = FillInputLayout(k, el);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    d.InputLayout = {el, n};
    FillPipelineDesc(k, vs, ps, d);
    if (k.topo == uint32_t(Topology::Points)) ExpandPoints(d, k.sprite);
    ComPtr<ID3D12PipelineState> pso;
    if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) LOGE("d3d12: pipeline creation failed");
    return pso;
}

// X1R5G5B5, R5G6B5, X8R8G8B8, swizzled and linear: colour formats with no alpha
bool NoAlphaFormat(uint32_t f) { return f == 0x03 || f == 0x05 || f == 0x07 || f == 0x11 || f == 0x1C || f == 0x1E; }

ID3D12Resource* D3D12Backend::BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box,
                                                DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    D3D12_SHADER_RESOURCE_VIEW_DESC& sv = stages.sv[stage];
    if (&t == draw_ds_) return nullptr;
    bool feedback = &t == draw_rt_;
    stages.rt[stage] = true;
    info.flags |= kTexTarget;
    if (!t.depth && LatchCpuWrite(t)) {
        Surface su;
        su.header = s.textures[size_t(stage)];
        UploadTarget(t, su);
    }
    info.kind = kTex2D;
    // a pass shrinking it averages each tap over a console texel, else upscaled taps skip texels and ghost
    Target* rt = FindTarget(s.rt, false);
    float k = float(t.w) / (t.gw * stages.k[stage]);
    if (!t.depth && box && k > kUpscaledMin && rt && rt != &t && (t.gw > rt->gw || t.gh > rt->gh)) {
        stages.wide[stage] = k;
        info.flags |= kTexWide;
    }
    if (hooks_) hooks_->Sampled(d, &t, 0, info);
    sv.Format = t.depth ? kDepthRead : t.fmt;
    // read through a format without alpha (X8R8G8B8, X1R5G5B5, R5G6B5) the console's alpha is 1, whatever the draws
    // left in the host target's alpha channel (Crimson Skies' boost blur took the back buffer's alpha as its blend
    // weight and kept part of the previous frames: a ghost image)
    if (!t.depth && NoAlphaFormat(d.format))
        sv.Shader4ComponentMapping = D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(0, 1, 2, D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1);
    // the console reads the pixels it is about to overwrite: give the draw a copy
    if (feedback) return Feedback(t);
    ID3D12Resource* mips = t.depth || d.levels < 2 ? nullptr : BindTargetMips(d, t, sv);
    if (mips) return mips;
    if (t.depth) info.shadow = ShadowDepthKind(d.format);
    info.kind = kTex2D;
    Readable r = ReadableResource(t);
    if (r.res) Transition(r.res, *r.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return r.res;
}

void D3D12Backend::ReleaseTargetMips(TargetMips& m) {
    for (uint32_t view : m.views) free_rtv_.push_back(view);
    if (m.res) CurrentFrame().garbage.push_back(m.res);
    m = TargetMips{};
}

// one texture of t's host size and format with a view per level; false when the views run out
bool D3D12Backend::CreateTargetMips(TargetMips& m, const Target& t, uint32_t levels) {
    if (free_rtv_.size() < levels) return false;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(t.fmt, t.w, t.h);
    td.MipLevels = UINT16(levels);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE cv{t.fmt};
    m.state = D3D12_RESOURCE_STATE_RENDER_TARGET;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, m.state, &cv, IID_PPV_ARGS(&m.res)))) {
        return false;
    }
    m.w = t.w;
    m.h = t.h;
    m.fmt = t.fmt;
    for (uint32_t l = 0; l < levels; l++) {
        D3D12_RENDER_TARGET_VIEW_DESC rv{};
        rv.Format = t.fmt;
        rv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
        rv.Texture2D.MipSlice = l;
        m.views.push_back(free_rtv_.back());
        free_rtv_.pop_back();
        dev_->CreateRenderTargetView(m.res.Get(), &rv, Cpu(rtv_heap_.Get(), m.views[l], rtv_inc_));
    }
    return true;
}

// the console keeps a texture's levels in one block and a title may draw each as a surface: the host has a target
// per level, so the draw reads a texture they are all blitted into. Null when level 1 was never drawn
ID3D12Resource* D3D12Backend::BindTargetMips(const TextureDesc& d, Target& t, D3D12_SHADER_RESOURCE_VIEW_DESC& sv) {
    constexpr uint32_t kMaxLevels = 16;
    Target* level[kMaxLevels] = {&t};
    uint32_t levels = 1;
    uint64_t newest = t.written;
    // the host texture has no level past its last halving
    while (levels < std::min(d.levels, kMaxLevels) && std::max(t.w, t.h) >> levels) {
        uint32_t gw = std::max(d.width >> levels, 1u);
        uint32_t gh = std::max(d.height >> levels, 1u);
        auto it = targets_.find(SizedTargetKey(d.data + LevelOffset(d, levels), false, gw, gh));
        if (it == targets_.end() || it->second.fmt != t.fmt) break;
        newest = std::max(newest, it->second.written);
        level[levels++] = &it->second;
    }
    if (levels == 1) return nullptr;
    TargetMips& m = target_mips_[d.data];
    if (m.res && (m.w != t.w || m.h != t.h || m.fmt != t.fmt || m.views.size() != levels)) ReleaseTargetMips(m);
    if (!m.res && !CreateTargetMips(m, t, levels)) return nullptr;
    if (m.written != newest) {
        const float whole[4] = {0, 0, 1, 1};
        Transition(m.res.Get(), m.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        for (uint32_t l = 0; l < levels; l++) {
            Target& src = *level[l];
            Readable r = ReadableResource(src);
            if (!r.res) return nullptr;
            Transition(r.res, *r.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            SetBlitTarget(Cpu(rtv_heap_.Get(), m.views[l], rtv_inc_), std::max(m.w >> l, 1u), std::max(m.h >> l, 1u));
            Blit(r.res, src.fmt, whole, BlitOptions{.alpha = true, .rtv = m.fmt});
        }
        m.written = newest;
    }
    Transition(m.res.Get(), m.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    sv.Texture2D.MipLevels = levels;
    return m.res.Get();
}

// z's D24S8 words drawn into a colour copy of the corner d covers, made again when that changes size
ID3D12Resource* D3D12Backend::BindDepthBits(const TextureDesc& d, Target& z, int stage, DrawTextures& stages) {
    if (&z == draw_ds_) return nullptr;
    static const std::string ms_hlsl = Multisampled(kDepthBitsHlsl);
    bool ms = z.samples > 1;
    ID3D12PipelineState* pso = EnsurePassPipeline({.hlsl = ms ? ms_hlsl.c_str() : kDepthBitsHlsl}, kBgra, 1);
    if (!pso) return nullptr;
    // the texture reads the surface's rows from its start, at the surface's pitch
    uint32_t w = std::min(z.w, (z.w * d.width + z.gw - 1) / z.gw);
    uint32_t h = std::min(z.h, (z.h * d.height + z.gh - 1) / z.gh);
    Target& b = depth_bits_[z.data];
    if (b.res && (b.w != w || b.h != h)) {
        CurrentFrame().garbage.push_back(b.res);
        free_rtv_.push_back(b.view);
        b = Target{};
    }
    if (!b.res) {
        b.w = w;
        b.h = h;
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC td = Texture2DDesc(kBgra, b.w, b.h);
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_CLEAR_VALUE cv{kBgra};
        b.state = D3D12_RESOURCE_STATE_RENDER_TARGET;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, b.state, &cv,
                                                 IID_PPV_ARGS(&b.res))) ||
            !CreateTargetView(b)) {
            depth_bits_.erase(z.data);
            return nullptr;
        }
    }
    Transition(z.res.Get(), z.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(b.res.Get(), b.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    uint32_t slot = AllocSrvSlots(2);
    D3D12_SHADER_RESOURCE_VIEW_DESC zv = DepthViewDesc(ms);
    dev_->CreateShaderResourceView(z.res.Get(), &zv, Cpu(srv_heap_.Get(), slot, srv_inc_));
    zv.Format = DXGI_FORMAT_X32_TYPELESS_G8X24_UINT;
    if (!ms) zv.Texture2D.PlaneSlice = 1;  // a multisampled view takes the plane from its format
    dev_->CreateShaderResourceView(z.res.Get(), &zv, Cpu(srv_heap_.Get(), slot + 1, srv_inc_));
    Alloc cb = Upload(256, 256);
    float opts[4] = {g_reversed_depth ? 1.0f : 0.0f, z.wscale};
    std::memcpy(cb.cpu, opts, sizeof(opts));
    SetBlitTarget(Cpu(rtv_heap_.Get(), b.view, rtv_inc_), b.w, b.h);
    DrawFullScreen(pso, cb.gpu, slot);
    // left readable it would pass for copied in Feedback
    if (ms) Transition(z.res.Get(), z.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    Transition(b.res.Get(), b.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    stages.rt[stage] = true;
    stages.info[stage].flags |= kTexTarget;
    stages.info[stage].kind = kTex2D;
    stages.sv[stage].Format = kBgra;
    return b.res.Get();
}

bool SameTexture(const Tex& tx, const TextureDesc& d) {
    return tx.res && tx.d.format == d.format && tx.d.width == d.width && tx.d.height == d.height &&
           tx.d.depth == d.depth && tx.d.levels == d.levels && tx.d.cube == d.cube && tx.d.pitch == d.pitch;
}

// false when the texture could not be made, its entry dropped
bool D3D12Backend::CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key) {
    g_perf.newtex++;
    if (tx.res) CurrentFrame().garbage.push_back(tx.res);
    tx = Tex{};
    tx.d = d;
    tx.fmt = HostFormat(fi.host);
    bool bc = fi.compressed;
    uint32_t w = d.width;
    uint32_t h = d.height;
    tx.levels = d.levels;
    if (bc && ((w & 3) || (h & 3))) {
        w = (w + 3) & ~3u;
        h = (h + 3) & ~3u;
        tx.levels = 1;
    }
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td{};
    td.Dimension = d.depth > 1 ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w;
    td.Height = h;
    td.DepthOrArraySize = UINT16(d.cube ? 6 : d.depth);
    td.MipLevels = UINT16(tx.levels);
    td.Format = tx.fmt;
    td.SampleDesc.Count = 1;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&tx.res)))) {
        textures_.erase(key);
        return false;
    }
    return true;
}

void CopyLevelRows(uint8_t* out, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp, UINT rows, UINT64 row_size,
                   const std::vector<uint8_t>& px, uint32_t pitch) {
    uint32_t slices = fp.Footprint.Depth;
    size_t src_rows = pitch ? px.size() / pitch / std::max(slices, 1u) : 0;
    for (uint32_t z = 0; z < slices; z++) {
        for (uint32_t y = 0; y < rows; y++) {
            uint8_t* dst = out + (size_t(z) * rows + y) * fp.Footprint.RowPitch;
            if (y < src_rows) {
                std::memcpy(dst, &px[(size_t(z) * src_rows + y) * pitch], std::min<size_t>(pitch, row_size));
            } else {
                std::memset(dst, 0, size_t(row_size));
            }
        }
    }
}

void D3D12Backend::UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px,
                                      uint32_t pitch) {
    D3D12_RESOURCE_DESC rd = tx.res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size;
    UINT64 bytes;
    uint32_t sub = f * tx.levels + l;
    dev_->GetCopyableFootprints(&rd, sub, 1, 0, &fp, &rows, &row_size, &bytes);
    Alloc a = Upload(bytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    CopyLevelRows(a.cpu, fp, rows, row_size, px, pitch);
    fp.Offset = a.off;
    D3D12_TEXTURE_COPY_LOCATION dl{tx.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    dl.SubresourceIndex = sub;
    D3D12_TEXTURE_COPY_LOCATION sl{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    sl.PlacedFootprint = fp;
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
}

void D3D12Backend::UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p,
                                 const uint32_t* colours, bool same) {
    D3D12_RESOURCE_STATES st = same ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(tx.res.Get(), st, D3D12_RESOURCE_STATE_COPY_DEST);
    uint32_t faces = d.cube ? 6 : 1;
    std::vector<uint8_t> px;
    for (uint32_t f = 0; f < faces; f++) {
        for (uint32_t l = 0; l < tx.levels; l++) {
            uint32_t pitch;
            DecodeLevel(d, l, f, p, colours, px, pitch);
            if (hooks_) hooks_->Decoded(d, fi, f, l, px, pitch, tx.flags);
            UploadTextureLevel(tx, f, l, px, pitch);
        }
    }
    Transition(tx.res.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
}

void FillTextureView(const Tex& tx, const TextureDesc& d, D3D12_SHADER_RESOURCE_VIEW_DESC& sv) {
    sv.Format = tx.fmt;
    if (d.cube) {
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
        sv.TextureCube.MipLevels = tx.levels;
    } else if (d.depth > 1) {
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        sv.Texture3D.MipLevels = tx.levels;
    } else {
        sv.Texture2D.MipLevels = tx.levels;
    }
}

// a texture in guest memory: made again when its layout changed, uploaded again when its bytes did
ID3D12Resource* D3D12Backend::BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                               DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    StagePalette palette;
    ReadStagePalette(s, stage, d, palette);
    const uint64_t key = uint64_t(palette.va | d.sign) << 32 | d.data;
    const uint32_t* colours = palette.va ? palette.colours : nullptr;
    Tex& tx = textures_[key];
    uint32_t total = TotalSize(d);
    bool same = SameTexture(tx, d);
    if (!same && !CreateTexture(tx, d, fi, key)) return nullptr;
    // cheap change check once per frame, and again after a lock: a title that refills one texture between draws
    // (Crimson Skies draws each line of menu text through the same one) locks it each time
    uint64_t epoch = DirtyEpoch(d.data);
    // XBE_TEXTURE_DIAG (with XBE_LOG): hashes every texture whole at every bind, so it is off unless asked for
    static const bool texture_diag = logx::kVerbose && std::getenv("XBE_TEXTURE_DIAG");
    if (texture_diag && same) {
        // diagnostic: a texture bound again in the same frame whose bytes changed, with or without a lock between
        uint64_t whole = Hash(kernel::HostPtr(d.data), total);
        if (tx.frame == presents_ + 1 && whole != tx.diag_hash && !tx.diag_told) {
            tx.diag_told = true;
            LOG_FIRST(64, "gpu: texture %08X (%ux%u format %02X, %u bytes) changed between two draws of one frame, %s",
                      d.data, d.width, d.height, d.format, total,
                      tx.epoch != epoch ? "locked between them" : "NOT locked between them");
        }
        tx.diag_hash = whole;
    }
    if (tx.frame != presents_ + 1 || !same || tx.palette != palette.hash || tx.epoch != epoch) {
        tx.frame = presents_ + 1;
        tx.epoch = epoch;
        tx.palette = palette.hash;
        const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
        auto perf_t = PerfClock::now();
        uint64_t sig = MemSig(d.data, total) ^ DirtyEpoch(d.data) ^ palette.hash;
        g_perf.sig += PerfMs(perf_t);
        if (sig != tx.sig || !same) {
            PerfScope perf_up{g_perf.texup};
            g_perf.texups++;
            g_perf.texup_bytes += total;
            tx.sig = sig;
            tx.whole = Hash(p, total);
            UploadTexture(tx, d, fi, p, colours, same);
            tx.pack_gen = 0;
            tx.text = text_image.load() && d.format == 0x1D && d.linear && !d.cube ? TextImageFor(d, p) : 0;
        }
    }
    // a large linear 32 bit image magnified on screen is a video frame or a still: the shader upscales it
    if (app::Get().upscale_videos && scale_ > 1.2f && (d.format == 0x1E || d.format == 0x12) && d.width >= 320 &&
        d.height >= 240)
        info.flags2 |= kTexUpscale;
    if (tx.pack_gen != texturedumper::Generation()) LatchPackKey(tx, d, fi, colours);
    if (tx.pack_key) LatchPackImage(tx);
    const Tex* movie = MovieFrame(d);
    if (movie) info.flags2 &= uint8_t(~kTexUpscale);  // already upscaled and deinterlaced: no comb blend
    const Tex* text = nullptr;
    if (tx.text && d.format == 0x1D) {
        auto it = text_images_.find(tx.text);
        if (it == text_images_.end()) {  // dropped while this texture sat unused: make it again
            tx.text = TextImageFor(d, static_cast<const uint8_t*>(kernel::HostPtr(d.data)));
            it = text_images_.find(tx.text);
        }
        if (it != text_images_.end()) {
            it->second.frame = presents_;
            text = &it->second.tex;
        }
    }
    const Tex& drawn = text ? *text : movie ? *movie : tx.swap ? *tx.swap : tx;
    FillTextureView(drawn, d, stages.sv[stage]);
    if (fi.depth) info.shadow = ShadowDepthKind(d.format);
    // a bump env stage reading these texels may decode du dv per texel before it blends them (sbumpt): only the game's own
    // 8 bit texels (no pack image, no movie frame), bilinear min and mag, mips off or linear (the shader reproduces trilinear
    // itself; point mips are left alone), base level 0, no bias.
    const auto& tss = s.tss[size_t(stage)];
    constexpr uint32_t kBilinear = 2;  // D3DTEXF_LINEAR (kTexfLinear is declared below)
    const bool bytes8 = d.format == 0x06 || d.format == 0x12 || d.format == 0x3A || d.format == 0x3B || d.format == 0x3C ||
                        d.format == 0x3F || d.format == 0x40 || d.format == 0x41;  // 8 bit channels, kept as they are
    if (!movie && !tx.swap && !d.sign && bytes8 && tss[kTssMinFilter] == kBilinear && tss[kTssMagFilter] == kBilinear &&
        (tss[kTssMipFilter] == 0 || tss[kTssMipFilter] == kBilinear) && tss[kTssMaxMipLevel] == 0 &&
        Bits(tss[kTssMipLodBias]) == 0.0f)
        info.flags2 |= kTexBumpBase;
    info.flags |= uint8_t(d.sign * kTexSign);
    if (hooks_) hooks_->Sampled(d, nullptr, tx.flags, info);
    return drawn.res.Get();
}

// the title's sharper picture for these bytes: made once, then found by their hash, since a title may repaint the same
// lines every frame. 0: these bytes are not a surface it knows
uint64_t D3D12Backend::TextImageFor(const TextureDesc& d, const uint8_t* p) {
    const uint64_t layout = uint64_t(d.width) << 40 ^ uint64_t(d.height) << 20 ^ d.pitch;
    const uint64_t hash = (Hash(p, size_t(d.pitch) * d.height) ^ layout * 0x9E3779B97F4A7C15ull) | 1;
    auto found = text_images_.find(hash);
    if (found == text_images_.end()) {
        static std::vector<uint8_t> px;
        uint32_t w = 0, h = 0;
        TextImageFn fn = text_image;
        const bool made = fn(d.data, p, d.width, d.height, d.pitch, px, w, h);
        // lines no longer drawn go, so the cache stays small
        if (text_images_.size() >= kTextImagesKept)
            for (auto it = text_images_.begin(); it != text_images_.end();) {
                if (it->second.frame + 2 < presents_) {
                    if (it->second.tex.res) CurrentFrame().garbage.push_back(it->second.tex.res);
                    it = text_images_.erase(it);
                } else {
                    ++it;
                }
            }
        if (!made) return 0;  // not remembered: the record may be complete the next time
        TextImage t;
        t.tex.fmt = DXGI_FORMAT_B8G8R8A8_UNORM;
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC td = Texture2DDesc(t.tex.fmt, w, h);
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                 IID_PPV_ARGS(&t.tex.res))))
            return 0;
        UploadTextureLevel(t.tex, 0, 0, px, w * 4);
        D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COPY_DEST;
        Transition(t.tex.res.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        found = text_images_.emplace(hash, std::move(t)).first;
    }
    found->second.frame = presents_;
    return hash;
}

// the playing movie's frame as its upscaled file has it, when that is decoded; null: draw the game's own
const Tex* D3D12Backend::MovieFrame(const TextureDesc& d) {
    constexpr uint32_t kLinA8R8G8B8 = 0x12, kLinX8R8G8B8 = 0x1E;
    if ((d.format != kLinX8R8G8B8 && d.format != kLinA8R8G8B8) || !movies::IsMovie(d.width, d.height)) {
        movie_frame_ = 0;
        return nullptr;
    }
    movies::Frame f;
    if (movies::Take(movie_frame_, f)) {
        D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        if (!movie_tex_.res || movie_tex_.res->GetDesc().Width != f.width || movie_tex_.res->GetDesc().Height != f.height) {
            if (movie_tex_.res) CurrentFrame().garbage.push_back(movie_tex_.res);
            movie_tex_ = Tex{};
            movie_tex_.fmt = DXGI_FORMAT_B8G8R8X8_UNORM;
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
            D3D12_RESOURCE_DESC td = Texture2DDesc(movie_tex_.fmt, f.width, f.height);
            if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST,
                                                     nullptr, IID_PPV_ARGS(&movie_tex_.res)))) {
                LOGE("movies: a %ux%u frame texture could not be made", f.width, f.height);
                movie_tex_ = Tex{};
                return nullptr;
            }
            st = D3D12_RESOURCE_STATE_COPY_DEST;
        }
        Transition(movie_tex_.res.Get(), st, D3D12_RESOURCE_STATE_COPY_DEST);
        UploadTextureLevel(movie_tex_, 0, 0, f.bgrx, f.width * 4);
        Transition(movie_tex_.res.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        movie_frame_ = f.number;
    }
    // the decoder fell behind or the movie jumped: the game's own frame until it catches up
    uint32_t shown = movies::Shown();
    if (!movie_tex_.res || !movie_frame_ || movie_frame_ + 2 < shown || movie_frame_ > shown + 2) return nullptr;
    return &movie_tex_;
}

// after new bytes or a texture setting change: the name the pack and the dumps know the bytes by
void D3D12Backend::LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint32_t* colours) {
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
    tx.pack_gen = texturedumper::Generation();
    tx.swap = nullptr;
    uint64_t key = texturedumper::Key(d, fi, p, colours);
    texturedumper::Dump(key, d, p, colours);
    // dumping alone keys the bytes too: the pack image is not drawn then
    tx.pack_key = texturedumper::Replacing() ? key : 0;
}

// the pack image for tx's bytes once it has loaded; textures with the same bytes share its GPU copy
void D3D12Backend::LatchPackImage(Tex& tx) {
    auto it = pack_textures_.find(tx.pack_key);
    if (it == pack_textures_.end()) {
        texturedumper::Image img;
        texturedumper::Lookup got = texturedumper::Take(tx.pack_key, img);
        if (got == texturedumper::Lookup::Loading) return;
        if (got == texturedumper::Lookup::None) {
            tx.pack_key = 0;
            return;
        }
        it = pack_textures_.emplace(tx.pack_key, Tex{}).first;
        CreatePackTexture(it->second, img);
    }
    if (it->second.res) tx.swap = &it->second;
    tx.pack_key = 0;
}

void D3D12Backend::CreatePackTexture(Tex& r, const texturedumper::Image& img) {
    r.fmt = img.format;
    r.levels = uint32_t(img.levels.size());
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(r.fmt, img.width, img.height);
    td.MipLevels = UINT16(r.levels);
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&r.res)))) {
        LOGE("texture pack: a %ux%u image could not be made", img.width, img.height);
        return;
    }
    for (uint32_t l = 0; l < r.levels; l++) UploadTextureLevel(r, 0, l, img.levels[l].px, img.levels[l].pitch);
    D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(r.res.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
}

// the pack's files changed: each image is made again when next drawn; Generation moved on, so every texture lets
// go of its old copy before it draws
void D3D12Backend::ReleasePackTextures() {
    for (auto& entry : pack_textures_) CurrentFrame().garbage.push_back(entry.second.res);
    pack_textures_.clear();
}

ID3D12Resource* D3D12Backend::BindTexture(const State& s, int stage, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    D3D12_SHADER_RESOURCE_VIEW_DESC& sv = stages.sv[stage];
    info = {};
    sv = {};
    stages.rt[stage] = false;
    stages.k[stage] = 1;
    stages.wide[stage] = 0;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sv.Texture2D.MipLevels = 1;
    TextureDesc d;
    if (!DescribeStage(s, stage, d)) return nullptr;
    const FormatInfo& fi = Format(d.format);
    info.kind = TextureKind(d);
    info.rect = d.linear;

    // rendered by the GPU: sample the target itself; DXT data loaded over a target's memory is not it
    uint64_t alt = 0;
    bool box = true;
    if (hooks_) hooks_->Sample(d.data, fi.depth, stage, alt, stages.k[stage], box);
    auto tit = FindSampled(SizedTargetKey(d.data, fi.depth, d.width, d.height) | alt);
    bool flat = !d.cube && d.depth == 1;
    // 32 bit colour over a depth buffer's memory reads its words; its key may carry sizes and the hooks' bits
    Target* z = nullptr;
    if (!fi.depth && !fi.swizzled && fi.bits == 32 && flat) {
        for (auto& [key, t] : targets_) {
            if (!t.depth || t.data != d.data || !t.written || (z && z->written > t.written)) continue;
            // locked since: titles load pictures over a depth buffer they have done with
            if (DirtyEpoch(t.data) <= t.epoch) z = &t;
        }
    }
    // the memory holds whichever was written last
    bool colour = tit != targets_.end() && flat && !fi.compressed;
    if (colour && !(z && z->written > tit->second.written)) {
        return BindTargetTexture(s, stage, d, tit->second, box, stages);
    }
    if (z) return BindDepthBits(d, *z, stage, stages);
    // the right eye's draw uses the left's guest texture, as uploaded for it
    SharedTexture& shared = shared_[stage];
    if (recording_right_ && shared.bound) {
        info = shared.info;
        sv = shared.sv;
        return shared.res;
    }
    ID3D12Resource* res = BindGuestTexture(s, stage, d, fi, stages);
    if (!eye_) shared = {true, info, sv, res};
    return res;
}

D3D12_SAMPLER_DESC StageSampler(const State& s, int i, const DrawTextures& stages, bool clamp, bool fixed,
                                uint32_t aniso) {
    D3D12_SAMPLER_DESC sd = {};
    const auto& t = s.tss[size_t(i)];
    uint32_t mag = t[kTssMagFilter];
    uint32_t min = t[kTssMinFilter];
    uint32_t mip = t[kTssMipFilter];
    auto lin = [](uint32_t f) { return f >= kTexfLinear; };
    D3D12_FILTER_TYPE fmin = lin(min) ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
    D3D12_FILTER_TYPE fmag = lin(mag) ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
    D3D12_FILTER_TYPE fmip = mip == kTexfLinear ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
    sd.Filter = D3D12_FILTER(fmin << 4 | fmag << 2 | fmip);
    // OFF is off; the setting applies only where the title filters across mip levels and the texture has them
    bool forced = aniso && lin(min) && mip && stages.sv[i].Texture2D.MipLevels > 1 && !stages.info[i].shadow;
    uint32_t an = forced ? aniso : 1;
    if (an > 1) {
        sd.Filter = D3D12_FILTER_ANISOTROPIC;
        sd.MaxAnisotropy = std::min<uint32_t>(an, 16);
    }
    // clamp: the draw's coordinates all lie in 0..1 (UnitTexcoords), so wrap is read as clamp, unless the fixed
    // function moves this stage's out of that range with a texture matrix or generates them
    if (fixed && ((t[kTssTexCoordIndex] >> 16 & 7) || (t[kTssTextureTransformFlags] & 7))) clamp = false;
    sd.AddressU = Address(clamp && t[kTssAddressU] == kTaddressWrap ? kTaddressClamp : t[kTssAddressU]);
    sd.AddressV = Address(clamp && t[kTssAddressV] == kTaddressWrap ? kTaddressClamp : t[kTssAddressV]);
    sd.AddressW = Address(t[kTssAddressW]);
    // the title can ask past the range the hardware takes
    sd.MipLODBias = std::clamp(Bits(t[kTssMipLodBias]), D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX);
    sd.MinLOD = float(t[kTssMaxMipLevel]);
    sd.MaxLOD = mip ? D3D12_FLOAT32_MAX : sd.MinLOD;
    Color(t[kTssBorderColor], sd.BorderColor);
    if (stages.info[i].shadow) {
        // the console tests texel OP r, D3D12 tests r OP texel; with both reversed (g_reversed_depth) it is the same OP
        sd.Filter = lin(min) || lin(mag) ? D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT
                                         : D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT;
        sd.ComparisonFunc = Cmp(s.rs[kRsShadowFunc]);
        sd.MaxAnisotropy = 0;
        // the border is a depth the sampler compares as it stands: in reversed depth it reverses too, or a white
        // border (the far plane, as titles set it so nothing outside the map is shadowed) tests as the near plane and
        // shadows everything around the map (Crimson Skies' plane shadow over water drew a black frame around it)
        if (g_reversed_depth)
            for (float& c : sd.BorderColor) c = 1.0f - c;
    }
    return sd;
}

uint32_t D3D12Backend::EnsureStageSamplers(const State& s, const DrawTextures& stages, bool clamp, bool fixed) {
    D3D12_SAMPLER_DESC sd[4];
    uint32_t aniso = app::Get().aniso;
    for (int i = 0; i < 4; i++) sd[i] = StageSampler(s, i, stages, clamp, fixed, aniso);
    uint64_t key = Hash(sd, sizeof(sd));
    auto it = samplers_.find(key);
    if (it != samplers_.end()) return it->second;
    if (smp_used_ + 4 > kSamplerCount) {
        samplers_.clear();
        smp_used_ = 0;
    }
    uint32_t base = smp_used_;
    smp_used_ += 4;
    for (int i = 0; i < 4; i++) dev_->CreateSampler(&sd[i], Cpu(smp_heap_.Get(), base + i, smp_inc_));
    samplers_[key] = base;
    return base;
}

// sets sh.vh, EnsurePipeline compiles it
void D3D12Backend::EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh) {
    auto vit = shader_src_.find(sh.vkey);
    if (vit != shader_src_.end()) {
        sh.vh = vit->second;
        return;
    }
    std::string src = ReversedDepthHlsl(VertexHlsl(s, a, sh));
    if (sh.quad) src = QuadHlsl(std::move(src));
    g_perf.shaders++;
    sh.vh = shaders_.Register(std::move(src), "main", "vs_5_0");
    shader_src_[sh.vkey] = sh.vh;
}

bool D3D12Backend::BindStageTexturesAndTargets(const State& s, DrawTextures& stages) {
    draw_rt_ = bound_rt_;
    draw_ds_ = bound_ds_;
    {
        PerfScope perf_bind{g_perf.bind};
        for (int i = 0; i < 4; i++) stages.res[i] = BindTexture(s, i, stages);
    }
    // textures may have recorded copies that unbound the targets or moved them out of their target states
    if (bound_rt_ != draw_rt_ || bound_ds_ != draw_ds_) return BindTargets(s);
    if (bound_rt_) Transition(bound_rt_->res.Get(), bound_rt_->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (bound_ds_) Transition(bound_ds_->res.Get(), bound_ds_->state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    return true;
}

// sets sh.ph, EnsurePipeline compiles it
void D3D12Backend::EnsurePixelShader(const PixelKey& pk, DrawShaders& sh) {
    // pixel shaders share the map with vertex shaders, the salt keeps their keys apart
    auto pit = shader_src_.find(sh.pkey ^ kPixelKeySalt);
    if (pit != shader_src_.end()) {
        sh.ph = pit->second;
        return;
    }
    g_perf.shaders++;
    sh.ph = shaders_.Register(PixelHlsl(pk), "main", "ps_5_0");
    shader_src_[sh.pkey ^ kPixelKeySalt] = sh.ph;
}

void D3D12Backend::BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k) {
    std::memset(&k, 0, sizeof(k));
    k.vs = vh;
    k.ps = ph;
    k.regs = a.regs;
    for (int r = 0; r < 16; r++) {
        if ((a.regs >> r) & 1) {
            const VertexElement& e = a.elements[size_t(r)];
            k.elements[r] = e.format | uint32_t(e.buffer) << 8 | uint32_t(e.offset) << 16;
        }
    }
    k.topo = uint32_t(a.topology);
    k.has_rt = bound_rt_ != nullptr;
    k.has_ds = bound_ds_ != nullptr;
    k.rtfmt = bound_rt_ ? bound_rt_->fmt : 0;
    k.samples = (bound_rt_ ? bound_rt_ : bound_ds_)->samples;
    KeyBlend(s, k);
    if (k.has_ds) KeyDepthStencil(s, a, bound_ds_, k);
    KeyRasterizer(s, a, k);
}

// a fresh copy of the draw's vertex constants, kept as the last upload
uint8_t* D3D12Backend::UploadVertexConstants(const State& s) {
    Alloc vc = Upload(sizeof(s.vsc), 256);
    std::memcpy(vc.cpu, s.vsc.data(), sizeof(s.vsc));
    std::memcpy(last_vsc_.data(), s.vsc.data(), sizeof(s.vsc));
    last_vsc_gpu_ = vc.gpu;
    return vc.cpu;
}

void D3D12Backend::UploadConstants(const State& s, const DrawShaders& sh, const PsoKey& k, const DrawTextures& stages,
                                   GuestExtent size, DrawConstants& c) {
    // the hooks edit the uploaded copy, so their draws always get their own
    bool same = !hooks_ && last_vsc_gpu_ && !std::memcmp(last_vsc_.data(), s.vsc.data(), sizeof(s.vsc));
    uint8_t* vsc = same ? nullptr : UploadVertexConstants(s);
    FillSurfaceConstants(s, size, c);
    // points: host pixels per console pixel, also keeps them off the far edge pull out of screen passes
    if (k.topo == uint32_t(Topology::Points)) c.surf[3] = TargetScale();
    FillFogConstants(s, sh.prog, c);
    FillCombinerConstants(s, c);
    FillDepthConstants(s, sh, k, c);
    bool reads_target = stages.rt[0] || stages.rt[1] || stages.rt[2] || stages.rt[3];
    float rt_shift = reads_target ? RenderTargetShift(s, sh, TargetScale()) : 0.0f;
    FillTextureConstants(s, stages, rt_shift, c);
    if (sh.fixed_transform) {
        FillTransformConstants(s, size, c);
        FillLightConstants(s, sh.fk, c);
    }
    if (hooks_) hooks_->Constants(reinterpret_cast<float(*)[4]>(vsc), c, bound_rt_, k.blend ? k.src : 1);
    if (!last_dc_gpu_ || std::memcmp(&last_dc_, &c, sizeof(c))) {
        Alloc dc = Upload(sizeof(DrawConstants), 256);
        std::memcpy(dc.cpu, &c, sizeof(c));
        last_dc_ = c;
        last_dc_gpu_ = dc.gpu;
    }
    if (last_vsc_gpu_ != binds_.vsc) cl_->SetGraphicsRootConstantBufferView(0, last_vsc_gpu_);
    if (last_dc_gpu_ != binds_.dc) cl_->SetGraphicsRootConstantBufferView(1, last_dc_gpu_);
    binds_.vsc = last_vsc_gpu_;
    binds_.dc = last_dc_gpu_;
}

// guest memory no longer holds the bytes uploaded: the change check missed a write
bool D3D12Backend::StaleTexture(const State& s, int stage, const TextureDesc& d) {
    StagePalette palette;
    ReadStagePalette(s, stage, d, palette);
    auto it = textures_.find(uint64_t(palette.va | d.sign) << 32 | d.data);
    if (it == textures_.end() || !it->second.whole) return false;
    return Hash(kernel::HostPtr(d.data), TotalSize(d)) != it->second.whole;
}

void D3D12Backend::CaptureTextures(const State& s, const DrawTextures& stages) {
    for (int i = 0; i < 4; i++) {
        ID3D12Resource* res = stages.res[i];
        TextureDesc d;
        if (!DescribeStage(s, i, d)) continue;
        bool tg = targets_.count(SizedTargetKey(d.data, Format(d.format).depth, d.width, d.height));
        fprintf(cap_.file, " | t%d %08X fmt %X %ux%u%s%s addr %u/%u border %08X filt %u/%u/%u maxmip %u flags %02X", i, d.data, d.format,
                d.width, d.height, tg ? " target" : "", res ? "" : " unbound", s.tss[size_t(i)][kTssAddressU],
                s.tss[size_t(i)][kTssAddressV], s.tss[size_t(i)][kTssBorderColor], s.tss[size_t(i)][kTssMinFilter],
                s.tss[size_t(i)][kTssMagFilter], s.tss[size_t(i)][kTssMipFilter], s.tss[size_t(i)][kTssMaxMipLevel],
                stages.info[i].flags);
        if (res) fprintf(cap_.file, " mips %u", stages.sv[i].Texture2D.MipLevels);
        if (res && !tg && StaleTexture(s, i, d)) fprintf(cap_.file, " stale");
        if (res && !tg && stages.info[i].kind == kTex2D && cap_.seen.insert(d.data).second) {
            cap_tex_.push_back({res, stages.sv[i].Format, d.data, d.width, d.height});
        }
    }
}

D3D12_SRV_DIMENSION NullViewDimension(uint8_t kind) {
    if (kind == kTexCube) return D3D12_SRV_DIMENSION_TEXTURECUBE;
    if (kind == kTex3D) return D3D12_SRV_DIMENSION_TEXTURE3D;
    return D3D12_SRV_DIMENSION_TEXTURE2D;
}

// the first slot of the stages' four views, made only when this frame has not made the same set yet
uint32_t D3D12Backend::EnsureViewSet(const DrawTextures& stages) {
    if (view_sets_frame_ != frame_) {
        view_sets_.clear();
        view_sets_frame_ = frame_;
    }
    uint64_t key = Hash(stages.sv, sizeof(stages.sv), Hash(stages.res, sizeof(stages.res)));
    auto it = view_sets_.find(key);
    if (it != view_sets_.end()) return it->second;
    uint32_t slot = AllocSrvSlots(4);
    for (int i = 0; i < 4; i++) {
        dev_->CreateShaderResourceView(stages.res[i], &stages.sv[i], Cpu(srv_heap_.Get(), slot + i, srv_inc_));
    }
    view_sets_[key] = slot;
    return slot;
}

// a stage without a texture gets a null view of its kind; the samplers read the views after
void D3D12Backend::SetTextureViewsAndSamplers(const State& s, const Assembled& a, DrawTextures& stages) {
    for (int i = 0; i < 4; i++) {
        if (stages.res[i]) continue;
        stages.sv[i].ViewDimension = NullViewDimension(stages.info[i].kind);
        stages.sv[i].Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    }
    uint32_t views = EnsureViewSet(stages);
    if (views != binds_.views) cl_->SetGraphicsRootDescriptorTable(2, Gpu(srv_heap_.Get(), views, srv_inc_));
    binds_.views = views;
    bool fixed = !a.pretransformed && !((s.vs_handle & 1) && s.vs && !s.vs->program.empty());
    bool clamp = AnyStageWraps(s) && UnitTexcoords(a) && !ProgramMovesTexcoords(s);
    uint32_t samplers = EnsureStageSamplers(s, stages, clamp, fixed);
    if (samplers != binds_.samplers) cl_->SetGraphicsRootDescriptorTable(3, Gpu(smp_heap_.Get(), samplers, smp_inc_));
    binds_.samplers = samplers;
}

// viewport covers the target, the guest viewport is in the shader; scissor clips to it
void D3D12Backend::SetViewportScissor(const State& s, uint32_t gw) {
    float W = float(bound_rt_ ? bound_rt_->w : bound_ds_->w);
    float H = float(bound_rt_ ? bound_rt_->h : bound_ds_->h);
    float view[4] = {0, 0, W, H};
    D3D12_RECT rect = ViewportScissorRect(s, gw, W, H);
    if (hooks_) hooks_->Viewport(s, bound_rt_ ? *bound_rt_ : *bound_ds_, view, rect);
    D3D12_VIEWPORT vp{view[0], view[1], view[2], view[3], 0, 1};
    bool same = binds_.rasterizer && !std::memcmp(&vp, &binds_.viewport, sizeof(vp)) &&
                !std::memcmp(&rect, &binds_.scissor, sizeof(rect));
    if (same) return;
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &rect);
    binds_.rasterizer = true;
    binds_.viewport = vp;
    binds_.scissor = rect;
}

void D3D12Backend::SetBlendFactorStencilRef(const State& s, uint32_t ref) {
    float bf[4];
    Color(SimpleState(s, kMBlendColor), bf);
    if (binds_.output && !std::memcmp(bf, binds_.blend, sizeof(bf)) && ref == binds_.stencil) return;
    cl_->OMSetBlendFactor(bf);
    cl_->OMSetStencilRef(ref);
    binds_.output = true;
    std::memcpy(binds_.blend, bf, sizeof(bf));
    binds_.stencil = ref;
}

void D3D12Backend::UploadVertexBuffers(const Assembled& a) {
    for (uint32_t i = 0; i < a.buffer_count; i++) {
        const VertexBuffer& b = a.buffers[i];
        Alloc vb = Upload(b.bytes, 16);
        std::memcpy(vb.cpu, b.src, b.bytes);
        geometry_.vbv[i] = {vb.gpu, b.bytes, b.stride};
    }
}

void D3D12Backend::UploadIndexBuffer(const Assembled& a) {
    if (!a.index_count) return;
    uint32_t ibytes = a.index_count * (a.index16 ? 2 : 4);
    Alloc ib = Upload(ibytes, 4);
    std::memcpy(ib.cpu, a.index_src, ibytes);
    geometry_.ibv = {ib.gpu, ibytes, a.index16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT};
}

void D3D12Backend::DrawGeometry(const Assembled& a) {
    // the second eye draws what the first one uploaded
    if (!eye_ || geometry_.fence != fence_value_) {
        UploadVertexBuffers(a);
        UploadIndexBuffer(a);
        geometry_.fence = fence_value_;
    }
    cl_->IASetVertexBuffers(0, a.buffer_count, geometry_.vbv);
    D3D_PRIMITIVE_TOPOLOGY topology = PrimitiveTopology(a);
    if (topology != binds_.topology) cl_->IASetPrimitiveTopology(topology);
    binds_.topology = topology;
    if (a.index_count) {
        cl_->IASetIndexBuffer(&geometry_.ibv);
        cl_->DrawIndexedInstanced(a.index_count, 1, 0, a.base_vertex, 0);
    } else {
        cl_->DrawInstanced(a.draw_count, 1, 0, 0);
    }
}

// calls the hooks' EndDraw on every return from Draw once made
struct DrawEnd {
    RenderHooks* h;
    ~DrawEnd() {
        if (h) h->EndDraw();
    }
};

// Assemble, timed and counted
bool D3D12Backend::AssembleDraw(const State& s, uint32_t prim, uint32_t start, uint32_t count,
                                const uint8_t* indices, Assembled& a) {
    bool assembled;
    {
        PerfScope perf_assemble{g_perf.assemble};
        assembled = Assemble(s, prim, start, count, indices, a);
    }
    g_perf.verts += a.vertex_count;
    g_perf.raw += a.vertices.empty();
    return assembled;
}

bool D3D12Backend::EnsureQueries() {
    if (query_counts_) return true;
    D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_OCCLUSION, kQueries, 0};
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(uint64_t(kQueries) * sizeof(uint64_t));
    void* p = nullptr;
    bool made = SUCCEEDED(dev_->CreateQueryHeap(&qd, IID_PPV_ARGS(&query_heap_))) &&
                SUCCEEDED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                        nullptr, IID_PPV_ARGS(&query_rb_))) &&
                SUCCEEDED(query_rb_->Map(0, nullptr, &p));
    if (!made) {
        LOG_FIRST(1, "d3d12: no occlusion queries, visibility tests stay pending");
        return false;
    }
    query_counts_ = static_cast<const uint64_t*>(p);
    return true;
}

// a draw while the title counts visible pixels or F3 captures gets an occlusion query of its own, kNoQuery otherwise
uint32_t D3D12Backend::BeginCountedDraw(const State& s) {
    if (!CountsDraw(s) || !EnsureQueries()) return kNoQuery;
    uint32_t query = query_next_++ % kQueries;
    cl_->BeginQuery(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, query);
    return query;
}

void D3D12Backend::EndCountedDraw(const State& s, uint32_t query) {
    if (query == kNoQuery) return;
    cl_->EndQuery(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, query);
    uint64_t at = uint64_t(query) * sizeof(uint64_t);
    cl_->ResolveQueryData(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, query, 1, query_rb_.Get(), at);
    if (s.simple[kMCountEnable >> 2]) counted_.push_back({query, SamplesPerPixel()});
    if (cap_.file) cap_.counted.push_back({cap_.i - 1, query});
}

// the console counts its own pixels: the bound target's scale and multisampling come out
float D3D12Backend::SamplesPerPixel() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!t || !t->gw || !t->gh) return 1;
    float area = float(t->w) * float(t->h) / (float(t->gw) * float(t->gh));
    return area * float(t->samples);
}

// reports whose draws the GPU has finished, written as the console's GPU writes them: time, count, then 0 for done
void D3D12Backend::DeliverReports() {
    constexpr uint32_t kTime = 0;
    constexpr uint32_t kTimeHigh = 4;
    constexpr uint32_t kCount = 8;
    constexpr uint32_t kStatus = 12;
    uint64_t done = fence_->GetCompletedValue();
    while (!reports_.empty() && reports_.front().fence <= done) {
        const Report& r = reports_.front();
        double pixels = 0;
        for (const Query& q : r.queries) pixels += double(query_counts_[q.index]) / q.samples_per_pixel;
        kernel::W32(r.va + kTime, uint32_t(presents_));
        kernel::W32(r.va + kTimeHigh, 0);
        kernel::W32(r.va + kCount, uint32_t(std::lround(pixels)));
        std::atomic_thread_fence(std::memory_order_release);
        kernel::W32(r.va + kStatus, 0);
        reports_.pop_front();
    }
}

// fit_hud: the present stretches the 4:3 frame to a wider output's shape, and with it the 2D the title draws over
// the frame (HUD, text, menus). Each 2D draw is narrowed back to its own shape about the screen's center, so the 2D
// keeps its 4:3 layout in the middle. Pinning draws to the edges split boxes made of several draws (a panel, its
// brackets and its text) apart. Draws across most of the width (backgrounds, fades, copies of the frame) and
// targets of other shapes (render to texture) are left as they were. So is a draw that reads a rendered image: it
// is an effect laid over the place in the scene the image was taken from (Crimson Skies' boost lens copies the
// frame around the plane and draws it back there; narrowed, it slid off the plane toward the center: a double image)
void HudFit(const Assembled& a, GuestExtent size, const DrawTextures& stages, float hud[4]) {
    hud[0] = 1;
    hud[1] = 0;
    hud[2] = 1;  // the y scale and offset: only the headset pulls the HUD in vertically
    hud[3] = 0;
    if (!a.pretransformed || !app::Get().fit_hud || size.w * 3 != size.h * 4) return;
    for (int i = 0; i < 4; i++)
        if (stages.rt[i] && !stages.info[i].shadow) return;
    float k = (4.0f / 3.0f) / app::PresentAspect();
    float w = float(size.w);
    if (k > 0.999f || a.x_max - a.x_min >= 0.9f * w) return;
    float anchor = w / 2;
    hud[0] = k;  // x' = anchor + (x - anchor) * k
    hud[1] = anchor * (1 - k);
}

void D3D12Backend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    if (SpriteOnStage3(s, prim)) {
        Draw(SpriteStageZero(s), prim, start, count, indices);
        return;
    }
    if (QuadsOneByOne(s, prim, count)) {
        for (uint32_t i = 0; i + kQuadCorners <= count; i += kQuadCorners) {
            Draw(s, prim, start + i, kQuadCorners, indices ? indices + i * sizeof(uint16_t) : nullptr);
        }
        return;
    }
    auto skip = [&](const char* why) {
        if (cap_.file) CapSkip(cap_.file, cap_.i++, s, prim, count, why);
    };
    PerfScope perf_draw{g_perf.draw};
    g_perf.draws++;
    if (cap_.file) CapStep(s.rt);
    if (DepthCopy(s)) {
        if (Eyes(s.rt) > 1) {
            eye_ = 1;
            DepthCopy(s);
            eye_ = 0;
        }
        return;
    }
    DrawEnd draw_end{hooks_};
    if (hooks_) hooks_->BeginDraw(s);
    Assembled& a = asm_;
    if (!AssembleDraw(s, prim, start, count, indices, a)) return skip(kNoVertices);
    // past the ring every upload is a buffer of its own: seconds lost on a frame that draws a whole level once
    if (CurrentFrame().used > kUploadSize - kUploadReserve) Submit(true);
    if (hooks_ && !hooks_->Geometry(s, a)) return skip("the game's hooks");
    if (Eyes(s.rt) > 1) MakeRightEye(s);
    for (SharedTexture& t : shared_) t.bound = false;
    for (eye_ = 0; eye_ < Eyes(s.rt); eye_++) {
        bool batch = eye_ && BatchEyes();
        if (batch) SwapToRightEye();
        DrawEye(s, prim, count, a);
        if (batch) {
            SwapToRightEye();
            right_pending_ = true;
        }
    }
    eye_ = 0;
}

// records into the right eye's list, or back into the left's
void D3D12Backend::SwapToRightEye() {
    if (!recording_right_ && !right_open_) {
        right_cl_->Reset(CurrentFrame().alloc_right.Get(), nullptr);
        ID3D12DescriptorHeap* heaps[] = {srv_heap_.Get(), smp_heap_.Get()};
        right_cl_->SetDescriptorHeaps(2, heaps);
        right_cl_->SetGraphicsRootSignature(root_.Get());
        right_rt_ = right_ds_ = nullptr;
        right_binds_ = {};
        right_open_ = true;
    }
    std::swap(cl_, right_cl_);
    std::swap(bound_rt_, right_rt_);
    std::swap(bound_ds_, right_ds_);
    std::swap(binds_, right_binds_);
    recording_right_ = !recording_right_;
}

// runs the left list so far, then the right eye's draws, and goes on in a new left list
void D3D12Backend::FlushRightEye() {
    if (!right_pending_) return;
    if (recording_right_) {  // a submit from inside the right eye's draw: never expected
        LOG_FIRST(4, "stereo: eye lists joined while recording the right eye");
        return;
    }
    right_pending_ = false;
    right_open_ = false;
    cl_->Close();
    right_cl_->Close();
    ID3D12CommandList* lists[] = {cl_.Get(), right_cl_.Get()};
    queue_->ExecuteCommandLists(2, lists);
    cl_->Reset(CurrentFrame().alloc.Get(), nullptr);
    Begin();
    g_perf.joins++;
}

// a draw's right-eye targets, made before the left eye draws: one made after would start as the left eye's picture
// with this draw already in it, and get the draw a second time
void D3D12Backend::MakeRightEye(const State& s) {
    bool depth = s.rs[kRsZEnable] || s.rs[kRsStencilEnable];
    for (int eye = 0; eye < 2; eye++) {
        eye_ = eye;  // the left eye's first: the right eye's starts as its copy
        EnsureTarget(s.rt, false);
        if (depth) EnsureTarget(s.zs, true);
    }
    eye_ = 0;
}

namespace {
constexpr float kLargestMarker = 96;  // pixels of the title's frame

// the distance of the point in the world a small piece of 2D marks (a target's bracket), 0 for none. Only the points
// of the title's latest placement count: it draws a marker right after placing it, while other 2D near a target (a
// message box's tiles over it) comes later, and must keep its place
float AnchorDistance(const State& s, const Assembled& a, float largest = kLargestMarker) {
    constexpr float kReach = 32;  // pixels of the title's frame
    if (a.x_max - a.x_min > largest || a.y_max - a.y_min > largest) return 0;
    float best = kReach, w = 0;
    uint32_t first = std::max(s.anchor_first, s.anchor_count - std::min<uint32_t>(s.anchor_count, stereo::kAnchors));
    for (uint32_t i = first; i < s.anchor_count; i++) {
        const stereo::Anchor& p = s.anchors[i % stereo::kAnchors];
        if (p.w <= 0) continue;
        float gap = std::max({a.x_min - p.x, p.x - a.x_max, a.y_min - p.y, p.y - a.y_max, 0.0f});
        if (gap < best) {
            best = gap;
            w = p.w;
        }
    }
    return w;
}

// the distance of the marked target nearest the point (the crosshair's middle) among this frame's markers, 0 for none
float AimDistance(const State& s, float x, float y) {
    constexpr float kReach = 48;  // pixels of the title's frame
    float best = kReach, w = 0;
    for (uint32_t i = s.anchor_count - std::min<uint32_t>(s.anchor_count, stereo::kAnchors); i < s.anchor_count; i++) {
        const stereo::Anchor& p = s.anchors[i % stereo::kAnchors];
        float gap = std::hypot(p.x - x, p.y - y);
        if (p.w > 0 && gap < best) {
            best = gap;
            w = p.w;
        }
    }
    return w;
}
}  // namespace

// Where an eye sees the draw. The title's camera moves sideways by half the eyes' distance and its frustum shears
// back so that both eyes agree at the convergence distance: along clip x that is separation * (w - convergence), the
// same for every projection. It comes after the title's vertex program, so whatever that made from the vertex in the
// world or in a light's view (fog, lighting, shadow map coordinates) stays with the surface in both eyes.
void D3D12Backend::FillStereoConstants(const State& s, const Assembled& a, const DrawTextures& stages,
                                       const PsoKey& k, GuestExtent size, DrawConstants& c) {
    if (!stereo::g_on || !bound_rt_) return;
    // a picture of another shape is a texture in the making, from a camera of its own
    if (size.w * guest_h_ != size.h * guest_w_) {
        LOG_FIRST(16, "stereo: target %08X (%ux%u) keeps one view", bound_rt_->data, size.w, size.h);
        return;
    }
    const app::Settings& set = app::Get();
    float move = float(set.Separation()) / 1000 * (eye_ ? 1.0f : -1.0f);  // of half the width, at the horizon
    // a head-turned world picture is made for the headset eye's own field of view: all of the picture moves with it
    float native = 0;
    bool head_world = false;
    if (set.stereo_mode == stereo::kOpenXR) {
        int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (now - stereo::g_xr_native_ms.load() < 250) {
            native = stereo::g_xr_native[eye_ ? 1 : 0].load();
            head_world = true;
        }
    }
    if (!a.pretransformed) {
        c.stereo[0] = move + native;
        // what is drawn without depth lies behind everything (the sky), however near the title models it
        c.stereo[1] = k.zen ? -move * convergence_ : 0;
        return;
    }
    c.stereo[3] = 1;
    c.stereo[2] = native;
    // pictures over the whole screen, and effects that draw a piece of the frame back where it was, stay in place
    for (int i = 0; i < 4; i++)
        if (stages.rt[i] && !stages.info[i].shadow) {
            // a piece of the frame drawn back over the plane: the afterburner's lens, very distracting in a headset
            if (head_world && !set.xr_boost_effect && a.x_max - a.x_min < 0.9f * float(size.w) && !menu_) {
                skip_draw_ = true;
                LOG_FIRST(8, "xr: draw left out: reads a rendered picture, %.0f..%.0f x %.0f..%.0f", a.x_min, a.x_max, a.y_min, a.y_max);
            }
            return;
        }
    if (a.x_max - a.x_min >= 0.9f * float(size.w)) {
        menu_ = true;
        return;
    }
    // a marker goes as deep as what it marks: at the screen's depth it would be seen double over a target far behind it
    // the pieces of a marker follow its placement at once, one after another: a few small draws, ended by the first
    // that marks nothing. Matched once for both eyes
    constexpr uint32_t kMarkerPieces = 8;
    if (!eye_) {
        if (s.anchor_count != anchor_seen_) {
            anchor_seen_ = s.anchor_count;
            pieces_since_ = 0;
        }
        anchor_w_ = menu_ || pieces_since_ >= kMarkerPieces ? 0 : AnchorDistance(s, a);
        pieces_since_ = anchor_w_ > 0 ? pieces_since_ + 1 : kMarkerPieces;
    }
    float w = anchor_w_;
    // the crosshair, a square in the very middle over a scene, goes as deep as a marked target under it, otherwise as
    // CrosshairDepth says: the horizon, over what it aims at, or nearer the screen for a display whose eyes' pictures
    // leak into each other, where it is the widest double image of the frame. In a headset it stays at the horizon
    const bool headset = set.stereo_mode == stereo::kOpenXR;
    bool aim = near_.key && !menu_ && a.x_max - a.x_min <= kLargestMarker &&
               std::fabs((a.x_max - a.x_min) - (a.y_max - a.y_min)) <= 1 && std::fabs(a.x_min + a.x_max - float(size.w)) <= 2 &&
               std::fabs(a.y_min + a.y_max - float(size.h)) <= 2;
    if (aim && w <= 0 && !headset) w = AimDistance(s, float(size.w) / 2, float(size.h) / 2);
    uint32_t depth = aim ? set.CrosshairDepth() : set.stereo_hud_depth;
    c.stereo[2] = native + (w > 0 ? move * (1 - convergence_ / w) : move * float(depth) / 100);
    // in the headset the picture's edges are out of sight: the fixed HUD (not a marker, not the crosshair) is drawn
    // smaller about the middle of the frame, in x on top of fit_hud's narrowing
    // the aiming ring grows and shrinks past the marker size: any piece up to 200 pixels on a placement stays with the world
    if (head_world && w <= 0 && !aim && AnchorDistance(s, a, 200) <= 0) {
        if (set.xr_hud_scale < 100) {
            float sc = float(std::clamp(set.xr_hud_scale, 30u, 100u)) / 100;
            float kx = c.hud[0] * sc;
            c.hud[0] = kx;
            c.hud[1] = float(size.w) / 2 * (1 - kx);
            c.hud[2] = sc;
            c.hud[3] = float(size.h) / 2 * (1 - sc);
        }
        // the HUD stays with the plane: moved to where the plane's forward direction lies in the turned picture
        if (set.xr_hud_lock) {
            int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            if (now - stereo::g_xr_hud_ms.load() < 250) {
                c.hud[1] += stereo::g_xr_hud[0].load() * float(size.w) / 2;
                c.hud[3] += stereo::g_xr_hud[1].load() * float(size.h) / 2;
            }
        }
    }
    if (cap_.file && !eye_)
        fprintf(cap_.file, "     2D %.0f..%.0f x %.0f..%.0f distance %.1f (placement %u)\n", a.x_min, a.x_max, a.y_min,
                a.y_max, w, s.anchor_count);
}

// one draw into one eye's targets
void D3D12Backend::DrawEye(const State& s, uint32_t prim, uint32_t count, const Assembled& a) {
    const bool capture = cap_.file && !eye_;
    auto skip = [&](const char* why) {
        if (cap_.file && !eye_) CapSkip(cap_.file, cap_.i++, s, prim, count, why);
    };
    if (!BindTargets(s)) return skip("no target");
    if (hooks_ && hooks_->Bound(*this, s, bound_rt_, bound_ds_, a.pretransformed) && !BindTargets(s)) {
        return skip("no target");
    }

    // vertex shader
    DrawShaders sh = ClassifyShaders(s, a, count);
    if (sh.prog) EnsureProgramHash(s);
    sh.vkey = VertexKey(s, a, sh);
    EnsureVertexShader(s, a, sh);

    // stage textures, then the pixel shader made for them
    DrawTextures stages;
    if (!BindStageTexturesAndTargets(s, stages)) return skip("no target");
    if (!bound_rt_ && !bound_ds_ && !BindTargets(s)) return skip("no target");  // a texture refill joined the eyes' lists
    PixelKey pk = MakePixelKey(s, stages.info);
    pk.quad = sh.quad;
    sh.pkey = Hash(&pk, sizeof(pk));
    EnsurePixelShader(pk, sh);

    // pipeline
    PsoKey k;
    BuildPipelineKey(s, a, sh.vh, sh.ph, k);
    k.sprite = sh.sprite;
    uint32_t stencil_ref = SimpleState(s, kMStencilRef) & 0xFF;
    if (hooks_) hooks_->Pipeline(s, k, stencil_ref);
    // a quad is a picture or a pass over the screen: left out it shows what lies under it, so it waits
    ID3D12PipelineState* pso = EnsurePipeline(k, count <= kQuadVertices);
    if (!pso) return skip("shader or pipeline failed");
    if (pso != binds_.pso) cl_->SetPipelineState(pso);
    binds_.pso = pso;

    // constants
    GuestExtent size;
    SurfaceSize(bound_rt_ ? s.rt : s.zs, size.w, size.h);
    DrawConstants c{};
    HudFit(a, size, stages, c.hud);
    skip_draw_ = false;
    FillStereoConstants(s, a, stages, k, size, c);
    if (skip_draw_) return;
    if (sh.quad) FillQuadConstants(a, c);
    UploadConstants(s, sh, k, stages, size, c);
    if (stereo::g_on && !eye_) NoteProjection(s, sh, k, size, c);
    // a z buffer draw into a w buffer (HUD quads) leaves its scale alone
    if (bound_ds_ && k.zwrite && c.zparams[0] > 0) bound_ds_->wscale = c.zparams[0];
    if (bound_ds_ && k.zwrite) LatchDepthPath(*bound_ds_, sh.prog, a);
    if (bound_ds_ && (k.zwrite || k.sten)) LatchDepthWrite(*bound_ds_);

    if (capture) {
        WriteDrawLine(cap_, s, {prim, count, bound_ds_ ? s.zs.data : 0}, k, c);
        CaptureTextures(s, stages);
        EndDrawLine(cap_, s, a, count, c);
        CaptureShaders(cap_, s, a, sh, pk);
    }

    // texture views and samplers, viewport and scissor, blend factor and stencil reference
    SetTextureViewsAndSamplers(s, a, stages);
    SetViewportScissor(s, size.w);
    SetBlendFactorStencilRef(s, stencil_ref);

    // geometry, counted while the title runs a visibility test or F3 captures
    uint32_t query = eye_ ? kNoQuery : BeginCountedDraw(s);  // the title counts one view's pixels
    DrawGeometry(a);
    EndCountedDraw(s, query);
    if (!hooks_) return;
    last_draw_ = {&a, &k};
    hooks_->Drawn(*this, s, pk);
    last_draw_ = {};
}

// rs: the rects buffer, reused across targets
void D3D12Backend::ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<D3D12_RECT>& rs) {
    rs.clear();
    if (c.count && c.rects) {
        for (uint32_t i = 0; i < c.count; i++) {
            int32_t r[4];
            std::memcpy(r, c.rects + size_t(i) * sizeof(r), sizeof(r));
            rs.push_back(ScaledRect(t, r[0], r[1], r[2], r[3]));
        }
    } else {
        const auto& v = s.viewport;
        rs.push_back(ScaledRect(t, int(v.x), int(v.y), int(v.x + v.w), int(v.y + v.h)));
    }
    if (t.depth) {
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        D3D12_CLEAR_FLAGS cf = D3D12_CLEAR_FLAGS(((c.flags & kClearZ) ? D3D12_CLEAR_FLAG_DEPTH : 0) |
                                                 ((c.flags & kClearStencil) ? D3D12_CLEAR_FLAG_STENCIL : 0));
        float reversed = 1 - std::clamp(c.z, 0.0f, 1.0f);
        cl_->ClearDepthStencilView(Cpu(dsv_heap_.Get(), t.view, dsv_inc_), cf, reversed, UINT8(c.stencil),
                                   UINT(rs.size()), rs.data());
    } else {
        // pixels the CPU wrote before this clear go in first, a later upload would paint over the clear
        if (LatchCpuWrite(t)) UploadTarget(t, s.rt);
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        float col[4];
        Color(c.color, col);
        for (int i = 0; t.range != 1 && i < 3; i++) col[i] /= t.range;
        // D3DCLEAR_TARGET_R/G/B/A are bits 4 to 7, D3D12's write mask has the same order
        uint8_t mask = uint8_t((c.flags & kClearTarget) >> 4);
        if (mask == D3D12_COLOR_WRITE_ENABLE_ALL) {
            cl_->ClearRenderTargetView(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), col, UINT(rs.size()), rs.data());
        } else {
            ClearChannels(t, col, mask, rs);
        }
    }
    if (t.depth && (c.flags & kClearZ)) {
        t.program_depth = true;
        t.program_meshes.clear();
    }
    t.drawn = true;
    t.tick = ++tick_;
}

// ClearChannels' pipeline for the target format and channel mask, kept in blit_psos_; null when it can't be made
ID3D12PipelineState* D3D12Backend::EnsureClearPipeline(DXGI_FORMAT rtv, uint8_t mask, uint32_t samples) {
    uint64_t seed = uint64_t(rtv) << 8 | mask | uint64_t(samples) << 40;
    auto& pso = blit_psos_[Hash(kClearHlsl, std::strlen(kClearHlsl), seed)];
    if (pso) return pso.Get();
    uint64_t h;
    ID3DBlob* vs = Compile(kClearHlsl, "vs", "vs_5_0", h);
    ID3DBlob* ps = Compile(kClearHlsl, "psmain", "ps_5_0", h);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, rtv, samples);
    d.BlendState.RenderTarget[0].RenderTargetWriteMask = mask;
    if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) return nullptr;
    return pso.Get();
}

// a clear of some colour channels: drawn over each rect writing only those
void D3D12Backend::ClearChannels(Target& t, const float col[4], uint8_t mask, const std::vector<D3D12_RECT>& rs) {
    ID3D12PipelineState* pso = EnsureClearPipeline(t.fmt, mask, t.samples);
    if (!pso) {
        LOG_FIRST(4, "d3d12: channel clear pipeline failed, mask %X", mask);
        return;
    }
    SetBlitTarget(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), t.w, t.h);
    Alloc cb = Upload(256, 256);
    std::memcpy(cb.cpu, col, 4 * sizeof(float));
    uint32_t slot = AllocSrvSlots(1);
    for (const D3D12_RECT& r : rs) {
        cl_->RSSetScissorRects(1, &r);
        binds_ = {};
        DrawFullScreen(pso, cb.gpu, slot);
    }
}

void D3D12Backend::Command(const State& s, uint32_t id, const float* p, uint32_t n) {
    if (!hooks_) return;
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u command %u rt %08X ds %08X\n", cap_.i++, id, s.rt.data, s.zs.data);
    }
    hooks_->Command(*this, s, id, p, n);
}

void D3D12Backend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
                         uint32_t stencil) {
    PerfScope perf_clear{g_perf.clear};
    FlushRightEye();
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u clear rt %08X ds %08X flags %X color %08X z %.3f\n", cap_.i++, s.rt.data, s.zs.data,
                flags, color, z);
    }
    ClearArgs c{.count = count, .rects = rects, .flags = flags, .color = color, .z = z, .stencil = stencil};
    std::vector<D3D12_RECT> rs;
    for (eye_ = 0; eye_ < Eyes(s.rt); eye_++) {
        Target* rt = (flags & kClearTarget) ? EnsureTarget(s.rt, false) : nullptr;
        Target* ds = (flags & (kClearZ | kClearStencil)) ? EnsureTarget(s.zs, true) : nullptr;
        for (Target* t : {rt, ds}) {
            if (!t) continue;
            ClearTarget(*t, s, c, rs);
            if (t->depth) {
                LatchDepthWrite(*t);
                continue;
            }
            t->written = ++writes_;
        }
    }
    eye_ = 0;
}

// one Blit per rect: for formats that differ
void D3D12Backend::CopyByDraw(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state,
                              Target& dst_t, const CopyList& l) {
    Transition(src_res, src_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(dst_t.res.Get(), dst_t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), dst_t.view, rtv_inc_);
    cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    float gw = src_t.gw * l.kx, gh = src_t.gh * l.ky;  // the source in the guest pixels the rects use
    float src_scale = float(src_t.w) / gw;
    float dst_scale = float(dst_t.w) / dst_t.gw;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    for (uint32_t i = 0; i < n; i++) {
        float whole_w = std::min(gw, float(dst_t.gw));
        float whole_h = std::min(gh, float(dst_t.gh));
        DrawnRect r{.x0 = 0, .y0 = 0, .x1 = whole_w, .y1 = whole_h};
        if (listed) r = ReadDrawnRect(l.src_rects, l.dst_points, i);
        if (r.x1 <= r.x0 || r.y1 <= r.y0) continue;
        D3D12_VIEWPORT vp{r.dx * dst_scale, r.dy * dst_scale, (r.x1 - r.x0) * dst_scale, (r.y1 - r.y0) * dst_scale,
                          0, 1};
        LONG right = std::min(LONG(vp.TopLeftX + vp.Width), LONG(dst_t.w));
        LONG bottom = std::min(LONG(vp.TopLeftY + vp.Height), LONG(dst_t.h));
        D3D12_RECT scissor{LONG(vp.TopLeftX), LONG(vp.TopLeftY), right, bottom};
        if (scissor.right <= scissor.left || scissor.bottom <= scissor.top) continue;
        cl_->RSSetViewports(1, &vp);
        cl_->RSSetScissorRects(1, &scissor);
        binds_ = {};
        float uv[4] = {r.x0 / gw, r.y0 / gh, (r.x1 - r.x0) / gw, (r.y1 - r.y0) / gh};
        uint32_t taps = uint32_t(std::ceil(std::max(src_scale / dst_scale, 1.0f) - kTapsSlack));
        float mul = 1 / dst_t.range;
        BlitOptions o{.alpha = true, .taps = taps, .mul = mul, .rtv = dst_t.fmt};
        Blit(src_res, src_t.fmt, uv, o, dst_t.samples);
    }
    dst_t.drawn = true;
    dst_t.tick = ++tick_;
    dst_t.written = ++writes_;
    bound_rt_ = bound_ds_ = nullptr;
}

// one CopyTextureRegion per rect, clamped to both targets
void D3D12Backend::CopyByRegion(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state,
                                Target& dst_t, const CopyList& l) {
    Transition(src_res, src_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(dst_t.res.Get(), dst_t.state, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dl{dst_t.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION sl{src_res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    float dst_scale = float(dst_t.w) / dst_t.gw;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    for (uint32_t i = 0; i < n; i++) {
        D3D12_BOX b{0, 0, 0, std::min(src_t.w, dst_t.w), std::min(src_t.h, dst_t.h), 1};
        uint32_t dx = 0;
        uint32_t dy = 0;
        if (listed) {
            GuestRect r = ReadGuestRect(l.src_rects, i);
            b.left = ScaleUnsigned(r.left, dst_scale);
            b.top = ScaleUnsigned(r.top, dst_scale);
            b.right = std::min(ScaleUnsigned(r.right, dst_scale), src_t.w);
            b.bottom = std::min(ScaleUnsigned(r.bottom, dst_scale), src_t.h);
            dx = b.left;
            dy = b.top;
            if (l.dst_points) {
                GuestPoint p = ReadGuestPoint(l.dst_points, i);
                dx = ScaleUnsigned(p.x, dst_scale);
                dy = ScaleUnsigned(p.y, dst_scale);
            }
        }
        if (b.right <= b.left || b.bottom <= b.top || dx >= dst_t.w || dy >= dst_t.h) continue;
        b.right = std::min<UINT>(b.right, b.left + dst_t.w - dx);
        b.bottom = std::min<UINT>(b.bottom, b.top + dst_t.h - dy);
        cl_->CopyTextureRegion(&dl, dx, dy, 0, &sl, &b);
    }
    dst_t.drawn = true;
    dst_t.tick = ++tick_;
    dst_t.written = ++writes_;
    bound_rt_ = bound_ds_ = nullptr;
}

void D3D12Backend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
                        uint32_t dst_points, float src_kx, float src_ky) {
    PerfScope perf_copy{g_perf.copy};
    FlushRightEye();
    for (eye_ = 0; eye_ < Eyes(dst); eye_++) CopyEye(src, dst, count, src_rects, dst_points, src_kx, src_ky);
    eye_ = 0;
}

void D3D12Backend::CopyEye(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
                           uint32_t dst_points, float src_kx, float src_ky) {
    Target* src_t = FindTarget(src, false);
    if (cap_.file && !eye_) {
        const char* from = "memory";
        if (src_t) from = src_t->drawn ? "target" : "idle target";
        fprintf(cap_.file, "%04u copy %08X %s to %08X\n", cap_.i++, src.data, from, dst.data);
    }
    // pixels the CPU made: the copy happens in memory, textures and targets pick it up from there
    if (!src_t || !src_t->drawn) {
        if (!CopySurfaceMemory(src, dst, count, src_rects, dst_points)) {
            LOG_FIRST(8, "d3d12: CopyRects %08X to %08X skipped", src.data, dst.data);
        } else if (Target* dst_t = FindTarget(dst, false)) {
            UploadTarget(*dst_t, dst);
        }
        return;
    }
    Resolve(*src_t);
    Target* dst_t = EnsureTarget(dst, false);
    if (!dst_t || src_t == dst_t) return;
    // pixels the CPU wrote before this copy go in first, a later upload would paint over the copy
    if (LatchCpuWrite(*dst_t)) UploadTarget(*dst_t, dst);
    CopyList l{.count = count, .src_rects = src_rects, .dst_points = dst_points, .kx = src_kx, .ky = src_ky};
    Readable r = ReadableResource(*src_t);
    if (!r.res) return;
    if (src_t->fmt != dst_t->fmt || dst_t->samples > 1 || src_kx != 1 || src_ky != 1) {
        // formats or scales differ, or every sample has to be written: drawn across
        CopyByDraw(*src_t, r.res, *r.state, *dst_t, l);
        return;
    }
    CopyByRegion(*src_t, r.res, *r.state, *dst_t, l);
    if (cap_.file && !eye_) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_copy_%08X", cap_.i, dst_t->data);
        CapSave(*dst_t, name);
    }
}

void D3D12Backend::ResizeSwap() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT rc;
    GetClientRect(hwnd, &rc);
    uint32_t w = std::max<LONG>(rc.right - rc.left, 1);
    uint32_t h = std::max<LONG>(rc.bottom - rc.top, 1);
    // stereoscopic 3D draws its views into a BGRA back buffer: no HDR10 swap chain there
    bool hdr = hdr_.on && app::Get().hdr_output && app::Get().stereo_mode == stereo::kOff;
    if (w == bb_w_ && h == bb_h_ && hdr == hdr_want_) return;
    Flush();
    for (auto& f : frames_) {
        if (f.fence) WaitFence(f.fence);
    }
    for (auto& b : bb_) b.Reset();
    hdr_want_ = hdr;
    hdr_out_ = hdr && ResizeBackBuffers(w, h, kHdr10Format, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
    if (!hdr_out_) ResizeBackBuffers(w, h, kBgra, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
    if (hdr && !hdr_out_) LOGR("Display HDR: the swap chain can't show HDR10, SDR it is");
    CreateBackBufferViews();
    bb_w_ = w;
    bb_h_ = h;
}

// false when the swap chain can't present in that colour space
bool D3D12Backend::ResizeBackBuffers(uint32_t w, uint32_t h, DXGI_FORMAT fmt, DXGI_COLOR_SPACE_TYPE space) {
    UINT flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    if (FAILED(swap_->ResizeBuffers(kFrames, w, h, fmt, flags))) return false;
    UINT support = 0;
    swap_->CheckColorSpaceSupport(space, &support);
    if (!(support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) return false;
    return SUCCEEDED(swap_->SetColorSpace1(space));
}

void D3D12Backend::FinishCapture(const Surface& front) {
    CapStep(Surface{});
    if (Target* f = FindTarget(front, false)) CapSave(*f, "final");
    if (stereo::g_on) {
        eye_ = 1;
        if (Target* f = FindTarget(front, false)) CapSave(*f, "final_right");
        eye_ = 0;
    }
    for (auto& t : cap_tex_) {
        char name[32];
        snprintf(name, sizeof(name), "tex_%08X", t.data);
        D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        CapSave({.res = t.res.Get(), .state = &st, .fmt = t.fmt, .w = t.w, .h = t.h}, name);
    }
    CapCounts();
    fclose(cap_.file);
    cap_.file = nullptr;
    cap_tex_.clear();
    LOGI("d3d12: frame captured to %s", cap_.dir.string().c_str());
}

void D3D12Backend::CapCounts() {
    Flush();
    std::vector<DrawSamples> draws;
    for (const CountedLine& c : cap_.counted) draws.push_back({c.line, query_counts_[c.query]});
    cap_.counted.clear();
    CapPassed(cap_.file, draws);
}

void D3D12Backend::UploadGammaRamp() {
    constexpr uint32_t kRampBytes = 256 * 4;  // one BGRA texel per ramp entry
    ramp_dirty_ = false;
    Alloc a = Upload(kRampBytes + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    bool identity = true;
    for (int i = 0; i < 256; i++) {
        uint8_t* p = a.cpu + i * 4;
        p[0] = ramp_[kRampBlue + i];
        p[1] = ramp_[kRampGreen + i];
        p[2] = ramp_[kRampRed + i];
        p[3] = 255;
        identity &= ramp_[kRampRed + i] == i && ramp_[kRampGreen + i] == i && ramp_[kRampBlue + i] == i;
    }
    gamma_ = !identity;
    Transition(lut_.Get(), lut_state_, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dl{lut_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION sl{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    sl.PlacedFootprint.Offset = a.off;
    sl.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, 256, 1, 1, kRampBytes};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
}

ID3D12Resource* D3D12Backend::PostTarget(int i, uint32_t w, uint32_t h) {
    Post& p = post_[i];
    if (!p.res || p.w != w || p.h != h) {
        if (p.res) CurrentFrame().garbage.push_back(p.res);
        p.res = nullptr;
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC td = Texture2DDesc(kBgra, w, h);
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_CLEAR_VALUE cv{};
        cv.Format = kBgra;
        cv.Color[3] = 1;  // DrawStereoFrame clears the eyes to opaque black
        p.state = D3D12_RESOURCE_STATE_RENDER_TARGET;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, p.state, &cv, IID_PPV_ARGS(&p.res)))) {
            p.res = nullptr;
            p.w = p.h = 0;
            return nullptr;
        }
        p.w = w;
        p.h = h;
        dev_->CreateRenderTargetView(p.res.Get(), nullptr, Cpu(rtv_heap_.Get(), kRtvCount + kFrames + i, rtv_inc_));
    }
    return p.res.Get();
}

// the near-distance measurement: a 1x1 pass over a scene's depth (D3D12 only, ours)
void D3D12Backend::NearPass(ID3D12Resource* depth, D3D12_CPU_DESCRIPTOR_HANDLE rtv, const float p[8]) {
    ID3D12PipelineState* pso = EnsurePassPipeline({.hlsl = kNearHlsl}, DXGI_FORMAT_R32_FLOAT, 1);
    if (!pso) return;
    uint32_t slot = AllocSrvSlots(4);
    for (int i = 0; i < 4; i++) {
        D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
        sv.Format = i == 0 ? kDepthRead : kBgra;
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sv.Texture2D.MipLevels = 1;
        dev_->CreateShaderResourceView(i == 0 ? depth : nullptr, &sv, Cpu(srv_heap_.Get(), slot + i, srv_inc_));
    }
    Alloc cb = Upload(256, 256);
    std::memcpy(cb.cpu, p, 8 * sizeof(float));
    SetBlitTarget(rtv, 1, 1);
    DrawFullScreen(pso, cb.gpu, slot);
}

void D3D12Backend::FsrPass(const char* entry, ID3D12Resource* src, DXGI_FORMAT fmt, const float c[20]) {
    ID3D12PipelineState* pso = EnsurePassPipeline({.hlsl = kFsrHlsl, .ps = entry}, kBgra, 1);
    if (!pso) return;
    uint32_t slot = AllocSrvSlots(2);
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = fmt;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2D.MipLevels = 1;
    dev_->CreateShaderResourceView(src, &sv, Cpu(srv_heap_.Get(), slot, srv_inc_));
    sv.Format = kBgra;
    dev_->CreateShaderResourceView(lut_.Get(), &sv, Cpu(srv_heap_.Get(), slot + 1, srv_inc_));
    Alloc cb = Upload(256, 256);
    std::memcpy(cb.cpu, c, 20 * sizeof(float));
    DrawFullScreen(pso, cb.gpu, slot);
}

void D3D12Backend::BlitFrame(Pic& shown, D3D12_CPU_DESCRIPTOR_HANDLE bb) {
    // 4:3, or the output's own shape (16:9 to 32:9) when the console reports a widescreen display
    float aspect = app::PresentAspect();
    float w = float(view_w_);
    float h = float(view_h_);
    float vw = std::min(w, h * aspect);
    float vh = vw / aspect;
    float uv[4] = {0, 0, 1, 1};
    D3D12_RECT scissor{0, 0, LONG(view_w_), LONG(view_h_)};
    Transition(shown.res, *shown.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    D3D12_RESOURCE_DESC sd = shown.res->GetDesc();
    const app::Settings& s = app::Get();
    // a frame rendered above the output's size (render_percent over 100) is averaged down over a box of its texels
    // per pixel, which is what makes it supersampling; one bilinear tap would skip most of them
    uint32_t taps = uint32_t(std::clamp(std::lround(float(sd.Height) / vh), 1l, 4l));
    // FSR 1: a frame stretched up in either direction (below 100%, or the 4:3 frame widened to a wide screen) is
    // upscaled by easu, never one shrunk in the other; sharpening is rcas on the frame at the output's size
    uint32_t ow = uint32_t(std::max(std::lround(vw), 1l)), oh = uint32_t(std::max(std::lround(vh), 1l));
    bool easu = s.fsr && sd.Width <= ow && sd.Height <= oh && (sd.Width < ow || sd.Height < oh);
    bool rcas = s.sharpening > 0;
    // a pass whose shader or pipeline can't be made falls back to the plain blit, never an undrawn target
    if (easu && !EnsurePassPipeline({.hlsl = kFsrHlsl, .ps = "easu"}, kBgra, 1)) easu = false;
    if (rcas && !EnsurePassPipeline({.hlsl = kFsrHlsl, .ps = "rcas"}, kBgra, 1)) rcas = false;
    ID3D12Resource* out = easu || rcas ? PostTarget(0, ow, oh) : nullptr;
    ID3D12Resource* aa = easu && s.fxaa ? PostTarget(1, uint32_t(sd.Width), sd.Height) : nullptr;
    if (!out || (easu && s.fxaa && !aa)) {
        D3D12_VIEWPORT vp{(w - vw) / 2, (h - vh) / 2, vw, vh, 0, 1};
        cl_->RSSetViewports(1, &vp);
        cl_->RSSetScissorRects(1, &scissor);
        binds_ = {};
        float rows[12];
        Blit(shown.res, shown.fmt, uv, {.gamma = gamma_, .taps = taps, .fxaa = s.fxaa, .colour = FrameColour(rows) ? rows : nullptr});
        frame_box_ = {UINT(std::lround(vp.TopLeftX)), UINT(std::lround(vp.TopLeftY)), 0,
                      UINT(std::lround(vp.TopLeftX + vw)), UINT(std::lround(vp.TopLeftY + vh)), 1};
        return;
    }
    auto ready = [&](int i) {  // post_[i] drawn, to read
        Transition(post_[i].res.Get(), post_[i].state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    };
    auto draw_to = [&](int i) {
        Transition(post_[i].res.Get(), post_[i].state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        SetBlitTarget(Cpu(rtv_heap_.Get(), kRtvCount + kFrames + i, rtv_inc_), post_[i].w, post_[i].h);
    };
    ID3D12Resource* src = shown.res;
    DXGI_FORMAT fmt = shown.fmt;
    if (easu) {
        if (aa) {  // FXAA before the upscale, in the frame's own texels
            draw_to(1);
            Blit(src, fmt, uv, {.fxaa = true});
            ready(1);
            src = aa;
            fmt = kBgra;
        }
        float iw = float(sd.Width), ih = float(sd.Height), fw = float(ow), fh = float(oh);
        float c[20] = {iw / fw, ih / fh, 0.5f * iw / fw - 0.5f, 0.5f * ih / fh - 0.5f,
                       1 / iw, 1 / ih, 1 / iw, -1 / ih,
                       -1 / iw, 2 / ih, 1 / iw, 2 / ih,
                       0, 4 / ih, 0, 0,
                       0, 0, 0, 0};
        draw_to(0);
        FsrPass("easu", src, fmt, c);
    } else {
        draw_to(0);
        Blit(src, fmt, uv, {.taps = taps, .fxaa = s.fxaa});
    }
    ready(0);
    // to the screen, the frame's rectangle on whole pixels so the output's pixels meet the backbuffer's
    float x0 = std::floor((w - float(ow)) / 2), y0 = std::floor((h - float(oh)) / 2);
    cl_->OMSetRenderTargets(1, &bb, FALSE, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    D3D12_VIEWPORT vp{x0, y0, float(ow), float(oh), 0, 1};
    frame_box_ = {UINT(x0), UINT(y0), 0, UINT(x0) + ow, UINT(y0) + oh, 1};
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &scissor);
    binds_ = {};
    float rows[12];
    const float* colour = FrameColour(rows) ? rows : nullptr;  // the title's matrix on the shown frame (not under RCAS)
    if (rcas) {
        // 0 to 100% is 2 to 0 stops below the strongest
        float stops = 2.0f * (1.0f - float(std::min(s.sharpening, 100u)) / 100.0f);
        float c[20] = {std::exp2(-stops), 0, x0, y0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, gamma_ ? 1.0f : 0.0f, 0, 0, 0};
        FsrPass("rcas", out, kBgra, c);
    } else {
        Blit(out, kBgra, uv, {.gamma = gamma_, .colour = colour});
    }
}

// the frame's overlays, laid out for one view; DrawUi draws them, once per eye in stereoscopic 3D
void D3D12Backend::BuildUi() {
    std::lock_guard lock(app::UiLock());
    ImGui_ImplDX12_NewFrame();
    ImGui_ImplWin32_NewFrame();
    if (stereo::g_on) ImGui::GetIO().DisplaySize = ImVec2(float(view_w_), float(view_h_));
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    ImGui::Render();
}

void D3D12Backend::DrawUi() {
    std::lock_guard lock(app::UiLock());
    ID3D12DescriptorHeap* uh[] = {ui_heap_.Get()};
    cl_->SetDescriptorHeaps(1, uh);
    ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), cl_.Get());
}

// the two finished views to the display, through its weaver; false when that failed and nothing was drawn
bool D3D12Backend::WeaveEyes(int left, int right, D3D12_CPU_DESCRIPTOR_HANDLE bb) {
    ID3D12Resource* pair = PostTarget(kPostPair, view_w_ * 2, view_h_);
    if (!pair || !weaver_) return false;
    Transition(pair, post_[kPostPair].state, D3D12_RESOURCE_STATE_COPY_DEST);
    uint32_t x = 0;
    for (int eye : {left, right}) {
        Transition(post_[eye].res.Get(), post_[eye].state, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION dl{pair, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        D3D12_TEXTURE_COPY_LOCATION sl{post_[eye].res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        cl_->CopyTextureRegion(&dl, x, 0, 0, &sl, nullptr);
        x += view_w_;
    }
    Transition(pair, post_[kPostPair].state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    cl_->OMSetRenderTargets(1, &bb, FALSE, nullptr);
    weaver_->SetLinear(app::Get().leiasr_linear_weave);
    bool woven = (weaver_input_ == pair || weaver_->SetInput(pair, view_w_, view_h_)) &&
                 weaver_->Weave(cl_.Get(), bb_w_, bb_h_);
    weaver_input_ = woven ? pair : nullptr;
    Begin();  // the weaver leaves its own heaps and root signature
    return woven;
}

// the two finished views into the newest mailbox set of the headset thread, which shows them on its own schedule
void D3D12Backend::PublishToHeadset(int left, int right) {
    xr::Output::Slot slot;
    if (!xr_->Acquire(slot)) return;
    if (FAILED(queue_->Wait(slot.wait_fence, slot.wait_value))) {  // the headset thread's last read of this set is done
        xr_->Abort(slot);
        return;
    }
    int eye_of[2] = {left, right};
    if (stereo::g_xr_shift.load() == 2) eye_of[1] = eye_of[0];  // a test: the same picture in both eyes
    for (int i = 0; i < 2; i++) {
        Post& p = post_[eye_of[i]];
        Transition(p.res.Get(), p.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION dl{slot.eye[i], D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        D3D12_TEXTURE_COPY_LOCATION sl{p.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
    }
    xr_->Commit(slot, fence_.Get(), fence_value_ + 1, presents_);  // what the next submit signals, as GetReport counts it
}

// each eye's view finished on its own (upscaling, sharpening, overlays), then both put into the backbuffer
void D3D12Backend::DrawStereoFrame(Pic* const eyes[2], uint32_t bi, D3D12_RESOURCE_STATES& bs, bool shot) {
    D3D12_CPU_DESCRIPTOR_HANDLE bb = Cpu(rtv_heap_.Get(), kRtvCount + bi, rtv_inc_);
    if (stereo_mode_ == stereo::kSideBySideFull) view_w_ = std::max(bb_w_ / 2, 1u);
    if (stereo_mode_ == stereo::kOverUnderFull) view_h_ = std::max(bb_h_ / 2, 1u);
    if (stereo_mode_ == stereo::kOpenXR) {  // the headset gets its own size, whatever the window's
        view_w_ = xr::EyeWidth();
        view_h_ = xr::EyeHeight();
    }
    BuildUi();
    for (int eye = 0; eye < 2; eye++) {
        Post& p = post_[kPostEye + eye];
        if (!PostTarget(kPostEye + eye, view_w_, view_h_)) return;
        Transition(p.res.Get(), p.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), kRtvCount + kFrames + kPostEye + eye, rtv_inc_);
        float black[4] = {0, 0, 0, 1};
        cl_->ClearRenderTargetView(rh, black, 0, nullptr);
        cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
        bound_rt_ = bound_ds_ = nullptr;
        if (eyes[eye]) BlitFrame(*eyes[eye], rh);
        if (!shot) {
            DrawUi();
            Begin();  // ImGui leaves its own heap and root signature
        }
    }
    bool swap = app::Get().stereo_swap_eyes;
    int left = kPostEye + (swap ? 1 : 0), right = kPostEye + (swap ? 0 : 1);
    frame_box_ = {0, 0, 0, bb_w_, bb_h_, 1};
    if (stereo_mode_ == stereo::kOpenXR && xr_) PublishToHeadset(left, right);
    if (stereo_mode_ == stereo::kLeiaSR && on_3d_display_) {
        if (WeaveEyes(left, right, bb)) {
            // the woven pixels only make sense on the display: a screenshot is the pair it was made from
            if (shot) {
                frame_box_ = {0, 0, 0, view_w_ * 2, view_h_, 1};
                CopyScreenshot(post_[kPostPair].res.Get(), post_[kPostPair].state);
            }
            return;
        }
        Flush();
        weaver_.reset();
        app::PostNote("LeiaSR stopped working: shown in 2D");
    }
    // half of the output for each eye, squeezed or whole; the left eye's everywhere when there is no weaver
    bool halves = stereo_mode_ != stereo::kLeiaSR && stereo_mode_ != stereo::kOpenXR;  // the window shows the left eye alone
    bool over_under = stereo_mode_ == stereo::kOverUnder || stereo_mode_ == stereo::kOverUnderFull;
    bool squeezed = stereo_mode_ == stereo::kSideBySide || stereo_mode_ == stereo::kOverUnder;
    float w = float(bb_w_) / (halves && !over_under ? 2 : 1), h = float(bb_h_) / (halves && over_under ? 2 : 1);
    cl_->OMSetRenderTargets(1, &bb, FALSE, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    D3D12_RECT scissor{0, 0, LONG(bb_w_), LONG(bb_h_)};
    for (int i = 0; i < (halves ? 2 : 1); i++) {
        Post& p = post_[i ? right : left];
        Transition(p.res.Get(), p.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        D3D12_VIEWPORT vp{i && !over_under ? w : 0, i && over_under ? h : 0, w, h, 0, 1};
        cl_->RSSetViewports(1, &vp);
        cl_->RSSetScissorRects(1, &scissor);
        binds_ = {};
        float uv[4] = {0, 0, 1, 1};
        Blit(p.res.Get(), kBgra, uv, {.taps = squeezed ? 2u : 1u});
    }
    if (shot) CopyScreenshot(bb_[bi].Get(), bs);
}

// eyes: the frame as each eye saw it; 2D uses the first alone
void D3D12Backend::DrawFrame(Pic* const eyes[2], uint32_t bi) {
    Pic* t = eyes[0];
    view_w_ = bb_w_;
    view_h_ = bb_h_;
    D3D12_RESOURCE_STATES bs = D3D12_RESOURCE_STATE_PRESENT;
    Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), kRtvCount + bi, rtv_inc_);
    float black[4] = {0, 0, 0, 1};
    cl_->ClearRenderTargetView(rh, black, 0, nullptr);
    if (stereo::g_on) {
        DrawStereoFrame(eyes, bi, bs, t && g_screenshot.exchange(false));
        Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_PRESENT);
        return;
    }
    if (hdr_out_ && EnsureOutTargets()) {
        DrawHdr10Frame(t, rh, t && g_screenshot.exchange(false));
    } else {
        cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
        bound_rt_ = bound_ds_ = nullptr;
        if (t) BlitFrame(*t, rh);
        if (t && g_screenshot.exchange(false)) {
            CopyScreenshot(bb_[bi].Get(), bs);
            cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
        }
        BuildUi();
        DrawUi();
    }
    Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_PRESENT);
}

// HDR OUTPUT's frame and panel targets at the back buffers' size
bool D3D12Backend::EnsureOutTargets() {
    if (out_[1] && out_w_ == bb_w_ && out_h_ == bb_h_) return true;
    out_w_ = bb_w_;
    out_h_ = bb_h_;
    for (int i = 0; i < 2; i++) {
        if (out_[i]) CurrentFrame().garbage.push_back(std::move(out_[i]));
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC d = Texture2DDesc(kBgra, bb_w_, bb_h_);
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        out_state_[i] = D3D12_RESOURCE_STATE_RENDER_TARGET;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, out_state_[i], nullptr,
                                                 IID_PPV_ARGS(&out_[i])))) {
            LOGE("d3d12: no %ux%u HDR output target", bb_w_, bb_h_);
            out_[1].Reset();
            return false;
        }
        dev_->CreateRenderTargetView(out_[i].Get(), nullptr, Cpu(rtv_heap_.Get(), kOutRtv + i, rtv_inc_));
    }
    return true;
}

// the frame and the panel each into a target of their own, then both into the back buffer as HDR10
void D3D12Backend::DrawHdr10Frame(Pic* t, D3D12_CPU_DESCRIPTOR_HANDLE bb, bool shot) {
    D3D12_CPU_DESCRIPTOR_HANDLE frame = Cpu(rtv_heap_.Get(), kOutRtv, rtv_inc_);
    D3D12_CPU_DESCRIPTOR_HANDLE panel = Cpu(rtv_heap_.Get(), kOutRtv + 1, rtv_inc_);
    float black[4] = {0, 0, 0, 1};
    float clear[4] = {0, 0, 0, 0};
    for (int i = 0; i < 2; i++) Transition(out_[i].Get(), out_state_[i], D3D12_RESOURCE_STATE_RENDER_TARGET);
    cl_->ClearRenderTargetView(frame, black, 0, nullptr);
    cl_->ClearRenderTargetView(panel, clear, 0, nullptr);
    cl_->OMSetRenderTargets(1, &frame, FALSE, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    if (t) BlitFrame(*t, frame);
    if (t && shot) CopyScreenshot(out_[0].Get(), out_state_[0]);  // the frame alone, without the overlays
    cl_->OMSetRenderTargets(1, &panel, FALSE, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    BuildUi();
    DrawUi();
    // DrawUi left ImGui's heap bound
    Begin();
    Pic src[2];
    for (int i = 0; i < 2; i++) {
        src[i].fmt = kBgra;
        src[i].res = out_[i].Get();
        src[i].state = &out_state_[i];
    }
    float p[8] = {hdr_.paper, hdr_.peak};
    DrawPass({.hlsl = kHdr10Hlsl, .in = {&src[0], &src[1]}, .constants = p, .bytes = sizeof(p)}, bb, bb_w_, bb_h_,
             kHdr10Format);
}

void D3D12Backend::ReleaseOldTextures() {
    constexpr uint64_t kSweepEvery = 60;    // presents between sweeps
    constexpr size_t kTexturesKept = 2048;  // no sweep below this many
    constexpr uint64_t kIdleFrames = 600;
    // textures unused for ten seconds go, levels stream theirs in and out
    if (presents_ % kSweepEvery != 0 || textures_.size() <= kTexturesKept) return;
    for (auto it = textures_.begin(); it != textures_.end();) {
        if (it->second.frame + kIdleFrames < presents_) {
            CurrentFrame().garbage.push_back(it->second.res);
            it = textures_.erase(it);
        } else {
            ++it;
        }
    }
}

void D3D12Backend::ResetFrame() {
    Frame& f = CurrentFrame();
    if (f.fence && fence_->GetCompletedValue() < f.fence) {
        auto perf_wait = PerfClock::now();
        WaitFence(f.fence);
        g_perf.wait += PerfMs(perf_wait);
    }
    f.alloc->Reset();
    if (right_cl_) f.alloc_right->Reset();
    f.garbage.clear();
    f.used = 0;
    f.srv = 0;
    cl_->Reset(f.alloc.Get(), nullptr);
    Begin();
    if (diag::Perf()) {
        ReadGpuMarks();
        GpuMark(0);
    }
}

constexpr int kGpuMarks = 3;

void D3D12Backend::GpuMark(int mark) {
    if (!gpu_marks_) {
        D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kFrames * kGpuMarks, 0};
        D3D12_HEAP_PROPERTIES rp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd = BufferDesc(kFrames * kGpuMarks * sizeof(uint64_t));
        uint64_t hz = 0;
        void* p = nullptr;
        if (FAILED(queue_->GetTimestampFrequency(&hz)) || !hz ||
            FAILED(dev_->CreateQueryHeap(&qd, IID_PPV_ARGS(&gpu_marks_))) ||
            FAILED(dev_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                 nullptr, IID_PPV_ARGS(&gpu_marks_rb_))) ||
            FAILED(gpu_marks_rb_->Map(0, nullptr, &p))) {
            gpu_marks_ = nullptr;
            return;
        }
        gpu_marks_map_ = static_cast<const uint64_t*>(p);
        gpu_tick_ms_ = 1000.0 / double(hz);
    }
    uint32_t slot = uint32_t(frame_ % kFrames), q = slot * kGpuMarks + mark;
    cl_->EndQuery(gpu_marks_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q);
    if (mark == kGpuMarks - 1) {
        cl_->ResolveQueryData(gpu_marks_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * kGpuMarks, kGpuMarks,
                              gpu_marks_rb_.Get(), slot * kGpuMarks * sizeof(uint64_t));
        gpu_marks_set_[slot] = true;
    }
}

// this slot's last frame has finished (ResetFrame waited for it)
void D3D12Backend::ReadGpuMarks() {
    uint32_t slot = uint32_t(frame_ % kFrames);
    if (!gpu_marks_map_ || !std::exchange(gpu_marks_set_[slot], false)) return;
    const uint64_t* t = gpu_marks_map_ + slot * kGpuMarks;
    if (t[1] < t[0] || t[2] < t[1]) return;
    g_perf.gpu_scene += double(t[1] - t[0]) * gpu_tick_ms_;
    g_perf.gpu_post += double(t[2] - t[1]) * gpu_tick_ms_;
    g_perf.gpu_frames++;
}

void D3D12Backend::CountFps() {
    fps_n_++;
    auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - fps_t_).count();
    if (el >= 0.5) {
        fps_ = fps_n_ / el;
        fps_n_ = 0;
        fps_t_ = now;
    }
}

void D3D12Backend::CopyScreenshot(ID3D12Resource* src, D3D12_RESOURCE_STATES& state) {
    D3D12_BOX box = frame_box_;
    D3D12_RESOURCE_DESC sd = src->GetDesc();
    box.right = std::min<UINT>(box.right, UINT(sd.Width));
    box.bottom = std::min<UINT>(box.bottom, sd.Height);
    if (box.right <= box.left || box.bottom <= box.top) return;
    uint32_t w = box.right - box.left, h = box.bottom - box.top;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(kBgra, w, h);
    ComPtr<ID3D12Resource> shot;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&shot)))) {
        LOGE("screenshot: no copy of %ux%u", w, h);
        return;
    }
    D3D12_RESOURCE_STATES was = state;
    Transition(src, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dl{shot.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION sl{src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, &box);
    D3D12_RESOURCE_STATES ss = D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(shot.Get(), ss, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(src, state, was);
    shot_ = shot;
    shot_w_ = w;
    shot_h_ = h;
}

// screenshots\<name>_<date>_<time>.png beside the exe; the read-back waits for the frame, the PNG is written off thread
void D3D12Backend::SaveScreenshot() {
    ComPtr<ID3D12Resource> shot = std::move(shot_);
    std::vector<uint8_t> px;
    if (!ReadBack(shot.Get(), shot_w_, shot_h_, px)) {
        LOGE("screenshot: read-back failed");
        return;
    }
    for (size_t i = 3; i < px.size(); i += 4) px[i] = 255;  // opaque, whatever the backbuffer's alpha held
    SYSTEMTIME tm;
    GetLocalTime(&tm);
    wchar_t stamp[64];
    swprintf(stamp, std::size(stamp), L"%ls_%04u-%02u-%02u_%02u-%02u-%02u", app::kGame.name, tm.wYear, tm.wMonth,
             tm.wDay, tm.wHour, tm.wMinute, tm.wSecond);
    std::error_code ec;
    std::filesystem::path dir = app::ExeDir() / "screenshots";
    std::filesystem::create_directories(dir, ec);
    // a name no file has and no earlier screenshot of this run took: those are written off thread, maybe not yet
    static std::unordered_set<std::wstring> taken;
    std::filesystem::path path;
    for (int n = 1;; n++) {
        std::wstring name = std::wstring(stamp) + (n > 1 ? L"_" + std::to_wstring(n) : L"") + L".png";
        path = dir / name;
        if (!std::filesystem::exists(path, ec) && taken.insert(name).second) break;
    }
    texturedumper::WritePngAsync(path, std::move(px), shot_w_, shot_h_, [](bool ok) {
        if (ok) app::PostNote("Screenshot saved to the screenshots folder");
    });
}

// the front buffer's target, or what the hooks show in its place
Pic* D3D12Backend::ShownPicture(Target* t) {
    if (!t) return nullptr;
    Resolve(*t);
    Picture* p = hooks_ ? hooks_->Frame(*this, *t) : nullptr;
    return static_cast<Pic*>(p ? p : ReadTarget(*t));
}

void D3D12Backend::Present(const Surface& front) {
    PerfScope perf_present{g_perf.present};
    FlushRightEye();
    if (shot_) SaveScreenshot();
    if (cap_.file) {
        FinishCapture(front);
    } else if (g_capture.exchange(false) && CaptureOn()) {
        StartCapture(cap_);
    }
    hdr_ = hdr_watch_.Update();
    if (diag::Perf() && gpu_marks_) GpuMark(1);
    ResizeSwap();
    Pic* eyes[2] = {};
    for (eye_ = 0; eye_ < (stereo::g_on ? 2 : 1); eye_++) {
        bool fresh = !FindTarget(front, false);
        Target* t = EnsureTarget(front, false);
        // a target made now has not seen what the CPU wrote before
        bool written = t && fresh && DirtyEpoch(t->data);
        if (t && (written || LatchCpuWrite(*t))) UploadTarget(*t, front);
        eyes[eye_] = ShownPicture(t);
    }
    eye_ = 0;
    if (stereo::g_on) ProbeNear();
    if (ramp_dirty_) UploadGammaRamp();
    Transition(lut_.Get(), lut_state_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    uint32_t bi = swap_->GetCurrentBackBufferIndex();
    DrawFrame(eyes, bi);
    if (diag::Perf() && gpu_marks_) GpuMark(2);
    Submit(false);
    present_fence_[presents_ % (kFrames + 1)].store(fence_value_);
    DeliverReports();
    // a frame missing draws is not shown, the last whole one stays up
    auto now = std::chrono::steady_clock::now();
    bool hold = unfinished_ && now - shown_t_ < kHoldMax;
    unfinished_ = false;
    if (!hold) {
        bool vsync = app::Get().vsync && !xr_;  // a headset paces itself: no wait for the monitor behind the window
        auto perf_swap = PerfClock::now();
        swap_->Present(vsync ? 1 : 0, !vsync && tearing_ ? DXGI_PRESENT_ALLOW_TEARING : 0);
        g_perf.swap += PerfMs(perf_swap);
        shown_t_ = now;
    }

    presents_++;
    presents_seen_.store(presents_);
    frame_++;
    lent_.clear();
    ReleaseOldTextures();
    ResetFrame();
    CountFps();
    if (diag::Perf()) LogPerf();
    ApplySettings();
}

// the slot is not reused before the caller's wait: the title runs at most one present ahead
void D3D12Backend::WaitGpuFrame(uint64_t n) {
    uint64_t fence = present_fence_[n % (kFrames + 1)].load();
    if (fence > fence_->GetCompletedValue()) fence_->SetEventOnCompletion(fence, nullptr);
}

// A perspective draw that writes depth tells how the frame's depth buffer turns into distance. Its vertex program takes
// clip z and w as dot products with c2 and c3, where z = w (1 + e) - near for this projection: the depth kept is
// near / w - e, reversed
void D3D12Backend::NoteProjection(const State& s, const DrawShaders& sh, const PsoKey& k, GuestExtent size,
                                  const DrawConstants& c) {
    if (!sh.prog || !k.zen || !k.zwrite || !bound_rt_ || size.w != guest_w_ || size.h != guest_h_) return;
    const auto& z = s.vsc[kVsConstantBias + 2];
    const auto& w = s.vsc[kVsConstantBias + 3];
    float len = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if (std::fabs(len - 1) > 0.02f) return;
    float slope = (z[0] * w[0] + z[1] * w[1] + z[2] * w[2]) / len;
    float nearest = slope * w[3] - z[3];
    if (std::fabs(slope - 1) > 0.01f || !(nearest > 1e-3f && nearest < 100)) return;
    uint64_t key = SizedTargetKey(mem::VirtualFromPhysical(s.zs.data), true, size.w, size.h);
    float origin = std::fabs(w[3]);
    if (near_.key == key && origin >= near_.origin) return;
    near_.key = key;
    near_.origin = origin;
    near_.scale = c.zparams[0] ? c.zparams[0] * c.zparams[1] : nearest;
    near_.offset = c.zparams[0] ? c.zparams[0] : slope - 1;
}

// reads how near the frame's scene came a few frames ago, and has the GPU find it for this one
void D3D12Backend::ProbeNear() {
    uint64_t key = std::exchange(near_.key, 0);
    menu_ = false;
    if (!app::Get().stereo_auto_convergence) return;
    if (!near_.target) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_R32_FLOAT, 1, 1);
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_HEAP_PROPERTIES rp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd = BufferDesc(kFrames * D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        void* p = nullptr;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, near_.state, nullptr,
                                                 IID_PPV_ARGS(&near_.target))) ||
            FAILED(dev_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                 nullptr, IID_PPV_ARGS(&near_.rb))) ||
            FAILED(near_.rb->Map(0, nullptr, &p))) {
            near_.target = nullptr;
            return;
        }
        near_.map = static_cast<const uint8_t*>(p);
        dev_->CreateRenderTargetView(near_.target.Get(), nullptr, Cpu(rtv_heap_.Get(), kNearView, rtv_inc_));
    }
    // this frame's slot was last written kFrames ago: finished
    uint32_t slot = uint32_t(frame_ % kFrames);
    if (near_.fence[slot] && near_.fence[slot] <= fence_->GetCompletedValue()) {
        std::memcpy(&near_.nearest, near_.map + slot * D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, sizeof(float));
        near_.fence[slot] = 0;
    }
    auto it = targets_.find(key);
    if (!key || it == targets_.end()) {
        // a frame without a scene (a menu, a loading screen): what was near before is gone, and so are the
        // measurements still on their way
        near_.nearest = 0;
        for (uint64_t& f : near_.fence) f = 0;
        return;
    }
    Target& z = it->second;
    Transition(z.res.Get(), z.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(near_.target.Get(), near_.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    float c[8] = {near_.scale, near_.offset};
    NearPass(z.res.Get(), Cpu(rtv_heap_.Get(), kNearView, rtv_inc_), c);
    Transition(near_.target.Get(), near_.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dl{near_.rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dl.PlacedFootprint.Offset = slot * uint64_t(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    dl.PlacedFootprint.Footprint = {DXGI_FORMAT_R32_FLOAT, 1, 1, 1, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT};
    D3D12_TEXTURE_COPY_LOCATION sl{near_.target.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
    near_.fence[slot] = fence_value_ + 1;
}

// The distance on the screen follows the setting, but comes closer while something near fills the picture (a cutscene's
// face, a cockpit): past the convergence it would stand out of the screen further than eyes can follow
void D3D12Backend::UpdateConvergence() {
    constexpr float kOutMost = 1.7f;  // convergence over the nearest distance: how far things may stand out
    constexpr float kCut = 2.5f;      // a change this big is another shot: no glide
    constexpr float kGlide = 3.0f;    // per second
    static auto last = std::chrono::steady_clock::now();
    auto now = std::chrono::steady_clock::now();
    float dt = std::min(std::chrono::duration<float>(now - last).count(), 0.1f);
    last = now;
    float want = float(std::max(app::Get().stereo_convergence, 1u));
    if (app::Get().stereo_auto_convergence && near_.nearest > 0) want = std::min(want, near_.nearest * kOutMost);
    float ratio = convergence_ > 0 ? want / convergence_ : 0;
    if (ratio > kCut || ratio < 1 / kCut) convergence_ = want;
    else convergence_ *= std::pow(ratio, 1 - std::exp(-kGlide * dt));
    if (diag::Perf() && presents_ % 120 == 0) LOGI("stereo: nearest %.2f, convergence %.2f", near_.nearest, convergence_);
}

// the stereoscopic 3D settings, between frames
void D3D12Backend::ApplyStereo() {
    constexpr uint64_t kDisplayCheckEvery = 30;  // presents
    uint32_t mode = app::Get().stereo_mode;
    if (mode != stereo_mode_) {
        if (weaver_ || xr_) {
            Flush();  // the GPU is done with what the weaver holds, and the headset's copies are queued behind it
            weaver_.reset();
            xr_.reset();
        }
        weaver_input_ = nullptr;
        stereo_mode_ = mode;
        xr_pending_ = mode == stereo::kOpenXR;
        if (mode == stereo::kLeiaSR) {
            std::string error;
            weaver_ = leiasr::Create(dev_.Get(), app::Window(), error);
            if (!weaver_) {
                LOGW("stereo: %s", error.c_str());
                app::PostNote(error);
            }
            on_3d_display_ = true;
        }
        LOGR("stereo: %s", app::StereoModeName(mode));
    }
    // a relaunched game opens its headset session only once the previous instance has left: with two sessions the
    // runtime gives the headset back to its home screen when the old one exits, and the new one stays unseen
    if (xr_pending_ && !app::HandingOver() && app::PreviousInstanceGone()) {
        xr_pending_ = false;
        std::string error;
        xr_ = xr::Create(dev_.Get(), error);
        if (!xr_) {
            LOGW("stereo: %s", error.c_str());
            app::PostNote(error);
        } else {
            LOGR("stereo: headset ready, runtime %s", xr_->RuntimeName().c_str());
        }
    }
    if (xr_ && !xr_->Alive()) {
        Flush();
        xr_.reset();
        app::PostNote("VR headset stopped: shown in 2D (press F11 twice to try again)");
    }
    if (xr_ && stereo::g_xr_recenter.exchange(false)) xr_->Recenter();
    bool on = mode != stereo::kOff && (mode != stereo::kLeiaSR || weaver_) && (mode != stereo::kOpenXR || xr_);
    if (weaver_ && presents_ % kDisplayCheckEvery == 0) on_3d_display_ = weaver_->OnDisplay();
    if (stereo::g_on && !on) {
        for (auto it = targets_.begin(); it != targets_.end();) {
            auto at = it++;
            if (at->first & kKeyRightEye) ReleaseTarget(at);
        }
    }
    stereo::g_on = on;
    if (on) UpdateConvergence();
}

void D3D12Backend::ApplySettings() {
    if (texturedumper::Update()) ReleasePackTextures();
    ApplyStereo();
    float want = app::RenderScale(guest_h_);
    bool remake = hooks_ && hooks_->Settings();
    uint32_t msaa = msaa_;
    if (app::Get().msaa != msaa_set_) {
        msaa_set_ = app::Get().msaa;
        msaa = Samples(msaa_set_);
    }
    if (std::fabs(want - scale_) > 1e-4f || remake || msaa != msaa_) {
        Flush();
        msaa_ = msaa;
        for (auto& [key, tg] : targets_) (tg.depth ? free_dsv_ : free_rtv_).push_back(tg.view);
        targets_.clear();
        for (auto& [data, m] : target_mips_) ReleaseTargetMips(m);
        target_mips_.clear();
        scale_ = want;
        bound_rt_ = bound_ds_ = nullptr;
        ReleasePictures();
        if (hooks_) hooks_->Reset(*this);
    }
}

// the target resolved, then shrunk with o when it is not guest sized BGRA; res null on failure
D3D12Backend::CopySource D3D12Backend::PrepareCopySource(Target& t, const ShrinkOptions& o) {
    Resolve(t);
    Readable r = ReadableResource(t);
    CopySource out{r.res, nullptr};
    if (!r.res) return out;
    if (t.w != t.gw || t.h != t.gh || t.fmt != kBgra) {
        out.down = Shrink(r.res, *r.state, t.fmt, t.gw, t.gh, o);
        out.res = out.down.Get();
    } else {
        Transition(r.res, *r.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    }
    return out;
}

// long unused: the title freed it and other data is at this address now
bool D3D12Backend::TargetStale(uint32_t data) const {
    auto it = target_used_.find(data);
    uint64_t used = it == target_used_.end() ? 0 : it->second;
    return frame_ - used > kStaleFrames;
}

bool D3D12Backend::ReadPicture(uint32_t data, kernel::HostPicture& out) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || TargetStale(data)) return false;
    Target& t = it->second;
    out.w = t.w;
    out.h = t.h;
    // drawn into a copy of its own size, which is always BGRA
    Resolve(t);
    Readable r = ReadableResource(t);
    if (!r.res) return false;
    ComPtr<ID3D12Resource> full = Shrink(r.res, *r.state, t.fmt, t.w, t.h, {});
    return full && ReadBack(full.Get(), t.w, t.h, out.px);
}

// the CPU reads a surface the GPU drew: bring the pixels back
void D3D12Backend::Sync(uint32_t data, uint32_t) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || !it->second.drawn || TargetStale(data)) return;
    PerfScope perf_sync{g_perf.sync};
    g_perf.syncs++;
    if (diag::Perf()) {
        LOG_FIRST(16, "perf: read-back of %08X (%ux%u guest, %ux%u host)", data, it->second.gw, it->second.gh,
                  it->second.w, it->second.h);
    }
    Target& t = it->second;
    // src.down, when there is one, stays alive until ReadBack is done
    CopySource src = PrepareCopySource(t, {});
    if (!src.res) return;
    std::vector<uint8_t> px;
    if (!ReadBack(src.res, t.gw, t.gh, px)) return;
    // color targets are 32 bit linear in guest memory, the pitch rounds to 64 bytes
    uint32_t pitch = GuestPitch(t.gw);
    uint8_t* guest = static_cast<uint8_t*>(kernel::HostPtr(data));
    for (uint32_t y = 0; y < t.gh; y++) std::memcpy(guest + size_t(y) * pitch, &px[size_t(y) * t.gw * 4], t.gw * 4);
    t.read = std::move(px);
    t.drawn = false;
    t.sig = MemSig(t.data, t.bytes);
    // the left eye's pixels are in guest memory now: no CPU write to the right eye's picture, what changes next is
    if (Target* right = RightEyeOf(data); right && right->gw == t.gw && right->gh == t.gh) {
        right->read = t.read;
        right->drawn = false;
        right->sig = t.sig;
    }
}

// A NOOVERWRITE lock: the console reads whatever the GPU has finished, so a surface locked every frame gets the newest
// finished copy (a frame or two old) and the CPU never waits on the GPU; one locked now and then still waits in Sync
void D3D12Backend::SyncLate(uint32_t data) {
    if (!DeliverLate(data)) Sync(data, 0);
    RecordLate(data);
}

bool D3D12Backend::DeliverLate(uint32_t data) {
    std::lock_guard lock(late_lock_);
    auto it = late_.find(data);
    if (it == late_.end()) return false;
    Late& l = it->second;
    uint64_t done = fence_->GetCompletedValue();
    uint64_t now = presents_seen_.load();
    int best = -1;
    for (int i = 0; i < kFrames; i++) {
        bool finished = l.fence[i] && l.fence[i] <= done;
        bool recent = now - l.frame[i] <= uint64_t(kFrames) + 1;
        bool newest = best < 0 || l.fence[i] > l.fence[best];
        if (finished && recent && newest) best = i;
    }
    if (best < 0) {
        if (diag::Perf()) {
            LOG_FIRST(16, "perf: late %08X nothing finished: done %llu now %llu, slots %llu/%llu %llu/%llu %llu/%llu",
                      data, (unsigned long long)done, (unsigned long long)now, (unsigned long long)l.fence[0],
                      (unsigned long long)l.frame[0], (unsigned long long)l.fence[1], (unsigned long long)l.frame[1],
                      (unsigned long long)l.fence[2], (unsigned long long)l.frame[2]);
        }
        return false;
    }
    if (l.fence[best] > l.delivered) {
        uint8_t* p = nullptr;
        // the last row is not padded to the pitch: a range to the end of the pitch fails to map
        D3D12_RANGE rr{0, size_t(l.row_pitch) * (l.gh - 1) + l.gw * 4};
        if (FAILED(l.rb[best]->Map(0, &rr, reinterpret_cast<void**>(&p)))) return false;
        uint32_t pitch = GuestPitch(l.gw);
        uint8_t* dst = static_cast<uint8_t*>(kernel::HostPtr(data));
        for (uint32_t y = 0; y < l.gh; y++) std::memcpy(dst + size_t(y) * pitch, p + size_t(y) * l.row_pitch, l.gw * 4);
        D3D12_RANGE none{0, 0};
        l.rb[best]->Unmap(0, &none);
        l.delivered = l.fence[best];
    }
    return true;
}

// a slot set for another size: its buffers go with the frame
void D3D12Backend::ResetLate(Late& l, const Target& t) {
    auto& garbage = CurrentFrame().garbage;
    for (auto& r : l.rb) {
        if (r) garbage.push_back(r);
    }
    if (l.down) garbage.push_back(l.down);
    l = Late{};
    l.gw = t.gw;
    l.gh = t.gh;
}

// the target as a guest sized BGRA copy source, shrunk into l.down when it is not one already
ID3D12Resource* D3D12Backend::PrepareLateSource(Target& t, Late& l) {
    ShrinkOptions reuse{.into = l.down.Get(), .into_state = l.down_state};
    CopySource src = PrepareCopySource(t, reuse);
    if (src.down) {
        l.down = src.down;
        l.down_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
    }
    return src.res;
}

// src into the readback buffer of the slot, made on first use
void D3D12Backend::RecordLateCopy(Late& l, uint32_t slot, ID3D12Resource* src) {
    D3D12_RESOURCE_DESC rd = src->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size;
    UINT64 bytes;
    dev_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &rows, &row_size, &bytes);
    if (!l.rb[slot]) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd = BufferDesc(bytes);
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                 nullptr, IID_PPV_ARGS(&l.rb[slot])))) {
            return;
        }
    }
    D3D12_TEXTURE_COPY_LOCATION dl{l.rb[slot].Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dl.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION sl{src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
    l.row_pitch = fp.Footprint.RowPitch;
    l.fence[slot] = fence_value_ + 1;  // the next Submit carries it
    l.frame[slot] = presents_;
    l.next = (slot + 1) % kFrames;
}

void D3D12Backend::RecordLate(uint32_t data) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || TargetStale(data)) return;
    Target& t = it->second;
    PerfScope perf_sync{g_perf.sync};
    g_perf.lates++;
    // what DeliverLate or Sync left in guest memory is no CPU write to upload back
    t.sig = MemSig(t.data, t.bytes);
    t.read.clear();
    if (Target* right = RightEyeOf(data)) {
        right->sig = t.sig;
        right->read.clear();
    }
    std::lock_guard lock(late_lock_);
    Late& l = late_[data];
    if (l.gw != t.gw || l.gh != t.gh) {
        if (diag::Perf()) LOG_FIRST(16, "perf: late %08X ring reset, %ux%u -> %ux%u", data, l.gw, l.gh, t.gw, t.gh);
        ResetLate(l, t);
    }
    // a copy for a later lock, unless the GPU is a whole ring behind
    uint32_t slot = l.next;
    if (l.fence[slot] > fence_->GetCompletedValue()) return;
    ID3D12Resource* src = PrepareLateSource(t, l);
    if (!src) return;
    RecordLateCopy(l, slot, src);
}

// filters src into a new w x h target, left as a copy source
ComPtr<ID3D12Resource> D3D12Backend::Shrink(ID3D12Resource* src, D3D12_RESOURCE_STATES& st, DXGI_FORMAT fmt,
                                            uint32_t w, uint32_t h, const ShrinkOptions& o) {
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, w, h);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE cv{};
    cv.Format = td.Format;
    ComPtr<ID3D12Resource> down = o.into;
    D3D12_RESOURCE_STATES down_state = o.into ? o.into_state : D3D12_RESOURCE_STATE_RENDER_TARGET;
    g_perf.shrinks++;
    if (free_rtv_.empty()) return nullptr;
    if (down) {
        Transition(down.Get(), down_state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    } else if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td,
                                                    D3D12_RESOURCE_STATE_RENDER_TARGET, &cv, IID_PPV_ARGS(&down)))) {
        return nullptr;
    }
    // borrows the next free view without taking it, only for this recording
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), free_rtv_.back(), rtv_inc_);
    dev_->CreateRenderTargetView(down.Get(), nullptr, rh);
    Transition(src, st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    SetBlitTarget(rh, w, h);
    float uv[4] = {0, 0, 1, 1};
    Blit(src, fmt, uv, {.alpha = true, .taps = o.taps, .mul = o.mul});
    Transition(down.Get(), down_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    return down;
}

// a BGRA copy source to the CPU, rows packed; waits for the GPU
bool D3D12Backend::ReadBack(ID3D12Resource* res, uint32_t w, uint32_t h, std::vector<uint8_t>& out) {
    D3D12_RESOURCE_DESC rd = res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size;
    UINT64 bytes;
    dev_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &rows, &row_size, &bytes);
    ComPtr<ID3D12Resource> rb;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(bytes);
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&rb)))) {
        return false;
    }
    D3D12_TEXTURE_COPY_LOCATION dl{rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dl.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION sl{res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
    Flush();
    uint8_t* p = nullptr;
    rb->Map(0, nullptr, reinterpret_cast<void**>(&p));
    out.resize(size_t(w) * h * 4);
    for (uint32_t y = 0; y < h; y++) std::memcpy(&out[size_t(y) * w * 4], p + size_t(y) * fp.Footprint.RowPitch, w * 4);
    rb->Unmap(0, nullptr);
    return true;
}

void D3D12Backend::CapSave(const CapImage& img, const char* name) {
    ComPtr<ID3D12Resource> down = Shrink(img.res, *img.state, img.fmt, img.w, img.h, {.mul = img.mul});
    std::vector<uint8_t> px;
    if (down && ReadBack(down.Get(), img.w, img.h, px)) WriteBmp(cap_, name, px, img.w, img.h);
}

void D3D12Backend::CapSave(Target& t, const char* name) {
    DXGI_FORMAT fmt = t.depth ? kDepthRead : t.fmt;
    float mul = t.depth ? 1 : t.range;
    Readable r = ReadableResource(t);
    if (r.res) CapSave({.res = r.res, .state = r.state, .fmt = fmt, .w = t.gw, .h = t.gh, .mul = mul}, name);
}

// the frame moves to another target: save the one it leaves
void D3D12Backend::CapStep(const Surface& rt) {
    uint32_t d = rt.header ? mem::VirtualFromPhysical(rt.data) : 0;
    if (d == cap_.rt) return;
    auto it = targets_.find(TargetMapKey(cap_.rt, false));
    if (cap_.rt && it != targets_.end()) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_%08X", cap_.i, cap_.rt);
        CapSave(it->second, name);
    }
    auto z = targets_.find(TargetMapKey(cap_.rt, true));
    if (cap_.rt && z != targets_.end()) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_%08X_z", cap_.i, cap_.rt);
        CapSave(z->second, name);
    }
    cap_.rt = d;
}

void D3D12Backend::Capture(TargetBase& base, const char* tag, float mul) {
    if (!cap_.file) return;
    Target& t = static_cast<Target&>(base);
    char name[32];
    snprintf(name, sizeof(name), "%04u_%s_%08X", cap_.i, tag, t.data);
    Readable r = ReadableResource(t);
    if (r.res) CapSave({.res = r.res, .state = r.state, .fmt = t.fmt, .w = t.gw, .h = t.gh, .mul = mul}, name);
}

void D3D12Backend::SetGamma(const uint8_t* ramp) {
    std::memcpy(ramp_, ramp, sizeof(ramp_));
    ramp_dirty_ = true;
}

}  // namespace

std::unique_ptr<Backend> CreateBackend() { return std::make_unique<D3D12Backend>(); }

}  // namespace gpu
