// ShadowToe then Sharpen in one pass, the frame written as the including shader defines: OUT_IMAGE (the Rgba16f
// image), OUT_YUYV or OUT_RGB8 (packed into a converter's buffer, pack.glsl). With BG_BLUR or BG_IMAGE, the background
// variant: the sharpened frame is composited over the background (below) before it is written.
//
// Sharpen (chains.AdaptiveSharpen with the pre-chain sigma): OpenCV float YCrCb, detail = y - GaussianBlur(y, sigma
// 1.2: 11 taps, BORDER_REFLECT_101), y += amount * detail * clip((|detail| - thr) / thr, 0, 1), back to RGB. Not
// clipped. The toe (toe.glsl) is pointwise: every texel this pass reads, the blur's halo included, is toed as it is
// loaded, rounded to fp16 as the toe's own pass stores it, so the result is that of the two passes, bit for bit.
//
// A workgroup sharpens a 32x32 tile, each invocation a run of 4 pixels along x (two YUYV words, three rgb24 words);
// the separable blur runs in shared memory (rows, then columns). The width must be a multiple of 4.
//
// Background (bench/background.py SPEC 6): out = bg + alpha (fg - bg), fg the sharpened pixel, alpha the matte
// clamp(A' y + B', 0, 1) of the pixel's own toed luma y with (A', B') bilinear from GuideAB, remapped by the edge
// (background.glsl `edge_remap`); without a mask alpha = 0 (out = bg). bg: BG_BLUR the blurred (I w, w) of BlurV,
// bilinear at the pixel, rgb / max(w, 1e-12); BG_IMAGE the picture's k / 255. A run's 4 pixels share one low-resolution
// block (RUN = LO), so an invocation loads its 3x2 texel neighbourhood once.

#include "common.glsl"
#include "toe.glsl"
#include "pack.glsl"
#if defined(BG_BLUR) || defined(BG_IMAGE)
#define BACKGROUND
#include "background.glsl"
#endif

layout(local_size_x = 8, local_size_y = 32) in;

const int TW = 32;          // tile width
const int TH = 32;          // tile height
const int RUN = 4;          // pixels per invocation, along x
const int R = 5;            // radius of the 11-tap kernel
const int SW = TW + 2 * R;  // tile with its halo
const int SH = TH + 2 * R;
const int THREADS = TW / RUN * TH;
// The unsharp amount is a push constant (the look's sharpness).

layout(binding = 0, rgba16f) uniform readonly image2D src;
#ifdef OUT_IMAGE
layout(binding = 1, rgba16f) uniform writeonly image2D dst;
#else
layout(binding = 1, std430) writeonly buffer Out { uint words[]; } dst;
#endif
#ifdef BACKGROUND
layout(binding = 2, rg32f) uniform readonly image2D coef;        // (A, B) at 480x270
#ifdef BG_BLUR
layout(binding = 3, rgba32f) uniform readonly image2D blurred;   // the blurred (I w, w) at 480x270
#else
layout(binding = 3, rgba16f) uniform readonly image2D picture;   // the picture, k / 255 rounded to fp16
#endif
#endif

layout(push_constant) uniform P {
    uint w;
    uint h;
    float thr;
    float amount;
    float k[R + 1];   // kernel taps by distance from the centre
    float b;          // the toe's black point (no toe when b <= TOE_BLACK) and its b_eff (toe.glsl)
    float b_eff;
#ifdef BACKGROUND
    uint has_mask;    // 0: no mask, the whole frame is background (coef is not read)
    float edge_lo;    // the edge's alpha remap (background.glsl edge_remap)
    float edge_k;
#endif
} pc;

#ifdef REACTIONS
#include "reactions.glsl"
#endif

shared float ys[SH][SW];
shared float rows[SH][TW];

int reflect101(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

// The toe's output at q.
vec3 toed(ivec2 q) {
    return shadow_toe(imageLoad(src, q).rgb, pc.b, pc.b_eff);
}

void main() {
    ivec2 tile = ivec2(gl_WorkGroupID.xy) * ivec2(TW, TH);
    ivec2 base = tile - R;
    int lid = int(gl_LocalInvocationIndex);
    for (int i = lid; i < SW * SH; i += THREADS) {
        int ly = i / SW, lx = i % SW;
        ivec2 q = ivec2(reflect101(base.x + lx, int(pc.w)), reflect101(base.y + ly, int(pc.h)));
        ys[ly][lx] = luma601(toed(q));
    }
    barrier();
    for (int i = lid; i < SH * TW; i += THREADS) {
        int ly = i / TW, lx = i % TW;
        float acc = 0.0;
        for (int d = -R; d <= R; d++) acc += pc.k[abs(d)] * ys[ly][lx + R + d];
        rows[ly][lx] = acc;
    }
    barrier();

    ivec2 l = ivec2(gl_LocalInvocationID.xy) * ivec2(RUN, 1);
    ivec2 p = tile + l;
    if (p.x >= int(pc.w) || p.y >= int(pc.h)) return;
    vec3 o[RUN];
#ifdef BACKGROUND
    // The run's low-resolution neighbourhood: (A, B) and the blurred (I w, w) at the 3 texel columns around its block
    // on its two texel rows.
    ivec2 lo = imageSize(coef);
    RunTaps taps = run_taps(p, lo);
    vec2 ab[2][3];
#ifdef BG_BLUR
    vec4 u[2][3];
#endif
    for (int k = 0; k < 3; k++) {
        int x = lo_texel(p.x / LO, k, lo.x);
        if (pc.has_mask != 0u) {
            ab[0][k] = imageLoad(coef, ivec2(x, taps.y0)).rg;
            ab[1][k] = imageLoad(coef, ivec2(x, taps.y1)).rg;
        }
#ifdef BG_BLUR
        u[0][k] = imageLoad(blurred, ivec2(x, taps.y0));
        u[1][k] = imageLoad(blurred, ivec2(x, taps.y1));
#endif
    }
#endif
    for (int j = 0; j < RUN; j++) {
        float blur = 0.0;
        for (int d = -R; d <= R; d++) blur += pc.k[abs(d)] * rows[l.y + R + d][l.x + j];

        vec3 c = toed(p + ivec2(j, 0));
        float y = luma601(c);
#ifdef BACKGROUND
        float a = pc.has_mask != 0u ? edge_remap(matte(run_lerp2(ab, taps, j), y), pc.edge_lo, pc.edge_k) : 0.0;
#endif
        float cr = (c.r - y) * 0.713 + 0.5;
        float cb = (c.b - y) * 0.564 + 0.5;
        float detail = y - blur;
        y += pc.amount * detail * clamp((abs(detail) - pc.thr) / pc.thr, 0.0, 1.0);
        cr -= 0.5;
        cb -= 0.5;
#ifdef BACKGROUND
#ifdef BG_BLUR
        vec4 uj = run_lerp4(u, taps, j);
        precise vec3 bg = uj.rgb / max(uj.a, 1e-12);
#else
        vec3 bg = floor(imageLoad(picture, p + ivec2(j, 0)).rgb * 255.0 + 0.5) / 255.0;
#endif
        vec3 fg = vec3(y + 1.403 * cr, y - 0.714 * cr - 0.344 * cb, y + 1.773 * cb);
        precise vec3 v = bg + a * (fg - bg);
        o[j] = px16(v).rgb;
#else
        o[j] = px16(vec3(y + 1.403 * cr, y - 0.714 * cr - 0.344 * cb, y + 1.773 * cb)).rgb;
#endif
#ifdef REACTIONS
        o[j] = reaction_over(o[j], p + ivec2(j, 0));
#endif
    }

#if defined(OUT_IMAGE)
    for (int j = 0; j < RUN; j++) imageStore(dst, p + ivec2(j, 0), vec4(o[j], 1.0));
#elif defined(OUT_YUYV)
    uint i = (uint(p.y) * pc.w + uint(p.x)) / 2u;   // as rgba_to_yuyv.comp: a word per pixel pair
    dst.words[i] = pack_yuyv(o[0], o[1]);
    dst.words[i + 1u] = pack_yuyv(o[2], o[3]);
#elif defined(OUT_RGB8)
    uint i = (uint(p.y) * pc.w + uint(p.x)) / 4u * 3u;   // as rgba_to_rgb8.comp: three words per 4 pixels
    uvec3 a = pack_rgb8(o[0]), b = pack_rgb8(o[1]), c = pack_rgb8(o[2]), d = pack_rgb8(o[3]);
    dst.words[i + 0u] = a.r | (a.g << 8) | (a.b << 16) | (b.r << 24);
    dst.words[i + 1u] = b.g | (b.b << 8) | (c.r << 16) | (c.g << 24);
    dst.words[i + 2u] = c.b | (d.r << 8) | (d.g << 16) | (d.b << 24);
#endif
}
