// Deblock (chains.deblock_luma), fused, one 32x32 tile per workgroup:
//   1. y = OpenCV YCrCb Y of the input (snapped to the 8-bit grid), tile plus a 2-pixel halo, in shared memory
//   2. vertical block edges x = 8k (k = 1 .. w/8 - 1) on every tile row: where the step d = q0 - p0 is below t
//      and both sides are flat (|p1 - p0|, |q1 - q0| < t/2), spread it over p1 p0 | q0 q1 as d/8, 3d/8, -3d/8, -d/8
//   3. horizontal block edges y = 8k likewise, on the vertically filtered values
//   4. y (R32f), y8 = INTER_AREA half of trunc(y * 255) as u8: (sum of the 2x2 block + 2) >> 2, and with
//      DEBLOCK_X x = YCrCb -> RGB of (deblocked y, the input's Cr/Cb) (common.glsl's deblock_x)
// Block edges never reach past the image (p1 >= 6, q1 <= size - 7), so clamped halo loads never matter.

#include "common.glsl"

layout(local_size_x = 16, local_size_y = 16) in;

layout(binding = 0, rgba16f) uniform readonly image2D src;
layout(binding = 1) readonly buffer Scal { float s[]; } scal;
layout(binding = 2, r32f) uniform writeonly image2D ydst;
#ifdef DEBLOCK_X
layout(binding = 3, rgba16f) uniform writeonly image2D x;
layout(binding = 4, r8) uniform writeonly image2D y8;
#else
layout(binding = 3, r8) uniform writeonly image2D y8;
#endif

layout(push_constant) uniform P {
    uint w;   // multiples of 8
    uint h;
    uint t_index;   // t = scal.s[t_index]
} pc;

#define T 32
#define HALO 2
#define S (T + 2 * HALO)
#define EDGES (T / 8 + 1)   // edges touching a tile row: at the tile's left edge .. right edge

shared float ys[S * S];

// Filter the edge between a[i0 + step] and a[i0 + 2 step] (p1 at i0).
void edge(int i0, int step, float t) {
    float p1 = ys[i0];
    float p0 = ys[i0 + step];
    float q0 = ys[i0 + 2 * step];
    float q1 = ys[i0 + 3 * step];
    float d = q0 - p0;
    float m = (abs(d) < t && abs(p1 - p0) < t * 0.5 && abs(q1 - q0) < t * 0.5) ? d : 0.0;
    ys[i0] = p1 + m * 0.125;
    ys[i0 + step] = p0 + (3.0 * m) * 0.125;
    ys[i0 + 2 * step] = q0 - (3.0 * m) * 0.125;
    ys[i0 + 3 * step] = q1 - m * 0.125;
}

void main() {
    ivec2 o = ivec2(gl_WorkGroupID.xy) * T;   // tile origin, a multiple of 8
    ivec2 hi = ivec2(pc.w, pc.h) - 1;
    uint li = gl_LocalInvocationIndex;
    for (uint i = li; i < S * S; i += 256u) {
        ivec2 q = clamp(o - HALO + ivec2(i % S, i / S), ivec2(0), hi);
        ys[i] = luma601(snap8(imageLoad(src, q).rgb));
    }
    barrier();
    float t = scal.s[pc.t_index];
    int nx = int(pc.w) / 8 - 1;
    int ny = int(pc.h) / 8 - 1;
    // vertical edges: S rows x EDGES edges
    if (li < uint(S * EDGES)) {
        int r = int(li) / EDGES;
        int k = o.x / 8 + int(li) % EDGES;   // edge at x = 8k, p1 at 8k - 2 = tile column 8k - 2 - o.x + HALO
        if (k >= 1 && k <= nx) edge(r * S + 8 * k - o.x, 1, t);
    }
    barrier();
    // horizontal edges: T columns x EDGES edges
    if (li < uint(T * EDGES)) {
        int c = int(li) % T + HALO;
        int k = o.y / 8 + int(li) / T;
        if (k >= 1 && k <= ny) edge((8 * k - o.y) * S + c, S, t);
    }
    barrier();
    ivec2 b = ivec2(gl_LocalInvocationID.xy);   // one 2x2 block per invocation
    ivec2 q = o / 2 + b;
    if (2 * q.x >= int(pc.w) || 2 * q.y >= int(pc.h)) return;
    int sum = 0;
    for (int k = 0; k < 4; k++) {
        ivec2 l = 2 * b + ivec2(k & 1, k >> 1);
        ivec2 p = o + l;
        float yd = ys[(l.y + HALO) * S + l.x + HALO];
        imageStore(ydst, p, vec4(yd));
#ifdef DEBLOCK_X
        imageStore(x, p, deblock_x(imageLoad(src, p).rgb, yd));
#endif
        sum += clamp(int(yd * 255.0), 0, 255);
    }
    imageStore(y8, q, vec4(float((sum + 2) >> 2) / 255.0));
}
