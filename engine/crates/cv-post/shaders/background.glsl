// The background stage (bench/background.py SPEC): what its passes (mask_state, guide_lo, guide_ab, blur_down, the
// test pass bg_alpha) and the final pass's background variants (sharpen.glsl with BG_BLUR or BG_IMAGE) share.
//
// Arithmetic follows the prototype's float32 numpy order: a `precise` result is computed operation by operation, each
// rounded on its own (no fused multiply-add). Bilinear sampling is computed from texel loads, never the sampler (its
// 8-bit weights would not match).

const int LO = 4;   // the low resolution's factor: 480x270 at 1080p

// a + f (b - a) (background.py `_lerp`).
float lerp1(float a, float b, float f) {
    precise float r = a + f * (b - a);
    return r;
}

vec2 lerp2(vec2 a, vec2 b, float f) {
    precise vec2 r = a + f * (b - a);
    return r;
}

vec4 lerp4(vec4 a, vec4 b, float f) {
    precise vec4 r = a + f * (b - a);
    return r;
}

// One axis of `bilinear` at the continuous texel coordinate x (texel centres at integers) on n texels: x clamped to
// [0, n - 1], i0 = floor(x), f = x - i0, i1 = min(i0 + 1, n - 1).
void bilin_axis(float x, int n, out int i0, out int i1, out float f) {
    x = clamp(x, 0.0, float(n - 1));
    float fl = floor(x);
    i0 = int(fl);
    i1 = min(i0 + 1, n - 1);
    f = x - fl;
}

// The low-resolution taps of the full-resolution pixel coordinate p on an axis of n low-resolution texels
// (x = (p + 0.5) / LO - 0.5, exact in float32), as indices into the three texels around p's block, P / LO - 1 ..
// P / LO + 1 (clamped to the image, they always hold both taps).
void lo_taps(int p, int n, out int l0, out int l1, out float f) {
    int i0, i1;
    bilin_axis((float(p) + 0.5) * 0.25 - 0.5, n, i0, i1, f);
    int first = p / LO - 1;
    l0 = i0 - first;
    l1 = i1 - first;
}

// The texel index k (0..2) of the three around block b on an axis of n texels.
int lo_texel(int b, int k, int n) {
    return clamp(b - 1 + k, 0, n - 1);
}

// The matte: alpha = clamp(A y + B, 0, 1) from the bilinear (A, B) and the luma y of the pixel's own image.
float matte(vec2 ab, float y) {
    precise float a = ab.x * y + ab.y;
    return clamp(a, 0.0, 1.0);
}

// The edge's remap of the composite's alpha: clamp((alpha - lo) k, 0, 1); the identity at lo 0, k 1.
float edge_remap(float alpha, float lo, float k) {
    precise float a = (alpha - lo) * k;
    return clamp(a, 0.0, 1.0);
}

// The bilinear taps of a run of LO pixels p .. p + (LO - 1, 0) (p.x a multiple of LO) on the low resolution n: the
// texel rows y0, y1 of the run's pixel row and their weight fy, and per pixel the indices of its two texel columns
// among the three lo_texel(p.x / LO, 0 .. 2, n.x), and their weight.
struct RunTaps {
    int y0;
    int y1;
    float fy;
    int l0[LO];
    int l1[LO];
    float fx[LO];
};

RunTaps run_taps(ivec2 p, ivec2 n) {
    RunTaps t;
    bilin_axis((float(p.y) + 0.5) * 0.25 - 0.5, n.y, t.y0, t.y1, t.fy);
    for (int j = 0; j < LO; j++) lo_taps(p.x + j, n.x, t.l0[j], t.l1[j], t.fx[j]);
    return t;
}

// Pixel j of the run, bilinear from the texels c[row][column] (rows y0, y1; the three columns).
vec2 run_lerp2(vec2 c[2][3], RunTaps t, int j) {
    return lerp2(lerp2(c[0][t.l0[j]], c[0][t.l1[j]], t.fx[j]), lerp2(c[1][t.l0[j]], c[1][t.l1[j]], t.fx[j]), t.fy);
}

vec4 run_lerp4(vec4 c[2][3], RunTaps t, int j) {
    return lerp4(lerp4(c[0][t.l0[j]], c[0][t.l1[j]], t.fx[j]), lerp4(c[1][t.l0[j]], c[1][t.l1[j]], t.fx[j]), t.fy);
}
