// Maf: linear anchor and face-only gain with a knee-0.55 shoulder, white-balance gains (the look's warmth), then sRGB
// chroma scaling. The face gain is exp(max over the active faces of log_gain_i * mask_i): each of up to four faces has
// its own normalized mask and log gain, so a lone face is exp(log_gain * mask) as it always was.
//
// The input is the SVDLUT output (facetone.comp), or with FROM_PRE (facetone_pre.comp, the chain's pass) the pre-chain
// output with the SVDLUT applied here (svdlut.glsl, the colour its image would hold); that pass also counts ShadowToe's
// black-point histogram of its output, the samples and bins of LumaPercentile (luma_pct.comp): the luma at stride 8.

#include "common.glsl"

layout(local_size_x = 16, local_size_y = 16) in;

const float KNEE = 0.55;

layout(binding = 0, rgba16f) uniform readonly image2D src;
layout(binding = 1, rgba16f) uniform writeonly image2D dst;
layout(binding = 2, std430) readonly buffer Mask0 { float m0[]; };   // mw x mh, normalized, one per face slot
layout(binding = 3, std430) readonly buffer Mask1 { float m1[]; };
layout(binding = 4, std430) readonly buffer Mask2 { float m2[]; };
layout(binding = 5, std430) readonly buffer Mask3 { float m3[]; };
#ifdef FROM_PRE
#define SVDLUT_TABLES 6
#include "svdlut.glsl"
layout(binding = 7, std430) buffer ToeHist { uint toe_hist[HIST_BINS]; };
#endif

layout(push_constant) uniform P {
    uint w;
    uint h;
    uint mw;
    uint mh;
    float lg0;   // the face slots' log gains (ramp applied); only the slots whose bit is set in `lit` count
    float lg1;
    float lg2;
    float lg3;
    float scale_x;   // mw / w
    float scale_y;   // mh / h
    float exposure;
    uint lit;        // bit i: slot i holds a face; none: no face lift at all
    // YCrCb -> RGB with the chroma scale folded in: 1.403 * 0.713 * saturation, 0.714 * 0.713 * saturation,
    // 0.344 * 0.564 * saturation, 1.773 * 0.564 * saturation. The driver folds the same products when the scale is
    // a constant, so the default look stays bit-identical to the unparameterized shader.
    float k_r;
    float k_gr;
    float k_gb;
    float k_b;
    // Linear white-balance gains applied after the face lift (1, 1, 1 = off); floats, as a vec3 would be aligned.
    float warm_r;
    float warm_g;
    float warm_b;
} pc;

// cv::resize INTER_LINEAR source position: half-pixel centres, clamped to the edge pixels.
void src_pos(int d, float scale, int n, out int s0, out int s1, out float f) {
    f = (float(d) + 0.5) * scale - 0.5;
    s0 = int(floor(f));
    f -= float(s0);
    if (s0 < 0) {
        s0 = 0;
        f = 0.0;
    }
    if (s0 >= n - 1) {
        s0 = n - 1;
        f = 0.0;
    }
    s1 = min(s0 + 1, n - 1);
}

// The face's mask at `p`, bilinear as cv::resize: one function per slot, so each slot's arithmetic is the lone face's.
#define MASK_AT(NAME, M)                                                      \
    float NAME(ivec2 p) {                                                     \
        int x0, x1, y0, y1;                                                   \
        float fx, fy;                                                         \
        src_pos(p.x, pc.scale_x, int(pc.mw), x0, x1, fx);                     \
        src_pos(p.y, pc.scale_y, int(pc.mh), y0, y1, fy);                     \
        int w = int(pc.mw);                                                   \
        float r0 = M[y0 * w + x0] * (1.0 - fx) + M[y0 * w + x1] * fx;         \
        float r1 = M[y1 * w + x0] * (1.0 - fx) + M[y1 * w + x1] * fx;         \
        return r0 * (1.0 - fy) + r1 * fy;                                     \
    }
MASK_AT(mask0_at, m0)
MASK_AT(mask1_at, m1)
MASK_AT(mask2_at, m2)
MASK_AT(mask3_at, m3)

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= int(pc.w) || p.y >= int(pc.h)) return;

#ifdef FROM_PRE
    vec3 lin = to_lin(svdlut(p, imageLoad(src, p).rgb, pc.w, pc.h)) * pc.exposure;
#else
    vec3 lin = to_lin(imageLoad(src, p).rgb) * pc.exposure;
#endif
    // The face gain: exp(max over the lit slots of log_gain * mask). A lone face in slot 0 (the usual case) is the
    // expression the single-face shader always had, so its output is unchanged to the bit.
    float gain = 1.0;
    if (pc.lit == 1u) {
        gain = exp(pc.lg0 * mask0_at(p));
    } else if (pc.lit != 0u) {
        float lift = -1e30;
        if ((pc.lit & 1u) != 0u) lift = max(lift, pc.lg0 * mask0_at(p));
        if ((pc.lit & 2u) != 0u) lift = max(lift, pc.lg1 * mask1_at(p));
        if ((pc.lit & 4u) != 0u) lift = max(lift, pc.lg2 * mask2_at(p));
        if ((pc.lit & 8u) != 0u) lift = max(lift, pc.lg3 * mask3_at(p));
        gain = exp(lift);
    }
    float l_in = dot(lin, LUMA);
    float l_out = l_in * gain;
    float sh = l_out > KNEE ? KNEE + (1.0 - KNEE) * (1.0 - exp(-(l_out - KNEE) / (1.0 - KNEE))) : l_out;
    float l_fin = max(min(l_out, sh), min(l_in, l_out));
    vec3 lifted = pc.lit != 0u ? lin * (l_fin / max(l_in, 1e-5)) : lin;
    vec3 rgb = to_srgb(clamp(lifted, 0.0, 1.0) * vec3(pc.warm_r, pc.warm_g, pc.warm_b));
    float y = dot(rgb, vec3(0.299, 0.587, 0.114));
    float dr = rgb.r - y;
    float db = rgb.b - y;
    rgb = vec3(y + dr * pc.k_r, y - dr * pc.k_gr - db * pc.k_gb, y + db * pc.k_b);
    vec4 o = px16(clamp(rgb, 0.0, 1.0));
    imageStore(dst, p, o);
#ifdef FROM_PRE
    if (((p.x | p.y) & 7) == 0) atomicAdd(toe_hist[hist_bin(dot(o.rgb, LUMA))], 1u);
#endif
}
