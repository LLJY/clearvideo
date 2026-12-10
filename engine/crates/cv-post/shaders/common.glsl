// Shared by the cv-post shaders (bench/chains.py: LUMA, to_lin, to_srgb).

const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);   // chains.LUMA (BT.709)

// BT.601 luma in OpenCV's float order (cv2 YCrCb's Y: the sharpen's luma, and background.py `luma`).
float luma601(vec3 c) {
    return c.r * 0.299 + c.g * 0.587 + c.b * 0.114;
}

// Log-binned histogram of FaceStat and LumaPercentile; src/hist.rs inverts it. HIST_PER_OCTAVE bins per octave
// from 2^HIST_MIN_LOG2 up to 1: smaller values (and 0) land in bin 0, values >= 1 in the last bin.
const uint HIST_BINS = 8192u;
const float HIST_PER_OCTAVE = 512.0;
const float HIST_MIN_LOG2 = -16.0;

uint hist_bin(float v) {
    float b = floor((log2(max(v, 1e-30)) - HIST_MIN_LOG2) * HIST_PER_OCTAVE);
    return uint(clamp(b, 0.0, float(HIST_BINS - 1u)));
}

vec3 to_lin(vec3 x) {
    return mix(pow((x + 0.055) / 1.055, vec3(2.4)), x / 12.92, lessThanEqual(x, vec3(0.04045)));
}

// Clips to [0, 1] first, as chains.to_srgb.
vec3 to_srgb(vec3 x) {
    x = clamp(x, 0.0, 1.0);
    return mix(1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055, x * 12.92, lessThanEqual(x, vec3(0.0031308)));
}

// The pixel to store in an rgba16f image, rounded to the nearest fp16 value (ties to even): RADV converts on store
// by truncation, which biases every stage by half an fp16 step. Exact: frexp gives the exponent, ldexp scales.
vec4 px16(vec3 x) {
    ivec3 e;
    frexp(x, e);                          // |x| = m * 2^e, m in [0.5, 1)
    ivec3 k = max(e - 1, -14) - 10;       // log2 of the fp16 spacing at |x| (subnormal spacing below 2^-14)
    return vec4(ldexp(roundEven(ldexp(x, -k)), k), 1.0);
}
