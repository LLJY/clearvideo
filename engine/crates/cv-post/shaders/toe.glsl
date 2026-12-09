// ShadowToe (chains.ShadowToe.__call__ after the black-point update): identity when b <= black, otherwise the toe
// f(y) = max(y - b_eff * max(1 - y / pivot, 0)^2, 0) on luma, RGB scaled by f / y, clipped to [0, 1]. Needs
// common.glsl. The toe pass (toe.comp) stores this; sharpen.glsl applies it to every texel it loads.

const float TOE_BLACK = 0.03;
const float TOE_PIVOT = 0.4;

// The toed pixel, rounded to fp16 as the toe pass stores it; b_eff = (b - black) / (1 - b / pivot)^2, from the CPU
// in double precision.
vec3 shadow_toe(vec3 x, float b, float b_eff) {
    if (b <= TOE_BLACK) return x;
    float y = dot(x, LUMA);
    float t = max(1.0 - y / TOE_PIVOT, 0.0);
    float f = max(y - b_eff * (t * t), 0.0);
    return px16(clamp(x * (f / max(y, 1e-4)), 0.0, 1.0)).rgb;
}
