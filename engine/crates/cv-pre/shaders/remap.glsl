// cv2.remap (INTER_LINEAR, BORDER_REPLICATE) of the history at p + flow(p) (current -> previous), shared by the
// warp and MCTF shaders, on the texture units: cv-gpu's sampler is bilinear with clamp-to-edge, which is
// BORDER_REPLICATE, and normalized coordinates (u = (x + 0.5) / w puts x on texel centres, as cv2's maps do).
// The flow sampler2D `flow` is full resolution or a smaller dense flow in its own pixels; its bilinear upsampling
// at (p + 0.5) * scale - 0.5 is cv2.resize INTER_LINEAR. Needs push constants pc.w, pc.h (the full resolution).

// The normalized history coordinate of the remap at p.
vec2 remap_uv(ivec2 p) {
    vec2 res = vec2(pc.w, pc.h);
    vec2 u = (vec2(p) + 0.5) / res;
    vec2 fl = textureLod(flow, u, 0.0).xy * (res / vec2(textureSize(flow, 0)));
    return u + fl / res;
}
