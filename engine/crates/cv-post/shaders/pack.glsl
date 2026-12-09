// The output packings of cv-gpu's converters, for a last pass that packs the frame itself: the same expressions as
// cv-gpu shaders/rgba_to_yuyv.comp and rgba_to_rgb8.comp (the converter's bytes, bit for bit; tests/pack.rs checks
// it). Change them together.

// A pixel pair -> one YUYV word (bytes Y0 U Y1 V), BT.601 limited range (Y 16..235, C 16..240). RGB is clamped to
// [0,1]; the pair contributes its mean chroma.
uint pack_yuyv(vec3 a, vec3 b) {
    a = clamp(a, 0.0, 1.0);
    b = clamp(b, 0.0, 1.0);

    const vec3 ky = vec3(0.299, 0.587, 0.114);
    float y0 = 16.0 + 219.0 * dot(ky, a);
    float y1 = 16.0 + 219.0 * dot(ky, b);

    vec3 m = 0.5 * (a + b);
    float cb = 128.0 + 224.0 * (-0.168736 * m.r - 0.331264 * m.g + 0.5 * m.b);
    float cr = 128.0 + 224.0 * (0.5 * m.r - 0.418688 * m.g - 0.081312 * m.b);

    uvec4 q = uvec4(clamp(floor(vec4(y0, cb, y1, cr) + 0.5), 0.0, 255.0));
    return q.x | (q.y << 8) | (q.z << 16) | (q.w << 24);
}

// The final u8 conversion of one pixel: trunc(clip(x, 0, 1) * 255 + 0.5).
uvec3 pack_rgb8(vec3 x) {
    return uvec3(floor(clamp(x, 0.0, 1.0) * 255.0 + 0.5));
}
