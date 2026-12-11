// bench/reactions.py: premultiplied sRGB over, in caller order then particle order. No sampler quantisation:
// glyphs use explicit four-texel bilinear interpolation. All geometry is supplied by the CPU in 1080p pixels.
struct ReactionSprite { vec4 rect; vec4 color; vec4 shape; uvec4 meta; };
#ifdef BACKGROUND
#define REACTION_BIND 4
#else
#define REACTION_BIND 2
#endif
layout(binding = REACTION_BIND, std430) readonly buffer ReactionFrame {
    ReactionSprite sprites[128];
    uint bins[];  // 30 x 17 tiles, each count followed by up to 128 indices
} reactions;
layout(binding = REACTION_BIND + 1, std430) readonly buffer ReactionAtlas { uint pixels[]; } atlas;

vec4 glyph_texel(ivec2 p, uint id) {
    p = clamp(p, ivec2(0), ivec2(127));
    uint v = atlas.pixels[uint(p.y) * 512u + id * 128u + uint(p.x)];
    return vec4(v & 255u, (v >> 8) & 255u, (v >> 16) & 255u, v >> 24) / 255.0;
}

vec3 reaction_over(vec3 base, ivec2 pixel) {
    // Standalone Sharpen can be smaller than 1080p. Anchors and sprites remain in output-pixel coordinates.
    uint bin = (uint(pixel.y) / 64u * 30u + uint(pixel.x) / 64u) * 129u;
    for (uint i = 0u; i < reactions.bins[bin]; i++) {
        ReactionSprite s = reactions.sprites[reactions.bins[bin + 1u + i]];
        vec2 delta = vec2(pixel) + 0.5 - s.rect.xy;
        precise vec2 local = vec2(delta.x * s.shape.x + delta.y * s.shape.y,
                                 -delta.x * s.shape.y + delta.y * s.shape.x);
        vec2 half_size = s.rect.zw * 0.5;
        if (any(greaterThan(abs(local), half_size))) continue;
        vec4 layer;
        if (s.meta.x < 4u) {
            precise vec2 uv = (local / s.rect.zw + 0.5) * 128.0 - 0.5;
            ivec2 lo = ivec2(floor(uv));
            vec2 f = uv - vec2(lo);
            precise vec4 a = glyph_texel(lo, s.meta.x);
            precise vec4 b = glyph_texel(lo + ivec2(1, 0), s.meta.x);
            precise vec4 c = glyph_texel(lo + ivec2(0, 1), s.meta.x);
            precise vec4 d = glyph_texel(lo + ivec2(1, 1), s.meta.x);
            precise vec4 top = a + f.x * (b - a);
            precise vec4 bottom = c + f.x * (d - c);
            layer = (top + f.y * (bottom - top)) * s.color.a;
        } else {
            float coverage;
            if (s.meta.x == 4u) { // soft round bubble
                coverage = clamp((1.0 - length(local / half_size)) * min(half_size.x, half_size.y), 0.0, 1.0);
            } else if (s.meta.x == 6u) { // luminous fireworks core, soft ellipse
                vec2 q = local / half_size;
                coverage = max(1.0 - dot(q, q), 0.0);
                coverage *= coverage;
            } else { // confetti or rain, one-pixel antialiasing
                vec2 edge = half_size - abs(local);
                coverage = clamp(min(edge.x, edge.y), 0.0, 1.0);
            }
            float alpha = coverage * s.color.a;
            layer = vec4(s.color.rgb * alpha, alpha);
        }
        precise vec3 blended = layer.rgb + base * (1.0 - layer.a);
        base = blended;
    }
    return px16(base).rgb;
}
