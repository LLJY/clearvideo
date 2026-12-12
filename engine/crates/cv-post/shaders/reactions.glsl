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

// Project a tapered ellipsoid. Light it in camera space so the highlights slide over the swaying skin.
vec4 balloon(vec2 local, ReactionSprite s) {
    float width = s.rect.z;
    vec2 p = local / width;
    float dy = p.y - 0.08;
    if (dy > 0.0) {
        float bend = dy * (0.26 - 0.61 * dy + 0.38 * dy * dy - s.shape.y * dy);
        float thread = clamp(1.25 - abs(p.x - bend) * width, 0.0, 1.0) * (1.0 - smoothstep(0.76, 1.02, dy));
        float knot = clamp((0.012 + 0.54 * dy - abs(p.x)) * width + 0.5, 0.0, 1.0)
                   * clamp((0.067 - dy) * width, 0.0, 1.0);
        float alpha = thread * 0.74 * (1.0 - knot);
        return vec4(vec3(alpha) + knot * s.color.rgb * 0.64, alpha + knot) * s.color.a;
    }
    float v = (p.y + 0.50) / 0.58;
    float u = p.x / (0.465 - 0.083 * v);
    float z2 = 1.0 - u*u - v*v;
    if (z2 <= 0.0) return vec4(0.0);
    float z = sqrt(z2);
    vec2 n = vec2(u * s.shape.x - v * s.shape.y, u * s.shape.y + v * s.shape.x);
    float key = max(0.0, 0.68*z - 0.42*n.x - 0.60*n.y);
    float rim = (1.0-z)*(1.0-z);
    vec2 d = vec2(n.x + 0.43 + 0.42*(n.y+0.49), n.y + 0.49) * vec2(7.0, 3.8);
    float gloss = 0.77 * max(0.0, 1.0-dot(d,d));
    gloss += 0.32 * smoothstep(0.77, 0.96, n.x) * (1.0-n.y*n.y);
    vec3 skin = s.color.rgb * (0.43 + 0.51*key + 0.17*z + 0.23*rim);
    skin += vec3(0.14*rim + 0.13*key*key);
    float alpha = s.color.a * clamp(z2 * width * 0.23, 0.0, 1.0) * (0.83 + 0.15*z);
    return vec4(mix(min(skin, vec3(1.0)), vec3(1.0), gloss) * alpha, alpha);
}

void blend_sprite(inout vec3 base[RUN], ivec2 pixel, ReactionSprite s) {
    for (int j = 0; j < RUN; ++j) {
        vec2 delta = vec2(pixel + ivec2(j, 0)) + 0.5 - s.rect.xy;
        precise vec2 local = vec2(delta.x * s.shape.x + delta.y * s.shape.y,
                                 -delta.x * s.shape.y + delta.y * s.shape.x);
        vec2 half_size = s.rect.zw * 0.5;
        if (any(greaterThan(abs(local), half_size))) continue;
        vec4 layer;
        if (s.meta.x == 2u) {
            layer = balloon(local, s);
        } else if (s.meta.x < 4u) {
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
            if (s.meta.x < 2u) {
                layer.rgb = vec3(layer.a); // white silhouette in the glass bubble
            }
        } else {
            float coverage;
            vec3 color = s.color.rgb;
            if (s.meta.x == 4u || s.meta.x == 7u) {
                vec2 q = local / half_size;
                float r = length(q);
                if (s.meta.x == 4u) {
                    float rim = smoothstep(0.86, 1.0, r);
                    float glint = max(0.0, 1.0 - length((q + vec2(0.32,0.70)) * vec2(2.1,7.0)));
                    color = mix(vec3(0.18,0.21,0.27),vec3(1),0.47*rim+0.45*glint);
                    coverage = clamp((1.0-r)*half_size.x,0.0,1.0)*(0.63+0.28*rim);
                } else {
                    coverage = 1.0-smoothstep(0.77,1.0,r);
                    color += 0.12 - 0.18*q.y - 0.12*r;
                }
            } else if (s.meta.x == 8u) {
                coverage = 0.27 + 0.73*smoothstep(0.12,0.91,length(local / half_size));
            } else if (s.meta.x == 9u) {
                vec2 q = abs(local / half_size);
                coverage = (1.0-q.x)*(1.0-q.y);
                color = mix(color,vec3(1),coverage*coverage);
            } else if (s.meta.x == 6u) { // laser glow
                vec2 q = local / half_size;
                coverage = max(1.0 - dot(q, q), 0.0);
                coverage *= coverage;
            } else { // confetti or rain, one-pixel antialiasing
                vec2 edge = half_size - abs(local);
                coverage = clamp(min(edge.x, edge.y), 0.0, 1.0);
            }
            float alpha = coverage * s.color.a;
            layer = vec4(color * alpha, alpha);
        }
        precise vec3 blended = layer.rgb + base[j] * (1.0 - layer.a);
        base[j] = blended;
    }
}

void reaction_over(inout vec3 base[RUN], ivec2 pixel) {
    // Each four-pixel run is aligned within one bin. Fetch the list and each sprite just once.
    uint bin = (uint(pixel.y) / 64u * 30u + uint(pixel.x) / 64u) * 129u;
    uint count = reactions.bins[bin];
    if (count == 0u) return;
    for (uint i = 0u; i < count; i++) {
        blend_sprite(base, pixel, reactions.sprites[reactions.bins[bin + 1u + i]]);
    }
    for (int j = 0; j < RUN; ++j) base[j] = px16(base[j]).rgb;
}
