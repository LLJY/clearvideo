// Shared helpers of the pre-chain shaders: OpenCV's float YCrCb conversions, chains.LUMA, np.interp over the
// eight luma bands and the OpenCV border modes.

// chains.LUMA (BT.709): the luma of the MCTF difference statistic.
const vec3 LUMA709 = vec3(0.2126, 0.7152, 0.0722);

// cv2.COLOR_RGB2YCrCb / COLOR_YCrCb2RGB on float images (BT.601 Y, OpenCV's float chroma coefficients).
float luma601(vec3 c) {
    return c.r * 0.299 + c.g * 0.587 + c.b * 0.114;
}

vec3 rgb2ycc(vec3 c) {
    float y = luma601(c);
    return vec3(y, (c.r - y) * 0.713 + 0.5, (c.b - y) * 0.564 + 0.5);
}

vec3 ycc2rgb(float y, float cr, float cb) {
    cr -= 0.5;
    cb -= 0.5;
    return vec3(y + 1.403 * cr, y - 0.714 * cr - 0.344 * cb, y + 1.773 * cb);
}

// The decoded input holds k/255 values, rounded to fp16 by the Rgba16f image: back onto the 8-bit grid, as the
// prototype sees `rgb24 / 255` in float32.
vec3 snap8(vec3 c) {
    return round(c * 255.0) / 255.0;
}

// RADV converts on imageStore to a 16-bit float image by truncation (a -0.5 ulp bias); round to the nearest fp16
// value first so stores into Rgba16f/R16f images round to nearest even.
vec4 rn16(vec4 x) {
    ivec4 e;
    frexp(x, e);
    ivec4 k = max(e - 1, ivec4(-14)) - 10;
    return ldexp(roundEven(ldexp(x, -k)), k);
}

// The deblocked RGB x of a decoded input pixel c (Rgba16f, k/255) with its deblocked Y yd: YCrCb -> RGB of (yd, the
// input's Cr/Cb), as stored in Rgba16f. Deblock writes it on the first frame; afterwards the MCTF computes it from
// the input and y itself.
vec4 deblock_x(vec3 c, float yd) {
    vec3 ycc = rgb2ycc(snap8(c));
    return rn16(vec4(ycc2rgb(yd, ycc.y, ycc.z), 1.0));
}

// np.interp(y, BINS, t) with BINS = (i + 0.5) / 8, clamped at both ends.
float interp8(float y, float t[8]) {
    float p = clamp(y * 8.0 - 0.5, 0.0, 7.0);
    int i = min(int(p), 6);
    return t[i] + (p - float(i)) * (t[i + 1] - t[i]);
}

// OpenCV BORDER_REFLECT_101 (gfedcb|abcdefgh|gfedcba) and BORDER_REFLECT (fedcba|abcdefgh|hgfedcb), for halos
// shorter than the image.
int reflect101(int i, int n) {
    if (i < 0) i = -i;
    if (i >= n) i = 2 * n - 2 - i;
    return i;
}

int reflect1(int i, int n) {
    if (i < 0) i = -1 - i;
    if (i >= n) i = 2 * n - 1 - i;
    return i;
}
