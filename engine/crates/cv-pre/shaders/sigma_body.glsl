// sigma_med = np.median(np.interp(Y[::16, ::16], BINS, nlf)), exact: the (at most 8192) samples are sorted in
// shared memory by one workgroup (bitonic sort). Writes out[slot] = sigma_med and out[slot + 1] = the deblock
// threshold max(3 * sigma_med, 0.01). The including shader binds the image (binding 0) and defines
// `float luma_at(ivec2 p)`.

#define N 8192u
#define THREADS 1024u

layout(local_size_x = 1024) in;

layout(binding = 1) buffer Out { float v[]; } dst;

layout(push_constant) uniform P {
    float nlf[8];
    uint w;
    uint h;
    uint slot;
} pc;

shared float s[N];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint cols = (pc.w + 15u) / 16u;
    uint n = cols * ((pc.h + 15u) / 16u);   // <= N, checked on the host
    for (uint k = 0u; k < N / THREADS; k++) {
        uint i = tid + k * THREADS;
        s[i] = i < n ? interp8(luma_at(ivec2((i % cols) * 16u, (i / cols) * 16u)), pc.nlf) : 3.0e38;   // pad last
    }
    barrier();
    for (uint size = 2u; size <= N; size <<= 1) {
        for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
            for (uint k = 0u; k < N / (2u * THREADS); k++) {
                uint q = tid + k * THREADS;
                uint i = ((q & ~(stride - 1u)) << 1) | (q & (stride - 1u));
                uint j = i + stride;
                float a = s[i];
                float b = s[j];
                if ((a > b) == ((i & size) == 0u)) {
                    s[i] = b;
                    s[j] = a;
                }
            }
            barrier();
        }
    }
    if (tid == 0u) {
        float med = (n & 1u) == 1u ? s[n / 2u] : 0.5 * (s[n / 2u - 1u] + s[n / 2u]);
        dst.v[pc.slot] = med;
        dst.v[pc.slot + 1u] = max(3.0 * med, 0.01);
    }
}
