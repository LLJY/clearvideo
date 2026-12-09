// sigma_med = np.median(np.interp(Y[::16, ::16], BINS, nlf)), exact: the two middle order statistics of the (at most
// 8192) samples, selected by one workgroup with a radix selection on their float bits (8 bits per pass, most
// significant first: per pass a shared histogram of the keys that match the digits chosen so far, then the bin that
// holds the wanted rank). The median is then formed as from the sorted samples. Writes out[slot] = sigma_med and
// out[slot + 1] = the deblock threshold max(3 * sigma_med, 0.01). The including shader binds the image (binding 0)
// and defines `float luma_at(ivec2 p)`.

#define N 8192u
#define THREADS 1024u
#define PER (N / THREADS)

layout(local_size_x = 1024) in;

layout(binding = 1) buffer Out { float v[]; } dst;

layout(push_constant) uniform P {
    float nlf[8];
    uint w;
    uint h;
    uint slot;
} pc;

shared uint hist[256];
shared uint part[16];
shared uint sel[2];   // the bin holding the rank, the rank left among the keys in it
shared uint next_key;

// A float's bits as a uint of the same order (finite floats).
uint key_of(float f) {
    uint u = floatBitsToUint(f);
    return (u & 0x80000000u) != 0u ? ~u : u | 0x80000000u;
}

float float_of(uint k) {
    return uintBitsToFloat((k & 0x80000000u) != 0u ? k & 0x7FFFFFFFu : ~k);
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint cols = (pc.w + 15u) / 16u;
    uint n = cols * ((pc.h + 15u) / 16u);   // <= N, checked on the host
    uint keys[PER];
    for (uint k = 0u; k < PER; k++) {
        uint i = tid + k * THREADS;
        keys[k] = i < n ? key_of(interp8(luma_at(ivec2((i % cols) * 16u, (i / cols) * 16u)), pc.nlf)) : 0xFFFFFFFFu;
    }
    // the lower middle: rank (n - 1) / 2 (n odd: the median itself)
    uint r = (n - 1u) / 2u;
    uint prefix = 0u;
    uint mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256u) hist[tid] = 0u;
        barrier();
        // runs of one bin among a lane's keys count with one atomic (the leading digits mostly agree)
        uint bin = 0u;
        uint cnt = 0u;
        for (uint k = 0u; k < PER; k++) {
            if ((keys[k] & mask) != prefix) continue;
            uint b = (keys[k] >> shift) & 255u;
            if (cnt != 0u && b != bin) {
                atomicAdd(hist[bin], cnt);
                cnt = 0u;
            }
            bin = b;
            cnt++;
        }
        if (cnt != 0u) atomicAdd(hist[bin], cnt);
        barrier();
        if (tid < 16u) {
            uint s = 0u;
            for (uint j = 0u; j < 16u; j++) s += hist[tid * 16u + j];
            part[tid] = s;
        }
        barrier();
        if (tid < 256u) {
            uint below = 0u;
            for (uint j = 0u; j < tid / 16u; j++) below += part[j];
            for (uint j = tid & ~15u; j < tid; j++) below += hist[j];
            if (below <= r && r < below + hist[tid]) {
                sel[0] = tid;
                sel[1] = r - below;
            }
        }
        barrier();
        prefix |= sel[0] << uint(shift);
        mask |= 255u << uint(shift);
        r = sel[1];
    }
    // prefix: the lower middle's key; r: its rank among the hist[prefix & 255] keys equal to it
    uint hi = prefix;
    if ((n & 1u) == 0u) {
        bool repeat = r + 1u < hist[prefix & 255u];
        if (tid == 0u) next_key = 0xFFFFFFFFu;
        barrier();
        if (!repeat) {
            for (uint k = 0u; k < PER; k++) {
                if (keys[k] > prefix) atomicMin(next_key, keys[k]);
            }
        }
        barrier();
        hi = repeat ? prefix : next_key;
    }
    if (tid == 0u) {
        float med = (n & 1u) == 1u ? float_of(prefix) : 0.5 * (float_of(prefix) + float_of(hi));
        dst.v[pc.slot] = med;
        dst.v[pc.slot + 1u] = max(3.0 * med, 0.01);
    }
}
