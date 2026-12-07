// Log-binned luma histogram of the scene percentile; cv-gpu's `Hist` (src/hist.rs) inverts it, and cv-post's
// shaders/common.glsl bins the same way. HIST_PER_OCTAVE bins per octave from 2^HIST_MIN_LOG2 up to 1: smaller values
// (and 0) land in bin 0, values >= 1 in the last bin.
const uint HIST_BINS = 8192u;
const float HIST_PER_OCTAVE = 512.0;
const float HIST_MIN_LOG2 = -16.0;

uint hist_bin(float v) {
    float b = floor((log2(max(v, 1e-30)) - HIST_MIN_LOG2) * HIST_PER_OCTAVE);
    return uint(clamp(b, 0.0, float(HIST_BINS - 1u)));
}
