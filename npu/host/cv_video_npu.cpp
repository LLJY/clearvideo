// C ABI over XRT for ClearVideo's resident NPU design (npu/design.py): see cv_video_npu.h.
//
// The design's runtime arguments are X (the frame, RGBX rows), W (backbone.weights, written once at open), S (the
// scratch the backbone's layers hand their activations through; the pooled sums end at FEAT_OFF), then YuNet's in
// (the 640x360 luma) and out (its int16 heads). The backbone is two self-contained entries, backbone_a and
// backbone_b (each opens with its own op range), run in that order so another context's dispatch (ClearVoice's) can
// take the array between them; YuNet is one entry, yunet. Each entry has a pre-built run binding every argument; a
// call writes its input BO straight from the caller's buffer, syncs it, runs, and syncs back only its output.
//
// A dispatch is waited for DISPATCH_TIMEOUT. amdxdna has no synchronous abort (XRT's ERT_ABORT is rejected), so a
// run that has not completed by then, or any failure after a run was submitted, poisons the handle and then waits
// up to QUIESCE_TIMEOUT for the run to reach a terminal state, which the driver's TDR (about 2 s) guarantees. Until
// then the run, every BO and the hardware context stay alive; if it never ends, the handle is leaked on purpose
// (cvv_npu_close does not destroy it), since XRT aborts the process when an unfinished run is destroyed.
//
// cvv_layout.h comes with the xclbin (npu/design.py --export); cvv_build.h (build-npu.sh) holds the SHA-256 of the
// installed artifacts, checked at open over the very bytes then loaded; svdlut_heads.bin's bytes are kept with the
// handle (cvv_npu_heads), so the CPU side parses what was checked rather than reading the file again.
//
// The segmentation handle (cvv_seg_*) is the same machinery on a second xclbin (npu/lp_design.py, <dir>/seg) in a
// hardware context of its own: arguments X (RGBX rows), W (longpipe.weights), S (the layers' DDR scratch), O (the u8
// alpha), dispatched as its entries seg_a, seg_b, ... in order. It is compiled in when build-npu.sh generated
// cvv_seg_layout.h (and SEG_ARTIFACTS / SEG_BUILD_ID in cvv_build.h); otherwise cvv_seg_open reports that.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cv_video_npu.h"
#include "cvv_build.h"
#include "cvv_layout.h"
#if __has_include("cvv_seg_layout.h")
#include "cvv_seg_layout.h"
#define CVV_SEG 1
#endif
#if __has_include("cvv_hands_layout.h")
#include "cvv_hands_layout.h"
#define CVV_HANDS 1
#endif
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

namespace {

using namespace cvv;

// A backbone step takes about 1 ms and YuNet about 2 (a few more queued behind another context's); one still
// running after this is a device failure.
constexpr std::chrono::milliseconds DISPATCH_TIMEOUT{100};
// How long a failed run gets to reach a terminal state: the driver's TDR ends a hung one within about 2 s.
constexpr std::chrono::milliseconds QUIESCE_TIMEOUT{10000};
constexpr uint32_t PRIORITY_NORMAL = 0x200;  // AMDXDNA_QOS_NORMAL_PRIORITY; unset means HIGH

std::vector<char> read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot read " + path);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), {});
}

// The entries, in the order of the run array; the insts files are <entry>.insts.
enum Entry { BACKBONE_A, BACKBONE_B, YUNET, N_ENTRIES };
constexpr const char *ENTRIES[N_ENTRIES] = {"backbone_a", "backbone_b", "yunet"};

// The head layout cv_video_npu.h documents is the one the design drains.
static_assert(YN_IN_BYTES == CVV_FACE_IN_BYTES, "YuNet input size");
static_assert(YN_OUT_BYTES == 2 * CVV_FACE_HEADS, "YuNet head buffer size");
static_assert(YN_HEAD8_OFFSET == 2 * CVV_FACE_HEAD8 && YN_HEAD16_OFFSET == 2 * CVV_FACE_HEAD16 &&
                  YN_HEAD32_OFFSET == 2 * CVV_FACE_HEAD32,
              "YuNet head offsets");
static_assert(YN_HEAD8_GRID == 80 && YN_HEAD16_GRID == 40 && YN_HEAD32_GRID == 20, "YuNet head grids");
constexpr float FACE_SCALES[3][6] = {
    {YN_HEAD8_SCALE0, YN_HEAD8_SCALE1, YN_HEAD8_SCALE2, YN_HEAD8_SCALE3, YN_HEAD8_SCALE4, YN_HEAD8_SCALE5},
    {YN_HEAD16_SCALE0, YN_HEAD16_SCALE1, YN_HEAD16_SCALE2, YN_HEAD16_SCALE3, YN_HEAD16_SCALE4, YN_HEAD16_SCALE5},
    {YN_HEAD32_SCALE0, YN_HEAD32_SCALE1, YN_HEAD32_SCALE2, YN_HEAD32_SCALE3, YN_HEAD32_SCALE4, YN_HEAD32_SCALE5}};

// SHA-256 (FIPS 180-4), for the artifact check at open.
class Sha256 {
  uint32_t h_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  uint8_t buf_[64];
  size_t fill_ = 0;
  uint64_t bits_ = 0;

  static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

  void block(const uint8_t *p) {
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
      w[i] = uint32_t(p[4 * i]) << 24 | uint32_t(p[4 * i + 1]) << 16 | uint32_t(p[4 * i + 2]) << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; i++) {
      const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      h = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
    }
    h_[0] += a, h_[1] += b, h_[2] += c, h_[3] += d, h_[4] += e, h_[5] += f, h_[6] += g, h_[7] += h;
  }

public:
  void update(const void *data, size_t n) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    bits_ += uint64_t(n) * 8;
    if (fill_) {
      const size_t take = std::min(n, 64 - fill_);
      std::memcpy(buf_ + fill_, p, take);
      fill_ += take, p += take, n -= take;
      if (fill_ < 64)
        return;
      block(buf_);
      fill_ = 0;
    }
    for (; n >= 64; p += 64, n -= 64)
      block(p);
    std::memcpy(buf_, p, n);
    fill_ = n;
  }

  std::string hex() {
    const uint64_t bits = bits_;
    const uint8_t pad = 0x80, zero = 0;
    update(&pad, 1);
    while (fill_ != 56)
      update(&zero, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; i++)
      len[i] = uint8_t(bits >> (56 - 8 * i));
    update(len, 8);
    char out[65];
    for (int i = 0; i < 8; i++)
      std::snprintf(out + 8 * i, 9, "%08x", h_[i]);
    return std::string(out, 64);
  }
};

// Test-only fault injection (CVV_NPU_FAULT, read at open): "timeout" treats every dispatch's bounded wait as timed
// out right after the run is submitted; "stuck" does that and also gives the run no time to stop, so the handle is
// leaked. Both exercise the failure path without hanging the device.
enum class Fault { NONE, TIMEOUT, STUCK };

// What both kinds of handle share: the error state and the bounded dispatch described at the top of this file.
struct Handle {
  char error[512] = "";
  bool failed = false;  // after any error the handle only serves its error and close calls (and cvv_npu_heads)
  bool leaked = false;  // a run never reached a terminal state: nothing of the handle may be destroyed
  Fault fault = Fault::NONE;

  Handle() {
    if (const char *f = std::getenv("CVV_NPU_FAULT"); f && *f) {
      if (std::strcmp(f, "timeout") == 0)
        fault = Fault::TIMEOUT;
      else if (std::strcmp(f, "stuck") == 0)
        fault = Fault::STUCK;
      else
        throw std::runtime_error(std::string("unknown CVV_NPU_FAULT ") + f);
    }
  }

  // The handle's error message; poisons the handle. Never allocates.
  __attribute__((format(printf, 2, 3))) void fail(const char *fmt, ...) noexcept {
    failed = true;
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(error, sizeof error, fmt, ap);
    va_end(ap);
  }

  __attribute__((format(printf, 2, 3))) void append(const char *fmt, ...) noexcept {
    const size_t at = std::strlen(error);
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(error + at, sizeof error - at, fmt, ap);
    va_end(ap);
  }

  // Runs f (host-side XRT calls, no run in flight); on an exception fails with "<what>: <reason>".
  template <class F> bool guarded(const char *what, F f) noexcept {
    try {
      f();
      return true;
    } catch (const std::exception &e) {
      fail("%s: %s", what, e.what());
    } catch (...) {
      fail("%s: unknown exception", what);
    }
    return false;
  }

  // Runs `run` (entry `name`) to completion. On failure the handle is poisoned and, if the run was submitted, it has
  // reached a terminal state by the time this returns (or the handle is marked leaked).
  bool dispatch(xrt::run &run, const char *name) noexcept {
    try {
      run.start();
    } catch (const std::exception &ex) {
      fail("NPU dispatch %s could not be submitted: %s", name, ex.what());
      return false;  // XRT keeps a run whose submission failed in its done state
    } catch (...) {
      fail("NPU dispatch %s could not be submitted: unknown exception", name);
      return false;
    }
    try {
      const ert_cmd_state state = fault != Fault::NONE ? ERT_CMD_STATE_TIMEOUT : run.wait(DISPATCH_TIMEOUT);
      if (state == ERT_CMD_STATE_COMPLETED)
        return true;
      // ERT_CMD_STATE_TIMEOUT is also what the wait returns when it times out.
      fail("NPU dispatch %s did not complete within %lld ms (state %d%s)", name,
           static_cast<long long>(DISPATCH_TIMEOUT.count()), static_cast<int>(state),
           fault != Fault::NONE ? ", injected by CVV_NPU_FAULT" : "");
    } catch (const std::exception &ex) {
      fail("waiting for NPU dispatch %s failed: %s", name, ex.what());
    } catch (...) {
      fail("waiting for NPU dispatch %s failed: unknown exception", name);
    }
    quiesce(run);
    return false;
  }

  // Waits up to QUIESCE_TIMEOUT for the run to reach a terminal state (>= ERT_CMD_STATE_COMPLETED: completed, or
  // ended by the driver), after which the device no longer touches the handle's buffers and the run may be
  // destroyed (XRT marks it done when it reads the state). Otherwise the handle is leaked.
  void quiesce(xrt::run &run) noexcept {
    using namespace std::chrono;
    const auto start = steady_clock::now(), deadline = start + QUIESCE_TIMEOUT;
    while (fault != Fault::STUCK) {
      try {
        const ert_cmd_state state = run.state();
        if (state >= ERT_CMD_STATE_COMPLETED) {
          append("; the run stopped (state %d) %lld ms later", static_cast<int>(state),
                 static_cast<long long>(duration_cast<milliseconds>(steady_clock::now() - start).count()));
          return;
        }
      } catch (...) {
      }
      const auto left = duration_cast<milliseconds>(deadline - steady_clock::now());
      if (left.count() <= 0)
        break;
      try {
        run.wait(std::clamp(left, milliseconds{1}, milliseconds{100}));  // 0 would wait without a bound
      } catch (...) {
        std::this_thread::sleep_for(milliseconds{10});
      }
    }
    leaked = true;
    append("; the run did not stop within %lld ms, so this handle (its runs, buffers and hardware context) is "
           "leaked",
           static_cast<long long>(fault == Fault::STUCK ? 0 : QUIESCE_TIMEOUT.count()));
  }
};

// A hardware context (priority NORMAL) on the xclbin `data`, and its kernel.
void open_context(xrt::device &device, const std::vector<char> &data, xrt::hw_context &context, xrt::kernel &kernel) {
  xrt::xclbin xclbin{data};
  std::string name;
  for (auto &k : xclbin.get_kernels())
    if (k.get_name().rfind("MLIR_AIE", 0) == 0)
      name = k.get_name();
  device.register_xclbin(xclbin);
  context = xrt::hw_context(device, xclbin.get_uuid(), xrt::hw_context::cfg_param_type{{"priority", PRIORITY_NORMAL}});
  kernel = xrt::kernel(context, name);
}

struct Npu : Handle {
  xrt::device device{0};
  xrt::hw_context context;
  xrt::kernel kernel;
  xrt::bo insts[N_ENTRIES], x, w, s, yin, yout;
  xrt::run runs[N_ENTRIES];
  uint8_t *xm = nullptr, *yin_m = nullptr;
  const char *sm = nullptr, *yout_m = nullptr;
  std::vector<char> heads;  // svdlut_heads.bin as hashed at open

  bool dispatch(Entry e) noexcept { return Handle::dispatch(runs[e], ENTRIES[e]); }

  explicit Npu(const std::string &dir) {
    // The artifacts, hashed in build-npu.sh's order; the xclbin, the instruction streams and the weights are loaded
    // from these same bytes below and the SVDLUT heads kept (the files are never read twice).
    std::vector<char> xclbin_data, weights, stream[N_ENTRIES];
    Sha256 sha;
    for (const char *name : ARTIFACTS) {
      std::vector<char> data = read_file(dir + "/" + name);
      sha.update(data.data(), data.size());
      const std::string file = name;
      if (file == "clearvideo.xclbin")
        xclbin_data = std::move(data);
      else if (file == "backbone.weights")
        weights = std::move(data);
      else if (file == "svdlut_heads.bin")
        heads = std::move(data);
      for (int i = 0; i < N_ENTRIES; i++)
        if (file == std::string(ENTRIES[i]) + ".insts")
          stream[i] = std::move(data);
    }
    if (sha.hex() != BUILD_ID)
      throw std::runtime_error(dir + " holds NPU artifacts from another build; rerun build-npu.sh");
    if (weights.size() != W_BYTES)
      throw std::runtime_error("unexpected backbone.weights size in " + dir);
    if (heads.empty())
      throw std::runtime_error("missing svdlut_heads.bin in " + dir);
    for (int i = 0; i < N_ENTRIES; i++)
      if (stream[i].empty() || stream[i].size() % 4)
        throw std::runtime_error(std::string("missing or malformed ") + ENTRIES[i] + ".insts in " + dir);

    open_context(device, xclbin_data, context, kernel);

    x = xrt::bo(device, X_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
    w = xrt::bo(device, W_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
    s = xrt::bo(device, S_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));
    yin = xrt::bo(device, YN_IN_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(6));
    yout = xrt::bo(device, YN_OUT_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(7));
    xm = x.map<uint8_t *>();
    sm = s.map<const char *>();
    yin_m = yin.map<uint8_t *>();
    yout_m = yout.map<const char *>();
    std::memset(xm, 0, X_BYTES);  // the X lanes and the slack past the last row stay zero
    x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::memcpy(w.map<char *>(), weights.data(), W_BYTES);
    w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (int i = 0; i < N_ENTRIES; i++) {
      insts[i] = xrt::bo(device, stream[i].size(), XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
      std::memcpy(insts[i].map<char *>(), stream[i].data(), stream[i].size());
      insts[i].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      runs[i] = xrt::run(kernel);
      runs[i].set_arg(0, 3u);
      runs[i].set_arg(1, insts[i]);
      runs[i].set_arg(2, static_cast<uint32_t>(stream[i].size() / 4));
      runs[i].set_arg(3, x);
      runs[i].set_arg(4, w);
      runs[i].set_arg(5, s);
      runs[i].set_arg(6, yin);
      runs[i].set_arg(7, yout);
    }
  }

  int backbone(const uint8_t *rgb, float *feat) noexcept {
    if (failed)
      return -1;
    const bool ok = guarded("writing the backbone input", [&] {
      for (size_t i = 0; i < X_PIXELS; i++) {
        xm[4 * i] = rgb[3 * i];
        xm[4 * i + 1] = rgb[3 * i + 1];
        xm[4 * i + 2] = rgb[3 * i + 2];
      }
      x.sync(XCL_BO_SYNC_BO_TO_DEVICE, 4 * X_PIXELS, 0);
    }) && dispatch(BACKBONE_A) && dispatch(BACKBONE_B) && guarded("reading the backbone features", [&] {
      s.sync(XCL_BO_SYNC_BO_FROM_DEVICE, FEAT_COLS * FEAT_CORES * FEAT_STRIDE, FEAT_OFF);
    });
    if (!ok)
      return -1;
    // Column c, core j holds the int32 sums of channels [j * FEAT_PER_CORE, (j + 1) * FEAT_PER_CORE) over column
    // c's rows; the five columns add up to the network's sums (exact), scaled as the oracle does in float32.
    const char *sums = sm + FEAT_OFF;
    for (size_t j = 0; j < FEAT_CORES; j++)
      for (size_t k = 0; k < FEAT_PER_CORE; k++) {
        int32_t sum = 0;
        for (size_t c = 0; c < FEAT_COLS; c++) {
          int32_t v;
          std::memcpy(&v, sums + (c * FEAT_CORES + j) * FEAT_STRIDE + 4 * k, 4);
          sum += v;
        }
        feat[j * FEAT_PER_CORE + k] = static_cast<float>(sum) * FEAT_SCALE;
      }
    error[0] = 0;
    return 0;
  }

  int face(const uint8_t *luma, int16_t *heads, size_t n) noexcept {
    if (failed)
      return -1;
    if (n != CVV_FACE_HEADS) {
      fail("cvv_face: heads must hold %d values, not %zu", CVV_FACE_HEADS, n);
      return -1;
    }
    const bool ok = guarded("writing the YuNet input", [&] {
      std::memcpy(yin_m, luma, YN_IN_BYTES);
      yin.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }) && dispatch(YUNET) && guarded("reading the YuNet heads", [&] { yout.sync(XCL_BO_SYNC_BO_FROM_DEVICE); });
    if (!ok)
      return -1;
    std::memcpy(heads, yout_m, YN_OUT_BYTES);
    error[0] = 0;
    return 0;
  }
};

#ifdef CVV_SEG
static_assert(SEG_W == CVV_SEG_W && SEG_H == CVV_SEG_H && SEG_X_ROW == CVV_SEG_IN_ROW, "segmentation input layout");
static_assert(SEG_O_BYTES == CVV_SEG_ALPHA_BYTES, "segmentation output layout");

struct Seg : Handle {
  xrt::device device{0};
  xrt::hw_context context;
  xrt::kernel kernel;
  xrt::bo insts[SEG_N_ENTRIES], x, w, s, o;
  xrt::run runs[SEG_N_ENTRIES];
  uint8_t *xm = nullptr;
  const uint8_t *om = nullptr;

  explicit Seg(const std::string &dir) {
    // The artifacts, hashed in build-npu.sh's order and loaded from those same bytes.
    std::vector<char> xclbin_data, weights, stream[SEG_N_ENTRIES];
    Sha256 sha;
    for (const char *name : SEG_ARTIFACTS) {
      std::vector<char> data = read_file(dir + "/" + name);
      sha.update(data.data(), data.size());
      const std::string file = name;
      if (file == "seg/longpipe.xclbin")
        xclbin_data = std::move(data);
      else if (file == "seg/longpipe.weights")
        weights = std::move(data);
      for (size_t i = 0; i < SEG_N_ENTRIES; i++)
        if (file == std::string("seg/") + SEG_ENTRIES[i] + ".insts")
          stream[i] = std::move(data);
    }
    if (sha.hex() != SEG_BUILD_ID)
      throw std::runtime_error(dir + " holds segmentation artifacts from another build; rerun build-npu.sh");
    if (weights.size() != SEG_W_BYTES)
      throw std::runtime_error("unexpected seg/longpipe.weights size in " + dir);
    for (size_t i = 0; i < SEG_N_ENTRIES; i++)
      if (stream[i].empty() || stream[i].size() % 4)
        throw std::runtime_error(std::string("missing or malformed seg/") + SEG_ENTRIES[i] + ".insts in " + dir);

    open_context(device, xclbin_data, context, kernel);
    x = xrt::bo(device, SEG_X_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
    w = xrt::bo(device, SEG_W_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
    s = xrt::bo(device, SEG_S_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));
    o = xrt::bo(device, SEG_O_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(6));
    xm = x.map<uint8_t *>();
    om = o.map<const uint8_t *>();
    std::memset(xm, 0, SEG_X_BYTES);  // the slack past the last row stays zero
    x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::memcpy(w.map<char *>(), weights.data(), SEG_W_BYTES);
    w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (size_t i = 0; i < SEG_N_ENTRIES; i++) {
      insts[i] = xrt::bo(device, stream[i].size(), XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
      std::memcpy(insts[i].map<char *>(), stream[i].data(), stream[i].size());
      insts[i].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      runs[i] = xrt::run(kernel);
      runs[i].set_arg(0, 3u);
      runs[i].set_arg(1, insts[i]);
      runs[i].set_arg(2, static_cast<uint32_t>(stream[i].size() / 4));
      runs[i].set_arg(3, x);
      runs[i].set_arg(4, w);
      runs[i].set_arg(5, s);
      runs[i].set_arg(6, o);
    }
  }

  int seg(const uint8_t *rgbx, size_t pitch, uint8_t *alpha) noexcept {
    if (failed)
      return -1;
    if (pitch < SEG_X_ROW) {
      fail("cvv_seg: the row pitch %zu is below %d bytes", pitch, CVV_SEG_IN_ROW);
      return -1;
    }
    bool ok = guarded("writing the segmentation input", [&] {
      if (pitch == SEG_X_ROW)
        std::memcpy(xm, rgbx, SEG_H * SEG_X_ROW);
      else
        for (size_t r = 0; r < SEG_H; r++)
          std::memcpy(xm + r * SEG_X_ROW, rgbx + r * pitch, SEG_X_ROW);
      x.sync(XCL_BO_SYNC_BO_TO_DEVICE, SEG_H * SEG_X_ROW, 0);
    });
    for (size_t i = 0; ok && i < SEG_N_ENTRIES; i++)
      ok = dispatch(runs[i], SEG_ENTRIES[i]);
    if (!ok || !guarded("reading the alpha", [&] { o.sync(XCL_BO_SYNC_BO_FROM_DEVICE); }))
      return -1;
    std::memcpy(alpha, om, SEG_O_BYTES);
    error[0] = 0;
    return 0;
  }
};
#endif

#ifdef CVV_HANDS
struct Hands : Handle {
  xrt::device device{0};
  xrt::hw_context context;
  xrt::kernel kernel;
  xrt::bo insts[HANDS_N_ENTRIES], x, w, s, o;
  xrt::run runs[HANDS_N_ENTRIES];
  uint8_t *xm = nullptr, *sm = nullptr;
  std::vector<float> heads;

  explicit Hands(const std::string &dir) {
    std::vector<char> xclbin_data, weights, head_data, stream[HANDS_N_ENTRIES];
    Sha256 sha;
    for (const char *name : HANDS_ARTIFACTS) {
      std::vector<char> data = read_file(dir + "/" + name);
      sha.update(data.data(), data.size());
      const std::string file = name;
      if (file == "hands/hands.xclbin") xclbin_data = std::move(data);
      else if (file == "hands/hands.weights") weights = std::move(data);
      else if (file == "hands/hands-heads.bin") head_data = std::move(data);
      for (size_t i = 0; i < HANDS_N_ENTRIES; i++)
        if (file == std::string("hands/") + HANDS_ENTRIES[i] + ".insts") stream[i] = std::move(data);
    }
    if (sha.hex() != HANDS_BUILD_ID)
      throw std::runtime_error(dir + " holds hand artifacts from another build; rerun build-npu.sh");
    constexpr size_t HEAD_FLOATS = 672 * 128 + 128;
    if (weights.size() != HANDS_W_BYTES || head_data.size() != HEAD_FLOATS * sizeof(float))
      throw std::runtime_error("unexpected hand weights size in " + dir);
    for (size_t i = 0; i < HANDS_N_ENTRIES; i++)
      if (stream[i].empty() || stream[i].size() % 4)
        throw std::runtime_error(std::string("missing or malformed hands/") + HANDS_ENTRIES[i] + ".insts in " + dir);
    heads.resize(HEAD_FLOATS);
    std::memcpy(heads.data(), head_data.data(), head_data.size());
    open_context(device, xclbin_data, context, kernel);
    x = xrt::bo(device, HANDS_X_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
    w = xrt::bo(device, HANDS_W_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
    s = xrt::bo(device, HANDS_S_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));
    o = xrt::bo(device, HANDS_O_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(6));
    xm = x.map<uint8_t *>();
    sm = s.map<uint8_t *>();
    std::memset(xm, 0, HANDS_X_BYTES);
    x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::memset(sm, 0, HANDS_S_BYTES);
    s.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::memcpy(w.map<char *>(), weights.data(), HANDS_W_BYTES);
    w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (size_t i = 0; i < HANDS_N_ENTRIES; i++) {
      insts[i] = xrt::bo(device, stream[i].size(), XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
      std::memcpy(insts[i].map<char *>(), stream[i].data(), stream[i].size());
      insts[i].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      runs[i] = xrt::run(kernel);
      runs[i].set_arg(0, 3u);
      runs[i].set_arg(1, insts[i]);
      runs[i].set_arg(2, static_cast<uint32_t>(stream[i].size() / 4));
      runs[i].set_arg(3, x);
      runs[i].set_arg(4, w);
      runs[i].set_arg(5, s);
      runs[i].set_arg(6, o);
    }
  }

  static size_t tensor_offset(const HandsTensor &t, size_t c, size_t y, size_t x) noexcept {
    const size_t block = c / 8, core = block / t.blocks_per_core, local = block % t.blocks_per_core;
    return t.offset + y * t.pitch + core * t.core_pitch + (local * t.padded_width + x) * 16 + (c % 8) * 2;
  }
  int16_t get(const HandsTensor &t, size_t c, size_t y, size_t x) const noexcept {
    int16_t value;
    std::memcpy(&value, sm + tensor_offset(t, c, y, x), sizeof value);
    return value;
  }
  void put(const HandsTensor &t, size_t c, size_t y, size_t x, int16_t value) noexcept {
    std::memcpy(sm + tensor_offset(t, c, y, x), &value, sizeof value);
  }
  static int16_t round16(int n) noexcept {
    const int base = n >> 4, rem = n - base * 16;
    return static_cast<int16_t>(base + (rem > 8 || (rem == 8 && (base & 1))));
  }
  void resize(size_t which) noexcept {
    const HandsTensor &src = HANDS_RESIZE_SRC[which], &dst = HANDS_RESIZE_DST[which];
    for (size_t c = 0; c < dst.channels; c++)
      for (size_t y = 0; y < dst.height; y++) {
        const int iy = static_cast<int>(y / 2), ya = std::max(iy - (y % 2 == 0), 0);
        const int yb = std::min(ya + 1, static_cast<int>(src.height) - 1);
        const int wy = y % 2 ? 3 : 1;
        for (size_t x = 0; x < dst.width; x++) {
          const int ix = static_cast<int>(x / 2), xa = std::max(ix - (x % 2 == 0), 0);
          const int xb = std::min(xa + 1, static_cast<int>(src.width) - 1);
          const int wx = x % 2 ? 3 : 1;
          // At the left/top edge both taps clamp to zero; their weights still sum to four.
          const int ya0 = y == 0 ? 0 : ya, yb0 = y == 0 ? 0 : yb;
          const int xa0 = x == 0 ? 0 : xa, xb0 = x == 0 ? 0 : xb;
          const int n = wy * (wx * get(src, c, ya0, xa0) + (4-wx) * get(src, c, ya0, xb0)) +
                        (4-wy) * (wx * get(src, c, yb0, xa0) + (4-wx) * get(src, c, yb0, xb0));
          put(dst, c, y, x, round16(n));
        }
      }
  }
  bool input(const uint8_t *rgb, size_t size) noexcept {
    return guarded("writing hands input", [&] {
      for (size_t y = 0; y < size; y++)
        for (size_t col = 0; col < size; col++) {
          const uint8_t *in = rgb + (y * size + col) * 3;
          uint8_t *out = xm + y * HANDS_X_ROW + col * 4;
          out[0] = in[0]; out[1] = in[1]; out[2] = in[2];
        }
      x.sync(XCL_BO_SYNC_BO_TO_DEVICE, size * HANDS_X_ROW, 0);
    });
  }
  bool entry(size_t i) noexcept { return dispatch(runs[i], HANDS_ENTRIES[i]); }
  bool read_s() noexcept { return guarded("reading hands scratch", [&] { s.sync(XCL_BO_SYNC_BO_FROM_DEVICE); }); }
  bool write_s() noexcept { return guarded("writing hands scratch", [&] { s.sync(XCL_BO_SYNC_BO_TO_DEVICE); }); }

  int palm(const uint8_t *rgb, int16_t *boxes, int16_t *logits) noexcept {
    if (failed || !input(rgb, 192) || !entry(0) || !entry(1) || !read_s()) return -1;
    resize(0);
    if (!write_s() || !entry(2) || !read_s()) return -1;
    resize(1);
    if (!write_s() || !entry(3) || !read_s()) return -1;
    size_t base = 0;
    for (size_t stride = 0; stride < 2; stride++) {
      const HandsTensor &b = HANDS_HEADS[stride], &score = HANDS_HEADS[2 + stride];
      const size_t anchors = b.channels / 18;
      for (size_t y = 0; y < b.height; y++)
        for (size_t x = 0; x < b.width; x++)
          for (size_t a = 0; a < anchors; a++, base++) {
            logits[base] = get(score, a, y, x);
            for (size_t k = 0; k < 18; k++) boxes[base * 18 + k] = get(b, a * 18 + k, y, x);
          }
    }
    error[0] = 0;
    return 0;
  }
  int landmark(const uint8_t *rgb, float *points, float *presence, float *handedness, float *world) noexcept {
    if (failed || !input(rgb, 224)) return -1;
    for (size_t i = 4; i < HANDS_N_ENTRIES; i++) if (!entry(i)) return -1;
    if (!read_s()) return -1;
    float pooled[672];
    for (size_t c = 0; c < 672; c++) {
      int64_t sum = 0;
      for (size_t y = 0; y < 7; y++) for (size_t x = 0; x < 7; x++) sum += get(HANDS_LANDMARK, c, y, x);
      pooled[c] = static_cast<float>(sum) * HANDS_GAP_SCALE;
    }
    const float *weight = heads.data();
    float *outputs[] = {points, presence, handedness, world};
    const size_t widths[] = {63, 1, 1, 63};
    for (size_t h = 0; h < 4; h++) {
      const size_t n = widths[h];
      float *out = outputs[h];
      std::fill(out, out + n, 0.0f);
      for (size_t k = 0; k < 672; k++)
        for (size_t j = 0; j < n; j++) {
          volatile float product = pooled[k] * weight[k * n + j];
          out[j] += product;
        }
      weight += 672 * n;
      for (size_t j = 0; j < n; j++) out[j] += weight[j];
      weight += n;
    }
    *presence = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(*presence))));
    *handedness = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(*handedness))));
    error[0] = 0;
    return 0;
  }
};
#endif

void set_error(char *err, size_t len, const char *what) noexcept {
  if (err && len)
    std::snprintf(err, len, "%s", what);
}

}  // namespace

#define CVV_API __attribute__((visibility("default")))

extern "C" {

CVV_API void *cvv_npu_open(const char *dir, char *err, size_t err_len) noexcept {
  try {
    return new Npu(dir);
  } catch (const std::exception &e) {
    set_error(err, err_len, e.what());
  } catch (...) {
    set_error(err, err_len, "unknown exception");
  }
  return nullptr;
}

CVV_API int cvv_backbone(void *h, const uint8_t *rgb224, float feat[512]) noexcept {
  return static_cast<Npu *>(h)->backbone(rgb224, feat);
}

CVV_API int cvv_face(void *h, const uint8_t *luma640x360, int16_t *heads, size_t n) noexcept {
  return static_cast<Npu *>(h)->face(luma640x360, heads, n);
}

CVV_API const float *cvv_face_scales(void) noexcept { return &FACE_SCALES[0][0]; }

CVV_API const uint8_t *cvv_npu_heads(void *h, size_t *len) noexcept {
  const Npu *n = static_cast<const Npu *>(h);
  *len = n->heads.size();
  return reinterpret_cast<const uint8_t *>(n->heads.data());
}

CVV_API const char *cvv_npu_error(void *h) noexcept { return h ? static_cast<Npu *>(h)->error : ""; }

CVV_API void cvv_npu_close(void *h) noexcept {
  Npu *n = static_cast<Npu *>(h);
  if (n && !n->leaked)  // a leaked handle may still be in use by the device: it is never destroyed
    delete n;
}

#ifdef CVV_SEG
CVV_API void *cvv_seg_open(const char *dir, char *err, size_t err_len) noexcept {
  try {
    return new Seg(dir);
  } catch (const std::exception &e) {
    set_error(err, err_len, e.what());
  } catch (...) {
    set_error(err, err_len, "unknown exception");
  }
  return nullptr;
}

CVV_API int cvv_seg(void *h, const uint8_t *rgbx, size_t pitch, uint8_t *alpha) noexcept {
  return static_cast<Seg *>(h)->seg(rgbx, pitch, alpha);
}

CVV_API const char *cvv_seg_error(void *h) noexcept { return h ? static_cast<Seg *>(h)->error : ""; }

CVV_API void cvv_seg_close(void *h) noexcept {
  Seg *n = static_cast<Seg *>(h);
  if (n && !n->leaked)
    delete n;
}
#else
CVV_API void *cvv_seg_open(const char *, char *err, size_t err_len) noexcept {
  set_error(err, err_len, "this NPU build has no segmentation design (build-npu.sh without npu/lp_design.py)");
  return nullptr;
}

CVV_API int cvv_seg(void *, const uint8_t *, size_t, uint8_t *) noexcept { return -1; }

CVV_API const char *cvv_seg_error(void *) noexcept { return "this NPU build has no segmentation design"; }

CVV_API void cvv_seg_close(void *) noexcept {}
#endif

#ifdef CVV_HANDS
CVV_API void *cvv_hands_open(const char *dir, char *err, size_t err_len) noexcept {
  try {
    return new Hands(dir);
  } catch (const std::exception &e) {
    set_error(err, err_len, e.what());
  } catch (...) {
    set_error(err, err_len, "unknown exception");
  }
  return nullptr;
}
CVV_API int cvv_hands_palm(void *h, const uint8_t *rgb, int16_t *boxes, int16_t *logits) noexcept {
  return static_cast<Hands *>(h)->palm(rgb, boxes, logits);
}
CVV_API int cvv_hands_landmark(void *h, const uint8_t *rgb, float *points, float *presence, float *handedness,
                               float *world) noexcept {
  return static_cast<Hands *>(h)->landmark(rgb, points, presence, handedness, world);
}
CVV_API const float *cvv_hands_scales(void) noexcept { return HANDS_SCALES; }
CVV_API const char *cvv_hands_error(void *h) noexcept { return h ? static_cast<Hands *>(h)->error : ""; }
CVV_API void cvv_hands_close(void *h) noexcept {
  Hands *n = static_cast<Hands *>(h);
  if (n && !n->leaked) delete n;
}
#endif

} // extern "C"
