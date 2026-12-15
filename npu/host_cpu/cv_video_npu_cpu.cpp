/* cv_video_npu_cpu.cpp -- OpenVINO backend with the same C ABI as cv_video_npu.cpp.
 *
 * Used on machines without AMD XDNA (Ryzen AI). The engine opens this shim exactly like the XDNA one and gets the
 * same layout of results, computed from the ONNX models in the install directory:
 *   resnet18_svdlut.onnx   SVDLUT ResNet-18 backbone (512 features)
 *   yunet.onnx             YuNet face detector (logit/regression heads packed as int16)
 *   seg/rvm_static.onnx    RVM person segmentation at fixed 512x320 (recurrent state per handle); the dynamic
 *                          seg/rvm.onnx is used when the static model is absent
 *   hands/palm.onnx        MediaPipe palm detector
 *   hands/handpose.onnx    MediaPipe hand landmarks
 *
 * Results are functionally equivalent to the integer NPU build, not bit-exact with its quantized oracle.
 *
 * Devices. Each model runs on the Intel NPU when OpenVINO finds one, else on the CPU:
 *   CLEARVIDEO_OV_DEVICE              every model (AUTO, the default, picks NPU when present)
 *   CLEARVIDEO_OV_BACKBONE_DEVICE     resnet18_svdlut.onnx
 *   CLEARVIDEO_OV_FACE_DEVICE         yunet.onnx
 *   CLEARVIDEO_OV_SEG_DEVICE          seg/rvm_static.onnx (CPU by default: the NPU is slower for this model)
 *   CLEARVIDEO_OV_HANDS_DEVICE        hands/palm.onnx and hands/handpose.onnx
 * A model that does not compile on the requested device falls back to the CPU with a message on stderr.
 *
 * On NixOS the Level Zero loader and the Intel NPU driver live in separate store paths; build-npu-cpu.sh copies
 * them beside the OpenVINO plugins, and this shim points the loader at the driver (ZE_ENABLE_ALT_DRIVERS).
 */
#include "cv_video_npu.h"

#include <openvino/c/openvino.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#define CVV_API __attribute__((visibility("default")))

namespace {

std::string ov_error(const char* what) {
    const char* msg = ov_get_last_err_msg();
    std::string s = what;
    if (msg && *msg) {
        s += ": ";
        s += msg;
    }
    return s;
}

void set_err(char* err, size_t err_len, const std::string& msg) {
    if (!err || err_len == 0)
        return;
    std::snprintf(err, err_len, "%s", msg.c_str());
}

// The directory this shim was loaded from, so the NPU driver beside it can be named by absolute path.
std::string shim_dir() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&shim_dir), &info) == 0 || !info.dli_fname)
        return {};
    std::string path = info.dli_fname;
    size_t slash = path.rfind('/');
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

bool file_exists(const std::string& path) {
    std::ifstream f(path);
    return f.good();
}

// The Intel NPU plugin loads the Level Zero loader, which loads a driver by name. On NixOS the driver sits in its
// own store path, so name it by absolute path when it was copied beside the plugins.
void prepare_npu() {
    if (std::getenv("ZE_ENABLE_ALT_DRIVERS"))
        return;
    std::string dir = shim_dir();
    if (dir.empty())
        return;
    std::string driver = dir + "/lib/libze_intel_npu.so.1";
    if (file_exists(driver))
        setenv("ZE_ENABLE_ALT_DRIVERS", driver.c_str(), 1);
}

// Compiled models are cached, so the NPU does not recompile them at every start (about 3 s the first time).
std::string cache_dir() {
    const char* d = std::getenv("CLEARVIDEO_OV_CACHE");
    if (d && *d)
        return d;
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    if (xdg && *xdg)
        return std::string(xdg) + "/clearvideo/ov-cache";
    const char* home = std::getenv("HOME");
    if (!home || !*home)
        return {};
    return std::string(home) + "/.cache/clearvideo/ov-cache";
}

void enable_cache(ov_core_t* core) {
    std::string dir = cache_dir();
    if (dir.empty())
        return;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec)
        return;
    ov_core_set_property(core, nullptr, "CACHE_DIR", dir.c_str(), nullptr);
}

bool has_npu(ov_core_t* core) {
    ov_available_devices_t devices{nullptr, 0};
    if (ov_core_get_available_devices(core, &devices) != 0)
        return false;
    bool found = false;
    for (size_t i = 0; i < devices.size; i++) {
        if (devices.devices[i] && std::strncmp(devices.devices[i], "NPU", 3) == 0)
            found = true;
    }
    ov_available_devices_free(&devices);
    return found;
}

// CLEARVIDEO_OV_<PART>_DEVICE, else CLEARVIDEO_OV_DEVICE, else AUTO (CPU for segmentation: the NPU is slower there).
std::string requested_device(const char* part) {
    std::string key = std::string("CLEARVIDEO_OV_") + part + "_DEVICE";
    const char* d = std::getenv(key.c_str());
    if (!d || !*d)
        d = std::getenv("CLEARVIDEO_OV_DEVICE");
    if (!d || !*d)
        return std::strcmp(part, "SEG") == 0 ? "CPU" : "AUTO";
    return d;
}

struct Model {
    ov_compiled_model_t* cm = nullptr;
    ov_infer_request_t* req = nullptr;
    std::string device;

    Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model() { close(); }

    void close() {
        if (req) {
            ov_infer_request_free(req);
            req = nullptr;
        }
        if (cm) {
            ov_compiled_model_free(cm);
            cm = nullptr;
        }
    }

    bool open(ov_core_t* core, const std::string& path, const char* part, std::string& err) {
        close();
        std::string dev = requested_device(part);
        if (dev == "AUTO" || dev == "auto")
            dev = has_npu(core) ? "NPU" : "CPU";
        if (ov_core_compile_model_from_file(core, path.c_str(), dev.c_str(), 0, &cm) != 0) {
            std::string first = ov_error(("loading " + path + " on " + dev).c_str());
            if (dev == "CPU") {
                err = first;
                return false;
            }
            std::fprintf(stderr, "clearvideo: %s; using the CPU\n", first.c_str());
            if (ov_core_compile_model_from_file(core, path.c_str(), "CPU", 0, &cm) != 0) {
                err = ov_error(("loading " + path + " on CPU").c_str());
                return false;
            }
            dev = "CPU";
        }
        device = dev;
        if (ov_compiled_model_create_infer_request(cm, &req) != 0) {
            err = ov_error("creating infer request");
            close();
            return false;
        }
        return true;
    }
};

struct InputTensor {
    ov_tensor_t* t = nullptr;
    ov_shape_t shape{0, nullptr};

    ~InputTensor() {
        if (t) {
            ov_tensor_free(t);
            t = nullptr;
        }
        if (shape.dims) {
            ov_shape_free(&shape);
            shape.dims = nullptr;
        }
    }

    bool set(Model& m, const char* name, void* data, std::initializer_list<int64_t> dims, std::string& err) {
        if (shape.dims) {
            ov_shape_free(&shape);
            shape.dims = nullptr;
            shape.rank = 0;
        }
        std::vector<int64_t> d(dims);
        if (ov_shape_create((int64_t)d.size(), d.data(), &shape) != 0) {
            err = ov_error("creating input shape");
            return false;
        }
        if (ov_tensor_create_from_host_ptr(F32, shape, data, &t) != 0) {
            err = ov_error("creating input tensor");
            return false;
        }
        if (ov_infer_request_set_tensor(m.req, name, t) != 0) {
            err = ov_error((std::string("setting input ") + name).c_str());
            return false;
        }
        return true;
    }
};

struct OutputTensor {
    ov_tensor_t* t = nullptr;
    const float* data = nullptr;
    size_t size = 0;

    ~OutputTensor() {
        if (t) {
            ov_tensor_free(t);
            t = nullptr;
        }
    }

    bool get(Model& m, size_t idx, size_t need, std::string& err) {
        if (ov_infer_request_get_output_tensor_by_index(m.req, idx, &t) != 0) {
            err = ov_error(("getting output " + std::to_string(idx)).c_str());
            return false;
        }
        if (ov_tensor_get_size(t, &size) != 0) {
            err = ov_error("reading output size");
            return false;
        }
        void* p = nullptr;
        if (ov_tensor_data(t, &p) != 0) {
            err = ov_error("reading output data");
            return false;
        }
        data = static_cast<const float*>(p);
        if (size < need) {
            err = "output " + std::to_string(idx) + " has " + std::to_string(size) + " elements, need " +
                  std::to_string(need);
            return false;
        }
        return true;
    }
};

bool infer(Model& m, InputTensor* inputs, size_t n_inputs, std::string& err) {
    (void)inputs;
    (void)n_inputs;
    if (ov_infer_request_infer(m.req) != 0) {
        err = ov_error("inference");
        return false;
    }
    return true;
}

int16_t quantize(float v, float scale) {
    double q = std::nearbyint(static_cast<double>(v) / static_cast<double>(scale));
    if (!std::isfinite(q))
        q = 0.0;
    q = std::clamp(q, -32767.0, 32767.0);
    return static_cast<int16_t>(q);
}

bool read_file(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot read " + path;
        return false;
    }
    f.seekg(0, std::ios::end);
    std::streamoff n = f.tellg();
    if (n < 0) {
        err = "cannot size " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(n));
    if (n > 0 && !f.read(reinterpret_cast<char*>(out.data()), n)) {
        err = "cannot read " + path;
        return false;
    }
    return true;
}

// The scales the Rust side multiplies each packed int16 value by. Chosen to cover the model's ranges with
// enough precision for the engine's decode.
constexpr float FACE_SCALES[3][6] = {
    {1.0f / 512.0f, 1.0f / 512.0f, 1.0f / 1024.0f, 1.0f / 1024.0f, 1.0f / 1024.0f, 1.0f / 1024.0f},
    {1.0f / 512.0f, 1.0f / 512.0f, 1.0f / 1024.0f, 1.0f / 1024.0f, 1.0f / 1024.0f, 1.0f / 1024.0f},
    {1.0f / 512.0f, 1.0f / 512.0f, 1.0f / 1024.0f, 1.0f / 1024.0f, 1.0f / 1024.0f, 1.0f / 1024.0f},
};
constexpr float PALM_BOX_SCALE = 1.0f / 64.0f;
constexpr float PALM_LOGIT_SCALE = 1.0f / 256.0f;
constexpr float HANDS_SCALES[2] = {PALM_BOX_SCALE, PALM_LOGIT_SCALE};

struct Resident {
    ov_core_t* core = nullptr;
    Model backbone;
    Model yunet;
    std::vector<uint8_t> heads;
    std::vector<float> rgb224;  // 3 * 224 * 224, NCHW
    std::vector<float> gray;    // 3 * 640 * 640, NCHW
    std::string err;

    ~Resident() {
        backbone.close();
        yunet.close();
        if (core)
            ov_core_free(core);
    }
};

struct SegHandle {
    ov_core_t* core = nullptr;
    Model model;
    bool static_model = false;  // seg/rvm_static.onnx: fixed shapes, no downsample_ratio input
    std::vector<float> src;     // 3 * 320 * 512, NCHW
    std::vector<float> ratio{0.25f};
    // Recurrent RVM states, copied from the last inference; 1x1x1x1 zeros for the dynamic model.
    std::vector<float> state[4];
    std::vector<int64_t> state_dims[4];
    std::string err;

    ~SegHandle() {
        model.close();
        if (core)
            ov_core_free(core);
    }
};

struct HandsHandle {
    ov_core_t* core = nullptr;
    Model palm;
    Model hand;
    std::vector<float> palm_in;   // 1 * 192 * 192 * 3 NHWC
    std::vector<float> hand_in;   // 1 * 224 * 224 * 3 NHWC
    std::string err;

    ~HandsHandle() {
        palm.close();
        hand.close();
        if (core)
            ov_core_free(core);
    }
};

void fill_nchw(std::vector<float>& dst, const uint8_t* rgb, size_t w, size_t h, size_t channels_stride,
               size_t row_stride, bool strip_alpha) {
    const size_t plane = w * h;
    dst.resize(3 * plane);
    for (size_t y = 0; y < h; y++) {
        const uint8_t* row = rgb + y * row_stride;
        for (size_t x = 0; x < w; x++) {
            const uint8_t* p = row + x * channels_stride;
            dst[0 * plane + y * w + x] = static_cast<float>(p[0]) * (1.0f / 255.0f);
            dst[1 * plane + y * w + x] = static_cast<float>(p[1]) * (1.0f / 255.0f);
            dst[2 * plane + y * w + x] = static_cast<float>(p[2]) * (1.0f / 255.0f);
        }
    }
    (void)strip_alpha;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Resident design: ResNet-18 backbone + YuNet face heads

extern "C" {

CVV_API void* cvv_npu_open(const char* dir, char* err, size_t err_len) CVV_NOEXCEPT {
    auto* h = new (std::nothrow) Resident();
    if (!h) {
        set_err(err, err_len, "out of memory");
        return nullptr;
    }
    std::string base = dir ? dir : "";
    prepare_npu();
    if (ov_core_create(&h->core) != 0) {
        h->err = ov_error("creating OpenVINO core");
        set_err(err, err_len, h->err);
        delete h;
        return nullptr;
    }
    enable_cache(h->core);
    if (!h->backbone.open(h->core, base + "/resnet18_svdlut.onnx", "BACKBONE", h->err) ||
        !h->yunet.open(h->core, base + "/yunet.onnx", "FACE", h->err)) {
        set_err(err, err_len, h->err);
        delete h;
        return nullptr;
    }
    if (!read_file(base + "/svdlut_heads.bin", h->heads, h->err)) {
        set_err(err, err_len, h->err);
        delete h;
        return nullptr;
    }
    h->rgb224.assign(3 * 224 * 224, 0.0f);
    h->gray.assign(3 * 640 * 640, 0.0f);
    std::fprintf(stderr, "clearvideo: backbone on %s, face on %s\n", h->backbone.device.c_str(),
                 h->yunet.device.c_str());
    return h;
}

CVV_API int cvv_backbone(void* handle, const uint8_t* rgb224, float feat[512]) CVV_NOEXCEPT {
    if (!handle || !rgb224 || !feat)
        return -1;
    auto* h = static_cast<Resident*>(handle);
    const size_t plane = 224 * 224;
    for (size_t i = 0; i < plane; i++) {
        h->rgb224[0 * plane + i] = static_cast<float>(rgb224[3 * i + 0]) * (1.0f / 255.0f);
        h->rgb224[1 * plane + i] = static_cast<float>(rgb224[3 * i + 1]) * (1.0f / 255.0f);
        h->rgb224[2 * plane + i] = static_cast<float>(rgb224[3 * i + 2]) * (1.0f / 255.0f);
    }
    InputTensor in;
    if (!in.set(h->backbone, "x", h->rgb224.data(), {1, 3, 224, 224}, h->err) ||
        !infer(h->backbone, &in, 1, h->err)) {
        return -2;
    }
    OutputTensor out;
    if (!out.get(h->backbone, 0, 512, h->err))
        return -3;
    std::memcpy(feat, out.data, 512 * sizeof(float));
    return 0;
}

CVV_API int cvv_face(void* handle, const uint8_t* luma640x360, int16_t* heads, size_t n) CVV_NOEXCEPT {
    if (!handle || !luma640x360 || !heads || n < CVV_FACE_HEADS)
        return -1;
    auto* h = static_cast<Resident*>(handle);
    const size_t plane = 640 * 640;
    std::fill(h->gray.begin(), h->gray.end(), 0.0f);
    for (size_t y = 0; y < 360; y++) {
        const uint8_t* row = luma640x360 + y * 640;
        for (size_t x = 0; x < 640; x++) {
            float v = static_cast<float>(row[x]);
            h->gray[0 * plane + y * 640 + x] = v;
            h->gray[1 * plane + y * 640 + x] = v;
            h->gray[2 * plane + y * 640 + x] = v;
        }
    }
    InputTensor in;
    if (!in.set(h->yunet, "input", h->gray.data(), {1, 3, 640, 640}, h->err) ||
        !infer(h->yunet, &in, 1, h->err)) {
        return -2;
    }
    static const int grid[3] = {80, 40, 20};
    // Model outputs: cls_8, cls_16, cls_32, obj_8, obj_16, obj_32, bbox_8, bbox_16, bbox_32, ...
    OutputTensor cls[3], obj[3], box[3];
    for (int k = 0; k < 3; k++) {
        size_t cells = static_cast<size_t>(grid[k]) * static_cast<size_t>(grid[k]);
        if (!cls[k].get(h->yunet, k, cells, h->err) || !obj[k].get(h->yunet, k + 3, cells, h->err) ||
            !box[k].get(h->yunet, k + 6, cells * 4, h->err)) {
            return -3;
        }
    }
    static const size_t offsets[3] = {CVV_FACE_HEAD8, CVV_FACE_HEAD16, CVV_FACE_HEAD32};
    for (int k = 0; k < 3; k++) {
        size_t cells = static_cast<size_t>(grid[k]) * static_cast<size_t>(grid[k]);
        size_t off = offsets[k];
        for (size_t i = 0; i < cells; i++) {
            // The ONNX model outputs cls/obj probabilities; the engine expects logits.
            auto logit = [](float p) {
                float c = std::clamp(p, 1e-6f, 1.0f - 1e-6f);
                return std::log(c / (1.0f - c));
            };
            float q[6] = {logit(cls[k].data[i]), logit(obj[k].data[i]), box[k].data[4 * i + 0],
                          box[k].data[4 * i + 1], box[k].data[4 * i + 2], box[k].data[4 * i + 3]};
            for (int c = 0; c < 6; c++) {
                heads[off + i * 8 + c] = quantize(q[c], FACE_SCALES[k][c]);
            }
            heads[off + i * 8 + 6] = 0;
            heads[off + i * 8 + 7] = 0;
        }
    }
    return 0;
}

CVV_API const float* cvv_face_scales(void) CVV_NOEXCEPT {
    return &FACE_SCALES[0][0];
}

CVV_API const uint8_t* cvv_npu_heads(void* handle, size_t* len) CVV_NOEXCEPT {
    auto* h = static_cast<Resident*>(handle);
    if (!h)
        return nullptr;
    if (len)
        *len = h->heads.size();
    return h->heads.data();
}

CVV_API const char* cvv_npu_error(void* handle) CVV_NOEXCEPT {
    auto* h = static_cast<Resident*>(handle);
    return h ? h->err.c_str() : "no handle";
}

CVV_API void cvv_npu_close(void* handle) CVV_NOEXCEPT {
    delete static_cast<Resident*>(handle);
}

// ---------------------------------------------------------------------------------------------------------------------
// Segmentation: RVM MobileNetV3 at 512 x 320

CVV_API void* cvv_seg_open(const char* dir, char* err, size_t err_len) CVV_NOEXCEPT {
    auto* h = new (std::nothrow) SegHandle();
    if (!h) {
        set_err(err, err_len, "out of memory");
        return nullptr;
    }
    std::string base = dir ? dir : "";
    prepare_npu();
    if (ov_core_create(&h->core) != 0) {
        h->err = ov_error("creating OpenVINO core");
        set_err(err, err_len, h->err);
        delete h;
        return nullptr;
    }
    enable_cache(h->core);
    // The static model compiles on the Intel NPU; the dynamic one does not (its shape math reads an input).
    h->static_model = file_exists(base + "/seg/rvm_static.onnx");
    if (!h->model.open(h->core, base + (h->static_model ? "/seg/rvm_static.onnx" : "/seg/rvm.onnx"), "SEG",
                       h->err)) {
        set_err(err, err_len, h->err);
        delete h;
        return nullptr;
    }
    h->src.assign(3 * 320 * 512, 0.0f);
    if (h->static_model) {
        // RVM at 512x320 with downsample_ratio 0.25: working size 128x80, states at 1/2, 1/4, 1/8, 1/16.
        static const int64_t dims[4][4] = {{1, 16, 40, 64}, {1, 20, 20, 32}, {1, 40, 10, 16}, {1, 64, 5, 8}};
        for (int i = 0; i < 4; i++) {
            h->state_dims[i] = {dims[i][0], dims[i][1], dims[i][2], dims[i][3]};
            h->state[i].assign(static_cast<size_t>(dims[i][0] * dims[i][1] * dims[i][2] * dims[i][3]), 0.0f);
        }
    } else {
        for (int i = 0; i < 4; i++) {
            h->state[i].assign(1, 0.0f);
            h->state_dims[i] = {1, 1, 1, 1};
        }
    }
    std::fprintf(stderr, "clearvideo: segmentation on %s\n", h->model.device.c_str());
    return h;
}

CVV_API int cvv_seg(void* handle, const uint8_t* rgbx, size_t pitch, uint8_t* alpha) CVV_NOEXCEPT {
    if (!handle || !rgbx || !alpha || pitch < 512 * 4)
        return -1;
    auto* h = static_cast<SegHandle*>(handle);
    fill_nchw(h->src, rgbx, 512, 320, 4, pitch, true);

    InputTensor src, r[4], ratio;
    if (!src.set(h->model, "src", h->src.data(), {1, 3, 320, 512}, h->err))
        return -2;
    static const char* names[4] = {"r1i", "r2i", "r3i", "r4i"};
    for (int i = 0; i < 4; i++) {
        std::vector<int64_t> d = h->state_dims[i];
        if (!r[i].set(h->model, names[i], h->state[i].data(), {d[0], d[1], d[2], d[3]}, h->err))
            return -2;
    }
    if (!h->static_model && !ratio.set(h->model, "downsample_ratio", h->ratio.data(), {1}, h->err))
        return -2;
    if (!infer(h->model, &src, 1, h->err))
        return -2;

    OutputTensor pha;
    if (!pha.get(h->model, 1, 320 * 512, h->err))
        return -3;
    for (size_t i = 0; i < 320 * 512; i++) {
        float v = std::clamp(pha.data[i], 0.0f, 1.0f);
        alpha[i] = static_cast<uint8_t>(std::floor(v * 255.0f + 0.5f));
    }

    // Keep the recurrent state for the next frame.
    for (int i = 0; i < 4; i++) {
        OutputTensor st;
        if (!st.get(h->model, 2 + i, 1, h->err))
            return -4;
        ov_shape_t shape{0, nullptr};
        if (ov_tensor_get_shape(st.t, &shape) != 0) {
            h->err = ov_error("reading state shape");
            return -4;
        }
        if (shape.rank != 4) {
            if (shape.dims)
                ov_shape_free(&shape);
            h->err = "unexpected recurrent state rank";
            return -4;
        }
        h->state_dims[i] = {shape.dims[0], shape.dims[1], shape.dims[2], shape.dims[3]};
        if (shape.dims)
            ov_shape_free(&shape);
        h->state[i].assign(st.data, st.data + st.size);
    }
    return 0;
}

CVV_API const char* cvv_seg_error(void* handle) CVV_NOEXCEPT {
    auto* h = static_cast<SegHandle*>(handle);
    return h ? h->err.c_str() : "no handle";
}

CVV_API void cvv_seg_close(void* handle) CVV_NOEXCEPT {
    delete static_cast<SegHandle*>(handle);
}

// ---------------------------------------------------------------------------------------------------------------------
// Hands: MediaPipe palm detection and hand landmarks

CVV_API void* cvv_hands_open(const char* dir, char* err, size_t err_len) CVV_NOEXCEPT {
    auto* h = new (std::nothrow) HandsHandle();
    if (!h) {
        set_err(err, err_len, "out of memory");
        return nullptr;
    }
    std::string base = dir ? dir : "";
    prepare_npu();
    if (ov_core_create(&h->core) != 0) {
        h->err = ov_error("creating OpenVINO core");
        set_err(err, err_len, h->err);
        delete h;
        return nullptr;
    }
    enable_cache(h->core);
    if (!h->palm.open(h->core, base + "/hands/palm.onnx", "HANDS", h->err) ||
        !h->hand.open(h->core, base + "/hands/handpose.onnx", "HANDS", h->err)) {
        set_err(err, err_len, h->err);
        delete h;
        return nullptr;
    }
    h->palm_in.assign(192 * 192 * 3, 0.0f);
    h->hand_in.assign(224 * 224 * 3, 0.0f);
    std::fprintf(stderr, "clearvideo: hands on %s\n", h->palm.device.c_str());
    return h;
}

CVV_API int cvv_hands_palm(void* handle, const uint8_t* rgb192, int16_t boxes[CVV_HANDS_PALM_BOX_VALUES],
                           int16_t logits[CVV_HANDS_PALM_ANCHORS]) CVV_NOEXCEPT {
    if (!handle || !rgb192 || !boxes || !logits)
        return -1;
    auto* h = static_cast<HandsHandle*>(handle);
    for (size_t i = 0; i < 192 * 192 * 3; i++)
        h->palm_in[i] = static_cast<float>(rgb192[i]) * (1.0f / 255.0f);
    InputTensor in;
    if (!in.set(h->palm, "input_1", h->palm_in.data(), {1, 192, 192, 3}, h->err) ||
        !infer(h->palm, &in, 1, h->err)) {
        return -2;
    }
    OutputTensor b, l;
    if (!b.get(h->palm, 0, CVV_HANDS_PALM_BOX_VALUES, h->err) ||
        !l.get(h->palm, 1, CVV_HANDS_PALM_ANCHORS, h->err)) {
        return -3;
    }
    for (size_t i = 0; i < CVV_HANDS_PALM_BOX_VALUES; i++)
        boxes[i] = quantize(b.data[i], PALM_BOX_SCALE);
    for (size_t i = 0; i < CVV_HANDS_PALM_ANCHORS; i++)
        logits[i] = quantize(l.data[i], PALM_LOGIT_SCALE);
    return 0;
}

CVV_API int cvv_hands_landmark(void* handle, const uint8_t* rgb224, float points[CVV_HANDS_POINTS],
                               float* presence, float* handedness, float world[CVV_HANDS_POINTS]) CVV_NOEXCEPT {
    if (!handle || !rgb224 || !points || !presence || !handedness || !world)
        return -1;
    auto* h = static_cast<HandsHandle*>(handle);
    for (size_t i = 0; i < 224 * 224 * 3; i++)
        h->hand_in[i] = static_cast<float>(rgb224[i]) * (1.0f / 255.0f);
    InputTensor in;
    if (!in.set(h->hand, "input_1", h->hand_in.data(), {1, 224, 224, 3}, h->err) ||
        !infer(h->hand, &in, 1, h->err)) {
        return -2;
    }
    OutputTensor pts, pres, handed, wrld;
    if (!pts.get(h->hand, 0, CVV_HANDS_POINTS, h->err) || !pres.get(h->hand, 1, 1, h->err) ||
        !handed.get(h->hand, 2, 1, h->err) || !wrld.get(h->hand, 3, CVV_HANDS_POINTS, h->err)) {
        return -3;
    }
    std::memcpy(points, pts.data, CVV_HANDS_POINTS * sizeof(float));
    *presence = pres.data[0];
    *handedness = handed.data[0];
    std::memcpy(world, wrld.data, CVV_HANDS_POINTS * sizeof(float));
    return 0;
}

CVV_API const float* cvv_hands_scales(void) CVV_NOEXCEPT {
    return HANDS_SCALES;
}

CVV_API const char* cvv_hands_error(void* handle) CVV_NOEXCEPT {
    auto* h = static_cast<HandsHandle*>(handle);
    return h ? h->err.c_str() : "no handle";
}

CVV_API void cvv_hands_close(void* handle) CVV_NOEXCEPT {
    delete static_cast<HandsHandle*>(handle);
}

}  // extern "C"
