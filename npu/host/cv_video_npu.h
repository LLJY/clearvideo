/* cv_video_npu.h -- C ABI of ClearVideo's NPU host shim (libcv_video_npu.so), loaded with dlopen by cv-npu.
 *
 * One handle owns one XRT hardware context (priority NORMAL) on the resident design of <dir>: clearvideo.xclbin,
 * the instruction streams of its entries (backbone_a.insts, backbone_b.insts, yunet.insts), backbone.weights and
 * svdlut_heads.bin, as build-npu.sh installs them. cvv_npu_open checks that these files are the ones the library was
 * built with (a SHA-256 over them, compiled in) and loads the xclbin, streams and weights from the bytes it hashed;
 * it keeps the bytes of svdlut_heads.bin it hashed for the handle's lifetime (cvv_npu_heads).
 *
 * Functions return 0 on success and < 0 on error; none throws. After an error the handle is only valid for
 * cvv_npu_heads, cvv_npu_error and cvv_npu_close, and the caller opens a new one. Each dispatch is waited for
 * 100 ms; on a timeout or any failure after it was submitted, the call returns only once the run has stopped (the
 * driver ends a hung run within about 2 s; the call waits up to 10 s), so the device no longer writes the handle's
 * buffers. A run that never stops is reported in the error message, and cvv_npu_close then leaks the handle instead
 * of destroying it.
 * A handle is used from one thread at a time. No call allocates memory after cvv_npu_open.
 *
 * Testing only: CVV_NPU_FAULT=timeout in the environment of cvv_npu_open makes every dispatch of the handle fail
 * as timed out right after submission; CVV_NPU_FAULT=stuck also skips the wait for the run to stop (handle leaked).
 */
#ifndef CV_VIDEO_NPU_H
#define CV_VIDEO_NPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define CVV_NOEXCEPT noexcept
extern "C" {
#else
#define CVV_NOEXCEPT
#endif

/* Opens the NPU artifacts in dir. Returns a handle, or NULL with a message in err (if err_len > 0). */
void *cvv_npu_open(const char *dir, char *err, size_t err_len) CVV_NOEXCEPT;

/* The ResNet-18 backbone on one frame (two dispatches). rgb224: 224 x 224 x 3 u8, HWC, row-major (the engine's
 * transport: clipped to [0, 1], x * 255 + 0.5 truncated). feat: the 512 features, the global average pool of the
 * last layer as npu/oracle.py `resnet_features_q` computes them (int32 sums times the calibrated scale, in float32),
 * bit-exact. */
int cvv_backbone(void *h, const uint8_t *rgb224, float feat[512]) CVV_NOEXCEPT;

/* YuNet input and head layout. The input is the 640 x 360 stretched gray, u8, row-major (the engine's face_luma;
 * the network sees it as the top of a 640 x 640 image, zero below). The output is CVV_FACE_HEADS int16 values: for
 * each stride s of 8, 16, 32, at element offset CVV_FACE_HEAD<s>, a [g][g][8] array with g = 640 / s = 80, 40, 20:
 * cell (row r, column c) row-major, 8 channels per cell. Channels 0..5 are the quantized cls logit, obj logit and
 * box regressions dx, dy, log w, log h; channels 6 and 7 are 0. The value of channel ch at stride index k (0, 1, 2
 * for strides 8, 16, 32) is (float)q * cvv_face_scales()[6 * k + ch], in float32. npu/yunet_ref.py decodes it. */
#define CVV_FACE_IN_BYTES (640 * 360)
#define CVV_FACE_HEAD8 0
#define CVV_FACE_HEAD16 (80 * 80 * 8)
#define CVV_FACE_HEAD32 (CVV_FACE_HEAD16 + 40 * 40 * 8)
#define CVV_FACE_HEADS (CVV_FACE_HEAD32 + 20 * 20 * 8) /* 67,200 int16 = 134,400 bytes */

/* YuNet on one frame (one dispatch): luma640x360 (CVV_FACE_IN_BYTES) to the raw int16 heads (n must be
 * CVV_FACE_HEADS), bit-exact with npu/oracle.py's integer YuNet. */
int cvv_face(void *h, const uint8_t *luma640x360, int16_t *heads, size_t n) CVV_NOEXCEPT;

/* The 18 float32 head scales of this build, [stride index][channel 0..5]; static, valid for the life of the
 * process (the library is never unloaded). */
const float *cvv_face_scales(void) CVV_NOEXCEPT;

/* The bytes of svdlut_heads.bin this handle read and hashed at open, exactly what the integrity check covered (the
 * SVDLUT heads the CPU side parses; the file is not to be read again). Sets *len to their count (> 0). The buffer
 * is valid until cvv_npu_close(h), also after an error; the call allocates nothing. */
const uint8_t *cvv_npu_heads(void *h, size_t *len) CVV_NOEXCEPT;

/* The message of the handle's last error ("" if none). Valid until the next call on the handle. */
const char *cvv_npu_error(void *h) CVV_NOEXCEPT;

/* Releases the handle (NULL is a no-op). A handle whose run never stopped is leaked instead. */
void cvv_npu_close(void *h) CVV_NOEXCEPT;

/* Person segmentation (Longpipe medium, 512 x 320, npu/lp_design.py): a handle of its own, with its own hardware
 * context on its own xclbin (<dir>/seg: longpipe.xclbin, seg_<x>.insts, longpipe.weights, hashed into the library
 * like the resident artifacts), so a process that never opens it costs the NPU nothing. Open it while background
 * blur is on and close it when blur goes off. Its dispatches take turns with the resident design's: the first
 * resident dispatch after a segmentation frame reloads the resident design (about 2 ms more). Errors follow the
 * resident handle's rules (return < 0, poisoned handle, cvv_seg_error, bounded waits, leaked if a run never stops;
 * CVV_NPU_FAULT applies too). A library built without the segmentation design exports the same functions and
 * cvv_seg_open fails with a message saying so. */
#define CVV_SEG_W 512
#define CVV_SEG_H 320
#define CVV_SEG_IN_ROW (CVV_SEG_W * 4)            /* bytes of an input row: RGBX */
#define CVV_SEG_ALPHA_BYTES (CVV_SEG_W * CVV_SEG_H) /* 163,840 */

/* Opens the segmentation artifacts of dir (the same directory as cvv_npu_open's). Returns a handle, or NULL with a
 * message in err (if err_len > 0). */
void *cvv_seg_open(const char *dir, char *err, size_t err_len) CVV_NOEXCEPT;

/* The alpha of one frame (one call = every dispatch of the network, in order). rgbx: CVV_SEG_H rows of CVV_SEG_W
 * pixels R, G, B, X (u8; X is ignored), row r at rgbx + r * pitch, pitch >= CVV_SEG_IN_ROW: the pre-chain output
 * area-downscaled to 512 x 320 (OpenCV INTER_AREA semantics), values [0, 1] * 255 rounded, no mean/std. alpha:
 * CVV_SEG_ALPHA_BYTES u8, [CVV_SEG_H][CVV_SEG_W] row-major, sigmoid output * 255, bit-exact with npu/longpipe.py's
 * integer oracle. */
int cvv_seg(void *h, const uint8_t *rgbx, size_t pitch, uint8_t *alpha) CVV_NOEXCEPT;

/* The message of the segmentation handle's last error ("" if none). Valid until the next call on the handle. */
const char *cvv_seg_error(void *h) CVV_NOEXCEPT;

/* Releases the segmentation handle and its hardware context (NULL is a no-op); a leaked one is kept. */
void cvv_seg_close(void *h) CVV_NOEXCEPT;

/* Hand models use their own optional, hash-checked hardware context. Inputs are tightly packed RGB u8 HWC.
 * The palm output is anchor-major, 2016 boxes of 18 int16 values and 2016 int16 logits. Multiply by scales[0]
 * and scales[1], respectively, to obtain the detector's fp32 units. Landmark outputs are the four model outputs
 * in crop coordinates; presence and handedness already have sigmoid applied. No call allocates after open. */
#define CVV_HANDS_PALM_BYTES (192 * 192 * 3)
#define CVV_HANDS_LANDMARK_BYTES (224 * 224 * 3)
#define CVV_HANDS_PALM_ANCHORS 2016
#define CVV_HANDS_PALM_BOX_VALUES (CVV_HANDS_PALM_ANCHORS * 18)
#define CVV_HANDS_POINTS 63
void *cvv_hands_open(const char *dir, char *err, size_t err_len) CVV_NOEXCEPT;
int cvv_hands_palm(void *h, const uint8_t *rgb192, int16_t boxes[CVV_HANDS_PALM_BOX_VALUES],
                   int16_t logits[CVV_HANDS_PALM_ANCHORS]) CVV_NOEXCEPT;
int cvv_hands_landmark(void *h, const uint8_t *rgb224, float points[CVV_HANDS_POINTS], float *presence,
                       float *handedness, float world[CVV_HANDS_POINTS]) CVV_NOEXCEPT;
const float *cvv_hands_scales(void) CVV_NOEXCEPT;
const char *cvv_hands_error(void *h) CVV_NOEXCEPT;
void cvv_hands_close(void *h) CVV_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif /* CV_VIDEO_NPU_H */
