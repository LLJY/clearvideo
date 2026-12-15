#!/usr/bin/env bash
# Build and install ClearVideo's OpenVINO backend, for machines without the AMD XDNA2 NPU / IRON toolchain
# (build-npu.sh runs this automatically when that toolchain is missing).
#
# It publishes the same versioned install layout as build-npu.sh, so cv-npu opens it unchanged:
#   libcv_video_npu.so (dlopened shim, OpenVINO C API) + lib/ (OpenVINO runtime and plugins)
#   svdlut_heads.bin, resnet18_svdlut.onnx, yunet.onnx
#   seg/longpipe.xclbin, seg/longpipe.weights (presence markers), seg/rvm.onnx, seg/rvm_static.onnx
#   hands/hands.xclbin, hands/hands.weights, hands/hands-heads.bin (presence markers),
#   hands/palm.onnx, hands/handpose.onnx
#
# Intel NPU. When the Level Zero loader, the Intel NPU driver and the OpenVINO NPU compiler are found (nixpkgs
# level-zero, intel-npu-driver and openvino-intel-npu-compiler on NixOS; $CLEARVIDEO_NPU_LIBS overrides the search),
# they are copied into lib/ and the shim runs the models on the NPU. seg/rvm_static.onnx is the fixed-shape RVM
# model the NPU compiler needs; the shim falls back to the CPU for any model the NPU cannot compile.
#
#   ./build-npu-cpu.sh              build, publish ~/.local/lib/clearvideo/npu-<id>/ and switch the symlink
#   ./build-npu-cpu.sh --stage      publish the version directory only; prints its name
#   ./build-npu-cpu.sh --activate NAME  switch the symlink to a published, complete version
#   ./build-npu-cpu.sh --gc         delete old version directories not in use
#
# The Python build environment (uv + onnx/torch/openvino) lives in ~/.cache/clearvideo/cpu-venv; models and weights
# are cached in ~/.cache/clearvideo/{models,weights} and checksum-verified.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/clearvideo"
INSTALL_DIR="${CLEARVIDEO_NPU_DIR:-$HOME/.local/lib/clearvideo/npu}"
PARENT="$(dirname "$INSTALL_DIR")"
VENV="${CLEARVIDEO_CPU_VENV:-$CACHE/cpu-venv}"
WORK="$CACHE/npu-build"
MODELS="$CACHE/models"
HANDS_MODELS="$MODELS/hands"
WEIGHTS="$CACHE/weights/svdlut"

usage() { sed -n '17,20s/^# \{0,3\}//p' "$0" >&2; exit 2; }

LOCK="$PARENT/.$(basename "$INSTALL_DIR").lock"
lock_install() {
    mkdir -p "$PARENT"
    exec {lock_fd}>>"$LOCK"
    flock -x "$lock_fd"
}

content_id() {
    (cd "$1" && find . -type f ! -path ./.complete ! -path ./.lease -print0 | sort -z | xargs -0 sha256sum \
        | sha256sum | cut -c1-16)
}

complete() {
    [[ -d "$1" && -f "$1/.lease" && -f "$1/.complete" && "$(cat "$1/.complete")" == "$(basename "$1")" ]] \
        && [[ "$INSTALL_DIR-$(content_id "$1")" == "$1" ]]
}

activate() {
    [[ -e "$INSTALL_DIR" && ! -L "$INSTALL_DIR" ]] && { echo "$INSTALL_DIR is not a symlink; move it away" >&2; exit 1; }
    ln -sfn "$(basename "$1")" "$INSTALL_DIR.link"
    mv -T "$INSTALL_DIR.link" "$INSTALL_DIR"
    sync
    echo "Installed ClearVideo OpenVINO backend: $INSTALL_DIR -> $(basename "$1")"
}

gc() {
    local current old real lease
    current="$(realpath -e "$INSTALL_DIR" 2>/dev/null || true)"
    for old in "$INSTALL_DIR"-*; do
        [[ -e "$old" || -L "$old" ]] || continue
        real="$(realpath -e "$old" 2>/dev/null || true)"
        [[ -n "$real" && "$real" != "$current" ]] || continue
        if [[ ! -f "$old/.lease" ]]; then
            echo "keep $old (no .lease)"
        else
            exec {lease}<"$old/.lease"
            if ! flock -xn "$lease"; then
                echo "keep $old (leased by a running engine or test)"
            else
                rm -rf -- "$old"
                echo "removed $old"
            fi
            exec {lease}<&-
        fi
    done
}

MODE=install
case "${1:-}" in
    "") ;;
    --stage) MODE=stage ;;
    --activate)
        [[ $# -eq 2 ]] || usage
        target="$PARENT/$(basename "$2")"
        lock_install
        complete "$target" || { echo "$target is not a complete version directory" >&2; exit 1; }
        activate "$target"
        exit 0 ;;
    --gc) [[ $# -eq 1 ]] || usage; lock_install; gc; exit 0 ;;
    *) usage ;;
esac
[[ $# -le 1 ]] || usage

for cmd in g++ curl sha256sum uv; do
    command -v "$cmd" &>/dev/null || { echo "Missing build command: $cmd" >&2; exit 1; }
done
# The pip wheels need the C++ runtime; on NixOS it is not in the default search path.
LIBSTD="$(dirname "$(g++ -print-file-name=libstdc++.so.6)")"
export LD_LIBRARY_PATH="$LIBSTD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

mkdir -p "$CACHE" "$MODELS" "$HANDS_MODELS" "$WEIGHTS" "$WORK"

# --- Python environment: OpenVINO runtime and the ONNX/PyTorch export tools ---------------------------------------
if ! "$VENV/bin/python" -c 'import openvino, numpy, torch, torchvision, onnx, onnxscript, onnxsim' 2>/dev/null; then
    [[ -x "$VENV/bin/python" ]] || uv venv --python 3 "$VENV" >/dev/null
    uv pip install --python "$VENV/bin/python" openvino numpy onnx onnxscript onnxsim >/dev/null
    uv pip install --python "$VENV/bin/python" torch torchvision --index-url https://download.pytorch.org/whl/cpu >/dev/null
fi
PY="$VENV/bin/python"
OV="$("$PY" -c 'import openvino, pathlib; print(pathlib.Path(openvino.__file__).parent)')" || {
    echo "OpenVINO is not importable in $VENV" >&2
    exit 1
}
LIBS="$OV/libs"
INC="$OV/include"
[[ -d "$LIBS" && -d "$INC" ]] || { echo "OpenVINO runtime not found in $VENV" >&2; exit 1; }
OVLIB="$(cd "$LIBS" && ls libopenvino_c.so.* | head -n 1)"

fetch() {  # dest url sha256
    local dest="$1" url="$2" sha="$3"
    if [[ ! -s "$dest" ]] || ! echo "$sha  $dest" | sha256sum -c --quiet 2>/dev/null; then
        mkdir -p "$(dirname "$dest")"
        curl -fsSL -o "$dest.part" "$url" || { rm -f "$dest.part"; echo "download failed: $url" >&2; exit 1; }
        echo "$sha  $dest.part" | sha256sum -c --quiet || { rm -f "$dest.part"; echo "$sha $dest: checksum mismatch" >&2; exit 1; }
        mv "$dest.part" "$dest"
    fi
}

fetch "$MODELS/yunet.onnx" \
    https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx \
    8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
fetch "$MODELS/rvm_mobilenetv3_fp32.onnx" \
    https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx \
    88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828
HANDS=https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models
fetch "$HANDS_MODELS/palm_detection_mediapipe_2023feb.onnx" \
    "$HANDS/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx" \
    78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c
fetch "$HANDS_MODELS/handpose_estimation_mediapipe_2023feb.onnx" \
    "$HANDS/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx" \
    db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c
fetch "$WEIGHTS/ppr10K_c.pth" \
    https://github.com/WontaeaeKim/SVDLUT/raw/4759030/pretrained/ppr10K_c.pth \
    c539b0a633479b178e829a95014d4b453c42d13ddb940fad3b49ad6e5e7f2d75

RESNET="$MODELS/resnet18_svdlut.onnx"
if [[ ! -s "$RESNET" || "$WEIGHTS/ppr10K_c.pth" -nt "$RESNET" ]]; then
    "$PY" "$SCRIPT_DIR/npu/export_resnet_onnx.py" --out "$RESNET" --ckpt "$WEIGHTS/ppr10K_c.pth"
fi

mkdir -p "$PARENT"
STAGE="$(mktemp -d "$PARENT/.$(basename "$INSTALL_DIR")-stage.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

# --- 1. SVDLUT heads -----------------------------------------------------------------------------------------------
(cd "$SCRIPT_DIR" && "$PY" npu/export_heads.py --out "$STAGE" --ckpt "$WEIGHTS/ppr10K_c.pth")

# --- 2. models and layout files ------------------------------------------------------------------------------------
cp "$RESNET" "$STAGE/resnet18_svdlut.onnx"
cp "$MODELS/yunet.onnx" "$STAGE/yunet.onnx"
mkdir -p "$STAGE/seg" "$STAGE/hands"
printf 'cpu backend marker\n' > "$STAGE/seg/longpipe.xclbin"
printf 'cpu backend marker\n' > "$STAGE/seg/longpipe.weights"
cp "$MODELS/rvm_mobilenetv3_fp32.onnx" "$STAGE/seg/rvm.onnx"
# The NPU compiler needs static shapes; the dynamic model keeps its shape math in an input tensor.
"$PY" "$SCRIPT_DIR/npu/export_rvm_static.py" --in "$MODELS/rvm_mobilenetv3_fp32.onnx" --out "$STAGE/seg/rvm_static.onnx"
printf 'cpu backend marker\n' > "$STAGE/hands/hands.xclbin"
printf 'cpu backend marker\n' > "$STAGE/hands/hands.weights"
printf 'cpu backend marker\n' > "$STAGE/hands/hands-heads.bin"
cp "$HANDS_MODELS/palm_detection_mediapipe_2023feb.onnx" "$STAGE/hands/palm.onnx"
cp "$HANDS_MODELS/handpose_estimation_mediapipe_2023feb.onnx" "$STAGE/hands/handpose.onnx"

# --- 3. OpenVINO runtime beside the shim ---------------------------------------------------------------------------
mkdir -p "$STAGE/lib"
cp -a "$LIBS"/. "$STAGE/lib/"

# --- 3b. Intel NPU runtime: Level Zero loader, NPU driver, NPU compiler ----------------------------------------------
# The OpenVINO NPU plugin loads these by name from its own directory (RPATH $ORIGIN), so copy them beside it. The shim
# names the driver by absolute path (ZE_ENABLE_ALT_DRIVERS), which the loader cannot find on its own on NixOS.
npu_lib_dirs() {
    if [[ -n "${CLEARVIDEO_NPU_LIBS:-}" ]]; then
        tr ':' '\n' <<<"$CLEARVIDEO_NPU_LIBS"
        return
    fi
    if command -v nix &>/dev/null; then
        nix build --no-link --print-out-paths \
            nixpkgs#level-zero nixpkgs#intel-npu-driver nixpkgs#openvino-intel-npu-compiler 2>/dev/null \
            | sed 's|$|/lib|'
        return
    fi
    printf '%s\n' /usr/lib /usr/lib64 /usr/local/lib
}
shopt -s nullglob
NPU_LIBS=()
while IFS= read -r dir; do
    [[ -d "$dir" ]] || continue
    # The versioned files and their .so.N symlinks must both be copied, or the loader finds a broken link.
    for f in "$dir"/libze_loader.so* "$dir"/libze_intel_npu.so* \
        "$dir"/libopenvino_intel_npu_compiler*.so "$dir"/libopenvino_intel_npu_vm_runtime.so*; do
        NPU_LIBS+=("$f")
    done
done < <(npu_lib_dirs)
shopt -u nullglob
if [[ ${#NPU_LIBS[@]} -gt 0 ]]; then
    for f in "${NPU_LIBS[@]}"; do cp -a "$f" "$STAGE/lib/"; done
    # Keep the compiler independent of the store it came from, when patchelf is available.
    PATCHELF="${PATCHELF:-$(command -v patchelf || true)}"
    if [[ -z "$PATCHELF" ]] && command -v nix &>/dev/null; then
        PATCHELF="$(nix build --no-link --print-out-paths nixpkgs#patchelf 2>/dev/null)/bin/patchelf"
    fi
    if [[ -x "$PATCHELF" ]]; then
        for f in "$STAGE"/lib/libopenvino_intel_npu_compiler*.so "$STAGE"/lib/libopenvino_intel_npu_vm_runtime.so; do
            [[ -e "$f" ]] || continue
            chmod u+w "$f"
            "$PATCHELF" --set-rpath "\$ORIGIN:$LIBSTD" "$f"
        done
    fi
    echo "Intel NPU runtime: ${#NPU_LIBS[@]} libraries copied into lib/"
else
    echo "Intel NPU runtime not found; the models run on the CPU (set CLEARVIDEO_NPU_LIBS to the directory)" >&2
fi
# shellcheck disable=SC2016  # $ORIGIN is the dynamic linker's, not the shell's
g++ -O2 -std=c++17 -shared -fPIC -fvisibility=hidden -Wall -Wextra \
    -I"$SCRIPT_DIR/npu/host" -isystem "$INC" \
    -Wl,-rpath,'$ORIGIN/lib' -Wl,-rpath,"$LIBSTD" -L"$STAGE/lib" \
    -o "$STAGE/libcv_video_npu.so" "$SCRIPT_DIR/npu/host_cpu/cv_video_npu_cpu.cpp" \
    -l:"$OVLIB"
cp "$SCRIPT_DIR/npu/host/cv_video_npu.h" "$STAGE/"
: > "$STAGE/.lease"

# --- 4. publish ----------------------------------------------------------------------------------------------------
VERSION_DIR="$INSTALL_DIR-$(content_id "$STAGE")"
lock_install
if complete "$VERSION_DIR"; then
    echo "Already published: $VERSION_DIR"
else
    if [[ -e "$VERSION_DIR" ]]; then
        [[ -f "$VERSION_DIR/.lease" ]] || { echo "$VERSION_DIR is incomplete or altered and has no .lease" >&2; exit 1; }
        exec {lease}<"$VERSION_DIR/.lease"
        flock -xn "$lease" || { echo "$VERSION_DIR is altered, but a process leases it: stop that, then rerun" >&2; exit 1; }
        aside="$(mktemp -u "$VERSION_DIR.broken.XXXXXX")"
        mv -T "$VERSION_DIR" "$aside"
        exec {lease}<&-
        echo "warning: $VERSION_DIR was incomplete or altered; moved it to $aside" >&2
    fi
    sync
    basename "$VERSION_DIR" > "$STAGE/.complete"
    chmod -R a+rX,go-w "$STAGE"
    sync
    mv -T "$STAGE" "$VERSION_DIR"
    sync
    echo "Published $VERSION_DIR"
fi
if [[ "$MODE" == install ]]; then
    activate "$VERSION_DIR"
else
    echo "Staged; install it with: $0 --activate $(basename "$VERSION_DIR")"
fi
