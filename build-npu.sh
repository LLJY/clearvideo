#!/usr/bin/env bash
# Build and install ClearVideo's NPU backend (AMD XDNA2 / Ryzen AI 300, aie2p), without root:
#   1. the resident IRON design (npu/design.py): clearvideo.xclbin, one instruction stream per entry
#      (backbone_a, backbone_b, yunet), backbone.weights, plus the shim's generated layout header;
#   2. svdlut_heads.bin (npu/export_heads.py, the SVDLUT heads the Rust side runs);
#   3. the segmentation design (npu/lp_design.py) in seg/: longpipe.xclbin (its own hardware context, opened only
#      while background blur is on), one instruction stream per dispatch (seg_a, ...), longpipe.weights;
#   4. the separate hand design (npu/hands_design.py) and weights in hands/;
#   5. libcv_video_npu.so (npu/host/cv_video_npu.cpp), RPATH $ORIGIN/lib, beside a copy of ClearVoice's private XRT,
#      with the SHA-256 of the artifacts compiled in (the shim refuses any other set; one hash for the resident
#      artifacts, checked by cvv_npu_open, one for seg/, checked by cvv_seg_open).
#
#   ./build-npu.sh                 build, publish ~/.local/lib/clearvideo/npu-<version>/ and switch the symlink
#                                  ~/.local/lib/clearvideo/npu to it (rename(2))
#   ./build-npu.sh --stage         build and publish the version directory only; prints its name
#   ./build-npu.sh --activate NAME switch the symlink to an already published, complete version directory
#   ./build-npu.sh --gc            delete version directories other than the symlink's target that no engine leases
#                                  and no process of this user maps
#
# $CLEARVIDEO_NPU_DIR moves the symlink (the version directories sit beside it). A version directory is built in a
# staging directory beside it, stamped complete (.complete, written last) and renamed into place, so it appears
# whole or not at all; it is named after everything it holds, so an unchanged rebuild maps onto the published one.
# Nothing deletes a version directory except --gc: a running engine keeps using the one it opened.
#
# Locks. Publishing, --activate and --gc hold the install lock <parent>/.<name>.lock (.npu.lock) exclusively, so they
# serialize. Whatever loads from a version (the engine: cv-npu Npu::open; the Python tests: npu/tests/install.py pin)
# holds that lock shared only while it resolves the path and takes the version's lease: a shared flock on
# <version>/.lease, kept for the process lifetime. --gc deletes a version only while it holds that lease exclusively
# (flock -xn), never the symlink's target (compared as canonical paths), never one a process of this user maps (an
# extra signal only: an engine's maps may be unreadable), and never one without .lease (built before leases, so a
# process may use it unseen). Publishing sets an existing incomplete or altered version aside (renames it) only while
# it holds its lease exclusively, the same way: a process pinned to it keeps its canonical path, which then names the
# republished directory, unleased.
#
# The toolchain is ClearVoice's (XRT 2.25 user-prefix shim, IRON 1.4.5): run ../clearvoice/build-npu.sh first.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CV_NPU="${CLEARVOICE_NPU_CACHE:-$HOME/.cache/clearvoice/npu}"
INSTALL_DIR="${CLEARVIDEO_NPU_DIR:-$HOME/.local/lib/clearvideo/npu}"
PARENT="$(dirname "$INSTALL_DIR")"
VENV_PY="${CLEARVIDEO_PYTHON:-$HOME/.cache/clearvideo/venv/bin/python}"
WORK="$HOME/.cache/clearvideo/npu-build"
XDNA_BUILD="$CV_NPU/xdna-driver/build-user"
XRT_CORE="$XDNA_BUILD/xrt/src/runtime_src/core"
XRT_INCLUDE="$CV_NPU/xdna-driver/xrt/src/runtime_src/core/include"

usage() { sed -n '9,14s/^# \{0,3\}//p' "$0" >&2; exit 2; }

LOCK="$PARENT/.$(basename "$INSTALL_DIR").lock"
# Takes the install lock exclusively, for the rest of the script.
lock_install() {
    mkdir -p "$PARENT"
    exec {lock_fd}>>"$LOCK"
    flock -x "$lock_fd"
}

# The content id of a version directory: the files it holds (but the stamp and the lease), names and bytes.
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
    echo "Installed ClearVideo NPU backend: $INSTALL_DIR -> $(basename "$1")"
}

# Under the install lock: no activation, publish or engine pin runs meanwhile.
gc() {
    local current mapped old real lease
    current="$(realpath -e "$INSTALL_DIR" 2>/dev/null || true)"
    # Every file a process of this user maps, an extra in-use signal only: processes that are not dumpable (the
    # engine, with CAP_SYS_NICE) have unreadable maps, and their lease covers them. Processes that exit meanwhile
    # make cat fail, hence the || true under pipefail.
    mapped="$({ cat /proc/[0-9]*/maps 2>/dev/null || true; } | awk '$6 ~ /^\// { print $6 }' | sort -u)"
    for old in "$INSTALL_DIR"-*; do
        [[ -d "$old" && ! -L "$old" ]] || continue
        real="$(realpath -e "$old")"
        if [[ "$real" == "$current" ]]; then
            echo "keep $old (current)"
        elif [[ ! -f "$old/.lease" ]]; then
            echo "keep $old (no .lease: built before leases, so an engine may use it unseen; delete it by hand)"
        else
            exec {lease}<"$old/.lease"
            if ! flock -xn "$lease"; then
                echo "keep $old (leased by a running engine or test)"
            elif grep -qF "$real/" <<<"$mapped"; then
                echo "keep $old (mapped by a running process)"
            else
                rm -rf -- "$old"   # the exclusive lease held through the removal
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

missing=()
[[ -f "$CV_NPU/iron_env.sh" && -x "$CV_NPU/ironenv/bin/python" ]] || missing+=("IRON ($CV_NPU/ironenv, iron_env.sh)")
for lib in "$XRT_CORE"/common/libxrt_coreutil.so.2 "$XRT_CORE"/pcie/linux/libxrt_core.so.2 \
           "$XDNA_BUILD"/src/shim/libxrt_driver_xdna.so.2; do
    [[ -e "$lib" ]] || missing+=("$lib")
done
if (( ${#missing[@]} )); then
    printf 'ClearVoice NPU toolchain missing:\n' >&2
    printf '  %s\n' "${missing[@]}" >&2
    printf 'Build it with ../clearvoice/build-npu.sh, then rerun this script.\n' >&2
    exit 1
fi
[[ -x "$VENV_PY" ]] || { echo "Missing the ClearVideo venv ($VENV_PY: torch, numpy) for npu/export_heads.py" >&2; exit 1; }
for cmd in g++ sha256sum curl tar; do
    command -v "$cmd" &>/dev/null || { echo "Missing build command: $cmd" >&2; exit 1; }
done

# The integer calibration (`npu/oracle.py calibrate`, `npu/longpipe.py calibrate`, written to $WORK/<net>_q.npz) needs
# recorded takes. Without a local one, use the published calibration: the same files this project's NPU builds use,
# with NOTICE.txt and the licence texts of the three source models.
CALIB_URL=https://github.com/LLJY/clearvideo/releases/download/v1.0.0/clearvideo-npu-calibration.tar.gz
CALIB_SHA256=4d7f5a49db65884778b1d3fa9b1f9c614c0b549f14ecbcb9a10169dd8ff3e15a
calib_missing=()
for f in resnet18_q.npz yunet640x640_q.npz longpipe_q.npz; do [[ -f "$WORK/$f" ]] || calib_missing+=("$f"); done
if (( ${#calib_missing[@]} )); then
    echo "Fetching the published NPU calibration ($CALIB_URL) for ${calib_missing[*]}"
    mkdir -p "$WORK"
    calib_tmp="$(mktemp "$WORK/calib.XXXXXX.tar.gz")"
    curl -fsSL -o "$calib_tmp" "$CALIB_URL"
    echo "$CALIB_SHA256  $calib_tmp" | sha256sum -c --quiet || { rm -f "$calib_tmp"; echo "calibration checksum mismatch" >&2; exit 1; }
    tar -xzf "$calib_tmp" -C "$WORK" "${calib_missing[@]}"
    rm -f "$calib_tmp"
fi
for f in hands_palm_q.npz hands_landmark_q.npz; do
    [[ -f "$WORK/$f" ]] || { echo "Missing $WORK/$f; run npu/hands.py calibrate on the local hand calibration set." >&2; exit 1; }
done
[[ -e /dev/accel/accel0 ]] || echo "warning: no NPU device node (/dev/accel/accel0); building anyway" >&2

mkdir -p "$WORK" "$PARENT"
# Staged on the install's filesystem, so publishing it is one rename.
STAGE="$(mktemp -d "$PARENT/.$(basename "$INSTALL_DIR")-stage.XXXXXX")"
GEN="$(mktemp -d "$WORK/gen.XXXXXX")"
trap 'rm -rf "$STAGE" "$GEN"' EXIT

# --- 1. design --------------------------------------------------------------------------------------------------
(
    # shellcheck disable=SC1091
    . "$CV_NPU/iron_env.sh"
    cd "$SCRIPT_DIR"
    python npu/design.py --export "$STAGE"
    python npu/lp_design.py --export "$STAGE/seg"
    python npu/hands_design.py --export "$STAGE/hands"
)
mv "$STAGE/cvv_layout.h" "$STAGE/seg/cvv_seg_layout.h" "$STAGE/hands/cvv_hands_layout.h" "$GEN/"

# --- 2. SVDLUT heads ----------------------------------------------------------------------------------------------
(cd "$SCRIPT_DIR" && "$VENV_PY" npu/export_heads.py --out "$STAGE")

# --- 3. artifact hashes and shim ----------------------------------------------------------------------------------
ARTIFACTS=(clearvideo.xclbin)
for f in "$STAGE"/*.insts; do ARTIFACTS+=("$(basename "$f")"); done
ARTIFACTS+=(backbone.weights svdlut_heads.bin)
BUILD_ID="$(cd "$STAGE" && cat "${ARTIFACTS[@]}" | sha256sum | cut -d' ' -f1)"
SEG_ARTIFACTS=(seg/longpipe.xclbin)
for f in "$STAGE"/seg/*.insts; do SEG_ARTIFACTS+=("seg/$(basename "$f")"); done
SEG_ARTIFACTS+=(seg/longpipe.weights)
SEG_BUILD_ID="$(cd "$STAGE" && cat "${SEG_ARTIFACTS[@]}" | sha256sum | cut -d' ' -f1)"
HANDS_ARTIFACTS=(hands/hands.xclbin)
for f in "$STAGE"/hands/*.insts; do HANDS_ARTIFACTS+=("hands/$(basename "$f")"); done
HANDS_ARTIFACTS+=(hands/hands.weights hands/hands-heads.bin hands/hands-layout.json)
HANDS_BUILD_ID="$(cd "$STAGE" && cat "${HANDS_ARTIFACTS[@]}" | sha256sum | cut -d' ' -f1)"
{
    echo "// Generated by build-npu.sh: the SHA-256 of these artifacts, concatenated in this order."
    echo "#pragma once"
    printf 'static const char *const ARTIFACTS[] = {'
    printf '"%s", ' "${ARTIFACTS[@]}"
    echo '};'
    echo "static const char BUILD_ID[] = \"$BUILD_ID\";"
    printf 'static const char *const SEG_ARTIFACTS[] = {'
    printf '"%s", ' "${SEG_ARTIFACTS[@]}"
    echo '};'
    echo "static const char SEG_BUILD_ID[] = \"$SEG_BUILD_ID\";"
    printf 'static const char *const HANDS_ARTIFACTS[] = {'
    printf '"%s", ' "${HANDS_ARTIFACTS[@]}"
    echo '};'
    echo "static const char HANDS_BUILD_ID[] = \"$HANDS_BUILD_ID\";"
} > "$GEN/cvv_build.h"

# XRT takes the parent of the loaded libxrt_coreutil's directory as its root and loads its core and driver plugin
# from <root>/lib, so the private XRT goes in lib/.
mkdir -p "$STAGE/lib"
cp -a "$XRT_CORE"/common/libxrt_coreutil.so* "$XRT_CORE"/pcie/linux/libxrt_core.so* \
    "$XDNA_BUILD"/src/shim/libxrt_driver_xdna.so* "$STAGE/lib/"
# shellcheck disable=SC2016  # $ORIGIN is the dynamic linker's, not the shell's
g++ -O2 -std=c++17 -shared -fPIC -fvisibility=hidden -Wall -Wextra \
    -I"$GEN" -I"$SCRIPT_DIR/npu/host" -isystem "$XRT_INCLUDE" \
    -Wl,--exclude-libs,ALL -Wl,-rpath,'$ORIGIN/lib' -L"$STAGE/lib" \
    -o "$STAGE/libcv_video_npu.so" "$SCRIPT_DIR/npu/host/cv_video_npu.cpp" -l:libxrt_coreutil.so.2
cp "$SCRIPT_DIR/npu/host/cv_video_npu.h" "$STAGE/"
# The version's lease (see Locks above); never written, and not part of the content id.
: > "$STAGE/.lease"

# --- 4. publish ---------------------------------------------------------------------------------------------------
VERSION_DIR="$INSTALL_DIR-$(content_id "$STAGE")"
lock_install
if complete "$VERSION_DIR"; then
    echo "Already published: $VERSION_DIR"
else
    if [[ -e "$VERSION_DIR" ]]; then   # incomplete or altered: set it aside, unless a process may use it (see Locks)
        [[ -f "$VERSION_DIR/.lease" ]] || { echo "$VERSION_DIR is incomplete or altered and has no .lease (built" \
            "before leases, so a process may use it unseen): move it away by hand once nothing uses it, then rerun" >&2
            exit 1; }
        exec {lease}<"$VERSION_DIR/.lease"
        flock -xn "$lease" || { echo "$VERSION_DIR is incomplete or altered, but a running engine or test leases" \
            "it: stop that, then rerun" >&2; exit 1; }
        aside="$(mktemp -u "$VERSION_DIR.broken.XXXXXX")"
        mv -T "$VERSION_DIR" "$aside"   # the exclusive lease held through the rename
        exec {lease}<&-
        echo "warning: $VERSION_DIR was incomplete or altered; moved it to $aside" >&2
    fi
    sync
    basename "$VERSION_DIR" > "$STAGE/.complete"
    chmod -R a+rX,go-w "$STAGE"
    sync
    mv -T "$STAGE" "$VERSION_DIR"
    sync
    echo "Published $VERSION_DIR (build $BUILD_ID)"
fi
if [[ "$MODE" == install ]]; then
    activate "$VERSION_DIR"
else
    echo "Staged; install it with: $0 --activate $(basename "$VERSION_DIR")"
fi
