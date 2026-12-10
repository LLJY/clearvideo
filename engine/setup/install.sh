#!/usr/bin/env bash
# Installs ClearVideo for the current user: checks the prerequisites, builds the pacman package from this checkout,
# installs it (sudo, once), writes a default config if there is none, enables the systemd user service and starts
# the tray (its XDG autostart entry comes with the package, as ClearVoice's).
# Usage: engine/setup/install.sh        (as your user; idempotent, run it again after pulling changes)
# Prerequisites it checks, naming the fix:
#   - the NPU install ~/.local/lib/clearvideo/npu (./build-npu.sh)
#   - the loopback device "ClearVideo" (sudo engine/setup/loopback/install.sh, once)
set -euo pipefail

die() { echo "error: $*" >&2; exit 1; }
step() { echo "==> $*"; }

[[ $EUID -ne 0 ]] || die "run as your user, not with sudo: it asks for sudo only to install the package"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/clearvideo/pkg"
CONFIG="${XDG_CONFIG_HOME:-$HOME/.config}/clearvideo/config.toml"
BIN=/usr/bin/clearvideo
UNIT=clearvideo.service
TRAY_BIN=/usr/bin/clearvideo-tray
TRAY_AUTOSTART=/etc/xdg/autostart/clearvideo-tray.desktop
# The tray's command line once the shebang has run (the --unit test copies start as `python3 tray/...`: not matched).
TRAY_RE='^/usr/bin/python3 /usr/bin/clearvideo-tray( |$)'
# A tray that is told to quit finishes the action it is running first (up to 15 s), so waiting for the old one to exit
# takes up to this many seconds; then it is killed.
TRAY_EXIT_WAIT=20
# A new tray counts as started if it is still running this many seconds after its launch (a copy that finds the
# flock held exits at once).
TRAY_START_WAIT=2

step "Checking prerequisites"
missing=0
# The engine opens only ~/.local/lib/clearvideo/npu (cv-npu's install_dir()); the package ships no NPU artifacts.
if [[ ! -f $HOME/.local/lib/clearvideo/npu/libcv_video_npu.so ]]; then
    echo "  missing: the NPU install (~/.local/lib/clearvideo/npu). Fix: run $ROOT/build-npu.sh" >&2
    missing=1
fi
loopback=""
for f in /sys/class/video4linux/video*/name; do
    [[ -f $f && "$(cat "$f")" == ClearVideo ]] && loopback="/dev/$(basename "$(dirname "$f")")"
done
if [[ -z $loopback ]]; then
    echo "  missing: the v4l2loopback device \"ClearVideo\". Fix: sudo $ROOT/engine/setup/loopback/install.sh" >&2
    missing=1
fi
((missing == 0)) || die "fix the missing prerequisites above, then run $0 again"
echo "  NPU install: OK; loopback: $loopback \"ClearVideo\""
if [[ ! -f /etc/udev/rules.d/70-clearvideo.rules ]]; then
    echo "  note: the loopback setup predates its clearvideo group rule, so at login the engine can lose the race" \
        "with WirePlumber and \"ClearVideo\" is missing from PipeWire's cameras. Fix: sudo $ROOT/engine/setup/loopback/install.sh"
fi

step "Building the package (makepkg, in $CACHE)"
mkdir -p "$CACHE"
pkg_env=(BUILDDIR="$CACHE/build" PKGDEST="$CACHE" SRCDEST="$CACHE/src" LOGDEST="$CACHE")
cd "$ROOT/engine/setup/arch"
# --syncdeps installs missing build or runtime dependencies with sudo pacman (nothing if all are present).
env "${pkg_env[@]}" makepkg -f --syncdeps
pkg="$(env "${pkg_env[@]}" makepkg --packagelist)"
[[ -f $pkg ]] || die "makepkg finished but $pkg does not exist"
cd "$ROOT"

# Installed already with the same version, binary, unit, tray and capability: nothing to do. pacman's --needed would
# also skip a rebuilt binary of an unchanged version, so the contents are compared instead.
up_to_date() {
    local ver
    ver="$(bsdtar -xOf "$pkg" .PKGINFO | sed -n 's/^pkgver = //p')"
    [[ "$(pacman -Q clearvideo 2>/dev/null)" == "clearvideo $ver" ]] \
        && bsdtar -xOf "$pkg" usr/bin/clearvideo | cmp -s - "$BIN" \
        && bsdtar -xOf "$pkg" "usr/lib/systemd/user/$UNIT" | cmp -s - "/usr/lib/systemd/user/$UNIT" \
        && bsdtar -xOf "$pkg" "${TRAY_BIN#/}" | cmp -s - "$TRAY_BIN" \
        && bsdtar -xOf "$pkg" usr/lib/clearvideo/cvbg.py | cmp -s - /usr/lib/clearvideo/cvbg.py \
        && bsdtar -xOf "$pkg" "${TRAY_AUTOSTART#/}" | cmp -s - "$TRAY_AUTOSTART" \
        && getcap "$BIN" | grep -q cap_sys_nice
}
installed=0
if up_to_date; then
    step "Package already installed and up to date: $pkg"
else
    step "Installing $pkg (sudo pacman -U)"
    sudo pacman -U "$pkg"
    installed=1
fi

if [[ -e $CONFIG ]]; then
    step "Keeping the existing config $CONFIG"
else
    step "Writing the default config $CONFIG"
    mkdir -p "$(dirname "$CONFIG")"
    cat > "$CONFIG" <<'EOF'
# ClearVideo engine config. Every key is optional; the commented values are the defaults.

# V4L2 device of the physical camera.
#camera = "/dev/video0"

# Card label of the v4l2loopback device the result is published on.
#loopback_label = "ClearVideo"

# Run the enhancement chain (needs the NPU install from ./build-npu.sh). false is a bypass: decode, convert to
# YUYV, publish.
#enhance = true

# Steer the camera's auto exposure to the detected face (UVC ROI). Needs enhance; ignored in bypass.
#face_roi = true
EOF
    sync
fi

step "Enabling the user service"
systemctl --user daemon-reload
# A running engine keeps the old binary mapped: restart it onto the new package.
if ((installed)) && systemctl --user is-active --quiet "$UNIT"; then
    systemctl --user restart "$UNIT"
fi
systemctl --user enable --now "$UNIT"

step "Enabling and starting the tray"
# Enabled = the package's XDG autostart entry, so every graphical login starts it.
[[ -f $TRAY_AUTOSTART ]] || die "the package did not install $TRAY_AUTOSTART"
user_entry="${XDG_CONFIG_HOME:-$HOME/.config}/autostart/clearvideo-tray.desktop"
if [[ -f $user_entry ]] && grep -qiE '^(Hidden=true|X-GNOME-Autostart-enabled=false)' "$user_entry"; then
    echo "  warning: $user_entry turns the tray's autostart off; delete it to enable it" >&2
fi
tray_pids() {
    pgrep -u "$UID" -f "$TRAY_RE" || true
}
# Of the running trays, those whose pid is in "$@" (live_trays) or is not (new_trays).
live_trays() {
    local p
    for p in $(tray_pids); do
        [[ " $* " == *" $p "* ]] && echo "$p"
    done
    return 0
}
new_trays() {
    local p
    for p in $(tray_pids); do
        [[ " $* " == *" $p "* ]] || echo "$p"
    done
    return 0
}
# SIGTERM the running trays and wait until those very processes have exited: the tray's lock goes only with it, and a
# new one started earlier would find the lock held and exit. Whatever is still there after TRAY_EXIT_WAIT gets
# SIGKILL. The pids it stopped are left in old_trays.
stop_trays() {
    local i stuck=()
    mapfile -t old_trays < <(tray_pids)
    ((${#old_trays[@]})) || return 0
    kill "${old_trays[@]}" 2>/dev/null || true
    for ((i = 0; i < TRAY_EXIT_WAIT * 10; i++)); do
        [[ -z "$(live_trays "${old_trays[@]}")" ]] && return 0
        sleep 0.1
    done
    mapfile -t stuck < <(live_trays "${old_trays[@]}")
    echo "  warning: the old tray (pid ${stuck[*]}) did not exit within $TRAY_EXIT_WAIT s: killing it" >&2
    kill -KILL "${stuck[@]}" 2>/dev/null || true
    for ((i = 0; i < 20; i++)); do
        [[ -z "$(live_trays "${old_trays[@]}")" ]] && return 0
        sleep 0.1
    done
    echo "  warning: the old tray (pid ${stuck[*]}) is still there after SIGKILL" >&2
}
# restart_tray 1: stop the running trays first (onto new code); restart_tray 0: leave a running tray alone.
# Then launches one and checks that a tray that is not one of the stopped ones is running after TRAY_START_WAIT.
restart_tray() {
    local stop_old=$1 started=()
    old_trays=()
    if ((stop_old)); then
        stop_trays
    fi
    # Detached from this terminal. A second copy exits at once (one tray per unit, flock).
    setsid -f "$TRAY_BIN" </dev/null >/dev/null 2>&1
    sleep "$TRAY_START_WAIT"
    mapfile -t started < <(new_trays "${old_trays[@]}")
    if ((${#started[@]})); then
        echo "  tray running (pid ${started[0]}); autostart: $TRAY_AUTOSTART"
    else
        echo "  no new tray is running $TRAY_START_WAIT s after its start (old pid: ${old_trays[*]:-none}): run $TRAY_BIN in a terminal to see why" >&2
    fi
}
if [[ -z ${DISPLAY:-}${WAYLAND_DISPLAY:-} ]]; then
    echo "  no graphical session in this shell: the tray starts at your next login"
else
    # The tray keeps no state: after an upgrade, restart it onto the new code.
    restart_tray "$installed"
fi

step "getcap $BIN"
caps="$(getcap "$BIN")"
echo "  ${caps:-(no capabilities)}"

step "First service log lines"
since="$(systemctl --user show -p ExecMainStartTimestamp --value "$UNIT")"
log() { journalctl --user -u "$UNIT" --since "$since" --no-pager "$@" 2>/dev/null || true; }
# The engine logs whether its GPU queue is HIGH or default once the GPU and the pipeline are up.
for _ in $(seq 20); do
    log -o cat | grep -qi priority && break
    sleep 0.5
done
log | head -n 20
pid="$(systemctl --user show -p MainPID --value "$UNIT")"
if [[ $pid != 0 ]]; then
    echo "  service process $pid: $(grep NoNewPrivs "/proc/$pid/status" | tr -s '\t' ' ')"
else
    echo "  the service is not running: systemctl --user status $UNIT" >&2
fi
