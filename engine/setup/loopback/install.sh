#!/usr/bin/env bash
# One-time root setup of the ClearVideo camera: v4l2loopback device /dev/video42 labelled
# "ClearVideo", exclusive_caps=1 (apps see it as a plain capture device), loaded at boot.
# Usage: sudo engine/setup/loopback/install.sh
# Never touches an existing v4l2loopback setup (e.g. OBS's virtual camera): it reports it and stops.
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }

conf=/etc/modprobe.d/clearvideo.conf
load=/etc/modules-load.d/clearvideo.conf
opts='options v4l2loopback devices=1 video_nr=42 card_label="ClearVideo" exclusive_caps=1 max_buffers=2'
name_file=/sys/class/video4linux/video42/name

others=()
for f in /etc/modprobe.d/*.conf /etc/modules-load.d/*.conf /usr/lib/modprobe.d/*.conf /usr/lib/modules-load.d/*.conf; do
    [[ -f $f && $f != "$conf" && $f != "$load" ]] && grep -q v4l2loopback "$f" && others+=("$f")
done
if ((${#others[@]})); then
    echo "Existing v4l2loopback configuration found; nothing changed:" >&2
    for f in "${others[@]}"; do echo "== $f" >&2; cat "$f" >&2; done
    exit 1
fi

printf '%s\n' "$opts" > "$conf"
echo v4l2loopback > "$load"

if [[ -d /sys/module/v4l2loopback && "$(cat "$name_file" 2>/dev/null)" != ClearVideo ]]; then
    # Loaded with other options (e.g. by OBS on demand): reload with ours.
    modprobe -r v4l2loopback || {
        echo "v4l2loopback is loaded and in use; close the app using it (or reboot) and run again" >&2
        exit 1
    }
fi
modprobe v4l2loopback

[[ "$(cat "$name_file" 2>/dev/null)" == ClearVideo ]] || { echo "loaded, but /dev/video42 is not ClearVideo" >&2; exit 1; }
echo "OK: /dev/video42 \"ClearVideo\" (loads at boot via $load)"
