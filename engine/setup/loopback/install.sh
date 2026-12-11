#!/usr/bin/env bash
# One-time root setup of the ClearVideo camera: v4l2loopback device /dev/video42 labelled
# "ClearVideo", exclusive_caps=1 (apps see it as a plain capture device), loaded at boot, and group-owned by the system
# group `clearvideo`, which the user who runs this with sudo joins (the engine attaches to it at login, before the login
# seat's ACL reaches it).
# Usage: sudo clearvideo-setup-camera    (the package's copy; in a checkout: sudo engine/setup/loopback/install.sh)
# Idempotent: run it again after an update that changes it.
# Never touches an existing v4l2loopback setup (e.g. OBS's virtual camera): it reports it and stops.
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }
owner="${SUDO_USER:-}"
[[ -n $owner && $owner != root ]] || { echo "run with sudo from the account that runs ClearVideo" >&2; exit 1; }

conf=/etc/modprobe.d/clearvideo.conf
load=/etc/modules-load.d/clearvideo.conf
rules=/etc/udev/rules.d/70-clearvideo.rules
group=clearvideo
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
modinfo v4l2loopback &> /dev/null || {
    echo "this kernel has no v4l2loopback module: install v4l2loopback-dkms and your kernel's headers" \
        "(e.g. sudo pacman -S v4l2loopback-dkms linux-headers), then run this again" >&2
    exit 1
}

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

# PipeWire reads whether a V4L2 device is a camera once, when it first finds it accessible, and with exclusive_caps=1
# the loopback is one only while a producer is attached. So the engine must be attached before WirePlumber looks
# (the unit orders itself before wireplumber.service), and it can be only if it may open the device as soon as the
# user manager starts it: the seat's ACL comes a few seconds later. A system group owns the device (udev deprecates
# owning a node to a regular account); the seat's ACL still gives the logged-in user's apps access as before.
getent group "$group" > /dev/null || groupadd --system "$group"
joined=0
if ! id -nG "$owner" | tr ' ' '\n' | grep -qx "$group"; then
    usermod -aG "$group" "$owner"
    joined=1
fi
cat > "$rules" <<EOF
# Written by ClearVideo's camera setup (clearvideo-setup-camera): the engine attaches to its virtual camera at login,
# before the login seat's ACL reaches the device, so that WirePlumber sees a camera when it first looks.
SUBSYSTEM=="video4linux", KERNEL=="video42", ATTR{name}=="ClearVideo", GROUP="$group", MODE="0660"
EOF
udevadm control --reload
udevadm trigger --action=change --sysname-match=video42 --settle
[[ "$(stat -c %G /dev/video42)" == "$group" ]] || { echo "$rules did not apply: /dev/video42 is not group $group" >&2; exit 1; }
echo "OK: /dev/video42 \"ClearVideo\", group $group (loads at boot via $load; group via $rules)"
((joined == 0)) || echo "Added $owner to group $group: it takes effect from your next login (or reboot)."
