# ClearVideo: AI webcam enhancer for Linux on the AMD Ryzen AI NPU

**Real-time webcam enhancement for Linux laptops: low-light face lighting, temporal noise reduction, JPEG artifact
removal and learned colour grading, published as a virtual camera that works in Google Meet, Zoom, Teams, Discord,
Firefox, Chrome and OBS.** ClearVideo runs its neural networks on the AMD XDNA2 NPU of Ryzen AI 300 processors and its
image processing on the Radeon iGPU with Vulkan, so a 1080p30 call uses about 6 % of one CPU core.

It is built for laptop webcams that look bad in normal rooms: dim, grainy faces, blown-out walls and windows, washed
out colour. Think of it as a Linux alternative to macOS Studio Light and the Mac camera's image processing, background
blur and replacement included.

- **Virtual camera "ClearVideo"** through v4l2loopback: pick it in any app like a normal webcam.
- **Low-light face lighting:** every face in the frame (up to four) is brightened on its own, while bright walls and
  windows are held back.
- **Temporal denoising:** motion-compensated, adapts to the measured camera noise, no ghosting on movement.
- **Learned tone and colour:** SVDLUT, a portrait-retouching model, predicts a colour transform every frame.
- **On the NPU:** ResNet-18 (tone) and YuNet (face detection), int8, and a person segmentation network for the
  background, sharing the NPU with other apps.
- **Background blur or replacement:** blur the room behind you, or put a picture of your choice there.
- **Tray app** with live controls for room brightness, face brightness, colour, warmth, sharpness, noise reduction
  and the background.
- **Private and local:** nothing leaves the machine. The camera (and its LED) is on only while an app uses ClearVideo.
- **0 % CPU when idle:** event-driven, no polling.

## How it works

```mermaid
flowchart LR
  cam[Webcam MJPEG 1080p30] --> dec[VA-API decode on VCN]
  dec --> pre[Vulkan: deblock, optical flow, temporal denoise, guided filter]
  pre -->|224x224 thumbnail| npu1[NPU: ResNet-18, int8]
  dec -->|640x360 gray, 15 Hz| npu2[NPU: YuNet face detection, int8]
  npu1 --> cpu[CPU: SVDLUT heads, smoothing]
  cpu -->|colour tables| post[Vulkan: SVDLUT apply, highlight anchor, face lift, saturation, shadow toe, sharpen]
  npu2 -->|face boxes| post
  npu2 -->|exposure region| cam
  pre --> post
  post --> out[v4l2loopback camera 'ClearVideo']
```

1. **Capture.** The camera streams MJPEG with its own sharpening off, its contrast lowered (headroom for highlights)
   and the frame rate locked at 30 fps. Its auto-exposure is pointed at the main face, the largest one in the frame
   (UVC region of interest).
2. **Decode** on the GPU's video engine (VA-API), straight into Vulkan memory with no copy.
3. **Clean (Vulkan).** Deblocking of the 8×8 JPEG grid, then a motion-compensated temporal filter: optical flow
   aligns the previous frame, and up to 85 % of it is blended in where it matches within the measured noise. Motion
   that can't be told from noise is ignored, so dark-room grain stays put instead of swirling.
   Moving areas fall back to spatial cleaning, so motion gets less denoising instead of ghosts. A guided filter
   cleans the blotchy 4:2:2 colour. Every threshold is a multiple of the camera noise, measured continuously per
   brightness band, so one setting covers a sunny room and a dark one.
4. **Tone (NPU + CPU + Vulkan).** [SVDLUT](https://github.com/WontaeaeKim/SVDLUT), trained on the PPR10K portrait
   retouching dataset (retoucher "c"), looks at a thumbnail on the NPU and predicts compact colour lookup tables,
   which the GPU applies to the full frame.
5. **Finish (Vulkan).** A darken-only highlight anchor keeps the brightest 5 % of the frame below a target, a face
   lift brightens only the detected faces (up to four, each up to 2×, following smoothed boxes, fading out in very
   dark scenes so heads don't glow), then saturation, a hue-preserving shadow toe for real blacks, and sharpening
   that skips anything at the measured noise level.
6. **Output** as YUYV to `/dev/video42`.

The models stay loaded while the service runs. When no app is reading the virtual camera, the physical camera is
closed, the NPU is runtime-suspended by its driver and the engine sleeps in the kernel.

## Performance

Measured on a Framework Laptop 13 (Ryzen AI 9 HX 370, Radeon 890M, power profile "balanced"), with its built-in
1080p webcam:

| | Result |
|---|---|
| Frame rate | 30.0 fps, 0 dropped frames (134 s call) |
| Processing per frame, p50 / p99 | 22.3 / 28.3 ms |
| Capture-to-output latency, p50 / p99 | 47 / 55 ms |
| NPU per frame | ResNet-18 ≈ 2 ms (two dispatches); YuNet 1.6 ms every 2nd frame (15 Hz) |
| Temporal noise (lower is better) | 0.34–0.45 vs 1.43 for the stock camera |
| Face brightness, lights-off room (0–255) | 99 vs 31 for the stock camera |
| CPU while streaming | ≈ 6 % of one core (24-thread laptop: ≈ 0.25 % of the machine) |
| Idle | 0 % CPU, camera off, NPU suspended, ~147 MB RAM |

It shares the NPU with [ClearVoice](https://github.com/LLJY/clearvoice)'s noise cancellation: with both running,
ClearVoice's worst-case (p99.9) audio frame stays at 4.5 ms against its 8 ms budget.

## Requirements

- **AMD Ryzen AI 300 series** processor: an XDNA2 NPU (`amdxdna` driver, Linux 6.14 or newer) and a Radeon 800M
  series iGPU with Mesa RADV and VA-API. Developed and tested on a Framework Laptop 13 with a Ryzen AI 9 HX 370.
- **A UVC webcam that streams MJPEG at 1920×1080, 30 fps.** Tuned for the Framework Laptop Webcam Module (2nd Gen).
- **Arch Linux or an Arch-based distribution** (developed on CachyOS): the installer builds a pacman package.
- **v4l2loopback** (`v4l2loopback-dkms` on Arch; built into CachyOS kernels).
- **The NPU toolchain from [ClearVoice](https://github.com/LLJY/clearvoice):** its `build-npu.sh` builds the XRT
  runtime and the IRON compiler ClearVideo's NPU design uses, in your home directory, without root.
- `uv`, `cargo`, `shaderc`, `curl` and `base-devel` for the build.

## Install

```sh
# 1. The NPU toolchain (XRT + IRON), once
git clone https://github.com/LLJY/clearvoice && clearvoice/build-npu.sh

# 2. ClearVideo
git clone https://github.com/LLJY/clearvideo && cd clearvideo
bench/setup.sh                        # Python venv and model weights (SVDLUT, YuNet), sha256-pinned
./build-npu.sh                        # NPU design, int8 weights and host shim -> ~/.local/lib/clearvideo/npu
sudo engine/setup/loopback/install.sh # once (and after pulling changes to it): /dev/video42 "ClearVideo", loaded at boot
engine/setup/install.sh               # pacman package, user service, tray (asks for sudo once)
```

`build-npu.sh` downloads the published int8 calibration (checksum-pinned) unless you calibrated your own with
`npu/oracle.py calibrate`. `install.sh` is idempotent: run it again after pulling changes. It checks the
prerequisites and says what is missing.

The package installs `/usr/bin/clearvideo` with the `cap_sys_nice` file capability, so the engine can use a
high-priority GPU queue and keep its frame times steady while games or other apps use the GPU. The engine never runs
as root.

## Tray and tuning

The tray icon (`clearvideo-tray`, started at login) shows the service state (streaming, idle, stopped or an error),
turns the service on and off, and changes the look and the [background](#background) live, without reopening the
camera:

| Menu | Steps (the middle one is the default) |
|---|---|
| Room brightness | Much darker · Darker · **Default** · Brighter · No darkening |
| Face brightness | Dimmer · Slightly dimmer · **Default** · Brighter · Much brighter |
| Colour | Camera colour · Subtle · **Default** · Rich · Vivid |
| Warmth | Much cooler · Cooler · **Default** · Warmer · Much warmer |
| Sharpness | Off · Soft · **Default** · Crisp · Maximum |
| Noise reduction | Minimum · Less · **Default** · More · Maximum |

More noise reduction is cleaner and softer, less is crisper and grainier. Darkening the room raises the face lift's
limit by the same amount, so the background gets darker and your face doesn't. The tray saves your choices in
`~/.config/clearvideo/look.toml`:

```toml
room = 0       # each value is a step from -2 to 2; 0 is the default
face = 0
color = 0
sharpness = 0
warmth = 0
denoise = 0    # Noise reduction
```

After editing it by hand, apply it with `systemctl --user reload clearvideo`.

## Background

The tray's **Background** menu blurs the room behind you or replaces it with a picture. A person segmentation network
on the NPU finds you in each frame; like everything else, it stays on the machine.

| Menu | Choices (the default in bold) |
|---|---|
| Mode | **Off** · Blur · Image |
| Blur strength | Lightest · Light · **Default** · Strong · Strongest |
| Edge | Tighter · Tight · **Default** · Soft · Softer: how sharply you are cut out, in Blur and Image |
| Quality | **Full (30 fps)** · Light (15 fps, less power) |
| Timing | **Low latency (previous frame, motion-matched)** · Exact (current frame, about 10 ms more latency) |
| Choose image… | a picture from your files; the five most recent ones are listed below it |

- **Off** is the enhanced camera alone: segmentation does not run.
- **Blur** blurs everything but you. **Image** puts you in front of the picture you chose. If that picture cannot be
  loaded, ClearVideo blurs the background instead, at the chosen strength.
- **Quality:** *Full* finds you in every frame, *Light* in every second one. Light uses less power, but follows fast
  movement less closely.
- While Blur or Image is on, your room is never shown. Until ClearVideo has found you (as the camera starts, or while
  the NPU recovers from an error), the whole frame counts as background.
- Background needs an NPU build that includes segmentation (`./build-npu.sh` of this version). If the running engine
  cannot do it, the menu says why and greys out everything but Off. The same happens while ClearVideo is stopped,
  starting or failed, and with an engine older than the tray, which would reject the background settings.

**Pictures.** *Choose image…* reads JPEG, PNG, WebP, AVIF, HEIC/HEIF (iPhone photos), GIF (the first frame), BMP,
TIFF, JPEG XL and SVG. The tray turns the picture upright (its EXIF orientation), converts its colours to sRGB (phone
photos are often Display P3), fills transparent areas with white, and scales it to fill 1920×1080, cropping what sticks
out evenly on both sides. The result is saved in `~/.local/share/clearvideo/backgrounds/` (8 MB per picture; the five
most recently used are kept). HDR pictures (PQ or HLG) are not supported: export an SDR copy.
Of a HEIF file with several images, the first is used. Pictures of up to 120 megapixels are read; for a HEIF file,
that counts all its images, for an animated JPEG XL all its frames. An SVG must be self-contained: pictures it links
to, beside it or on the web, are left out. A picture that cannot be read gives a message that says why, or which
package to install.

The tray saves the background in `look.toml` too, once you have changed it:

```toml
background = "off"       # "off", "blur" or "image"
blur = 0                 # strength, a step from -2 (lightest) to 2 (strongest)
edge = 0                 # your outline, a step from -2 (tighter) to 2 (softer)
background_image = ""    # the converted picture: an absolute path to a .cvbg file
segmentation = "full"    # Quality: "full" (30 fps) or "light" (15 fps)
segmentation_timing = "previous"   # Timing: "previous" (low latency) or "current" (exact)
```

To convert a picture by hand: `python3 /usr/lib/clearvideo/cvbg.py PICTURE` (`tray/cvbg.py` in a checkout) prints the
path of its `.cvbg`; `--formats` lists the formats this machine can read and the program each one uses.

## Configuration

`~/.config/clearvideo/config.toml` (every key is optional):

```toml
camera = "/dev/video0"          # the physical webcam
loopback_label = "ClearVideo"   # the v4l2loopback device to publish on, by card label
enhance = true                  # false: pass the camera through (decode, convert, publish)
face_roi = true                 # point the camera's auto-exposure at the main (largest) face
```

## Command line

```text
clearvideo run [--stats FILE.jsonl] [--record FILE.mjpeg]
clearvideo offline --input FILE.mjpeg --output FILE.rgb [--look look.toml]
```

`run` is what the service runs. `--stats` writes per-frame timings and image statistics, `--record` saves the raw
camera stream, which `offline` replays through the same pipeline. Logs: `journalctl --user -u clearvideo`.

## Troubleshooting

- **"GPU queue priority default" in the log:** the binary lost its capability (reinstall the package, or
  `sudo setcap cap_sys_nice+ep /usr/bin/clearvideo`). It still works; frame times just vary more under GPU load.
- **"the NPU is not usable":** run `./build-npu.sh` again; check that `/dev/accel/accel0` exists.
- **No "ClearVideo" camera in apps:** run `sudo engine/setup/loopback/install.sh` and check
  `cat /sys/class/video4linux/video42/name`. The device only appears to apps while the service runs.
- **"ClearVideo" missing only in PipeWire apps** (OBS's PipeWire source, browsers using the camera portal) while
  `v4l2-ctl --list-devices` shows it: WirePlumber looked before the engine was attached. Run
  `sudo engine/setup/loopback/install.sh` once more (it gives your account access to the device from boot through a
  `clearvideo` group, from your next login, so the engine always attaches first), and
  `systemctl --user restart wireplumber` for the current session.
- **The camera LED stays on:** some app still has the ClearVideo camera open.
- **Background greyed out, "Unavailable: …":** "engine not running": turn on *ClearVideo Enabled*. "needs a newer
  ClearVideo engine": the installed engine predates the background; run `engine/setup/install.sh`. A message about the
  NPU build: it has no segmentation; run `./build-npu.sh` again, then `systemctl --user restart clearvideo`.

## Development

```text
engine/      Rust workspace: clearvideo (CLI, run loop, tray contract), cv-camera, cv-gpu (Vulkan, VA-API),
             cv-pre / cv-post (Vulkan compute shaders), cv-npu (NPU shim + SVDLUT heads), cv-output (v4l2loopback)
npu/         IRON NPU design (ResNet-18 + YuNet), AIE kernels, integer oracle, host shim, NPU tests
bench/       Python prototype of the whole chain (chains.py), model ports, golden fixtures, tuning tools
tray/        GTK3 tray app, its background picture converter (cvbg.py) and their tests
```

The Python prototype in `bench/chains.py` defines the image processing; the engine reproduces it stage by stage and
is tested against golden fixtures rendered from it (≥ 72 dB per post-chain stage, 11/11 end-to-end checks). The
recordings those fixtures come from are not published (they show a face): record your own with
`bench/capture.py`, then render fixtures with `bench/golden.py`. The NPU is bit-exact against `npu/oracle.py`.

```sh
python3 -m pytest tray/                              # tray (no hardware needed)
cd engine && cargo test --release -p cv-post         # needs the GPU and golden fixtures
```

## License

GPL-3.0-or-later, see [LICENSE](LICENSE). Third-party code and models (SVDLUT, Image-Adaptive-3DLUT, YuNet, LPTN,
MobileIE) are under their own licenses, listed in [NOTICE](NOTICE).
