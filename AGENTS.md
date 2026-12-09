# AGENTS.md

Instructions for coding agents that install, run or change LiveTranscribe. The README describes the app for people; this file covers the steps and checks an agent needs.

## What the app needs

LiveTranscribe is a Python web app for Linux. It captures audio with `parec`, runs two Hugging Face models with PyTorch and serves a page on localhost. `uv` installs Python and every Python package, so the system needs only these programs:

| Program | Needed for | Check | Install |
|---|---|---|---|
| uv | everything | `uv --version` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| parec | audio capture | `parec --version` | Debian/Ubuntu/Fedora: `pulseaudio-utils`; Arch: `libpulse` |
| pactl | device list in the page | `pactl info` | same package as parec |
| ffmpeg | `--demo` only | `ffmpeg -version` | distribution package (Fedora: `ffmpeg-free`) |

`pactl info` must report a running server, either PipeWire (`Server Name: PulseAudio (on PipeWire ...)`) or PulseAudio. Without one, capture fails.

Installing system packages needs root. Ask the user before you run `sudo`, and show them the exact command.

## Install and first start

1. Check the programs in the table above and install the missing ones.
2. From the project folder, run `uv run livetranscribe.py --no-open`. The first run downloads PyTorch and about 1 GB of model weights, which can take 10 minutes or more; run it in the background and read its output.
3. Wait for the line `Ready (warm-up ...)`. The line `Device: ...` before it names the backend that is in use, for example `Device: cuda / NVIDIA GeForce RTX 3060 (bfloat16)`.
4. Read the address from the line `LiveTranscribe: http://localhost:PORT`. The port is 8765 unless another program holds it.
5. Confirm that the page loads: `curl -s http://localhost:PORT/ | head -c 100` prints the start of an HTML document.

Do not create a virtual environment, `requirements.txt` or `pyproject.toml` in the project folder. The dependencies are declared inline in `server.py` (PEP 723), and the launcher depends on uv's cache for them (see "Backends" below).

## Test without a microphone

`--demo` plays an audio file through the whole pipeline as if it were computer audio:

```bash
uv run livetranscribe.py --no-open --demo /path/to/speech.wav --speed 0
```

`--speed 0` processes the file as fast as possible. Open the printed address to see the transcript, or connect to the WebSocket at `/ws` and read the `segment` messages. Any speech recording that ffmpeg can read works.

To test live capture without real audio, create a silent output and capture its monitor, then remove it afterwards:

```bash
pactl load-module module-null-sink sink_name=lt_test
```

Choose "Monitor of lt_test Audio/Sink sink" under Computer audio, or send `{"cmd":"start","system":"lt_test.monitor","mic":null}` over the WebSocket. Remove the sink with `pactl unload-module <id>`, using the id that `load-module` printed.

Stop the server with Ctrl+C, or with `pkill -f "[s]erver.py"`. The square brackets keep `pkill` from matching the shell that runs the command.

## Backends

`livetranscribe.py` chooses the PyTorch build and then starts `server.py` through `uv run --script`:

| Machine | Detected by | PyTorch source |
|---|---|---|
| NVIDIA | `/proc/driver/nvidia/version` or `nvidia-smi` | PyPI (CUDA build) |
| AMD | `/dev/kfd` | `https://download.pytorch.org/whl/rocm7.2` |
| neither | | `https://download.pytorch.org/whl/cpu` |

uv names a script's cached environment after the script's path. A changed wheel index alone would therefore reuse the old environment. To avoid that, the launcher starts `server.py` through a per-backend symlink in `~/.cache/livetranscribe/<backend>/`. If you rename or move `server.py`, keep `entry_for()` in `livetranscribe.py` in step.

On AMD integrated GPUs that PyTorch does not list (gfx1103 in the Radeon 780M, RDNA2 chips such as the 680M), the launcher sets `HSA_OVERRIDE_GFX_VERSION`. The user needs membership in the `render` and `video` groups (`id -nG`). If the GPU self-test fails, the app falls back to the CPU and prints the reason. Report that line to the user instead of hiding the fallback.

To force a backend, set `LT_BACKEND=cuda|rocm|cpu`. To force the CPU while keeping the GPU build, set `LT_DEVICE=cpu`. The README lists every variable.

## Common failures

| Output | Cause | Fix |
|---|---|---|
| `Port N is already in use` | `--port N` was given and N is taken | leave `--port` out, or pick another port |
| `parec is not installed` in the page | parec missing | install `pulseaudio-utils` or `libpulse` |
| device lists show only "default" entries | `pactl` missing or no sound server | install the package, check `pactl info` |
| `GPU self-test failed ...; falling back to the CPU` | driver, permissions or unsupported chip | check `nvidia-smi`, or the groups and `HSA_OVERRIDE_GFX_VERSION` on AMD |
| `Falling behind: N pieces waiting` in the page | the device is too slow for real time | use a GPU; on the CPU, use one source |
| download errors from huggingface.co | no network, or a proxy | the models are public; check the connection or set `HF_ENDPOINT` |

## Changing the code

- `static/index.html` holds the whole page (HTML, CSS, JavaScript) without a build step. Keep it in one file. Fonts are self-hosted in `static/fonts/` so the page works offline; do not load anything from a CDN.
- The design uses square corners, neutral greys, black controls, red only for recording and eight ink colours for speakers (`--s0` to `--s7`). New controls should use the existing CSS variables.
- After an engine change, run a `--demo` file with `--speed 0` and check that the `segment` messages still carry `turns` with plausible speakers and times.
- After a page change, check the page at desktop width and at 390 px width (phone layout below 820 px), in light and dark mode.
- `python3 -m py_compile *.py` catches syntax errors without downloading anything. Delete `__pycache__/` afterwards; `.gitignore` excludes it.
- The server accepts WebSocket connections only from pages it served itself (`_origin_ok` in `server.py`). Keep that check, because it stops other websites from controlling the app through localhost.
