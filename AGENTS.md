# AGENTS.md

Guide for coding agents installing, running, or modifying LiveTranscribe. See `README.md` for general user documentation.

## System requirements

LiveTranscribe is a local Python web app for Linux. It captures audio via `parec`, runs two Hugging Face models with PyTorch, and serves a web UI on `localhost`. `uv` manages Python and all Python dependencies automatically; the host system only needs:

| Program | Required for | Check | Install |
|---|---|---|---|
| `uv` | Running the app | `uv --version` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| `parec` | Audio capture | `parec --version` | Debian/Ubuntu/Fedora: `pulseaudio-utils`; Arch: `libpulse` |
| `pactl` | Listing audio devices in the UI | `pactl info` | Same package as `parec` |
| `ffmpeg` | Transcribing files (upload and `--demo`) | `ffmpeg -version` | Distribution package (Fedora: `ffmpeg-free`) |

`pactl info` must report an active audio server, either PipeWire (`Server Name: PulseAudio (on PipeWire ...)`) or PulseAudio. Otherwise, audio capture will fail.

Installing system packages requires root privileges. Ask the user before running `sudo` and show the exact command first.

## Installation and first launch

1. Verify the required tools above and install any missing ones.
2. From the project directory, run `uv run livetranscribe.py --no-open`. The first launch downloads PyTorch and ~1 GB of model weights, which can take 10+ minutes; run it in the background and monitor its output.
3. Wait for `Ready (warm-up ...)`. The preceding `Device: ...` line reports the active backend (e.g., `Device: cuda / NVIDIA GeForce RTX 3060 (bfloat16)`).
4. Read the server URL from `LiveTranscribe: http://localhost:PORT` (defaults to 8765, or the next free port if busy).
5. Verify the UI responds: `curl -s http://localhost:PORT/ | head -c 100` should return the start of the HTML document.

Do not create a `.venv`, `requirements.txt`, or `pyproject.toml` in the project directory. Dependencies are declared inline in `server.py` (PEP 723), and the launcher relies on `uv`'s cache (see "Backends" below).

## Testing without a microphone

Use `--demo` to feed an audio file through the pipeline as computer audio:

```bash
uv run livetranscribe.py --no-open --demo /path/to/speech.wav --speed 0
```

`--speed 0` processes the file as fast as possible. Open the printed URL to inspect the transcript, or connect to `/ws` and read the `segment` messages. Any audio format supported by `ffmpeg` works.

To test the file upload, which is what the **File** area of the UI uses, post the raw file to `/upload`. The `X-LiveTranscribe: 1` header is required:

```bash
curl -X POST -H "X-LiveTranscribe: 1" -H "Content-Type: application/octet-stream" --data-binary @/path/to/video.mp4 "http://localhost:PORT/upload?name=video.mp4&language=en"
```

The reply is `{"ok": true, "duration": ...}` or `{"error": "..."}`. Progress arrives over `/ws` as `progress` messages, and the session ends with `stopped`. Uploaded files use real file time (segment times are the session start plus the position in the file), never drop audio, and skip the gray live preview.

To test live capture without real audio, create a null sink, capture its monitor, and unload it afterward:

```bash
pactl load-module module-null-sink sink_name=lt_test
```

Select "Monitor of lt_test Audio/Sink sink" under **Computer audio**, or send `{"cmd":"start","system":"lt_test.monitor","mic":null}` over the WebSocket. Remove the sink afterward with `pactl unload-module <id>` (using the module ID printed by `load-module`).

Stop the server with Ctrl+C, or with `pkill -f "[s]erver.py"` (the brackets prevent `pkill` from matching its own shell command).

## Backends

`livetranscribe.py` detects the hardware backend and launches `server.py` via `uv run --script`:

| Hardware | Detection | PyTorch index |
|---|---|---|
| NVIDIA | `/proc/driver/nvidia/version` or `nvidia-smi` | PyPI (CUDA build) |
| AMD | `/dev/kfd` | `https://download.pytorch.org/whl/rocm7.2` |
| CPU fallback | Neither detected | `https://download.pytorch.org/whl/cpu` |

Because `uv` keys cached script environments by script path (ignoring index changes), `livetranscribe.py` invokes `server.py` through a per-backend symlink in `~/.cache/livetranscribe/<key>/`. If you rename or move `server.py`, update `entry_for()` in `livetranscribe.py` accordingly.

For unlisted AMD integrated GPUs (`gfx1103` such as Radeon 780M, and RDNA2 iGPUs such as 680M), the launcher sets `HSA_OVERRIDE_GFX_VERSION`. The user must belong to the `render` and `video` groups (`id -nG`). If the GPU self-test fails, the app falls back to CPU and logs the reason. Always surface that message to the user rather than hiding the fallback.

To override backend selection, set `LT_BACKEND=cuda|rocm|cpu`. To force CPU execution while keeping a GPU build, set `LT_DEVICE=cpu`. See `README.md` for the full list of environment variables.

## Common issues

| Symptom | Cause | Fix |
|---|---|---|
| `Port N is already in use` | Explicit `--port N` is already bound | Omit `--port` or choose a different port |
| `parec is not installed` in the UI | `parec` missing | Install `pulseaudio-utils` or `libpulse` |
| Device dropdowns only show default entries | `pactl` missing or audio server stopped | Install `pactl` and check `pactl info` |
| `GPU self-test failed ...; falling back to CPU` | Driver issue, missing permissions, or unsupported GPU | Check `nvidia-smi`, or check group membership and `HSA_OVERRIDE_GFX_VERSION` on AMD |
| `Falling behind: N segments queued` in the UI | Hardware is slower than real time | Use a GPU, or enable only one audio source on CPU |
| Download errors from `huggingface.co` | Network or proxy issue | Both models are public; verify connectivity or set `HF_ENDPOINT` |

## Development guidelines

- `static/index.html` contains the entire frontend (HTML, CSS, and JavaScript) with no build step. Keep it self-contained in a single file. Fonts are self-hosted under `static/fonts/` for offline use; do not add CDN links.
- The UI uses sharp corners, neutral grays, monochrome controls, red reserved for recording, and eight speaker colors (`--s0` through `--s7`). Reuse existing CSS variables for any new controls.
- After modifying `engine.py`, run a `--demo` file with `--speed 0` and verify that `segment` messages still contain `turns` with valid speakers and timestamps.
- After modifying `static/index.html`, test both desktop width and mobile width (390 px; responsive breakpoint at 820 px) in light and dark mode.
- Run `python3 -m py_compile *.py` to verify syntax without installing dependencies, then delete `__pycache__/` afterward.
- Keep the `_origin_ok` check in `server.py` so external websites cannot connect to the local WebSocket server, and keep the `X-LiveTranscribe` header check on `/upload` so they cannot post files to it.
