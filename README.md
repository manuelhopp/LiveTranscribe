# LiveTranscribe

LiveTranscribe transcribes both your computer's audio output and your microphone in real time, displays the transcript in a local web interface, and labels speakers automatically. Everything runs locally using two open models:

- **Speech recognition:** [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M parameters, 14 languages, word timestamps)
- **Speaker diarization:** [Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (100M parameters, streaming, up to 8 speakers per source)

```bash
uv run livetranscribe.py
```

This starts a local server (at `http://localhost:8765`, or the next available port if 8765 is busy) and opens it in your browser. Select your audio sources in the sidebar and click **Start listening**, or drop an audio or video file onto the page to transcribe it. All audio and transcripts stay on your machine, and the server only accepts connections from `localhost` by default.

## Requirements

- **Linux with PipeWire or PulseAudio.** Audio capture uses `parec`, provided by `pulseaudio-utils` (Debian, Ubuntu, Fedora) or `libpulse` (Arch).
- **[uv](https://docs.astral.sh/uv/).** Automatically downloads Python 3.12 and all Python dependencies.
- **`ffmpeg`** (needed to transcribe files and for `--demo`).
- **GPU (optional).** The launcher automatically selects the appropriate PyTorch build for NVIDIA (CUDA), AMD (ROCm), or CPU.

The first launch downloads PyTorch (several GB depending on the backend) and both models (~1 GB). Subsequent launches take a few seconds.

## Where files are stored

The project directory only contains source code and bundled fonts (~300 KB). Large files are stored in your user cache:

| Contents | Location |
|---|---|
| Python, PyTorch, and `transformers` (virtual environment) | `~/.cache/uv/` |
| Model weights (~1 GB) | `~/.cache/huggingface/` |
| Per-backend symlinks (isolates CUDA, ROCm, and CPU environments) | `~/.cache/livetranscribe/` |
| Uploaded files while they are transcribed (deleted afterward) | `~/.cache/livetranscribe/uploads/` |

## Usage

- **Audio sources:** *Computer audio* captures the monitor of an output device (calls, videos, meetings). *Microphone* captures an input device. You can toggle either source independently or switch devices from the dropdowns.
- **Muting the microphone:** While listening, **Mute mic** (or the `M` key) stops transcribing the microphone, for example while you talk to someone in the room. Press it again to resume; speaker labels stay the same.
- **Files:** Under **File**, choose an audio or video file or drop it anywhere on the page. It is transcribed with the same models, faster than real time (a 77-second video took about 22 seconds on a Radeon 780M), using the language and style set under **Options**. Each file gets its own heading in the transcript, with times measured from the start of the file. The upload stays on your machine and is deleted when the transcription ends or is stopped.
- **Live updates:** While someone is speaking, their text appears in gray and updates about once per second. After 0.7 seconds of silence, the segment finalizes in normal text color.
- **Speakers:** Speakers are numbered in the order they appear, independently for each source. The first microphone speaker defaults to "You". Click any speaker name in the transcript or edit it in the **Speakers** panel to rename them. Custom names are saved in your browser.
- **Echo suppression:** If your speakers leak into your microphone, the same speech gets picked up twice. With **Ignore speaker echo** enabled, the app keeps the computer-audio transcript and drops the duplicate microphone copy. Using headphones avoids echo altogether.
- **Language and formatting:** Language is detected automatically, though selecting a language explicitly improves accuracy on short utterances. **Cleaned up** mode removes filler words like "uh" and "um".
- **Persistence and export:** The server keeps the transcript in memory until you click **Clear**, so reloading the page or opening another tab restores it. Use **Copy**, **Save .txt**, or **Save .json** to export finalized lines.
- **Mobile and LAN access:** The interface works on phones. Start the server with `--host 0.0.0.0` to reach it from other devices on your network. Note that this exposes the server to your entire network without authentication, so only use it on a trusted network.

### Command-line options

| Option | Description |
|---|---|
| `--port N` | Listen on port `N`; exits with an error if `N` is in use (default: first free port from 8765) |
| `--host ADDRESS` | Bind address (default: `127.0.0.1`) |
| `--no-open` | Do not automatically open the browser |
| `--demo FILE` | Transcribe an audio file as computer audio; the session ends when the file finishes |
| `--speed X` | Playback speed multiplier for `--demo`; `0` runs as fast as possible |

## AMD GPUs (ROCm)

When `/dev/kfd` is present, the launcher installs PyTorch from the `rocm7.2` wheel index. Because these wheels do not ship kernels for `gfx1103` (Radeon 780M, 760M, 740M), the launcher sets `HSA_OVERRIDE_GFX_VERSION=11.0.0` so those GPUs use `gfx1100` kernels. RDNA2 integrated GPUs (such as the 680M) are mapped to `10.3.0`. Chip IDs are read from `/sys/class/kfd`, so only the `amdgpu` kernel driver is required (no system-wide ROCm installation). Your user must belong to the `render` and `video` groups to access `/dev/kfd`.

At startup, the app runs a quick GPU self-test. If it fails, the app falls back to CPU and prints the reason to the terminal.

Expect a slower first run on ROCm while MIOpen compiles convolution kernels.

## Environment variables

| Variable | Description |
|---|---|
| `LT_BACKEND=cuda\|rocm\|cpu` | Skip automatic GPU detection and force a backend |
| `LT_ROCM_INDEX=rocm6.4` | Override the ROCm PyTorch wheel index (default: `rocm7.2`) |
| `LT_TORCH_INDEX=URL` | Use a custom PyTorch wheel index (e.g., `https://download.pytorch.org/whl/cu126` for older NVIDIA drivers) |
| `LT_DEVICE=cpu` | Run on CPU even if a GPU is available |
| `LT_DTYPE=float16\|float32` | Override GPU precision (default: `bfloat16`) |
| `LT_SILENCE=0.7` | Seconds of silence required to close a segment |
| `LT_PREVIEW_SHARE=0.33` | Largest share of GPU time the gray live preview may use per source (0.05–1). Lower values leave more headroom but update long lines less often; final lines are unaffected |
| `LT_DIAR_MODE=very_low_latency\|low_latency\|ultra_low_latency` | Diarization look-ahead mode (default: `very_low_latency`, 0.64 s) |
| `LT_PYTHON=3.12` | Python version passed to `uv` |
| `HSA_OVERRIDE_GFX_VERSION=...` | Preserved if set; overrides automatic AMD GPU mapping |

## How it works

Computer audio and microphone streams each pass through the same four-stage pipeline, followed by echo filtering and live display. The diagram below follows a short exchange from left to right ("Hi, Anna." / "Hello!"):

![LiveTranscribe pipeline: speaker diarization, speech segmentation, transcription with word timestamps, word-to-speaker alignment, echo filtering, and live browser display](docs/workflow.svg)

Nemotron-3-Diarization also serves as voice activity detection (VAD), so no separate VAD model is needed. Each source runs its own diarizer instance, meaning speaker numbers on computer audio (`Speaker 1`) and the microphone (`You`, `Mic speaker 2`) are tracked independently.

| File | Role |
|---|---|
| `livetranscribe.py` | Launcher that selects the PyTorch backend and invokes `server.py` via `uv` |
| `server.py` | Web server, WebSocket hub, session lifecycle, and inline PEP 723 dependencies |
| `engine.py` | Model loading, streaming diarization, segmentation, speaker alignment, and echo filtering |
| `audio_sources.py` | Audio capture via `parec` and file decoding via `ffmpeg` |
| `ctc_align.py` | Lightweight replacement for two `torchaudio` alignment functions (see below) |
| `static/index.html` | Single-file web UI (HTML, CSS, and JavaScript) |
| `static/fonts/` | Self-hosted Atkinson Hyperlegible Next/Mono and Source Serif 4 (SIL Open Font License) |

`transformers` requires `torchaudio` for word timestamps, but `torchaudio` lacks wheels compatible with current ROCm PyTorch builds. `ctc_align.py` reimplements the two required functions in ~100 lines with identical output on both synthetic tests and real audio, removing the `torchaudio` dependency.

## Limitations

- **Chunked updates:** Cohere Transcribe is a non-streaming model, so text arrives in short updates rather than word-by-word.
- **Anonymous labels and overlap:** Speakers are labeled generically (`Speaker 1`, `Speaker 2`, etc.). Overlapping speech can still cause occasional word misattribution.
- **Speaker count:** Diarization accuracy degrades with more than 8 speakers on a single source.
- **Word timestamps by language:** Cohere only officially evaluated word timestamps for English, French, and Dutch. Other supported languages transcribe normally, though mid-segment speaker switches may be less precise.
- **Linux only:** Audio capture relies on PipeWire or PulseAudio.

## License

LiveTranscribe is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE) (free for personal, educational, research, and other noncommercial use).

Bundled fonts in `static/fonts/` are licensed under the SIL Open Font License 1.1. Downloaded model weights are subject to their respective licenses on Hugging Face.
