# LiveTranscribe

LiveTranscribe writes down what your computer plays and what your microphone hears, in a local web page, and labels who said what. It runs two open models on your own machine:

- Speech recognition: [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), 450M parameters, 14 languages, word timestamps.
- Speaker labels: [Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization), 100M parameters, streaming, up to 8 speakers per source.

```bash
uv run livetranscribe.py
```

The command prints an address such as `http://localhost:8765` and opens it in the browser. If another program already uses port 8765, the server takes the next free port and prints that one instead. Choose the sources on the left and press **Start listening**. Audio and text stay on your computer, and the server accepts connections from localhost only.

## Requirements

- Linux with PipeWire or PulseAudio. Audio is captured with `parec`, which comes with `pulseaudio-utils` (Debian, Ubuntu, Fedora) or `libpulse` (Arch).
- [uv](https://docs.astral.sh/uv/). uv downloads Python 3.12 and all Python packages itself.
- `ffmpeg`, only for `--demo`.
- A GPU is optional. The launcher picks a PyTorch build for NVIDIA (CUDA), AMD (ROCm) or the CPU.

The first start downloads PyTorch (several GB, depending on the backend) and the two models (about 1 GB). Later starts take a few seconds.

## Where files go

The project folder holds only source code and fonts (about 300 KB). Everything large lives in your cache folder:

| What | Where |
|---|---|
| Python, PyTorch, transformers (the virtual environment) | uv's cache, `~/.cache/uv/` |
| Model weights (about 1 GB) | Hugging Face cache, `~/.cache/huggingface/` |
| One symlink per backend, so CUDA, ROCm and CPU get separate environments | `~/.cache/livetranscribe/` |

## Using it

- Computer audio is the monitor of an output device, so it contains calls, videos and anything else you hear. Microphone is an input device. You can switch either off and choose other devices from the lists.
- While someone speaks, their line appears in grey and is redone about once a second. After a pause of 0.7 seconds the line switches to the normal text colour and no longer changes.
- Speakers are numbered in the order they first speak, separately for each source. On the microphone the first voice is called "You". To rename a speaker, click the name in the transcript or edit it in the Speakers list. The browser remembers the names.
- If your speakers play into the microphone, the same words arrive twice. With **Ignore speaker echo** switched on, the app keeps the computer-audio line and drops the microphone copy. Headphones avoid the problem.
- The language is detected automatically. For short sentences, choosing the language gives better results. **Cleaned up** leaves out fillers such as "uh".
- The server keeps the transcript until you press Clear, so a reloaded page or a second tab shows everything again. Copy, Save .txt and Save .json export the finished lines.
- The page also works on a phone. Start the server with `--host 0.0.0.0` to reach it from another device. The server is then open to your whole network, so do this only on a network you trust.

Command-line options:

| Option | Effect |
|---|---|
| `--port N` | use port N; the server stops with a message if N is taken (default: first free port from 8765) |
| `--host ADDRESS` | address to listen on (default `127.0.0.1`) |
| `--no-open` | do not open the browser |
| `--demo FILE` | transcribe an audio file as if it were computer audio; the session ends with the file |
| `--speed X` | playback speed for `--demo`; `0` means as fast as possible |

## AMD GPUs and ROCm

On AMD the launcher finds `/dev/kfd` and installs PyTorch from the `rocm7.2` wheel index. These wheels contain no kernels for the gfx1103 chip (Radeon 780M, 760M, 740M). The launcher therefore sets `HSA_OVERRIDE_GFX_VERSION=11.0.0`, so the chip runs the gfx1100 kernels. RDNA2 integrated GPUs such as the 680M get `10.3.0`. The launcher reads the chip id from `/sys/class/kfd`, so you need only the `amdgpu` kernel driver, no ROCm installation. Your user must be in the `render` and `video` groups to open `/dev/kfd`.

At start the app runs a short test on the GPU. If the test fails, the app uses the CPU and writes the reason to the terminal.

The ROCm setup has been tested only up to the install step: the packages resolve (torch 2.14.1+rocm7.2), but nobody has run the app on AMD hardware yet. Development and testing used an NVIDIA RTX 3060 and the CPU. The first ROCm run is slower because MIOpen prepares its convolution kernels.

## Settings through environment variables

| Variable | Effect |
|---|---|
| `LT_BACKEND=cuda\|rocm\|cpu` | skip the GPU detection |
| `LT_ROCM_INDEX=rocm6.4` | use another ROCm wheel set (default `rocm7.2`) |
| `LT_TORCH_INDEX=URL` | use any PyTorch wheel index, for example `https://download.pytorch.org/whl/cu126` for an older NVIDIA driver |
| `LT_DEVICE=cpu` | run on the CPU although a GPU exists |
| `LT_DTYPE=float16\|float32` | GPU precision (default bfloat16) |
| `LT_SILENCE=0.7` | seconds of silence that end a line |
| `LT_DIAR_MODE=very_low_latency\|low_latency\|ultra_low_latency` | how far the speaker model looks ahead (default 0.64 s) |
| `LT_PYTHON=3.12` | Python version for uv |
| `HSA_OVERRIDE_GFX_VERSION=...` | if you set it, the launcher keeps your value |

## How it works

Each source runs through the same chain:

```
parec  ->  Nemotron-3-Diarization, streaming: which of 8 speakers is active, every 10 ms
       ->  segmenter: speech opens a segment, 0.7 s of silence closes it, 28 s at most
       ->  Cohere Transcribe 2 Nano with word timestamps: a draft every second, a final text at the close
       ->  each word gets the speaker who was most active during it  ->  WebSocket  ->  page
```

The speaker model also detects when anyone speaks, so the app needs no separate voice-activity model. Because each source has its own speaker model, "Speaker 1" on computer audio and "Mic speaker 2" on the microphone are counted independently.

| File | Content |
|---|---|
| `livetranscribe.py` | launcher: picks the PyTorch build and hands over to `uv run server.py` |
| `server.py` | web server, WebSocket, session control; lists the Python dependencies (PEP 723) |
| `engine.py` | models, streaming diarization, segmenter, speaker assignment, echo filter |
| `audio_sources.py` | capture through `parec` and file playback through `ffmpeg` |
| `ctc_align.py` | replacement for two `torchaudio` functions, see below |
| `static/index.html` | the whole page: HTML, CSS and JavaScript in one file |
| `static/fonts/` | Atkinson Hyperlegible Next and Mono, Source Serif 4 (all SIL Open Font License) |

transformers needs `torchaudio` for word timestamps, but torchaudio has no wheels that match current ROCm builds of PyTorch. `ctc_align.py` reimplements the two functions in 100 lines. On random test cases and on real audio its output matched torchaudio exactly, so the dependency could go.

## Limits

- Cohere Transcribe is an offline model. Text therefore arrives in short bursts, not word by word.
- Speaker labels are anonymous. When several people talk at once, some words still go to the wrong speaker.
- More than 8 speakers per source give worse labels.
- Cohere evaluated word timing for English, French and Dutch only. Other languages work, but speaker changes inside one line may be less exact.
- Audio capture needs PipeWire or PulseAudio, so the app runs on Linux only.
