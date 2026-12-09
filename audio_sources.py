"""Audio capture: PulseAudio / PipeWire sources (via ``parec``) and audio files (via ``ffmpeg``).

Both deliver 16 kHz mono float32 blocks to a callback. Using the ``parec`` CLI keeps the Python
side free of PortAudio and works unchanged on PipeWire (``pipewire-pulse``) and PulseAudio.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from typing import Callable

import numpy as np

SAMPLE_RATE = 16000
BLOCK = SAMPLE_RATE // 10  # 100 ms

DEFAULT_MONITOR = "@DEFAULT_MONITOR@"
DEFAULT_SOURCE = "@DEFAULT_SOURCE@"


def _pactl(*args: str) -> str:
    return subprocess.run(["pactl", *args], capture_output=True, text=True, timeout=5, check=True).stdout


def list_sources() -> dict:
    """Capture devices for the UI: ``{"system": [...], "mic": [...]}`` of ``{"name", "label"}``."""
    system = [{"name": DEFAULT_MONITOR, "label": "Computer audio (default output)"}]
    mic = [{"name": DEFAULT_SOURCE, "label": "Microphone (default input)"}]
    try:
        for s in json.loads(_pactl("-f", "json", "list", "sources")):
            entry = {"name": s["name"], "label": s.get("description") or s["name"]}
            (system if s["name"].endswith(".monitor") else mic).append(entry)
    except Exception:
        pass  # no pactl / no sound server: the defaults above still work if parec exists
    return {"system": system, "mic": mic}


class _Source(threading.Thread):
    """Reads blocks and calls ``on_audio(np.float32[n])``; ``on_end(error|None)`` when the stream stops."""

    def __init__(self, on_audio: Callable[[np.ndarray], None], on_end: Callable[[str | None], None]):
        super().__init__(daemon=True)
        self.on_audio, self.on_end = on_audio, on_end
        self._proc: subprocess.Popen | None = None
        self._halt = threading.Event()

    def _command(self) -> list[str]:
        raise NotImplementedError

    def _pace(self, n_samples: int) -> None:
        pass

    def run(self) -> None:
        error = None
        try:
            self._proc = subprocess.Popen(
                self._command(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
            )
            out = self._proc.stdout
            pending = b""
            while not self._halt.is_set():
                data = out.read(BLOCK * 4)
                if not data:
                    break
                pending += data
                n = len(pending) // 4 * 4
                if n:
                    self.on_audio(np.frombuffer(pending[:n], dtype="<f4").copy())
                    self._pace(n // 4)
                    pending = pending[n:]
            if not self._halt.is_set():
                rc = self._proc.wait(timeout=2)
                if rc not in (0, None):
                    error = (self._proc.stderr.read() or b"").decode(errors="replace").strip()[-300:] or f"exit {rc}"
        except FileNotFoundError as e:
            error = f"{e.filename} is not installed"
        except Exception as e:  # noqa: BLE001
            error = str(e)
        finally:
            self.on_end(error)

    def stop(self) -> None:
        self._halt.set()
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()


class PulseSource(_Source):
    def __init__(self, device: str, on_audio, on_end):
        super().__init__(on_audio, on_end)
        self.device = device

    def _command(self) -> list[str]:
        return [
            "parec", "-d", self.device, "--format=float32le", f"--rate={SAMPLE_RATE}",
            "--channels=1", "--latency-msec=50", "--client-name=LiveTranscribe",
        ]


class FileSource(_Source):
    """Feeds an audio file into the pipeline at ``speed``x real time (0 = as fast as possible)."""

    def __init__(self, path: str, on_audio, on_end, speed: float = 1.0):
        super().__init__(on_audio, on_end)
        self.path, self.speed = path, speed
        self._t0 = None
        self._sent = 0

    def _command(self) -> list[str]:
        self._t0 = time.monotonic()
        return ["ffmpeg", "-loglevel", "error", "-i", self.path, "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]

    def _pace(self, n_samples: int) -> None:
        self._sent += n_samples
        if self.speed > 0:
            ahead = self._sent / SAMPLE_RATE / self.speed - (time.monotonic() - self._t0)
            if ahead > 0:
                time.sleep(ahead)
