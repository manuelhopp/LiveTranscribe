"""Models and live transcription pipeline: capture -> streaming diarization/VAD -> ASR -> speaker-labeled turns.

Each audio source (computer audio, microphone) runs a ``SourceStream``:

  audio blocks --> StreamingDiarizer (Nemotron-3-Diarization, 10 ms speaker activity frames)
               --> segmenter (opens on speech, closes after ~0.7 s of silence)
               --> ASR worker (Cohere Transcribe 2 Nano: partial updates ~1/s while open,
                   final pass on close) with word timestamps
               --> word-to-speaker alignment
"""
from __future__ import annotations

import bisect
import difflib
import itertools
import os
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

import ctc_align

ctc_align.install()  # must precede the first transformers ASR import (see ctc_align.py)

import torch  # noqa: E402

SR = 16000
HOP = 160  # samples per diarizer frame (10 ms)
FPS = 100
MAX_SPEAKERS = 8

ASR_ID = "CohereLabs/cohere-transcribe-2.0-nano"
DIAR_ID = "nvidia/Nemotron-3-Diarization"


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# --- tunables (seconds unless noted) -------------------------------------------------------------
SPEECH_THRESHOLD = 0.5       # speaker probability that counts as "speaking"
SILENCE_CLOSE = _env_float("LT_SILENCE", 0.7)   # silence that ends a segment
MAX_SEGMENT = 28.0           # force a cut (the ASR handles <= 35 s per chunk)
MIN_SPEECH = 0.25            # shorter blips are dropped
PAD_PRE, PAD_POST = 0.15, 0.2
PARTIAL_EVERY = 1.0          # minimum gap between partial transcripts of an open segment
# Most of the GPU time one source's live preview may use (0-1). Final lines are unaffected; a lower share
# leaves more headroom but refreshes the gray preview of long lines less often.
PREVIEW_SHARE = min(max(_env_float("LT_PREVIEW_SHARE", 0.33), 0.05), 1.0)
KEEP_AUDIO = 150.0           # seconds of audio / activity kept for open segments
LATE_SWITCH_WORDS = 3        # most words moved to the next speaker when a switch lands mid-sentence


# =================================================================================================
# Models
# =================================================================================================
class Models:
    """Loads both models once and owns the lock that serializes GPU work."""

    def __init__(self, log: Callable[[str], None] = print):
        self.log = log
        self.lock = threading.RLock()
        self.info: dict = {}  # filled once the device is chosen
        self.device = torch.device("cpu")
        self.asr_dtype = torch.float32
        self.diar_dtype = torch.float32

    # -- device selection ------------------------------------------------------------------------
    def _pick_device(self) -> None:
        pref = os.environ.get("LT_DEVICE", "auto").lower()
        want_gpu = pref in ("auto", "cuda", "rocm", "gpu") and torch.cuda.is_available()
        if pref == "cpu":
            self.log("LT_DEVICE=cpu: forcing CPU")
        elif not want_gpu:
            self.log("No CUDA/ROCm GPU detected: using CPU")
        if want_gpu:
            dtype = {"float16": torch.float16, "fp16": torch.float16, "float32": torch.float32,
                     "fp32": torch.float32}.get(os.environ.get("LT_DTYPE", "").lower(), torch.bfloat16)
            try:  # run a conv + matmul to catch missing GPU kernels at startup rather than mid-stream
                dev = torch.device("cuda")
                conv = torch.nn.Conv1d(16, 16, 3).to(dev, dtype)
                y = conv(torch.randn(1, 16, 200, device=dev, dtype=dtype))
                (y @ y.transpose(1, 2)).sum().item()
            except Exception as e:  # noqa: BLE001
                self.log(f"GPU self-test failed ({str(e).splitlines()[0][:160]}); falling back to CPU")
                if torch.version.hip:
                    self.log("  (ROCm: for an unsupported iGPU/GPU, set HSA_OVERRIDE_GFX_VERSION, e.g. 11.0.0 for a 780M)")
                want_gpu = False
            else:
                self.device, self.asr_dtype, self.diar_dtype = dev, dtype, torch.float32
        if want_gpu:
            backend = "rocm" if torch.version.hip else "cuda"
            self.info = {
                "backend": backend,
                "device_name": torch.cuda.get_device_name(0),
                "dtype": str(self.asr_dtype).replace("torch.", ""),
            }
        else:
            self.device, self.asr_dtype, self.diar_dtype = torch.device("cpu"), torch.float32, torch.float32
            self.info = {"backend": "cpu", "device_name": "CPU", "dtype": "float32"}

    # -- loading ---------------------------------------------------------------------------------
    def load(self) -> None:
        from transformers import AutoModelForAudioFrameClassification, AutoModelForSpeechSeq2Seq, AutoProcessor

        self._pick_device()
        self.log(f"Device: {self.info['backend']} / {self.info['device_name']} ({self.info['dtype']})")
        self.log(f"Loading {ASR_ID}...")
        self.asr_proc = AutoProcessor.from_pretrained(ASR_ID)
        self.asr = AutoModelForSpeechSeq2Seq.from_pretrained(ASR_ID, dtype=self.asr_dtype).eval()
        self.asr.generation_config.max_length = None  # we pass max_new_tokens; avoids a warning per call
        self.log(f"Loading {DIAR_ID}...")
        self.diar_proc = AutoProcessor.from_pretrained(DIAR_ID)
        self.diar_proc.set_streaming_mode(os.environ.get("LT_DIAR_MODE", "very_low_latency"))
        self.diar = AutoModelForAudioFrameClassification.from_pretrained(DIAR_ID, dtype=self.diar_dtype).eval()
        try:
            self._to_device()
            self.warmup()
        except Exception as e:  # noqa: BLE001
            if self.device.type == "cpu":
                raise
            self.log(f"GPU warm-up failed ({str(e).splitlines()[0][:200]}); falling back to CPU")
            self.device, self.asr_dtype, self.diar_dtype = torch.device("cpu"), torch.float32, torch.float32
            self.info = {"backend": "cpu", "device_name": "CPU", "dtype": "float32"}
            self.asr.to("cpu", torch.float32)
            self.diar.to("cpu", torch.float32)
            self.warmup()

    def _to_device(self) -> None:
        self.asr.to(self.device)
        self.diar.to(self.device)

    def warmup(self) -> None:
        """Run both models once so kernels are compiled/cached before the first real audio."""
        self.log("Warming up...")
        t = time.time()
        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(SR * 3) * 0.02).astype(np.float32)
        self.transcribe(noise, None, "verbatim", want_words=True)
        d = StreamingDiarizer(self)
        d.feed(noise)
        self.log(f"Ready (warm-up {time.time() - t:.1f}s)")

    # -- ASR -------------------------------------------------------------------------------------
    def transcribe(self, audio: np.ndarray, language: str | None, mode: str, want_words: bool = True):
        """Returns ``(text, words)`` with ``words = [(word, start_s, end_s)]`` relative to ``audio`` (or None)."""
        dur = len(audio) / SR
        with self.lock, torch.inference_mode():
            inputs = self.asr_proc.apply_transcription_request(audio, language=language, transcript_mode=mode)
            inputs = inputs.to(self.device, dtype=self.asr_dtype)
            out = self.asr.generate(
                **inputs, return_alignment_logits=want_words, max_new_tokens=int(dur * 10) + 24
            )
            sequences = out.sequences if want_words else out
            texts = self.asr_proc.decode(sequences, skip_special_tokens=True,
                                         audio_chunk_index=inputs["audio_chunk_index"])
            text = texts[0].strip()
            if not want_words or not text:
                return text, None
            try:
                ts = self.asr_proc.align_word_timestamps(
                    texts, out.alignment_logits, inputs["attention_mask"],
                    language=language, audio_chunk_index=inputs["audio_chunk_index"],
                )[0]
                words = [(c["text"], float(c["timestamp"][0]), float(c["timestamp"][1])) for c in ts["chunks"]]
                extra = [u["text"] for u in ts.get("unaligned_words", [])]
                if extra and words:  # unalignable tail (e.g. past the end of audio): keep the text
                    w, s, e = words[-1]
                    words[-1] = (w + " " + " ".join(extra), s, e)
                return text, words or None
            except Exception:  # noqa: BLE001 - fall back to unaligned text if timestamp alignment fails
                return text, None


# =================================================================================================
# Streaming diarization
# =================================================================================================
class StreamingDiarizer:
    """Incremental version of the model card's streaming loop. ``feed`` returns new (n, 8) probabilities."""

    def __init__(self, models: Models):
        self.m = models
        self.proc = models.diar_proc
        self.cache = None
        self.buf = np.zeros(0, dtype=np.float32)
        self.buf_start = 0       # absolute sample index of buf[0]
        self.total = 0
        self.started = False
        self.mel_idx = 0

    def _forward(self, chunk: np.ndarray, first: bool, last: bool = False) -> np.ndarray:
        kw = {"is_last_audio_chunk": True} if last else {}
        inputs = self.proc(chunk, sampling_rate=SR, is_streaming=True, is_first_audio_chunk=first, **kw)
        with self.m.lock, torch.inference_mode():
            inputs = inputs.to(self.m.device, dtype=self.m.diar_dtype)
            out = self.m.diar(**inputs, speaker_cache=self.cache)
            self.cache = out.speaker_cache
            return out.logits[0].float().sigmoid().cpu().numpy()

    def _slice(self, a: int, b: int) -> np.ndarray:
        return self.buf[a - self.buf_start: b - self.buf_start]

    def feed(self, x: np.ndarray) -> np.ndarray:
        self.buf = np.concatenate([self.buf, x])
        self.total += len(x)
        outs = []
        while True:
            if not self.started:
                need = self.proc.num_samples_first_audio_chunk
                if self.total < need:
                    break
                outs.append(self._forward(self._slice(0, need), first=True))
                self.started, self.mel_idx = True, self.proc.num_mel_frames_per_step
            else:
                start = self.proc.audio_chunk_start(self.mel_idx)
                end = start + self.proc.num_samples_per_audio_chunk
                if end > self.total:
                    break
                outs.append(self._forward(self._slice(start, end), first=False))
                self.mel_idx += self.proc.num_mel_frames_per_step
            keep = max(self.proc.audio_chunk_start(self.mel_idx), 0)
            if keep > self.buf_start:
                self.buf = self.buf[keep - self.buf_start:]
                self.buf_start = keep
        return np.concatenate(outs) if outs else np.zeros((0, MAX_SPEAKERS), dtype=np.float32)

    def flush(self) -> np.ndarray:
        """Score the frames still waiting for look-ahead (end of session)."""
        if not self.started:
            return np.zeros((0, MAX_SPEAKERS), dtype=np.float32)
        try:
            start = max(self.proc.audio_chunk_start(self.mel_idx), self.buf_start)
            rest = self._slice(start, self.total)
            if len(rest) < 400:
                return np.zeros((0, MAX_SPEAKERS), dtype=np.float32)
            return self._forward(rest, first=False, last=True)
        except Exception:  # noqa: BLE001
            return np.zeros((0, MAX_SPEAKERS), dtype=np.float32)


# =================================================================================================
# Speaker assignment
# =================================================================================================
def _ends_sentence(word: str) -> bool:
    return word.rstrip("\"'”’»)]").endswith((".", "?", "!", "…"))


def assign_turns(words, probs: np.ndarray, label: Callable[[int], str]):
    """Group timed words into speaker turns. ``probs``: (frames, 8) for the same audio as ``words``."""
    if not words:
        return []
    spk: list[int | None] = []
    for _, s, e in words:
        f0 = max(int(s * FPS), 0)
        f1 = min(max(int(e * FPS), f0 + 1), len(probs))
        p = probs[f0:f1].mean(0) if f1 > f0 else None
        spk.append(int(p.argmax()) if p is not None and p.max() > 0.15 else None)
    # assign unattributed words to the adjacent speaker
    last = next((s for s in spk if s is not None), 0)
    for i, s in enumerate(spk):
        spk[i] = last = s if s is not None else last
    # smooth out single-word speaker flicker
    for i in range(1, len(spk) - 1):
        if spk[i - 1] == spk[i + 1] != spk[i]:
            spk[i] = spk[i - 1]
    # A switch just after a new sentence began ("I'm ready. The woman | was rich") means the diarizer
    # reacted late: give the first words of that sentence to the new speaker.
    for i in range(1, len(spk)):
        if spk[i] == spk[i - 1] or _ends_sentence(words[i - 1][0]) or not words[i][0][:1].islower():
            continue  # no switch, a switch between sentences, or the next word may start a sentence
        for j in range(i - 1, max(i - 1 - LATE_SWITCH_WORDS, 0), -1):
            if _ends_sentence(words[j - 1][0]):
                if all(k == spk[i - 1] for k in spk[j - 1:i]):
                    spk[j:i] = [spk[i]] * (i - j)
                break
    turns: list[dict] = []
    for (w, s, e), k in zip(words, spk):
        if turns and turns[-1]["speaker"] == k:
            turns[-1]["text"] += " " + w
            turns[-1]["end"] = e
        else:
            turns.append({"speaker": k, "label": label(k), "text": w, "start": s, "end": e})
    return turns


def dominant_turn(text: str, probs: np.ndarray, label: Callable[[int], str], dur: float):
    k = int(probs.sum(0).argmax()) if len(probs) else 0
    return [{"speaker": k, "label": label(k), "text": text, "start": 0.0, "end": dur}]


# =================================================================================================
# One audio source
# =================================================================================================
@dataclass(order=True)
class Job:
    priority: int
    seq: int
    stream: "SourceStream" = field(compare=False)
    seg_id: str = field(compare=False, default="")
    final: bool = field(compare=False, default=False)
    start_sample: int = field(compare=False, default=0)
    audio: np.ndarray | None = field(compare=False, default=None)
    probs: np.ndarray | None = field(compare=False, default=None)


class SourceStream:
    def __init__(self, session: "Session", name: str):
        self.session, self.name = session, name  # name: "system" | "mic"
        self.diar = StreamingDiarizer(session.models)
        self.inq: queue.Queue = queue.Queue(maxsize=600)
        self.audio = np.zeros(0, dtype=np.float32)
        self.audio_base = 0      # absolute sample index of audio[0]
        self.total = 0
        self.anchors: list[tuple[int, float]] = []   # (sample index at block end, wall clock at receipt)
        self.P = np.zeros((0, MAX_SPEAKERS), dtype=np.float32)
        self.p_base = 0          # absolute frame index of P[0]
        self.open_f: int | None = None
        self.last_act = 0
        self.n_act = 0
        self.seg_no = 0
        self.seg_id = ""
        self.partial_inflight = False
        self.last_partial_t = 0.0
        self.partial_cost = 0.0
        self.last_level_t = 0.0
        self.muted = False       # muted audio is replaced by silence: open lines end normally, speaker identities stay
        self.thread = threading.Thread(target=self._loop, daemon=True, name=f"stream-{name}")

    # --- called from the capture thread ----------------------------------------------------------
    def on_audio(self, x: np.ndarray) -> None:
        if self.session.offline:   # a file: wait for processing instead of dropping audio
            self._put((x, 0.0))
            return
        if self.muted:
            x = np.zeros_like(x)
        try:
            self.inq.put_nowait((x, time.time()))
        except queue.Full:  # processing stalled: drop the oldest block rather than grow without bound
            try:
                self.inq.get_nowait()
                self.inq.put_nowait((x, time.time()))
            except queue.Empty:
                pass

    def finish(self) -> None:
        self._put(None)

    def _put(self, item) -> None:
        while True:   # blocks while the queue is full, unless processing has died
            try:
                self.inq.put(item, timeout=0.5)
                return
            except queue.Full:
                if not self.thread.is_alive():
                    return

    # --- processing thread -----------------------------------------------------------------------
    def label(self, k: int) -> str:
        if self.name == "mic":
            return "You" if k == 0 else f"Mic speaker {k + 1}"
        return f"Speaker {k + 1}"

    def wall_at(self, sample: int) -> float:
        i = bisect.bisect_left(self.anchors, (sample, -1.0))
        if i >= len(self.anchors):
            i = len(self.anchors) - 1
        end_sample, wall = self.anchors[i]
        return wall - (end_sample - sample) / SR

    def _loop(self) -> None:
        try:
            while True:
                item = self.inq.get()
                if item is None:
                    break
                self._process(*item)
            self._ingest(self.diar.flush())
            if self.open_f is not None:
                self._close(self.open_f, self.p_base + len(self.P), final=True)
                self.open_f, self.seg_id = None, ""
        except Exception as e:  # noqa: BLE001
            self.session.error(f"{self.name}: {type(e).__name__}: {e}")

    def _process(self, x: np.ndarray, wall: float) -> None:
        self.audio = np.concatenate([self.audio, x])
        self.total += len(x)
        now = time.time()
        if self.session.offline:   # file: times follow the file's own clock, no live preview
            self.anchors.append((self.total, self.session.t0 + self.total / SR))
            if now - self.last_level_t > 0.5:
                self.last_level_t = now
                self.session.emit({"type": "progress", "id": self.session.sid, "done": self.total / SR})
            self._ingest(self.diar.feed(x))
            self._trim()
            return
        self.anchors.append((self.total, wall))
        if now - self.last_level_t > 0.15:
            self.last_level_t = now
            rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
            self.session.level(self.name, rms)
        self._ingest(self.diar.feed(x))
        self._maybe_partial()
        self._trim()

    def _ingest(self, probs: np.ndarray) -> None:
        if not len(probs):
            return
        f0 = self.p_base + len(self.P)
        self.P = np.concatenate([self.P, probs])
        active = probs.max(1) > SPEECH_THRESHOLD
        sil, maxf = int(SILENCE_CLOSE * FPS), int(MAX_SEGMENT * FPS)
        for i, a in enumerate(active):
            f = f0 + i
            if a:
                if self.open_f is None:
                    self._open(max(f - int(PAD_PRE * FPS), self.p_base))
                self.last_act = f
                self.n_act += 1
            elif self.open_f is not None and f - self.last_act >= sil:
                self._close(self.open_f, min(self.last_act + 1 + int(PAD_POST * FPS), self.p_base + len(self.P)),
                            final=True)
                self.open_f, self.seg_id = None, ""
            if self.open_f is not None and f - self.open_f >= maxf:
                self._close(self.open_f, f, final=True)
                self._open(f)
                self.n_act = 1

    def _open(self, f: int) -> None:
        self.open_f, self.n_act = f, 0
        self.seg_no += 1
        self.seg_id = f"{self.session.sid}-{self.name}-{self.seg_no}"   # unique across sessions and restarts
        self.partial_inflight = False
        self.last_partial_t = time.time()

    def _slice(self, start_f: int, end_f: int):
        a0, a1 = start_f * HOP - self.audio_base, end_f * HOP - self.audio_base
        audio = self.audio[max(a0, 0): max(a1, 0)]
        probs = self.P[start_f - self.p_base: end_f - self.p_base]
        return audio, probs

    def _close(self, start_f: int, end_f: int, final: bool) -> None:
        if self.n_act < int(MIN_SPEECH * FPS) or end_f - start_f < 10:
            self.session.drop_segment(self.seg_id)
            return
        audio, probs = self._slice(start_f, end_f)
        self.session.submit(Job(0, next(self.session.seq), self, self.seg_id, True, start_f * HOP, audio.copy(), probs.copy()))

    def _maybe_partial(self) -> None:
        if self.open_f is None or self.partial_inflight or self.n_act < 30:
            return
        gap = max(PARTIAL_EVERY, self.partial_cost / PREVIEW_SHARE)
        if time.time() - self.last_partial_t < gap:
            return
        end_f = self.p_base + len(self.P)
        audio, probs = self._slice(self.open_f, end_f)
        if len(audio) < SR // 2:
            return
        self.partial_inflight = True
        self.last_partial_t = time.time()
        self.session.submit(Job(1, next(self.session.seq), self, self.seg_id, False, self.open_f * HOP, audio.copy(), probs.copy()))

    def _trim(self) -> None:
        if self.total - self.audio_base < int(KEEP_AUDIO * 1.5 * SR):
            return
        keep = self.total - int(KEEP_AUDIO * SR)
        if self.open_f is not None:
            keep = min(keep, self.open_f * HOP)
        keep = max(keep, 0)
        keep_f = keep // HOP
        if keep > self.audio_base:
            self.audio = self.audio[keep - self.audio_base:]
            self.audio_base = keep
        if keep_f > self.p_base:
            self.P = self.P[keep_f - self.p_base:]
            self.p_base = keep_f
        self.anchors = [a for a in self.anchors if a[0] > keep] or self.anchors[-1:]


# =================================================================================================
# Session
# =================================================================================================
def _norm(text: str) -> str:
    return re.sub(r"[^\w ]+", "", text.lower()).strip()


class Session:
    """One start/stop of listening, or one file. ``emit(dict)`` is called from worker threads.

    ``offline=True`` is for files: no audio is dropped, there is no live preview, and times are
    ``t0`` plus the position in the file."""

    def __init__(self, models: Models, emit: Callable[[dict], None], language: str | None = None,
                 mode: str = "verbatim", echo_suppress: bool = True, sid: str = "s",
                 offline: bool = False, t0: float | None = None):
        self.models, self.emit, self.sid = models, emit, sid
        self.offline, self.t0 = offline, time.time() if t0 is None else t0
        self.language = None if language in (None, "", "auto") else language
        self.mode = mode if mode in ("verbatim", "clean") else "verbatim"
        self.echo_suppress = echo_suppress
        self.seq = itertools.count()
        self.jobs: queue.PriorityQueue = queue.PriorityQueue()
        self.streams: dict[str, SourceStream] = {}
        self.captures: dict[str, object] = {}
        self.recent: deque = deque(maxlen=60)
        self.asr_ms = 0.0
        self.worker = threading.Thread(target=self._asr_loop, daemon=True, name="asr")
        self.worker.start()
        self._stats_t = 0.0

    # -- wiring ----------------------------------------------------------------------------------
    def add_source(self, name: str, make_capture: Callable[[Callable, Callable], object]) -> None:
        stream = SourceStream(self, name)
        self.streams[name] = stream
        cap = make_capture(stream.on_audio, lambda err, n=name: self._capture_ended(n, err))
        self.captures[name] = cap
        stream.thread.start()
        cap.start()

    def set_muted(self, name: str, muted: bool) -> bool:
        """Mute or unmute one source; returns False if the session has no such source."""
        stream = self.streams.get(name)
        if stream is None:
            return False
        stream.muted = muted
        return True

    def muted(self) -> list[str]:
        return [n for n, s in self.streams.items() if s.muted]

    def _capture_ended(self, name: str, err: str | None) -> None:
        if err:
            self.error(f"{name} capture stopped: {err}")
        self.streams[name].finish()

    def stop(self) -> None:
        for cap in self.captures.values():
            cap.stop()
        for s in self.streams.values():
            if self.offline:   # a stopped file: skip the audio read ahead but not yet processed
                try:
                    while True:
                        s.inq.get_nowait()
                except queue.Empty:
                    pass
            s.finish()
        wait = None if self.offline else 15   # a file finishes its queued audio, however long
        for s in self.streams.values():
            s.thread.join(timeout=wait)
        self.jobs.put(Job(9, next(self.seq), None))  # sentinel: handled after every real job
        self.worker.join(timeout=None if self.offline else 60)

    def finished(self) -> bool:
        return not self.worker.is_alive()

    # -- notifications ---------------------------------------------------------------------------
    def error(self, msg: str) -> None:
        self.emit({"type": "error", "message": msg})

    def level(self, source: str, rms: float) -> None:
        db = 20 * np.log10(max(rms, 1e-6))
        self.emit({"type": "level", "source": source, "level": float(np.clip((db + 60) / 60, 0, 1))})
        now = time.time()
        if now - self._stats_t > 2:
            self._stats_t = now
            self.emit({"type": "stats", "asr_queue": self.jobs.qsize(), "asr_ms": round(self.asr_ms)})

    def drop_segment(self, seg_id: str) -> None:
        self.emit({"type": "retract", "id": seg_id})

    def submit(self, job: Job) -> None:
        self.jobs.put(job)

    # -- ASR worker ------------------------------------------------------------------------------
    def _asr_loop(self) -> None:
        while True:
            job = self.jobs.get()
            if job.stream is None:
                return
            st = job.stream
            try:
                if not job.final and st.seg_id != job.seg_id:
                    continue  # the segment closed while this partial was queued
                self._run(job)
            except Exception as e:  # noqa: BLE001
                self.error(f"ASR failed: {type(e).__name__}: {str(e)[:200]}")
            finally:
                if not job.final and st.seg_id == job.seg_id:
                    st.partial_inflight = False

    def _run(self, job: Job) -> None:
        st = job.stream
        dur = len(job.audio) / SR
        if dur < 0.2 or float(np.abs(job.audio).max()) < 1e-4:
            if job.final:
                self.drop_segment(job.seg_id)
            return
        t = time.time()
        text, words = self.models.transcribe(job.audio, self.language, self.mode, want_words=True)
        took = time.time() - t
        self.asr_ms = 0.7 * self.asr_ms + 0.3 * took * 1000 if self.asr_ms else took * 1000
        if not job.final:
            st.partial_cost = took
        if not text:
            if job.final:
                self.drop_segment(job.seg_id)
            return
        turns = assign_turns(words, job.probs, st.label) if words else dominant_turn(text, job.probs, st.label, dur)
        t0 = st.wall_at(job.start_sample)
        for turn in turns:
            turn["start"], turn["end"] = t0 + turn["start"], t0 + turn["end"]
        msg = {"type": "segment", "id": job.seg_id, "session": self.sid, "source": st.name, "final": job.final,
               "start": t0, "end": t0 + dur, "turns": turns}
        if job.final and self.echo_suppress and self._is_echo(msg):
            return
        self.emit(msg)

    # -- speaker echo suppression ----------------------------------------------------------------
    def _is_echo(self, msg: dict) -> bool:
        text = _norm(" ".join(t["text"] for t in msg["turns"]))
        entry = {"id": msg["id"], "source": msg["source"], "start": msg["start"], "end": msg["end"], "text": text}
        drop = False
        if len(text) >= 12:
            for other in list(self.recent):
                if other["source"] == msg["source"] or other["start"] > msg["end"] + 3 or other["end"] < msg["start"] - 3:
                    continue
                if difflib.SequenceMatcher(None, text, other["text"]).ratio() < 0.7:
                    continue
                if msg["source"] == "mic":
                    drop = True          # microphone picked up speaker output; drop mic copy in favor of computer audio
                else:
                    self.recent.remove(other)
                    self.emit({"type": "retract", "id": other["id"]})
                break
        if drop:
            self.drop_segment(msg["id"])
            return True
        self.recent.append(entry)
        return False
