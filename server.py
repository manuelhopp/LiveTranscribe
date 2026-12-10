# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "torch",
#   "transformers>=5.27",
#   "numpy",
#   "aiohttp>=3.9",
# ]
# ///
"""LiveTranscribe server: web UI + WebSocket. Normally started through ``uv run livetranscribe.py``."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import urlparse

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aiohttp import WSCloseCode, WSMsgType, web  # noqa: E402

import audio_sources  # noqa: E402

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
UPLOADS = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "livetranscribe" / "uploads"


class Hub:
    """Shared state: the loaded models, the running session and the connected browsers."""

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.clients: set[web.WebSocketResponse] = set()
        self.models = None
        self.session = None
        self.state = "loading"          # loading | ready | listening | stopping | error
        self.message = "Starting..."
        self.log: list[str] = []
        self.lock = threading.Lock()
        self.history: dict[str, dict] = {}   # final segments + session markers, replayed to late/reloaded pages
        self.hist_lock = threading.Lock()
        self.started_at: float | None = None
        self.file: dict | None = None        # {"name", "duration", "dir"} while a file is being transcribed
        self.uploading = False

    # -- thread-safe broadcast ---------------------------------------------------------------------
    def emit(self, obj: dict) -> None:
        kind = obj.get("type")
        if kind in ("session",) or (kind == "segment" and obj.get("final")):
            with self.hist_lock:
                self.history[obj["id"]] = obj
                while len(self.history) > 5000:
                    self.history.pop(next(iter(self.history)))
        elif kind == "retract":
            with self.hist_lock:
                self.history.pop(obj["id"], None)
        try:
            self.loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._broadcast(obj)))
        except RuntimeError:   # event loop closed: the server is shutting down
            pass

    async def _broadcast(self, obj: dict) -> None:
        data = json.dumps(obj)
        for ws in list(self.clients):
            try:
                await ws.send_str(data)
            except Exception:  # noqa: BLE001
                self.clients.discard(ws)

    def status(self) -> dict:
        info = dict(self.models.info) if self.models else {}
        sess = self.session
        f = self.file
        return {"type": "status", "state": self.state, "message": self.message, "device": info, "log": self.log[-8:],
                "started_at": self.started_at, "active": list(sess.streams) if sess else [],
                "muted": sess.muted() if sess else [],
                "file": {"name": f["name"], "duration": f["duration"]} if f and sess else None}

    def set_state(self, state: str, message: str = "") -> None:
        self.state, self.message = state, message
        self.emit(self.status())

    def note(self, line: str) -> None:
        print(line, flush=True)
        self.log.append(line)
        self.message = line
        self.emit(self.status())

    # -- model loading (background thread) ---------------------------------------------------------
    def load_models(self, on_ready=None) -> None:
        def work():
            try:
                import engine  # heavy import (torch, transformers)
                self.models = engine.Models(log=self.note)
                self.models.load()
                self.set_state("ready", "Ready")
                if on_ready:
                    on_ready()
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                self.set_state("error", f"Could not load models: {type(e).__name__}: {e}")

        threading.Thread(target=work, daemon=True, name="loader").start()

    # -- session control ---------------------------------------------------------------------------
    def start(self, cfg: dict, file_source: str | None = None, speed: float = 1.0) -> None:
        with self.lock:
            if self.state != "ready":
                self.emit({"type": "error", "message": f"Cannot start while {self.state}"})
                return
            wanted = {"system": file_source} if file_source else {k: cfg[k] for k in ("system", "mic") if cfg.get(k)}
            if not wanted:
                self.emit({"type": "error", "message": "Select at least one audio source"})
                return
            import engine
            started = time.time()
            sid = f"s{int(started * 1000)}"
            sess = engine.Session(
                self.models, self.emit,
                language=cfg.get("language"), mode=cfg.get("mode", "verbatim"),
                echo_suppress=bool(cfg.get("echo_suppress", True)), sid=sid,
            )
            for name, dev in wanted.items():
                if file_source:
                    sess.add_source(name, lambda on_audio, on_end, p=dev: audio_sources.FileSource(p, on_audio, on_end, speed))
                else:
                    sess.add_source(name, lambda on_audio, on_end, d=dev: audio_sources.PulseSource(d, on_audio, on_end))
            self.session, self.started_at = sess, started
            self.emit({"type": "session", "id": sid, "start": started})
            self.set_state("listening", "Listening")
        # auto-stop the session once all capture streams end (file finished, parec missing or failing)
        threading.Thread(target=self._watch_end, args=(sess,), daemon=True, name="watch").start()

    def start_file(self, path: Path, name: str, duration: float | None, cfg: dict) -> str | None:
        """Transcribe an uploaded file with the loaded models; returns an error message or None."""
        with self.lock:
            if self.state != "ready":
                return f"Cannot start while {self.state}"
            import engine
            started = time.time()
            sid = f"s{int(started * 1000)}"
            sess = engine.Session(self.models, self.emit, language=cfg.get("language"), mode=cfg.get("mode", "verbatim"),
                                  echo_suppress=False, sid=sid, offline=True, t0=started)
            sess.add_source("file", lambda on_audio, on_end: audio_sources.FileSource(str(path), on_audio, on_end, 0))
            self.session, self.started_at = sess, started
            self.file = {"name": name, "duration": duration, "dir": path.parent}
            self.emit({"type": "session", "id": sid, "start": started, "file": name, "duration": duration})
            self.set_state("listening", "Transcribing file")
        threading.Thread(target=self._watch_end, args=(sess,), daemon=True, name="watch").start()
        return None

    def _watch_end(self, sess) -> None:
        for s in list(sess.streams.values()):
            s.thread.join()
        if self.session is sess:
            self.stop()

    def stop(self) -> None:
        with self.lock:
            sess, self.session = self.session, None
            if not sess:
                return
            self.started_at = None
            self.set_state("stopping", "Finishing up...")   # refuses "start" until done
        sess.stop()
        if self.file:
            shutil.rmtree(self.file["dir"], ignore_errors=True)
            self.file = None
        self.set_state("ready", "Ready")
        self.emit({"type": "stopped"})

    def mute(self, source: str, muted: bool) -> None:
        with self.lock:
            if self.session and self.session.set_muted(source, muted):
                self.emit(self.status())


async def index(request: web.Request) -> web.StreamResponse:
    return web.FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


def _origin_ok(request: web.Request) -> bool:
    """Reject cross-origin WebSocket connections to prevent external sites from controlling localhost."""
    origin = request.headers.get("Origin")
    if not origin:
        return True
    return urlparse(origin).netloc == request.headers.get("Host")


def probe(path: Path) -> tuple[float | None, str | None]:
    """Duration of a media file and an error message if it has no usable audio."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index:format=duration",
                              "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        return None, "ffmpeg is not installed. Install it to transcribe files (see README)."
    if out.returncode != 0:
        return None, "Could not read this file. Choose an audio or video file."
    info = json.loads(out.stdout or "{}")
    if not info.get("streams"):
        return None, "This file has no audio track."
    try:
        return float(info.get("format", {}).get("duration")), None
    except (TypeError, ValueError):
        return None, None


async def upload(request: web.Request) -> web.StreamResponse:
    """Receives a raw file body (POST /upload?name=&language=&mode=) and starts transcribing it."""
    # Origin check plus a custom header: a page on another site cannot send that header without a preflight.
    if not _origin_ok(request) or request.headers.get("X-LiveTranscribe") != "1":
        return web.json_response({"error": "bad origin"}, status=403)
    hub: Hub = request.app["hub"]
    if hub.state != "ready" or hub.uploading:
        return web.json_response({"error": "Busy. Stop the current transcription first."}, status=409)
    name = Path(request.query.get("name") or "file").name[:200]
    hub.uploading = True
    UPLOADS.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=UPLOADS))
    path = folder / ("upload" + "".join(Path(name).suffixes[-1:])[:12])
    started = False
    try:
        with open(path, "wb") as f:
            async for chunk in request.content.iter_chunked(1 << 20):
                f.write(chunk)
        loop = asyncio.get_running_loop()
        duration, err = await loop.run_in_executor(None, probe, path)
        if not err:
            cfg = {"language": request.query.get("language"), "mode": request.query.get("mode", "verbatim")}
            err = await loop.run_in_executor(None, hub.start_file, path, name, duration, cfg)
        if err:
            return web.json_response({"error": err}, status=400)
        started = True
        return web.json_response({"ok": True, "duration": duration})
    finally:
        hub.uploading = False
        if not started:
            shutil.rmtree(folder, ignore_errors=True)


async def ws_handler(request: web.Request) -> web.StreamResponse:
    if not _origin_ok(request):
        return web.Response(status=403, text="bad origin")
    hub: Hub = request.app["hub"]
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)
    loop = asyncio.get_running_loop()
    try:
        hub.clients.add(ws)
        await ws.send_str(json.dumps(hub.status()))
        await ws.send_str(json.dumps({"type": "sources", **await loop.run_in_executor(None, audio_sources.list_sources)}))
        with hub.hist_lock:
            past = list(hub.history.values())
        await ws.send_str(json.dumps({"type": "history", "items": past}))
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                cmd = json.loads(msg.data)
            except json.JSONDecodeError:
                continue
            if not isinstance(cmd, dict):
                continue
            name = cmd.get("cmd")
            try:
                if name == "start":
                    await loop.run_in_executor(None, hub.start, cmd)
                elif name == "stop":
                    await loop.run_in_executor(None, hub.stop)
                elif name == "mute":
                    hub.mute(str(cmd.get("source")), bool(cmd.get("muted")))
                elif name == "clear":
                    with hub.hist_lock:   # a running session keeps its marker
                        live = hub.session.sid if hub.session else None
                        hub.history = {k: v for k, v in hub.history.items() if v.get("id") == live}
                elif name == "sources":
                    data = await loop.run_in_executor(None, audio_sources.list_sources)
                    await ws.send_str(json.dumps({"type": "sources", **data}))
            except Exception as e:  # noqa: BLE001 - report it and keep the connection
                import traceback
                traceback.print_exc()
                hub.emit({"type": "error", "message": f"{name} failed: {type(e).__name__}: {e}"})
    finally:
        hub.clients.discard(ws)
    return ws


def free_port(host: str, wanted: int | None) -> int:
    """Return the requested port if available, or the first free port starting at 8765."""
    import socket

    def free(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return True
            except OSError:
                return False

    if wanted is not None:
        if not free(wanted):
            sys.exit(f"Port {wanted} is already in use. Specify another with --port, or omit --port to auto-select a free port.")
        return wanted
    for port in range(8765, 8785):
        if free(port):
            return port
    sys.exit("No free port found between 8765 and 8784. Specify one with --port.")


def main() -> None:
    ap = argparse.ArgumentParser(description="LiveTranscribe: live transcription with speaker labels")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default: localhost only)")
    ap.add_argument("--port", type=int, default=None, help="port to listen on (default: first free port from 8765)")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    ap.add_argument("--demo", metavar="AUDIO_FILE", help="transcribe an audio file as computer audio (for testing)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier for --demo (0 = as fast as possible)")
    args = ap.parse_args()
    demo = None
    if args.demo:
        demo = str(Path(args.demo).expanduser().resolve())
        if not Path(demo).is_file():
            sys.exit(f"--demo file not found: {demo}")
    args.port = free_port(args.host, args.port)

    async def on_startup(app: web.Application) -> None:
        hub = Hub(asyncio.get_running_loop())
        app["hub"] = hub
        hub.load_models(on_ready=(lambda: hub.start({"language": "auto"}, file_source=demo, speed=args.speed)) if demo else None)

    for old in UPLOADS.glob("*") if UPLOADS.is_dir() else []:   # leftovers from a crash or kill
        if time.time() - old.stat().st_mtime > 6 * 3600:
            shutil.rmtree(old, ignore_errors=True)
    async def on_shutdown(app: web.Application) -> None:
        hub = app.get("hub")
        if not hub:
            return
        for ws in list(hub.clients):   # open pages would otherwise break the shutdown
            await ws.close(code=WSCloseCode.GOING_AWAY, message=b"server shutdown")
        if hub.session:   # quitting while busy: end the session (and remove an uploaded file) cleanly
            await asyncio.get_running_loop().run_in_executor(None, hub.stop)

    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    app.router.add_post("/upload", upload)
    app.router.add_static("/static", STATIC, show_index=False)

    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    print(f"LiveTranscribe: {url}   (Ctrl+C to quit)", flush=True)
    if not args.no_open and not args.demo:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    web.run_app(app, host=args.host, port=args.port, print=None, handle_signals=True)


if __name__ == "__main__":
    main()
