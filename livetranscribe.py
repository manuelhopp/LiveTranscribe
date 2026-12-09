# /// script
# requires-python = ">=3.9"
# dependencies = []
# ///
"""Launcher:  uv run livetranscribe.py [--port 8765] [--demo some.wav] ...

Picks the right PyTorch build for this machine (NVIDIA CUDA, AMD ROCm or CPU) and then hands over to
``server.py`` through ``uv run --script``. uv keeps the virtual environment in its own cache
(``~/.cache/uv``) and the models land in the Hugging Face cache (``~/.cache/huggingface``), so nothing
heavy is ever written into this folder.

Environment overrides (all optional):
  LT_BACKEND=cuda|rocm|cpu     force a backend instead of detecting one
  LT_TORCH_INDEX=<url>         use this PyTorch wheel index (e.g. https://download.pytorch.org/whl/cu126)
  LT_ROCM_INDEX=rocm7.2        which ROCm wheel set to use on AMD (default rocm7.2)
  LT_DEVICE=cpu                run on the CPU even if a GPU is present
  HSA_OVERRIDE_GFX_VERSION     respected as-is; set automatically for AMD iGPUs PyTorch does not list (e.g. 780M)
"""
from __future__ import annotations  # "str | None" below on Python 3.9

import glob
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.environ.get("LT_PYTHON", "3.12")
PYTORCH = "https://download.pytorch.org/whl"


def detect_backend() -> str:
    forced = os.environ.get("LT_BACKEND", "auto").lower()
    if forced in ("cuda", "rocm", "cpu"):
        return forced
    if os.path.exists("/proc/driver/nvidia/version") or shutil.which("nvidia-smi"):
        return "cuda"
    if os.path.exists("/dev/kfd"):
        return "rocm"
    return "cpu"


def amd_gfx_targets() -> list[int]:
    """gfx_target_version of every AMD GPU the kernel driver exposes, e.g. 110003 for gfx1103 (Radeon 780M)."""
    found = []
    for path in glob.glob("/sys/class/kfd/kfd/topology/nodes/*/properties"):
        try:
            for line in open(path):
                if line.startswith("gfx_target_version"):
                    v = int(line.split()[1])
                    if v:
                        found.append(v)
        except (OSError, ValueError, IndexError):
            pass
    return found


def hsa_override(targets: list[int]) -> str | None:
    """PyTorch's ROCm wheels ship kernels for a fixed list of GPUs. Close relatives run fine when they
    pretend to be a listed one: gfx1103 (780M/760M/740M) -> gfx1100, RDNA2 iGPUs (680M ...) -> gfx1030."""
    for v in targets:
        if 110002 < v < 110100:
            return "11.0.0"
        if 100300 < v < 100400:
            return "10.3.0"
    return None


def entry_for(key: str) -> str:
    """uv names a script's cached virtual environment after the script's path and does not notice a changed
    PyTorch index, so each backend runs server.py through its own symlink (in ~/.cache, not in this folder):
    switching between CUDA, ROCm and CPU on one machine then gives separate, correct environments."""
    real = os.path.join(HERE, "server.py")
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    folder = os.path.join(cache, "livetranscribe", key)
    link = os.path.join(folder, "server.py")
    try:
        os.makedirs(folder, exist_ok=True)
        if os.path.islink(link) and os.readlink(link) == real:
            return link
        tmp = link + ".tmp"
        if os.path.lexists(tmp):
            os.remove(tmp)
        os.symlink(real, tmp)
        os.replace(tmp, link)
        return link
    except OSError:
        return real


def main() -> None:
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        sys.exit("uv was not found on PATH (https://docs.astral.sh/uv/)")
    backend = detect_backend()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cmd = [uv, "run", "--python", PYTHON, "--script"]

    index = os.environ.get("LT_TORCH_INDEX")
    if not index and backend == "rocm":
        index = f"{PYTORCH}/{os.environ.get('LT_ROCM_INDEX', 'rocm7.2')}"
    elif not index and backend == "cpu":
        index = f"{PYTORCH}/cpu"
    if index:
        cmd += ["--index", index]

    note = f"backend={backend}"
    if backend == "rocm":
        env.setdefault("MIOPEN_FIND_MODE", "FAST")  # skip slow exhaustive kernel tuning on first run
        if "HSA_OVERRIDE_GFX_VERSION" not in env:
            override = hsa_override(amd_gfx_targets())
            if override:
                env["HSA_OVERRIDE_GFX_VERSION"] = override
                note += f" HSA_OVERRIDE_GFX_VERSION={override}"
    print(f"[livetranscribe] {note}" + (f" torch-index={index}" if index else ""), flush=True)
    print("[livetranscribe] first start downloads PyTorch and the models (a few GB, cached afterwards)", flush=True)

    key = re.sub(r"[^A-Za-z0-9._-]+", "_", index.split("/whl/")[-1] if index else backend)[:60]
    cmd += [entry_for(f"{backend}-{key}" if index else backend), *sys.argv[1:]]
    os.execve(uv, cmd, env)


if __name__ == "__main__":
    main()
