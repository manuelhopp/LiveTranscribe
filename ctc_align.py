"""Minimal stand-in for ``torchaudio.functional.forced_align`` / ``merge_tokens``.

transformers' Cohere ASR processor uses exactly these two functions (and nothing else from
torchaudio) to time words. torchaudio has no wheel that matches current ROCm builds of torch, so
instead of depending on it we register a tiny ``torchaudio`` module backed by this file.
``install()`` is a no-op when the real torchaudio is importable.
"""
from __future__ import annotations

import importlib.machinery
import sys
import types
from dataclasses import dataclass

import numpy as np
import torch

_NEG = -1e30


@dataclass
class TokenSpan:
    token: int
    start: int
    end: int
    score: float

    def __len__(self) -> int:
        return self.end - self.start


def forced_align(log_probs, targets, input_lengths=None, target_lengths=None, blank: int = 0):
    """CTC Viterbi alignment. ``log_probs``: (1, T, C); ``targets``: (1, L).

    Returns ``(labels (1, T), scores (1, T))`` - the label emitted on every frame (blank or a
    target) and its log-probability, like torchaudio.
    """
    lp = log_probs[0].detach().float().cpu().numpy()
    tg = targets[0].detach().cpu().numpy().astype(np.int64)
    T, L = lp.shape[0], len(tg)
    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = tg
    if T < L + int((tg[1:] == tg[:-1]).sum()):
        raise RuntimeError("targets length is too long for CTC")

    # a state may be entered from two states back only if it is a label that differs from the one before
    can_skip = np.zeros(S, dtype=bool)
    can_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    dp = np.full((T, S), _NEG, dtype=np.float64)
    back = np.zeros((T, S), dtype=np.int8)  # 0 stay, 1 from s-1, 2 from s-2
    dp[0, 0] = lp[0, blank]
    if S > 1:
        dp[0, 1] = lp[0, ext[1]]
    for t in range(1, T):
        prev = dp[t - 1]
        cand = np.full((3, S), _NEG)
        cand[0] = prev
        cand[1, 1:] = prev[:-1]
        cand[2, 2:] = np.where(can_skip[2:], prev[:-2], _NEG)
        best = cand.argmax(0)
        dp[t] = cand[best, np.arange(S)] + lp[t, ext]
        back[t] = best
    end = S - 1 if S == 1 or dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if dp[T - 1, end] <= _NEG / 2:
        raise RuntimeError("no valid CTC alignment")
    states = np.empty(T, dtype=np.int64)
    s = end
    for t in range(T - 1, -1, -1):
        states[t] = s
        s -= int(back[t, s])
    labels = ext[states]
    scores = lp[np.arange(T), labels]
    return torch.from_numpy(labels)[None], torch.from_numpy(scores.astype(np.float32))[None]


def merge_tokens(tokens, scores, blank: int = 0) -> list[TokenSpan]:
    tok = torch.as_tensor(tokens).cpu().numpy()
    sc = torch.as_tensor(scores).cpu().numpy()
    if len(tok) == 0:
        return []
    change = np.flatnonzero(np.diff(tok, prepend=-1, append=-1) != 0)
    return [
        TokenSpan(int(tok[a]), int(a), int(b), float(sc[a:b].mean()))
        for a, b in zip(change[:-1], change[1:])
        if tok[a] != blank
    ]


def install() -> bool:
    """Register the stand-in as ``torchaudio`` unless the real one imports. Returns True if installed."""
    try:
        import torchaudio  # noqa: F401
        return False
    except Exception:
        pass
    for name in [n for n in sys.modules if n == "torchaudio" or n.startswith("torchaudio.")]:
        del sys.modules[name]
    pkg = types.ModuleType("torchaudio")
    pkg.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
    pkg.__path__ = []
    pkg.__version__ = "0+livetranscribe"
    fn = types.ModuleType("torchaudio.functional")
    fn.__spec__ = importlib.machinery.ModuleSpec("torchaudio.functional", None)
    fn.forced_align, fn.merge_tokens = forced_align, merge_tokens
    pkg.functional = fn
    sys.modules["torchaudio"], sys.modules["torchaudio.functional"] = pkg, fn
    return True
