"""AASIST anti-spoofing (ASVspoof 2019 LA) wrapper. Architecture vendored unchanged from
https://github.com/clovaai/aasist (MIT, NAVER Corp.); weights are fetched from that repository.

Trained on clean studio speech with older TTS/VC attacks, so it is a *supporting* signal: it can misfire on
noisy, heavily compressed or music-laden audio, and it has never seen newest-generation cloners.
"""

from __future__ import annotations

import threading

import numpy as np
import torch

from . import registry
from ._aasist_arch import Model

NB_SAMP = 64600  # 4.04 s at 16 kHz
CONFIG = {"architecture": "AASIST", "nb_samp": NB_SAMP, "first_conv": 128,
          "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]], "gat_dims": [64, 32],
          "pool_ratios": [0.5, 0.7, 0.5, 0.5], "temperatures": [2.0, 2.0, 100.0, 100.0]}
_lock = threading.Lock()
_model = None


def _load() -> torch.nn.Module:
    global _model
    with _lock:
        if _model is None:
            m = Model(CONFIG)
            m.load_state_dict(torch.load(str(registry.ensure("aasist")), map_location="cpu"))
            _model = m.eval()
        return _model


def _fit(x: np.ndarray) -> np.ndarray:
    if len(x) >= NB_SAMP:
        return x[:NB_SAMP]
    reps = int(np.ceil(NB_SAMP / max(1, len(x))))
    return np.tile(x, reps)[:NB_SAMP]


def bonafide_probability(windows16k: list[np.ndarray]) -> np.ndarray:
    """P(bona fide) per ~4 s window of 16 kHz mono audio (shorter windows are tiled, as the model's reference code does)."""
    m = _load()
    if not windows16k:
        return np.zeros(0, dtype=np.float32)
    batch = torch.from_numpy(np.stack([_fit(w.astype(np.float32)) for w in windows16k]))
    with torch.no_grad():
        _, logits = m(batch)
    return torch.softmax(logits, dim=1)[:, 1].numpy()
