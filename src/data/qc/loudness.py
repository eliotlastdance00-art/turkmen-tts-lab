"""Loudness (LUFS, ITU-R BS.1770 via pyloudnorm) measurement and normalization.

Corpus v1 used peak normalization only, so clip loudness varied. Normalizing to one
integrated loudness keeps levels consistent; a peak ceiling prevents clipping.
"""

from __future__ import annotations

import numpy as np

DEFAULT_TARGET_LUFS = -23.0
DEFAULT_PEAK_DBFS = -1.0
_BLOCK_SEC = 0.4  # BS.1770 gating block; shorter clips cannot be measured


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    import pyloudnorm

    if audio.size < int(_BLOCK_SEC * sr) or not np.any(audio):
        return float("nan")
    return float(pyloudnorm.Meter(sr).integrated_loudness(audio.astype(np.float64)))


def normalize_lufs(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    peak_dbfs: float = DEFAULT_PEAK_DBFS,
) -> np.ndarray:
    """Scale to `target_lufs`, then lower the gain if the peak would exceed `peak_dbfs`."""
    loudness = measure_lufs(audio, sr)
    if not np.isfinite(loudness):
        return audio
    gain = 10.0 ** ((target_lufs - loudness) / 20.0)
    peak = float(np.max(np.abs(audio))) * gain
    ceiling = 10.0 ** (peak_dbfs / 20.0)
    if peak > ceiling:
        gain *= ceiling / peak
    return (audio * gain).astype(audio.dtype)
