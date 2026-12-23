"""Audio loading helpers shared by the eval scorers."""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Tuple

import numpy as np

ASR_SR = 16000


def load_mono(path: Path) -> Tuple[np.ndarray, int]:
    """Load WAV/FLAC with soundfile; fall back to librosa for MP3 (Common Voice clips)."""
    try:
        import soundfile as sf

        audio, sr = sf.read(str(path), dtype="float32")
    except Exception:
        import librosa

        audio, sr = librosa.load(str(path), sr=None, mono=True)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), int(sr)


def resample(audio: np.ndarray, sr: int, target_sr: int = ASR_SR) -> np.ndarray:
    if sr == target_sr:
        return audio
    from scipy.signal import resample_poly

    g = gcd(target_sr, sr)
    return resample_poly(audio, target_sr // g, sr // g).astype(np.float32)
