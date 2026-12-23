"""Effective audio bandwidth: catches 16 kHz audio stored at 24 kHz.

A clip recorded at 16 kHz has no content above 8 kHz even after upsampling. HiFiTTS-2
estimates per-utterance bandwidth and keeps only clips with enough of it (arXiv 2506.04152);
the exact estimator there is not reproduced here.

Method: Welch power spectrum in dB, relative to its median level in a reference band
(4-7.5 kHz, where speech still has energy below an 8 kHz cutoff). The bandwidth is the
highest frequency still within `drop_db` of that level.
Defaults are tuned on synthetic signals only; calibrate on real clips (Issue #11, step 11c).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

REF_BAND_HZ = (4000.0, 7500.0)
DEFAULT_DROP_DB = 20.0
FULLBAND_MIN_HZ = 11000.0


def effective_bandwidth_hz(
    audio: np.ndarray,
    sr: int,
    drop_db: float = DEFAULT_DROP_DB,
    ref_band_hz: tuple = REF_BAND_HZ,
) -> float:
    if audio.size == 0 or not np.any(audio):
        return 0.0
    freqs, psd = welch(audio.astype(np.float64), fs=sr, nperseg=min(1024, audio.size))
    psd_db = 10.0 * np.log10(psd + 1e-20)
    in_ref = (freqs >= ref_band_hz[0]) & (freqs <= ref_band_hz[1])
    if not np.any(in_ref):
        raise ValueError(f"reference band {ref_band_hz} is above Nyquist for sr={sr}")
    level = np.median(psd_db[in_ref])
    above = np.nonzero(psd_db >= level - drop_db)[0]
    return float(freqs[above[-1]]) if above.size else 0.0


def bandwidth_class(bandwidth_hz: float, fullband_min_hz: float = FULLBAND_MIN_HZ) -> str:
    return "fullband" if bandwidth_hz >= fullband_min_hz else "bandlimited"
