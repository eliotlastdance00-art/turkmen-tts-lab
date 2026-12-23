"""One QC record per clip: duration, SNR, clipping, bandwidth, loudness, optional DNSMOS."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from src.data.audio_pipeline import compute_audio_metrics
from src.data.qc.bandwidth import bandwidth_class, effective_bandwidth_hz
from src.data.qc.dnsmos import DnsmosP835
from src.data.qc.loudness import measure_lufs


def clip_report(audio: np.ndarray, sr: int, dnsmos: Optional[DnsmosP835] = None) -> Dict[str, object]:
    snr_db, clipping_ratio, _ = compute_audio_metrics(audio, sr)
    bandwidth = effective_bandwidth_hz(audio, sr)
    scores = dnsmos.score(audio, sr) if dnsmos is not None else {}
    return {
        "duration_sec": round(len(audio) / float(sr), 3),
        "snr_db": round(float(snr_db), 2),
        "clipping_ratio": float(clipping_ratio),
        "bandwidth_hz": round(bandwidth, 1),
        "bandwidth_class": bandwidth_class(bandwidth),
        "lufs": round(measure_lufs(audio, sr), 2),
        "dnsmos_sig": scores.get("SIG"),
        "dnsmos_bak": scores.get("BAK"),
        "dnsmos_ovrl": scores.get("OVRL"),
    }
