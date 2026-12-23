"""DNSMOS P.835 (SIG / BAK / OVRL) speech quality, without the P.808 head.

Port of the scoring loop in microsoft/DNS-Challenge `DNSMOS/dnsmos_local.py`
(non-personalized polynomials, 9.01 s windows, 1 s hops, short clips repeated to one
window). Model: `DNSMOS/DNSMOS/sig_bak_ovr.onnx` (CC-BY-4.0). The P.808 model is skipped
because it needs librosa mel features. Emilia keeps clips with OVRL >= 3.0 (arXiv 2407.05361).

The ONNX session is injected (anything with `.run(None, {"input_1": x})`), so the scoring
logic is testable without onnxruntime.
"""

from __future__ import annotations

from math import gcd
from typing import Dict

import numpy as np
from scipy.signal import resample_poly

DNSMOS_SR = 16000
INPUT_LENGTH_SEC = 9.01
MODEL_COMMIT = "82f1b17e7776a43eee395d0f45bae8abb700ad00"
MODEL_URL = (
    f"https://raw.githubusercontent.com/microsoft/DNS-Challenge/{MODEL_COMMIT}/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
)

_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])


class DnsmosP835:
    def __init__(self, session) -> None:
        self.session = session

    @classmethod
    def from_onnx(cls, model_path: str) -> "DnsmosP835":
        import onnxruntime as ort

        return cls(ort.InferenceSession(model_path, providers=["CPUExecutionProvider"]))

    def score(self, audio: np.ndarray, sr: int) -> Dict[str, float]:
        if sr != DNSMOS_SR:
            g = gcd(DNSMOS_SR, sr)
            audio = resample_poly(audio, DNSMOS_SR // g, sr // g)
        audio = audio.astype(np.float32)
        window = int(INPUT_LENGTH_SEC * DNSMOS_SR)
        while len(audio) < window:
            audio = np.append(audio, audio)

        num_hops = int(np.floor(len(audio) / DNSMOS_SR) - INPUT_LENGTH_SEC) + 1
        sig, bak, ovr = [], [], []
        for idx in range(num_hops):
            seg = audio[int(idx * DNSMOS_SR): int((idx + INPUT_LENGTH_SEC) * DNSMOS_SR)]
            if len(seg) < window:
                continue
            s_raw, b_raw, o_raw = self.session.run(None, {"input_1": seg[np.newaxis, :]})[0][0]
            sig.append(_P_SIG(s_raw))
            bak.append(_P_BAK(b_raw))
            ovr.append(_P_OVR(o_raw))
        return {"SIG": float(np.mean(sig)), "BAK": float(np.mean(bak)), "OVRL": float(np.mean(ovr))}
