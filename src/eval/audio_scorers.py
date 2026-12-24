"""Optional audio scorers: speaker similarity (SIM) and predicted MOS (UTMOS).

- SIM: cosine similarity of `microsoft/wavlm-base-plus-sv` x-vectors between the voice prompt
  and the synthesized clip (WavLM x-vectors were also used in arXiv 2612.07608).
- UTMOS: `utmos22_strong` via torch.hub (tarepan/SpeechMOS). It is NOT validated for Turkmen;
  in the Uzbek F5 study it ranked MMS above real recordings, so treat it as an auxiliary signal.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

SIM_MODEL = "microsoft/wavlm-base-plus-sv"
UTMOS_HUB = ("tarepan/SpeechMOS:v1.2.0", "utmos22_strong")


class SpeakerSimilarity:
    def __init__(self, device: str = "cpu") -> None:
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self._torch = torch
        self.device = device
        self.extractor = AutoFeatureExtractor.from_pretrained(SIM_MODEL)
        self.model = WavLMForXVector.from_pretrained(SIM_MODEL).to(device).eval()
        self._ref_emb = None

    def _embed(self, audio_16k: np.ndarray):
        torch = self._torch
        inputs = self.extractor(audio_16k, sampling_rate=16000, return_tensors="pt").to(self.device)
        with torch.no_grad():
            emb = self.model(**inputs).embeddings
        return torch.nn.functional.normalize(emb, dim=-1)

    def embed(self, audio_16k: np.ndarray) -> np.ndarray:
        """L2-normalized x-vector as a 1-D numpy array."""
        return self._embed(audio_16k).squeeze(0).cpu().numpy()

    def set_reference(self, audio_16k: np.ndarray) -> None:
        self._ref_emb = self._embed(audio_16k)

    def score(self, audio_16k: np.ndarray) -> Optional[float]:
        if self._ref_emb is None:
            return None
        return float((self._embed(audio_16k) * self._ref_emb).sum(dim=-1).item())


class UtmosScorer:
    def __init__(self, device: str = "cpu") -> None:
        import torch

        self._torch = torch
        self.device = device
        self.model = torch.hub.load(*UTMOS_HUB, trust_repo=True).to(device).eval()

    def score(self, audio_16k: np.ndarray) -> float:
        torch = self._torch
        wave = torch.from_numpy(audio_16k).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return float(self.model(wave, 16000).item())
