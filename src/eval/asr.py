"""Turkmen round-trip ASR used to score TTS output and real recordings."""

from __future__ import annotations

import numpy as np

DEFAULT_ASR_MODEL = "Pirnazar/whisper-large-v3-turbo-turkmen-ct2"


class TurkmenASR:
    """faster-whisper (CTranslate2) with a transformers fallback when CUDA ct2 libs are missing."""

    def __init__(self, model_id: str = DEFAULT_ASR_MODEL, device: str = "auto") -> None:
        self.model_id = model_id
        self.device = device
        self._backend = None

    def _load(self) -> None:
        import torch

        use_cuda = self.device == "cuda" or (self.device == "auto" and torch.cuda.is_available())
        if not use_cuda:
            from faster_whisper import WhisperModel

            self._backend = ("ct2", WhisperModel(self.model_id, device="cpu", compute_type="int8"))
            return
        try:
            from faster_whisper import WhisperModel

            model = WhisperModel(self.model_id, device="cuda", compute_type="float16")
            # Probe on 0.5 s of silence to catch a missing libcublas early
            list(model.transcribe(np.zeros(8000, dtype=np.float32), language="tk")[0])
            self._backend = ("ct2", model)
        except Exception as exc:
            print(f"[ASR] CUDA faster-whisper unavailable ({exc}); using transformers Whisper.")
            from transformers import pipeline

            hf_id = self.model_id[:-4] if self.model_id.endswith("-ct2") else self.model_id
            pipe = pipeline(
                "automatic-speech-recognition",
                model=hf_id,
                device=0 if torch.cuda.is_available() else -1,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            self._backend = ("hf", pipe)

    def transcribe(self, audio_16k: np.ndarray) -> str:
        if self._backend is None:
            self._load()
        kind, engine = self._backend
        if kind == "ct2":
            segments, _ = engine.transcribe(audio_16k, language="tk", beam_size=5)
            return " ".join(s.text.strip() for s in segments).strip()
        out = engine({"raw": audio_16k, "sampling_rate": 16000}, generate_kwargs={"language": "turkmen", "task": "transcribe"})
        return str(out.get("text", "")).strip()


class CtcASR:
    """Wav2Vec2/MMS CTC model with greedy decoding.

    `facebook/mms-1b-all` needs `target_lang="tuk-script_latin"` (adapter name on the Hub);
    fine-tuned checkpoints such as `Pirnazar/mms-1b-turkmen` load without it.
    """

    def __init__(self, model_id: str, target_lang: str | None = None, device: str = "auto") -> None:
        self.model_id = model_id
        self.target_lang = target_lang
        self.device = device
        self._loaded = None

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        device = "cuda" if self.device == "auto" and torch.cuda.is_available() else ("cpu" if self.device == "auto" else self.device)
        kwargs = {"target_lang": self.target_lang, "ignore_mismatched_sizes": True} if self.target_lang else {}
        processor = AutoProcessor.from_pretrained(self.model_id, **({"target_lang": self.target_lang} if self.target_lang else {}))
        model = AutoModelForCTC.from_pretrained(self.model_id, **kwargs).to(device).eval()
        self._loaded = (torch, processor, model, device)

    def transcribe(self, audio_16k: np.ndarray) -> str:
        if self._loaded is None:
            self._load()
        torch, processor, model, device = self._loaded
        inputs = processor(audio_16k, sampling_rate=16000, return_tensors="pt").to(device)
        # Some checkpoints (e.g. Pirnazar/mms-1b-turkmen, an FP16 export) load as half precision:
        # float inputs must match the model dtype or conv1d raises a dtype mismatch.
        inputs = {k: (v.to(model.dtype) if v.is_floating_point() else v) for k, v in inputs.items()}
        with torch.no_grad():
            ids = torch.argmax(model(**inputs).logits, dim=-1)
        return str(processor.batch_decode(ids)[0]).strip()
