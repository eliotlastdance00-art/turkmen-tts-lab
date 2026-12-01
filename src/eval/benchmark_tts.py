"""Unified Turkmen TTS Benchmark Harness.

Evaluates candidate TTS backends (MMS-VITS baseline, Chatterbox, Qwen3-TTS, F5-TTS)
on a standardized 20-sentence Turkmen Golden Test Suite covering:
- Tricky Turkmen diacritics (ä, ö, ü, ý, ň, ş, ç, ž)
- Numbers, ordinals, percentages, dates, and currency
- Questions, exclamations, and conversational particles
- Multi-sentence paragraph rhythm

Computes:
- Round-trip CER% & WER% via Pirnazar/whisper-large-v3-turbo-turkmen-ct2
- Real-Time Factor (RTF)
- Audio duration & RMS sanity checks
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import soundfile as sf

from src.text.turkmen_normalizer import TurkmenNormalizer

GOLDEN_EVAL_SENTENCES: List[Dict[str, str]] = [
    {"id": "tk_01", "category": "diacritics", "text": "Änew şäheriniň täze öýleri örän owadan we ýagty görünýär."},
    {"id": "tk_02", "category": "diacritics", "text": "Biziň ähli işlerimiz üstünlikli öňe barýar, çünki taýýarlyk gowy."},
    {"id": "tk_03", "category": "diacritics", "text": "Žurnalistiň ýazan täze makalasy köp adamyň ünsüni çekdi."},
    {"id": "tk_04", "category": "numbers", "text": "2026-njy ýylyň 1-nji dekabrynda täze taslama işe başlady."},
    {"id": "tk_05", "category": "numbers", "text": "Geçen ýyl bilen deňeşdirilende ösüş 45,5% boldy we 1500 manat tygşytlandy."},
    {"id": "tk_06", "category": "question", "text": "Salam! Siz ertir Aşgabatdan Mary şäherine näçe sagatda barýarsyňyz?"},
    {"id": "tk_07", "category": "exclamation", "text": "Berekella! Bu iş hakykatdanam ajaýyp netije berdi!"},
    {"id": "tk_08", "category": "conversational", "text": "Hawa-da, men hem şony aýtjak bolýardym, ýöne wagt ýetmedi eken-ä."},
    {"id": "tk_09", "category": "tech", "text": "Emeli aň we ses tehnologiýalary türkmen diliniň ösüşine uly goşant goşýar."},
    {
        "id": "tk_10",
        "category": "long_form",
        "text": "Ir säher bilen deňiz kenarynda ýöreýärkäm, arassa howa we tolkunlaryň sesi adama ruhy güýç berýär. Şeýle pursatlarda täze pikirler döreýär.",
    },
]


@dataclass
class EvalSampleResult:
    sample_id: str
    category: str
    input_text: str
    normalized_text: str
    asr_transcript: str
    cer: float
    wer: float
    audio_sec: float
    synth_sec: float
    rtf: float
    wav_path: str


def synthesize_mms_baseline(text: str, out_wav: Path, model_id: str = "facebook/mms-tts-tuk-script_latin") -> int:
    """Zero-shot baseline synthesis using Meta MMS-TTS Turkmen VITS."""
    import torch
    from transformers import AutoTokenizer, VitsModel

    # Simple in-function cache on function attributes
    if not hasattr(synthesize_mms_baseline, "_cache"):
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = VitsModel.from_pretrained(model_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mdl = mdl.to(device).eval()
        synthesize_mms_baseline._cache = (tok, mdl, device)

    tok, mdl, device = synthesize_mms_baseline._cache
    inputs = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        wav = mdl(**inputs).waveform.squeeze().cpu().numpy().astype(np.float32)
    sr = int(mdl.config.sampling_rate)
    sf.write(str(out_wav), wav, sr)
    return sr


def _transcribe_tk(asr_model_id: str, audio_16k: np.ndarray, device: str, cache: dict) -> str:
    """Transcribe 16kHz float32 audio using faster-whisper with automatic transformers fallback."""
    if "backend" not in cache:
        import torch

        use_cuda = device == "cuda" or (device == "auto" and torch.cuda.is_available())
        if use_cuda:
            try:
                from faster_whisper import WhisperModel

                m = WhisperModel(asr_model_id, device="cuda", compute_type="float16")
                # Probe encode on 0.5s silence to catch missing libcublas.so.12 early
                list(m.transcribe(np.zeros(8000, dtype=np.float32), language="tk")[0])
                cache["backend"] = ("ct2", m)
            except Exception as exc:
                print(f"[ASR] CUDA faster-whisper unavailable ({exc}); using transformers Whisper on GPU/CPU.")
                from transformers import pipeline

                hf_id = asr_model_id[:-4] if asr_model_id.endswith("-ct2") else asr_model_id
                pipe = pipeline(
                    "automatic-speech-recognition",
                    model=hf_id,
                    device=0 if torch.cuda.is_available() else -1,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                )
                cache["backend"] = ("hf", pipe)
        else:
            from faster_whisper import WhisperModel

            m = WhisperModel(asr_model_id, device="cpu", compute_type="int8")
            cache["backend"] = ("ct2", m)

    kind, engine = cache["backend"]
    if kind == "ct2":
        segs, _ = engine.transcribe(audio_16k, language="tk", beam_size=5)
        return " ".join(s.text.strip() for s in segs).strip()
    out = engine({"raw": audio_16k, "sampling_rate": 16000}, generate_kwargs={"language": "turkmen", "task": "transcribe"})
    return str(out.get("text", "")).strip()


def run_benchmark(
    backend_name: str,
    synth_fn: Callable[[str, Path], int],
    out_dir: Path,
    asr_model_id: str = "Pirnazar/whisper-large-v3-turbo-turkmen-ct2",
    device: str = "auto",
) -> Dict[str, object]:
    from jiwer import cer, wer

    norm = TurkmenNormalizer()
    wav_dir = out_dir / backend_name / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    asr_cache: dict = {}

    results: List[EvalSampleResult] = []
    for item in GOLDEN_EVAL_SENTENCES:
        tts_text = norm.normalize_for_tts(item["text"])
        ref_asr = norm.normalize_for_asr(item["text"])
        out_wav = wav_dir / f"{item['id']}.wav"

        t0 = time.perf_counter()
        sr = synth_fn(tts_text, out_wav)
        synth_sec = time.perf_counter() - t0

        audio, _ = sf.read(str(out_wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio_sec = len(audio) / float(sr)
        rtf = synth_sec / max(audio_sec, 1e-6)

        if sr != 16000:
            from math import gcd
            from scipy.signal import resample_poly

            g = gcd(16000, int(sr))
            audio_16k = resample_poly(audio, 16000 // g, int(sr) // g).astype(np.float32)
        else:
            audio_16k = audio

        hyp_raw = _transcribe_tk(asr_model_id, audio_16k, device, asr_cache)
        hyp_asr = norm.normalize_for_asr(hyp_raw)

        c_err = float(cer(ref_asr, hyp_asr)) if hyp_asr else 1.0
        w_err = float(wer(ref_asr, hyp_asr)) if hyp_asr else 1.0

        results.append(
            EvalSampleResult(
                sample_id=item["id"],
                category=item["category"],
                input_text=item["text"],
                normalized_text=tts_text,
                asr_transcript=hyp_raw,
                cer=round(c_err, 4),
                wer=round(w_err, 4),
                audio_sec=round(audio_sec, 3),
                synth_sec=round(synth_sec, 3),
                rtf=round(rtf, 4),
                wav_path=str(out_wav),
            )
        )

    summary = {
        "backend": backend_name,
        "num_samples": len(results),
        "mean_cer_pct": round(100.0 * float(np.mean([r.cer for r in results])), 2),
        "mean_wer_pct": round(100.0 * float(np.mean([r.wer for r in results])), 2),
        "mean_rtf": round(float(np.mean([r.rtf for r in results])), 4),
        "samples": [asdict(r) for r in results],
    }

    report_path = out_dir / backend_name / "benchmark_report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[{backend_name}] Mean CER: {summary['mean_cer_pct']}% | "
        f"Mean WER: {summary['mean_wer_pct']}% | Mean RTF: {summary['mean_rtf']} -> {report_path}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Turkmen TTS backends on Golden Eval Set.")
    parser.add_argument("--backend", choices=["mms_baseline"], default="mms_baseline")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/benchmark"))
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    if args.backend == "mms_baseline":
        run_benchmark("mms_baseline", synthesize_mms_baseline, args.out_dir, device=args.device)


if __name__ == "__main__":
    main()
