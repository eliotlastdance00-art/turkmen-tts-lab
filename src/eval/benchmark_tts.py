"""Unified Turkmen TTS Benchmark Harness (Golden Eval v2).

Evaluates TTS backends (MMS-VITS, Chatterbox, Qwen3-TTS, F5-TTS) on the Golden Eval set:
the 10 fixed category sentences (diacritics, numbers, question, exclamation, conversational,
tech, long-form) plus, when given, held-out read sentences (`src/eval/build_eval_set.py`).

Reports per source group and overall:
- Corpus-level CER% / WER% with bootstrap 95% CI (round-trip Turkmen ASR)
- RTF median (a warm-up call runs before timing) and mean
- Speaker similarity to the voice prompt (optional) and UTMOS (optional, auxiliary)

`run_asr_floor` scores real human recordings with the same ASR: the floor no TTS can beat.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from src.eval.asr import DEFAULT_ASR_MODEL, TurkmenASR
from src.eval.audio_io import load_mono, resample
from src.eval.eval_set import GOLDEN_CATEGORY_ITEMS, EvalItem, load_eval_set
from src.eval.metrics import utterance_edit_counts
from src.eval.summary import SampleResult, summarize
from src.text.turkmen_normalizer import TurkmenNormalizer

SynthFn = Callable[[str, Path], int]

# Backward-compatible view used by older notebooks.
GOLDEN_EVAL_SENTENCES: List[Dict[str, str]] = [
    {"id": i.id, "category": i.category, "text": i.text} for i in GOLDEN_CATEGORY_ITEMS
]


def synthesize_mms_baseline(text: str, out_wav: Path, model_id: str = "facebook/mms-tts-tuk-script_latin") -> int:
    """Zero-shot baseline synthesis using Meta MMS-TTS Turkmen VITS."""
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoTokenizer, VitsModel

    if not hasattr(synthesize_mms_baseline, "_cache"):
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = VitsModel.from_pretrained(model_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        synthesize_mms_baseline._cache = (tok, mdl.to(device).eval(), device)

    tok, mdl, device = synthesize_mms_baseline._cache
    inputs = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        wav = mdl(**inputs).waveform.squeeze().cpu().numpy().astype(np.float32)
    sr = int(mdl.config.sampling_rate)
    sf.write(str(out_wav), wav, sr)
    return sr


class _Scorer:
    """Turns one audio clip + its eval item into a SampleResult."""

    def __init__(self, asr, sim=None, utmos=None) -> None:
        self.norm = TurkmenNormalizer()
        self.asr = asr
        self.sim = sim
        self.utmos = utmos

    def score(self, item: EvalItem, wav_path: Path, synth_sec: Optional[float]) -> SampleResult:
        audio, sr = load_mono(wav_path)
        audio_16k = resample(audio, sr)
        reference = self.norm.normalize_for_asr(item.text)
        hypothesis_raw = self.asr.transcribe(audio_16k)
        chars, words = utterance_edit_counts(reference, self.norm.normalize_for_asr(hypothesis_raw))
        return SampleResult(
            sample_id=item.id,
            category=item.category,
            source=item.source,
            input_text=item.text,
            reference=reference,
            asr_transcript=hypothesis_raw,
            char_errors=chars.errors,
            char_ref_len=chars.ref_len,
            word_errors=words.errors,
            word_ref_len=words.ref_len,
            audio_sec=round(len(audio) / float(sr), 3),
            synth_sec=None if synth_sec is None else round(synth_sec, 3),
            sim=None if self.sim is None else self.sim.score(audio_16k),
            utmos=None if self.utmos is None else self.utmos.score(audio_16k),
            wav_path=str(wav_path),
        )


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _build_scorer(asr, asr_model_id: str, device: str, sim_ref_wav: Optional[Path], with_utmos: bool) -> _Scorer:
    asr = asr or TurkmenASR(asr_model_id, device=device)
    sim = None
    utmos = None
    if sim_ref_wav is not None or with_utmos:
        torch_device = _resolve_device(device)
        if sim_ref_wav is not None:
            from src.eval.audio_scorers import SpeakerSimilarity

            sim = SpeakerSimilarity(device=torch_device)
            ref_audio, ref_sr = load_mono(sim_ref_wav)
            sim.set_reference(resample(ref_audio, ref_sr))
        if with_utmos:
            from src.eval.audio_scorers import UtmosScorer

            utmos = UtmosScorer(device=torch_device)
    return _Scorer(asr, sim=sim, utmos=utmos)


def _write_report(summary: Dict[str, object], out_dir: Path, backend: str) -> Dict[str, object]:
    report_path = out_dir / backend / "benchmark_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    o = summary["overall"]
    print(
        f"[{backend}] n={o['n']} CER {o['cer_pct']}% {o['cer_ci95_pct']} | WER {o['wer_pct']}% {o['wer_ci95_pct']} | "
        f"RTF median {o['rtf_median']} | SIM {o['sim_mean']} | UTMOS {o['utmos_mean']} -> {report_path}"
    )
    return summary


def run_benchmark(
    backend_name: str,
    synth_fn: SynthFn,
    out_dir: Path,
    asr_model_id: str = DEFAULT_ASR_MODEL,
    device: str = "auto",
    items: Optional[Sequence[EvalItem]] = None,
    sim_ref_wav: Optional[Path] = None,
    with_utmos: bool = False,
    warmup: bool = True,
    asr=None,
) -> Dict[str, object]:
    """Synthesize every eval item, then score it. `synth_fn(text, out_wav) -> sample_rate`."""
    items = list(items or GOLDEN_CATEGORY_ITEMS)
    norm = TurkmenNormalizer()
    scorer = _build_scorer(asr, asr_model_id, device, sim_ref_wav, with_utmos)
    wav_dir = out_dir / backend_name / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    if warmup:
        with tempfile.TemporaryDirectory() as tmp:
            synth_fn(norm.normalize_for_tts("Salam, bu gyzdyryş synagy."), Path(tmp) / "warmup.wav")

    samples: List[SampleResult] = []
    for item in items:
        out_wav = wav_dir / f"{item.id}.wav"
        t0 = time.perf_counter()
        synth_fn(norm.normalize_for_tts(item.text), out_wav)
        samples.append(scorer.score(item, out_wav, synth_sec=time.perf_counter() - t0))

    return _write_report(summarize(backend_name, samples), out_dir, backend_name)


def run_asr_floor(
    items: Sequence[EvalItem],
    audio_root: Path,
    out_dir: Path,
    asr_model_id: str = DEFAULT_ASR_MODEL,
    device: str = "auto",
    with_utmos: bool = False,
    asr=None,
    backend_name: str = "asr_floor_real_recordings",
) -> Dict[str, object]:
    """Score real recordings (items with `ref_audio`) with the same ASR and normalizer."""
    scorer = _build_scorer(asr, asr_model_id, device, sim_ref_wav=None, with_utmos=with_utmos)
    samples = [scorer.score(item, audio_root / item.ref_audio, synth_sec=None) for item in items if item.ref_audio]
    return _write_report(summarize(backend_name, samples), out_dir, backend_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Turkmen TTS backends on the Golden Eval set.")
    parser.add_argument("--backend", choices=["mms_baseline"], default="mms_baseline")
    parser.add_argument("--eval-csv", type=Path, default=None, help="Golden Eval v2 CSV; default: 10 category sentences.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/benchmark"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--utmos", action="store_true")
    args = parser.parse_args()

    items = load_eval_set(args.eval_csv) if args.eval_csv else None
    if args.backend == "mms_baseline":
        run_benchmark("mms_baseline", synthesize_mms_baseline, args.out_dir, device=args.device, items=items, with_utmos=args.utmos)


if __name__ == "__main__":
    main()
