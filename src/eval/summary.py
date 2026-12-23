"""Per-sample results and the benchmark summary (pure, no model dependencies)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.eval.metrics import EditCounts, bootstrap_ci, corpus_rate, rtf_summary


@dataclass(frozen=True)
class SampleResult:
    sample_id: str
    category: str
    source: str
    input_text: str
    reference: str
    asr_transcript: str
    char_errors: int
    char_ref_len: int
    word_errors: int
    word_ref_len: int
    audio_sec: float
    synth_sec: Optional[float]
    sim: Optional[float]
    utmos: Optional[float]
    wav_path: str

    @property
    def cer(self) -> float:
        return self.char_errors / max(self.char_ref_len, 1)

    @property
    def wer(self) -> float:
        return self.word_errors / max(self.word_ref_len, 1)


def _pct(x: float) -> float:
    return round(100.0 * x, 2)


def _mean_or_none(values: Sequence[Optional[float]]) -> Optional[float]:
    present = [v for v in values if v is not None]
    return round(float(np.mean(present)), 4) if present else None


def _group_stats(samples: Sequence[SampleResult], n_resamples: int, seed: int) -> Dict[str, object]:
    chars = [EditCounts(s.char_errors, s.char_ref_len) for s in samples]
    words = [EditCounts(s.word_errors, s.word_ref_len) for s in samples]
    timed = [s for s in samples if s.synth_sec is not None]
    rtf = rtf_summary([s.synth_sec for s in timed], [s.audio_sec for s in timed]) if timed else None
    return {
        "n": len(samples),
        "cer_pct": _pct(corpus_rate(chars)),
        "cer_ci95_pct": [_pct(v) for v in bootstrap_ci(chars, n_resamples=n_resamples, seed=seed)],
        "wer_pct": _pct(corpus_rate(words)),
        "wer_ci95_pct": [_pct(v) for v in bootstrap_ci(words, n_resamples=n_resamples, seed=seed)],
        "rtf_median": round(rtf["median"], 4) if rtf else None,
        "rtf_mean": round(rtf["mean"], 4) if rtf else None,
        "sim_mean": _mean_or_none([s.sim for s in samples]),
        "utmos_mean": _mean_or_none([s.utmos for s in samples]),
    }


def summarize(backend: str, samples: Sequence[SampleResult], n_resamples: int = 2000, seed: int = 0) -> Dict[str, object]:
    by_source: Dict[str, List[SampleResult]] = defaultdict(list)
    for s in samples:
        by_source[s.source].append(s)
    return {
        "backend": backend,
        "overall": _group_stats(samples, n_resamples, seed),
        "by_source": {src: _group_stats(group, n_resamples, seed) for src, group in sorted(by_source.items())},
        # Mean of per-utterance CER, the metric used by eval v1 reports (kept for comparison only).
        "legacy_mean_cer_pct": _pct(float(np.mean([s.cer for s in samples]))) if samples else None,
        "samples": [{**asdict(s), "cer": round(s.cer, 4), "wer": round(s.wer, 4)} for s in samples],
    }
