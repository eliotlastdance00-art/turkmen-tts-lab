"""Pure scoring helpers for the Golden Eval (no model or GPU dependencies).

Corpus-level CER/WER = total edit errors / total reference length, so long sentences
weigh more than short ones. Confidence intervals come from a bootstrap over utterances
(2,000 resamples by default, as in arXiv 2612.07608).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import jiwer
import numpy as np


@dataclass(frozen=True)
class EditCounts:
    errors: int
    ref_len: int


def _counts(output) -> EditCounts:
    errors = output.substitutions + output.deletions + output.insertions
    ref_len = output.substitutions + output.deletions + output.hits
    return EditCounts(errors=int(errors), ref_len=int(ref_len))


def utterance_edit_counts(reference: str, hypothesis: str) -> Tuple[EditCounts, EditCounts]:
    """Return (char_counts, word_counts) for one normalized reference/hypothesis pair."""
    if not reference:
        raise ValueError("reference must not be empty")
    return _counts(jiwer.process_characters(reference, hypothesis)), _counts(jiwer.process_words(reference, hypothesis))


def corpus_rate(counts: Sequence[EditCounts]) -> float:
    total_ref = sum(c.ref_len for c in counts)
    if total_ref == 0:
        return float("nan")
    return sum(c.errors for c in counts) / total_ref


def bootstrap_ci(
    counts: Sequence[EditCounts],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap CI of the corpus-level rate, resampling whole utterances."""
    if not counts:
        return float("nan"), float("nan")
    errors = np.array([c.errors for c in counts], dtype=np.float64)
    ref_lens = np.array([c.ref_len for c in counts], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(counts), size=(n_resamples, len(counts)))
    rates = errors[idx].sum(axis=1) / np.maximum(ref_lens[idx].sum(axis=1), 1e-12)
    low, high = np.quantile(rates, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def rtf_summary(synth_secs: Sequence[float], audio_secs: Sequence[float]) -> Dict[str, float]:
    """Median is the headline RTF: it is not skewed by a slow first (warm-up) call."""
    rtfs: List[float] = [s / max(a, 1e-6) for s, a in zip(synth_secs, audio_secs)]
    if not rtfs:
        return {"median": float("nan"), "mean": float("nan")}
    return {"median": float(np.median(rtfs)), "mean": float(np.mean(rtfs))}
