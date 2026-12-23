"""Calibrate the dual-ASR agreement filter on clips whose human transcript is known.

For unlabeled audio (YouTube audiobooks), the primary ASR transcript becomes the training
text. A clip is kept only if a second ASR agrees with it (`inter_cer <= threshold`).
On clips with a human transcript we can measure what each threshold buys:
- `kept_fraction`: how much data survives
- `kept_label_cer`: the real error of the primary transcript on the kept clips
- `bad_rejected`: share of clearly wrong labels (primary CER > `bad_cer`) that are dropped
All texts must already be normalized with `TurkmenNormalizer.normalize_for_asr`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from src.eval.metrics import utterance_edit_counts


@dataclass(frozen=True)
class ClipTranscripts:
    clip_id: str
    source: str
    reference: str
    primary: str
    secondary: str


def _cer(reference: str, hypothesis: str) -> float:
    if not reference:
        return 1.0
    chars, _ = utterance_edit_counts(reference, hypothesis)
    return chars.errors / max(chars.ref_len, 1)


def score_clip(clip: ClipTranscripts) -> Dict[str, object]:
    return {
        "clip_id": clip.clip_id,
        "source": clip.source,
        "ref_len": len(clip.reference),
        "primary_cer": _cer(clip.reference, clip.primary),
        "secondary_cer": _cer(clip.reference, clip.secondary),
        "inter_cer": _cer(clip.primary, clip.secondary),
    }


def threshold_table(
    rows: Sequence[Dict[str, float]],
    thresholds: Sequence[float],
    bad_cer: float = 0.15,
) -> List[Dict[str, Optional[float]]]:
    total = len(rows)
    bad = [r for r in rows if r["primary_cer"] > bad_cer]
    table = []
    for t in thresholds:
        kept = [r for r in rows if r["inter_cer"] <= t]
        kept_ref = sum(r["ref_len"] for r in kept)
        kept_errors = sum(r["primary_cer"] * r["ref_len"] for r in kept)
        table.append(
            {
                "threshold": t,
                "kept_fraction": len(kept) / total if total else None,
                "kept_label_cer": kept_errors / kept_ref if kept_ref else None,
                "bad_rejected": (sum(1 for r in bad if r["inter_cer"] > t) / len(bad)) if bad else None,
            }
        )
    return table
