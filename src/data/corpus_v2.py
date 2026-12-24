"""Corpus v2 helpers for unlabeled audiobook clips (Issue #11, step 11c).

Each clip gets a manifest v2 row: the v1 VAD/QC fields, `clip_report` QC (bandwidth, LUFS,
DNSMOS), two ASR transcripts with their agreement (`inter_cer`), the narrator and a speaker
consistency score. No clip is dropped here: thresholds are picked later per training stage,
using `selection_table` and the 11b calibration (docs/CORPUS_V2.md).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.eval.metrics import utterance_edit_counts

# Narrator per YouTube video, from the section comments in configs/turkmen_youtube_sources.txt.
# yt-dlp names files `youtube_<id>.wav` (src/data/collect_media.py output template).
NARRATOR_BY_VIDEO = {
    "7G-MGumfkH0": "spk_batyr_caryyew",
    "eR-PeR6rlyY": "spk_batyr_caryyew",
    "SSSl-mzrHJs": "spk_batyr_caryyew",
    "89jXY4GPJq4": "spk_batyr_caryyew",
    "4jFaStJ-e3I": "spk_batyr_caryyew",
    "xmdHL11xHdw": "spk_setdar_abdyyew",
    "UOwbsF_i8xg": "spk_setdar_abdyyew",
    "NS2wlILQSLQ": "spk_setdar_abdyyew",
    "HInl3M-fBnQ": "spk_setdar_abdyyew",
}


def narrator_for(source_file: str) -> str:
    stem = source_file.rsplit(".", 1)[0]
    video_id = stem.split("_", 1)[1] if stem.startswith("youtube_") else stem
    return NARRATOR_BY_VIDEO.get(video_id, f"spk_yt_{video_id}")


def inter_cer(primary: str, secondary: str) -> Optional[float]:
    """CER of the second ASR against the primary transcript; None if there is no primary text."""
    if not primary:
        return None
    chars, _ = utterance_edit_counts(primary, secondary)
    return chars.errors / max(chars.ref_len, 1)


def centroid_similarity(clips: Iterable[Tuple[str, str, np.ndarray]]) -> Dict[str, float]:
    """Cosine similarity of each clip embedding to the mean embedding of its source.

    `clips` holds (clip_id, source, embedding). A low value marks a clip whose voice differs
    from the rest of its audiobook (intro, music, a second reader).
    """
    groups: Dict[str, List[Tuple[str, np.ndarray]]] = defaultdict(list)
    for clip_id, source, emb in clips:
        vec = np.asarray(emb, dtype=np.float64).ravel()
        groups[source].append((clip_id, vec / (np.linalg.norm(vec) + 1e-12)))
    sims: Dict[str, float] = {}
    for members in groups.values():
        centroid = np.mean([v for _, v in members], axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-12
        for clip_id, vec in members:
            sims[clip_id] = float(vec @ centroid)
    return sims


def _passes(row: Mapping, inter_max: float, dnsmos_min: Optional[float], min_spk_sim: float, require_fullband: bool) -> bool:
    inter = row.get("inter_cer")
    if inter is None or inter > inter_max:
        return False
    if dnsmos_min is not None and (row.get("dnsmos_ovrl") is None or row["dnsmos_ovrl"] < dnsmos_min):
        return False
    sim = row.get("spk_centroid_sim")
    if sim is None or sim < min_spk_sim:
        return False
    return not require_fullband or row.get("bandwidth_class") == "fullband"


def selection_table(
    rows: Sequence[Mapping],
    inter_thresholds: Sequence[float],
    dnsmos_min: Sequence[Optional[float]],
    min_spk_sim: float,
    require_fullband: bool = True,
) -> List[Dict[str, object]]:
    """Hours left for each (inter_cer threshold, DNSMOS OVRL minimum) pair. Missing scores fail."""
    total_hours = sum(r["duration_sec"] for r in rows) / 3600
    table = []
    for t in inter_thresholds:
        for d in dnsmos_min:
            kept = [r for r in rows if _passes(r, t, d, min_spk_sim, require_fullband)]
            table.append(
                {
                    "inter_max": t,
                    "dnsmos_min": d,
                    "min_spk_sim": min_spk_sim,
                    "clips": len(kept),
                    "hours": round(sum(r["duration_sec"] for r in kept) / 3600, 4),
                    "total_hours": round(total_hours, 4),
                }
            )
    return table


def manifest_v2_row(
    v1_row: Mapping,
    qc: Mapping,
    primary_raw: str,
    primary_norm: str,
    secondary_norm: str,
    turkmen_letters_only: bool,
) -> Dict[str, object]:
    """Merge the v1 manifest row, `clip_report` QC and ASR outputs into one v2 row."""
    duration = float(qc["duration_sec"])
    agreement = inter_cer(primary_norm, secondary_norm)
    return {
        "clip_id": v1_row["clip_id"],
        "audio_path": v1_row["audio_path"],
        "source_file": v1_row["source_file"],
        "speaker_id": narrator_for(v1_row["source_file"]),
        "v1_passed_qc": bool(v1_row.get("passed_qc")),
        "v1_reject_reason": v1_row.get("reject_reason") or "",
        **dict(qc),
        "text_asr_primary_raw": primary_raw,
        "text_asr_primary": primary_norm,
        "text_asr_secondary": secondary_norm,
        "inter_cer": None if agreement is None else round(agreement, 4),
        "chars_per_sec": round(len(primary_norm) / duration, 2) if duration > 0 else None,
        "turkmen_letters_only": turkmen_letters_only,
        "spk_centroid_sim": None,
    }


def percentiles(values: Iterable[Optional[float]], qs: Sequence[int] = (5, 25, 50, 75, 95)) -> Optional[Dict[str, float]]:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    out: Dict[str, float] = {f"p{q}": round(float(np.percentile(vals, q)), 4) for q in qs}
    out["n"] = len(vals)
    return out


REPORT_FIELDS = (
    "bandwidth_hz", "dnsmos_ovrl", "dnsmos_sig", "dnsmos_bak", "lufs",
    "snr_db", "inter_cer", "chars_per_sec", "spk_centroid_sim",
)


def corpus_report(
    rows: Sequence[Mapping],
    inter_thresholds: Sequence[float],
    dnsmos_min: Sequence[Optional[float]],
    spk_sim_levels: Sequence[float],
) -> Dict[str, object]:
    """Hours, per-narrator distributions and the filter grid for a list of manifest v2 rows."""
    speakers = sorted({r["speaker_id"] for r in rows})
    per_spk = {s: [r for r in rows if r["speaker_id"] == s] for s in speakers}
    return {
        "n_clips": len(rows),
        "audio_hours": round(sum(r["duration_sec"] for r in rows) / 3600, 3),
        "hours_by_speaker": {s: round(sum(r["duration_sec"] for r in rs) / 3600, 3) for s, rs in per_spk.items()},
        "fullband_fraction_by_speaker": {
            s: round(sum(r["bandwidth_class"] == "fullband" for r in rs) / len(rs), 4) for s, rs in per_spk.items()
        },
        "distributions_by_speaker": {
            field: {s: percentiles(r.get(field) for r in rs) for s, rs in per_spk.items()} for field in REPORT_FIELDS
        },
        "empty_primary": sum(1 for r in rows if not r["text_asr_primary"]),
        "non_turkmen_letters": sum(1 for r in rows if not r["turkmen_letters_only"]),
        "selection": {
            f"fullband={fb}": {
                f"spk_sim>={s}": selection_table(rows, inter_thresholds, dnsmos_min, min_spk_sim=s, require_fullband=fb)
                for s in spk_sim_levels
            }
            for fb in (True, False)
        },
    }
