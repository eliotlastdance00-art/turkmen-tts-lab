"""Build Golden Eval set v2 (0 GPU hours).

Sources:
1. The 10 fixed category sentences (`GOLDEN_CATEGORY_ITEMS`).
2. Common Voice Turkmen `test.tsv` (CC0, human-validated, many speakers). Sentences already in
   our training corpus and speakers already used for training (Tier A ids are `cv_<client_id[:8]>`)
   are removed, so the set measures unseen text and unseen voices.
3. Tier A rows of corpus v1 `val.csv` (human-checked text, but the two speakers appear in training).

Usage:
    python -m src.eval.build_eval_set --cv-tsv /path/cv/tk/test.tsv \
        --train-csv train.csv --val-csv val.csv --out data/eval/golden_eval_v2.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set

from src.eval.eval_set import GOLDEN_CATEGORY_ITEMS, EvalItem, write_eval_set
from src.text.turkmen_normalizer import TURKMEN_LOWER_LETTERS, TurkmenNormalizer, turkmen_lower

_NORM = TurkmenNormalizer()
SPEAKER_PREFIX_LEN = 8


def text_key(text: str) -> str:
    return _NORM.normalize_for_asr(text)


def has_only_turkmen_letters(text: str) -> bool:
    """False if any letter is outside the 30-letter Turkmen Latin alphabet.

    Catches Cyrillic look-alikes (е, о), foreign letters (c, q, ñ) and names, which the
    scoring normalizer would silently drop from the reference text.
    """
    return all(ch in TURKMEN_LOWER_LETTERS for ch in turkmen_lower(text) if ch.isalpha())


def select_cv_items(
    rows: Iterable[Dict[str, str]],
    exclude_texts: Set[str],
    exclude_speaker_prefixes: Set[str],
    n: int,
    max_per_speaker: int = 3,
    min_chars: int = 20,
    max_chars: int = 200,
    seed: int = 0,
) -> List[EvalItem]:
    candidates = []
    seen: Set[str] = set()
    for row in rows:
        sentence = (row.get("sentence") or "").strip()
        speaker = (row.get("client_id") or "")[:SPEAKER_PREFIX_LEN]
        key = text_key(sentence)
        if not (min_chars <= len(sentence) <= max_chars) or not has_only_turkmen_letters(sentence):
            continue
        if not key or key in seen or key in exclude_texts or speaker in exclude_speaker_prefixes:
            continue
        seen.add(key)
        candidates.append((speaker, sentence, row["path"]))

    random.Random(seed).shuffle(candidates)
    per_speaker: Counter = Counter()
    items: List[EvalItem] = []
    for speaker, sentence, path in candidates:
        if per_speaker[speaker] >= max_per_speaker:
            continue
        per_speaker[speaker] += 1
        items.append(
            EvalItem(
                id=f"cv_{len(items) + 1:04d}",
                category="cv_read",
                text=sentence,
                ref_audio=f"clips/{path}",
                speaker=speaker,
                source="cv",
            )
        )
        if len(items) >= n:
            break
    return items


def tier_a_val_items(rows: Iterable[Dict[str, str]]) -> List[EvalItem]:
    return [
        EvalItem(
            id=r["clip_id"],
            category="tierA_val",
            text=r["text"],
            ref_audio=r["audio_path"],
            speaker=r["speaker_id"],
            source="tierA_val",
        )
        for r in rows
        if r["tier"].startswith("tierA")
    ]


def _read_rows(path: Path, delimiter: str) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter, quoting=csv.QUOTE_NONE))


def _training_exclusions(train_rows: Sequence[Dict[str, str]]) -> tuple:
    texts = {text_key(r["text"]) for r in train_rows}
    speakers = {r["speaker_id"][3:] for r in train_rows if r["speaker_id"].startswith("cv_")}
    return texts, speakers


def bundle_for_kaggle(items: Sequence[EvalItem], cv_root: Path, bundle_dir: Path, dataset_id: str) -> int:
    """Copy the eval CSV and the referenced Common Voice clips into a folder ready for `kaggle datasets create`."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in items:
        if item.source != "cv" or not item.ref_audio:
            continue
        dst = bundle_dir / item.ref_audio
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cv_root / item.ref_audio, dst)
        copied += 1
    write_eval_set(items, bundle_dir / "golden_eval_v2.csv")
    meta = {"title": dataset_id.split("/")[-1], "id": dataset_id, "licenses": [{"name": "CC0-1.0"}]}
    (bundle_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Golden Eval set v2.")
    parser.add_argument("--cv-tsv", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/eval/golden_eval_v2.csv"))
    parser.add_argument("--n-cv", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bundle-dir", type=Path, default=None, help="Also build a Kaggle dataset folder here.")
    parser.add_argument("--dataset-id", default="eliotalderson00/tk-tts-golden-eval-v2")
    args = parser.parse_args()

    train_rows = _read_rows(args.train_csv, "|")
    exclude_texts, exclude_speakers = _training_exclusions(train_rows)
    cv_items = select_cv_items(_read_rows(args.cv_tsv, "\t"), exclude_texts, exclude_speakers, n=args.n_cv, seed=args.seed)
    val_items = tier_a_val_items(_read_rows(args.val_csv, "|"))

    items = list(GOLDEN_CATEGORY_ITEMS) + cv_items + val_items
    write_eval_set(items, args.out)
    print(
        f"Wrote {len(items)} items -> {args.out} "
        f"(golden={len(GOLDEN_CATEGORY_ITEMS)}, cv={len(cv_items)} from {len({i.speaker for i in cv_items})} speakers, "
        f"tierA_val={len(val_items)}; excluded {len(exclude_speakers)} training CV speakers)"
    )
    if args.bundle_dir:
        # CV test.tsv sits next to the clips/ folder in the Common Voice release
        copied = bundle_for_kaggle(items, args.cv_tsv.parent, args.bundle_dir, args.dataset_id)
        print(f"Bundled {copied} CV clips -> {args.bundle_dir}")


if __name__ == "__main__":
    main()
