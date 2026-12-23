"""Golden Eval set: the 10 fixed category sentences plus held-out read sentences.

An eval item may carry a real human recording (`ref_audio`). Those recordings are used to
measure the ASR floor: the CER the ASR gets on real speech, which no TTS can beat.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class EvalItem:
    id: str
    category: str
    text: str
    ref_audio: Optional[str] = None
    speaker: Optional[str] = None
    source: str = "golden"


GOLDEN_CATEGORY_ITEMS: tuple = (
    EvalItem("tk_01", "diacritics", "Änew şäheriniň täze öýleri örän owadan we ýagty görünýär."),
    EvalItem("tk_02", "diacritics", "Biziň ähli işlerimiz üstünlikli öňe barýar, çünki taýýarlyk gowy."),
    EvalItem("tk_03", "diacritics", "Žurnalistiň ýazan täze makalasy köp adamyň ünsüni çekdi."),
    EvalItem("tk_04", "numbers", "2026-njy ýylyň 1-nji dekabrynda täze taslama işe başlady."),
    EvalItem("tk_05", "numbers", "Geçen ýyl bilen deňeşdirilende ösüş 45,5% boldy we 1500 manat tygşytlandy."),
    EvalItem("tk_06", "question", "Salam! Siz ertir Aşgabatdan Mary şäherine näçe sagatda barýarsyňyz?"),
    EvalItem("tk_07", "exclamation", "Berekella! Bu iş hakykatdanam ajaýyp netije berdi!"),
    EvalItem("tk_08", "conversational", "Hawa-da, men hem şony aýtjak bolýardym, ýöne wagt ýetmedi eken-ä."),
    EvalItem("tk_09", "tech", "Emeli aň we ses tehnologiýalary türkmen diliniň ösüşine uly goşant goşýar."),
    EvalItem(
        "tk_10",
        "long_form",
        "Ir säher bilen deňiz kenarynda ýöreýärkäm, arassa howa we tolkunlaryň sesi adama ruhy güýç berýär. "
        "Şeýle pursatlarda täze pikirler döreýär.",
    ),
)

_COLUMNS = [f.name for f in fields(EvalItem)]


def write_eval_set(items: Sequence[EvalItem], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_COLUMNS, delimiter="|")
        writer.writeheader()
        for item in items:
            row = {k: ("" if v is None else v) for k, v in asdict(item).items()}
            writer.writerow(row)


def load_eval_set(csv_path: Path) -> List[EvalItem]:
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="|"))
    return [
        EvalItem(
            id=r["id"],
            category=r["category"],
            text=r["text"],
            ref_audio=r.get("ref_audio") or None,
            speaker=r.get("speaker") or None,
            source=r.get("source") or "golden",
        )
        for r in rows
    ]
