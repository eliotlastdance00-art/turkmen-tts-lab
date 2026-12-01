"""Turkmen (Türkmençe) text and number normalizer for TTS training and ASR evaluation.

Handles:
- Unicode NFC normalization and Turkmen Latin orthography (30 letters: a-z + ä, ç, ň, ö, ş, ü, ý, ž)
- Common Cyrillic/Turkish/encoding slipups (e.g., Turkish ı/ğ/ş or ş/ç/ä/ö/ü normalization)
- Cardinal numbers, ordinals (e.g. 1-nji, 2026-njy), percentages, decimals, and common abbreviations
- Two modes:
  * normalize_for_tts(): preserves sentence punctuation (. , ? ! : ;) for natural prosody
  * normalize_for_asr(): strips punctuation and lowercases cleanly for CER/WER scoring
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict

TURKMEN_LOWER_LETTERS = set("abçdeäfghijžklmnňoöprsştuüwyýz")
TURKMEN_PUNCTUATION = set(".,?!:;-\"'() ")

ONES = {
    0: "nol",
    1: "bir",
    2: "iki",
    3: "üç",
    4: "dört",
    5: "bäş",
    6: "alty",
    7: "ýedi",
    8: "sekiz",
    9: "dokuz",
}

TENS = {
    10: "on",
    20: "ýigrimi",
    30: "otuz",
    40: "kyrk",
    50: "elli",
    60: "altmyş",
    70: "ýetmiş",
    80: "segsen",
    90: "togsan",
}

SCALES = [
    (1_000_000_000, "milliard"),
    (1_000_000, "million"),
    (1_000, "müň"),
]

ABBREVIATIONS: Dict[str, str] = {
    "mln": "million",
    "mlrd": "milliard",
    "kg": "kilogram",
    "km": "kilometr",
    "sm": "santimetr",
    "mm": "millimetr",
    "sag.": "sagat",
    "min.": "minut",
    "sek.": "sekunt",
    "tmt": "manat",
    "TMT": "manat",
    "g.": "gram",
    "l.": "litr",
    "ý.": "ýyl",
    "ş.": "şäher",
}


def turkmen_lower(text: str) -> str:
    """Locale-safe lowercase for Turkmen Latin."""
    text = unicodedata.normalize("NFC", text)
    # In Turkmen, 'I' -> 'i', 'İ' -> 'i' (standard Latin i), 'Y' -> 'y', 'Ý' -> 'ý'
    text = text.replace("I", "i").replace("İ", "i")
    return text.lower()


def int_to_turkmen_words(n: int) -> str:
    """Convert an integer (-999_999_999_999 .. 999_999_999_999) into spoken Turkmen words."""
    if n < 0:
        return f"minus {int_to_turkmen_words(-n)}"
    if n == 0:
        return ONES[0]

    parts: list[str] = []

    for scale_val, scale_name in SCALES:
        if n >= scale_val:
            qty = n // scale_val
            n %= scale_val
            if qty == 1 and scale_val == 1_000:
                parts.append(scale_name)
            else:
                parts.append(f"{int_to_turkmen_words(qty)} {scale_name}")

    if n >= 100:
        hundreds = n // 100
        n %= 100
        if hundreds == 1:
            parts.append("ýüz")
        else:
            parts.append(f"{ONES[hundreds]} ýüz")

    if n >= 10:
        tens_val = (n // 10) * 10
        parts.append(TENS[tens_val])
        n %= 10

    if n > 0:
        parts.append(ONES[n])

    return " ".join(parts)


def ordinal_suffix_turkmen(word: str) -> str:
    """Append proper Turkmen ordinal suffix (-njy/-nji/-unjy/-ünji/-ynjy/-inji) to a number word."""
    last_char = word[-1]
    vowels_front = set("eäiöü")
    vowels_back = set("aoy u".replace(" ", ""))

    # Find last vowel for vowel harmony
    last_vowel = "a"
    for ch in reversed(word):
        if ch in vowels_front or ch in vowels_back:
            last_vowel = ch
            break

    ends_with_vowel = last_char in (vowels_front | vowels_back)
    if ends_with_vowel:
        if last_vowel in ("ö", "ü", "e", "ä", "i"):
            return f"{word}nji"
        return f"{word}njy"
    else:
        if last_vowel in ("ö", "ü"):
            return f"{word}ünji"
        if last_vowel in ("o", "u"):
            return f"{word}unjy"
        if last_vowel in ("e", "ä", "i"):
            return f"{word}nji" if last_char == "t" else f"{word}inji"
        return f"{word}ynjy"


def _int_to_ordinal_words(n: int) -> str:
    base = int_to_turkmen_words(n)
    tokens = base.split()
    last = tokens[-1]
    # Special phonetic stem rules: dört -> dördünji, alty -> altynjy, ýedi -> ýedinji, iki -> ikinji
    if last == "dört":
        tokens[-1] = "dördünji"
    elif last == "bir":
        tokens[-1] = "birinji"
    elif last == "üç":
        tokens[-1] = "üçünji"
    elif last == "bäş":
        tokens[-1] = "bäşinji"
    elif last == "sekiz":
        tokens[-1] = "sekizinji"
    elif last == "dokuz":
        tokens[-1] = "dokuzynjy"
    elif last == "on":
        tokens[-1] = "onunjy"
    elif last == "ýüz":
        tokens[-1] = "ýüzünji"
    elif last == "müň":
        tokens[-1] = "müňünji"
    else:
        tokens[-1] = ordinal_suffix_turkmen(last)
    return " ".join(tokens)


class TurkmenNormalizer:
    """Text normalizer tailored for Turkmen TTS and ASR."""

    _ORDINAL_RE = re.compile(r"\b(\d+)-(?:njy|nji|unjy|ünji|ynjy|inji)\b", re.IGNORECASE)
    _PERCENT_RE = re.compile(r"(?:%(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)%)")
    _DECIMAL_RE = re.compile(r"\b(\d+)[.,](\d+)\b")
    _INT_RE = re.compile(r"\b\d+\b")
    _WHITESPACE_RE = re.compile(r"\s+")

    def expand_numbers_and_symbols(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        # Normalize typographic dashes and quotes
        text = text.replace("–", "-").replace("—", "-").replace("“", '"').replace("”", '"').replace("’", "'")
        # Map stray Turkish chars if any occur in web crawls
        text = text.replace("ğ", "g").replace("Ğ", "G").replace("ı", "y")

        # Currency shortcuts
        text = re.sub(r"\$(\d+(?:[.,]\d+)?)", r"\1 dollar", text)

        # Abbreviations (whole token match)
        for abbr, full in ABBREVIATIONS.items():
            pattern = re.compile(rf"(?<!\w){re.escape(abbr)}(?!\w)")
            text = pattern.sub(full, text)

        # Ordinals: 2026-njy -> iki müň ýigrimi altynjy
        text = self._ORDINAL_RE.sub(lambda m: _int_to_ordinal_words(int(m.group(1))), text)

        # Percentages: 45% or 45,5% -> kyrk bäş göterim
        def _replace_pct(m: re.Match) -> str:
            num_str = m.group(1) or m.group(2)
            spoken = self._decimal_or_int_to_words(num_str)
            return f"{spoken} göterim"

        text = self._PERCENT_RE.sub(_replace_pct, text)

        # Decimals: 12,5 or 12.5
        text = self._DECIMAL_RE.sub(lambda m: self._decimal_or_int_to_words(f"{m.group(1)}.{m.group(2)}"), text)

        # Remaining integers
        text = self._INT_RE.sub(lambda m: int_to_turkmen_words(int(m.group(0))), text)

        return self._WHITESPACE_RE.sub(" ", text).strip()

    def _decimal_or_int_to_words(self, num_str: str) -> str:
        num_str = num_str.replace(",", ".")
        if "." not in num_str:
            return int_to_turkmen_words(int(num_str))
        whole_s, frac_s = num_str.split(".", 1)
        whole_w = int_to_turkmen_words(int(whole_s))
        # Read fractional digits cleanly if leading zeros, else natural integer
        if frac_s.startswith("0") and len(frac_s) > 1:
            frac_w = " ".join(ONES[int(d)] for d in frac_s)
        else:
            frac_w = int_to_turkmen_words(int(frac_s))
        return f"{whole_w} nokat {frac_w}"

    def normalize_for_tts(self, text: str, lowercase: bool = False) -> str:
        """Normalize text for TTS input while preserving prosodic punctuation."""
        expanded = self.expand_numbers_and_symbols(text)
        if lowercase:
            expanded = turkmen_lower(expanded)
        allowed = TURKMEN_LOWER_LETTERS | {c.upper() for c in TURKMEN_LOWER_LETTERS} | TURKMEN_PUNCTUATION
        cleaned = "".join(ch if ch in allowed else " " for ch in expanded)
        # Clean spacing before punctuation
        cleaned = re.sub(r"\s+([.,?!:;])", r"\1", cleaned)
        return self._WHITESPACE_RE.sub(" ", cleaned).strip()

    def normalize_for_asr(self, text: str) -> str:
        """Strict normalization for CER/WER comparison (30 Turkmen lowercase letters only)."""
        expanded = self.expand_numbers_and_symbols(text)
        lowered = turkmen_lower(expanded)
        cleaned = "".join(ch if ch in TURKMEN_LOWER_LETTERS else " " for ch in lowered)
        return self._WHITESPACE_RE.sub(" ", cleaned).strip()
