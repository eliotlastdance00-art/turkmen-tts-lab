"""Rule- and morphology-aware Turkmen punctuation & capitalization restorer.

Used for unpunctuated ASR transcripts (e.g. rozumov/TurkmenSpeech, Whisper outputs)
so neural TTS models learn natural clause pauses (,), sentence drops (.),
exclamations (!), and rising question intonation (?).
"""

from __future__ import annotations

import re
import unicodedata

from src.text.turkmen_normalizer import turkmen_lower

QUESTION_WORDS = {
    "näme",
    "nähili",
    "haýsy",
    "näçe",
    "nire",
    "nirä",
    "nirede",
    "nireden",
    "haçan",
    "kim",
    "kimiň",
    "kime",
    "kimi",
    "kimler",
    "nämedir",
    "näme üçin",
    "näçinji",
}

# Turkmen interrogative verb/predicate endings (standalone or attached)
QUESTION_SUFFIX_RE = re.compile(
    r"\b\w*(?:my|mi|myka|mikä|mykan|mikän|mysyň|misiň|myş|miş|mysyňyz|misiňiz)\b",
    re.IGNORECASE,
)

EXCLAMATION_MARKERS = {"berekella", "şükür", "wah", "baý", "aýyp", "tüweleme", "sag bol", "sag boluň"}

CLAUSE_CONJUNCTIONS_BEFORE_COMMA = (
    "ýöne",
    "emma",
    "çünki",
    "sebäbi",
    "şonuň üçin",
    "şeýle hem",
    "emma welin",
    "emma weli",
    "bolsa-da",
    "ýogsa-da",
    "diýip",
)

INTRO_WORDS_AFTER_COMMA = (
    "elbetde",
    "dogry",
    "belki",
    "häzir",
    "umuman",
    "netijede",
    "mysal üçin",
    "şeýlelikde",
    "hawa",
    "ýok",
)


def capitalize_turkmen(text: str) -> str:
    if not text:
        return text
    text = unicodedata.normalize("NFC", text)
    chars = list(text)
    for idx, ch in enumerate(chars):
        if ch.isalpha():
            chars[idx] = "I" if ch == "i" else ch.upper()
            break
    return "".join(chars)


class TurkmenPunctuator:
    """Restores sentence-level punctuation and clause commas on raw Turkmen ASR text."""

    _SPACE_RE = re.compile(r"\s+")

    def restore(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text).strip()
        if not text:
            return ""

        # If text already ends with terminal punctuation (even before closing quote/paren), preserve it
        stripped_tail = text.rstrip("»\"') ")
        if stripped_tail and stripped_tail[-1] in ".?!":
            return capitalize_turkmen(self._SPACE_RE.sub(" ", text))

        lowered = turkmen_lower(text)
        tokens = lowered.split()
        if not tokens:
            return ""

        # Insert clause commas before common Turkmen conjunctions (avoiding first token)
        out_tokens = []
        for idx, tok in enumerate(tokens):
            clean_tok = tok.strip(",.")
            if idx >= 3 and clean_tok in CLAUSE_CONJUNCTIONS_BEFORE_COMMA:
                if out_tokens and not out_tokens[-1].endswith((",", ".", "?", "!")):
                    out_tokens[-1] = out_tokens[-1] + ","
            out_tokens.append(tok)

        # Intro marker comma after first token
        if len(out_tokens) >= 4 and out_tokens[0].strip(",.") in INTRO_WORDS_AFTER_COMMA:
            if not out_tokens[0].endswith(","):
                out_tokens[0] = out_tokens[0] + ","

        joined = " ".join(out_tokens)

        # Decide terminal punctuation: ? vs ! vs .
        last_tok = tokens[-1]
        is_question = (
            any(w in tokens[:4] for w in QUESTION_WORDS)
            or "näme üçin" in lowered
            or bool(QUESTION_SUFFIX_RE.search(last_tok))
        )
        is_exclamation = any(m in tokens[:3] for m in EXCLAMATION_MARKERS) or "sag bol" in lowered

        if is_question:
            end_punct = "?"
        elif is_exclamation:
            end_punct = "!"
        else:
            end_punct = "."

        joined = re.sub(r"\s+,", ",", joined).strip(" ,")
        return capitalize_turkmen(f"{joined}{end_punct}")
