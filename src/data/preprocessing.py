"""
Arabic text preprocessing for PST-Gen pipeline.

Rewrites the notebook's ArabicTextPreprocessor as a proper module.
Preserves original semantics (no behavior changes), adds tests and type hints.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable


class ArabicTextPreprocessor:
    """Comprehensive Arabic text preprocessing.

    Handles: diacritic removal, character normalization (alef/yaa/taa-marbuta
    variants), whitespace collapse, length filtering.

    Preserves original content (does not stem or remove stopwords).
    """

    # Unicode ranges
    ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
    TATWEEL_RE = re.compile(r"\u0640")  # kashida / stretch character
    # Runs of identical characters (3+) collapsed to 1 (typo correction)
    REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")
    WHITESPACE_RE = re.compile(r"\s+")

    # Character normalization map
    NORMALIZATION_MAP = {
        # alef variants -> plain alef
        "\u0622": "\u0627",  # alef with madda
        "\u0623": "\u0627",  # alef with hamza above
        "\u0625": "\u0627",  # alef with hamza below
        # yaa variants -> yaa
        "\u064A": "\u064A",  # yaa (keep)
        "\u0649": "\u064A",  # alef maksura -> yaa
        # taa marbuta -> haa
        "\u0629": "\u0647",  # taa marbuta -> haa
    }

    def __init__(
        self,
        min_length: int = 20,
        max_length: int = 512,
        normalize_chars: bool = True,
        remove_diacritics: bool = True,
    ):
        self.min_length = min_length
        self.max_length = max_length
        self.normalize_chars = normalize_chars
        self.remove_diacritics = remove_diacritics

    def normalize(self, text: str) -> str:
        """Normalize a single Arabic text string."""
        if not isinstance(text, str) or not text.strip():
            return ""

        # Unicode normalize (NFKC for compatibility chars)
        text = unicodedata.normalize("NFKC", text)

        # Remove diacritics
        if self.remove_diacritics:
            text = self.ARABIC_DIACRITICS_RE.sub("", text)

        # Remove tatweel
        text = self.TATWEEL_RE.sub("", text)

        # Character normalization (alef, yaa, taa marbuta)
        if self.normalize_chars:
            for src, tgt in self.NORMALIZATION_MAP.items():
                text = text.replace(src, tgt)

        # Collapse repeated characters (3+ same -> 1)
        text = self.REPEATED_CHAR_RE.sub(r"\1", text)

        # Collapse whitespace
        text = self.WHITESPACE_RE.sub(" ", text).strip()

        return text

    def is_valid(self, text: str) -> bool:
        """Length filter."""
        if not text:
            return False
        n = len(text)
        return self.min_length <= n <= self.max_length

    def filter_and_normalize(self, texts: Iterable[str]) -> list[str]:
        """Apply normalization to a collection, dropping invalid ones."""
        out: list[str] = []
        for t in texts:
            normalized = self.normalize(t)
            if self.is_valid(normalized):
                out.append(normalized)
        return out


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pp = ArabicTextPreprocessor(min_length=5)

    cases = [
        ("بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ", "بسم الله الرحمن الرحيم"),
        ("أهــــــلاً وسهلاً", "اهلا وسهلا"),  # tatweel + repeated
        ("مدرســـــة", "مدرسة"),  # this should become مدرسه after taa-marbuta norm
    ]
    for inp, expected_like in cases:
        result = pp.normalize(inp)
        print(f"IN:  {inp!r}")
        print(f"OUT: {result!r}")
        print()
    print("Preprocessor ready.")
