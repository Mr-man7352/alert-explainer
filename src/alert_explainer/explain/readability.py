"""Flesch Reading Ease for the manager view (blueprint §11.2).

``FRE = 206.835 − 1.015 × (words / sentences) − 84.6 × (syllables / words)``; 60+ is "plain
English", 30 or less is very hard. Implemented here rather than with ``textstat``: since 0.7.5
textstat counts syllables with NLTK's CMU dictionary, which it downloads at first use. That fails
offline and in CI, and adds a runtime download to an audited supply chain. The syllable count is
the classic vowel-group heuristic (silent final *e*, *-es*, *-ed*), which is what the original
formula was calibrated with by hand-counting, give or take a few points.
"""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_'’%-]*")


def syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1  # a number or token is read as at least one syllable
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|[^laeiouy]ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def sentence_count(text: str) -> int:
    parts = [p for p in _SENTENCE_END.split(text) if p.strip()]
    return max(1, len(parts))


def flesch_reading_ease(text: str) -> float | None:
    ws = words(text)
    if not ws:
        return None
    n_syll = sum(syllables(w) for w in ws)
    score = 206.835 - 1.015 * (len(ws) / sentence_count(text)) - 84.6 * (n_syll / len(ws))
    return round(score, 1)
