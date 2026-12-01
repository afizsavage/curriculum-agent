"""Local-only textbook discovery for development review, not answer generation.

Results are unreviewed OCR candidates; they are not curriculum evidence.
The caller must explicitly enable the tool and supply the page-record file.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_BLOCKED = frozenset({"low_confidence", "sparse_text", "no_text", "ocr_failed", "high_symbol_noise"})
_STOP = frozenset({"a", "an", "and", "are", "for", "in", "of", "on", "the", "to", "with"})


@dataclass(frozen=True)
class Candidate:
    pdf_page_index: int
    printed_page_number: int | None
    matched_terms: tuple[str, ...]
    flags: tuple[str, ...]


def _terms(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", text.casefold()) if len(word) > 1 and word not in _STOP}


def find_candidates(path: Path, query: str, *, enabled: bool = False, environment: str = "production", limit: int = 5) -> list[Candidate]:
    """Find OCR page candidates for a developer to inspect against the scan.

    No page text is returned, no mappings are inferred, and answer-key pages are
    excluded. Unreviewed candidate results must never be passed to generation.
    """
    if not enabled or environment.lower() not in {"development", "test"}:
        return []
    terms = _terms(query)
    if not terms or limit < 1:
        return []
    results: list[tuple[int, Candidate]] = []
    with path.open(encoding="utf-8") as pages:
        for line in pages:
            page = json.loads(line)
            index = page["pdf_page_index"]
            flags = tuple(page.get("flags") or ())
            if not 6 <= index <= 199 or _BLOCKED.intersection(flags):
                continue
            matched = tuple(sorted(terms & _terms(page.get("text") or "")))
            if len(matched) == len(terms):
                results.append((len(matched), Candidate(index, page.get("printed_page_number"), matched, flags)))
    results.sort(key=lambda item: (-item[0], item[1].pdf_page_index))
    return [candidate for _, candidate in results[:min(limit, 20)]]
