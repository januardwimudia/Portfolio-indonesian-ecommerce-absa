"""Span helpers for aspect-level evidence extraction.

Three jobs, all pure Python (no torch, no pandas) so the API, the dataset
builder, and the tests can share them:

  - split the annotated `evidence` column into its spans (`" | "` separated);
  - locate a span inside the original review and return character offsets
    (whitespace-insensitive fallback, never an exception);
  - a deterministic sentence/segment heuristic used when the learned
    extraction model is not available yet.

The heuristic is a FALLBACK, not a model. It is reported as method="heuristic"
everywhere it is used so nobody mistakes it for learned output.
"""
from __future__ import annotations

import re

# Aspect-focused keyword map for the deterministic span fallback.
# General polarity adjectives ("bagus", "mantap", "cepat", "lama", "aman") are
# excluded so fallback scoring prefers aspect nouns/verbs over sentiment words.
ASPECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Pengiriman": (
        "kirim", "pengiriman", "dikirim", "kurir", "ekspedisi", "antar",
        "diantar", "sampai", "paket", "ongkir", "resi", "telat", "terlambat",
    ),
    "Produk / Barang": (
        "barang", "produk", "kualitas", "bahan", "fungsi", "berfungsi",
        "rusak", "awet", "cacat", "pecah", "retak", "bocor",
    ),
    "Penjual / Toko": (
        "penjual", "seller", "toko", "admin", "respon", "balas", "chat",
        "pelayanan", "ramah", "cs",
    ),
    "Packaging": (
        "packing", "packaging", "kemas", "kemasan", "bungkus", "dus",
        "kardus", "bubble", "buble", "plastik", "penyok", "penyokan", "segel",
    ),
    "Kesesuaian Produk": (
        "sesuai", "deskripsi", "foto", "gambar", "ukuran", "warna", "model",
        "spesifikasi", "beda", "berbeda", "varian",
    ),
}

_SPAN_SEPARATOR = re.compile(r"\s*\|\s*")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
# Contrastive connectors usually separate two different aspects inside one
# sentence ("barang bagus, tetapi pengiriman lama").
_CLAUSE_BOUNDARY = re.compile(
    r"\s*[,;]\s*(?=(?:tetapi|tapi|namun|sedangkan|padahal|sementara)\b)|\s+(?=(?:tetapi|tapi|namun|sedangkan|padahal)\b)",
    re.IGNORECASE,
)
_LEADING_CONNECTOR = re.compile(
    r"^(?:tetapi|tapi|namun|sedangkan|padahal|sementara)\s+", re.IGNORECASE
)
_WORD = re.compile(r"[a-z]+")


def split_evidence_spans(evidence: str | None) -> list[str]:
    """Split an annotated evidence cell into individual spans.

    The prepared dataset joins multiple spans with " | " (1,074 of 8,501 rows
    in the current data); every part is a verbatim substring of the review.
    """
    if not evidence:
        return []
    return [part.strip() for part in _SPAN_SEPARATOR.split(str(evidence)) if part.strip()]


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def find_span_offsets(review: str, span: str) -> tuple[int, int] | None:
    """Return (start, end) of `span` inside `review`, or None.

    Falls back to a whitespace-insensitive search so minor spacing differences
    in the silver annotations still resolve to a usable character range.
    """
    if not review or not span:
        return None
    direct = review.find(span)
    if direct != -1:
        return direct, direct + len(span)

    target = _normalize_whitespace(span)
    if not target:
        return None
    # Build a whitespace-flexible pattern and map the match back to the original.
    pattern = re.compile(r"\s+".join(re.escape(part) for part in target.split(" ")))
    match = pattern.search(review)
    if match:
        return match.start(), match.end()
    return None


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Split text into sentence- then clause-level segments as (start, end, text)."""
    text = text or ""
    segments: list[tuple[int, int, str]] = []
    for sentence_start, sentence_end, sentence in _sentences(text):
        for clause_start, clause_end, clause in _clauses(sentence):
            segments.append(
                (sentence_start + clause_start, sentence_start + clause_end, clause)
            )
    return segments or [(0, len(text), text.strip())]


def _sentences(text: str) -> list[tuple[int, int, str]]:
    segments: list[tuple[int, int, str]] = []
    cursor = 0
    for match in _SENTENCE_BOUNDARY.finditer(text):
        end = match.start()
        if end > cursor:
            segment = text[cursor:end].strip()
            if segment:
                start = text.index(segment, cursor)
                segments.append((start, start + len(segment), segment))
        cursor = match.end()
    if cursor < len(text):
        segment = text[cursor:].strip()
        if segment:
            start = text.index(segment, cursor)
            segments.append((start, start + len(segment), segment))
    return segments


def _clauses(sentence: str) -> list[tuple[int, int, str]]:
    """Split one sentence on contrastive connectors, keeping offsets."""
    segments: list[tuple[int, int, str]] = []
    cursor = 0
    for match in _CLAUSE_BOUNDARY.finditer(sentence):
        end = match.start()
        if end > cursor:
            segment = sentence[cursor:end].strip(" ,;")
            if segment:
                start = sentence.index(segment, cursor)
                segments.append((start, start + len(segment), segment))
        cursor = match.end()
    tail = sentence[cursor:].strip(" ,;")
    if tail:
        start = sentence.index(tail, cursor)
        segments.append((start, start + len(tail), tail))
    return segments or [(0, len(sentence), sentence.strip())]


def _keywords_for(aspect: str) -> tuple[str, ...]:
    return ASPECT_KEYWORDS.get(aspect, ())


def score_segment(segment: str, aspect: str) -> int:
    """Count how many aspect keywords appear in a segment."""
    words = set(_WORD.findall(segment.lower()))
    if not words:
        return 0
    hits = 0
    for keyword in _keywords_for(aspect):
        if keyword in words:
            hits += 1
        elif len(keyword) > 4 and any(word.startswith(keyword) for word in words):
            hits += 1
    return hits


def heuristic_evidence(review: str, aspect: str) -> dict[str, object]:
    """Pick the best matching sentence for an aspect, else the whole review.

    Returns {"text", "start", "end", "method", "score"}. method is
    "heuristic_sentence" when a scoring sentence won, "heuristic_full_review"
    when nothing matched (the review itself is the only honest evidence).
    """
    if not review:
        return {"text": "", "start": 0, "end": 0, "method": "heuristic_empty", "score": 0}

    best: tuple[int, int, str, int] | None = None
    for start, end, segment in split_sentences(review):
        score = score_segment(segment, aspect)
        if score <= 0:
            continue
        if best is None or score > best[3]:
            best = (start, end, segment, score)

    if best is None:
        stripped = review.strip()
        if not stripped:
            return {"text": "", "start": 0, "end": 0, "method": "heuristic_empty", "score": 0}
        start = review.index(stripped)
        return {
            "text": stripped,
            "start": start,
            "end": start + len(stripped),
            "method": "heuristic_full_review",
            "score": 0,
        }
    start, end, segment, score = best
    # Drop a leading contrastive connector so the span starts at the content.
    match = _LEADING_CONNECTOR.match(segment)
    if match:
        start += match.end()
        segment = segment[match.end():]
        end = start + len(segment)
    return {"text": segment, "start": start, "end": end, "method": "heuristic_sentence", "score": score}
