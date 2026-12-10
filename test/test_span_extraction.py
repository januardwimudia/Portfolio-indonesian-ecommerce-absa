"""Span helpers + dataset builder + per-aspect unresolved contract.

Fast static tests: no model weights are loaded, no transformer inference runs.
Run: python -m pytest test/test_span_extraction.py -q
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.build_span_dataset import classify_row
from src.services.analytics import build_analysis
from src.span_utils import (
    find_span_offsets,
    heuristic_evidence,
    split_evidence_spans,
    split_sentences,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = (
    "Barangnya bagus dan berfungsi dengan baik, tetapi pengirimannya sangat lama. "
    "Seller juga ramah."
)


# ---- span_utils ---------------------------------------------------------- #

def test_split_evidence_handles_pipe_separator():
    assert split_evidence_spans("Respon cepat. | Seller amanah") == [
        "Respon cepat.",
        "Seller amanah",
    ]
    assert split_evidence_spans(None) == []
    assert split_evidence_spans("  ") == []


def test_find_span_offsets_exact_and_whitespace_insensitive():
    assert find_span_offsets(EXAMPLE, "pengirimannya sangat lama") is not None
    assert find_span_offsets("barang  bagus", "barang bagus") == (0, 13)
    assert find_span_offsets(EXAMPLE, "tidak ada di sini") is None


def test_split_sentences_breaks_on_contrastive_connector():
    segments = [text for _, _, text in split_sentences(EXAMPLE)]
    assert len(segments) == 3
    assert segments[-1] == "Seller juga ramah."


def test_heuristic_returns_one_span_per_aspect():
    """The target behaviour: one review -> separate spans per aspect."""
    expected = {
        "Produk / Barang": "Barangnya bagus dan berfungsi dengan baik",
        "Pengiriman": "pengirimannya sangat lama.",
        "Penjual / Toko": "Seller juga ramah.",
    }
    for aspect, text in expected.items():
        result = heuristic_evidence(EXAMPLE, aspect)
        assert result["text"] == text
        assert result["method"] == "heuristic_sentence"
        # Offsets must address the original review.
        start, end = result["start"], result["end"]
        assert EXAMPLE[start:end] == text


def test_heuristic_falls_back_to_full_review_when_no_keyword_matches():
    result = heuristic_evidence(EXAMPLE, "Packaging")
    assert result["method"] == "heuristic_full_review"
    assert result["text"] == EXAMPLE.strip()

    padded = "  Halo dunia  "
    padded_res = heuristic_evidence(padded, "Packaging")
    assert padded_res["text"] == "Halo dunia"
    assert padded[padded_res["start"]:padded_res["end"]] == "Halo dunia"


# ---- dataset builder ----------------------------------------------------- #

def test_classify_row_marks_fabricated_or_ambiguous_targets():
    review = "Barang bagus, pengiriman lama."
    verified = classify_row(review, "pengiriman lama", aspects_in_review=2)
    assert verified["span_status"] == "span_verified"
    assert review[verified["answer_start"]:verified["answer_end"]] == "pengiriman lama"

    full_multi = classify_row(review, review, aspects_in_review=2)
    assert full_multi["span_status"] == "full_review_ambiguous"

    full_single = classify_row(review, review, aspects_in_review=1)
    assert full_single["span_status"] == "full_review"

    missing = classify_row(review, "tidak ada", aspects_in_review=2)
    assert missing["span_status"] == "unresolved"
    assert missing["answer_start"] == -1


def test_classify_row_uses_longest_part_of_multi_span():
    review = "Barang bagus. Pengiriman sangat lama sekali."
    result = classify_row(review, "Barang bagus. | Pengiriman sangat lama sekali.", 2)
    assert result["span_status"] == "multi_span"
    assert result["evidence_text"] == "Pengiriman sangat lama sekali."


# ---- analytics: per-aspect unresolved ------------------------------------ #

def _item(review, detected, scores, unresolved=(), status="ok", review_id=None):
    return {
        "review": review,
        "review_id": review_id,
        "status": status,
        "detected_aspects": detected,
        "det_probs": {aspect: 0.9 for aspect in detected},
        "aspect_sentiment": scores,
        "aspect_evidence": {aspect: {"text": "span", "start": 0, "end": 4, "method": "heuristic_sentence"} for aspect in scores},
        "unresolved_aspects": list(unresolved),
    }


def test_partial_failure_keeps_successful_aspect_in_summaries():
    payload = {"predictions": [
        _item("Kurir cepat, kardus penyok", ["Pengiriman", "Packaging"],
              {"Pengiriman": {"sentiment": "Positive", "prob_positive": 0.9}},
              unresolved=["Packaging"], status="sentiment_unresolved", review_id="A"),
    ]}
    result = build_analysis(payload)
    assert len(result["predictions_df"]) == 1
    assert result["predictions_df"].loc[0, "aspect"] == "Pengiriman"
    assert result["predictions_df"].loc[0, "evidence_text"] == "span"
    assert len(result["unresolved_df"]) == 1
    assert result["unresolved_df"].loc[0, "aspect"] == "Packaging"
    totals = dict(zip(result["aspect_summary"]["aspect"], result["aspect_summary"]["total"]))
    assert totals["Pengiriman"] == 1
    assert totals["Packaging"] == 0


def test_fully_failed_review_reports_every_aspect_separately():
    payload = {"predictions": [
        _item("Kardus penyok", ["Packaging"], {}, unresolved=["Packaging"],
              status="sentiment_unresolved"),
    ]}
    result = build_analysis(payload)
    assert result["predictions_df"].empty
    assert len(result["unresolved_df"]) == 1
    assert result["unresolved_df"].loc[0, "aspect"] == "Packaging"


def test_extraction_artifact_absent_is_not_an_error(tmp_path):
    """Absent artifact must fall back to the heuristic, not raise.

    Runs against an empty project root so the real `models/` folder cannot make
    the outcome depend on whether Notebook 02 has already produced its artifact.
    """
    from src.absa_model import ABSAModel

    model = ABSAModel(tmp_path)
    assert model.extraction_ready is False
    span = model.extract_evidence(EXAMPLE, "Pengiriman")
    assert span["method"].startswith("heuristic_")
    assert span["text"] == "pengirimannya sangat lama."


def test_broken_extraction_artifact_degrades_to_heuristic(tmp_path):
    """A corrupt artifact must fall back to the heuristic instead of failing."""
    from src.absa_model import ABSAModel

    artifact = tmp_path / "models" / "aspect_extraction" / "indobert" / "model"
    artifact.mkdir(parents=True)
    (artifact / "model.safetensors").write_bytes(b"not a checkpoint")

    model = ABSAModel(tmp_path)
    assert model.extraction_ready is True
    span = model.extract_evidence(EXAMPLE, "Pengiriman")
    assert span["method"].startswith("heuristic_")
    assert span["text"] == "pengirimannya sangat lama."
