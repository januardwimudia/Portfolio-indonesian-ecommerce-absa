import pytest

from config.settings import ABSA_ASPECT_NAMES
from src.services.analytics import build_analysis, format_aspect_summary_export
from src.services.api_client import _load_absa_fixture


def _make_item(
    review,
    detected_aspects,
    aspect_sentiment,
    det_probs=None,
    status="ok",
    unresolved_aspects=None,
    review_id=None,
):
    return {
        "review": review,
        "review_id": review_id,
        "status": status,
        "detected_aspects": detected_aspects,
        "det_probs": det_probs or {a: 0.9 for a in detected_aspects},
        "aspect_sentiment": aspect_sentiment,
        "unresolved_aspects": unresolved_aspects or [],
    }


def test_single_aspect_produces_one_long_row():
    payload = {
        "predictions": [
            _make_item(
                "Barang ini macet dan tidak bisa digunakan.",
                ["Produk / Barang"],
                {"Produk / Barang": {"sentiment": "Negative", "prob_positive": 0.08}},
                det_probs={"Produk / Barang": 0.93},
                review_id="R-1",
            )
        ]
    }
    result = build_analysis(payload)
    df = result["predictions_df"]
    assert len(df) == 1
    assert df.loc[0, "review_id"] == "R-1"
    assert df.loc[0, "aspect"] == "Produk / Barang"
    assert df.loc[0, "sentiment"] == "Negative"
    assert df.loc[0, "confidence"] == pytest.approx(0.92)
    assert df.loc[0, "detection_prob"] == pytest.approx(0.93)
    assert df.loc[0, "category"] == "Produk / Barang"
    assert df.loc[0, "status"] == "ok"


def test_multi_aspect_review_unfolds_to_multiple_rows_with_mixed_sentiments():
    payload = {
        "predictions": [
            _make_item(
                "Pengiriman lama, barang bagus dan sesuai deskripsi.",
                ["Pengiriman", "Produk / Barang", "Kesesuaian Produk"],
                {
                    "Pengiriman": {"sentiment": "Negative", "prob_positive": 0.15},
                    "Produk / Barang": {"sentiment": "Positive", "prob_positive": 0.89},
                    "Kesesuaian Produk": {"sentiment": "Positive", "prob_positive": 0.91},
                },
            )
        ]
    }
    result = build_analysis(payload)
    df = result["predictions_df"]
    assert len(df) == 3
    assert list(df["aspect"]) == ["Pengiriman", "Produk / Barang", "Kesesuaian Produk"]
    assert list(df["sentiment"]) == ["Negative", "Positive", "Positive"]
    assert (df["category"] == "Pengiriman, Produk / Barang, Kesesuaian Produk").all()

    sent_counts = dict(zip(result["sentiment_summary"]["sentiment"], result["sentiment_summary"]["count"]))
    assert sent_counts == {"Positive": 2, "Negative": 1}


def test_review_with_zero_aspects_produces_no_aspect_or_unresolved_rows():
    payload = {
        "predictions": [
            _make_item("Mantap, suka banget.", [], {}, det_probs={})
        ]
    }
    result = build_analysis(payload)
    assert result["predictions_df"].empty
    assert result["unresolved_df"].empty
    assert len(result["reviews_df"]) == 1
    assert "Uncategorized" not in set(result["aspect_summary"]["aspect"])
    assert list(result["aspect_summary"]["aspect"]) == ABSA_ASPECT_NAMES
    assert result["aspect_summary"]["total"].sum() == 0


def test_sentiment_unresolved_is_isolated_from_summaries():
    payload = {
        "predictions": [
            _make_item(
                "Pengiriman cepat",
                ["Pengiriman"],
                {"Pengiriman": {"sentiment": "Positive", "prob_positive": 0.9}},
                review_id="OK-1",
            ),
            _make_item(
                "Kurir amanah tapi kardus penyok",
                ["Pengiriman", "Packaging"],
                {"Pengiriman": {"sentiment": "Positive", "prob_positive": 0.82}},
                status="sentiment_unresolved",
                unresolved_aspects=["Packaging"],
                review_id="UNRES-1",
            ),
        ]
    }
    result = build_analysis(payload)
    # Per-aspect rule: the review keeps its successful Pengiriman row AND the
    # failed Packaging aspect is reported separately. Nothing is discarded.
    assert len(result["predictions_df"]) == 2
    assert len(result["unresolved_df"]) == 1
    assert result["unresolved_df"].loc[0, "review_id"] == "UNRES-1"
    assert result["unresolved_df"].loc[0, "aspect"] == "Packaging"

    # Only the failed aspect is excluded from the aspect summary.
    sent_counts = dict(zip(result["sentiment_summary"]["sentiment"], result["sentiment_summary"]["count"]))
    assert sent_counts == {"Positive": 2, "Negative": 0}
    aspect_totals = dict(zip(result["aspect_summary"]["aspect"], result["aspect_summary"]["total"]))
    assert aspect_totals["Pengiriman"] == 2
    assert aspect_totals["Packaging"] == 0


def test_orphan_sentiment_without_detected_aspect_triggers_unresolved():
    payload = {
        "predictions": [
            _make_item(
                "Kardus penyok",
                [],
                {"Packaging": {"sentiment": "Negative", "prob_positive": 0.1}},
                status="ok",
                review_id="ORPHAN-1",
            )
        ]
    }
    result = build_analysis(payload)
    assert result["predictions_df"].empty
    assert len(result["unresolved_df"]) == 1
    assert result["unresolved_df"].loc[0, "status"] == "sentiment_unresolved"
    assert "Packaging" in result["unresolved_df"].loc[0, "unresolved_aspects"]


def test_invalid_prob_positive_is_rejected():
    payload = {
        "predictions": [
            _make_item(
                "Barang bagus",
                ["Produk / Barang"],
                {"Produk / Barang": {"sentiment": "Positive", "prob_positive": 1.2}},
            )
        ]
    }
    with pytest.raises(ValueError, match="between 0 and 1"):
        build_analysis(payload)


def test_fixture_four_reviews_contract():
    fixture = _load_absa_fixture()

    result = build_analysis(fixture)
    # single_positive (2) + multi_aspect_mixed (3) + no_aspect (0)
    # + unresolved review's successful aspects = resolved rows
    assert len(result["predictions_df"]) >= 5
    assert len(result["unresolved_df"]) >= 1
    assert len(result["reviews_df"]) == 4
    assert list(result["aspect_summary"]["aspect"]) == ABSA_ASPECT_NAMES
    assert set(result["aspect_summary"].columns) == {
        "aspect",
        "Positive",
        "Negative",
        "total",
        "share_percentage",
        "positive_percentage",
        "negative_percentage",
    }

    exported = format_aspect_summary_export(result["aspect_summary"])
    assert list(exported.columns) == [
        "Aspect",
        "Positive",
        "Negative",
        "Total",
        "Share Percentage",
        "Positive Percentage",
        "Negative Percentage",
    ]

def test_mention_basis_percentages_sum_to_100():
    payload = {
        "predictions": [
            _make_item(
                "Pengiriman cepat, produk bagus",
                ["Pengiriman", "Produk / Barang"],
                {
                    "Pengiriman": {"sentiment": "Positive", "prob_positive": 0.9},
                    "Produk / Barang": {"sentiment": "Positive", "prob_positive": 0.8},
                },
                review_id="PCT-1",
            ),
            _make_item(
                "Pengiriman lama",
                ["Pengiriman"],
                {"Pengiriman": {"sentiment": "Negative", "prob_positive": 0.1}},
                review_id="PCT-2",
            ),
        ]
    }
    result = build_analysis(payload)

    assert result["bases"]["total_aspect_mentions"] == 3
    assert result["bases"]["total_reviews"] == 2
    assert round(result["sentiment_summary"]["percentage"].sum(), 2) == 100.0
    assert round(result["aspect_summary"]["share_percentage"].sum(), 2) == 100.0

    share = dict(zip(result["aspect_summary"]["aspect"], result["aspect_summary"]["share_percentage"]))
    assert share["Pengiriman"] == 66.67
    assert share["Produk / Barang"] == 33.33

    pengiriman = result["aspect_summary"].set_index("aspect").loc["Pengiriman"]
    assert pengiriman["total"] == 2
    assert pengiriman["positive_percentage"] == 50.0
    assert pengiriman["negative_percentage"] == 50.0


def test_partial_dict_in_aspect_sentiment_does_not_crash_batch():
    payload = {
        "predictions": [
            _make_item(
                "Pengiriman cepat, packing standar",
                ["Pengiriman", "Packaging"],
                {
                    "Pengiriman": {"sentiment": "Positive", "prob_positive": 0.9},
                    "Packaging": {"sentiment": None, "prob_positive": None},
                },
                review_id="PARTIAL-1",
            )
        ]
    }
    result = build_analysis(payload)
    assert len(result["predictions_df"]) == 1
    assert result["predictions_df"].loc[0, "aspect"] == "Pengiriman"
    assert len(result["unresolved_df"]) == 1
    assert result["unresolved_df"].loc[0, "aspect"] == "Packaging"


def test_aspect_in_both_unresolved_and_aspect_sentiment_is_not_double_counted():
    payload = {
        "predictions": [
            _make_item(
                "Kurir cepat tapi dus penyok",
                ["Pengiriman", "Packaging"],
                {
                    "Pengiriman": {"sentiment": "Positive", "prob_positive": 0.9},
                    "Packaging": {"sentiment": "Negative", "prob_positive": 0.1},
                },
                status="sentiment_unresolved",
                unresolved_aspects=["Packaging"],
                review_id="DUP-UNRES",
            )
        ]
    }
    result = build_analysis(payload)
    assert len(result["predictions_df"]) == 1
    assert len(result["unresolved_df"]) == 1
    assert result["bases"]["detected_aspect_mentions"] == 2


def test_duplicate_detected_aspects_and_empty_unresolved_status_preserved():
    payload = {
        "predictions": [
            _make_item(
                "Pengiriman cepat",
                ["Pengiriman", "Pengiriman"],
                {"Pengiriman": {"sentiment": "Positive", "prob_positive": 0.9}},
                review_id="DUP-1",
            ),
            _make_item(
                "Tidak jelas",
                [],
                {},
                status="sentiment_unresolved",
                unresolved_aspects=[],
                review_id="UNRES-EMPTY",
            ),
        ]
    }
    result = build_analysis(payload)
    assert len(result["predictions_df"]) == 1
    assert len(result["unresolved_df"]) == 1
    assert result["reviews_df"].loc[1, "status"] == "sentiment_unresolved"


def test_three_class_neutral_and_extra_aspect_and_csv_sanitization():
    from src.services.analytics import sanitize_csv_dataframe

    payload = {
        "predictions": [
            _make_item(
                "=CMD|calc!A0 produk standar",
                ["Produk / Barang", "Harga"],
                {
                    "Produk / Barang": {
                        "sentiment": "Neutral",
                        "prob_positive": 0.1,
                        "prob_neutral": 0.82,
                        "prob_negative": 0.08,
                        "confidence": 0.82,
                    },
                    "Harga": {
                        "sentiment": "Positive",
                        "prob_positive": 0.9,
                        "confidence": 0.9,
                    },
                },
                review_id="NEU-1",
            )
        ]
    }
    result = build_analysis(payload)
    assert "Neutral" in set(result["sentiment_summary"]["sentiment"])
    assert "Harga" in set(result["aspect_summary"]["aspect"])
    assert round(result["aspect_summary"]["share_percentage"].sum(), 2) == 100.0
    assert result["predictions_df"].loc[0, "confidence"] == pytest.approx(0.82)

    safe_df = sanitize_csv_dataframe(result["predictions_df"])
    assert safe_df.loc[0, "review"].startswith("'=")

