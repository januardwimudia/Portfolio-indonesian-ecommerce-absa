"""Unit tests for aggregate report persistence and historical loading."""

import json
from pathlib import Path

import pandas as pd

from src.services import report_store
from src.services.analytics import build_analysis, sanitize_csv_dataframe


def test_save_and_load_three_class_report_and_formula_sanitization(tmp_path, monkeypatch):
    monkeypatch.setattr(report_store, "REPORTS_DIR", tmp_path)

    api_result = {
        "total_reviews": 2,
        "processed_reviews": 2,
        "skipped_reviews": 0,
        "predictions": [
            {
                "review": "Pengiriman cepat, produk biasa saja",
                "review_id": "1",
                "status": "ok",
                "detected_aspects": ["Pengiriman", "Produk / Barang"],
                "det_probs": {"Pengiriman": 0.9, "Produk / Barang": 0.85},
                "aspect_sentiment": {
                    "Pengiriman": {"sentiment": "Positive", "prob_positive": 0.9, "confidence": 0.9},
                    "Produk / Barang": {
                        "sentiment": "Neutral",
                        "prob_positive": 0.1,
                        "prob_neutral": 0.8,
                        "prob_negative": 0.1,
                        "confidence": 0.8,
                    },
                },
                "unresolved_aspects": [],
            },
            {
                "review": "Dus penyok, seller slow",
                "review_id": "2",
                "status": "sentiment_unresolved",
                "detected_aspects": ["Packaging", "Penjual / Toko"],
                "det_probs": {"Packaging": 0.8, "Penjual / Toko": 0.8},
                "aspect_sentiment": {},
                "unresolved_aspects": ["Packaging", "Penjual / Toko"],
            },
        ],
    }
    analysis = build_analysis(api_result)

    saved = report_store.save_aggregate_report(
        api_result,
        analysis["sentiment_summary"],
        analysis["aspect_summary"],
        source="=HYPERLINK(\"http://evil\",\"bad.csv\")",
    )
    assert saved["positive_count"] == 1
    assert saved["neutral_count"] == 1
    assert saved["negative_count"] == 0
    # Mention-based unresolved fallback (2 unresolved aspects in item 2)
    assert saved["unresolved_aspect_mentions"] == 2
    assert Path(saved["metadata_path"]).is_file()

    # Corrupt non-dict summary.json should not crash load_historical_reports
    bad_dir = tmp_path / "corrupt_batch"
    bad_dir.mkdir()
    (bad_dir / "summary.json").write_text("[]", encoding="utf-8")

    history = report_store.load_historical_reports()
    assert len(history) == 1
    assert int(history.loc[0, "neutral_count"]) == 1


def test_atomic_save_cleans_temp_dir_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(report_store, "REPORTS_DIR", tmp_path)

    def broken_dump(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", broken_dump)

    analysis = build_analysis({
        "predictions": [
            {
                "review": "Barang bagus",
                "status": "ok",
                "detected_aspects": ["Produk / Barang"],
                "det_probs": {"Produk / Barang": 0.9},
                "aspect_sentiment": {
                    "Produk / Barang": {"sentiment": "Positive", "prob_positive": 0.9}
                },
                "unresolved_aspects": [],
            }
        ]
    })

    try:
        report_store.save_aggregate_report(
            {"predictions": []},
            analysis["sentiment_summary"],
            analysis["aspect_summary"],
            source="test.csv",
        )
    except OSError:
        pass

    assert list(tmp_path.iterdir()) == []


def test_saved_csv_is_formula_sanitized(tmp_path, monkeypatch):
    monkeypatch.setattr(report_store, "REPORTS_DIR", tmp_path)

    api_result = {
        "total_reviews": 1,
        "processed_reviews": 1,
        "skipped_reviews": 0,
        "predictions": [
            {
                "review": "Barang oke",
                "status": "ok",
                "detected_aspects": ["=SUM(A1:A2)"],
                "det_probs": {"=SUM(A1:A2)": 0.9},
                "aspect_sentiment": {
                    "=SUM(A1:A2)": {"sentiment": "Positive", "prob_positive": 0.9, "confidence": 0.9}
                },
                "unresolved_aspects": [],
            }
        ],
    }
    analysis = build_analysis(api_result)

    saved = report_store.save_aggregate_report(
        api_result,
        analysis["sentiment_summary"],
        analysis["aspect_summary"],
        source='=HYPERLINK("http://evil","click")',
    )

    aspect_df = pd.read_csv(saved["aspect_path"], sep=";", encoding="utf-8-sig")
    assert "'=SUM(A1:A2)" in set(aspect_df["Aspect"].astype(str))

    history_df = report_store.load_historical_reports()
    exported_history = sanitize_csv_dataframe(history_df)
    assert exported_history["source"].iloc[0].startswith("'=")


def test_history_counts_are_not_upcast_to_float(tmp_path, monkeypatch):
    monkeypatch.setattr(report_store, "REPORTS_DIR", tmp_path)

    legacy_dir = tmp_path / "20260101_000001_legacy"
    legacy_dir.mkdir()
    (legacy_dir / "summary.json").write_text(
        json.dumps(
            {
                "batch_id": "20260101_000001_legacy",
                "created_at": "2026-01-01T00:00:01+07:00",
                "source": "legacy.csv",
                "total_reviews": 2,
                "positive_count": 1,
                "negative_count": 1,
            }
        ),
        encoding="utf-8",
    )

    modern_dir = tmp_path / "20260102_000001_modern"
    modern_dir.mkdir()
    (modern_dir / "summary.json").write_text(
        json.dumps(
            {
                "batch_id": "20260102_000001_modern",
                "created_at": "2026-01-02T00:00:01+07:00",
                "source": "modern.csv",
                "total_reviews": 3,
                "total_aspect_mentions": 4,
                "positive_count": 2,
                "neutral_count": 1,
                "negative_count": 1,
                "unresolved_count": 0,
            }
        ),
        encoding="utf-8",
    )

    history = report_store.load_historical_reports()
    assert len(history) == 2
    for col in ("total_reviews", "total_aspect_mentions", "neutral_count", "unresolved_count"):
        assert pd.api.types.is_integer_dtype(history[col].dtype), f"{col} dtype was {history[col].dtype}"
    assert int(history.loc[history["source"] == "legacy.csv", "neutral_count"].iloc[0]) == 0
    assert pd.isna(history.loc[history["source"] == "legacy.csv", "total_aspect_mentions"].iloc[0])

