import json

import pandas as pd
import pytest

from config.settings import ABSA_ASPECT_NAMES
from src.business_actions import (
    ACTION_TICKET_COLUMNS,
    ASPECT_OWNER_MAP,
    ASPECT_PRIORITY_COLUMNS,
    DEFAULT_OWNER_TEAM,
    HUMAN_REVIEW_COLUMNS,
    TEAM_WORKLOAD_COLUMNS,
    build_business_actions,
    classify_ticket_priority,
    export_tickets_csv,
    export_tickets_json,
    get_owner_team,
)
from src.services.analytics import (
    PREDICTION_COLUMNS,
    REVIEW_COLUMNS,
    UNRESOLVED_COLUMNS,
)


def _make_predictions(rows):
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)


def _make_unresolved(rows):
    return pd.DataFrame(rows, columns=UNRESOLVED_COLUMNS)


def _make_reviews(rows):
    return pd.DataFrame(rows, columns=REVIEW_COLUMNS)


def _make_aspect_summary(counts_by_aspect):
    records = []
    total_all = sum(pos + neu + neg for pos, neu, neg in counts_by_aspect.values())
    for aspect in ABSA_ASPECT_NAMES:
        pos, neu, neg = counts_by_aspect.get(aspect, (0, 0, 0))
        tot = pos + neu + neg
        records.append({
            "aspect": aspect,
            "Positive": pos,
            "Neutral": neu,
            "Negative": neg,
            "total": tot,
            "share_percentage": round(tot / total_all * 100, 2) if total_all else 0.0,
            "positive_percentage": round(pos / tot * 100, 2) if tot else 0.0,
            "neutral_percentage": round(neu / tot * 100, 2) if tot else 0.0,
            "negative_percentage": round(neg / tot * 100, 2) if tot else 0.0,
        })
    return pd.DataFrame(records)


def test_all_absa_aspects_map_to_explicit_owner_teams_and_unknown_falls_back():
    for aspect in ABSA_ASPECT_NAMES:
        owner = get_owner_team(aspect)
        assert owner != DEFAULT_OWNER_TEAM
        assert owner == ASPECT_OWNER_MAP[aspect]

    assert len({get_owner_team(a) for a in ABSA_ASPECT_NAMES}) == len(ABSA_ASPECT_NAMES)
    assert get_owner_team("Layanan Lain") == DEFAULT_OWNER_TEAM
    assert get_owner_team(None) == DEFAULT_OWNER_TEAM


def test_priority_classification_rules_and_ticket_sorting():
    assert classify_ticket_priority("Packaging", 0.70, "barang datang rusak parah", 1)[0] == "High"
    assert classify_ticket_priority("Penjual / Toko", 0.85, "respon penjual lambat", 2)[0] == "High"
    assert classify_ticket_priority("Pengiriman", 0.92, "kurir lama sampai", 1)[0] == "High"
    assert classify_ticket_priority("Penjual / Toko", 0.85, "respon lambat", 1)[0] == "Medium"
    assert classify_ticket_priority("Packaging", 0.70, "kardus penyok sedikit", 2)[0] == "Medium"
    assert classify_ticket_priority("Packaging", 0.70, "bungkus biasa saja", 1)[0] == "Low"

    preds = _make_predictions([
        ("bungkus kurang rapi", "REV-1", "Packaging", "bungkus kurang rapi", "Negative", 0.70, 0.85, "Packaging", "ok"),
        ("admin agak lambat", "REV-2", "Penjual / Toko", "admin agak lambat", "Negative", 0.85, 0.88, "Penjual / Toko", "ok"),
        ("barang datang pecah", "REV-3", "Packaging", "barang datang pecah", "Negative", 0.72, 0.91, "Packaging", "ok"),
    ])
    reviews = _make_reviews([
        ("bungkus kurang rapi", "REV-1", "Packaging", "ok", "", 1),
        ("admin agak lambat", "REV-2", "Penjual / Toko", "ok", "", 1),
        ("barang datang pecah", "REV-3", "Packaging", "ok", "", 1),
    ])
    summary = _make_aspect_summary({
        "Packaging": (0, 0, 2),
        "Penjual / Toko": (0, 0, 1),
    })

    result = build_business_actions(preds, _make_unresolved([]), reviews, summary)
    tickets = result["action_tickets_df"]

    assert list(tickets["priority"]) == ["High", "Medium", "Low"]
    assert list(tickets["ticket_id"]) == ["TKT-0001", "TKT-0002", "TKT-0003"]
    assert tickets.iloc[0]["review_id"] == "REV-3"


def test_multi_aspect_negative_review_splits_into_distinct_owner_tickets():
    review_text = "Pengiriman lama banget dan kemasan dus penyok"
    preds = _make_predictions([
        (review_text, "REV-10", "Pengiriman", "Pengiriman lama banget", "Negative", 0.86, 0.95, "Pengiriman, Packaging", "ok"),
        (review_text, "REV-10", "Packaging", "kemasan dus penyok", "Negative", 0.82, 0.90, "Pengiriman, Packaging", "ok"),
    ])
    reviews = _make_reviews([
        (review_text, "REV-10", "Pengiriman, Packaging", "ok", "", 2),
    ])
    summary = _make_aspect_summary({
        "Pengiriman": (0, 0, 1),
        "Packaging": (0, 0, 1),
    })

    result = build_business_actions(preds, _make_unresolved([]), reviews, summary)
    tickets = result["action_tickets_df"]

    assert len(tickets) == 2
    assert set(tickets["owner_team"]) == {
        ASPECT_OWNER_MAP["Pengiriman"],
        ASPECT_OWNER_MAP["Packaging"],
    }
    assert all(tickets["is_split_ticket"])
    assert result["impact_summary"]["split_ticket_reviews_count"] == 1
    assert result["impact_summary"]["multi_aspect_reviews_count"] == 1


def test_mixed_sentiment_recovers_hidden_complaint():
    review_text = "Produk bagus original tapi pengiriman sangat lambat"
    preds = _make_predictions([
        (review_text, "REV-20", "Produk / Barang", "Produk bagus original", "Positive", 0.95, 0.96, "Produk / Barang, Pengiriman", "ok"),
        (review_text, "REV-20", "Pengiriman", "pengiriman sangat lambat", "Negative", 0.88, 0.92, "Produk / Barang, Pengiriman", "ok"),
    ])
    reviews = _make_reviews([
        (review_text, "REV-20", "Produk / Barang, Pengiriman", "ok", "", 2),
    ])
    summary = _make_aspect_summary({
        "Produk / Barang": (1, 0, 0),
        "Pengiriman": (0, 0, 1),
    })

    result = build_business_actions(preds, _make_unresolved([]), reviews, summary)
    tickets = result["action_tickets_df"]
    impact = result["impact_summary"]

    assert len(tickets) == 1
    assert tickets.iloc[0]["aspect"] == "Pengiriman"
    assert bool(tickets.iloc[0]["is_hidden_complaint"]) is True
    assert impact["mixed_sentiment_reviews_count"] == 1
    assert impact["hidden_complaints_recovered"] == 1


def test_human_review_queue_captures_unresolved_and_low_confidence():
    preds = _make_predictions([
        ("pengiriman agak lama", "REV-30", "Pengiriman", "pengiriman agak lama", "Negative", 0.55, 0.80, "Pengiriman", "ok"),
        ("barang mantap", "REV-31", "Produk / Barang", "barang mantap", "Positive", 0.94, 0.96, "Produk / Barang", "ok"),
    ])
    unresolved = _make_unresolved([
        ("tidak jelas maksudnya", "REV-32", "Penjual / Toko", "Penjual / Toko", "Penjual / Toko", "sentiment_unresolved"),
    ])
    reviews = _make_reviews([
        ("pengiriman agak lama", "REV-30", "Pengiriman", "ok", "", 1),
        ("barang mantap", "REV-31", "Produk / Barang", "ok", "", 1),
        ("tidak jelas maksudnya", "REV-32", "Penjual / Toko", "sentiment_unresolved", "Penjual / Toko", 1),
    ])
    summary = _make_aspect_summary({
        "Pengiriman": (0, 0, 1),
        "Produk / Barang": (1, 0, 0),
    })

    result = build_business_actions(
        preds,
        unresolved,
        reviews,
        summary,
        low_confidence_threshold=0.65,
    )
    tickets = result["action_tickets_df"]
    human_q = result["human_review_df"]

    assert tickets.empty
    assert len(human_q) == 2
    assert set(human_q["review_id"]) == {"REV-30", "REV-32"}
    assert "Sentiment unresolved" in set(human_q["queue_reason"])
    assert any("Low confidence" in r for r in human_q["queue_reason"])


def test_business_impact_metrics_and_top_aspect_simulation():
    preds = _make_predictions([
        ("kurir lambat", "R1", "Pengiriman", "kurir lambat", "Negative", 0.91, 0.95, "Pengiriman", "ok"),
        ("ongkir mahal dan lama", "R2", "Pengiriman", "ongkir mahal dan lama", "Negative", 0.85, 0.91, "Pengiriman", "ok"),
        ("dus penyok", "R3", "Packaging", "dus penyok", "Negative", 0.82, 0.89, "Packaging", "ok"),
        ("barang bagus", "R4", "Produk / Barang", "barang bagus", "Positive", 0.96, 0.97, "Produk / Barang", "ok"),
    ])
    unresolved = _make_unresolved([
        ("bingung", "R5", "Penjual / Toko", "Penjual / Toko", "Penjual / Toko", "sentiment_unresolved"),
    ])
    reviews = _make_reviews([
        ("kurir lambat", "R1", "Pengiriman", "ok", "", 1),
        ("ongkir mahal dan lama", "R2", "Pengiriman", "ok", "", 1),
        ("dus penyok", "R3", "Packaging", "ok", "", 1),
        ("barang bagus", "R4", "Produk / Barang", "ok", "", 1),
        ("bingung", "R5", "Penjual / Toko", "sentiment_unresolved", "Penjual / Toko", 1),
    ])
    summary = _make_aspect_summary({
        "Pengiriman": (0, 0, 2),
        "Packaging": (0, 0, 1),
        "Produk / Barang": (1, 0, 0),
    })

    result_60s = build_business_actions(
        preds, unresolved, reviews, summary, manual_seconds_per_review=60.0
    )
    result_120s = build_business_actions(
        preds, unresolved, reviews, summary, manual_seconds_per_review=120.0
    )

    impact = result_60s["impact_summary"]
    assert impact["total_reviews"] == 5
    assert impact["auto_routed_reviews_count"] == 4
    assert impact["auto_routed_rate_pct"] == 80.0
    assert impact["estimated_minutes_saved"] == 4.0
    assert result_120s["impact_summary"]["estimated_minutes_saved"] == 8.0
    assert impact["top_aspect"] == "Pengiriman"
    assert impact["top_aspect_owner"] == ASPECT_OWNER_MAP["Pengiriman"]
    assert impact["top_aspect_negative_count"] == 2
    assert impact["top_aspect_fix_reduction_pct"] == pytest.approx(66.7, abs=0.1)


def test_edge_cases_empty_all_positive_and_none_review_id():
    # Empty predictions
    empty_res = build_business_actions(
        _make_predictions([]),
        _make_unresolved([]),
        _make_reviews([]),
        _make_aspect_summary({}),
    )
    assert list(empty_res["action_tickets_df"].columns) == ACTION_TICKET_COLUMNS
    assert list(empty_res["human_review_df"].columns) == HUMAN_REVIEW_COLUMNS
    assert list(empty_res["aspect_priority_df"].columns) == ASPECT_PRIORITY_COLUMNS
    assert list(empty_res["team_workload_df"].columns) == TEAM_WORKLOAD_COLUMNS
    assert empty_res["impact_summary"]["top_aspect"] is None
    assert empty_res["impact_summary"]["top_aspect_fix_reduction_pct"] == 0.0

    # All positive with review_id=None (multiline mode)
    pos_preds = _make_predictions([
        ("produk mantap", None, "Produk / Barang", "produk mantap", "Positive", 0.95, 0.97, "Produk / Barang", "ok"),
    ])
    pos_reviews = _make_reviews([
        ("produk mantap", None, "Produk / Barang", "ok", "", 1),
    ])
    pos_summary = _make_aspect_summary({"Produk / Barang": (1, 0, 0)})
    pos_res = build_business_actions(pos_preds, _make_unresolved([]), pos_reviews, pos_summary)
    assert pos_res["action_tickets_df"].empty
    assert pos_res["impact_summary"]["top_aspect"] is None
    assert pos_res["impact_summary"]["top_aspect_fix_reduction_pct"] == 0.0
    assert pos_res["impact_summary"]["auto_routed_rate_pct"] == 100.0


def test_export_tickets_csv_sanitizes_formulas_and_json_is_valid():
    preds = _make_predictions([
        ("=CMD() barang rusak", "REV-99", "Produk / Barang", "=CMD() barang rusak", "Negative", 0.90, 0.95, "Produk / Barang", "ok"),
    ])
    reviews = _make_reviews([
        ("=CMD() barang rusak", "REV-99", "Produk / Barang", "ok", "", 1),
    ])
    summary = _make_aspect_summary({"Produk / Barang": (0, 0, 1)})
    res = build_business_actions(preds, _make_unresolved([]), reviews, summary)

    csv_payload = export_tickets_csv(res["action_tickets_df"])
    assert csv_payload.startswith("\ufeff")
    assert "'=CMD() barang rusak" in csv_payload

    json_payload = export_tickets_json(res["action_tickets_df"], res["impact_summary"])
    parsed = json.loads(json_payload)
    assert "generated_at" in parsed
    assert parsed["summary"]["total_action_tickets"] == 1
    assert len(parsed["tickets"]) == 1
    assert parsed["tickets"][0]["ticket_id"] == "TKT-0001"
