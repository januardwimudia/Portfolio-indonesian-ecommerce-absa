from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import re
from typing import Any

import pandas as pd

from config.settings import ABSA_ASPECT_NAMES
from src.services.analytics import sanitize_csv_dataframe

DEFAULT_OWNER_TEAM = "General Operations"
DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.65
DEFAULT_HIGH_PRIORITY_CONFIDENCE = 0.80
DEFAULT_MANUAL_SECONDS_PER_REVIEW = 45.0

ASPECT_OWNER_MAP: dict[str, str] = {
    "Pengiriman": "Logistics & Fulfillment",
    "Produk / Barang": "Product QA & Sourcing",
    "Penjual / Toko": "Customer Service & Seller Ops",
    "Packaging": "Warehouse & Packaging Ops",
    "Kesesuaian Produk": "Catalog & Merchandising",
}

ASPECT_ACTION_PLAYBOOK: dict[str, str] = {
    "Pengiriman": "Flag late courier lanes and escalate missed delivery SLAs.",
    "Produk / Barang": "Pull defective supplier batches and tighten incoming QA checks.",
    "Penjual / Toko": "Review slow seller chat replies and enforce response-time SLAs.",
    "Packaging": "Add extra bubble wrap or stiffer boxes for fragile SKUs.",
    "Kesesuaian Produk": "Fix mismatched listing photos, variant options, and SKU specs.",
}
DEFAULT_ACTION_PLAYBOOK = "Read the complaint span and assign it to the right ops owner."

HIGH_IMPACT_ASPECTS: set[str] = {
    "Pengiriman",
    "Produk / Barang",
    "Kesesuaian Produk",
}

CRITICAL_KEYWORDS_PATTERN = re.compile(
    r"\b(?:rusak|pecah|palsu|kw|cacat|hilang|bocor|salah kirim|tidak sesuai|"
    r"penipu|penipuan|refund|retur|hancur|sobek|expired|kadaluarsa)\b",
    re.IGNORECASE,
)

PRIORITY_ORDER: dict[str, int] = {
    "High": 0,
    "Medium": 1,
    "Low": 2,
}

ACTION_TICKET_COLUMNS: list[str] = [
    "ticket_id",
    "review_id",
    "aspect",
    "owner_team",
    "priority",
    "priority_reason",
    "confidence",
    "is_split_ticket",
    "is_hidden_complaint",
    "evidence_text",
    "review",
]

HUMAN_REVIEW_COLUMNS: list[str] = [
    "review_id",
    "aspect",
    "owner_team",
    "sentiment",
    "confidence",
    "queue_reason",
    "evidence_text",
    "review",
]

ASPECT_PRIORITY_COLUMNS: list[str] = [
    "aspect",
    "owner_team",
    "total_mentions",
    "negative_mentions",
    "negative_rate_pct",
    "share_of_all_negatives_pct",
    "high_priority_tickets",
    "priority_score",
    "priority_tier",
    "recommended_action",
]

TEAM_WORKLOAD_COLUMNS: list[str] = [
    "owner_team",
    "total_tickets",
    "high",
    "medium",
    "low",
]


def get_owner_team(aspect: str | None) -> str:
    """Return the operational team responsible for `aspect`."""
    if not isinstance(aspect, str):
        return DEFAULT_OWNER_TEAM
    cleaned = aspect.strip()
    return ASPECT_OWNER_MAP.get(cleaned, DEFAULT_OWNER_TEAM)


def get_recommended_action(aspect: str | None) -> str:
    """Return the operational action playbook for `aspect`."""
    if not isinstance(aspect, str):
        return DEFAULT_ACTION_PLAYBOOK
    cleaned = aspect.strip()
    return ASPECT_ACTION_PLAYBOOK.get(cleaned, DEFAULT_ACTION_PLAYBOOK)


def has_critical_keyword(text: str | None) -> bool:
    """Return True if `text` contains a high-severity complaint keyword."""
    if text is None:
        return False
    return bool(CRITICAL_KEYWORDS_PATTERN.search(str(text)))


def classify_ticket_priority(
    aspect: str,
    confidence: float,
    text: str,
    negative_aspects_in_review: int,
    high_priority_confidence: float = DEFAULT_HIGH_PRIORITY_CONFIDENCE,
) -> tuple[str, str]:
    """Determine ticket priority (`High`/`Medium`/`Low`) and its reason."""
    if has_critical_keyword(text):
        return ("High", "Critical keyword detected")
    if negative_aspects_in_review >= 2 and confidence >= high_priority_confidence:
        return ("High", "Multi-aspect complaint (high confidence)")
    if confidence >= 0.90 and aspect in HIGH_IMPACT_ASPECTS:
        return ("High", "High-confidence critical aspect")
    if confidence >= high_priority_confidence:
        return ("Medium", "High-confidence negative")
    if negative_aspects_in_review >= 2:
        return ("Medium", "Multi-aspect complaint")
    return ("Low", "Standard negative mention")


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def _safe_review_id(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if pd.isna(value):
        return None
    return value


def _review_key(review_id: Any, review_text: Any) -> str:
    cleaned_id = _safe_review_id(review_id)
    if cleaned_id is not None and str(cleaned_id).strip():
        return f"id:{str(cleaned_id).strip()}"
    return f"text:{_safe_text(review_text)}"


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def _non_empty_evidence(evidence_text: Any, review_text: str) -> str:
    ev = _safe_text(evidence_text).strip()
    return ev if ev else review_text


def _ensure_df(df: pd.DataFrame | None, columns: list[str]) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(columns=columns)
    return df


def build_business_actions(
    predictions_df: pd.DataFrame,
    unresolved_df: pd.DataFrame,
    reviews_df: pd.DataFrame,
    aspect_summary: pd.DataFrame,
    *,
    low_confidence_threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD,
    manual_seconds_per_review: float = DEFAULT_MANUAL_SECONDS_PER_REVIEW,
) -> dict[str, Any]:
    """Transform ABSA predictions into routed action tickets, priorities, and impact KPIs."""
    preds = _ensure_df(
        predictions_df,
        ["review", "review_id", "aspect", "evidence_text", "sentiment", "confidence"],
    )
    unresolved = _ensure_df(
        unresolved_df,
        ["review", "review_id", "aspect", "detected_aspects", "unresolved_aspects", "status"],
    )
    reviews = _ensure_df(
        reviews_df,
        ["review", "review_id", "category", "status", "unresolved_aspects", "aspect_count"],
    )

    neg_count_by_review: dict[str, int] = {}
    resolved_aspects_by_review: dict[str, int] = {}
    sentiments_by_review: dict[str, set[str]] = {}

    if not preds.empty:
        for row in preds.itertuples(index=False):
            r_text = _safe_text(getattr(row, "review", ""))
            r_id = getattr(row, "review_id", None)
            r_key = _review_key(r_id, r_text)
            sentiment = _safe_text(getattr(row, "sentiment", "")).strip()

            resolved_aspects_by_review[r_key] = resolved_aspects_by_review.get(r_key, 0) + 1
            sentiments_by_review.setdefault(r_key, set()).add(sentiment)
            if sentiment == "Negative":
                neg_count_by_review[r_key] = neg_count_by_review.get(r_key, 0) + 1

    mixed_sentiment_reviews: set[str] = {
        r_key
        for r_key, sents in sentiments_by_review.items()
        if "Negative" in sents and bool(sents.intersection({"Positive", "Neutral"}))
    }

    # --- Human Review Queue (unresolved + low-confidence resolved mentions) ---
    human_rows: list[dict[str, Any]] = []
    human_review_keys: set[str] = set()

    if not unresolved.empty:
        for row in unresolved.itertuples(index=False):
            r_text = _safe_text(getattr(row, "review", ""))
            r_id = _safe_review_id(getattr(row, "review_id", None))
            aspect = _safe_text(getattr(row, "aspect", "")).strip()
            if not aspect:
                aspect = _safe_text(getattr(row, "detected_aspects", "")).strip() or "—"
            human_review_keys.add(_review_key(r_id, r_text))
            human_rows.append({
                "review_id": r_id,
                "aspect": aspect,
                "owner_team": get_owner_team(aspect),
                "sentiment": "Unresolved",
                "confidence": float("nan"),
                "queue_reason": "Sentiment unresolved",
                "evidence_text": r_text,
                "review": r_text,
            })

    if not preds.empty:
        for row in preds.itertuples(index=False):
            conf = _safe_float(getattr(row, "confidence", 0.0), 0.0)
            if conf < low_confidence_threshold:
                r_text = _safe_text(getattr(row, "review", ""))
                r_id = _safe_review_id(getattr(row, "review_id", None))
                aspect = _safe_text(getattr(row, "aspect", "")).strip()
                sentiment = _safe_text(getattr(row, "sentiment", "")).strip()
                evidence_display = _non_empty_evidence(
                    getattr(row, "evidence_text", None),
                    r_text,
                )
                human_review_keys.add(_review_key(r_id, r_text))
                human_rows.append({
                    "review_id": r_id,
                    "aspect": aspect,
                    "owner_team": get_owner_team(aspect),
                    "sentiment": sentiment,
                    "confidence": conf,
                    "queue_reason": f"Low confidence (< {low_confidence_threshold:.0%})",
                    "evidence_text": evidence_display,
                    "review": r_text,
                })

    human_review_df = pd.DataFrame(human_rows, columns=HUMAN_REVIEW_COLUMNS)

    # --- Action Tickets (Negative mentions meeting confidence threshold) ---
    candidate_tickets: list[dict[str, Any]] = []
    tickets_per_review: dict[str, int] = {}

    if not preds.empty:
        for row in preds.itertuples(index=False):
            sentiment = _safe_text(getattr(row, "sentiment", "")).strip()
            conf = _safe_float(getattr(row, "confidence", 0.0), 0.0)
            if sentiment != "Negative" or conf < low_confidence_threshold:
                continue

            r_text = _safe_text(getattr(row, "review", ""))
            r_id = _safe_review_id(getattr(row, "review_id", None))
            r_key = _review_key(r_id, r_text)
            aspect = _safe_text(getattr(row, "aspect", "")).strip()
            evidence_display = _non_empty_evidence(
                getattr(row, "evidence_text", None),
                r_text,
            )
            neg_in_review = neg_count_by_review.get(r_key, 1)
            priority, priority_reason = classify_ticket_priority(
                aspect=aspect,
                confidence=conf,
                text=f"{evidence_display} {r_text}",
                negative_aspects_in_review=neg_in_review,
            )

            tickets_per_review[r_key] = tickets_per_review.get(r_key, 0) + 1
            candidate_tickets.append({
                "_review_key": r_key,
                "review_id": r_id,
                "aspect": aspect,
                "owner_team": get_owner_team(aspect),
                "priority": priority,
                "priority_reason": priority_reason,
                "confidence": conf,
                "is_hidden_complaint": r_key in mixed_sentiment_reviews,
                "evidence_text": evidence_display,
                "review": r_text,
            })

    for ticket in candidate_tickets:
        r_key = ticket.pop("_review_key")
        ticket["is_split_ticket"] = tickets_per_review.get(r_key, 0) >= 2

    candidate_tickets.sort(
        key=lambda t: (
            PRIORITY_ORDER.get(t["priority"], 99),
            -t["confidence"],
            "" if t["review_id"] is None else str(t["review_id"]),
            t["aspect"],
        )
    )

    for idx, ticket in enumerate(candidate_tickets, start=1):
        ticket["ticket_id"] = f"TKT-{idx:04d}"

    action_tickets_df = pd.DataFrame(candidate_tickets, columns=ACTION_TICKET_COLUMNS)

    # --- Team Workload Summary ---
    if action_tickets_df.empty:
        team_workload_df = pd.DataFrame(columns=TEAM_WORKLOAD_COLUMNS)
    else:
        team_rows = []
        for team, group in action_tickets_df.groupby("owner_team", sort=False):
            counts = group["priority"].value_counts()
            high_c = int(counts.get("High", 0))
            med_c = int(counts.get("Medium", 0))
            low_c = int(counts.get("Low", 0))
            team_rows.append({
                "owner_team": team,
                "total_tickets": int(len(group)),
                "high": high_c,
                "medium": med_c,
                "low": low_c,
            })
        team_workload_df = (
            pd.DataFrame(team_rows, columns=TEAM_WORKLOAD_COLUMNS)
            .sort_values(
                by=["total_tickets", "high", "owner_team"],
                ascending=[False, False, True],
            )
            .reset_index(drop=True)
        )

    # --- Aspect Priority Matrix ---
    high_by_aspect: dict[str, int] = {}
    if not action_tickets_df.empty:
        high_subset = action_tickets_df[action_tickets_df["priority"] == "High"]
        if not high_subset.empty:
            high_by_aspect = {
                str(aspect): int(count)
                for aspect, count in high_subset["aspect"].value_counts().items()
            }

    if aspect_summary is None or not isinstance(aspect_summary, pd.DataFrame) or aspect_summary.empty:
        aspect_source_rows = [
            {"aspect": aspect, "total": 0, "Negative": 0}
            for aspect in ABSA_ASPECT_NAMES
        ]
        aspect_df_source = pd.DataFrame(aspect_source_rows)
    else:
        aspect_df_source = aspect_summary

    total_negative_all = int(
        pd.to_numeric(aspect_df_source.get("Negative", 0), errors="coerce").fillna(0).sum()
    ) if "Negative" in aspect_df_source.columns else 0

    priority_rows: list[dict[str, Any]] = []
    for row in aspect_df_source.itertuples(index=False):
        aspect = _safe_text(getattr(row, "aspect", "")).strip()
        if not aspect:
            continue
        total_mentions = int(_safe_float(getattr(row, "total", 0), 0.0))
        negative_mentions = int(_safe_float(getattr(row, "Negative", 0), 0.0))
        neg_rate = (
            round(negative_mentions / total_mentions * 100.0, 1)
            if total_mentions > 0
            else 0.0
        )
        share_all_neg = (
            round(negative_mentions / total_negative_all * 100.0, 1)
            if total_negative_all > 0
            else 0.0
        )
        priority_score = round(negative_mentions * (1.0 + neg_rate / 100.0), 2)
        priority_rows.append({
            "aspect": aspect,
            "owner_team": get_owner_team(aspect),
            "total_mentions": total_mentions,
            "negative_mentions": negative_mentions,
            "negative_rate_pct": neg_rate,
            "share_of_all_negatives_pct": share_all_neg,
            "high_priority_tickets": high_by_aspect.get(aspect, 0),
            "priority_score": priority_score,
            "priority_tier": "No Action",
            "recommended_action": get_recommended_action(aspect),
        })

    priority_rows.sort(
        key=lambda r: (-r["priority_score"], -r["negative_mentions"], r["aspect"])
    )
    active_rank = 0
    for row in priority_rows:
        if row["negative_mentions"] <= 0:
            row["priority_tier"] = "No Action"
        else:
            active_rank += 1
            if active_rank == 1:
                row["priority_tier"] = "P1 - Immediate"
            elif active_rank == 2:
                row["priority_tier"] = "P2 - High"
            else:
                row["priority_tier"] = "P3 - Monitor"

    aspect_priority_df = pd.DataFrame(priority_rows, columns=ASPECT_PRIORITY_COLUMNS)

    # --- Business Impact Summary ---
    if not reviews.empty:
        review_keys = [
            _review_key(getattr(row, "review_id", None), getattr(row, "review", ""))
            for row in reviews.itertuples(index=False)
        ]
        total_reviews = len(reviews)
        auto_routed_reviews_count = max(
            0,
            sum(1 for r_key in review_keys if r_key not in human_review_keys),
        )
    else:
        all_keys = set(resolved_aspects_by_review.keys()) | human_review_keys
        total_reviews = len(all_keys)
        auto_routed_reviews_count = max(0, len(all_keys - human_review_keys))

    auto_routed_rate_pct = (
        round(auto_routed_reviews_count / total_reviews * 100.0, 1)
        if total_reviews > 0
        else 0.0
    )

    total_mentions = int(len(preds))
    total_negative_mentions = (
        int((preds["sentiment"] == "Negative").sum()) if not preds.empty else 0
    )

    high_priority_tickets = (
        int((action_tickets_df["priority"] == "High").sum())
        if not action_tickets_df.empty
        else 0
    )
    medium_priority_tickets = (
        int((action_tickets_df["priority"] == "Medium").sum())
        if not action_tickets_df.empty
        else 0
    )
    low_priority_tickets = (
        int((action_tickets_df["priority"] == "Low").sum())
        if not action_tickets_df.empty
        else 0
    )

    multi_aspect_reviews_count = sum(
        1 for count in resolved_aspects_by_review.values() if count >= 2
    )
    mixed_sentiment_reviews_count = len(mixed_sentiment_reviews)
    hidden_complaints_recovered = sum(
        neg_count_by_review.get(r_key, 0) for r_key in mixed_sentiment_reviews
    )
    split_ticket_reviews_count = sum(
        1 for count in tickets_per_review.values() if count >= 2
    )

    manual_secs = float(manual_seconds_per_review)
    estimated_minutes_saved = round((auto_routed_reviews_count * manual_secs) / 60.0, 1)
    estimated_hours_saved = round(estimated_minutes_saved / 60.0, 2)

    if not aspect_priority_df.empty and int(aspect_priority_df.iloc[0]["negative_mentions"]) > 0:
        top_row = aspect_priority_df.iloc[0]
        top_aspect = str(top_row["aspect"])
        top_aspect_owner = str(top_row["owner_team"])
        top_aspect_negative_count = int(top_row["negative_mentions"])
        top_aspect_fix_reduction_pct = float(top_row["share_of_all_negatives_pct"])
    else:
        top_aspect = None
        top_aspect_owner = None
        top_aspect_negative_count = 0
        top_aspect_fix_reduction_pct = 0.0

    impact_summary: dict[str, Any] = {
        "total_reviews": total_reviews,
        "total_mentions": total_mentions,
        "total_negative_mentions": total_negative_mentions,
        "total_action_tickets": int(len(action_tickets_df)),
        "high_priority_tickets": high_priority_tickets,
        "medium_priority_tickets": medium_priority_tickets,
        "low_priority_tickets": low_priority_tickets,
        "human_review_count": int(len(human_review_df)),
        "auto_routed_reviews_count": auto_routed_reviews_count,
        "auto_routed_rate_pct": auto_routed_rate_pct,
        "multi_aspect_reviews_count": multi_aspect_reviews_count,
        "mixed_sentiment_reviews_count": mixed_sentiment_reviews_count,
        "hidden_complaints_recovered": hidden_complaints_recovered,
        "split_ticket_reviews_count": split_ticket_reviews_count,
        "manual_seconds_per_review": manual_secs,
        "estimated_minutes_saved": estimated_minutes_saved,
        "estimated_hours_saved": estimated_hours_saved,
        "top_aspect": top_aspect,
        "top_aspect_owner": top_aspect_owner,
        "top_aspect_negative_count": top_aspect_negative_count,
        "top_aspect_fix_reduction_pct": top_aspect_fix_reduction_pct,
    }

    return {
        "action_tickets_df": action_tickets_df,
        "human_review_df": human_review_df,
        "aspect_priority_df": aspect_priority_df,
        "team_workload_df": team_workload_df,
        "impact_summary": impact_summary,
    }


def export_tickets_csv(action_tickets_df: pd.DataFrame | None) -> str:
    """Serialize action tickets to a formula-sanitized `;`-delimited CSV with UTF-8 BOM."""
    df = _ensure_df(action_tickets_df, ACTION_TICKET_COLUMNS)
    safe_df = sanitize_csv_dataframe(df)
    return "\ufeff" + safe_df.to_csv(index=False, sep=";")


def _json_clean_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return _json_clean_value(value.item())
    return value


def export_tickets_json(
    action_tickets_df: pd.DataFrame | None,
    impact_summary: dict[str, Any] | None = None,
) -> str:
    """Serialize action tickets and summary metadata to formatted JSON."""
    df = _ensure_df(action_tickets_df, ACTION_TICKET_COLUMNS)
    records = [
        {key: _json_clean_value(val) for key, val in record.items()}
        for record in df.to_dict(orient="records")
    ]
    cleaned_summary = {
        key: _json_clean_value(val)
        for key, val in (impact_summary or {}).items()
    }
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": cleaned_summary,
        "tickets": records,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
