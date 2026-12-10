import math

import pandas as pd

from config.settings import ABSA_ASPECT_NAMES

PREDICTION_COLUMNS = [
    "review",
    "review_id",
    "aspect",
    "evidence_text",
    "sentiment",
    "confidence",
    "detection_prob",
    "category",
    "status",
]

UNRESOLVED_COLUMNS = [
    "review",
    "review_id",
    "aspect",
    "detected_aspects",
    "unresolved_aspects",
    "status",
]

REVIEW_COLUMNS = [
    "review",
    "review_id",
    "category",
    "status",
    "unresolved_aspects",
    "aspect_count",
]


ASPECT_EXPORT_RENAME = {
    "aspect": "Aspect",
    "total": "Total",
    "share_percentage": "Share Percentage",
    "positive_percentage": "Positive Percentage",
    "neutral_percentage": "Neutral Percentage",
    "negative_percentage": "Negative Percentage",
}

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value):
    """Neutralize spreadsheet formula injection (DDE/CSV injection) on export."""
    if not isinstance(value, str) or not value:
        return value
    if value.lstrip().startswith(_FORMULA_PREFIXES) or value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def sanitize_csv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` safe for Excel CSV export (utf-8-sig)."""
    if df is None or df.empty:
        return df
    safe = df.copy()
    for col in safe.columns:
        if safe[col].dtype == object or pd.api.types.is_string_dtype(safe[col]):
            safe[col] = safe[col].map(sanitize_csv_cell)
    return safe


def format_aspect_summary_export(aspect_summary):
    """Rename aspect_summary headers for CSV/display export while keeping chart schema intact."""
    return aspect_summary.rename(columns=ASPECT_EXPORT_RENAME)


def _normalize_sentiment(label):
    """Normalize sentiment label to Positive, Neutral, or Negative."""
    normalized = str(label).strip().title()
    normalized = {
        "Positif": "Positive",
        "Negatif": "Negative",
        "Netral": "Neutral",
    }.get(normalized, normalized)
    if normalized not in {"Positive", "Neutral", "Negative"}:
        raise ValueError(
            "The API returned an unsupported sentiment label. "
            "Expected Positive, Neutral, or Negative."
        )
    return normalized


def _validate_unit_interval(value, field_name):
    """Validate finite numeric probability in [0, 1]."""
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field_name} value: {value!r}") from exc
    if not math.isfinite(numeric) or not (0.0 <= numeric <= 1.0):
        raise ValueError(f"{field_name} values must be between 0 and 1.")
    return numeric


def _empty_sentiment_summary():
    return pd.DataFrame({
        "sentiment": ["Positive", "Neutral", "Negative"],
        "count": [0, 0, 0],
        "percentage": [0.0, 0.0, 0.0],
    })


def _empty_aspect_summary():
    n = len(ABSA_ASPECT_NAMES)
    return pd.DataFrame({
        "aspect": list(ABSA_ASPECT_NAMES),
        "Positive": [0] * n,
        "Neutral": [0] * n,
        "Negative": [0] * n,
        "total": [0] * n,
        "share_percentage": [0.0] * n,
        "positive_percentage": [0.0] * n,
        "neutral_percentage": [0.0] * n,
        "negative_percentage": [0.0] * n,
    })


def build_analysis(api_result):
    """Unfold per-review ABSA API predictions into aspect-level analytics tables."""
    if not isinstance(api_result, dict):
        raise ValueError("The API response must be a JSON object.")

    predictions = api_result.get("predictions", [])
    if not isinstance(predictions, list):
        raise ValueError("Invalid API predictions format.")
    if not predictions:
        raise ValueError("The API returned no predictions.")

    long_rows = []
    unresolved_rows = []
    review_rows = []

    for item in predictions:
        if not isinstance(item, dict):
            raise ValueError("Each prediction item must be a JSON object.")
        if "review" not in item:
            raise ValueError("Missing required API response field: review")

        review_text = "" if item.get("review") is None else str(item.get("review"))
        review_id = item.get("review_id")
        raw_detected = item.get("detected_aspects")
        if raw_detected is None:
            raw_detected = []
        if not isinstance(raw_detected, list):
            raise ValueError("detected_aspects must be a list.")

        cleaned_detected = []
        for entry_aspect in raw_detected:
            if not isinstance(entry_aspect, str):
                raise ValueError("detected_aspects must contain strings.")
            stripped_aspect = entry_aspect.strip()
            if stripped_aspect:
                cleaned_detected.append(stripped_aspect)
        detected_aspects = list(dict.fromkeys(cleaned_detected))

        det_probs = item.get("det_probs") or {}
        if not isinstance(det_probs, dict):
            raise ValueError("det_probs must be an object.")

        aspect_sentiment = item.get("aspect_sentiment") or {}
        if not isinstance(aspect_sentiment, dict):
            raise ValueError("aspect_sentiment must be an object.")

        aspect_evidence = item.get("aspect_evidence") or {}
        if not isinstance(aspect_evidence, dict):
            aspect_evidence = {}

        def _evidence_text(aspect):
            span = aspect_evidence.get(aspect)
            if isinstance(span, dict) and span.get("text"):
                text_val = str(span["text"]).strip()
                return text_val or None
            return None

        raw_unresolved = item.get("unresolved_aspects") or []
        if not isinstance(raw_unresolved, list):
            raise ValueError("unresolved_aspects must be a list.")
        cleaned_unresolved = [
            str(a).strip() for a in raw_unresolved if isinstance(a, str) and a.strip()
        ]

        raw_status = str(item.get("status", "ok")).strip().lower()

        missing_for_detected = []
        for aspect in detected_aspects:
            entry = aspect_sentiment.get(aspect)
            if (
                not isinstance(entry, dict)
                or entry.get("sentiment") is None
                or entry.get("prob_positive") is None
            ):
                missing_for_detected.append(aspect)

        orphan_sentiments = [
            aspect for aspect in aspect_sentiment.keys()
            if aspect not in detected_aspects
        ]

        is_unresolved = (
            raw_status == "sentiment_unresolved"
            or bool(cleaned_unresolved)
            or bool(missing_for_detected)
            or bool(orphan_sentiments)
        )

        category = ", ".join(detected_aspects)

        if not is_unresolved and raw_status != "ok":
            raise ValueError(f"Unsupported prediction status: {raw_status!r}")

        # Unresolved is decided PER ASPECT. A review that produced usable aspect
        # scores keeps those rows in predictions_df; failed aspects go only to unresolved_df.
        merged_unresolved = list(dict.fromkeys(
            cleaned_unresolved + missing_for_detected + orphan_sentiments
        ))
        unresolved_set = set(merged_unresolved)
        unresolved_text = ", ".join(merged_unresolved)

        if merged_unresolved:
            for aspect in merged_unresolved:
                unresolved_rows.append({
                    "review": review_text,
                    "review_id": review_id,
                    "aspect": aspect,
                    "detected_aspects": category,
                    "unresolved_aspects": unresolved_text,
                    "status": "sentiment_unresolved",
                })
        elif is_unresolved:
            # Preserve sentiment_unresolved status even when unresolved_aspects is empty.
            unresolved_rows.append({
                "review": review_text,
                "review_id": review_id,
                "aspect": "",
                "detected_aspects": category,
                "unresolved_aspects": "",
                "status": "sentiment_unresolved",
            })

        review_rows.append({
            "review": review_text,
            "review_id": review_id,
            "category": category,
            "status": "sentiment_unresolved" if is_unresolved else "ok",
            "unresolved_aspects": unresolved_text,
            "aspect_count": len(detected_aspects),
        })

        for aspect in detected_aspects:
            if aspect in unresolved_set:
                continue  # never double-count or crash on partial dict
            entry = aspect_sentiment.get(aspect)
            sentiment = _normalize_sentiment(entry["sentiment"])
            prob_positive = _validate_unit_interval(
                entry["prob_positive"],
                "prob_positive",
            )
            raw_confidence = entry.get("confidence")
            if raw_confidence is None:
                confidence = max(prob_positive, 1.0 - prob_positive)
            else:
                confidence = _validate_unit_interval(raw_confidence, "confidence")

            raw_det_prob = det_probs.get(aspect)
            detection_prob = (
                _validate_unit_interval(raw_det_prob, "detection_prob")
                if raw_det_prob is not None
                else None
            )

            long_rows.append({
                "review": review_text,
                "review_id": review_id,
                "aspect": aspect,
                "evidence_text": _evidence_text(aspect),
                "sentiment": sentiment,
                "confidence": confidence,
                "detection_prob": detection_prob,
                "category": category,
                "status": "ok",
            })

    predictions_df = pd.DataFrame(long_rows, columns=PREDICTION_COLUMNS)
    unresolved_df = pd.DataFrame(unresolved_rows, columns=UNRESOLVED_COLUMNS)
    reviews_df = pd.DataFrame(review_rows, columns=REVIEW_COLUMNS)

    if predictions_df.empty:
        sentiment_summary = _empty_sentiment_summary()
        aspect_summary = _empty_aspect_summary()
    else:
        if "Neutral" in set(predictions_df["sentiment"]):
            sentiment_labels = ["Positive", "Neutral", "Negative"]
        else:
            sentiment_labels = ["Positive", "Negative"]
        sentiment_summary = (
            predictions_df["sentiment"]
            .value_counts()
            .reindex(sentiment_labels, fill_value=0)
            .rename_axis("sentiment")
            .reset_index(name="count")
        )
        sentiment_summary["percentage"] = (
            sentiment_summary["count"] / len(predictions_df) * 100
        ).round(2)

        extra_aspects = [
            a for a in predictions_df["aspect"].unique()
            if a not in ABSA_ASPECT_NAMES
        ]
        aspect_index = list(ABSA_ASPECT_NAMES) + extra_aspects

        aspect_summary = (
            predictions_df.groupby(["aspect", "sentiment"])
            .size()
            .unstack(fill_value=0)
            .reindex(
                index=aspect_index,
                columns=sentiment_labels,
                fill_value=0,
            )
            .reset_index()
            .rename(columns={"index": "aspect"})
        )
        aspect_summary.columns.name = None
        for label in ["Positive", "Negative"]:
            if label not in aspect_summary.columns:
                aspect_summary[label] = 0
        aspect_summary["total"] = aspect_summary[sentiment_labels].sum(axis=1)
        aspect_summary["share_percentage"] = (
            aspect_summary["total"].div(len(predictions_df)).mul(100).round(2)
        )
        total_safe = aspect_summary["total"].where(aspect_summary["total"] > 0)
        aspect_summary["positive_percentage"] = (
            aspect_summary["Positive"].div(total_safe).mul(100).fillna(0.0).round(2)
        )
        aspect_summary["negative_percentage"] = (
            aspect_summary["Negative"].div(total_safe).mul(100).fillna(0.0).round(2)
        )
        if "Neutral" in aspect_summary.columns:
            aspect_summary["neutral_percentage"] = (
                aspect_summary["Neutral"].div(total_safe).mul(100).fillna(0.0).round(2)
            )

    resolved_mentions = int(len(predictions_df))
    unresolved_mentions = int(len(unresolved_df))
    detected_mentions = resolved_mentions + unresolved_mentions
    bases = {
        "total_reviews": int(len(reviews_df)),
        "total_aspect_mentions": resolved_mentions,
        "unresolved_aspect_mentions": unresolved_mentions,
        "detected_aspect_mentions": detected_mentions,
        "coverage_percentage": (
            round(resolved_mentions / detected_mentions * 100, 2)
            if detected_mentions
            else 0.0
        ),
        "note": (
            "Percentages use resolved (review, aspect) mentions as the denominator; "
            "unresolved mentions are reported separately."
        ),
    }

    return {
        "predictions_df": predictions_df,
        "unresolved_df": unresolved_df,
        "reviews_df": reviews_df,
        "sentiment_summary": sentiment_summary,
        "aspect_summary": aspect_summary,
        "bases": bases,
    }
