import json
import os
import shutil
import time
import uuid
from datetime import datetime

import pandas as pd

from config.settings import REPORTS_DIR
from src.services.analytics import (
    format_aspect_summary_export,
    sanitize_csv_dataframe,
)


def _count_aspect_sentiments_from_predictions(predictions: list[dict]) -> tuple[int, int, int]:
    """Count resolved aspect-level sentiments from ABSA prediction payloads."""
    pos = neu = neg = 0
    for item in predictions:
        if not isinstance(item, dict):
            continue
        aspect_sent = item.get("aspect_sentiment")
        if isinstance(aspect_sent, dict):
            for entry in aspect_sent.values():
                if not isinstance(entry, dict):
                    continue
                label = str(entry.get("sentiment", "")).strip().title()
                if label in {"Positive", "Positif"}:
                    pos += 1
                elif label in {"Neutral", "Netral"}:
                    neu += 1
                elif label in {"Negative", "Negatif"}:
                    neg += 1
    return pos, neu, neg


def _count_unresolved_mentions(predictions: list[dict]) -> int:
    """Count unresolved aspect mentions (not reviews) from prediction payloads."""
    total = 0
    for item in predictions:
        if not isinstance(item, dict):
            continue
        unresolved_list = item.get("unresolved_aspects")
        if isinstance(unresolved_list, list) and unresolved_list:
            total += len(unresolved_list)
        elif str(item.get("status", "ok")).strip().lower() == "sentiment_unresolved":
            total += 1
    return total


def save_aggregate_report(
    api_result,
    sentiment_summary,
    aspect_summary,
    source="Unknown",
    unresolved_count=None,
):
    predictions = api_result.get("predictions", [])

    if not isinstance(predictions, list):
        raise ValueError("Format predictions dari API tidak valid.")

    batch_id = (
        datetime.now().strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid.uuid4().hex[:8]
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    batch_dir = REPORTS_DIR / batch_id
    tmp_dir = REPORTS_DIR / f".tmp_{batch_id}"
    tmp_dir.mkdir(parents=True, exist_ok=False)

    sentiment_path = batch_dir / "sentiment_summary.csv"
    aspect_path = batch_dir / "aspect_summary.csv"
    metadata_path = batch_dir / "summary.json"

    try:
        sanitize_csv_dataframe(sentiment_summary).to_csv(
            tmp_dir / "sentiment_summary.csv",
            index=False,
            encoding="utf-8-sig",
            sep=";",
        )

        sanitize_csv_dataframe(format_aspect_summary_export(aspect_summary)).to_csv(
            tmp_dir / "aspect_summary.csv",
            index=False,
            encoding="utf-8-sig",
            sep=";",
        )

        total_reviews = api_result.get("total_reviews", len(predictions))

        if (
            isinstance(sentiment_summary, pd.DataFrame)
            and {"sentiment", "count"}.issubset(sentiment_summary.columns)
        ):
            counts_map = dict(
                zip(sentiment_summary["sentiment"], sentiment_summary["count"])
            )
            positive_count = int(counts_map.get("Positive", 0))
            neutral_count = int(counts_map.get("Neutral", 0))
            negative_count = int(counts_map.get("Negative", 0))
        else:
            positive_count, neutral_count, negative_count = _count_aspect_sentiments_from_predictions(predictions)

        total_aspect_mentions = int(
            aspect_summary["total"].sum()
            if isinstance(aspect_summary, pd.DataFrame) and "total" in aspect_summary.columns
            else positive_count + neutral_count + negative_count
        )

        if unresolved_count is None:
            unresolved_mentions = _count_unresolved_mentions(predictions)
        else:
            unresolved_mentions = int(unresolved_count or 0)

        detected_mentions = total_aspect_mentions + unresolved_mentions
        sentiment_percentage = (
            {
                str(row["sentiment"]): float(row["percentage"])
                for _, row in sentiment_summary.iterrows()
            }
            if isinstance(sentiment_summary, pd.DataFrame) and "percentage" in sentiment_summary.columns
            else {}
        )
        aspect_share_percentage = (
            {
                str(row["aspect"]): float(row["share_percentage"])
                for _, row in aspect_summary.iterrows()
            }
            if isinstance(aspect_summary, pd.DataFrame) and "share_percentage" in aspect_summary.columns
            else {}
        )

        metadata = {
            "batch_id": batch_id,
            "created_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "source": source or "Unknown",
            "total_reviews": int(total_reviews),
            "total_aspect_mentions": total_aspect_mentions,
            "unresolved_aspect_mentions": unresolved_mentions,
            "detected_aspect_mentions": detected_mentions,
            "coverage_percentage": (
                round(total_aspect_mentions / detected_mentions * 100, 2)
                if detected_mentions
                else 0.0
            ),
            "percentage_basis": "resolved (review, aspect) mentions",
            "sentiment_percentage": sentiment_percentage,
            "aspect_share_percentage": aspect_share_percentage,
            "positive_count": positive_count,
            "neutral_count": neutral_count,
            "negative_count": negative_count,
            "unresolved_count": unresolved_mentions,
            "processed_reviews": api_result.get(
                "processed_reviews",
                len(predictions),
            ),
            "skipped_reviews": api_result.get(
                "skipped_reviews",
                0,
            ),
        }

        with (tmp_dir / "summary.json").open("w", encoding="utf-8") as file:
            json.dump(
                metadata,
                file,
                ensure_ascii=False,
                indent=4,
            )

        for attempt in range(3):
            try:
                os.replace(tmp_dir, batch_dir)
                break
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.05)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return {
        **metadata,
        "report_dir": str(batch_dir),
        "sentiment_path": str(sentiment_path),
        "aspect_path": str(aspect_path),
        "metadata_path": str(metadata_path),
    }


def load_historical_reports():
    if not REPORTS_DIR.exists():
        return pd.DataFrame()

    reports = []

    for metadata_path in REPORTS_DIR.glob("*/summary.json"):
        if metadata_path.parent.name.startswith(".tmp_"):
            continue
        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)

            if not isinstance(metadata, dict):
                continue

            # Backward compatibility for historical batches.
            metadata.setdefault("source", "Unknown")
            metadata.setdefault("total_aspect_mentions", None)
            metadata.setdefault("neutral_count", 0)
            metadata.setdefault("unresolved_count", 0)

            metadata["report_dir"] = str(metadata_path.parent)
            reports.append(metadata)

        except (OSError, json.JSONDecodeError):
            continue

    if not reports:
        return pd.DataFrame()

    history_df = pd.DataFrame(reports)

    count_columns = [
        "total_reviews",
        "total_aspect_mentions",
        "positive_count",
        "neutral_count",
        "negative_count",
        "unresolved_count",
        "processed_reviews",
        "skipped_reviews",
    ]
    for column in count_columns:
        if column in history_df.columns:
            numeric = pd.to_numeric(history_df[column], errors="coerce")
            if column in {"neutral_count", "unresolved_count"}:
                history_df[column] = numeric.fillna(0).astype(int)
            else:
                history_df[column] = numeric.astype("Int64")

    if "source" not in history_df.columns:
        history_df["source"] = "Unknown"

    history_df["source"] = (
        history_df["source"]
        .fillna("Unknown")
        .replace("", "Unknown")
    )

    if "created_at" in history_df.columns:
        history_df["created_at"] = pd.to_datetime(
            history_df["created_at"],
            errors="coerce",
            utc=True,
        )

        history_df = history_df.sort_values(
            "created_at",
            ascending=False,
            na_position="last",
        )

        history_df["created_at"] = (
            history_df["created_at"]
            .dt.tz_convert("Asia/Jakarta")
            .dt.strftime("%Y-%m-%d %H:%M:%S")
        )

    return history_df.reset_index(drop=True)
