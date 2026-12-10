"""Build span-extraction training data from clause-level ABSA v3 annotations.

Consumes `output/prepared_data/aspect_sentiment_prepared.csv` and writes
`output/prepared_data/span_extraction_{train,validation,test}.csv`.

v3 already ships one verbatim clause per aspect-bearing row together with its
character offsets and the frozen train/validation/test split. When those columns
are present this builder uses them directly: it does not re-split, and it does
not guess offsets. The legacy `evidence` + `review_group` path is kept only as a
fallback for an older prepared table.

Target format (QA-style, character offsets):
    review, aspect, evidence_text, answer_start, answer_end, span_status, split

span_status vocabulary:
    span_verified     - clause is a verbatim substring of the review (usable target)
    full_review       - clause equals the whole review; still a valid target
    multi_span        - legacy multi-part evidence; the longest part is used
    unresolved        - no part could be located; excluded from training

This is a dataset builder, not a model. It never invents offsets.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.span_utils import find_span_offsets, split_evidence_spans  # noqa: E402

PREPARED_DIR = PROJECT_ROOT / "output" / "prepared_data"
RANDOM_STATE = 42
TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO = 0.8, 0.1, 0.1
SPLIT_ORDER = ("train", "validation", "test")
SPAN_COLUMNS = [
    "review_id", "review", "aspect", "aspect_sentiment",
    "evidence_text", "answer_start", "answer_end", "span_status", "split", "review_group",
]
TRAINABLE_STATUSES = {"span_verified", "multi_span", "full_review"}


def classify_row(review: str, evidence: str, aspects_in_review: int) -> dict[str, object]:
    """Legacy target builder for a free-form `evidence` field."""
    parts = split_evidence_spans(evidence)
    text = str(review or "")
    if not parts:
        return {"evidence_text": "", "answer_start": -1, "answer_end": -1, "span_status": "unresolved"}

    multi = len(parts) > 1
    candidates = sorted(parts, key=len, reverse=True)
    located: tuple[str, tuple[int, int]] | None = None
    for part in candidates:
        offsets = find_span_offsets(text, part)
        if offsets is not None:
            located = (part, offsets)
            break
    if located is None:
        return {"evidence_text": parts[0], "answer_start": -1, "answer_end": -1, "span_status": "unresolved"}

    part, (start, end) = located
    if end - start >= len(text.strip()):
        status = "full_review"
    elif multi:
        status = "multi_span"
    else:
        status = "span_verified"
    if status == "full_review" and aspects_in_review > 1:
        status = "full_review_ambiguous"
    return {"evidence_text": part, "answer_start": start, "answer_end": end, "span_status": status}


def classify_v3_row(review: str, clause: str, start: int, end: int) -> dict[str, object]:
    """Use the v3 offsets when they point at the clause; otherwise fall back once."""
    text = str(review or "")
    target = str(clause or "")
    if not target.strip():
        return {"evidence_text": "", "answer_start": -1, "answer_end": -1, "span_status": "unresolved"}
    if 0 <= start <= end <= len(text) and text[start:end] == target:
        status = "full_review" if text.strip() == target.strip() else "span_verified"
        return {"evidence_text": target, "answer_start": int(start), "answer_end": int(end), "span_status": status}
    offsets = find_span_offsets(text, target)
    if offsets is None:
        return {"evidence_text": target, "answer_start": -1, "answer_end": -1, "span_status": "unresolved"}
    start, end = offsets
    status = "full_review" if text.strip() == target.strip() else "span_verified"
    return {"evidence_text": target, "answer_start": int(start), "answer_end": int(end), "span_status": status}


def _fingerprint(dataset: pd.DataFrame) -> str:
    payload = "\n".join(
        f"{row.review_id}|{row.aspect}|{row.evidence_text}|{row.answer_start}|{row.answer_end}|{row.split}"
        for row in dataset.sort_values(["split", "review_id", "aspect", "answer_start"]).itertuples(index=False)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fallback_group_split(dataset: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Legacy group-aware split used only when the prepared table has no split column."""
    groups = sorted(dataset["review_group"].unique())
    rng = pd.Series(groups).sample(frac=1.0, random_state=RANDOM_STATE).tolist()
    n_groups = len(rng)
    n_test = max(1, int(round(n_groups * TEST_RATIO)))
    n_validation = max(1, int(round(n_groups * VALIDATION_RATIO)))
    test_groups = set(rng[:n_test])
    validation_groups = set(rng[n_test:n_test + n_validation])
    return {
        "test": dataset[dataset["review_group"].isin(test_groups)].copy(),
        "validation": dataset[dataset["review_group"].isin(validation_groups)].copy(),
        "train": dataset[~dataset["review_group"].isin(test_groups | validation_groups)].copy(),
    }


def build_span_dataset(prepared_path: Path | None = None) -> dict[str, object]:
    """Read the prepared aspect-sentiment table and write span-extraction splits."""
    path = prepared_path or (PREPARED_DIR / "aspect_sentiment_prepared.csv")
    frame = pd.read_csv(path, dtype=str).fillna("")
    if frame.empty:
        raise ValueError(f"Prepared table is empty: {path}")

    required = {"review_id", "review", "aspect", "aspect_sentiment", "review_group"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Prepared table is missing columns: {missing}")

    aspects_per_review = frame.groupby("review_group")["aspect"].nunique()
    v3_columns = {"clause", "span_start", "span_end", "split"}
    is_v3 = v3_columns <= set(frame.columns)
    if not is_v3 and "evidence" not in frame.columns:
        raise ValueError("Prepared table is missing required column for legacy path: ['evidence']")
    rows = []

    split_map = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}
    if is_v3:
        for record in frame.to_dict("records"):
            review = str(record["review"])
            clause = str(record["clause"])
            try:
                start, end = int(float(record["span_start"])), int(float(record["span_end"]))
            except (TypeError, ValueError):
                start, end = -1, -1
            target = classify_v3_row(review, clause, start, end)
            raw_split = str(record["split"]).strip().lower()
            rows.append({
                "review_id": record["review_id"],
                "review": review,
                "aspect": record["aspect"],
                "aspect_sentiment": record["aspect_sentiment"],
                "evidence_text": target["evidence_text"],
                "answer_start": target["answer_start"],
                "answer_end": target["answer_end"],
                "span_status": target["span_status"],
                "split": split_map.get(raw_split, raw_split),
                "review_group": record["review_group"],
            })
    else:
        for record in frame.to_dict("records"):
            review = str(record["review"])
            target = classify_row(
                review,
                str(record["evidence"]),
                int(aspects_per_review.get(record["review_group"], 1)),
            )
            rows.append({
                "review_id": record["review_id"],
                "review": review,
                "aspect": record["aspect"],
                "aspect_sentiment": record["aspect_sentiment"],
                "evidence_text": target["evidence_text"],
                "answer_start": target["answer_start"],
                "answer_end": target["answer_end"],
                "span_status": target["span_status"],
                "split": "",
                "review_group": record["review_group"],
            })

    dataset = pd.DataFrame(rows, columns=SPAN_COLUMNS)

    if is_v3:
        unknown_splits = sorted(set(dataset["split"]) - set(SPLIT_ORDER))
        if unknown_splits:
            raise ValueError(f"Unexpected v3 split values: {unknown_splits}")
        parts = {name: dataset[dataset["split"] == name].reset_index(drop=True) for name in SPLIT_ORDER}
        split_source = "provided_v3_split"
    else:
        parts = _fallback_group_split(dataset)
        split_source = "fallback_review_group_split"
        for name, part in parts.items():
            part["split"] = name

    for name in SPLIT_ORDER:
        if parts[name].empty:
            raise ValueError(f"Span-extraction split '{name}' is empty.")

    for name, frame_part in parts.items():
        frame_part.to_csv(PREPARED_DIR / f"span_extraction_{name}.csv", index=False)
        frame_part[frame_part["span_status"].isin(TRAINABLE_STATUSES)].to_csv(
            PREPARED_DIR / f"span_extraction_{name}_trainable.csv", index=False
        )

    summary = {
        "source": str(path),
        "split_source": split_source,
        "rows_total": int(len(dataset)),
        "span_status_counts": {key: int(value) for key, value in dataset["span_status"].value_counts().items()},
        "trainable_rows": int(dataset["span_status"].isin(TRAINABLE_STATUSES).sum()),
        "split_rows": {name: int(len(parts[name])) for name in SPLIT_ORDER},
        "split_trainable_rows": {
            name: int(parts[name]["span_status"].isin(TRAINABLE_STATUSES).sum()) for name in SPLIT_ORDER
        },
        "split_groups": {name: int(parts[name]["review_group"].nunique()) for name in SPLIT_ORDER},
        "span_targets_fingerprint": _fingerprint(dataset),
        "random_state": RANDOM_STATE,
    }
    (PREPARED_DIR / "span_extraction_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = build_span_dataset()
    print(json.dumps(result, indent=2, ensure_ascii=False))
