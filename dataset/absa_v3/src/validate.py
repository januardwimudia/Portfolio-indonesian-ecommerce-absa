"""Validate the built dataset: schema, spans, split integrity, contamination."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import lexicon as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
DATA = ROOT / "data"
METRICS = ROOT / "metrics"
ASPECTS = CFG["aspects"]

SENT_COLS = ["review_id", "review", "aspect", "clause", "label", "split", "source"]
DET_COLS = ["review_id", "review", "split"] + ASPECTS

FILES = {
    "train": "aspect_sentiment_train.csv",
    "val": "aspect_sentiment_val.csv",
    "test": "aspect_sentiment_test.csv",
    "challenge": "aspect_sentiment_challenge_test.csv",
}
DET_FILES = {
    "train": "aspect_detection_train.csv",
    "val": "aspect_detection_val.csv",
    "test": "aspect_detection_test.csv",
    "challenge": "aspect_detection_challenge_test.csv",
}


def norm_text(s: str) -> str:
    return " ".join(str(s).lower().split())


def main() -> None:
    out: dict = {"checks": {}, "tables": {}}
    sent = {k: pd.read_csv(DATA / v) for k, v in FILES.items()}
    det = {k: pd.read_csv(DATA / v) for k, v in DET_FILES.items()}

    # --- schema
    schema_bad = {}
    for k, df in sent.items():
        missing = [c for c in SENT_COLS if c not in df.columns]
        nulls = int(df[SENT_COLS].isna().any(axis=1).sum())
        bad_label = int((~df.label.isin(L.LABELS)).sum())
        bad_aspect = int((~df.aspect.isin(ASPECTS)).sum())
        schema_bad[k] = {"missing_cols": missing, "rows_with_nulls": nulls,
                         "bad_label": bad_label, "bad_aspect": bad_aspect}
    for k, df in det.items():
        missing = [c for c in DET_COLS if c not in df.columns]
        schema_bad[f"det_{k}"] = {"missing_cols": missing,
                                  "sql_nulls": int(df[DET_COLS].isna().any(axis=1).sum())}
    out["checks"]["schema"] = {"problems": {k: v for k, v in schema_bad.items()
                                            if v["missing_cols"] or v.get("rows_with_nulls")
                                            or v.get("bad_label") or v.get("bad_aspect")},
                               "pass": not any(v["missing_cols"] or v.get("rows_with_nulls")
                                               or v.get("bad_label") or v.get("bad_aspect")
                                               for v in schema_bad.values())}

    # --- clause is a verbatim span of the review
    span_ok = {}
    for k, df in sent.items():
        inside = df.apply(lambda r: r.clause in r.review, axis=1)
        span_ok[k] = {"rows": int(len(df)), "not_substring": int((~inside).sum()),
                      "share_ok": round(float(inside.mean()), 4)}
    out["checks"]["clause_is_verbatim_span"] = span_ok

    # --- split integrity: one split per review, no overlap of review text
    per_split_ids = {k: set(df.review_id) for k, df in sent.items()}
    overlaps = {}
    keys = list(per_split_ids)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            n = len(per_split_ids[a] & per_split_ids[b])
            if n:
                overlaps[f"{a}&{b}"] = n
    out["checks"]["review_id_overlap"] = {"overlaps": overlaps, "pass": not overlaps}

    text_split: dict[str, str] = {}
    text_cross = Counter()
    for k, df in sent.items():
        for t in df.review.map(norm_text).unique():
            if t in text_split and text_split[t] != k:
                text_cross[f"{text_split[t]}&{k}"] += 1
            text_split.setdefault(t, k)
    out["checks"]["identical_review_text_across_splits"] = {
        "counts": dict(text_cross), "pass": not text_cross}

    # --- contamination: same clause text in train and test
    tr_clauses = set(sent["train"].clause.map(norm_text))
    test_clauses = set(sent["test"].clause.map(norm_text))
    shared = tr_clauses & test_clauses
    out["checks"]["clause_text_train_vs_test"] = {
        "shared_clauses": len(shared), "examples": sorted(shared)[:5],
        "share_of_test": round(len(shared) / max(1, len(test_clauses)), 4)}

    ch_clauses = set(sent["challenge"].clause.map(norm_text))
    out["checks"]["clause_text_train_vs_challenge"] = {
        "shared_clauses": len(ch_clauses & tr_clauses)}

    # --- source mix and label distribution
    for k, df in sent.items():
        out["tables"][f"sentiment_{k}"] = {
            "rows": int(len(df)),
            "reviews": int(df.review_id.nunique()),
            "sources": df.source.value_counts().to_dict(),
            "labels": df.label.value_counts().to_dict(),
            "per_cell": {f"{a}|{l}": int(n) for (a, l), n in
                         Counter(zip(df.aspect, df.label)).items()},
        }
    for k, df in det.items():
        out["tables"][f"detection_{k}"] = {
            "rows": int(len(df)),
            "per_aspect": {a: int(df[a].sum()) for a in ASPECTS},
            "no_aspect": int((df[ASPECTS].sum(axis=1) == 0).sum()),
            "multi_aspect": int((df[ASPECTS].sum(axis=1) > 1).sum()),
            "sources": df.source.value_counts().to_dict(),
        }

    # --- duplicate rows / unique reviews
    dup = {k: int(df.duplicated(["review_id", "aspect", "clause"]).sum())
           for k, df in sent.items()}
    out["checks"]["duplicate_rows"] = {"counts": dup, "pass": not any(dup.values())}

    # --- test set is real only (frozen)
    out["checks"]["test_is_real_only"] = {
        "pass": bool((sent["test"].source == "real_silver_v2").all()),
        "sources": sent["test"].source.value_counts().to_dict()}

    # --- cover all aspects x labels in train
    cells = set(zip(sent["train"].aspect, sent["train"].label))
    expected = {(a, l) for a in ASPECTS for l in L.LABELS}
    out["checks"]["all_cells_in_train"] = {
        "missing": sorted(f"{a}|{l}" for a, l in expected - cells),
        "pass": not (expected - cells)}

    out["pass_all"] = all(v["pass"] for v in out["checks"].values() if isinstance(v, dict) and "pass" in v)
    METRICS.mkdir(exist_ok=True)
    (METRICS / "validation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({"pass_all": out["pass_all"],
                      "failed": [k for k, v in out["checks"].items()
                                 if isinstance(v, dict) and v.get("pass") is False]}, indent=2))
    print(json.dumps(out["checks"]["clause_text_train_vs_test"], indent=2))
    print(json.dumps(out["tables"]["sentiment_test"], indent=2)[:1200])


if __name__ == "__main__":
    main()
