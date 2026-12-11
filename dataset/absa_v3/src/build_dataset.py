"""Build the clause-level ABSA dataset (v3): real silver clauses + synthetic fill.

Outputs (data/):
  aspect_sentiment_{train,val,test}.csv     clause-level sentiment, test is frozen real-only
  aspect_sentiment_challenge_test.csv       synthetic, from template families held out of training
  aspect_detection_{train,val,test}.csv     review-level 5-way multi-label
  review_clauses_ambiguous.csv              clauses dropped from training (need human check)
  gold_annotation_batch.csv                 real rows sampled per cell for human verification
  manifest.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import lexicon as L  # noqa: E402
import synth as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
DATA = ROOT / "data"
METRICS = ROOT / "metrics"
SEED = int(CFG["seed"])
ASPECTS = CFG["aspects"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_reviews() -> pd.DataFrame:
    det = pd.read_csv(ROOT / CFG["input"]["detection_csv"], encoding="utf-8-sig")
    det["review"] = det.review.astype(str).str.strip()
    det["norm"] = det.review.str.lower().str.replace(r"\s+", " ", regex=True)
    det["overall_sentiment"] = det.get("overall_sentiment", pd.Series("", index=det.index)).fillna("")
    before = len(det)
    det = det.drop_duplicates("norm").reset_index(drop=True)
    det.attrs["dropped_dupes"] = before - len(det)
    return det


def extract_clauses(det: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, review, overall in zip(det.review_id, det.review, det.overall_sentiment):
        for c in L.segment(review):
            aspect, hits = L.assign_aspect(c.text)
            if not aspect:
                continue
            res = L.classify(c.text)
            rows.append({
                "review_id": rid, "review": review, "aspect": aspect,
                "clause": c.text, "span_start": c.start, "span_end": c.end,
                "label": res.label, "label_rule": res.rule,
                "cross_aspect": int(len(hits) > 1),
                "n_words": c.n_words, "overall_sentiment": overall,
            })
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(["review_id", "aspect", "clause"]).reset_index(drop=True)
    return df


def stratify_split(reviews: pd.DataFrame, clause_aspects: dict[str, list[str]]) -> dict[str, str]:
    """Assign split per review_id, stratified by (first aspect, overall sentiment)."""
    rng = np.random.default_rng(SEED)
    key = []
    for rid, overall in zip(reviews.review_id, reviews.overall_sentiment):
        aspects = clause_aspects.get(rid, [])
        key.append(f"{aspects[0] if aspects else 'none'}|{overall}")
    reviews = reviews.assign(strat=key)
    frac = CFG["split"]
    out: dict[str, str] = {}
    for strat, grp in reviews.groupby("strat"):
        ids = list(grp.review_id)
        rng.shuffle(ids)
        n = len(ids)
        n_val = int(round(n * frac["val"]))
        n_test = int(round(n * frac["test"]))
        if n < 6:
            n_val = n_test = 0
        for i, rid in enumerate(ids):
            out[rid] = "train" if i < n - n_val - n_test else ("val" if i < n - n_test else "test")
    return out


def build_detection(rev: pd.DataFrame, clause_aspects: dict[str, list[str]],
                    split_of: dict[str, str]) -> pd.DataFrame:
    rows = []
    for rid, review in zip(rev.review_id, rev.review):
        aspects = clause_aspects.get(rid, [])
        row = {"review_id": rid, "review": review, "split": split_of.get(rid, "train"),
               "source": "real_silver_v2", "n_aspects": len(aspects),
               "aspect_list": "|".join(aspects)}
        for a in ASPECTS:
            row[a] = int(a in aspects)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    DATA.mkdir(exist_ok=True)
    METRICS.mkdir(exist_ok=True)
    report: dict = {}

    rev = load_reviews()
    report["dropped_duplicate_reviews"] = rev.attrs.get("dropped_dupes", 0)

    real = extract_clauses(rev)
    clause_aspects: dict[str, list[str]] = defaultdict(list)
    for rid, a in zip(real.review_id, real.aspect):
        if a not in clause_aspects[rid]:
            clause_aspects[rid].append(a)

    split_of = stratify_split(rev, clause_aspects)
    real["split"] = real.review_id.map(split_of)

    usable = real[(real.label != "Neutral") | (real.label_rule != "mixed_conflict")].copy()
    ambiguous = real[real.label_rule == "mixed_conflict"].copy()
    ambiguous["reason"] = "conflicting polarity inside one clause"
    usable["usable"] = 1

    det_real = build_detection(rev, clause_aspects, split_of)

    # --- real counts and deficits -------------------------------------------
    tr = usable[usable.split == "train"]
    real_cells = Counter(zip(tr.aspect, tr.label))
    target = int(CFG["synthesis"]["target_per_cell"])
    keep = 1.0 - float(CFG["synthesis"]["template_holdout_share"])
    deficit = {(a, l): int(np.ceil(max(0, target - real_cells.get((a, l), 0)) / keep))
               for a in ASPECTS for l in L.LABELS}

    train_det = det_real[det_real.split == "train"]
    per_aspect_train = {a: int(train_det[a].sum()) for a in ASPECTS}
    need_aspect = {a: max(0, int(CFG["synthesis"]["detection_min_per_aspect"]) - per_aspect_train[a])
                   for a in ASPECTS}
    no_aspect_train = int((train_det.n_aspects == 0).sum())
    need_no_aspect = max(0, int(CFG["synthesis"]["detection_no_aspect"]) - no_aspect_train)

    clause_total = sum(deficit.values())
    n_reviews = int(max(clause_total / 1.55, max(need_aspect.values()) / 0.36) * 1.12)
    n_reviews = max(n_reviews, 600)
    print(f"real clause rows: {len(usable)} (ambiguous {len(ambiguous)}); "
          f"deficit {clause_total}; synthetic reviews to make: {n_reviews}")

    synth_rows, synth_reviews, synth_info = ([], [], {})
    if CFG["synthesis"]["enabled"] and clause_total > 0:
        synth_rows, synth_reviews, synth_info = S.generate(
            deficit, SEED, CFG["synthesis"], n_reviews, need_no_aspect)

    sy = pd.DataFrame([r.__dict__ for r in synth_rows])
    if len(sy):
        # never let a synthetic row repeat a frozen-test clause
        test_clauses = set(usable[usable.split == "test"].clause.str.lower())
        dupes = sy.clause.str.lower().isin(test_clauses).sum()
        sy = sy[~sy.clause.str.lower().isin(test_clauses)].reset_index(drop=True)
        report["synthetic_rows_dropped_vs_test"] = int(dupes)
        sy = sy.rename(columns={"holdout": "template_holdout"})
        # one split per review: any held-out template sends the whole review to
        # the challenge set, so no review text crosses train/challenge
        holdout_reviews = set(sy.loc[sy.template_holdout, "review_id"])
        sy["split"] = np.where(sy.review_id.isin(holdout_reviews), "challenge", "train")
        sy["source"] = "synthetic"
        sy["label_rule"] = "template_by_construction"
        sy["cross_aspect"] = 0
        sy["n_words"] = sy.clause.str.split().str.len()
        sy["span_start"] = [rv.find(c) for rv, c in zip(sy.review, sy.clause)]
        sy["span_end"] = sy.span_start + sy.clause.str.len()
        sy["usable"] = 1
        sy["generator"] = CFG["synthesis"]["generator"]
    srev = pd.DataFrame(synth_reviews)
    if len(srev):
        holdout_ids = set(sy.loc[sy.template_holdout, "review_id"]) if len(sy) else set()
        srev["split"] = np.where(srev.review_id.isin(holdout_ids), "challenge", "train")
        srev["source"] = "synthetic"
        det_syn = pd.DataFrame({
            "review_id": srev.review_id, "review": srev.review, "split": srev["split"],
            "source": "synthetic", "n_aspects": srev.aspects.apply(len),
            "aspect_list": srev.aspects.apply(lambda xs: "|".join(xs)),
        })
        for a in ASPECTS:
            det_syn[a] = srev.aspects.apply(lambda xs, a=a: int(a in xs))
        det_syn["generator"] = CFG["synthesis"]["generator"]
    else:
        det_syn = pd.DataFrame(columns=list(det_real.columns) + ["generator"])

    cols = ["review_id", "review", "aspect", "clause", "span_start", "span_end", "label",
            "label_rule", "split", "source", "generator", "template_id", "n_words",
            "cross_aspect", "usable"]
    real_out = usable.assign(source="real_silver_v2", generator="", template_id="",
                             template_holdout=False)
    combined = pd.concat([real_out[cols[:-1]] if "template_holdout" in real_out.columns
                          else real_out.reindex(columns=cols[:-1]),
                          sy.reindex(columns=cols[:-1]) if len(sy) else pd.DataFrame(columns=cols[:-1])],
                         ignore_index=True)

    dcols = ["review_id", "review", "split", "source", "generator", "n_aspects",
             "aspect_list"] + ASPECTS
    det_all = pd.concat([det_real.reindex(columns=dcols), det_syn.reindex(columns=dcols)],
                        ignore_index=True)

    # --- write ---------------------------------------------------------------
    files = {}
    for split, name in [("train", "train"), ("val", "val"), ("test", "test"),
                        ("challenge", "challenge_test")]:
        part = combined[combined.split == split]
        p = DATA / f"aspect_sentiment_{name}.csv"
        part.reindex(columns=cols[:-1]).to_csv(p, index=False, encoding="utf-8")
        files[p.name] = {"rows": int(len(part)), "sha256_16": sha(p),
                         "per_cell": {f"{a}|{l}": int(n) for (a, l), n in
                                      Counter(zip(part.aspect, part.label)).items()}}
        dpart = det_all[det_all.split == split]
        dp = DATA / f"aspect_detection_{name}.csv"
        dpart.reindex(columns=dcols).to_csv(dp, index=False, encoding="utf-8")
        files[dp.name] = {"rows": int(len(dpart)), "sha256_16": sha(dp),
                          "per_aspect": {a: int(dpart[a].sum()) for a in ASPECTS},
                          "no_aspect": int((dpart.n_aspects == 0).sum())}

    amb = ambiguous.reindex(columns=["review_id", "review", "aspect", "clause", "label",
                                     "label_rule", "reason", "split"]).drop(columns=["reason"])
    amb["reason"] = "conflicting_polarity_in_clause"
    amb.to_csv(DATA / "review_clauses_ambiguous.csv", index=False, encoding="utf-8")
    files["review_clauses_ambiguous.csv"] = {"rows": int(len(amb))}

    # stratified human-check sample, real rows only, spread over every cell
    gold_parts = []
    rng = np.random.default_rng(SEED + 1)
    for a in ASPECTS:
        for l in L.LABELS:
            pool = real[(real.aspect == a) & (real.label == l)]
            if len(pool):
                gold_parts.append(pool.sample(min(len(pool), 24), random_state=SEED))
    gold = pd.concat(gold_parts) if gold_parts else pd.DataFrame()
    gold = gold.sample(frac=1.0, random_state=SEED)
    gold_out = pd.DataFrame({
        "review_id": gold.review_id, "review": gold.review, "aspect": gold.aspect,
        "clause": gold.clause, "label_silver": gold.label,
        "label_rule": gold.label_rule, "label_human": "", "clause_ok_human": "",
        "notes": "",
    })
    gold_out.to_csv(DATA / "gold_annotation_batch.csv", index=False, encoding="utf-8")
    files["gold_annotation_batch.csv"] = {"rows": int(len(gold_out))}

    # --- report --------------------------------------------------------------
    train_cells = Counter(zip(combined[combined.split == "train"].aspect,
                              combined[combined.split == "train"].label))
    report.update({
        "seed": SEED,
        "input_reviews": int(len(rev)),
        "real_clause_rows": int(len(real)),
        "real_usable_rows": int(len(usable)),
        "ambiguous_rows": int(len(ambiguous)),
        "real_rows_per_split": real.groupby("split").size().to_dict(),
        "target_per_cell": target,
        "real_train_cells": {f"{a}|{l}": int(real_cells.get((a, l), 0))
                             for a in ASPECTS for l in L.LABELS},
        "synthetic_deficit_requested": {f"{a}|{l}": int(v) for (a, l), v in deficit.items()},
        "synthetic_reviews": int(len(det_syn)),
        "synthetic_clause_rows": int(len(sy)),
        "synthetic_cells_short_of_target": synth_info.get("exhausted", {}),
        "synthetic_holdout_rows": int((sy.split == "challenge").sum()) if len(sy) else 0,
        "train_cells_after": {f"{a}|{l}": int(train_cells.get((a, l), 0))
                              for a in ASPECTS for l in L.LABELS},
        "train_detection_per_aspect_before": per_aspect_train,
        "train_detection_per_aspect_after": {
            a: int(det_all[(det_all.split == "train")][a].sum()) for a in ASPECTS},
        "train_detection_no_aspect_after": int(
            (det_all[(det_all.split == "train")].n_aspects == 0).sum()),
        "files": files,
    })
    (DATA / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (METRICS / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2,
                     ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
