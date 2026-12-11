"""Audit the incoming silver v2 annotation files against the clause-level task."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import lexicon as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
SRC = ROOT
OUT = ROOT / "metrics"


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(SRC / name, encoding="utf-8-sig")


def truncation_flags(review: str, ev: str) -> dict:
    """Is a verbatim evidence string cut mid-sentence?"""
    out = {"mid_start": 0, "mid_end": 0}
    if ev not in review:
        out["not_substring"] = 1
        return out
    i = review.find(ev)
    before = review[:i].rstrip()
    after = review[i + len(ev):].lstrip()
    if before and before[-1] not in ".!?;:|\"')-":
        out["mid_start"] = 1
    if after and after[0] not in ".!?;:|\"')-" and not ev.rstrip().endswith((" ", ",")):
        out["mid_end"] = 1
    return out


def main() -> None:
    sent = load(CFG["input"]["sentiment_csv"])
    det = load(CFG["input"]["detection_csv"])
    gold = load(CFG["input"]["gold_csv"])
    report: dict = {}

    report["rows"] = {
        "sentiment_rows": len(sent),
        "unique_reviews_in_sentiment": sent.review_id.nunique(),
        "detection_reviews": len(det),
        "gold_rows": len(gold),
    }

    # 1) per aspect x label
    cell = sent.groupby(["aspect", "aspect_sentiment"]).size().unstack(fill_value=0)
    report["cells"] = cell.to_dict(into=dict)

    # 2) what is v2's Neutral class really made of?
    neutral = sent[sent.aspect_sentiment == "Neutral"]
    rules = Counter()
    for ev in neutral.evidence.astype(str):
        r = L.classify(ev)
        rules[f"{r.label}/{r.rule}"] += 1
    report["neutral_composition"] = dict(rules.most_common())
    report["neutral_rows"] = len(neutral)

    # 3) label agreement between v2 and the v3 clause rules (on v2 evidence text)
    agree = 0
    for lab, ev in zip(sent.aspect_sentiment, sent.evidence.astype(str)):
        r = L.classify(ev)
        agree += int(r.label == lab)
    report["v3_agreement_on_v2_evidence"] = round(agree / len(sent), 4)

    # 4) evidence shape problems
    sub = sent.dropna(subset=["evidence"])
    cut = Counter()
    for rv, ev in zip(sub.review.astype(str), sub.evidence.astype(str)):
        for part in ev.split(" | "):
            f = truncation_flags(rv, part.strip())
            for k, v in f.items():
                cut[k] += v
    report["evidence_span_issues"] = dict(cut)
    report["multi_span_rows"] = int(sub.evidence.str.contains(r" \| ").sum())
    cross = 0
    for ev in sub.evidence.astype(str):
        if len(L.aspect_hits(ev)) > 1:
            cross += 1
    report["rows_with_multi_aspect_evidence"] = cross

    # 5) do aspect sentiments differ inside one review?
    per_rev = sent.groupby("review_id").aspect_sentiment.agg(list)
    multi = per_rev[per_rev.str.len() > 1]
    mixed = multi[multi.apply(lambda ls: len(set(ls)) > 1)]
    report["multi_aspect_reviews"] = int(len(multi))
    report["multi_aspect_reviews_with_mixed_labels"] = int(len(mixed))
    report["multi_aspect_mixed_share"] = round(len(mixed) / max(1, len(multi)), 4)

    # 6) aspect detection: agreement with clause anchors recomputed on full review
    det["v3_aspects"] = det.review.astype(str).apply(
        lambda t: sorted({L.assign_aspect(c.text)[0] for c in L.segment(t)
                          if L.assign_aspect(c.text)[0]}))
    det["v3_has"] = det.v3_aspects.str.len().gt(0)
    flags = [a for a in CFG["aspects"]]
    det["v2_has"] = det[flags].fillna(0).sum(axis=1).gt(0)
    report["detection"] = {
        "v2_flag_no_aspect": int((~det.v2_has).sum()),
        "v3_anchor_no_aspect": int((~det.v3_has).sum()),
        "v2_no_aspect_but_anchor_found": int(((~det.v2_has) & det.v3_has).sum()),
        "v3_no_aspect_but_v2_flag": int((det.v2_has & ~det.v3_has).sum()),
        "per_aspect_v2_vs_v3": {},
    }
    for a in flags:
        v2c = int(det[a].fillna(0).sum())
        v3c = int(det.v3_aspects.apply(lambda xs: a in xs).sum())
        both = int(((det[a].fillna(0) == 1) & det.v3_aspects.apply(lambda xs: a in xs)).sum())
        report["detection"]["per_aspect_v2_vs_v3"][a] = {
            "v2": v2c, "v3": v3c, "both": both,
            "jaccard": round(both / max(1, v2c + v3c - both), 4)}

    # 7) duplicates and near duplicates
    norm_rev = det.review.astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    report["duplicates"] = {
        "exact_dup_reviews": int(norm_rev.duplicated().sum()),
        "dup_sentiment_rows": int(sent.duplicated(["review_id", "aspect"]).sum()),
    }

    OUT.mkdir(exist_ok=True)
    (OUT / "audit_v2.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
