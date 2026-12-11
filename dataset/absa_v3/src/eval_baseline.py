"""Dataset sanity baselines on the frozen real test set.

Not a model deliverable: the point is to prove the dataset is learnable, that
clause-level input beats whole-review input, and what the synthetic layer adds.
Labels are rule-derived, so the rule labeler itself is an upper-bound reference,
not an independent check.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.multiclass import OneVsRestClassifier
from scipy.sparse import hstack

sys.path.insert(0, str(Path(__file__).parent))
import lexicon as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
DATA = ROOT / "data"
METRICS = ROOT / "metrics"
ASPECTS = CFG["aspects"]
LABELS = L.LABELS
SEED = int(CFG["seed"])


def vec_fit(texts: pd.Series):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           lowercase=True).fit(texts)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                           sublinear_tf=True, lowercase=True).fit(texts)
    return word, char


def mat(vecs, texts) -> object:
    word, char = vecs
    return hstack([word.transform(texts), char.transform(texts)])


def train_lr(X, y, seed=SEED):
    clf = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced",
                             random_state=seed)
    clf.fit(X, y)
    return clf


def eval_sentiment(y_true, y_pred, aspects) -> dict:
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=LABELS,
                                                    zero_division=0)
    per_aspect = {}
    df = pd.DataFrame({"y": y_true, "p": y_pred, "aspect": aspects})
    for a in ASPECTS:
        sub = df[df.aspect == a]
        if not len(sub):
            continue
        pp, rr, ff, ss = precision_recall_fscore_support(
            sub.y, sub.p, labels=LABELS, zero_division=0)
        per_aspect[a] = {"n": int(len(sub)),
                         "accuracy": round(accuracy_score(sub.y, sub.p), 4),
                         "macro_f1": round(float(np.mean(ff)), 4),
                         "per_label_f1": {l: round(float(v), 4) for l, v in zip(LABELS, ff)}}
    macro = np.mean([v["macro_f1"] for v in per_aspect.values()]) if per_aspect else 0.0
    return {"n": int(len(y_true)),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, labels=LABELS, average="macro",
                                             zero_division=0)), 4),
            "macro_f1_per_aspect_mean": round(float(macro), 4),
            "per_label": {l: {"precision": round(float(a_), 4), "recall": round(float(b), 4),
                              "f1": round(float(c), 4), "support": int(d)}
                          for l, a_, b, c, d in zip(LABELS, p, r, f1, sup)},
            "per_aspect": per_aspect,
            "confusion_matrix": {"labels": LABELS,
                                 "matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist()}}


def eval_detection(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    per_aspect = {}
    for i, a in enumerate(ASPECTS):
        pr, rc, f1v, _ = precision_recall_fscore_support(y_true[:, i], y_pred[:, i],
                                                         zero_division=0)
        per_aspect[a] = {
            "support": int(y_true[:, i].sum()),
            "f1": round(float(f1v[0]), 4),
            "precision": round(float(pr[0]), 4),
            "recall": round(float(rc[0]), 4),
        }
    return {"micro_f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "subset_accuracy": round(float((y_true == y_pred).all(axis=1).mean()), 4),
            "per_aspect": per_aspect}


def main() -> None:
    tr = pd.read_csv(DATA / "aspect_sentiment_train.csv")
    te = pd.read_csv(DATA / "aspect_sentiment_test.csv")
    ch = pd.read_csv(DATA / "aspect_sentiment_challenge_test.csv")
    tr_real = tr[tr.source == "real_silver_v2"]
    report: dict = {"frozen_test": "aspect_sentiment_test.csv (real silver only)",
                    "n_train": int(len(tr)), "n_train_real": int(len(tr_real)),
                    "n_test": int(len(te))}

    # ---------- sentiment: main model (clause text), trained real + synthetic
    vecs = vec_fit(tr.clause)
    Xtr, Xte = mat(vecs, tr.clause), mat(vecs, te.clause)
    clf = train_lr(Xtr, tr.label)
    pred = clf.predict(Xte)
    report["clause_model_real_plus_synth"] = eval_sentiment(te.label.values, pred, te.aspect.values)

    # ---------- ablation: real rows only
    vecs_r = vec_fit(tr_real.clause)
    clf_r = train_lr(mat(vecs_r, tr_real.clause), tr_real.label)
    report["clause_model_real_only"] = eval_sentiment(
        te.label.values, clf_r.predict(mat(vecs_r, te.clause)), te.aspect.values)

    # ---------- ablation: whole review as input (same labels, review text)
    vecs_rev = vec_fit(tr.review)
    clf_rev = train_lr(mat(vecs_rev, tr.review), tr.label)
    report["review_text_model_real_plus_synth"] = eval_sentiment(
        te.label.values, clf_rev.predict(mat(vecs_rev, te.review)), te.aspect.values)

    # ---------- ablation: no aspect information (clause + aspect tag as plain token)
    tr_tag = tr.aspect + " [SEP] " + tr.clause
    te_tag = te.aspect + " [SEP] " + te.clause
    vecs_tag = vec_fit(tr_tag)
    clf_tag = train_lr(mat(vecs_tag, tr_tag), tr.label)
    report["clause_with_aspect_tag"] = eval_sentiment(
        te.label.values, clf_tag.predict(mat(vecs_tag, te_tag)), te.aspect.values)

    # ---------- baselines
    majority = tr.groupby("aspect").label.agg(lambda s: s.value_counts().idxmax())
    base_maj = te.aspect.map(majority).fillna("Positive").values
    report["baseline_majority_per_aspect"] = eval_sentiment(te.label.values, base_maj, te.aspect.values)

    # ---------- effect of the synthetic layer, per cell
    p_syn = report["clause_model_real_plus_synth"]["per_aspect"]
    p_real = report["clause_model_real_only"]["per_aspect"]
    report["synthetic_layer_effect_per_aspect"] = {
        a: {"macro_f1_real_only": p_real[a]["macro_f1"],
            "macro_f1_plus_synthetic": p_syn[a]["macro_f1"],
            "delta": round(p_syn[a]["macro_f1"] - p_real[a]["macro_f1"], 4),
            "n_test": p_real[a]["n"]} for a in p_syn}

    # ---------- test rows whose exact clause also appears in train (phrase reuse
    # across different reviews in the source data) -> stricter subset metric
    tr_clause_norm = set(tr.clause.map(lambda s: " ".join(str(s).lower().split())))
    clean = te.clause.map(lambda s: " ".join(str(s).lower().split())).isin(tr_clause_norm) == False
    if clean.sum():
        report["frozen_test_excluding_train_clause_overlap"] = {
            "n_excluded": int((~clean).sum()), "n": int(clean.sum()),
            **eval_sentiment(te.label.values[clean.values], pred[clean.values],
                             te.aspect.values[clean.values])}

    rule_pred = np.array([L.classify(c).label for c in te.clause])
    report["baseline_rule_labeler_v3"] = eval_sentiment(te.label.values, rule_pred, te.aspect.values)

    # ---------- synthetic challenge (template families held out of training)
    vecs_ch = vec_fit(pd.concat([tr.clause, ch.clause]))
    X_all, X_ch = mat(vecs_ch, tr.clause), mat(vecs_ch, ch.clause)
    clf_ch = train_lr(X_all, tr.label)
    report["challenge_holdout_templates"] = {
        "n": int(len(ch)),
        "model_trained_on_real_plus_synth": eval_sentiment(
            ch.label.values, clf_ch.predict(X_ch), ch.aspect.values),
        "rule_labeler": eval_sentiment(
            ch.label.values, np.array([L.classify(c).label for c in ch.clause]),
            ch.aspect.values),
    }

    # ---------- aspect detection
    dtr = pd.read_csv(DATA / "aspect_detection_train.csv")
    dte = pd.read_csv(DATA / "aspect_detection_test.csv")
    dch = pd.read_csv(DATA / "aspect_detection_challenge_test.csv")
    Ytr = dtr[ASPECTS].values.astype(int)
    Yte = dte[ASPECTS].values.astype(int)
    vd = vec_fit(dtr.review)
    det_model = OneVsRestClassifier(LogisticRegression(max_iter=2000, C=2.0,
                                                       class_weight="balanced",
                                                       random_state=SEED))
    det_model.fit(mat(vd, dtr.review), Ytr)
    report["detection_model"] = eval_detection(Yte, det_model.predict(mat(vd, dte.review)).astype(int))

    rule_flag = np.zeros_like(Yte)
    for i, review in enumerate(dte.review):
        found = {L.assign_aspect(c.text)[0] for c in L.segment(str(review))}
        found.discard(None)
        for j, a in enumerate(ASPECTS):
            rule_flag[i, j] = int(a in found)
    report["detection_baseline_rule_anchors"] = eval_detection(Yte, rule_flag)
    report["detection_always_all_positive"] = eval_detection(Yte, np.ones_like(Yte))

    if len(dch):
        Ych = dch[ASPECTS].values.astype(int)
        report["detection_challenge_holdout"] = eval_detection(
            Ych, det_model.predict(mat(vd, dch.review)).astype(int))

    # per-cell support on the frozen test (so nobody reads a metric without n)
    report["frozen_test_cells"] = {f"{a}|{l}": int(n) for (a, l), n in
                                   Counter(zip(te.aspect, te.label)).items()}
    METRICS.mkdir(exist_ok=True)
    (METRICS / "baseline_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    def line(name: str, m: dict) -> str:
        return (f"{name:38s} acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} "
                f"macroF1/aspect={m['macro_f1_per_aspect_mean']:.3f} n={m['n']}")
    for k in ["clause_model_real_plus_synth", "clause_model_real_only",
              "review_text_model_real_plus_synth", "clause_with_aspect_tag",
              "baseline_majority_per_aspect", "baseline_rule_labeler_v3"]:
        print(line(k, report[k]))
    print(line("challenge: real+synth", report["challenge_holdout_templates"]
               ["model_trained_on_real_plus_synth"]))
    print(line("challenge: rule labeler", report["challenge_holdout_templates"]["rule_labeler"]))
    d = report["detection_model"]
    print(f"detection microF1={d['micro_f1']:.3f} macroF1={d['macro_f1']:.3f} "
          f"subset_acc={d['subset_accuracy']:.3f}")
    dr = report["detection_baseline_rule_anchors"]
    print(f"detection rule  microF1={dr['micro_f1']:.3f} macroF1={dr['macro_f1']:.3f} "
          f"subset_acc={dr['subset_accuracy']:.3f}")


if __name__ == "__main__":
    main()
