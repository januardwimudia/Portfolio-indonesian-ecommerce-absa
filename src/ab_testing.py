from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats

from config.settings import ABSA_ASPECT_NAMES
from src.business_actions import ASPECT_OWNER_MAP, DEFAULT_MANUAL_SECONDS_PER_REVIEW

SENTIMENT_ID_TO_LABEL: dict[int, str] = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}

# Calibrated operational baseline assumptions for Experiment A Control arm.
# Review-level triage assigns one aggregate label per review, so mixed feedback
# containing praise alongside a defect ("produk bagus tapi pengiriman lama")
# hides secondary complaints (~25% capture), while pure-negative reviews reach
# ~80% capture under normal queue load with a ~5.5% false-escalation tail.
# compute_capture_sensitivity_table() sweeps the full 2-D grid below so the
# SHIP vs ITERATE decision boundary stays transparent across both axes.
CONTROL_MIXED_CAPTURE_RATE: float = 0.25
CONTROL_PURE_NEG_CAPTURE_RATE: float = 0.80
CONTROL_FALSE_ESCALATION_RATE: float = 0.055

SENSITIVITY_MIXED_CAPTURE_GRID: tuple[float, ...] = (0.20, 0.25, 0.30, 0.35, 0.40, 0.48, 0.55)
SENSITIVITY_PURE_NEG_CAPTURE_GRID: tuple[float, ...] = (0.70, 0.75, 0.80, 0.85, 0.88)


def compute_two_proportion_power_sample_size(
    baseline_rate: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, float]:
    """Calculate minimum sample size per arm for a two-proportion Z-test."""
    if not (0.0 < baseline_rate < 1.0):
        raise ValueError("baseline_rate must lie strictly between 0 and 1.")
    if mde_abs <= 0.0 or (baseline_rate + mde_abs) >= 1.0:
        raise ValueError("mde_abs must be positive and keep treatment_rate below 1.")
    if not (0.0 < alpha < 1.0) or not (0.0 < power < 1.0):
        raise ValueError("alpha and power must lie strictly between 0 and 1.")

    p1 = float(baseline_rate)
    p2 = float(baseline_rate + mde_abs)
    p_bar = 0.5 * (p1 + p2)

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))

    term_null = z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
    term_alt = z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    n_per_arm = int(math.ceil(((term_null + term_alt) ** 2) / (mde_abs ** 2)))

    return {
        "baseline_rate": p1,
        "treatment_rate": p2,
        "mde_abs": float(mde_abs),
        "alpha": float(alpha),
        "power": float(power),
        "n_per_arm": n_per_arm,
        "total_n": n_per_arm * 2,
    }


def check_srm(
    n_control: int,
    n_treatment: int,
    expected_ratio: float = 0.5,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Run Chi-Square goodness-of-fit check for Sample Ratio Mismatch."""
    total = int(n_control + n_treatment)
    if total <= 0:
        raise ValueError("Total sample size across arms must be positive.")
    if not (0.0 < expected_ratio < 1.0):
        raise ValueError("expected_ratio must lie strictly between 0 and 1.")

    expected_treatment = total * expected_ratio
    expected_control = total * (1.0 - expected_ratio)
    chi2_stat, p_val = stats.chisquare(
        f_obs=[int(n_control), int(n_treatment)],
        f_exp=[expected_control, expected_treatment],
    )

    return {
        "n_control": int(n_control),
        "n_treatment": int(n_treatment),
        "total_n": total,
        "observed_treatment_share": float(n_treatment / total),
        "expected_ratio": float(expected_ratio),
        "chi2_statistic": float(chi2_stat),
        "p_value": float(p_val),
        "alpha": float(alpha),
        "srm_passed": bool(p_val >= alpha),
    }


def two_proportion_z_test(
    success_control: int,
    n_control: int,
    success_treatment: int,
    n_treatment: int,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compare two independent proportions using pooled Z-test and Wald 95% CI."""
    if n_control <= 0 or n_treatment <= 0:
        raise ValueError("Both n_control and n_treatment must be positive.")

    p_c = float(success_control) / float(n_control)
    p_t = float(success_treatment) / float(n_treatment)
    diff = p_t - p_c
    p_pool = float(success_control + success_treatment) / float(n_control + n_treatment)

    if p_pool <= 0.0 or p_pool >= 1.0:
        z_stat = 0.0
        p_val = 1.0
    else:
        se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_control + 1.0 / n_treatment))
        z_stat = diff / se_pool
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    se_wald = math.sqrt(
        max(
            (p_c * (1.0 - p_c) / n_control) + (p_t * (1.0 - p_t) / n_treatment),
            0.0,
        )
    )
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_low = diff - z_crit * se_wald
    ci_high = diff + z_crit * se_wald
    rel_lift = (diff / p_c) if p_c > 0.0 else 0.0

    return {
        "success_control": int(success_control),
        "n_control": int(n_control),
        "success_treatment": int(success_treatment),
        "n_treatment": int(n_treatment),
        "rate_control": p_c,
        "rate_treatment": p_t,
        "diff_abs": diff,
        "relative_lift": float(rel_lift),
        "z_statistic": float(z_stat),
        "p_value": float(p_val),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "alpha": float(alpha),
    }


def compare_continuous_metric(
    control_values: np.ndarray,
    treatment_values: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compare continuous samples with Welch's t-test and Mann-Whitney U."""
    ctrl = np.asarray(control_values, dtype=float)
    trt = np.asarray(treatment_values, dtype=float)
    if ctrl.size < 2 or trt.size < 2:
        raise ValueError("Both control_values and treatment_values require at least 2 observations.")

    mean_c = float(np.mean(ctrl))
    mean_t = float(np.mean(trt))
    median_c = float(np.median(ctrl))
    median_t = float(np.median(trt))
    mean_diff = mean_t - mean_c

    welch_res = stats.ttest_ind(trt, ctrl, equal_var=False)
    mw_res = stats.mannwhitneyu(trt, ctrl, alternative="two-sided")

    var_c = float(np.var(ctrl, ddof=1))
    var_t = float(np.var(trt, ddof=1))
    se_c = var_c / ctrl.size
    se_t = var_t / trt.size
    se_total = math.sqrt(se_c + se_t)

    if se_total > 0.0:
        df_num = (se_c + se_t) ** 2
        df_den = ((se_c ** 2) / (ctrl.size - 1)) + ((se_t ** 2) / (trt.size - 1))
        welch_df = df_num / df_den
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=welch_df))
        margin = t_crit * se_total
    else:
        margin = 0.0

    return {
        "mean_control": mean_c,
        "mean_treatment": mean_t,
        "median_control": median_c,
        "median_treatment": median_t,
        "mean_diff": float(mean_diff),
        "median_diff": float(median_t - median_c),
        "ci_low": float(mean_diff - margin),
        "ci_high": float(mean_diff + margin),
        "welch_t_statistic": float(welch_res.statistic),
        "welch_p_value": float(welch_res.pvalue),
        "mannwhitney_u_statistic": float(mw_res.statistic),
        "mannwhitney_p_value": float(mw_res.pvalue),
        "alpha": float(alpha),
    }


def _aggregate_review_level_truth(pipeline_results_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate aspect-level test pipeline results to review_id grain."""
    rows: list[dict[str, Any]] = []
    grouped = pipeline_results_df.groupby("review_id", sort=True)
    for review_id, group in grouped:
        gold_vals = group["gold_sentiment"].astype(str)
        pred_vals = group["pred_sentiment"].astype(str)
        detected = group["aspect_detected"].fillna(0).astype(int) == 1

        has_gold_neg = bool((gold_vals == "Negative").any())
        has_gold_pos_neu = bool(gold_vals.isin(["Positive", "Neutral"]).any())
        is_mixed_complaint = bool(has_gold_neg and has_gold_pos_neu)

        true_neg_captured = bool(((gold_vals == "Negative") & (pred_vals == "Negative") & detected).any())
        pred_any_neg = bool(((pred_vals == "Negative") & detected).any())
        absa_false_escalation = bool((not has_gold_neg) and pred_any_neg)

        aspects_routed = [
            ASPECT_OWNER_MAP.get(str(a), "General Operations")
            for a, is_det in zip(group["aspect"], detected)
            if is_det
        ]
        rows.append(
            {
                "review_id": str(review_id),
                "n_aspects": int(len(group)),
                "has_gold_negative": has_gold_neg,
                "is_mixed_complaint": is_mixed_complaint,
                "absa_negative_captured": true_neg_captured,
                "absa_false_escalation": absa_false_escalation,
                "n_routed_teams": len(set(aspects_routed)),
            }
        )
    return pd.DataFrame(rows)


def simulate_operational_ab_experiment(
    pipeline_results_df: pd.DataFrame,
    manual_seconds_per_review: float = DEFAULT_MANUAL_SECONDS_PER_REVIEW,
    seed: int = 42,
    control_mixed_capture_rate: float = CONTROL_MIXED_CAPTURE_RATE,
    control_pure_neg_capture_rate: float = CONTROL_PURE_NEG_CAPTURE_RATE,
    control_false_escalation_rate: float = CONTROL_FALSE_ESCALATION_RATE,
) -> dict[str, Any]:
    """Run calibrated 50/50 operational A/B simulation on review_id grain."""
    if (
        not (0.0 <= control_mixed_capture_rate <= 1.0)
        or not (0.0 <= control_pure_neg_capture_rate <= 1.0)
        or not (0.0 <= control_false_escalation_rate <= 1.0)
    ):
        raise ValueError("Control capture and false-escalation rate assumptions must lie between 0.0 and 1.0.")
    required_cols = {"review_id", "aspect", "aspect_detected", "pred_sentiment", "gold_sentiment"}
    missing = required_cols - set(pipeline_results_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in pipeline_results_df: {sorted(missing)}")

    review_df = _aggregate_review_level_truth(pipeline_results_df)
    n_reviews = len(review_df)
    if n_reviews < 2:
        raise ValueError("Need at least 2 unique reviews to run an A/B simulation.")

    rng = np.random.default_rng(seed)
    if n_reviews < 10:
        n_ctrl = n_reviews // 2
        assignments = np.array(["control"] * n_ctrl + ["treatment"] * (n_reviews - n_ctrl))
        rng.shuffle(assignments)
    else:
        is_treatment = rng.random(n_reviews) < 0.5
        assignments = np.where(is_treatment, "treatment", "control")

    review_df["arm"] = assignments

    # Calibrated baseline behavior: single-score review-level triage masks mixed
    # complaints behind positive/neutral praise and loses coverage under manual load.
    ctrl_capture_prob = np.where(
        review_df["is_mixed_complaint"],
        float(control_mixed_capture_rate),
        np.where(review_df["has_gold_negative"], float(control_pure_neg_capture_rate), 0.0),
    )
    ctrl_captured_draw = rng.random(n_reviews) < ctrl_capture_prob
    ctrl_false_esc_draw = (~review_df["has_gold_negative"]) & (
        rng.random(n_reviews) < float(control_false_escalation_rate)
    )

    # Calibrated triage seconds per review
    ctrl_noise = rng.lognormal(mean=0.0, sigma=0.16, size=n_reviews)
    ctrl_seconds = (manual_seconds_per_review + (review_df["n_aspects"] - 1) * 4.5) * ctrl_noise
    ctrl_seconds = np.clip(ctrl_seconds, 10.0, None)

    trt_noise = rng.lognormal(mean=0.0, sigma=0.18, size=n_reviews)
    base_trt_seconds = np.where(
        review_df["n_routed_teams"] > 0,
        4.5 + 1.8 * review_df["n_aspects"],
        manual_seconds_per_review * 0.65,
    )
    trt_seconds = np.clip(base_trt_seconds * trt_noise, 2.0, None)

    is_trt = review_df["arm"] == "treatment"
    review_df["negative_captured"] = np.where(
        review_df["has_gold_negative"],
        np.where(is_trt, review_df["absa_negative_captured"], ctrl_captured_draw),
        False,
    )
    review_df["false_escalation"] = np.where(
        ~review_df["has_gold_negative"],
        np.where(is_trt, review_df["absa_false_escalation"], ctrl_false_esc_draw),
        False,
    )
    review_df["triage_seconds"] = np.where(is_trt, trt_seconds, ctrl_seconds)

    ctrl_df = review_df[~is_trt]
    trt_df = review_df[is_trt]

    srm_res = check_srm(n_control=len(ctrl_df), n_treatment=len(trt_df), expected_ratio=0.5, alpha=0.01)

    ctrl_neg = ctrl_df[ctrl_df["has_gold_negative"]]
    trt_neg = trt_df[trt_df["has_gold_negative"]]
    capture_res = two_proportion_z_test(
        success_control=int(ctrl_neg["negative_captured"].sum()),
        n_control=max(len(ctrl_neg), 1),
        success_treatment=int(trt_neg["negative_captured"].sum()),
        n_treatment=max(len(trt_neg), 1),
        alpha=0.05,
    )

    time_res = compare_continuous_metric(
        control_values=ctrl_df["triage_seconds"].to_numpy(),
        treatment_values=trt_df["triage_seconds"].to_numpy(),
        alpha=0.05,
    )

    ctrl_non_neg = ctrl_df[~ctrl_df["has_gold_negative"]]
    trt_non_neg = trt_df[~trt_df["has_gold_negative"]]
    n_false_ctrl = int(ctrl_non_neg["false_escalation"].sum())
    n_false_trt = int(trt_non_neg["false_escalation"].sum())
    rate_ctrl = (n_false_ctrl / len(ctrl_non_neg)) if len(ctrl_non_neg) > 0 else 0.0
    rate_trt = (n_false_trt / len(trt_non_neg)) if len(trt_non_neg) > 0 else 0.0

    guardrail_res = {
        "false_escalation_rate": float(rate_trt),
        "control_false_escalation_rate": float(rate_ctrl),
        "max_allowed_rate": 0.10,
        "passed": bool(rate_trt <= 0.10),
        "n_non_negative_treatment": int(len(trt_non_neg)),
        "n_false_escalations_treatment": n_false_trt,
    }

    return {
        "records_df": review_df,
        "control_baseline": {
            "mixed_capture_rate": float(control_mixed_capture_rate),
            "pure_neg_capture_rate": float(control_pure_neg_capture_rate),
            "false_escalation_rate": float(control_false_escalation_rate),
            "manual_seconds_per_review": float(manual_seconds_per_review),
        },
        "srm": srm_res,
        "capture_rate": capture_res,
        "triage_time": time_res,
        "guardrail": guardrail_res,
        "n_total_reviews": int(n_reviews),
        "n_mixed_reviews": int(review_df["is_mixed_complaint"].sum()),
        "seed": int(seed),
    }


def _row_correct_mask(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return 1D boolean correctness mask for 1D labels or 2D multilabel targets."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch between y_true {yt.shape} and y_pred {yp.shape}.")
    if yt.ndim == 2:
        return np.all(yt == yp, axis=1)
    return yt == yp


def paired_mcnemar_test(
    y_true: np.ndarray,
    y_pred_champion: np.ndarray,
    y_pred_challenger: np.ndarray,
) -> dict[str, float]:
    """Run paired McNemar test comparing Champion and Challenger correctness."""
    champ_ok = _row_correct_mask(y_true, y_pred_champion)
    chall_ok = _row_correct_mask(y_true, y_pred_challenger)

    a = int(np.sum(champ_ok & chall_ok))
    b = int(np.sum(champ_ok & (~chall_ok)))
    c = int(np.sum((~champ_ok) & chall_ok))
    d = int(np.sum((~champ_ok) & (~chall_ok)))
    discordant = b + c

    if discordant == 0:
        method = "none"
        statistic = 0.0
        p_value = 1.0
    elif discordant < 25:
        method = "exact_binomial"
        res = stats.binomtest(min(b, c), n=discordant, p=0.5, alternative="two-sided")
        statistic = float(min(b, c))
        p_value = float(res.pvalue)
    else:
        method = "chi2_continuity_corrected"
        statistic = float(((abs(b - c) - 1.0) ** 2) / float(discordant))
        p_value = float(stats.chi2.sf(statistic, df=1))

    return {
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "discordant": discordant,
        "method": method,
        "statistic": statistic,
        "p_value": p_value,
    }


def paired_bootstrap_ci(
    y_true: np.ndarray,
    y_pred_champion: np.ndarray,
    y_pred_challenger: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired percentile bootstrap CI for (challenger - champion) metric delta."""
    yt = np.asarray(y_true)
    yc = np.asarray(y_pred_champion)
    yl = np.asarray(y_pred_challenger)
    if yt.shape[0] != yc.shape[0] or yt.shape[0] != yl.shape[0]:
        raise ValueError("All prediction arrays must share the same sample count.")

    champ_score = float(metric_fn(yt, yc))
    chall_score = float(metric_fn(yt, yl))
    observed_diff = chall_score - champ_score

    rng = np.random.default_rng(seed)
    n = yt.shape[0]
    diffs = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(metric_fn(yt[idx], yl[idx])) - float(metric_fn(yt[idx], yc[idx]))

    ci_low, ci_high = np.percentile(diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])

    return {
        "champion_score": champ_score,
        "challenger_score": chall_score,
        "diff": float(observed_diff),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_bootstrap": int(n_bootstrap),
        "alpha": float(alpha),
        "seed": int(seed),
    }


def load_and_align_paired_predictions(
    champion_det_path: Path | str,
    challenger_det_path: Path | str,
    champion_sent_path: Path | str,
    challenger_sent_path: Path | str,
) -> dict[str, Any]:
    """Load Champion and Challenger prediction CSVs and verify strict alignment."""
    champ_det = pd.read_csv(champion_det_path)
    chall_det = pd.read_csv(challenger_det_path)
    champ_sent = pd.read_csv(champion_sent_path)
    chall_sent = pd.read_csv(challenger_sent_path)

    if len(champ_det) != len(chall_det) or not np.array_equal(
        champ_det["review_id"].astype(str).to_numpy(),
        chall_det["review_id"].astype(str).to_numpy(),
    ):
        raise ValueError("Detection review_id mismatch between Champion and Challenger files.")

    y_true_det_champ = np.array([ast.literal_eval(v) for v in champ_det["y_true"]], dtype=int)
    y_pred_det_champ = np.array([ast.literal_eval(v) for v in champ_det["y_pred"]], dtype=int)

    true_cols = [f"true_{aspect}" for aspect in ABSA_ASPECT_NAMES]
    pred_cols = [f"pred_{aspect}" for aspect in ABSA_ASPECT_NAMES]
    y_true_det_chall = chall_det[true_cols].to_numpy(dtype=int)
    y_pred_det_chall = chall_det[pred_cols].to_numpy(dtype=int)

    if not np.array_equal(y_true_det_champ, y_true_det_chall):
        raise ValueError("Detection y_true labels differ between Champion and Challenger files.")

    if len(champ_sent) != len(chall_sent) or not np.array_equal(
        champ_sent["review_id"].astype(str).to_numpy(),
        chall_sent["review_id"].astype(str).to_numpy(),
    ):
        raise ValueError("Sentiment review_id mismatch between Champion and Challenger files.")

    y_true_sent_champ = champ_sent["y_true"].map(SENTIMENT_ID_TO_LABEL).to_numpy(dtype=str)
    y_pred_sent_champ = champ_sent["y_pred"].map(SENTIMENT_ID_TO_LABEL).to_numpy(dtype=str)
    y_true_sent_chall = chall_sent["true_label"].astype(str).to_numpy(dtype=str)
    y_pred_sent_chall = chall_sent["pred_label"].astype(str).to_numpy(dtype=str)

    if not np.array_equal(y_true_sent_champ, y_true_sent_chall):
        raise ValueError("Sentiment y_true labels differ between Champion and Challenger files.")

    return {
        "detection": {
            "review_ids": champ_det["review_id"].astype(str).to_numpy(),
            "y_true": y_true_det_champ,
            "y_pred_champion": y_pred_det_champ,
            "y_pred_challenger": y_pred_det_chall,
        },
        "sentiment": {
            "review_ids": champ_sent["review_id"].astype(str).to_numpy(),
            "y_true": y_true_sent_champ,
            "y_pred_champion": y_pred_sent_champ,
            "y_pred_challenger": y_pred_sent_chall,
        },
    }


def evaluate_experiment_decision(
    primary_p_value: float,
    primary_lift: float,
    srm_passed: bool,
    guardrails_passed: bool,
    alpha: float = 0.05,
    min_practical_lift: float = 0.02,
) -> dict[str, Any]:
    """Return structured SHIP, ITERATE, ROLLBACK, or INVALID_SRM decision."""
    if not srm_passed:
        return {
            "decision": "INVALID_SRM",
            "reason": "Sample Ratio Mismatch detected in assignment split.",
            "srm_passed": False,
            "guardrails_passed": bool(guardrails_passed),
            "statistically_significant": bool(primary_p_value < alpha),
            "practically_significant": bool(primary_lift >= min_practical_lift),
        }

    is_sig = bool(primary_p_value < alpha)
    if primary_lift < 0.0 and is_sig:
        return {
            "decision": "ROLLBACK",
            "reason": "Treatment caused a statistically significant regression on the primary metric.",
            "srm_passed": True,
            "guardrails_passed": bool(guardrails_passed),
            "statistically_significant": True,
            "practically_significant": False,
        }

    if not guardrails_passed:
        return {
            "decision": "ITERATE",
            "reason": "Primary metric cannot ship because one or more guardrail thresholds breached.",
            "srm_passed": True,
            "guardrails_passed": False,
            "statistically_significant": is_sig,
            "practically_significant": bool(primary_lift >= min_practical_lift),
        }

    if not is_sig or primary_lift < min_practical_lift:
        return {
            "decision": "ITERATE",
            "reason": "Lift did not cross both statistical significance and practical threshold.",
            "srm_passed": True,
            "guardrails_passed": True,
            "statistically_significant": is_sig,
            "practically_significant": bool(primary_lift >= min_practical_lift),
        }

    return {
        "decision": "SHIP",
        "reason": "SRM passed, guardrails cleared, and primary lift is statistically and practically significant.",
        "srm_passed": True,
        "guardrails_passed": True,
        "statistically_significant": True,
        "practically_significant": True,
    }


def compute_capture_sensitivity_table(
    pipeline_results_df: pd.DataFrame,
    mixed_rates: tuple[float, ...] = SENSITIVITY_MIXED_CAPTURE_GRID,
    pure_neg_rates: tuple[float, ...] = SENSITIVITY_PURE_NEG_CAPTURE_GRID,
    pure_neg_rate: float | None = None,
    manual_seconds_per_review: float = DEFAULT_MANUAL_SECONDS_PER_REVIEW,
    seed: int = 42,
    alpha: float = 0.05,
    min_practical_lift: float = 0.02,
) -> pd.DataFrame:
    """Evaluate operational SHIP vs ITERATE decisions across a 2-D grid of Control capture baselines."""
    pure_grid = (float(pure_neg_rate),) if pure_neg_rate is not None else tuple(float(r) for r in pure_neg_rates)
    rows: list[dict[str, Any]] = []
    for mixed_rate in mixed_rates:
        for pure_rate in pure_grid:
            sim = simulate_operational_ab_experiment(
                pipeline_results_df=pipeline_results_df,
                manual_seconds_per_review=manual_seconds_per_review,
                seed=seed,
                control_mixed_capture_rate=float(mixed_rate),
                control_pure_neg_capture_rate=float(pure_rate),
            )
            cap = sim["capture_rate"]
            dec = evaluate_experiment_decision(
                primary_p_value=cap["p_value"],
                primary_lift=cap["diff_abs"],
                srm_passed=sim["srm"]["srm_passed"],
                guardrails_passed=sim["guardrail"]["passed"],
                alpha=alpha,
                min_practical_lift=min_practical_lift,
            )
            rows.append(
                {
                    "control_mixed_capture_rate": float(mixed_rate),
                    "control_pure_neg_capture_rate": float(pure_rate),
                    "control_overall_capture_rate": float(cap["rate_control"]),
                    "treatment_capture_rate": float(cap["rate_treatment"]),
                    "abs_lift": float(cap["diff_abs"]),
                    "p_value": float(cap["p_value"]),
                    "guardrail_passed": bool(sim["guardrail"]["passed"]),
                    "decision": str(dec["decision"]),
                }
            )
    return pd.DataFrame(rows)


def evaluate_offline_model_comparison(
    primary_p_value: float,
    primary_lift: float,
    guardrails_passed: bool,
    alpha: float = 0.05,
    min_practical_lift: float = 0.02,
) -> dict[str, Any]:
    """Return KEEP_CHAMPION, ITERATE_CHALLENGER, or PROMOTE_CHALLENGER for offline paired model tests."""
    is_sig = bool(primary_p_value < alpha)
    if primary_lift < 0.0 and is_sig:
        return {
            "decision": "KEEP_CHAMPION",
            "reason": "Challenger significantly underperformed Champion on the held-out paired test.",
            "guardrails_passed": bool(guardrails_passed),
            "statistically_significant": True,
            "practically_significant": False,
        }
    if not guardrails_passed or not is_sig or primary_lift < min_practical_lift:
        return {
            "decision": "ITERATE_CHALLENGER",
            "reason": "Challenger did not clear accuracy lift and live release-gate guardrails.",
            "guardrails_passed": bool(guardrails_passed),
            "statistically_significant": is_sig,
            "practically_significant": bool(primary_lift >= min_practical_lift),
        }
    return {
        "decision": "PROMOTE_CHALLENGER",
        "reason": "Challenger surpassed Champion significantly and cleared all release-gate guardrails.",
        "guardrails_passed": True,
        "statistically_significant": True,
        "practically_significant": True,
    }


def estimate_operational_cost_savings(
    seconds_saved_per_review: float,
    monthly_review_volumes: tuple[int, ...] = (5000, 10000, 25000),
    hourly_agent_cost_idr: float = 45000.0,
) -> pd.DataFrame:
    """Translate per-review triage time saved into monthly agent hours, FTE equivalent, and IDR savings."""
    if seconds_saved_per_review < 0.0:
        raise ValueError("seconds_saved_per_review cannot be negative.")
    if hourly_agent_cost_idr <= 0.0:
        raise ValueError("hourly_agent_cost_idr must be positive.")

    rows: list[dict[str, Any]] = []
    for volume in monthly_review_volumes:
        if volume < 0:
            raise ValueError("monthly_review_volumes cannot contain negative counts.")
        hours_saved = (float(volume) * float(seconds_saved_per_review)) / 3600.0
        monthly_savings_idr = hours_saved * float(hourly_agent_cost_idr)
        rows.append(
            {
                "monthly_reviews": int(volume),
                "seconds_saved_per_review": float(seconds_saved_per_review),
                "hours_saved_per_month": hours_saved,
                "fte_equivalent_160h": hours_saved / 160.0,
                "hourly_agent_cost_idr": float(hourly_agent_cost_idr),
                "estimated_monthly_savings_idr": monthly_savings_idr,
                "estimated_annual_savings_idr": monthly_savings_idr * 12.0,
            }
        )
    return pd.DataFrame(rows)
