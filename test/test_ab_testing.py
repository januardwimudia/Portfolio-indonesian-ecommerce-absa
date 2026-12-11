from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ab_testing import (
    CONTROL_FALSE_ESCALATION_RATE,
    CONTROL_MIXED_CAPTURE_RATE,
    CONTROL_PURE_NEG_CAPTURE_RATE,
    SENSITIVITY_MIXED_CAPTURE_GRID,
    SENSITIVITY_PURE_NEG_CAPTURE_GRID,
    check_srm,
    compare_continuous_metric,
    compute_capture_sensitivity_table,
    compute_two_proportion_power_sample_size,
    evaluate_experiment_decision,
    evaluate_offline_model_comparison,
    estimate_operational_cost_savings,
    load_and_align_paired_predictions,
    paired_bootstrap_ci,
    paired_mcnemar_test,
    simulate_operational_ab_experiment,
    two_proportion_z_test,
)


def test_power_sample_size_returns_positive_per_arm() -> None:
    res = compute_two_proportion_power_sample_size(
        baseline_rate=0.65,
        mde_abs=0.10,
        alpha=0.05,
        power=0.80,
    )
    assert res["n_per_arm"] > 0
    assert res["total_n"] == res["n_per_arm"] * 2
    assert res["baseline_rate"] == pytest.approx(0.65)
    assert res["treatment_rate"] == pytest.approx(0.75)


def test_check_srm_detects_balanced_and_imbalanced_splits() -> None:
    ok = check_srm(n_control=331, n_treatment=331, expected_ratio=0.5, alpha=0.01)
    assert ok["srm_passed"] is True
    assert ok["p_value"] > 0.01

    bad = check_srm(n_control=600, n_treatment=400, expected_ratio=0.5, alpha=0.01)
    assert bad["srm_passed"] is False
    assert bad["p_value"] < 0.01


def test_two_proportion_z_test_detects_lift_and_ci() -> None:
    res = two_proportion_z_test(130, 200, 175, 200, alpha=0.05)
    assert res["diff_abs"] == pytest.approx(0.225, abs=1e-6)
    assert res["p_value"] < 0.001
    assert res["ci_low"] < res["diff_abs"] < res["ci_high"]


def test_compare_continuous_metric_runs_welch_and_mannwhitney() -> None:
    ctrl = np.array([44.0, 46.0, 45.0, 47.0, 43.0])
    trt = np.array([8.0, 9.0, 7.5, 10.0, 8.5])
    res = compare_continuous_metric(ctrl, trt, alpha=0.05)
    assert res["mean_diff"] < 0.0
    assert res["welch_p_value"] < 0.001
    assert res["mannwhitney_p_value"] < 0.05
    assert res["ci_low"] < res["mean_diff"] < res["ci_high"]


def test_paired_mcnemar_handles_zero_discordant_pairs() -> None:
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0])
    res = paired_mcnemar_test(y_true, y_pred, y_pred)
    assert res["b"] == 0
    assert res["c"] == 0
    assert res["statistic"] == 0.0
    assert res["p_value"] == 1.0


def test_paired_bootstrap_ci_is_deterministic_with_seed() -> None:
    y_true = np.array([1, 0, 1, 1, 0, 1, 0, 0])
    champ = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    chall = np.array([1, 0, 1, 1, 0, 1, 1, 0])

    def acc_fn(yt: np.ndarray, yp: np.ndarray) -> float:
        return float(np.mean(yt == yp))

    r1 = paired_bootstrap_ci(y_true, champ, chall, acc_fn, n_bootstrap=200, seed=42)
    r2 = paired_bootstrap_ci(y_true, champ, chall, acc_fn, n_bootstrap=200, seed=42)
    assert r1 == r2
    assert r1["ci_low"] <= r1["diff"] <= r1["ci_high"]


def test_load_and_align_paired_predictions_rejects_mismatched_review_ids(tmp_path: Path) -> None:
    champ_det = tmp_path / "champ_det.csv"
    chall_det = tmp_path / "chall_det.csv"
    champ_sent = tmp_path / "champ_sent.csv"
    chall_sent = tmp_path / "chall_sent.csv"

    pd.DataFrame(
        {
            "review_id": ["R1", "R2"],
            "y_true": ["[1,0,0,0,0]", "[0,1,0,0,0]"],
            "y_pred": ["[1,0,0,0,0]", "[0,1,0,0,0]"],
        }
    ).to_csv(champ_det, index=False)
    pd.DataFrame(
        {
            "review_id": ["R2", "R1"],
            "true_Pengiriman": [0, 1],
            "true_Produk / Barang": [1, 0],
            "true_Penjual / Toko": [0, 0],
            "true_Packaging": [0, 0],
            "true_Kesesuaian Produk": [0, 0],
            "pred_Pengiriman": [0, 1],
            "pred_Produk / Barang": [1, 0],
            "pred_Penjual / Toko": [0, 0],
            "pred_Packaging": [0, 0],
            "pred_Kesesuaian Produk": [0, 0],
        }
    ).to_csv(chall_det, index=False)
    pd.DataFrame({"review_id": ["R1"], "y_true": [0], "y_pred": [0]}).to_csv(champ_sent, index=False)
    pd.DataFrame({"review_id": ["R1"], "true_label": ["Negative"], "pred_label": ["Negative"]}).to_csv(
        chall_sent, index=False
    )

    with pytest.raises(ValueError, match="review_id"):
        load_and_align_paired_predictions(champ_det, chall_det, champ_sent, chall_sent)


def test_evaluate_decision_blocks_ship_on_srm_or_guardrail_breach() -> None:
    srm_fail = evaluate_experiment_decision(
        primary_p_value=0.001,
        primary_lift=0.15,
        srm_passed=False,
        guardrails_passed=True,
    )
    assert srm_fail["decision"] == "INVALID_SRM"

    guardrail_fail = evaluate_experiment_decision(
        primary_p_value=0.001,
        primary_lift=0.15,
        srm_passed=True,
        guardrails_passed=False,
    )
    assert guardrail_fail["decision"] in {"ITERATE", "ROLLBACK"}
    assert guardrail_fail["decision"] != "SHIP"

    ship_ok = evaluate_experiment_decision(
        primary_p_value=0.001,
        primary_lift=0.15,
        srm_passed=True,
        guardrails_passed=True,
    )
    assert ship_ok["decision"] == "SHIP"


def test_simulate_operational_ab_experiment_is_reproducible_with_seed() -> None:
    df = pd.DataFrame(
        {
            "review_id": ["R1", "R1", "R2", "R3", "R3", "R4"],
            "aspect": [
                "Pengiriman",
                "Produk / Barang",
                "Packaging",
                "Pengiriman",
                "Penjual / Toko",
                "Produk / Barang",
            ],
            "aspect_detected": [1, 1, 1, 1, 1, 1],
            "detection_correct": [1, 1, 1, 1, 0, 1],
            "pred_sentiment": ["Negative", "Positive", "Negative", "Positive", "Negative", "Neutral"],
            "gold_sentiment": ["Negative", "Positive", "Negative", "Positive", "Negative", "Neutral"],
            "sentiment_correct": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    r1 = simulate_operational_ab_experiment(df, manual_seconds_per_review=45.0, seed=42)
    r2 = simulate_operational_ab_experiment(df, manual_seconds_per_review=45.0, seed=42)
    assert r1["srm"]["n_control"] + r1["srm"]["n_treatment"] == 4
    assert r1["capture_rate"] == r2["capture_rate"]
    assert r1["guardrail"] == r2["guardrail"]
    assert r1["records_df"].equals(r2["records_df"])
    assert r1["control_baseline"] == {
        "mixed_capture_rate": CONTROL_MIXED_CAPTURE_RATE,
        "pure_neg_capture_rate": CONTROL_PURE_NEG_CAPTURE_RATE,
        "false_escalation_rate": CONTROL_FALSE_ESCALATION_RATE,
        "manual_seconds_per_review": 45.0,
    }


def test_simulate_rejects_out_of_range_control_rates() -> None:
    df = pd.DataFrame(
        {
            "review_id": ["R1", "R2"],
            "aspect": ["Pengiriman", "Packaging"],
            "aspect_detected": [1, 1],
            "pred_sentiment": ["Negative", "Positive"],
            "gold_sentiment": ["Negative", "Positive"],
        }
    )
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        simulate_operational_ab_experiment(df, control_mixed_capture_rate=1.2)
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        simulate_operational_ab_experiment(df, control_false_escalation_rate=-0.1)


def test_capture_sensitivity_table_covers_2d_grid_and_ship_to_iterate_transition() -> None:
    rows = []
    for i in range(60):
        rid = f"REV-{i:03d}"
        rows.append(
            {
                "review_id": rid,
                "aspect": "Pengiriman",
                "aspect_detected": 1,
                "detection_correct": 1,
                "pred_sentiment": "Negative",
                "gold_sentiment": "Negative",
                "sentiment_correct": 1.0,
            }
        )
        rows.append(
            {
                "review_id": rid,
                "aspect": "Produk / Barang",
                "aspect_detected": 1,
                "detection_correct": 1,
                "pred_sentiment": "Positive",
                "gold_sentiment": "Positive",
                "sentiment_correct": 1.0,
            }
        )
    df = pd.DataFrame(rows)
    sens_df = compute_capture_sensitivity_table(
        df,
        mixed_rates=(0.15, 0.50, 0.85),
        pure_neg_rates=(0.75, 0.88),
        manual_seconds_per_review=45.0,
        seed=42,
    )
    assert len(sens_df) == 6
    assert list(sens_df.columns) == [
        "control_mixed_capture_rate",
        "control_pure_neg_capture_rate",
        "control_overall_capture_rate",
        "treatment_capture_rate",
        "abs_lift",
        "p_value",
        "guardrail_passed",
        "decision",
    ]
    assert sens_df.iloc[0]["decision"] == "SHIP"
    assert sens_df.iloc[-1]["decision"] == "ITERATE"
    assert len(SENSITIVITY_MIXED_CAPTURE_GRID) * len(SENSITIVITY_PURE_NEG_CAPTURE_GRID) == 35


def test_evaluate_offline_model_comparison_uses_keep_champion_not_rollback() -> None:
    keep_res = evaluate_offline_model_comparison(
        primary_p_value=0.001,
        primary_lift=-0.05,
        guardrails_passed=True,
    )
    assert keep_res["decision"] == "KEEP_CHAMPION"

    iter_res = evaluate_offline_model_comparison(
        primary_p_value=0.001,
        primary_lift=0.05,
        guardrails_passed=False,
    )
    assert iter_res["decision"] == "ITERATE_CHALLENGER"

    promote_res = evaluate_offline_model_comparison(
        primary_p_value=0.001,
        primary_lift=0.05,
        guardrails_passed=True,
    )
    assert promote_res["decision"] == "PROMOTE_CHALLENGER"


def test_estimate_operational_cost_savings_computes_hours_and_idr() -> None:
    savings_df = estimate_operational_cost_savings(
        seconds_saved_per_review=36.0,
        monthly_review_volumes=(10000,),
        hourly_agent_cost_idr=45000.0,
    )
    row = savings_df.iloc[0]
    assert row["monthly_reviews"] == 10000
    assert row["hours_saved_per_month"] == pytest.approx(100.0)
    assert row["fte_equivalent_160h"] == pytest.approx(100.0 / 160.0)
    assert row["estimated_monthly_savings_idr"] == pytest.approx(4_500_000.0)
    assert row["estimated_annual_savings_idr"] == pytest.approx(54_000_000.0)
