# Executive Summary: Indonesian E-Commerce ABSA & Operational Triage

## 1. Business Problem

Single-score review sentiment buries actionable operational defects inside mixed feedback. When a buyer writes a positive comment about product quality alongside a shipping complaint, a review-level score frequently classifies the whole review as positive or neutral, hiding the logistics issue from the responsible operations team and forcing agents to read reviews manually at ~45 seconds per review.

This system decomposes each Indonesian e-commerce review into five operational aspect dimensions (`Pengiriman`, `Produk / Barang`, `Penjual / Toko`, `Packaging`, `Kesesuaian Produk`), predicts per-aspect sentiment (`Negative`, `Neutral`, `Positive`), extracts supporting evidence clauses, and routes negative issues directly into prioritized team action queues with confidence-based human review escalation.

---

## 2. Target KPIs & Estimated Operational Impact

Evaluation combines end-to-end held-out testing (`N = 662` unique reviews, `1,106` aspect-level rows in `output/absa_pipeline/pipeline_results.csv`) with a calibrated 50/50 operational simulation (`output/ab_testing/ab_test_summary.json`) under calibrated baseline assumptions (swept across a 35-cell 2-D grid in `output/ab_testing/exp_a_baseline_sensitivity.csv`: `25%` base capture on mixed complaints, `80%` capture on pure-negative reviews, `Rp 45,000/hour` CS/ops agent rate):

| KPI / Business Metric | Baseline (Control) | ABSA Auto-Triage (Treatment) | Observed Delta / Impact |
|---|---|---|---|
| Negative Complaint Capture Rate | 66.67% | 84.47% | **+17.80% abs** (`p = 0.00336`, 95% CI `[+6.06%, +29.54%]`) |
| Mean Triage Time per Review (Simulated) | 48.56s | 7.83s | **-40.73s (-83.9%)** per review |
| False Escalation Rate (Guardrail <= 10%) | 6.22% | 6.76% | **PASS** (3.24 pp below limit) |
| Production Storage Footprint | 1,424.00 MB (3-Stage) | 475.49 MB (1-File Challenger) | 3-Stage retained for superior accuracy |

### Estimated Monthly Capacity & Cost Savings (at Rp 45,000 / Hour)

| Monthly Review Volume | Agent Hours Saved / Month | FTE Equivalent (160h) | Estimated Monthly Savings (IDR) | Estimated Annual Savings (IDR) |
|---:|---:|---:|---:|---:|
| 5,000 | 56.6 hours | 0.35 FTE | Rp 2,545,605 | Rp 30,547,265 |
| 10,000 | 113.1 hours | 0.71 FTE | Rp 5,091,211 | Rp 61,094,531 |
| 25,000 | 282.8 hours | 1.77 FTE | Rp 12,728,027 | Rp 152,736,327 |

> **Two-Layer Valuation & Pareto Team Focus:** IDR figures above quantify **Layer 1** direct triage labor efficiency only (valuing **Layer 2** refund/churn prevention in IDR requires transaction data such as `average_order_value`, `refund_cost`, and `repeat_purchase_rate`). Across `234` detected negative aspect tickets on the held-out test set (`output/figures/ab_testing/exp_a_business_impact_and_routing.png`), **`Product QA & Sourcing`** (`46.2%`, `108` tickets) and **`Catalog & Merchandising`** (`17.9%`, `42` tickets) account for **`64.1%`** of total complaint load.

---

## 3. Strategic Recommendations

1. **Deploy ABSA Auto-Triage Workflow (`SHIP`):** Aspect-level routing captures hidden complaints from mixed reviews, maps issues directly to 5 operational owner teams (`Logistics & Fulfillment`, `Product QA & Sourcing`, `Customer Service & Seller Ops`, `Warehouse & Packaging Ops`, `Catalog & Merchandising`), and protects quality with a confidence-gated Human Review Queue. Across the 35-cell 2-D sensitivity heatmap (`output/figures/ab_testing/exp_a_baseline_sensitivity.png`), `26` of `35` scenarios yield `SHIP` and `9` yield `ITERATE` (shifting once pure-negative capture reaches `88%` with mixed `>= 30%`, or mixed capture reaches `>= 48%` with pure-negative `>= 80%`).
2. **Retain Three-Stage IndoBERT as Active Champion (`KEEP_CHAMPION`):** On aligned held-out test evaluations, the deployed three-stage IndoBERT pipeline outperforms the experimental single-encoder multitask challenger on both Aspect Detection (`86.11%` vs `80.68%` subset accuracy, McNemar `p = 0.000078`) and Aspect Sentiment (`98.52%` vs `97.27%`, McNemar `p = 0.01496`), while having cleared live span-extraction latency benchmarks.

---

## 4. Key Risks & Mitigations

| Risk | Operational Impact | Mitigation Built Into System |
|---|---|---|
| Weak/rule-derived training labels (silver labels) | Headline test accuracy overstates generalization to unseen free text | Documented silver-label caveat across model cards, plus empty `gold_annotation_batch.csv` prepared for manual audit |
| Calibrated simulation vs live production traffic | Actual speedups and capture rates may differ under real queue workflows | Sensitivity grid spans `20%` to `55%` mixed capture x `70%` to `88%` pure-negative capture (`exp_a_baseline_sensitivity.csv`), paired with live timestamp logging before full rollout |
| Low-confidence or unresolved aspect predictions | Automated misrouting wastes team bandwidth | `src/business_actions.py` isolates `sentiment_unresolved` and low-confidence predictions (`< 0.65`) into a dedicated Human Review Queue |
| Model serving latency under CPU constraints | Slow container startup or API timeouts | Multi-stage Docker deployment with `/ready` health gate, batch inference limits, and explicit ~6 GB RAM sizing guidance |
