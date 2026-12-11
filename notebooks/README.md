# Indonesian E-Commerce ABSA: Business Impact & Development Notebooks

> **Scope Split:** The root [README.md](../README.md) covers user onboarding, API/Dashboard endpoints, and Docker deployment. This guide highlights the **Business Analyst (BA) value chain first**, followed by the technical notebook lifecycle (`01` through `05`) that produces and validates those numbers.

---

## 1. Business Analyst Value Chain (Two-Layer Impact Framework)

![Layer 1 Annual IDR Cost Savings and Layer 2 Pareto Owner-Team Routing](../output/figures/ab_testing/exp_a_business_impact_and_routing.png)

Automated aspect-based triage converts held-out evaluation evidence (`N = 662` reviews, `1,106` aspect rows) and `src/business_actions.py` routing rules into two measurable business value layers:

### Layer 1: Direct Operational Cost Savings (Quantified in IDR)

Replacing manual review-level reading (~45 seconds/review) with automated aspect routing lowers simulated mean triage time by **`40.73 seconds/review`** (`48.56s` down to `7.83s`). At an operations/CS labor rate of **`Rp 45,000/hour`** (~`Rp 7.2M/month` for a 160-hour FTE):

| Monthly Review Volume | Agent Hours Saved / Month | FTE Equivalent (160h) | Est. Monthly Savings (IDR) | Est. Annual Savings (IDR) | Est. Extra Neg. Reviews Captured / Mo (Layer 2) |
|---:|---:|---:|---:|---:|---:|
| 5,000 | 56.6 hours | 0.35 FTE | Rp 2,545,605 | Rp 30,547,265 | +268 reviews |
| 10,000 | 113.1 hours | 0.71 FTE | Rp 5,091,211 | Rp 61,094,531 | +535 reviews |
| 25,000 | 282.8 hours | 1.77 FTE | Rp 12,728,027 | Rp 152,736,327 | +1,338 reviews |

### Layer 2: Revenue & Refund Protection Proxy & Pareto Team Priority

Mixed reviews (positive product praise paired with a shipping or packaging failure) often hide complaints under one aggregate sentiment score. Automated aspect routing lifts Negative Complaint Capture Rate from **`66.67%` to `84.47%`** (`+17.80 pp`, `p = 0.00336`) while keeping False Escalation Rate at **`6.76%`** (`<= 10.0%` guardrail) and routing `234` detected negative tickets on the held-out test set across five owner teams via `ASPECT_OWNER_MAP`:

| BA Priority | Aspect | Owner Team (`src/business_actions.py`) | Negative Tickets | Unique Reviews | Share (%) | Cumulative (%) |
|---|---|---|---:|---:|---:|---:|
| P1 - Immediate Focus | `Produk / Barang` | Product QA & Sourcing | 108 | 108 | 46.2% | 46.2% |
| P2 - Secondary Focus | `Kesesuaian Produk` | Catalog & Merchandising | 42 | 42 | 17.9% | 64.1% |
| P2 - Secondary Focus | `Penjual / Toko` | Customer Service & Seller Ops | 33 | 33 | 14.1% | 78.2% |
| P3 - Monitor & Optimize | `Pengiriman` | Logistics & Fulfillment | 31 | 31 | 13.2% | 91.4% |
| P3 - Monitor & Optimize | `Packaging` | Warehouse & Packaging Ops | 20 | 20 | 8.5% | 99.9% |

> **Financial Boundary Note:** Layer 1 IDR figures capture direct labor triage efficiency only. Converting Layer 2 (`+17.80 pp` recovered negative complaints) into avoided refund cost or retained revenue in IDR requires order-level transaction data (`average_order_value`, `refund_cost`, `repeat_purchase_rate`) outside this review dataset.

---

## 2. Experiment & Visual Evidence Gallery

Real artifacts rendered from executing Notebook `05` (`output/ab_testing/ab_test_summary.json` and `output/figures/ab_testing/`):

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="../output/figures/ab_testing/exp_a_capture_rate_ci.png" alt="Experiment A Capture Rate CI" width="100%" />
      <br /><strong>Experiment A Primary Lift:</strong> Negative complaint capture rises from <code>66.67%</code> to <code>84.47%</code> (<code>+17.80 pp</code>, 95% CI).
    </td>
    <td width="50%" valign="top">
      <img src="../output/figures/ab_testing/exp_a_triage_time_dist.png" alt="Experiment A Triage Time Distribution" width="100%" />
      <br /><strong>Triage Time Reduction:</strong> Simulated triage latency drops from <code>48.56s</code> to <code>7.83s</code> per review (<code>-83.9%</code>).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="../output/figures/ab_testing/exp_a_baseline_sensitivity.png" alt="Experiment A 2D Sensitivity Heatmap" width="100%" />
      <br /><strong>2-D Baseline Sensitivity (35 Scenarios):</strong> Decision holds at <code>SHIP</code> across <code>26/35</code> cells and shifts to <code>ITERATE</code> in <code>9/35</code> high-baseline cells.
    </td>
    <td width="50%" valign="top">
      <img src="../output/figures/ab_testing/exp_b_champion_vs_challenger.png" alt="Experiment B Champion vs Challenger" width="100%" />
      <br /><strong>Experiment B Paired Model Audit:</strong> 3-stage Champion stays ahead on Detection (<code>86.11%</code> vs <code>80.68%</code>) and Sentiment (<code>98.52%</code> vs <code>97.27%</code>).
    </td>
  </tr>
</table>

---

## 3. Synchronized Notebook Lifecycle (`01` to `05`)

All notebooks auto-detect local clones (`SENTIMENT_PROJECT_ROOT` override supported) as well as Google Colab Drive mounts, and hand off validated artifacts sequentially:

| Notebook | Exact Notebook Header | Input Contract | Exit / Gate Criteria | Main Handoff Artifacts |
|---|---|---|---|---|
| [01_eda_and_data_preparation.ipynb](01_eda_and_data_preparation.ipynb) | `# 01: EDA and Data Preparation` | `dataset/absa_v3/data/` and `dataset/raw/PRDECT-ID Dataset.csv` | Leakage-free `review_id` split check, aspect co-occurrence audit, span QA prep | `output/prepared_data/` |
| [02_modeling_and_evaluation.ipynb](02_modeling_and_evaluation.ipynb) | `# 02: Modeling and Evaluation` | `output/prepared_data/` and `dataset/absa_v3/data/` | Validation `macro_f1` selection (TF-IDF + LR vs IndoBERT vs IndoBERTweet), `thresholds.json`, Span QA | `models/`, `output/evaluation/`, `output/figures/` |
| [03_performance_benchmarking.ipynb](03_performance_benchmarking.ipynb) | `# 03: Performance Benchmarking (Production IndoBERT & Multitask Challenger)` | Trained `models/` + multitask footprint reference | Single and batch latency (`mean`, `p95`), throughput, RAM/VRAM profiling | `output/benchmarking/` |
| [04_end_to_end_evaluation_and_release_gate.ipynb](04_end_to_end_evaluation_and_release_gate.ipynb) | `# 04: End-to-End ABSA Pipeline Evaluation & Pre-Deployment Release Gate` | Three-stage `src.absa_model.ABSAModel` and frozen test split (`792` reviews) | Cascading audit (`96.27%` detection recall, `87.62%` recovery, `4.15%` missed negative share), Gate `PASSED (3/3)` | `output/absa_pipeline/` |
| [05_ab_testing_and_business_impact.ipynb](05_ab_testing_and_business_impact.ipynb) | `# 05: A/B Testing and Business Impact` | `output/absa_pipeline/pipeline_results.csv`, `output/benchmarking/*.csv`, paired test predictions | SRM `p = 0.6409`, `+17.80 pp` lift (`p = 0.00336`), guardrail `6.76% <= 10%`, `KEEP_CHAMPION`, Layer 1 & 2 BA impact | `output/ab_testing/`, `output/figures/ab_testing/` |

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="../output/figures/eda/aspect_sentiment_distribution.png" alt="Notebook 01 Aspect Sentiment Distribution" width="100%" />
      <br /><strong>Notebook 01 EDA:</strong> Clause-level sentiment balance across all five Indonesian e-commerce aspect dimensions.
    </td>
    <td width="50%" valign="top">
      <img src="../output/figures/benchmarking/latency_and_throughput.png" alt="Notebook 03 Latency and Throughput" width="100%" />
      <br /><strong>Notebook 03 Benchmarking:</strong> Single-review and batch inference latency plus throughput scaling across production stages.
    </td>
  </tr>
</table>

---

## 4. Artifact-to-Decision Lineage, Caveats & Run Order

### Artifact-to-Decision Lineage

- **Production Inference Engine (`../src/absa_model.py`):** Consumes `models/aspect_{detection,sentiment,extraction}/indobert/` and `thresholds.json` selected in Notebook `02` and validated end-to-end in Notebook `04`.
- **Operational Triage & Team Routing (`../src/business_actions.py`):** Maps predicted aspect sentiments into prioritized queues (`High` / `Medium` / `Low`) and isolates low-confidence or `sentiment_unresolved` items into the Human Review Queue for the Streamlit dashboard (`../app.py`).
- **Executive & Experiment Outputs:** Notebook `05` exports machine-readable results to `../output/ab_testing/ab_test_summary.json`, stakeholder charts to `../output/figures/ab_testing/exp_a_business_impact_and_routing.png`, and feeds [docs/EXECUTIVE_SUMMARY.md](../docs/EXECUTIVE_SUMMARY.md).

### Honest Methodology Caveats

- **Silver-Label Provenance:** Training and held-out labels originate from rule-based/weak supervision on `dataset/absa_v3/` rather than human-adjudicated gold labels. See `../dataset/absa_v3/DATA_CARD.md` before quoting headline accuracy outside this benchmark.
- **Calibrated Simulation vs Live Traffic:** Experiment A evaluates operational impact via calibrated simulation (`25%` Control capture on mixed reviews, `80%` on pure-negative reviews) and maps sensitivity across a 35-cell 2-D grid (`26 SHIP`, `9 ITERATE` in `../output/ab_testing/exp_a_baseline_sensitivity.csv`). Live production randomization and real agent timestamps are needed to replace calibrated assumptions.
- **Offline Architecture Comparison:** Experiment B proves the 3-stage Champion outperforms the 1-file multitask Challenger on paired held-out predictions (`KEEP_CHAMPION`), while noting the Challenger lacks a live single-review latency benchmark (`Not benchmarked live`).

### Recommended Run Order

1. Verify `dataset/absa_v3/data/` and `dataset/raw/PRDECT-ID Dataset.csv` exist locally.
2. Run `01_eda_and_data_preparation.ipynb` top-to-bottom.
3. Run `02_modeling_and_evaluation.ipynb` (set `RUN_TRANSFORMER_TRAINING = True` on GPU only when retraining weights).
4. Run `03_performance_benchmarking.ipynb` on target CPU/GPU hardware.
5. Run `04_end_to_end_evaluation_and_release_gate.ipynb` to verify the Pre-Deployment Release Gate before serving.
6. Run `05_ab_testing_and_business_impact.ipynb` on CPU (no GPU or model weights required) to verify A/B metrics, 2-D sensitivity, IDR cost savings, and Pareto routing outputs.
