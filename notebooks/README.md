# Indonesian E-Commerce ABSA: Notebook Workflow

This folder contains the laboratory and evaluation notebooks for the Indonesian E-Commerce Aspect-Based Sentiment Analysis pipeline. All notebooks auto-detect local repository roots (`SENTIMENT_PROJECT_ROOT` or repository root) as well as Google Colab Drive mounts.

## Notebook Sequence

| Notebook | Purpose | Main Handoff |
|---|---|---|
| `01_eda_and_data_preparation.ipynb` | Audit clause-level dataset, EDA, prepare modeling tables | `output/prepared_data/` |
| `02_modeling_and_evaluation.ipynb` | Task contracts, frozen splits, TF-IDF / IndoBERT / IndoBERTweet training & selection, Span QA extraction, `sample_reviews_130` verification, and handoff validation | `models/`, `output/evaluation/`, `output/figures/` |
| `03_performance_benchmarking.ipynb` | Benchmark production IndoBERT models (`detection`, `sentiment`, `extraction` + multitask footprint reference): latency, throughput, RAM/VRAM | `output/benchmarking/` |
| `04_end_to_end_evaluation_and_release_gate.ipynb` | Pre-Deployment Release Gate: runs production `src.absa_model.ABSAModel` on frozen test split, measures cascading errors & Go/No-Go gate | `output/absa_pipeline/`, `output/reports/` |
| `05_ab_testing_and_business_impact.ipynb` | Dual-Experiment A/B Testing: calibrated operational impact simulation (Control vs ABSA Auto-Triage) and empirical paired Champion vs Challenger evaluation | `output/ab_testing/`, `output/figures/ab_testing/` |

## Run Order

1. Verify `dataset/absa_v3/data/` and `dataset/raw/PRDECT-ID Dataset.csv` exist.
2. Run `01_eda_and_data_preparation.ipynb` top-to-bottom.
3. Run `02_modeling_and_evaluation.ipynb` (set `RUN_TRANSFORMER_TRAINING = True` on GPU when retraining).
4. Run `03_performance_benchmarking.ipynb` on target GPU/CPU hardware.
5. Run `04_end_to_end_evaluation_and_release_gate.ipynb` to verify the End-to-End Release Gate before deployment.
6. Run `05_ab_testing_and_business_impact.ipynb` on CPU (without GPU or model weights) to verify operational impact metrics, sensitivity analysis, paired model tests, and final `SHIP`/`ITERATE` or `KEEP_CHAMPION` decisions.
