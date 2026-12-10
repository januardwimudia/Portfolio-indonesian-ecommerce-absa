# Indonesian E-Commerce Sentiment Analysis: Notebook Workflow

This folder contains the laboratory notebooks for the ABSA v3 workflow. All notebooks auto-detect local roots (`SENTIMENT_PROJECT_ROOT` or repo root) as well as Google Colab Drive mounts.

## Notebook Sequence

| Notebook | Purpose | Main Handoff |
|---|---|---|
| `01_eda_and_data_preparation.ipynb` | Audit clause-level ABSA v3 dataset, EDA, prepare modeling tables | `output/prepared_data/` |
| `02_modeling_and_evaluation.ipynb` | Task contracts, frozen v3 splits, TF-IDF / IndoBERT / IndoBERTweet training & selection, Span QA extraction, `sample_reviews_130` verification, and handoff validation | `models/`, `output/evaluation/`, `output/figures/` |
| `03_performance_benchmarking.ipynb` | Benchmark production IndoBERT models (`detection`, `sentiment`, `extraction` + optional `absa_multitask` footprint): latency, throughput, RAM/VRAM | `output/benchmarking/` |
| `04_end_to_end_evaluation_and_release_gate.ipynb` | Pre-Deployment Release Gate: runs production `src.absa_model.ABSAModel` on frozen test split, measures cascading errors & Go/No-Go gate | `output/absa_pipeline/`, `output/reports/` |
| `training_1file.ipynb` *(offline R&D, not committed here)* | Experimental single-encoder 3-head multitask IndoBERT (`model.pt`) challenger | `models/absa_multitask/indobert/` |

## Run Order

1. Verify `dataset/absa_v3/data/` and `dataset/raw/PRDECT-ID Dataset.csv` exist.
2. Run `01_eda_and_data_preparation.ipynb` top-to-bottom.
3. Run `02_modeling_and_evaluation.ipynb` (set `RUN_TRANSFORMER_TRAINING = True` on GPU when retraining).
4. Run `03_performance_benchmarking.ipynb` on target GPU/CPU hardware.
5. Run `04_end_to_end_evaluation_and_release_gate.ipynb` to run the pre-deployment release gate before shipping.
