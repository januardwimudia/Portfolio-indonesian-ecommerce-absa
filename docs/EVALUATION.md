# Model Evaluation and Selection (ABSA v3)

## Objective

Replace legacy review-level binary sentiment classification with a three-stage Aspect-Based Sentiment Analysis (ABSA) system across five e-commerce aspects (`Pengiriman`, `Produk / Barang`, `Penjual / Toko`, `Packaging`, `Kesesuaian Produk`) and three sentiment classes (`Negative`, `Neutral`, `Positive`).

## Dataset and Frozen Split

The active corpus is `dataset/absa_v3/data/`, built at the clause level with a frozen `70% / 15% / 15%` (`train / val / test`) split grouped by `review_id` (plus `review_group` isolation checks in `notebooks/02_modeling_and_evaluation.ipynb`).

- **Aspect detection:** one row per review with five binary labels. All-zero rows stay in the dataset as hard negatives (`INCLUDE_ALL_ZERO_DETECTION_ROWS = True`).
- **Aspect sentiment:** one row per `(review_id, aspect, clause)` formatted as `[ASPECT] {aspect} [EVIDENCE] {clause} [REVIEW] {review}`.
- **Span extraction:** character offsets derived deterministically from v3 clauses via `src/build_span_dataset.py`.

## Validation-Based Model Selection

Three model families (`TF-IDF + Logistic Regression`, `IndoBERT`, `IndoBERTweet`) were trained on the same split and compared using **validation `macro_f1`** (`output/evaluation/model_comparison_validation.csv` and `output/evaluation/cross_task_comparison/model_selection.csv`):

| Task | Model | Validation Macro-F1 | Test Macro-F1 | Test Secondary Metric |
|---|---|---:|---:|---:|
| Aspect Detection | TF-IDF + Logistic Regression | 0.8277 | 0.8373 | 0.6629 (subset acc) |
| Aspect Detection | **IndoBERT (Selected)** | **0.9212** | **0.9342** | **0.8611** (subset acc) |
| Aspect Detection | IndoBERTweet | 0.9172 | 0.9282 | 0.8346 (subset acc) |
| Aspect Sentiment | TF-IDF + Logistic Regression | 0.8095 | 0.8259 | 0.8336 (accuracy) |
| Aspect Sentiment | **IndoBERT (Selected)** | **0.9801** | **0.9841** | **0.9852** (accuracy) |
| Aspect Sentiment | IndoBERTweet | 0.9600 | 0.9649 | 0.9672 (accuracy) |

Based on these validation results, `src/absa_model.py` loads `models/aspect_detection/indobert/` (with validation-calibrated per-label `thresholds.json`), `models/aspect_sentiment/indobert/`, and `models/aspect_extraction/indobert/`.

## Limitations and Interpretation

- **Silver-label provenance:** v3 training/test labels are rule-derived silver annotations (`dataset/absa_v3/DATA_CARD.md`). `Neutral` is partly assigned when no polarity cue matches, so headline metrics should be checked against the human-adjudicated `gold_annotation_batch.csv` before scaling.
- **Cascading error risk:** Stage-level F1 evaluates each model on clean inputs. Full-pipeline behavior, where a missed aspect can never be scored for sentiment, is gated in `notebooks/04_end_to_end_evaluation_and_release_gate.ipynb`.
- **Single-file R&D challenger:** `notebooks/training_1file.ipynb` experiments with a single shared-encoder 3-head model (`models/absa_multitask/indobert/`), kept offline as an experiment and not served by the production API.
