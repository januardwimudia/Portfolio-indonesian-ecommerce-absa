# Architecture

## Purpose

The system turns Indonesian e-commerce reviews into structured aspect-level outputs (`Pengiriman`, `Produk / Barang`, `Penjual / Toko`, `Packaging`, `Kesesuaian Produk`), supporting evidence spans, and routed complaint tickets. Model inference stays decoupled behind FastAPI so the backend can scale and run tests independently from the Streamlit dashboard.

## Runtime Components

```text
User Input (Streamlit `app.py`: Multiline Text / CSV <= 5 MiB, <= 3,000 rows, <= 600 chars, or 1-click Sample)
  │
  ▼  `src/ui/views.py` -> `src/services/api_client.py` (shared `parse_review_csv` + HTTP Session)
  │
  ▼  FastAPI (`api/app.py`): `/absa/predict`, `/absa/predict/bulk`, `/absa/predict/csv`
  │    ├─ Input validation (`src/preprocessing.py`, `src/review_csv.py`)
  │    └─ Thread-safe 3-stage pipeline (`src/absa_model.py::ABSAModel`):
  │         1. Aspect Detection   : `models/aspect_detection/indobert/` + `thresholds.json`
  │         2. Evidence Extraction: `models/aspect_extraction/indobert/` (QA, stride=64) -> fallback `src/span_utils.py`
  │         3. Aspect Sentiment   : `models/aspect_sentiment/indobert/` (`Negative` / `Neutral` / `Positive`)
  │
  ▼  JSON `ABSABulkResponse`
  │
  ▼  Dashboard Analytics (`src/services/analytics.py::build_analysis`)
  │    ├─ Mention-basis percentages & unresolved per-aspect isolation
  │    ├─ Static Plotly charts, sentiment-stacked Top Words, & Word Clouds (`src/ui/components.py`)
  │    ├─ Action & Triage layer (`src/business_actions.py`): owner routing, priority queue, Human Review Queue, CSV/JSON ticket exports
  │    └─ Formula-safe raw CSV export & atomic aggregate reports (`src/services/report_store.py` -> `output/reports/`)
```

## Main Modules

- `api/app.py`: FastAPI routes (`/health`, `/ready`, `/absa/predict*`), request and CSV validation, concurrency semaphore, and sanitized error responses.
- `src/absa_model.py`: Thread-safe lazy loader for the three IndoBERT checkpoints, vectorized NumPy sliding-window QA span scoring, and per-aspect partial-failure isolation (`sentiment_unresolved`).
- `src/business_actions.py`: Maps aspects to owner teams and operational playbooks, assigns ticket priority (`High`/`Medium`/`Low`), splits multi-aspect complaints across teams, routes unresolved and low-confidence mentions to Human Review, calculates business impact metrics, and formats CSV/JSON ticket exports.
- `src/preprocessing.py`: Review text cleaning (`clean_review_text`) and minimum alphabetic validation (`validate_review_content`).
- `src/review_csv.py`: Pure-Python CSV parser shared between the API and Streamlit client (requires `review` + `review_id`/`id_review`, case-insensitive, auto-detects semicolon, comma, tab, and pipe delimiters).
- `src/span_utils.py`: Clause splitting and deterministic keyword fallback (`heuristic_evidence`) when the QA extractor is absent or fails.
- `src/services/api_client.py`: Cached health probe, HTTP Session client, multipart CSV upload to `/absa/predict/csv`, chunked `/absa/predict/bulk` analysis with a progress callback, and optional fixture mode (`ABSA_USE_FIXTURE`).
- `src/services/analytics.py`: Unfolds `(review, aspect)` mentions, validates probabilities, computes mention-basis percentages, and sanitizes CSV cells against formula injection.
- `src/services/report_store.py`: Atomically persists aggregate batch reports (`summary.json`, `sentiment_summary.csv`, `aspect_summary.csv`) without storing raw review text.
- `config/settings.py`: Pure-Python shared configuration (paths, API endpoints, input limits, aspect names, stopwords).
