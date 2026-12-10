# MODELS.md: Peta Arsitektur, Alur Data & Indeks Proyek

Proyek **Indonesian E-Commerce ABSA** mendeteksi lima aspek ulasan (`Pengiriman`, `Produk / Barang`, `Penjual / Toko`, `Packaging`, `Kesesuaian Produk`), mengekstrak span pendukungnya, lalu mengklasifikasikan sentimen tiga kelas (`Negative`, `Neutral`, `Positive`) per aspek. Alurnya terbagi dua: **Laboratorium Notebooks** (EDA -> Modeling -> Benchmarking -> E2E Release Gate) dan **Produksi** (FastAPI Model Serving + Streamlit Dashboard dengan routing tiket di **Action & Triage**).

---

## 1. Entry Points

| Layer | Peran | Exact File Path | Cara Jalan / Trigger |
|---|---|---|---|
| **Lab: EDA & Prep** | Audit dataset v3, EDA, siapkan tabel siap latih | `notebooks/01_eda_and_data_preparation.ipynb` | Jupyter / Colab (urutan 1) |
| **Lab: Modeling** | Kontrak task, split v3, TF-IDF/IndoBERT/IndoBERTweet, Span QA, handoff | `notebooks/02_modeling_and_evaluation.ipynb` | Jupyter / Colab (urutan 2) |
| **Lab: Multitask (R&D)** | Eksperimen 1-encoder 3-head (`model.pt`, challenger) | `notebooks/training_1file.ipynb` | Jupyter / Colab (eksperimental) |
| **Lab: Benchmark** | Benchmark footprint, latency, throughput IndoBERT (+ multitask ref) | `notebooks/03_performance_benchmarking.ipynb` | Jupyter / Colab (urutan 3) |
| **Lab: E2E Release Gate** | Evaluasi `ABSAModel` produksi pada frozen test & gate rilis Go/No-Go | `notebooks/04_end_to_end_evaluation_and_release_gate.ipynb` | Jupyter / Colab (urutan 4) |
| **Data Helper CLI** | Bangun dataset span QA dari tabel prepared | `src/build_span_dataset.py` | `python src/build_span_dataset.py` |
| **Prod: REST API** | FastAPI server ABSA (`/health`, `/ready`, `/absa/predict*`) | `api/app.py` | `uvicorn api.app:app --host 0.0.0.0 --port 8000` |
| **Prod: Dashboard UI** | Antarmuka Streamlit (Dashboard: Analytics Overview & Action & Triage, Report History, About) | `app.py` | `streamlit run app.py --server.port=8501` |
| **Prod: Orchestration** | Multi-stage non-root container (`api` & `dashboard`) + mount model `:ro` + healthcheck `/ready` | `docker-compose.yml`, `Dockerfile`, `.dockerignore` | `docker compose up --build` |

---

## 2. Alur Masuk-Keluar Data (Input -> Processing -> Output / Storage)

### A. Alur Laboratorium (Offline Training & Pre-Release Gate)
```text
dataset/raw/PRDECT-ID Dataset.csv + dataset/absa_v3/data/aspect_{detection,sentiment}_{train,val,test}.csv
   ▼  [01_eda_and_data_preparation.ipynb]
output/prepared_data/{aspect_detection,aspect_sentiment,overall_sentiment}_prepared.csv
   ├─▶ [src/build_span_dataset.py] ─▶ output/prepared_data/span_extraction_{train,validation,test}[_trainable].csv
   ▼  [02_modeling_and_evaluation.ipynb]
models/aspect_{detection,sentiment,extraction}/indobert/ (+ pembanding indobertweet & tfidf)
   ├─▶ [03_performance_benchmarking.ipynb] ─▶ output/benchmarking/
   └─▶ [04_end_to_end_evaluation_and_release_gate.ipynb] ─▶ output/absa_pipeline/ (Pre-Deployment Gate)
```

### B. Alur Produksi (Online Inference, Analytics & Business Action)
```text
User Input (Streamlit `app.py`: Multiline Text / CSV <= 5 MiB, <= 3.000 baris, <= 600 char/review, atau 1-click Sample)
   ▼  [src/ui/views.py] ─▶ [src/services/api_client.py] (validasi `parse_review_csv`, HTTP Session, chunked bulk)
   ▼  POST `/absa/predict` | `/absa/predict/bulk` | `/absa/predict/csv` [api/app.py]
        ├─ Validasi teks bersih (`src/preprocessing.py`) & batas `MAX_REVIEWS` + Semaphore guard
        └─ Pipeline 3-tahap thread-safe (`src/absa_model.py::ABSAModel.run_pipeline_batch`):
             1. Aspect Detection   : `models/aspect_detection/indobert/` + `thresholds.json` (batch=32)
             2. Evidence Extraction: `models/aspect_extraction/indobert/` (QA, stride=64, NumPy) -> fallback `src/span_utils.py`
             3. Aspect Sentiment   : `models/aspect_sentiment/indobert/` (batch=64) -> 3 kelas Neg/Neu/Pos
   ▼  JSON `ABSABulkResponse`
   ▼  [src/services/analytics.py::build_analysis] ─▶ unfold per-(review, aspect), isolasi unresolved, sanitasi CSV
   ├─▶ Tab Analytics Overview (`src/ui/components.py`): KPI, chart statis Plotly, Top Words stacked 3-sentimen, WordCloud, raw CSV export
   ├─▶ Tab Action & Triage (`src/business_actions.py`): routing tiket ke 5 tim pemilik, Aspect Priority Matrix, Human Review Queue, export tiket CSV/JSON
   └─▶ Atomic Storage (`src/services/report_store.py`): `output/reports/<batch_id>/{summary.json,*.csv}`
```

---

## 3. Entitas Data & Skema Utama

| Entitas / Skema | Lokasi Definisi | Struktur / Field Kunci |
|---|---|---|
| **ABSA v3 Detection CSV** | `dataset/absa_v3/data/aspect_detection_*.csv` | `review_id, review, Pengiriman..Kesesuaian Produk (0/1), split, source, n_aspects, aspect_list` |
| **ABSA v3 Sentiment CSV** | `dataset/absa_v3/data/aspect_sentiment_*.csv` | Key `(review_id, aspect, clause)`: `review, aspect, clause, span_start, span_end, label, split, label_rule` |
| **Span Extraction CSV** | `src/build_span_dataset.py` (`SPAN_COLUMNS`) | `review_id, review, aspect, aspect_sentiment, evidence_text, answer_start, answer_end, span_status, split, review_group` |
| **API Request (`ABSAReview` / `ABSABulkRequest`)** | `api/app.py` (L70-72, L104-105) | `review: str (1..600)`, `review_id: str \| None`, bulk: `reviews: list[ABSAReview] (1..3000)` |
| **API Response (`ABSAResult` / `ABSABulkResponse`)** | `api/app.py` (L75-113) | `status (ok\|sentiment_unresolved), detected_aspects, det_probs, aspect_sentiment, aspect_evidence {text,start,end,method,score}, unresolved_aspects` |
| **CSV Upload Contract (`ParsedReviews`)** | `src/review_csv.py` | `reviews, review_ids, total_rows, skipped_rows, delimiter` (wajib header `review` + `review_id`/`id_review`, case-insensitive, separator `;` `,` tab `|` auto-detect, UTF-8-sig, `<=5MiB`, `<=3000` baris) |
| **Analytics Bundle** | `src/services/analytics.py` | `predictions_df` (9 kol), `unresolved_df` (6 kol), `reviews_df` (6 kol), `sentiment_summary`, `aspect_summary`, `bases` |
| **Business Actions Bundle** | `src/business_actions.py` | `action_tickets_df` (11 kol), `human_review_df` (8 kol), `aspect_priority_df` (10 kol), `team_workload_df` (5 kol), `impact_summary` |
| **Report Metadata (`summary.json`)** | `src/services/report_store.py` | `batch_id, created_at, source, total_reviews, total_aspect_mentions, unresolved_aspect_mentions, coverage_percentage, positive/neutral/negative_count` |

---

## 4. Layanan Inti, Konfigurasi & Artefak Model

| Komponen | Exact File Path | Tanggung Jawab Utama |
|---|---|---|
| **Konfigurasi Bersama** | `config/settings.py` | Pure-Python: path, URL endpoint, batas input, `ABSA_ASPECT_NAMES`, stopwords WordCloud |
| **FastAPI Service** | `api/app.py` | `/health`, `/ready`, `/absa/predict{,/bulk,/csv}`, `run_in_threadpool`, semaphore & error sanitasi |
| **ABSA Inference Engine** | `src/absa_model.py` | Lock-guarded lazy-load 3 IndoBERT, sliding-window QA + NumPy span scoring, partial-failure isolation |
| **Business Action & Triage** | `src/business_actions.py` | Pemetaan 5 tim pemilik aspek, prioritas `High`/`Medium`/`Low`, split tiket multi-aspek, Human Review Queue, metrik dampak bisnis, export CSV/JSON |
| **Text Cleaning & Validation** | `src/preprocessing.py` | Sanitasi HTML/Markdown/JSON/URL/kode (`clean_review_text`, `validate_review_content`) |
| **CSV Parser (Shared)** | `src/review_csv.py` | Parser CSV pure-Python konsisten di API (`/absa/predict/csv`) dan Dashboard (`parse_absa_csv`) |
| **Span Utils** | `src/span_utils.py` | `split_evidence_spans`, `find_span_offsets`, `split_sentences`, `heuristic_evidence` (fallback QA) |
| **API Client (Dashboard)** | `src/services/api_client.py` | Shared `requests.Session`, health probe, upload multipart `/absa/predict/csv`, dan mode chunked `/absa/predict/bulk` dengan progress bar |
| **Analytics & Sanitasi CSV** | `src/services/analytics.py` | Mention-basis DataFrame & summary 3-kelas, deduplikasi aspek, sanitasi formula injection (`=,+,-,@`) |
| **Report Persistence** | `src/services/report_store.py` | Penulisan atomik & pembacaan aman agregat `output/reports/<batch_id>/` tanpa teks review mentah |
| **UI Views & Components** | `src/ui/views.py`, `src/ui/components.py` | Cached health badge + refresh, lazy stopwords, chart statis Plotly, Top Words stacked 3-sentimen, WordCloud, tab Action & Triage |
| **Artefak Model Aktif** | `models/aspect_{detection,sentiment,extraction}/indobert/` | Bobot `.safetensors`, tokenizer, `thresholds.json` (detection), dimount `:ro` di Docker |
| **Test Suite** | `test/test_{absa_backend,analytics,api_csv,business_actions,dashboard_health_badge,dashboard_ux_flow,report_store,span_extraction}.py` | 96 unit, mocked FastAPI contract, dan Streamlit `AppTest` UX tests (`pytest test/ -v`) |
