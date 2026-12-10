# Engineering Milestones and Architectural Decisions

## Project Architecture Progression

1. **Data Design (`dataset/absa_v3/`):** Clause-level ABSA dataset with a frozen `70/15/15` split by `review_id`, hard-negative zero-aspect rows, and three sentiment classes (`Negative`, `Neutral`, `Positive`).
2. **Modeling (`notebooks/02_modeling_and_evaluation.ipynb`):** Benchmarked TF-IDF, IndoBERT, and IndoBERTweet per task, selecting IndoBERT for both `aspect_detection` and `aspect_sentiment`, plus an IndoBERT QA `aspect_extraction` model. Added `training_1file.ipynb` as a single-encoder multitask R&D experiment.
3. **Serving, Business Action, & Hardening (`api/app.py`, `src/`, `Dockerfile`):**
   - Consolidated CSV parsing in `src/review_csv.py` (single contract across API and dashboard).
   - Hardened `ABSAModel` with thread-safe double-checked lazy loading, sliding-window QA span extraction (`stride=64`), vectorized NumPy span scoring, and per-aspect `sentiment_unresolved` isolation.
   - Added `src/business_actions.py` and the dashboard **Action & Triage** tab to route negative mentions to five owner teams and isolate uncertain predictions in a Human Review Queue.
   - Secured Streamlit CSV exports against formula injection and moved aggregate report persistence to atomic writes.

## Key Architectural Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Production model topology | 3 separate IndoBERT models (`aspect_detection`, `aspect_sentiment`, `aspect_extraction`) | Independent validation tuning & clear separation, with `absa_multitask` kept as an offline challenger. |
| Model deployment in Docker | Read-only volume mounts in `docker-compose.yml` | Keeps API image lean and avoids rebuilds on weight updates. |
| CSV contract | Shared pure-Python `src/review_csv.py` + `POST /absa/predict/csv` | Eliminates client/server schema drift and `pandas` type coercion bugs (`review_id` leading zeros, `"NA"`). |
| Privacy & reporting | Aggregate summaries only in `output/reports/` | Raw review text is processed transiently and not persisted in report history. |
