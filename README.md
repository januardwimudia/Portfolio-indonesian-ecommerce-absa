# Indonesian E-Commerce Aspect-Based Sentiment Analysis (ABSA)

This project takes Indonesian e-commerce product reviews, finds which of five operational aspects are being discussed (`Pengiriman`, `Produk / Barang`, `Penjual / Toko`, `Packaging`, `Kesesuaian Produk`), extracts the supporting span, and scores three-class sentiment (`Negative`, `Neutral`, `Positive`) per aspect using fine-tuned IndoBERT models. It runs behind a FastAPI service and a Streamlit dashboard built to route complaints directly to the team that owns them.

## From Insight to Business Impact (Before vs After)

Standard review-level sentiment gives every review a single score. When a customer wrote *"produk bagus tapi pengiriman lama sekali"*, one overall label hid the shipping complaint inside a mixed or positive score, and operations teams still had to read reviews manually to decide who should act.

This 3-stage ABSA pipeline feeds an action and triage layer (`src/business_actions.py` + the **Action & Triage** tab in the dashboard):

| Metric / Capability | Standard Review-Level Sentiment | Aspect-Level ABSA + Action & Triage |
|---|---|---|
| Granularity | 1 label per review | Per-aspect detection, evidence span, and 3-class sentiment |
| Mixed-sentiment handling | Collapses opposing clauses into one label | Surfacing **107** conflicting clause pairs on the held-out test split |
| Held-out evaluation (`792` reviews, `1,002` pairs) | Cannot route by aspect | **96.27%** detection recall, **91.08%** sentiment accuracy, **87.62%** end-to-end recovery |
| Negative complaint capture | No aspect-level safety gate | **4.15%** missed negative share (**95.85%** captured), with Reliability Gate **PASSED (3/3)** |
| Operational output | Charts and raw counts only | Auto-routed tickets across 5 owner teams (`High`/`Medium`/`Low`), split multi-aspect tickets, Human Review Queue, and CSV/JSON ticket exports |

In daily batch triage, negative aspect mentions meeting the confidence threshold are routed to their owning team (`Logistics & Fulfillment`, `Product QA & Sourcing`, `Customer Service & Seller Ops`, `Warehouse & Packaging Ops`, `Catalog & Merchandising`). Uncertain or `sentiment_unresolved` mentions go to a separate **Human Review Queue** instead of guessing, and calibrated A/B modeling estimates **`Rp 61,094,531/year`** (`Rp 5,091,211/month`, `0.71 FTE`) in direct triage cost savings at `10,000` monthly reviews while boosting negative complaint capture by **`+17.80 pp`**. See the [Executive Summary](docs/EXECUTIVE_SUMMARY.md) and [Business Impact & Notebook Workflow](notebooks/README.md) for full details.

![Layer 1 Annual IDR Cost Savings and Layer 2 Pareto Owner-Team Routing](output/figures/ab_testing/exp_a_business_impact_and_routing.png)

## Project Highlights

- **3-Stage ABSA Pipeline (`src/absa_model.py`):**
  1. **Aspect Detection:** multi-label IndoBERT across 5 e-commerce aspects with calibrated per-label thresholds (`thresholds.json`).
  2. **Evidence Span Extraction:** QA-style IndoBERT span extractor (`models/aspect_extraction/indobert/`) with sliding windows (`stride=64`), falling back to a deterministic sentence/clause heuristic (`src/span_utils.py`) when needed.
  3. **Per-Aspect Sentiment:** 3-class IndoBERT (`Negative`, `Neutral`, `Positive`) conditioned on `[ASPECT] ... [EVIDENCE] ... [REVIEW] ...`.
- **Action & Triage Layer (`src/business_actions.py`):** maps each aspect to an owner team and playbook, prioritizes complaints (`High` / `Medium` / `Low`), separates multi-aspect reviews into distinct team tickets, isolates unresolved or low-confidence mentions, and builds formula-safe CSV and JSON ticket payloads.
- **Production API (`api/app.py`):** FastAPI service exposing `/health`, `/ready`, `/absa/predict`, `/absa/predict/bulk`, and `/absa/predict/csv`, with thread-safe lazy model loading, request validation, and concurrency guards.
- **Dashboard (`app.py`, `src/ui/`):** Streamlit interface with multiline/CSV uploads, one-click sample analysis, mention-based KPIs, static Plotly charts (including sentiment-stacked Top Words and Aspect Priority Matrix), evidence-based word clouds, **Action & Triage** exports, and aggregate report history.
- **Deployment (`docker-compose.yml`):** CPU-oriented API and dashboard containers running as non-root users with read-only model volume mounts and healthchecks.

## Dashboard & API Preview

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/dashboard_action_triage_summary.png" alt="Action and Triage KPIs" width="100%" />
      <br /><strong>Action &amp; Triage Overview:</strong> Recovering hidden mixed-review complaints, tracking estimated triage hours saved, and surfacing the top-priority focus area.
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/dashboard_action_ticket_queue.jpg" alt="Action Ticket Queue" width="100%" />
      <br /><strong>Action Ticket Queue:</strong> Auto-routed complaints filtered by owner team and priority tier, splitting multi-aspect reviews into CSV and JSON exports.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/dashboard_aspect_priority_matrix.png" alt="Aspect Priority Matrix" width="100%" />
      <br /><strong>Aspect Priority Matrix:</strong> Static priority ranking by negative mention volume, negative rate, and recommended operational action.
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/dashboard_sentiment_per_aspect.png" alt="Sentiment Within Each Aspect" width="100%" />
      <br /><strong>Sentiment Within Each Aspect:</strong> Stacked breakdown across all five Indonesian e-commerce aspects instead of collapsing into one score.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/dashboard_prediction_spans.jpg" alt="Prediction Results and Evidence Spans" width="100%" />
      <br /><strong>Evidence-Grounded Predictions:</strong> Per-aspect rows showing exact extracted evidence spans, confidence scores, and detection probabilities.
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/api_swagger_mixed_predict.png" alt="FastAPI Swagger Mixed Review Response" width="100%" />
      <br /><strong>Production API (<code>/absa/predict/bulk</code>):</strong> Live Swagger execution decomposing a mixed review into <code>Pengiriman</code> (Negative) and <code>Produk / Barang</code>.
    </td>
  </tr>
</table>

## Repository Structure

```text
.
├── api/                         # FastAPI service (/health, /ready, /absa/predict*)
├── config/settings.py           # Pure-Python paths, limits, endpoints, stopwords
├── dataset/absa_v3/             # Active clause-level ABSA v3 dataset + DATA_CARD
├── docs/                        # Architecture, evaluation, benchmark, and history docs
├── models/                      # Model artifacts (selected indobert/ + comparison models)
├── notebooks/                   # Lab workflow: 01 EDA -> 02 Modeling -> 03 Benchmark -> 04 Release Gate -> 05 A/B Testing
├── output/                      # Prepared data, evaluation metrics, benchmark outputs, reports/
├── sample review/               # Bundled sample datasets for 1-click demo and testing
├── src/
│   ├── absa_model.py            # Thread-safe 3-stage ABSA inference engine
│   ├── ab_testing.py            # Power/MDE, SRM, calibrated A/B simulation, McNemar/bootstrap, IDR savings
│   ├── business_actions.py      # Owner-team routing, ticket priority, impact KPIs, CSV/JSON ticket exports
│   ├── preprocessing.py         # Text sanitization & content validation
│   ├── review_csv.py            # Shared pure-Python CSV contract parser
│   ├── span_utils.py            # Span offset & deterministic heuristic helpers
│   ├── build_span_dataset.py    # Span QA training dataset builder from clauses
│   ├── services/                # api_client, analytics, report_store
│   └── ui/                      # Streamlit views and static Plotly/WordCloud components
├── test/                        # 111 unit, mocked FastAPI contract, and AppTest UX flow tests
├── Dockerfile                   # Multi-stage build (targets: api, dashboard)
├── .dockerignore                # Shared Docker build context exclusions
├── docker-compose.yml           # Orchestrated API + dashboard stack
└── app.py                       # Streamlit entry point
```

## Model Selection Summary

Evaluated on `dataset/absa_v3/` (`70% / 15% / 15%` frozen split by `review_id`) in `notebooks/02_modeling_and_evaluation.ipynb`. Model selection uses **validation `macro_f1`**, and held-out test metrics are used only for final reporting:

| Task | Model | Validation Macro-F1 | Test Macro-F1 | Test Accuracy / Subset Acc |
|---|---|---:|---:|---:|
| Aspect Detection | TF-IDF + Logistic Regression | 0.8277 | 0.8373 | 0.6629 (subset) |
| Aspect Detection | **IndoBERT (Selected)** | **0.9212** | **0.9342** | **0.8611** (subset) |
| Aspect Detection | IndoBERTweet | 0.9172 | 0.9282 | 0.8346 (subset) |
| Aspect Sentiment | TF-IDF + Logistic Regression | 0.8095 | 0.8259 | 0.8336 (acc) |
| Aspect Sentiment | **IndoBERT (Selected)** | **0.9801** | **0.9841** | **0.9852** (acc) |
| Aspect Sentiment | IndoBERTweet | 0.9600 | 0.9649 | 0.9672 (acc) |

> Read `dataset/absa_v3/DATA_CARD.md` for silver-label provenance and caveats before citing headline scores.

## Input Contract

- **CSV (`/absa/predict/csv` & Dashboard):** UTF-8 / UTF-8-SIG CSV (`<= 5 MiB`, `<= 3,000` rows) requiring `review` and `review_id` (alias `id_review`), with case-insensitive header matching that normalizes spaces/hyphens (such as `Review ID`). Separators `;`, `,`, tab, and `|` are detected automatically, so Excel semicolon exports upload cleanly. `review_id` stays a string (leading zeros preserved) and cannot be blank. Rows over `600` chars or failing content validation are skipped, while Excel binaries and unquoted ragged rows are rejected.
- **JSON / Multiline (`/absa/predict`, `/absa/predict/bulk`):** `1..600` characters per review, up to `3,000` reviews per bulk request.

## Run with Docker Compose

Prerequisite: `models/aspect_{detection,sentiment,extraction}/indobert/` must exist locally (~1.5 GB of weights). The API container mounts them read-only rather than baking weights into the image. The dashboard image carries no model weights and talks to the API over the compose network.

| Service | Image | Port | Build target | Docker file |
|---|---|---|---|---|
| `api` | `absa-api:1.0.0` | 8000 | `api` | `Dockerfile` (with `.dockerignore`) |
| `dashboard` | `absa-dashboard:1.0.0` | 8500 | `dashboard` | `Dockerfile` (with `.dockerignore`) |

```powershell
Copy-Item .env.example .env    # optional, since compose already sets sane defaults
docker compose build           # or: docker compose build api / docker compose build dashboard
docker compose up -d
docker compose ps              # both services: healthy
```

- Dashboard: <http://localhost:8500>
- API health / readiness: <http://localhost:8000/health>, <http://localhost:8000/ready>
- Interactive API docs: <http://localhost:8000/docs>

Operational notes:

- `dashboard` waits for the API healthcheck (`/ready`), so first startup takes roughly 2 minutes while IndoBERT weights load.
- Report history persists in the `absa-reports` volume (`/app/output/reports` inside the container), and `docker compose down -v` removes it.
- Both containers run as non-root `appuser`. Setting `ABSA_USE_FIXTURE=1` in `.env` starts the dashboard in offline demo mode without an API or model weights.
- The API uses the CPU PyTorch wheel, so allocate at least ~6 GB RAM to Docker Desktop when loading all three IndoBERT models.

## Run Locally (Without Docker)

Terminal 1 (FastAPI):
```powershell
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Terminal 2 (Streamlit):
```powershell
$env:API_BASE_URL = "http://localhost:8000"
streamlit run app.py
```

For UI testing with canned fixture responses (`test/fixtures/absa_response.json`), set `$env:ABSA_USE_FIXTURE = "1"`.

## Tests

```powershell
python -m pytest test/ -v
```

All 111 tests run without loading Transformer weights (API endpoints use FastAPI `TestClient` with mocked `run_pipeline_batch`, and dashboard UX flows use Streamlit `AppTest` in fixture mode).

## Documentation Index

- [Executive Summary](docs/EXECUTIVE_SUMMARY.md)
- [Architecture Details](docs/ARCHITECTURE.md)
- [Evaluation & Model Selection](docs/EVALUATION.md)
- [Aspect Modeling Transition Notes](docs/ASPECT_RULES_UPDATE.md)
- [Performance Benchmarking](docs/PERFORMANCE_BENCHMARK.md)
- [Project History & Decisions](docs/PROJECT_HISTORY.md)
- [Notebook Workflow](notebooks/README.md)
