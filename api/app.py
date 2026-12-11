import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config.settings import (  # noqa: E402
    MAX_CSV_SIZE as MAX_FILE_SIZE,
    MAX_REVIEW_CHARS,
    MAX_REVIEWS,
)
from src.absa_model import (  # noqa: E402
    ABSAModel,
    DETECTION_BATCH_SIZE,
    EXTRACTION_BATCH_SIZE,
    SENTIMENT_BATCH_SIZE,
)
from src.preprocessing import validate_review_content  # noqa: E402
from src.review_csv import CSVContractError, parse_review_csv  # noqa: E402

_LOGGER = logging.getLogger(__name__)

# Cap concurrent heavy transformer batches to avoid CPU/RAM exhaustion.
try:
    _MAX_CONCURRENT = max(1, int(os.getenv("ABSA_MAX_CONCURRENT_REQUESTS", "2")))
except ValueError:
    _MAX_CONCURRENT = 2
_INFERENCE_SEMAPHORE = threading.BoundedSemaphore(_MAX_CONCURRENT)
try:
    _SEMAPHORE_TIMEOUT = max(0.5, float(os.getenv("ABSA_QUEUE_TIMEOUT_SECONDS", "10")))
except ValueError:
    _SEMAPHORE_TIMEOUT = 10.0

app = FastAPI(
    title="Indonesian E-Commerce ABSA API",
    version="2.0.0",
    description=(
        "Aspect-based sentiment analysis for Indonesian e-commerce reviews: "
        "multi-label detection across 5 aspects, evidence span extraction, and "
        "Negative/Neutral/Positive sentiment per aspect. "
        "CSV uploads (`/absa/predict/csv`) require `review` and `review_id` "
        "(alias `id_review`) columns with case-insensitive headers. "
        "Delimiters `;`, `,`, tab, and `|` are detected automatically."
    ),
)

_cors_raw = os.getenv("CORS_ALLOWED_ORIGINS", "").strip()
if _cors_raw:
    _origins = [origin.strip() for origin in _cors_raw.split(",") if origin.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

# Constructed cheaply; model weights load lazily and thread-safely on first request.
absa_model = ABSAModel(PROJECT_DIR)


# ---- ABSA contract (3-stage: detection -> span extraction -> sentiment) ---- #

class ABSAReview(BaseModel):
    review: str = Field(..., min_length=1, max_length=MAX_REVIEW_CHARS)
    review_id: str | None = None


class ABSAAspectScore(BaseModel):
    sentiment: str
    prob_positive: float = 0.0
    prob_neutral: float = 0.0
    prob_negative: float = 0.0
    confidence: float = 0.0


class ABSAEvidenceSpan(BaseModel):
    text: str
    start: int
    end: int
    method: str
    score: float | None = None


class ABSAResult(BaseModel):
    review: str
    review_id: str | None = None
    status: str = "ok"
    detected_aspects: list[str] = Field(default_factory=list)
    det_probs: dict[str, float] = Field(default_factory=dict)
    aspect_sentiment: dict[str, ABSAAspectScore] = Field(default_factory=dict)
    aspect_evidence: dict[str, ABSAEvidenceSpan | None] = Field(default_factory=dict)
    unresolved_aspects: list[str] = Field(default_factory=list)


class ABSABulkRequest(BaseModel):
    reviews: list[ABSAReview] = Field(..., min_length=1, max_length=MAX_REVIEWS)


class ABSABulkResponse(BaseModel):
    total_reviews: int
    processed_reviews: int
    skipped_reviews: int
    predictions: list[ABSAResult]


def _absa_http_error(exc: Exception) -> HTTPException:
    """Log full details server-side and return a sanitized, actionable HTTP error."""
    _LOGGER.exception("ABSA inference failed: %s", exc)
    if isinstance(exc, FileNotFoundError):
        return HTTPException(
            status_code=503,
            detail="Artefak model ABSA belum tersedia di server.",
        )
    if isinstance(exc, (OSError, MemoryError)) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    ):
        return HTTPException(
            status_code=503,
            detail=(
                "Server kehabisan memori saat menjalankan model ABSA. "
                "Coba kurangi ukuran batch atau ulangi beberapa saat lagi."
            ),
        )
    return HTTPException(
        status_code=500,
        detail="Terjadi kesalahan internal saat menjalankan inferensi ABSA.",
    )


def _run_batch_guarded(cleaned_reviews: list[str]) -> list[dict[str, Any]]:
    acquired = _INFERENCE_SEMAPHORE.acquire(timeout=_SEMAPHORE_TIMEOUT)
    if not acquired:
        raise HTTPException(
            status_code=503,
            detail="Server sedang sibuk memproses batch lain. Silakan ulangi beberapa saat lagi.",
            headers={"Retry-After": "5"},
        )
    try:
        return absa_model.run_pipeline_batch(cleaned_reviews)
    finally:
        _INFERENCE_SEMAPHORE.release()


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "absa_ready": bool(absa_model.artifacts_ready()),
        "extraction_ready": bool(absa_model.extraction_ready),
        "extraction_degraded": absa_model.extraction_error is not None,
        "detection_batch_size": DETECTION_BATCH_SIZE,
        "sentiment_batch_size": SENTIMENT_BATCH_SIZE,
        "extraction_batch_size": EXTRACTION_BATCH_SIZE,
    }


@app.get("/ready")
async def ready() -> JSONResponse:
    is_ready = bool(absa_model.artifacts_ready())
    return JSONResponse(
        status_code=200 if is_ready else 503,
        content={
            "status": "ready" if is_ready else "not_ready",
            "absa_ready": is_ready,
            "extraction_ready": bool(absa_model.extraction_ready),
        },
    )


@app.post("/absa/predict", response_model=ABSAResult)
def predict_absa(request: ABSAReview) -> ABSAResult:
    is_valid, cleaned = validate_review_content(request.review)
    if not is_valid:
        raise HTTPException(
            status_code=422,
            detail="Review kosong atau tidak mengandung teks yang cukup untuk dianalisis.",
        )
    try:
        result = _run_batch_guarded([cleaned])[0]
    except (FileNotFoundError, OSError, ValueError, RuntimeError, MemoryError) as exc:
        raise _absa_http_error(exc) from exc
    return ABSAResult(review_id=request.review_id, **result)


@app.post("/absa/predict/bulk", response_model=ABSABulkResponse)
def predict_absa_bulk(request: ABSABulkRequest) -> ABSABulkResponse:
    valid_texts: list[str] = []
    valid_ids: list[str | None] = []
    skipped = 0
    for item in request.reviews:
        is_valid, cleaned = validate_review_content(item.review)
        if is_valid:
            valid_texts.append(cleaned)
            valid_ids.append(item.review_id)
        else:
            skipped += 1

    if not valid_texts:
        raise HTTPException(
            status_code=422,
            detail="Tidak ada review valid yang dapat dianalisis.",
        )

    try:
        results = _run_batch_guarded(valid_texts)
    except (FileNotFoundError, OSError, ValueError, RuntimeError, MemoryError) as exc:
        raise _absa_http_error(exc) from exc

    predictions = [
        ABSAResult(review_id=review_id, **result)
        for review_id, result in zip(valid_ids, results)
    ]
    return ABSABulkResponse(
        total_reviews=len(request.reviews),
        processed_reviews=len(predictions),
        skipped_reviews=skipped,
        predictions=predictions,
    )


@app.post("/absa/predict/csv", response_model=ABSABulkResponse)
async def predict_absa_csv(file: UploadFile = File(...)) -> ABSABulkResponse:
    filename = (file.filename or "").strip()
    if not filename or not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=415,
            detail="File harus berekstensi .csv.",
        )

    raw = await file.read(MAX_FILE_SIZE + 1)
    try:
        parsed = parse_review_csv(raw)
    except CSVContractError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    valid_texts: list[str] = []
    valid_ids: list[str | None] = []
    content_skipped = 0
    for review_text, review_id in zip(parsed.reviews, parsed.review_ids):
        is_valid, cleaned = validate_review_content(review_text)
        if is_valid:
            valid_texts.append(cleaned)
            valid_ids.append(review_id)
        else:
            content_skipped += 1

    if not valid_texts:
        raise HTTPException(
            status_code=422,
            detail="Tidak ada review valid yang dapat dianalisis di dalam file CSV.",
        )

    try:
        results = await run_in_threadpool(_run_batch_guarded, valid_texts)
    except (FileNotFoundError, OSError, ValueError, RuntimeError, MemoryError) as exc:
        raise _absa_http_error(exc) from exc

    predictions = [
        ABSAResult(review_id=review_id, **result)
        for review_id, result in zip(valid_ids, results)
    ]
    return ABSABulkResponse(
        total_reviews=parsed.total_rows,
        processed_reviews=len(predictions),
        skipped_reviews=parsed.skipped_rows + content_skipped,
        predictions=predictions,
    )
