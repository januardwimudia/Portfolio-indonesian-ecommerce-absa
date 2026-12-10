import copy
import json
import math
import os
import threading

import requests

from config.settings import (
    ABSA_CSV_ENDPOINT,
    ABSA_DETECTION_BATCH_SIZE,
    ABSA_FIXTURE_PATH,
    ABSA_PREDICT_BULK_ENDPOINT,
    ABSA_SENTIMENT_BATCH_SIZE,
    CSV_CHUNK_SIZE,
    HEALTH_ENDPOINT,
    HEALTH_TIMEOUT,
    MAX_CSV_SIZE,
    MAX_MULTILINE_SIZE,
    MAX_REVIEW_CHARS,
    MAX_REVIEWS,
    REQUEST_TIMEOUT,
)
from src.review_csv import CSVContractError, parse_review_csv

# Development flag: load local fixture instead of calling live ABSA backend.
# OFF by default: opt in explicitly with ABSA_USE_FIXTURE=1.
USE_FIXTURE = os.getenv("ABSA_USE_FIXTURE", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

_SESSION_LOCK = threading.Lock()
_HTTP_SESSION: requests.Session | None = None


def _get_http_session() -> requests.Session:
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        with _SESSION_LOCK:
            if _HTTP_SESSION is None:
                _HTTP_SESSION = requests.Session()
    return _HTTP_SESSION


def _extract_http_error_detail(exc: requests.HTTPError) -> str:
    """Extract a clean error detail from FastAPI JSON response without raw HTML dumps."""
    resp = exc.response
    if resp is None:
        return "Permintaan ke server gagal."
    try:
        body = resp.json()
        if isinstance(body, dict) and body.get("detail"):
            detail = body["detail"]
            if isinstance(detail, list):
                return "; ".join(str(item.get("msg", item)) if isinstance(item, dict) else str(item) for item in detail)[:300]
            return str(detail)[:300]
    except ValueError:
        pass
    return f"Server mengembalikan status HTTP {resp.status_code}."


def _fixture_case_to_prediction(case):
    """Convert a fixture spec entry (`cases[]`) into an ABSA prediction item."""
    case_id = case.get("id")
    review = case.get("review", "")
    expected = case.get("expected") or {}
    status = expected.get("status", "ok")

    if case_id == "single_positive":
        aspects = expected.get("aspect_sentiment_keys") or expected.get("detected_aspects_any") or ["Pengiriman"]
        return {
            "review": review,
            "review_id": case_id,
            "status": "ok",
            "detected_aspects": list(aspects),
            "det_probs": {a: 0.94 for a in aspects},
            "aspect_sentiment": {
                a: {
                    "sentiment": "Positive",
                    "prob_positive": 0.92,
                    "prob_neutral": 0.04,
                    "prob_negative": 0.04,
                    "confidence": 0.92,
                }
                for a in aspects
            },
            "unresolved_aspects": [],
        }

    if case_id == "multi_aspect_mixed":
        return {
            "review": review,
            "review_id": case_id,
            "status": "ok",
            "detected_aspects": ["Pengiriman", "Produk / Barang", "Penjual / Toko"],
            "det_probs": {
                "Pengiriman": 0.91,
                "Produk / Barang": 0.93,
                "Penjual / Toko": 0.88,
            },
            "aspect_sentiment": {
                "Pengiriman": {
                    "sentiment": "Positive",
                    "prob_positive": 0.89,
                    "prob_neutral": 0.06,
                    "prob_negative": 0.05,
                    "confidence": 0.89,
                },
                "Produk / Barang": {
                    "sentiment": "Negative",
                    "prob_positive": 0.09,
                    "prob_neutral": 0.08,
                    "prob_negative": 0.83,
                    "confidence": 0.83,
                },
                "Penjual / Toko": {
                    "sentiment": "Negative",
                    "prob_positive": 0.14,
                    "prob_neutral": 0.11,
                    "prob_negative": 0.75,
                    "confidence": 0.75,
                },
            },
            "unresolved_aspects": [],
        }

    if status == "sentiment_unresolved":
        return {
            "review": review,
            "review_id": case_id,
            "status": "sentiment_unresolved",
            "detected_aspects": ["Packaging", "Produk / Barang"],
            "det_probs": {"Packaging": 0.86, "Produk / Barang": 0.83},
            "aspect_sentiment": {},
            "unresolved_aspects": ["Packaging", "Produk / Barang"],
        }

    aspects = expected.get("detected_aspects", [])
    aspect_sentiment = expected.get("aspect_sentiment", {})
    return {
        "review": review,
        "review_id": case_id,
        "status": status,
        "detected_aspects": list(aspects),
        "det_probs": {a: 0.9 for a in aspects},
        "aspect_sentiment": aspect_sentiment,
        "unresolved_aspects": expected.get("unresolved_aspects", []),
    }


def _load_absa_fixture():
    """Load local ABSA fixture (supports both bulk response and cases spec)."""
    with ABSA_FIXTURE_PATH.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if isinstance(data, dict) and "predictions" in data:
        return data

    cases = data.get("cases", []) if isinstance(data, dict) else []
    predictions = [_fixture_case_to_prediction(case) for case in cases]
    return {
        "total_reviews": len(predictions),
        "processed_reviews": len(predictions),
        "skipped_reviews": 0,
        "predictions": predictions,
    }


def _build_fixture_bulk_response(
    valid_reviews: list[str],
    valid_ids: list[str | None],
    total_count: int,
    skipped_count: int,
) -> dict:
    fixture = _load_absa_fixture()
    fixture_predictions = fixture.get("predictions", [])
    predictions = []
    for index, (review, review_id) in enumerate(zip(valid_reviews, valid_ids)):
        template = copy.deepcopy(fixture_predictions[index % len(fixture_predictions)]) if fixture_predictions else {}
        template["review"] = review
        template["review_id"] = review_id
        template.setdefault("status", "ok")
        template.setdefault("detected_aspects", [])
        template.setdefault("det_probs", {})
        template.setdefault("aspect_sentiment", {})
        template.setdefault("aspect_evidence", {})
        template.setdefault("unresolved_aspects", [])
        predictions.append(template)
    return {
        "total_reviews": total_count,
        "processed_reviews": len(predictions),
        "skipped_reviews": skipped_count,
        "predictions": predictions,
    }


def _validate_bulk_payload(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise RuntimeError("API mengembalikan format JSON yang tidak sesuai (bukan objek).")
    predictions = payload.get("predictions")
    if not isinstance(predictions, list):
        raise RuntimeError("API mengembalikan format 'predictions' yang tidak valid.")
    return payload


# ============================================================
# API Health Check
# ============================================================

def check_api_health():
    """Check whether the FastAPI service is available and whether ABSA is ready."""
    if USE_FIXTURE:
        if not ABSA_FIXTURE_PATH.is_file():
            return None, "ABSA fixture file was not found."
        return {
            "status": "healthy",
            "model_loaded": True,
            "absa_ready": True,
            "fixture_mode": True,
            "detection_batch_size": ABSA_DETECTION_BATCH_SIZE,
            "sentiment_batch_size": ABSA_SENTIMENT_BATCH_SIZE,
        }, None

    try:
        response = _get_http_session().get(
            HEALTH_ENDPOINT,
            timeout=(HEALTH_TIMEOUT, HEALTH_TIMEOUT),
        )
        response.raise_for_status()

        payload = response.json()
        if not isinstance(payload, dict):
            return None, "API health response is not a valid JSON object."

        # Missing absa_ready must be treated as False per API contract.
        payload["absa_ready"] = bool(payload.get("absa_ready", False))
        return payload, None

    except requests.RequestException:
        return None, "Unable to connect to the ABSA API service."

    except ValueError as exc:
        return None, f"API health response is not valid JSON: {exc}"


# ============================================================
# Review Validation & Preparation
# ============================================================

def _prepare_absa_rows(reviews, review_ids=None):
    """Filter valid reviews <= MAX_REVIEW_CHARS; oversized/blank rows are skipped."""
    if len(reviews) > MAX_REVIEWS:
        raise ValueError(
            f"Maksimal {MAX_REVIEWS:,} review per batch."
        )
    if review_ids is not None and len(review_ids) != len(reviews):
        raise ValueError(
            f"Jumlah review_ids ({len(review_ids)}) tidak sama dengan jumlah reviews ({len(reviews)})."
        )

    ids = review_ids if review_ids is not None else [None] * len(reviews)
    valid_reviews = []
    valid_ids = []
    skipped = 0

    for raw_review, raw_id in zip(reviews, ids):
        if not isinstance(raw_review, str):
            skipped += 1
            continue
        cleaned = raw_review.strip()
        if not cleaned or len(cleaned) > MAX_REVIEW_CHARS:
            skipped += 1
            continue
        valid_reviews.append(cleaned)
        if raw_id is None or (isinstance(raw_id, float) and math.isnan(raw_id)):
            valid_ids.append(None)
        else:
            cleaned_id = str(raw_id).strip()
            valid_ids.append(cleaned_id if cleaned_id else None)

    if not valid_reviews:
        raise ValueError(
            f"Tidak ditemukan review valid (non-kosong dan maksimal {MAX_REVIEW_CHARS} karakter)."
        )

    return valid_reviews, valid_ids, skipped


# ============================================================
# ABSA Prediction Client
# ============================================================

def absa_predict_bulk(reviews, review_ids=None):
    """Send bulk reviews to POST /absa/predict/bulk, or return fixture in dev mode."""
    if not isinstance(reviews, (list, tuple)) or not reviews:
        raise ValueError("Masukkan minimal satu review.")

    total_count = len(reviews)
    valid_reviews, valid_ids, client_skipped = _prepare_absa_rows(reviews, review_ids)

    if USE_FIXTURE:
        return _build_fixture_bulk_response(
            valid_reviews, valid_ids, total_count, client_skipped
        )

    try:
        response = _get_http_session().post(
            ABSA_PREDICT_BULK_ENDPOINT,
            json={
                "reviews": [
                    {"review": review, "review_id": review_id}
                    for review, review_id in zip(valid_reviews, valid_ids)
                ]
            },
            timeout=(5, REQUEST_TIMEOUT),
        )
        response.raise_for_status()
    except requests.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else "unknown"
        detail = _extract_http_error_detail(exc)
        raise RuntimeError(f"API error {status_code}: {detail}") from exc
    except requests.RequestException as exc:
        raise RuntimeError("Gagal menghubungi layanan API ABSA.") from exc

    try:
        payload = _validate_bulk_payload(response.json())
    except ValueError as exc:
        raise RuntimeError("API tidak mengembalikan respons JSON yang valid.") from exc

    predictions = payload["predictions"]
    if review_ids is not None and len(predictions) == len(valid_ids):
        for pred, rid in zip(predictions, valid_ids):
            if isinstance(pred, dict) and pred.get("review_id") is None and rid is not None:
                pred["review_id"] = rid

    payload["total_reviews"] = total_count
    payload["processed_reviews"] = payload.get("processed_reviews", len(predictions))
    payload["skipped_reviews"] = (payload.get("skipped_reviews") or 0) + client_skipped
    return payload


def absa_predict_multiline(text):
    """Parse newline-separated reviews (ignoring blank lines before MAX_REVIEWS) and call bulk."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Masukkan minimal satu review.")

    encoded_text = text.encode("utf-8")
    if len(encoded_text) > MAX_MULTILINE_SIZE:
        raise ValueError(
            "Input multiline melebihi batas 5 MiB. Kurangi panjang teks "
            "atau bagi menjadi beberapa batch."
        )

    non_empty_lines = [line for line in text.splitlines() if line.strip()]
    if not non_empty_lines:
        raise ValueError("Masukkan minimal satu review.")
    return absa_predict_bulk(non_empty_lines)


def parse_absa_csv(uploaded_file):
    """Validate uploaded CSV using the shared backend contract (`src/review_csv.py`)."""
    filename = (getattr(uploaded_file, "name", "") or "").lower()
    if not filename.endswith(".csv"):
        raise ValueError("Format file harus CSV. File Excel tidak didukung.")

    file_bytes = uploaded_file.getvalue()
    if len(file_bytes) > MAX_CSV_SIZE:
        raise ValueError("Ukuran file CSV maksimal 5 MiB.")

    try:
        parsed = parse_review_csv(file_bytes)
    except CSVContractError as exc:
        raise ValueError(exc.detail) from exc

    return parsed.reviews, parsed.review_ids


def _predict_chunk(chunk_reviews, chunk_ids):
    """Predict one chunk, splitting it when the API rejects the batch as all-invalid.

    A 422 means every review in that chunk failed `validate_review_content`. Recursing
    down to single reviews lets those rows count as skipped instead of aborting the
    whole file and losing the progress bar.
    """
    try:
        return absa_predict_bulk(chunk_reviews, chunk_ids)
    except RuntimeError as exc:
        if "API error 422" not in str(exc) or not chunk_reviews:
            raise
        if len(chunk_reviews) == 1:
            return {"predictions": [], "skipped_reviews": 1}

        midpoint = len(chunk_reviews) // 2
        left_ids = chunk_ids[:midpoint] if chunk_ids is not None else None
        right_ids = chunk_ids[midpoint:] if chunk_ids is not None else None
        left = _predict_chunk(chunk_reviews[:midpoint], left_ids)
        right = _predict_chunk(chunk_reviews[midpoint:], right_ids)
        return {
            "predictions": (left.get("predictions") or []) + (right.get("predictions") or []),
            "skipped_reviews": int(left.get("skipped_reviews") or 0)
            + int(right.get("skipped_reviews") or 0),
        }


def _predict_in_chunks(
    reviews,
    review_ids=None,
    progress_callback=None,
    total_rows=None,
    skipped_rows=0,
):
    """Option B progress: POST one bulk chunk at a time and report real progress.

    `progress_callback(processed_rows, total_rows)` is called after each chunk, so the
    caller can drive an honest progress bar without a backend job/streaming API.
    """
    total = len(reviews)
    if not total:
        raise ValueError("Tidak ditemukan review valid (non-kosong dan maksimal "
                         f"{MAX_REVIEW_CHARS} karakter).")

    chunk_size = max(1, int(CSV_CHUNK_SIZE))
    predictions = []
    skipped = int(skipped_rows or 0)
    processed_rows = 0

    for start in range(0, total, chunk_size):
        chunk_reviews = list(reviews[start:start + chunk_size])
        chunk_ids = (
            list(review_ids[start:start + chunk_size])
            if review_ids is not None
            else None
        )

        payload = _predict_chunk(chunk_reviews, chunk_ids)
        predictions.extend(payload.get("predictions") or [])
        skipped += int(payload.get("skipped_reviews") or 0)
        processed_rows += len(chunk_reviews)

        if progress_callback is not None:
            progress_callback(processed_rows, total)

    return {
        "total_reviews": int(total_rows) if total_rows is not None else total,
        "processed_reviews": len(predictions),
        "skipped_reviews": skipped,
        "predictions": predictions,
    }


def absa_predict_csv_chunked(uploaded_file, progress_callback=None):
    """Parse a CSV client-side, then analyze it chunk-by-chunk for a real progress bar.

    Uses the same `/absa/predict/bulk` contract as the API, so the frozen CSV endpoint
    stays available for single-shot integrations while the dashboard gets progress.
    """
    filename = getattr(uploaded_file, "name", "reviews.csv") or "reviews.csv"
    if not filename.lower().endswith(".csv"):
        raise ValueError("Format file harus CSV. File Excel tidak didukung.")

    file_bytes = uploaded_file.getvalue()
    if len(file_bytes) > MAX_CSV_SIZE:
        raise ValueError("Ukuran file CSV maksimal 5 MiB.")

    try:
        parsed = parse_review_csv(file_bytes)
    except CSVContractError as exc:
        raise ValueError(exc.detail) from exc

    return _predict_in_chunks(
        parsed.reviews,
        parsed.review_ids,
        progress_callback=progress_callback,
        total_rows=parsed.total_rows,
        skipped_rows=parsed.skipped_rows,
    )


def absa_predict_multiline_chunked(text, progress_callback=None):
    """Analyze newline-separated reviews chunk-by-chunk (same progress contract)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Masukkan minimal satu review.")

    if len(text.encode("utf-8")) > MAX_MULTILINE_SIZE:
        raise ValueError(
            "Input multiline melebihi batas 5 MiB. Kurangi panjang teks "
            "atau bagi menjadi beberapa batch."
        )

    reviews = [line for line in text.splitlines() if line.strip()]
    if not reviews:
        raise ValueError("Masukkan minimal satu review.")

    return _predict_in_chunks(reviews, progress_callback=progress_callback)


def absa_predict_csv(uploaded_file):
    """Validate CSV with shared contract and upload multipart to POST /absa/predict/csv."""
    filename = getattr(uploaded_file, "name", "reviews.csv") or "reviews.csv"
    if not filename.lower().endswith(".csv"):
        raise ValueError("Format file harus CSV. File Excel tidak didukung.")

    file_bytes = uploaded_file.getvalue()
    try:
        parsed = parse_review_csv(file_bytes)
    except CSVContractError as exc:
        raise ValueError(exc.detail) from exc

    if USE_FIXTURE:
        return _build_fixture_bulk_response(
            parsed.reviews,
            parsed.review_ids,
            parsed.total_rows,
            parsed.skipped_rows,
        )

    try:
        response = _get_http_session().post(
            ABSA_CSV_ENDPOINT,
            files={"file": (filename, file_bytes, "text/csv")},
            timeout=(5, REQUEST_TIMEOUT),
        )
        response.raise_for_status()
    except requests.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else "unknown"
        detail = _extract_http_error_detail(exc)
        raise RuntimeError(f"API error {status_code}: {detail}") from exc
    except requests.RequestException as exc:
        raise RuntimeError("Gagal menghubungi layanan API ABSA.") from exc

    try:
        return _validate_bulk_payload(response.json())
    except ValueError as exc:
        raise RuntimeError("API tidak mengembalikan respons JSON yang valid.") from exc
