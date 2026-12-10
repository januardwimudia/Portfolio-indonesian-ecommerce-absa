"""Zero-trust local inference for the ABSA pipeline (aspect detection + span + sentiment).

Serving pipeline:
    detected = detect_aspects_batch(reviews)          # list of (aspects, probs)
    evidence = extract_evidence_batch(pairs)          # QA span model -> heuristic fallback
    scores   = sentiment_per_aspect_batch(pairs, ...) # 3-class Negative/Neutral/Positive
    result   = run_pipeline_batch(reviews)            # bundled answer

Operational guarantees:
  - models load lazily, once per process, guarded by threading.Lock (double-checked);
  - `local_files_only=True`: never hits the network at serving time;
  - no silent fallback for required models (detection & sentiment) or corrupt thresholds;
  - QA span extraction uses sliding windows (matching training stride=64) and vectorized
    NumPy span scoring, degrading gracefully to the deterministic sentence heuristic on error.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from src.span_utils import heuristic_evidence

ASPECT_COLUMNS = [
    "Pengiriman",
    "Produk / Barang",
    "Penjual / Toko",
    "Packaging",
    "Kesesuaian Produk",
]
DETECTION_NUM_LABELS = len(ASPECT_COLUMNS)
# Fallback order; the loaded checkpoint's id2label is authoritative.
SENTIMENT_LABEL_NAMES = ["Negative", "Neutral", "Positive"]
DETECTION_THRESHOLD = 0.5  # fallback; per-label thresholds preferred
MAX_LENGTH = 128
MAX_POSITION_EMBEDDINGS = 512  # BERT positional-embedding ceiling
EXTRACTION_STRIDE = 64
MAX_SPAN_TOKENS = 64

# Batch sizes are counted in units, not reviews:
#   detection  -> reviews per forward
#   sentiment  -> (review, aspect) pairs per forward
#   extraction -> (review, aspect) pairs per QA forward (heaviest input)
# Chosen for a CPU box with ~1.3 GB of weights resident (batch x tokens <= 8192).
DETECTION_BATCH_SIZE = 32
SENTIMENT_BATCH_SIZE = 64
EXTRACTION_BATCH_SIZE = 16

_LOGGER = logging.getLogger(__name__)


def _read_manifest_max_length(artifact_dir: Path, default: int = MAX_LENGTH) -> int:
    manifest_path = artifact_dir / "experiment_manifest.json"
    if not manifest_path.is_file():
        return default
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        cfg = data.get("experiment_config") if isinstance(data, dict) else None
        if isinstance(cfg, dict) and cfg.get("max_length"):
            return min(MAX_POSITION_EMBEDDINGS, max(32, int(cfg["max_length"])))
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        _LOGGER.warning("Could not read max_length from %s: %s", manifest_path, exc)
    return default


def _best_context_span_numpy(
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    sequence_ids: list[int | None],
    max_span_tokens: int = MAX_SPAN_TOKENS,
) -> tuple[float, int, int] | None:
    """Vectorized best (score, start_idx, end_idx) over context tokens (seq_id == 1)."""
    context_mask = np.fromiter(
        (sid == 1 for sid in sequence_ids), dtype=bool, count=len(sequence_ids)
    )
    if not context_mask.any():
        return None
    seq_len = len(sequence_ids)
    indices = np.arange(seq_len)
    valid = (
        context_mask[:, None]
        & context_mask[None, :]
        & (indices[None, :] >= indices[:, None])
        & ((indices[None, :] - indices[:, None]) < max_span_tokens)
    )
    if not valid.any():
        return None
    scores = start_logits[:, None] + end_logits[None, :]
    scores = np.where(valid, scores, -np.inf)
    flat_idx = int(np.argmax(scores))
    start_idx, end_idx = divmod(flat_idx, seq_len)
    best_score = float(scores[start_idx, end_idx])
    if not np.isfinite(best_score):
        return None
    return best_score, int(start_idx), int(end_idx)


def _strip_with_offsets(context: str, start: int, end: int) -> tuple[str, int, int]:
    """Strip whitespace from context[start:end] while adjusting character offsets."""
    raw_slice = context[start:end]
    stripped = raw_slice.strip()
    if not stripped:
        return "", start, start
    lead = len(raw_slice) - len(raw_slice.lstrip())
    adj_start = start + lead
    adj_end = adj_start + len(stripped)
    return stripped, adj_start, adj_end


class ABSAModel:
    """Loads the validation-selected ABSA models and serves single/batched reviews."""

    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root)
        self.detection_dir = (
            self.project_root / "models" / "aspect_detection" / "indobert"
        )
        self.sentiment_dir = (
            self.project_root / "models" / "aspect_sentiment" / "indobert"
        )
        # Optional span-extraction artifact; falls back to sentence heuristic if absent.
        self.extraction_dir = (
            self.project_root / "models" / "aspect_extraction" / "indobert"
        )
        self._load_lock = threading.Lock()
        self._extraction_lock = threading.Lock()

        self._tokenizer = None
        self._detection_tokenizer = None
        self._detection_model = None
        self._sentiment_model = None
        self._extraction_model = None
        self._extraction_tokenizer = None

        self.detection_max_length = _read_manifest_max_length(
            self.detection_dir, MAX_LENGTH
        )
        env_sentiment_len = os.getenv("ABSA_MAX_LENGTH_SENTIMENT", "").strip()
        if env_sentiment_len.isdigit() and int(env_sentiment_len) >= 32:
            requested_len = int(env_sentiment_len)
            self.sentiment_max_length = min(MAX_POSITION_EMBEDDINGS, requested_len)
            if requested_len > MAX_POSITION_EMBEDDINGS:
                _LOGGER.warning(
                    "ABSA_MAX_LENGTH_SENTIMENT=%d exceeds %d; clamped.",
                    requested_len,
                    MAX_POSITION_EMBEDDINGS,
                )
        else:
            self.sentiment_max_length = _read_manifest_max_length(
                self.sentiment_dir, MAX_LENGTH
            )
        self.extraction_max_length = _read_manifest_max_length(
            self.extraction_dir, MAX_LENGTH
        )

        # Filled from the checkpoint's id2label after load; fallback keeps
        # the object inspectable before weights are loaded.
        self.sentiment_labels = list(SENTIMENT_LABEL_NAMES)
        self.aspect_labels: list[str] = list(ASPECT_COLUMNS)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.extraction_error: str | None = None

        # Per-label thresholds shipped with the detector; log warning on corrupt file.
        self.detection_thresholds: dict[int, float] = {}
        threshold_path = self.detection_dir / "thresholds.json"
        if threshold_path.is_file():
            try:
                raw = json.loads(threshold_path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("thresholds.json must be a JSON object")
                parsed_thresholds: dict[int, float] = {}
                for key, value in raw.items():
                    val = float(value)
                    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                        raise ValueError(f"threshold {key}={value!r} must be within [0, 1]")
                    parsed_thresholds[int(key)] = val
                self.detection_thresholds = parsed_thresholds
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                _LOGGER.warning(
                    "Failed to parse detection thresholds at %s (falling back to %.2f): %s",
                    threshold_path,
                    DETECTION_THRESHOLD,
                    exc,
                )
                self.detection_thresholds = {}

    @property
    def extraction_ready(self) -> bool:
        """True when span-extraction weight files exist (no loading)."""
        return (self.extraction_dir / "model" / "model.safetensors").is_file()

    def _load_extraction(self) -> None:
        if self._extraction_model is not None and self._extraction_tokenizer is not None:
            return
        with self._extraction_lock:
            if self._extraction_model is not None and self._extraction_tokenizer is not None:
                return
            directory = self.extraction_dir
            if not (directory / "model" / "model.safetensors").is_file():
                raise FileNotFoundError(f"Extraction weights missing: {directory}")
            tok = AutoTokenizer.from_pretrained(
                str(directory / "tokenizer"), local_files_only=True
            )
            model = AutoModelForQuestionAnswering.from_pretrained(
                str(directory / "model"),
                local_files_only=True,
                use_safetensors=True,
                low_cpu_mem_usage=True,
            )
            model.to(self._device).eval()
            self._extraction_tokenizer = tok
            self._extraction_model = model

    @property
    def loaded(self) -> bool:
        """Detection + sentiment are required; extraction is optional."""
        return (
            self._detection_model is not None
            and self._sentiment_model is not None
            and self._detection_tokenizer is not None
            and self._tokenizer is not None
        )

    def artifacts_ready(self) -> bool:
        """True when both checkpoints' weights files exist (no loading)."""
        return all(
            (directory / "model" / "model.safetensors").is_file()
            for directory in (self.detection_dir, self.sentiment_dir)
        )

    def _load(self) -> None:
        if self.loaded:
            return
        with self._load_lock:
            if self.loaded:
                return
            for directory in (self.detection_dir, self.sentiment_dir):
                if not (directory / "model" / "model.safetensors").is_file():
                    raise FileNotFoundError(f"Checkpoint weights missing: {directory}")

            sent_tok = AutoTokenizer.from_pretrained(
                str(self.sentiment_dir / "tokenizer"), local_files_only=True
            )
            det_tok = AutoTokenizer.from_pretrained(
                str(self.detection_dir / "tokenizer"), local_files_only=True
            )
            sent_model = AutoModelForSequenceClassification.from_pretrained(
                str(self.sentiment_dir / "model"),
                local_files_only=True,
                use_safetensors=True,
                low_cpu_mem_usage=True,
            )
            det_model = AutoModelForSequenceClassification.from_pretrained(
                str(self.detection_dir / "model"),
                local_files_only=True,
                use_safetensors=True,
                low_cpu_mem_usage=True,
            )
            sent_model.to(self._device).eval()
            det_model.to(self._device).eval()

            # Validate detection checkpoint label contract against ASPECT_COLUMNS.
            det_num_labels = int(getattr(det_model.config, "num_labels", 0))
            if det_num_labels != DETECTION_NUM_LABELS:
                raise ValueError(
                    f"Detection model expects {det_num_labels} labels, "
                    f"but pipeline contract requires {DETECTION_NUM_LABELS}."
                )
            det_id2label = getattr(det_model.config, "id2label", None) or {}
            if det_id2label:
                configured_aspects = [
                    det_id2label.get(i, det_id2label.get(str(i), ""))
                    for i in range(DETECTION_NUM_LABELS)
                ]
                if all(configured_aspects) and not all(
                    str(lbl).startswith("LABEL_") for lbl in configured_aspects
                ):
                    if set(configured_aspects) != set(ASPECT_COLUMNS):
                        raise ValueError(
                            f"Detection checkpoint id2label {configured_aspects} "
                            f"does not match expected aspects {ASPECT_COLUMNS}."
                        )
                    self.aspect_labels = [str(lbl) for lbl in configured_aspects]

            max_pos = int(getattr(sent_model.config, "max_position_embeddings", MAX_POSITION_EMBEDDINGS))
            self.sentiment_max_length = min(self.sentiment_max_length, max_pos)
            det_max_pos = int(getattr(det_model.config, "max_position_embeddings", MAX_POSITION_EMBEDDINGS))
            self.detection_max_length = min(self.detection_max_length, det_max_pos)

            # Authoritative sentiment label order from checkpoint config.
            label_map = sent_model.config.id2label
            sentiment_labels = [
                label_map.get(index, label_map.get(str(index), f"LABEL_{index}"))
                for index in range(int(sent_model.config.num_labels))
            ]

            # Publish initialized artifacts atomically after eval() + validation.
            self.sentiment_labels = sentiment_labels
            self._tokenizer = sent_tok
            self._detection_tokenizer = det_tok
            self._sentiment_model = sent_model
            self._detection_model = det_model

    # ---- inference -----------------------------------------------------
    def _encode(self, texts: list[str], detection: bool = False):
        tokenizer = self._detection_tokenizer if detection else self._tokenizer
        max_len = self.detection_max_length if detection else self.sentiment_max_length
        batch = tokenizer(
            list(texts),
            max_length=max_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        return {key: value.to(self._device) for key, value in batch.items()}

    def extract_evidence(self, review: str, aspect: str) -> dict[str, Any]:
        """Single-pair wrapper around `extract_evidence_batch`."""
        return self.extract_evidence_batch([(review, aspect)])[0]

    def _record_extraction_error(self, exc: Exception) -> None:
        message = f"{type(exc).__name__}: {exc}"
        if message != self.extraction_error:
            _LOGGER.warning(
                "Span extraction model failed, falling back to the sentence "
                "heuristic: %s",
                message,
            )
        self.extraction_error = message

    def extract_evidence_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[dict[str, Any]]:
        """Batched span extraction; one span per (review, aspect) pair.

        A failure degrades remaining pairs to the deterministic sentence heuristic
        instead of failing the request, and records the error for `/health`.
        """
        if not pairs:
            return []
        spans: list[dict[str, Any] | None] = []
        if self.extraction_ready:
            for start in range(0, len(pairs), EXTRACTION_BATCH_SIZE):
                chunk = pairs[start : start + EXTRACTION_BATCH_SIZE]
                try:
                    spans.extend(self._extract_evidence_model_batch(chunk))
                except (OSError, ValueError, RuntimeError, IndexError) as exc:
                    # Stop retrying: a repeated OOM would burn the whole request.
                    self._record_extraction_error(exc)
                    break
        if len(spans) < len(pairs):
            spans.extend([None] * (len(pairs) - len(spans)))
        return [
            span or heuristic_evidence(review, aspect)
            for span, (review, aspect) in zip(spans, pairs)
        ]

    def _extract_evidence_model_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[dict[str, Any] | None]:
        """QA span prediction with sliding windows and vectorized scoring."""
        self._load_extraction()
        questions = [f"Bagian review mana yang membahas aspek {a}?" for _, a in pairs]
        contexts = [review for review, _ in pairs]
        stride = min(EXTRACTION_STRIDE, max(16, self.extraction_max_length // 2))
        batch = self._extraction_tokenizer(
            questions,
            contexts,
            max_length=self.extraction_max_length,
            truncation="only_second",
            stride=stride,
            return_overflowing_tokens=True,
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = batch.pop("offset_mapping")
        sample_mapping = batch.pop("overflow_to_sample_mapping").tolist()
        num_windows = len(sample_mapping)
        sequence_ids_by_window = [batch.sequence_ids(w) for w in range(num_windows)]
        encoded = {key: value.to(self._device) for key, value in batch.items()}

        start_chunks: list[np.ndarray] = []
        end_chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for win_start in range(0, num_windows, EXTRACTION_BATCH_SIZE):
                sub_encoded = {
                    key: value[win_start : win_start + EXTRACTION_BATCH_SIZE]
                    for key, value in encoded.items()
                }
                outputs = self._extraction_model(**sub_encoded)
                start_chunks.append(outputs.start_logits.detach().cpu().numpy())
                end_chunks.append(outputs.end_logits.detach().cpu().numpy())
        start_logits = np.concatenate(start_chunks, axis=0)
        end_logits = np.concatenate(end_chunks, axis=0)

        # Select the highest-scoring non-empty span across all windows per pair.
        best_by_pair: list[tuple[float, dict[str, Any]] | None] = [None] * len(pairs)
        for win_idx in range(num_windows):
            pair_idx = int(sample_mapping[win_idx])
            best = _best_context_span_numpy(
                start_logits[win_idx],
                end_logits[win_idx],
                sequence_ids_by_window[win_idx],
            )
            if best is None:
                continue
            score, start_tok, end_tok = best
            row_offsets = offsets[win_idx].tolist()
            raw_start, raw_end = int(row_offsets[start_tok][0]), int(row_offsets[end_tok][1])
            text, adj_start, adj_end = _strip_with_offsets(
                contexts[pair_idx], raw_start, raw_end
            )
            if not text:
                continue
            prev = best_by_pair[pair_idx]
            if prev is None or score > prev[0]:
                best_by_pair[pair_idx] = (
                    score,
                    {
                        "text": text,
                        "start": adj_start,
                        "end": adj_end,
                        "method": "model_span",
                        "score": score,
                    },
                )

        return [entry[1] if entry is not None else None for entry in best_by_pair]

    def detect_aspects_batch(
        self, reviews: list[str]
    ) -> list[tuple[list[str], dict[str, float]]]:
        """Batched detection; returns (aspects, probs) per review, order kept."""
        if not reviews:
            return []
        self._load()
        prob_rows: list[np.ndarray] = []
        for start in range(0, len(reviews), DETECTION_BATCH_SIZE):
            chunk = reviews[start : start + DETECTION_BATCH_SIZE]
            encoded = self._encode(chunk, detection=True)
            with torch.inference_mode():
                logits = self._detection_model(**encoded).logits
                prob_rows.extend(torch.sigmoid(logits).detach().cpu().numpy())
        probs = np.asarray(prob_rows)
        threshold_vector = np.array(
            [
                self.detection_thresholds.get(index, DETECTION_THRESHOLD)
                for index in range(DETECTION_NUM_LABELS)
            ]
        )
        results = []
        for row in probs:
            confidence = {
                label: float(prob) for label, prob in zip(self.aspect_labels, row)
            }
            detected = [
                label
                for label, index in zip(self.aspect_labels, range(DETECTION_NUM_LABELS))
                if float(row[index]) >= threshold_vector[index]
            ]
            results.append((detected, confidence))
        return results

    def detect_aspects(self, review: str) -> tuple[list[str], dict[str, float]]:
        """Single-review convenience wrapper around detect_aspects_batch."""
        return self.detect_aspects_batch([review])[0]

    def sentiment_per_aspect_batch(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = SENTIMENT_BATCH_SIZE,
        evidence: dict[str, dict[str, Any]] | None = None,
        evidence_list: list[dict[str, Any] | None] | None = None,
    ) -> list[dict[str, Any]]:
        """Batched sentiment for (review, aspect) pairs, order preserved."""
        if evidence_list is not None and len(evidence_list) != len(pairs):
            raise ValueError(
                f"evidence_list length ({len(evidence_list)}) must match pairs length ({len(pairs)})."
            )
        results: list[dict[str, Any]] = []
        spans: list[str] = []
        for index, (review, aspect) in enumerate(pairs):
            span = None
            if evidence_list is not None:
                span = (evidence_list[index] or {}).get("text")
            if not span and evidence:
                span = (evidence.get(aspect) or {}).get("text")
            spans.append(span or review)

        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            chunk_spans = spans[start : start + batch_size]
            self._load()
            texts = [
                f"[ASPECT] {a} [EVIDENCE] {span} [REVIEW] {r}"
                for (r, a), span in zip(chunk, chunk_spans)
            ]
            encoded = self._encode(texts)
            with torch.inference_mode():
                logits = self._sentiment_model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
            for p in probs:
                best_index = int(p.argmax())
                label = str(self.sentiment_labels[best_index])
                probability_by_label = {
                    str(name).lower(): float(p[index])
                    for index, name in enumerate(self.sentiment_labels)
                }
                results.append(
                    {
                        "sentiment": label,
                        "confidence": float(p[best_index]),
                        "prob_positive": probability_by_label.get("positive", 0.0),
                        "prob_neutral": probability_by_label.get("neutral", 0.0),
                        "prob_negative": probability_by_label.get("negative", 0.0),
                    }
                )
        return results

    def sentiment_per_aspect(
        self,
        aspects: list[str],
        review: str,
        evidence: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Single-review wrapper; passes evidence spans through when provided."""
        if not aspects:
            return {}
        pairs = [(review, aspect) for aspect in aspects]
        scores = self.sentiment_per_aspect_batch(pairs, evidence=evidence)
        return dict(zip(aspects, scores, strict=True))

    def run_pipeline(self, review: str) -> dict[str, Any]:
        """Single-review pipeline; same contract as `run_pipeline_batch`."""
        return self.run_pipeline_batch([review])[0]

    def run_pipeline_batch(self, reviews: list[str]) -> list[dict[str, Any]]:
        """Detect -> extract evidence -> score sentiment, per aspect, batched.

        Status semantics (shared contract):
          ok                    every detected aspect was extracted and scored
          sentiment_unresolved  at least one detected aspect was NOT scored;
                                those aspects are listed in unresolved_aspects
                                and their span is `null`. Aspects that did
                                succeed stay in aspect_sentiment.
        """
        if not reviews:
            return []
        detected_all = self.detect_aspects_batch(reviews)  # fatal on error

        pairs: list[tuple[str, str]] = []
        for review, (aspects, _) in zip(reviews, detected_all):
            pairs.extend((review, aspect) for aspect in aspects)

        try:
            evidence = self.extract_evidence_batch(pairs)
        except (OSError, ValueError, RuntimeError):
            _LOGGER.exception("Span extraction batch failed; degrading spans to None.")
            evidence = [None] * len(pairs)

        try:
            scores = (
                self.sentiment_per_aspect_batch(pairs, evidence_list=evidence)
                if pairs
                else []
            )
        except (OSError, ValueError, RuntimeError):
            _LOGGER.exception("Sentiment scoring batch failed; marking aspects unresolved.")
            scores = [None] * len(pairs)

        results: list[dict[str, Any]] = []
        cursor = 0
        for review, (aspects, confidence) in zip(reviews, detected_all):
            aspect_sentiment: dict[str, dict[str, Any]] = {}
            aspect_evidence: dict[str, Any] = {}
            for aspect in aspects:
                if scores[cursor] is not None:
                    aspect_sentiment[aspect] = scores[cursor]
                    aspect_evidence[aspect] = evidence[cursor]
                else:
                    aspect_evidence[aspect] = None
                cursor += 1
            unresolved = [aspect for aspect in aspects if aspect not in aspect_sentiment]
            results.append(
                {
                    "review": review,
                    "detected_aspects": aspects,
                    "det_probs": confidence,
                    "aspect_sentiment": aspect_sentiment,
                    "aspect_evidence": aspect_evidence,
                    "status": "sentiment_unresolved" if unresolved else "ok",
                    "unresolved_aspects": unresolved,
                }
            )
        return results
