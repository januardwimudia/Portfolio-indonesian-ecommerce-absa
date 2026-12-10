# Aspect Detection, Sentiment, and Evidence Behavior

This project uses a three-stage learned IndoBERT pipeline rather than keyword dictionaries or single-label review classification:

- **Learned aspect detection:** `models/aspect_detection/indobert/` predicts the five e-commerce aspects (`Pengiriman`, `Produk / Barang`, `Penjual / Toko`, `Packaging`, `Kesesuaian Produk`) using calibrated per-label thresholds (`thresholds.json`). Reviews with zero detected aspects produce zero aspect rows without an `Uncategorized` bucket.
- **Independent per-aspect sentiment (3-class):** `models/aspect_sentiment/indobert/` scores each detected `(review, aspect)` pair independently (`Negative`, `Neutral`, `Positive`), allowing mixed sentiments within a single review.
- **Span extraction and deterministic fallback:** `models/aspect_extraction/indobert/` locates the supporting review clause. Only when the extraction checkpoint is absent or fails does `src/span_utils.py::heuristic_evidence` run a lightweight keyword-and-clause fallback (always tagged `method="heuristic_sentence"` or `"heuristic_full_review"`).
- **Clean configuration boundaries:** Keyword-based rule dictionaries are not used by the dashboard or API, keeping prediction behavior consistent across environments.
