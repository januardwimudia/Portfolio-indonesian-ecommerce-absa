"""Pure CSV parser for review uploads (no ML dependencies).

Contract:
  - the header must contain a review-text column named `review` and an ID column
    named `review_id` (alias `id_review`); both are matched case-insensitively,
    with spaces/hyphens normalized (e.g. `Review ID` == `review_id`); other
    columns are allowed and ignored;
  - the field separator is auto-detected from `;`, `,`, tab, or `|` so CSV files
    exported by Excel with a semicolon list separator are accepted;
  - duplicate headers resolve deterministically to the first matching column;
  - the ID column is echoed back as a string (leading zeros preserved) and must
    not be blank on a row that carries a valid review;
  - each trimmed review cell is at most MAX_REVIEW_CHARS characters (longer/blank -> skipped);
  - UTF-8(-sig), <= 5 MiB, <= 3000 rows (with early exit on overflow).
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass

try:
    from config.settings import (
        MAX_CSV_SIZE as MAX_FILE_SIZE,
        MAX_REVIEW_CHARS,
        MAX_REVIEWS,
    )
except ImportError:
    MAX_FILE_SIZE = 5 * 1024 * 1024
    MAX_REVIEWS = 3000
    MAX_REVIEW_CHARS = 600

# Candidate field separators, in preference order for ties.
_DELIMITERS = (",", ";", "\t", "|")

# Accepted names for the review-ID column (already normalized, see _normalize_header).
REVIEW_ID_HEADERS = ("review_id", "id_review", "reviewid", "idreview")


class CSVContractError(Exception):
    """An upload rejected by the CSV contract, with an HTTP status."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass
class ParsedReviews:
    reviews: list[str]
    review_ids: list[str | None]
    total_rows: int
    skipped_rows: int
    delimiter: str = ","

    @property
    def valid_count(self) -> int:
        return len(self.reviews)


def _decode(content: bytes) -> str:
    if not content:
        raise CSVContractError(400, "File CSV kosong.")
    if len(content) > MAX_FILE_SIZE:
        raise CSVContractError(413, "Ukuran file melebihi batas 5 MiB.")
    if content.startswith((b"PK\x03\x04", b"\xD0\xCF\x11\xE0")):
        raise CSVContractError(415, "File terdeteksi sebagai file Excel, bukan CSV teks.")
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CSVContractError(400, "File CSV harus menggunakan encoding UTF-8.") from exc
    if not decoded.strip():
        raise CSVContractError(400, "File CSV kosong.")
    return decoded


def _normalize_header(value: str) -> str:
    """Lowercase a header and collapse spaces/hyphens to underscores."""
    normalized = re.sub(r"[\s\-]+", "_", str(value).strip().lower())
    return normalized.strip("_")


def _is_review_header(normalized: str) -> bool:
    """Header that names the review text (excludes the ID column)."""
    return normalized == "review" or (
        "review" in normalized and normalized not in REVIEW_ID_HEADERS
    )


def _is_review_id_header(normalized: str) -> bool:
    return normalized in REVIEW_ID_HEADERS


def detect_delimiter(decoded: str) -> str:
    """Return the separator that best parses this CSV (`,` by default).

    Only the header line decides the separator: a malformed quoted review must
    still be reported as a CSV format error, not as a wrong delimiter. Excel on
    locales that use `;` as the list separator exports CSV with semicolons, so
    `review_id;review` must not be read as a single column.
    """
    sample = decoded[:65536]
    header_line = next(
        (line for line in sample.splitlines() if line.strip()),
        "",
    )
    best_delimiter = _DELIMITERS[0]
    best_score = -1

    for delimiter in _DELIMITERS:
        try:
            header = next(
                csv.reader([header_line], delimiter=delimiter, strict=True)
            )
        except (csv.Error, StopIteration):
            continue

        headers = [_normalize_header(cell) for cell in header]
        score = 0
        if any(_is_review_header(name) for name in headers):
            score += 4
        if any(_is_review_id_header(name) for name in headers):
            score += 2
        if len(header) > 1:
            score += 2

        # Consistency bonus is best-effort: data rows may contain quote errors that
        # the real parse (with the chosen delimiter) reports with a clearer message.
        try:
            rows = [
                row
                for row in csv.reader(io.StringIO(sample, newline=""), delimiter=delimiter)
                if row
            ]
            if len(rows) > 1 and all(len(row) == len(header) for row in rows[1:]):
                score += 1
        except csv.Error:
            pass

        if score > best_score:
            best_delimiter = delimiter
            best_score = score

    return best_delimiter


def _find_review_index(headers: list[str]) -> int:
    if "review" in headers:
        return headers.index("review")

    candidates = [
        index for index, name in enumerate(headers) if _is_review_header(name)
    ]
    if not candidates:
        raise CSVContractError(
            422,
            "CSV harus memiliki kolom 'review' (teks ulasan) dan 'review_id' (ID ulasan).",
        )
    return candidates[0]


def _find_review_id_index(headers: list[str]) -> int:
    for alias in REVIEW_ID_HEADERS:
        if alias in headers:
            return headers.index(alias)
    raise CSVContractError(
        422,
        "CSV harus memiliki kolom 'review_id' (atau 'id_review') berisi ID ulasan. "
        "Kedua nama kolom tidak peka huruf besar/kecil.",
    )


def parse_review_csv(content: bytes) -> ParsedReviews:
    """Parse an uploaded CSV according to the shared review contract."""
    decoded = _decode(content)
    delimiter = detect_delimiter(decoded)

    try:
        reader = csv.reader(
            io.StringIO(decoded, newline=""),
            delimiter=delimiter,
            strict=True,
        )
        raw_headers = next(reader, None)
        if not raw_headers:
            raise CSVContractError(422, "CSV harus memiliki header.")

        headers = [_normalize_header(header) for header in raw_headers]
        header_len = len(headers)

        review_idx = _find_review_index(headers)
        review_id_idx = _find_review_id_index(headers)

        reviews: list[str] = []
        review_ids: list[str | None] = []
        skipped = 0
        total = 0

        for row in reader:
            if not row:
                continue
            # Reject column-count mismatches (e.g., unquoted commas) to avoid silent truncation.
            if len(row) != header_len:
                raise CSVContractError(
                    422,
                    "Setiap baris CSV harus memiliki jumlah kolom yang sesuai "
                    "(bungkus teks mengandung koma/titik koma dengan tanda kutip).",
                )
            total += 1
            if total > MAX_REVIEWS:
                raise CSVContractError(
                    413,
                    f"Maksimal {MAX_REVIEWS} review per file CSV.",
                )

            raw = row[review_idx] or ""
            cleaned = raw.strip()
            if not cleaned or len(cleaned) > MAX_REVIEW_CHARS:
                skipped += 1
                continue

            rid_raw = row[review_id_idx] if review_id_idx < len(row) else None
            rid_clean = rid_raw.strip() if isinstance(rid_raw, str) else ""
            if not rid_clean:
                raise CSVContractError(
                    422,
                    f"Kolom review_id pada baris data ke-{total} tidak boleh kosong.",
                )

            reviews.append(cleaned)
            review_ids.append(rid_clean)

        if not reviews:
            raise CSVContractError(
                422,
                "File CSV tidak berisi review yang valid.",
            )
    except csv.Error as exc:
        raise CSVContractError(400, "Format CSV tidak valid.") from exc

    return ParsedReviews(
        reviews=reviews,
        review_ids=review_ids,
        total_rows=total,
        skipped_rows=skipped,
        delimiter=delimiter,
    )
