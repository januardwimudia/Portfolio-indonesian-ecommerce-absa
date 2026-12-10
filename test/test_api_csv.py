"""Unit contract tests for the ABSA frontend API client and shared CSV parser.

These tests validate the ABSA CSV, bulk prediction, multiline, and health contracts
without requiring a live FastAPI backend.
"""

from unittest.mock import Mock

import pytest

from src.services import api_client


class _FakeUpload:
    def __init__(self, content: bytes, name: str = "reviews.csv"):
        self._content = content
        self.name = name

    def getvalue(self) -> bytes:
        return self._content


def test_health_reads_absa_ready_and_defaults_missing_to_false(monkeypatch):
    monkeypatch.setattr(api_client, "USE_FIXTURE", False)

    resp_ready = Mock()
    resp_ready.json.return_value = {"status": "healthy", "absa_ready": True}
    resp_ready.raise_for_status.return_value = None
    session_ready = Mock()
    session_ready.get.return_value = resp_ready
    monkeypatch.setattr(api_client, "_get_http_session", lambda: session_ready)

    payload, err = api_client.check_api_health()
    assert err is None
    assert payload["absa_ready"] is True

    resp_legacy = Mock()
    resp_legacy.json.return_value = {"status": "healthy", "model_loaded": True}
    resp_legacy.raise_for_status.return_value = None
    session_legacy = Mock()
    session_legacy.get.return_value = resp_legacy
    monkeypatch.setattr(api_client, "_get_http_session", lambda: session_legacy)

    payload_legacy, err_legacy = api_client.check_api_health()
    assert err_legacy is None
    assert payload_legacy["absa_ready"] is False


def test_valid_csv_uploads_multipart_to_absa_csv_endpoint(monkeypatch):
    monkeypatch.setattr(api_client, "USE_FIXTURE", False)
    captured = {}

    def fake_post(url, files=None, timeout=None):
        captured["url"] = url
        captured["files"] = files
        captured["timeout"] = timeout
        resp = Mock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "total_reviews": 2,
            "processed_reviews": 2,
            "skipped_reviews": 0,
            "predictions": [
                {
                    "review": "Produk bagus dan pengiriman cepat",
                    "review_id": "001",
                    "status": "ok",
                    "detected_aspects": ["Pengiriman"],
                    "det_probs": {"Pengiriman": 0.92},
                    "aspect_sentiment": {
                        "Pengiriman": {"sentiment": "Positive", "prob_positive": 0.85}
                    },
                    "unresolved_aspects": [],
                },
                {
                    "review": "Barang rusak saat diterima",
                    "review_id": "002",
                    "status": "ok",
                    "detected_aspects": ["Produk / Barang"],
                    "det_probs": {"Produk / Barang": 0.91},
                    "aspect_sentiment": {
                        "Produk / Barang": {"sentiment": "Negative", "prob_positive": 0.08}
                    },
                    "unresolved_aspects": [],
                },
            ],
        }
        return resp

    fake_session = Mock()
    fake_session.post.side_effect = fake_post
    monkeypatch.setattr(api_client, "_get_http_session", lambda: fake_session)

    content = (
        "review_id,review\n"
        '001,"Produk bagus dan pengiriman cepat"\n'
        '002,"Barang rusak saat diterima"\n'
    ).encode("utf-8")

    payload = api_client.absa_predict_csv(_FakeUpload(content))
    assert captured["url"].endswith("/absa/predict/csv")
    assert "file" in captured["files"]
    assert captured["files"]["file"][0] == "reviews.csv"
    assert isinstance(captured["timeout"], tuple)
    assert payload["processed_reviews"] == 2
    assert [p["review_id"] for p in payload["predictions"]] == ["001", "002"]


@pytest.mark.parametrize(
    "content",
    [
        b"review_id;review\n007;Produk bagus\n",
        b"review_id,Review\n007,Produk bagus\n",
        b"REVIEW_ID\tREVIEW\n007\tProduk bagus\n",
        b"Review ID|Review\n007|Produk bagus\n",
        b"id_review;review\n007;Produk bagus\n",
    ],
    ids=["semicolon", "comma", "tab", "pipe", "id-alias"],
)
def test_csv_headers_and_delimiters_are_normalized(content: bytes):
    reviews, review_ids = api_client.parse_absa_csv(_FakeUpload(content))
    assert reviews == ["Produk bagus"]
    assert review_ids == ["007"]


def test_csv_preserves_leading_zeros_and_na_strings():
    content = b"review_id,review\n007,NA\n"
    reviews, review_ids = api_client.parse_absa_csv(_FakeUpload(content))
    assert reviews == ["NA"]
    assert review_ids == ["007"]


def test_csv_with_extra_columns_is_accepted():
    content = b'review_id,review,rating,category\n7,"Produk bagus",5,elektronik\n'
    reviews, _ = api_client.parse_absa_csv(_FakeUpload(content))
    assert reviews == ["Produk bagus"]


def test_csv_without_review_id_column_is_rejected():
    with pytest.raises(ValueError, match="review_id"):
        api_client.parse_absa_csv(_FakeUpload(b"review,rating\nProduk bagus,5\n"))


@pytest.mark.parametrize(
    "content",
    [
        b'text\n"Produk bagus"\n',
        b'review_id,rating\n1,5\n',
    ],
    ids=["wrong-header", "missing-review-column"],
)
def test_csv_without_review_column_is_rejected(content: bytes):
    with pytest.raises(ValueError, match="review"):
        api_client.parse_absa_csv(_FakeUpload(content))


def test_oversized_cell_over_600_chars_is_skipped_not_file_error(monkeypatch):
    monkeypatch.setattr(api_client, "USE_FIXTURE", True)
    long_review = "a" * 601
    content = f'review_id;review\n1;Produk bagus\n2;{long_review}\n'.encode("utf-8")
    payload = api_client.absa_predict_csv(_FakeUpload(content))

    assert payload["total_reviews"] == 2
    assert payload["processed_reviews"] == 1
    assert payload["skipped_reviews"] == 1


def test_multiline_ignores_blank_lines_before_max_reviews(monkeypatch):
    monkeypatch.setattr(api_client, "USE_FIXTURE", True)
    text = "\n\n".join(["Produk bagus"] * 2000)  # 3999 lines, only 2000 non-empty reviews
    payload = api_client.absa_predict_multiline(text)
    assert payload["processed_reviews"] == 2000


def test_prepare_absa_rows_rejects_mismatched_review_ids():
    with pytest.raises(ValueError, match="tidak sama"):
        api_client._prepare_absa_rows(["a", "b"], review_ids=["1"])


def test_unquoted_comma_creating_multiple_fields_is_rejected():
    content = b"review_id,review\nR1,Produk bagus, kualitas baik\n"
    with pytest.raises(ValueError, match="kolom"):
        api_client.parse_absa_csv(_FakeUpload(content))


def test_malformed_csv_quoting_is_rejected():
    content = b'review_id,review\nR1,"A review with an unclosed quote\n'
    with pytest.raises(ValueError, match="Format CSV tidak valid"):
        api_client.parse_absa_csv(_FakeUpload(content))


def test_header_only_csv_is_rejected():
    with pytest.raises(ValueError, match="tidak berisi review"):
        api_client.parse_absa_csv(_FakeUpload(b"review_id,review\n"))


def test_empty_file_is_rejected():
    with pytest.raises(ValueError, match="kosong"):
        api_client.parse_absa_csv(_FakeUpload(b""))


def test_invalid_utf8_is_rejected():
    with pytest.raises(ValueError, match="UTF-8"):
        api_client.parse_absa_csv(_FakeUpload(b"review\n\xff\xfe"))


@pytest.mark.parametrize(
    "filename,content",
    [
        ("reviews.xlsx", b"review\nProduk bagus\n"),
        ("reviews.csv", b"PK\x03\x04fake-excel-content"),
        ("reviews.csv", b"\xd0\xcf\x11\xe0fake-excel-content"),
    ],
    ids=["non-csv-extension", "xlsx-zip-signature", "legacy-excel-signature"],
)
def test_excel_or_non_csv_upload_is_rejected(filename: str, content: bytes):
    with pytest.raises(ValueError):
        api_client.parse_absa_csv(_FakeUpload(content, filename))


def test_file_larger_than_5_mib_is_rejected():
    content = b"review\n" + (b"x" * (api_client.MAX_CSV_SIZE + 1))
    with pytest.raises(ValueError, match="5 MiB"):
        api_client.parse_absa_csv(_FakeUpload(content))


def test_more_than_3000_review_rows_is_rejected():
    rows = ["review_id;review"] + [
        f"{index};Produk bagus" for index in range(api_client.MAX_REVIEWS + 1)
    ]
    content = ("\n".join(rows) + "\n").encode("utf-8")
    with pytest.raises(ValueError, match="3000"):
        api_client.parse_absa_csv(_FakeUpload(content))


def test_chunked_csv_reports_real_progress_and_aggregates(monkeypatch):
    monkeypatch.setattr(api_client, "USE_FIXTURE", False)
    monkeypatch.setattr(api_client, "CSV_CHUNK_SIZE", 2)
    calls = []

    def fake_bulk(reviews, review_ids=None):
        calls.append((list(reviews), list(review_ids or [])))
        return {
            "total_reviews": len(reviews),
            "processed_reviews": len(reviews),
            "skipped_reviews": 0,
            "predictions": [
                {"review": review, "review_id": review_id, "status": "ok"}
                for review, review_id in zip(reviews, review_ids or [None] * len(reviews))
            ],
        }

    monkeypatch.setattr(api_client, "absa_predict_bulk", fake_bulk)

    content = "\ufeffreview_id;review\r\n" + "".join(
        f"R{i};Produk bagus {i}\r\n" for i in range(5)
    )
    progress = []

    payload = api_client.absa_predict_csv_chunked(
        _FakeUpload(content.encode("utf-8")),
        progress_callback=lambda done, total: progress.append((done, total)),
    )

    assert [len(reviews) for reviews, _ in calls] == [2, 2, 1]
    assert progress == [(2, 5), (4, 5), (5, 5)]
    assert payload["total_reviews"] == 5
    assert payload["processed_reviews"] == 5
    assert payload["skipped_reviews"] == 0
    assert [prediction["review_id"] for prediction in payload["predictions"]] == [
        "R0", "R1", "R2", "R3", "R4",
    ]


def test_chunk_rejected_as_all_invalid_is_counted_as_skipped(monkeypatch):
    monkeypatch.setattr(api_client, "USE_FIXTURE", False)

    def fake_bulk(reviews, review_ids=None):
        raise RuntimeError("API error 422: Tidak ada review valid.")

    monkeypatch.setattr(api_client, "absa_predict_bulk", fake_bulk)

    payload = api_client._predict_in_chunks(["12345", "???"], skipped_rows=0)
    assert payload["processed_reviews"] == 0
    assert payload["skipped_reviews"] == 2


def test_chunked_multiline_reports_progress(monkeypatch):
    monkeypatch.setattr(api_client, "USE_FIXTURE", True)
    monkeypatch.setattr(api_client, "CSV_CHUNK_SIZE", 2)

    progress = []
    payload = api_client.absa_predict_multiline_chunked(
        "Produk bagus\nBarang rusak\nPengiriman cepat\n",
        progress_callback=lambda done, total: progress.append((done, total)),
    )

    assert progress == [(2, 3), (3, 3)]
    assert payload["processed_reviews"] == 3
