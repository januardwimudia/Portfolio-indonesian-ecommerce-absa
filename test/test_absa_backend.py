"""Fast static & mocked-API checks for the ABSA backend. No model weights loaded.

Run: python -m pytest test/test_absa_backend.py -v
"""
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api.app as api_module  # noqa: E402
from config.settings import MAX_REVIEWS  # noqa: E402
from src.absa_model import ABSAModel  # noqa: E402
from src.review_csv import CSVContractError, parse_review_csv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_absa_artifacts_ready():
    assert ABSAModel(ROOT).artifacts_ready() is True


def test_thresholds_loaded_from_manifest():
    model = ABSAModel(ROOT)
    expected = json.loads(
        (ROOT / "models" / "aspect_detection" / "indobert" / "thresholds.json").read_text(
            encoding="utf-8"
        )
    )
    assert model.detection_thresholds == {int(k): float(v) for k, v in expected.items()}


def test_csv_requires_id_and_allows_extra_column():
    parsed = parse_review_csv(b"review_id,customer_review,note\n007,Produk bagus,catatan\n")
    assert parsed.reviews == ["Produk bagus"]
    assert parsed.review_ids == ["007"]
    assert parsed.skipped_rows == 0


@pytest.mark.parametrize(
    "content",
    [
        b"review_id;review\n007;Mantap\n",  # semicolon (Excel)
        b"Review ID;REVIEW\n007;Mantap\n",  # case-insensitive + spaces
        b"ID_REVIEW,Review\n007,Mantap\n",  # id_review alias
    ],
    ids=["semicolon", "spaces-case", "id-alias"],
)
def test_csv_header_and_delimiter_variants_are_accepted(content: bytes):
    parsed = parse_review_csv(content)
    assert parsed.reviews == ["Mantap"]
    assert parsed.review_ids == ["007"]


def test_csv_rejects_missing_review_id_column():
    with pytest.raises(CSVContractError) as exc:
        parse_review_csv(b"review,note\nProduk bagus,catatan\n")
    assert exc.value.status_code == 422
    assert "review_id" in exc.value.detail


def test_csv_rejects_blank_review_id():
    with pytest.raises(CSVContractError) as exc:
        parse_review_csv(b"review_id;review\n;Produk bagus\n")
    assert exc.value.status_code == 422
    assert "review_id" in exc.value.detail


def test_csv_custom_header_containing_review_and_preserves_ids():
    parsed = parse_review_csv(b"review_id,customer_review,label\n007,NA,5\n")
    assert parsed.reviews == ["NA"]
    assert parsed.review_ids == ["007"]


def test_csv_skips_overlong_cell_without_failing_batch():
    long_text = "a" * 601
    parsed = parse_review_csv(f"review_id;review\n1;{long_text}\n2;Mantap\n".encode())
    assert parsed.reviews == ["Mantap"]
    assert parsed.review_ids == ["2"]
    assert parsed.skipped_rows == 1


def test_csv_rejects_non_review_header():
    with pytest.raises(CSVContractError) as exc:
        parse_review_csv(b"text\nMantap\n")
    assert exc.value.status_code == 422


def test_csv_rejects_nonsense_excel():
    with pytest.raises(CSVContractError) as exc:
        parse_review_csv(b"PK\x03\x04fake")
    assert exc.value.status_code == 415


def test_fixture_shape():
    data = json.loads((ROOT / "test" / "fixtures" / "absa_response.json").read_text(encoding="utf-8"))
    assert len(data["cases"]) == 4
    assert all("review" in case for case in data["cases"])


def _fake_pipeline_result(review: str) -> dict:
    return {
        "review": review,
        "detected_aspects": ["Pengiriman"],
        "det_probs": {"Pengiriman": 0.91},
        "aspect_sentiment": {
            "Pengiriman": {
                "sentiment": "Positive",
                "prob_positive": 0.9,
                "prob_neutral": 0.05,
                "prob_negative": 0.05,
                "confidence": 0.9,
            }
        },
        "aspect_evidence": {
            "Pengiriman": {
                "text": review,
                "start": 0,
                "end": len(review),
                "method": "heuristic_full_review",
                "score": 0,
            }
        },
        "status": "ok",
        "unresolved_aspects": [],
    }


def test_api_ready_reflects_artifacts_state(monkeypatch):
    client = TestClient(api_module.app)
    monkeypatch.setattr(api_module.absa_model, "artifacts_ready", lambda: True)
    assert client.get("/ready").status_code == 200

    monkeypatch.setattr(api_module.absa_model, "artifacts_ready", lambda: False)
    assert client.get("/ready").status_code == 503


def test_api_predict_sends_cleaned_text_to_model(monkeypatch):
    captured = {}

    def fake_batch(reviews):
        captured["reviews"] = list(reviews)
        return [_fake_pipeline_result(r) for r in reviews]

    monkeypatch.setattr(api_module.absa_model, "run_pipeline_batch", fake_batch)
    client = TestClient(api_module.app)

    resp = client.post("/absa/predict", json={"review": "<p>Pengiriman cepat</p> https://example.com"})
    assert resp.status_code == 200
    assert captured["reviews"] == ["Pengiriman cepat"]
    assert resp.json()["review"] == "Pengiriman cepat"


def test_api_bulk_enforces_max_reviews_and_rejects_all_invalid(monkeypatch):
    monkeypatch.setattr(api_module.absa_model, "run_pipeline_batch", lambda r: [_fake_pipeline_result(x) for x in r])
    client = TestClient(api_module.app)

    # Empty list -> 422
    assert client.post("/absa/predict/bulk", json={"reviews": []}).status_code == 422

    # All invalid content (numbers/emoji only) -> 422 instead of 200 empty list
    resp_invalid = client.post("/absa/predict/bulk", json={"reviews": [{"review": "12345"}, {"review": "???"}]})
    assert resp_invalid.status_code == 422

    # Over MAX_REVIEWS -> 422
    oversized = [{"review": "Mantap"}] * (MAX_REVIEWS + 1)
    assert client.post("/absa/predict/bulk", json={"reviews": oversized}).status_code == 422


def test_api_csv_validates_extension_and_review_content(monkeypatch):
    monkeypatch.setattr(api_module.absa_model, "run_pipeline_batch", lambda r: [_fake_pipeline_result(x) for x in r])
    client = TestClient(api_module.app)

    resp_bad_ext = client.post("/absa/predict/csv", files={"file": ("data.txt", b"review\nMantap\n", "text/plain")})
    assert resp_bad_ext.status_code == 415

    resp_invalid_rows = client.post(
        "/absa/predict/csv",
        files={"file": ("data.csv", b"review_id;review\n1;12345\n", "text/csv")},
    )
    assert resp_invalid_rows.status_code == 422

    resp_ok = client.post(
        "/absa/predict/csv",
        files={"file": ("data.csv", b"review_id,customer_review\n007,Pengiriman cepat\n008,12345\n", "text/csv")},
    )
    assert resp_ok.status_code == 200
    body = resp_ok.json()
    assert body["total_reviews"] == 2
    assert body["processed_reviews"] == 1
    assert body["skipped_reviews"] == 1
    assert body["predictions"][0]["review_id"] == "007"


def test_api_csv_accepts_semicolon_and_id_review_alias(monkeypatch):
    monkeypatch.setattr(api_module.absa_model, "run_pipeline_batch", lambda r: [_fake_pipeline_result(x) for x in r])
    client = TestClient(api_module.app)

    content = "\ufeffID_REVIEW;Review\nA-001;Pengiriman cepat\n".encode("utf-8")
    resp = client.post(
        "/absa/predict/csv",
        files={"file": ("data.csv", content, "text/csv")},
    )
    assert resp.status_code == 200
    assert resp.json()["predictions"][0]["review_id"] == "A-001"


def test_thresholds_non_dict_and_nan_do_not_crash(tmp_path):
    det_dir = tmp_path / "models" / "aspect_detection" / "indobert"
    det_dir.mkdir(parents=True)
    threshold_file = det_dir / "thresholds.json"

    # Non-dict JSON falls back cleanly without AttributeError
    threshold_file.write_text("[0.5, 0.6]", encoding="utf-8")
    model = ABSAModel(tmp_path)
    assert model.detection_thresholds == {}

    # Out-of-range or NaN entry fails validation cleanly and falls back to defaults
    threshold_file.write_text('{"0": 0.65, "1": NaN, "2": 1.5}', encoding="utf-8")
    model_nan = ABSAModel(tmp_path)
    assert model_nan.detection_thresholds == {}

    # Valid finite [0, 1] dict loads cleanly
    threshold_file.write_text('{"0": 0.65, "1": 0.45}', encoding="utf-8")
    model_ok = ABSAModel(tmp_path)
    assert model_ok.detection_thresholds == {0: 0.65, 1: 0.45}


def test_sentiment_max_length_env_is_clamped(monkeypatch):
    monkeypatch.setenv("ABSA_MAX_LENGTH_SENTIMENT", "2048")
    assert ABSAModel(ROOT).sentiment_max_length == 512

    monkeypatch.setenv("ABSA_MAX_LENGTH_SENTIMENT", "8")
    assert ABSAModel(ROOT).sentiment_max_length == 128

    monkeypatch.setenv("ABSA_MAX_LENGTH_SENTIMENT", "192")
    assert ABSAModel(ROOT).sentiment_max_length == 192


def test_api_csv_rejects_empty_filename(monkeypatch):
    monkeypatch.setattr(api_module.absa_model, "run_pipeline_batch", lambda r: [_fake_pipeline_result(x) for x in r])
    client = TestClient(api_module.app)

    resp = client.post("/absa/predict/csv", files={"file": ("", b"review\nMantap\n", "text/csv")})
    assert resp.status_code in (415, 422)

