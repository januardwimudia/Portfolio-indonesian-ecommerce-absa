from pathlib import Path

import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

import src.services.api_client as api_client
import src.ui.components as components
import src.ui.views as views
from src.services.analytics import PREDICTION_COLUMNS

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _new_fixture_app(monkeypatch) -> AppTest:
    monkeypatch.setenv("ABSA_USE_FIXTURE", "1")
    monkeypatch.setattr(api_client, "USE_FIXTURE", True)
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def _click_and_wait_for_analysis(at: AppTest, button_key: str) -> None:
    at.button(key=button_key).click().run()
    assert not at.exception, at.exception


@pytest.fixture(scope="module")
def analyzed_sample_app():
    with pytest.MonkeyPatch.context() as mp:
        at = _new_fixture_app(mp)
        at.radio(key="dashboard_input_mode").set_value("Upload CSV").run()
        assert not at.exception, at.exception
        at.selectbox(key="sample_review_file").set_value("sample_review50.csv").run()
        assert not at.exception, at.exception
        _click_and_wait_for_analysis(at, "analyze_sample_review")
        yield at


def _download_labels(at: AppTest) -> list[str]:
    labels: list[str] = []
    for elem in at.get("download_button"):
        label = getattr(elem, "label", None)
        if not label and hasattr(elem, "proto"):
            label = getattr(elem.proto, "label", "")
        labels.append(str(label))
    return labels


def test_input_area_has_indonesian_placeholder_and_no_redundant_download_sample(monkeypatch):
    at = _new_fixture_app(monkeypatch)

    text_areas = at.text_area
    assert len(text_areas) >= 1
    placeholder = text_areas[0].placeholder
    assert "Produk" in placeholder
    assert "pengiriman" in placeholder
    assert "The product is good" not in placeholder

    at.radio(key="dashboard_input_mode").set_value("Upload CSV").run()
    assert not at.exception, at.exception

    download_labels = _download_labels(at)
    button_labels = [btn.label for btn in at.button]
    assert "Download Sample" not in download_labels
    assert "Download Sample" not in button_labels
    assert "Download CSV Template" in download_labels
    assert any(btn.key == "analyze_sample_review" for btn in at.button)


def test_action_triage_assumptions_live_in_collapsed_expander(analyzed_sample_app):
    at = analyzed_sample_app

    expanders = {exp.label: exp for exp in at.expander}
    assert "Assumptions & Thresholds" in expanders
    assumptions_exp = expanders["Assumptions & Thresholds"]
    assert assumptions_exp.proto.expanded is False
    assert len(assumptions_exp.slider) == 2

    assert at.slider(key="triage_manual_seconds").value == 45
    assert at.slider(key="triage_conf_threshold").value == 0.65

    metric_labels = {m.label for m in at.metric}
    assert "Action Tickets" in metric_labels
    assert "Est. Triage Time Saved" in metric_labels


def test_analytics_overview_removes_duplicate_unresolved_and_summary_exports_while_keeping_top_words(
    analyzed_sample_app,
):
    at = analyzed_sample_app

    subheaders = [sh.value for sh in at.subheader]
    assert "Sentiment Unresolved" not in subheaders
    assert "Word Cloud" in subheaders
    assert "Top Words" in subheaders

    info_texts = [info.value for info in at.info]
    assert any(
        "Action & Triage" in msg and "Human Review Queue" in msg
        for msg in info_texts
    )

    download_labels = _download_labels(at)
    assert "Export Prediction Results CSV" in download_labels
    assert "Export Tickets CSV" in download_labels
    assert "Export Tickets JSON" in download_labels
    assert "Export Human Review CSV" in download_labels
    assert "Export Unresolved Mentions CSV" not in download_labels
    assert "Export Sentiment Summary CSV" not in download_labels
    assert "Export Aspect Summary CSV" not in download_labels


def _sample_top_words_predictions_df() -> pd.DataFrame:
    rows = [
        ("pengiriman cepat banget", "R1", "Pengiriman", "cepat banget", "Positive", 0.95, 0.96, "Pengiriman", "ok"),
        ("respon cepat mantap", "R2", "Penjual / Toko", "respon cepat", "Positive", 0.92, 0.94, "Penjual / Toko", "ok"),
        ("lumayan cepat sih", "R3", "Pengiriman", "lumayan cepat", "Neutral", 0.78, 0.85, "Pengiriman", "ok"),
        ("tidak cepat sama sekali", "R4", "Pengiriman", "tidak cepat", "Negative", 0.88, 0.91, "Pengiriman", "ok"),
        ("pengiriman lambat parah", "R5", "Pengiriman", "lambat parah", "Negative", 0.91, 0.95, "Pengiriman", "ok"),
        ("admin lambat balas", "R6", "Penjual / Toko", "admin lambat", "Negative", 0.86, 0.90, "Penjual / Toko", "ok"),
    ]
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)


def test_build_top_words_sentiment_df_breaks_down_three_sentiments():
    from src.ui.components import build_top_words_sentiment_df

    df, ordered_words = build_top_words_sentiment_df(
        _sample_top_words_predictions_df(),
        top_n=10,
    )

    assert ordered_words[-1] == "cepat"

    cepat_rows = df[df["word"] == "cepat"].set_index("sentiment")
    assert set(cepat_rows.index) == {"Positive", "Neutral", "Negative"}
    assert int(cepat_rows.loc["Positive", "total"]) == 4
    assert int(cepat_rows.loc["Positive", "frequency"]) == 2
    assert float(cepat_rows.loc["Positive", "percentage"]) == 50.0
    assert int(cepat_rows.loc["Neutral", "frequency"]) == 1
    assert float(cepat_rows.loc["Neutral", "percentage"]) == 25.0
    assert int(cepat_rows.loc["Negative", "frequency"]) == 1
    assert float(cepat_rows.loc["Negative", "percentage"]) == 25.0

    lambat_rows = df[df["word"] == "lambat"].set_index("sentiment")
    assert list(lambat_rows.index) == ["Negative"]
    assert int(lambat_rows.loc["Negative", "frequency"]) == 2
    assert float(lambat_rows.loc["Negative", "percentage"]) == 100.0


def test_render_top_words_plots_stacked_sentiment_horizontal_bar(monkeypatch):
    captured = {}

    def _capture_plotly(fig, **kwargs):
        captured["fig"] = fig
        captured["config"] = kwargs.get("config")

    monkeypatch.setattr(components.st, "plotly_chart", _capture_plotly)

    components.render_top_words(_sample_top_words_predictions_df(), top_n=10)

    fig = captured["fig"]
    assert fig.layout.barmode == "stack"
    trace_colors = {trace.name: trace.marker.color for trace in fig.data}
    assert trace_colors == {
        "Positive": components.SENTIMENT_COLOR_MAP["Positive"],
        "Neutral": components.SENTIMENT_COLOR_MAP["Neutral"],
        "Negative": components.SENTIMENT_COLOR_MAP["Negative"],
    }
    assert all(trace.orientation == "h" for trace in fig.data)
    assert all(trace.textangle == 0 for trace in fig.data)
    assert all(trace.textposition == "inside" for trace in fig.data)
    assert fig.layout.xaxis.showticklabels is False
    assert fig.layout.dragmode is False
    assert fig.layout.xaxis.fixedrange is True
    assert fig.layout.yaxis.fixedrange is True
    assert captured["config"] == components.STATIC_PLOTLY_CONFIG


def test_all_bar_charts_are_static_like_donut(monkeypatch):
    captured_calls = []

    def _capture_plotly(fig, **kwargs):
        captured_calls.append((fig, kwargs.get("config")))

    monkeypatch.setattr(components.st, "plotly_chart", _capture_plotly)
    monkeypatch.setattr(components.st, "dataframe", lambda *args, **kwargs: None)

    sentiment_summary = pd.DataFrame({
        "sentiment": ["Positive", "Neutral", "Negative"],
        "count": [5, 2, 3],
        "percentage": [50.0, 20.0, 30.0],
    })
    aspect_summary = pd.DataFrame({
        "aspect": ["Pengiriman", "Packaging"],
        "Positive": [3, 2],
        "Neutral": [1, 1],
        "Negative": [2, 1],
        "total": [6, 4],
        "share_percentage": [60.0, 40.0],
    })
    aspect_priority_df = pd.DataFrame({
        "aspect": ["Pengiriman", "Packaging"],
        "owner_team": ["Logistics & Fulfillment", "Warehouse & Packaging Ops"],
        "negative_mentions": [2, 1],
        "negative_rate_pct": [33.3, 25.0],
        "share_of_all_negatives_pct": [66.7, 33.3],
        "high_priority_tickets": [1, 0],
        "priority_tier": ["P1 - Immediate", "P2 - High"],
        "recommended_action": ["Audit courier SLA", "Upgrade packaging"],
    })

    components.render_sentiment_chart(sentiment_summary)
    components.render_aspect_chart(aspect_summary)
    components.render_top_words(_sample_top_words_predictions_df(), top_n=10)
    components.render_aspect_priority_matrix(aspect_priority_df)

    assert len(captured_calls) == 4
    for fig, config in captured_calls:
        assert fig.layout.dragmode is False
        assert fig.layout.xaxis.fixedrange is True
        assert fig.layout.yaxis.fixedrange is True
        assert config == components.STATIC_PLOTLY_CONFIG

    captured_calls.clear()
    components.render_aspect_share_chart(aspect_summary)
    assert len(captured_calls) == 1
    assert captured_calls[0][1] == components.STATIC_PLOTLY_CONFIG


def test_all_buttons_and_exports_disabled_while_analyzing(monkeypatch):
    at = _new_fixture_app(monkeypatch)
    at.radio(key="dashboard_input_mode").set_value("Upload CSV").run()
    assert not at.exception, at.exception
    at.selectbox(key="sample_review_file").set_value("sample_review50.csv").run()
    assert not at.exception, at.exception
    _click_and_wait_for_analysis(at, "analyze_sample_review")
    assert at.session_state["is_analyzing"] is False
    assert at.session_state["analysis_result"] is not None

    # Simulate the rendered DOM state while an analysis is in progress.
    at.session_state["is_analyzing"] = True
    at.session_state["pending_analysis"] = None
    at.run()
    assert not at.exception, at.exception

    assert len(at.button) >= 4
    assert all(btn.disabled is True for btn in at.button)

    download_buttons = at.get("download_button")
    assert len(download_buttons) >= 5
    assert all(dl.proto.disabled is True for dl in download_buttons)

    assert at.radio(key="dashboard_input_mode").disabled is True
    assert at.selectbox(key="sample_review_file").disabled is True

    # Sidebar navigation must also be locked during analysis to prevent aborting the run.
    assert at.radio(key="Navigation").disabled is True


def test_health_connection_error_is_in_english(monkeypatch):
    class _FailingSession:
        def get(self, *args, **kwargs):
            raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(api_client, "USE_FIXTURE", False)
    monkeypatch.setattr(api_client, "_get_http_session", lambda: _FailingSession())

    payload, err = api_client.check_api_health()
    assert payload is None
    assert err == "Unable to connect to the ABSA API service."

    health_state = views._resolve_health_state(payload, err)
    assert health_state["label"] == "Server not Connected"
    assert health_state["inference_enabled"] is False


