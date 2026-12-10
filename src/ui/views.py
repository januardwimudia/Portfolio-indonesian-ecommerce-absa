import logging

import pandas as pd
import streamlit as st

from config.settings import HEALTH_CACHE_TTL, SAMPLE_REVIEW_DIR
from src.business_actions import (
    DEFAULT_LOW_CONFIDENCE_THRESHOLD,
    DEFAULT_MANUAL_SECONDS_PER_REVIEW,
    build_business_actions,
    export_tickets_csv,
    export_tickets_json,
)
from src.services.analytics import (
    build_analysis,
    sanitize_csv_dataframe,
)
from src.services.api_client import (
    absa_predict_csv_chunked,
    absa_predict_multiline_chunked,
    check_api_health,
)
from src.services.report_store import (
    load_historical_reports,
    save_aggregate_report,
)
from src.ui.components import (
    render_absa_kpis,
    render_aspect_chart,
    render_aspect_priority_matrix,
    render_aspect_share_chart,
    render_business_impact_kpis,
    render_sentiment_chart,
    render_top_words,
    render_wordcloud,
)

_LOGGER = logging.getLogger(__name__)

# Template uses `;` + BOM so Excel opens it in the correct columns and encoding.
CSV_TEMPLATE = (
    "\ufeffreview_id;review\r\n"
    "REV-001;Produk bagus dan sesuai deskripsi\r\n"
    "REV-002;Pengiriman lambat dan kemasan rusak\r\n"
)

_SAMPLE_SUFFIXES = {".csv", ".txt"}


class _UploadedBytes:
    """Small adapter so sample files can reuse the upload pipeline."""

    def __init__(self, content: bytes, name: str) -> None:
        self._content = content
        self.name = name

    def getvalue(self) -> bytes:
        return self._content


def _initialize_dashboard_state():
    defaults = {
        "analysis_result": None,
        "analysis_source": None,
        "analysis_input_filename": None,
        "analysis_error": None,
        "report_saved_for_current_result": False,
        "is_analyzing": False,
        "pending_analysis": None,
        "pending_analysis_payload": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _set_analysis_error(message: str):
    """Clear any stale result state whenever a new submission or validation fails."""
    st.session_state["analysis_result"] = None
    st.session_state["analysis_source"] = None
    st.session_state["analysis_input_filename"] = None
    st.session_state["report_saved_for_current_result"] = False
    st.session_state["analysis_error"] = message


@st.cache_data(ttl=HEALTH_CACHE_TTL, show_spinner=False)
def _cached_health_probe():
    return check_api_health()


def _format_status_badge(status):
    if str(status).strip().lower() == "sentiment_unresolved":
        return "⚠️ sentiment_unresolved"
    return "✅ ok"


def _resolve_health_state(health_payload, health_error):
    """Map the health probe to the one badge that is allowed to be lit.

    All three states render in the same single slot, so at most one is visible:
    - green  : API reachable and ABSA artifacts present  -> inference enabled
    - yellow : API reachable but ABSA artifacts missing -> inference disabled
    - red    : API unreachable                          -> inference disabled
    """
    if health_error:
        return {
            "label": "Server not Connected",
            "color": "red",
            "icon": "🔌",
            "inference_enabled": False,
            "disabled_reason": "the API is unreachable.",
            "help": (
                "The dashboard could not reach the API /health endpoint. "
                "Start the FastAPI service and make sure the health endpoint "
                "is accessible."
            ),
        }

    payload = health_payload if isinstance(health_payload, dict) else {}

    if bool(payload.get("absa_ready", False)):
        return {
            "label": "Server Connected · Models Ready",
            "color": "green",
            "icon": "✅",
            "inference_enabled": True,
            "disabled_reason": "",
            "help": (
                "The API is reachable and the ABSA detection/sentiment "
                "artifacts are present."
            ),
        }

    return {
        "label": "Server Connected · Models not Ready",
        "color": "yellow",
        "icon": "⚠️",
        "inference_enabled": False,
        "disabled_reason": "the ABSA models are not ready (absa_ready=false).",
        "help": (
            "The API is reachable but absa_ready=false. Inference stays "
            "disabled until the model artifacts are available."
        ),
    }


def _render_health_badge(health_state):
    st.badge(
        health_state["label"],
        icon=health_state["icon"],
        color=health_state["color"],
        help=health_state["help"],
    )


def _list_sample_files():
    """Return bundled sample files (CSV/TXT) available for download and direct analysis."""
    try:
        return sorted(
            (
                path
                for path in SAMPLE_REVIEW_DIR.iterdir()
                if path.is_file() and path.suffix.lower() in _SAMPLE_SUFFIXES
            ),
            key=lambda path: path.name.lower(),
        )
    except OSError:
        return []


def _render_sample_section(inference_enabled, disabled_reason):
    """Analyze a bundled sample dataset in one click without uploading a file."""
    sample_files = _list_sample_files()
    if not sample_files:
        return

    st.subheader("Sample Reviews")
    st.caption(
        "Analyze a bundled sample dataset in one click without uploading a file."
    )

    is_busy = st.session_state.get("is_analyzing", False)
    names = [path.name for path in sample_files]
    selected_name = st.selectbox(
        "Sample file",
        names,
        key="sample_review_file",
        disabled=is_busy,
    )
    selected_path = next(path for path in sample_files if path.name == selected_name)

    try:
        sample_bytes = selected_path.read_bytes()
    except OSError as exc:
        _LOGGER.exception("Could not read sample file %s: %s", selected_path, exc)
        st.error("Could not read the sample file from disk.")
        return

    is_csv = selected_path.suffix.lower() == ".csv"

    analyze_clicked = st.button(
        "Analyze This Sample",
        type="primary",
        disabled=not inference_enabled or is_busy,
        help=(
            "Analysis in progress..."
            if is_busy
            else (None if inference_enabled else f"Analyze is disabled: {disabled_reason}")
        ),
        key="analyze_sample_review",
    )

    if analyze_clicked and inference_enabled and not is_busy:
        st.session_state["is_analyzing"] = True
        st.session_state["pending_analysis"] = "sample"
        st.session_state["pending_analysis_payload"] = {
            "bytes": sample_bytes,
            "name": selected_path.name,
            "is_csv": is_csv,
        }
        st.rerun()


def _non_empty_span_series(predictions_df: pd.DataFrame) -> pd.Series:
    """Return evidence_text falling back to full review when missing or blank."""
    spans = predictions_df["evidence_text"]
    is_blank = spans.isna() | spans.astype(str).str.strip().eq("")
    return spans.where(~is_blank, predictions_df["review"])


def _unique_sentiment_spans(predictions_df: pd.DataFrame, sentiment: str) -> list[str]:
    """Unique (review, span) texts for one sentiment, avoiding duplicated full-review fallbacks."""
    if predictions_df.empty:
        return []
    mask = predictions_df["sentiment"] == sentiment
    frame = pd.DataFrame({
        "review": predictions_df.loc[mask, "review"],
        "span": _non_empty_span_series(predictions_df).loc[mask],
    }).drop_duplicates()
    return frame["span"].tolist()


def _render_action_triage_tab(predictions_df, unresolved_df, reviews_df, aspect_summary):
    """Render business action routing, priority matrix, and human-review queue."""
    is_busy = st.session_state.get("is_analyzing", False)
    st.subheader("Action & Triage")
    st.caption(
        "Turns per-aspect predictions into owner-routed complaint tickets, "
        "fix priorities, and a human-review queue for uncertain mentions."
    )

    with st.expander("Assumptions & Thresholds", expanded=False):
        assump_col1, assump_col2 = st.columns(2)
        with assump_col1:
            manual_seconds = st.slider(
                "Manual triage time (sec / review)",
                min_value=15,
                max_value=180,
                value=int(DEFAULT_MANUAL_SECONDS_PER_REVIEW),
                step=5,
                disabled=is_busy,
                key="triage_manual_seconds",
                help="Transparent assumption used to estimate triage time saved by automated routing.",
            )
        with assump_col2:
            conf_threshold = st.slider(
                "Human-review confidence threshold",
                min_value=0.50,
                max_value=0.90,
                value=float(DEFAULT_LOW_CONFIDENCE_THRESHOLD),
                step=0.05,
                disabled=is_busy,
                key="triage_conf_threshold",
                help="Mentions below this confidence score are routed to Human Review instead of auto-ticketing.",
            )

    actions = build_business_actions(
        predictions_df,
        unresolved_df,
        reviews_df,
        aspect_summary,
        low_confidence_threshold=conf_threshold,
        manual_seconds_per_review=float(manual_seconds),
    )

    render_business_impact_kpis(actions["impact_summary"])

    st.subheader("Action Ticket Queue")
    tickets_df = actions["action_tickets_df"]

    team_options = sorted(tickets_df["owner_team"].unique().tolist()) if not tickets_df.empty else []
    priority_options = ["High", "Medium", "Low"]

    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        selected_teams = st.multiselect(
            "Filter by Owner Team",
            options=team_options,
            default=team_options,
            disabled=is_busy,
            key="triage_filter_teams",
        )
    with filter_col2:
        selected_priorities = st.multiselect(
            "Filter by Priority",
            options=priority_options,
            default=priority_options,
            disabled=is_busy,
            key="triage_filter_priorities",
        )

    if tickets_df.empty:
        filtered_tickets_df = tickets_df
        st.info("No negative complaints met the auto-ticketing criteria in this batch.")
    else:
        mask = tickets_df["priority"].isin(selected_priorities)
        if team_options:
            mask = mask & tickets_df["owner_team"].isin(selected_teams)
        filtered_tickets_df = tickets_df.loc[mask].copy()

        st.caption(
            f"Showing {len(filtered_tickets_df):,} of {len(tickets_df):,} action ticket(s) "
            "sorted by priority and confidence."
        )
        ticket_display_df = filtered_tickets_df.loc[
            :,
            [
                "ticket_id",
                "review_id",
                "owner_team",
                "aspect",
                "priority",
                "priority_reason",
                "confidence",
                "is_split_ticket",
                "is_hidden_complaint",
                "evidence_text",
            ],
        ].rename(
            columns={
                "ticket_id": "Ticket ID",
                "review_id": "Review ID",
                "owner_team": "Owner Team",
                "aspect": "Aspect",
                "priority": "Priority",
                "priority_reason": "Priority Reason",
                "confidence": "Confidence",
                "is_split_ticket": "Split Ticket",
                "is_hidden_complaint": "Hidden Complaint",
                "evidence_text": "Evidence Span",
            }
        )
        st.dataframe(
            ticket_display_df,
            width="stretch",
            hide_index=True,
            height=340,
            column_config={
                "Confidence": st.column_config.NumberColumn(
                    "Confidence",
                    format="percent",
                    width="small",
                ),
                "Evidence Span": st.column_config.TextColumn(
                    "Evidence Span",
                    width="large",
                ),
            },
        )

    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.download_button(
            "Export Tickets CSV",
            data=export_tickets_csv(filtered_tickets_df),
            file_name="action_tickets.csv",
            mime="text/csv",
            disabled=filtered_tickets_df.empty or is_busy,
            key="export_action_tickets_csv",
        )
        st.download_button(
            "Export Tickets JSON",
            data=export_tickets_json(filtered_tickets_df, actions["impact_summary"]),
            file_name="action_tickets.json",
            mime="application/json",
            disabled=filtered_tickets_df.empty or is_busy,
            key="export_action_tickets_json",
        )

    st.subheader("Aspect Priority Matrix")
    render_aspect_priority_matrix(actions["aspect_priority_df"])

    st.subheader("Human Review Queue")
    st.caption(
        "Unresolved aspect mentions and low-confidence predictions requiring manual verification."
    )
    human_review_df = actions["human_review_df"]
    if human_review_df.empty:
        st.success(
            "All mentions met confidence and resolution thresholds, so no manual review is required."
        )
    else:
        human_display_df = human_review_df.rename(
            columns={
                "review_id": "Review ID",
                "aspect": "Aspect",
                "owner_team": "Owner Team",
                "sentiment": "Sentiment",
                "confidence": "Confidence",
                "queue_reason": "Queue Reason",
                "evidence_text": "Evidence Span",
                "review": "Review",
            }
        )
        st.dataframe(
            human_display_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Confidence": st.column_config.NumberColumn(
                    "Confidence",
                    format="percent",
                    width="small",
                ),
                "Evidence Span": st.column_config.TextColumn(
                    "Evidence Span",
                    width="large",
                ),
            },
        )
        st.download_button(
            "Export Human Review CSV",
            data="\ufeff" + sanitize_csv_dataframe(human_review_df).to_csv(
                index=False,
                sep=";",
            ),
            file_name="human_review_queue.csv",
            mime="text/csv",
            disabled=is_busy,
            key="export_human_review_csv",
        )


def render_dashboard():
    _initialize_dashboard_state()
    is_busy = st.session_state.get("is_analyzing", False)

    st.title("Indonesian E-Commerce Aspect-Based Sentiment Analysis")

    health_payload, health_error = _cached_health_probe()
    health_state = _resolve_health_state(health_payload, health_error)
    inference_enabled = health_state["inference_enabled"]

    badge_col, refresh_col = st.columns([6, 1])
    with badge_col:
        _render_health_badge(health_state)
    with refresh_col:
        if st.button("Refresh status", key="refresh_health_status", disabled=is_busy):
            _cached_health_probe.clear()
            st.rerun()

    if health_error:
        st.caption(f"Connection issue: {health_error}")

    if not inference_enabled:
        st.caption(f"Analyze is disabled: {health_state['disabled_reason']}")

    if bool((health_payload or {}).get("fixture_mode", False)):
        st.warning(
            "Fixture mode is ON (ABSA_USE_FIXTURE): the predictions below are "
            "canned samples, not model output. Unset that variable and rerun "
            "the Streamlit process to analyze real reviews."
        )

    input_mode = st.radio(
        "Input method",
        ["Multiline Reviews", "Upload CSV"],
        horizontal=True,
        disabled=is_busy,
        key="dashboard_input_mode",
    )

    if input_mode == "Multiline Reviews":
        with st.form("multiline_review_form"):
            review_text = st.text_area(
                "Enter reviews (one review per line)",
                height=220,
                disabled=is_busy,
                placeholder=(
                    "Produk bagus dan sesuai deskripsi, tapi pengiriman agak lama\n"
                    "Packing aman, penjual ramah, barang cepat sampai"
                ),
            )

            submitted = st.form_submit_button(
                "Analyze Reviews",
                type="primary",
                disabled=not inference_enabled or is_busy,
                help=(
                    "Analysis in progress..."
                    if is_busy
                    else (None if inference_enabled else f"Analyze is disabled: {health_state['disabled_reason']}")
                ),
            )

        if submitted and inference_enabled and not is_busy:
            st.session_state["is_analyzing"] = True
            st.session_state["pending_analysis"] = "multiline"
            st.session_state["pending_analysis_payload"] = {"text": review_text}
            st.rerun()

    else:
        _render_sample_section(inference_enabled, health_state["disabled_reason"])

        st.subheader("Upload CSV")
        st.download_button(
            "Download CSV Template",
            data=CSV_TEMPLATE,
            file_name="review_template.csv",
            mime="text/csv",
            disabled=is_busy,
        )
        st.caption(
            "The template uses `;` and a `review_id` column so it opens directly in "
            "Excel. Required columns: `review` and `review_id` (alias `id_review`), "
            "case-insensitive. Separators `;`, `,`, tab, and `|` are auto-detected."
        )

        with st.form("csv_review_form"):
            uploaded_file = st.file_uploader(
                "Upload a CSV file",
                type=["csv"],
                disabled=is_busy,
                help=(
                    "Required: a `review` column and a `review_id` (or `id_review`) "
                    "column, both case-insensitive. The separator (`;`, `,`, tab, or `|`) "
                    "is detected automatically. Maximum file size is 5 MiB and maximum rows is "
                    "3,000. Reviews over 600 characters are skipped."
                ),
            )

            submitted = st.form_submit_button(
                "Analyze CSV",
                type="primary",
                disabled=not inference_enabled or is_busy,
                help=(
                    "Analysis in progress..."
                    if is_busy
                    else (None if inference_enabled else f"Analyze is disabled: {health_state['disabled_reason']}")
                ),
            )

        if submitted and inference_enabled and not is_busy:
            if uploaded_file is None:
                _set_analysis_error("Please upload a CSV file first.")
            else:
                st.session_state["is_analyzing"] = True
                st.session_state["pending_analysis"] = "csv"
                st.session_state["pending_analysis_payload"] = {
                    "bytes": uploaded_file.getvalue(),
                    "name": uploaded_file.name,
                }
                st.rerun()

    progress_slot = st.container()

    if st.session_state["analysis_error"]:
        st.error(st.session_state["analysis_error"])

    result_bundle = st.session_state["analysis_result"]
    if result_bundle is not None:
        _render_results_section(result_bundle, is_busy)

    if is_busy and st.session_state.get("pending_analysis"):
        _run_pending_analysis(progress_slot)


def _analyze_with_progress(predict_fn, *args, label="reviews"):
    """Run a chunked prediction helper while updating a live Streamlit progress bar."""
    progress_bar = st.progress(0.0, text=f"Preparing {label}...")

    def _report(done, total):
        if total > 0:
            ratio = min(max(done / total, 0.0), 1.0)
            progress_bar.progress(ratio, text=f"Analyzing {done:,}/{total:,} {label}...")

    try:
        return predict_fn(*args, progress_callback=_report)
    finally:
        progress_bar.empty()


def _run_pending_analysis(progress_slot):
    """Run the pending analysis synchronously after all dashboard widgets render disabled."""
    mode = st.session_state.get("pending_analysis")
    payload = st.session_state.get("pending_analysis_payload") or {}

    try:
        with progress_slot:
            if mode == "multiline":
                api_result = _analyze_with_progress(
                    absa_predict_multiline_chunked,
                    payload.get("text", ""),
                    label="reviews",
                )
                source = "Multiline Reviews"
                input_filename = "Multiline input"
            elif mode == "csv":
                filename = payload.get("name", "reviews.csv")
                uploaded = _UploadedBytes(payload.get("bytes", b""), filename)
                api_result = _analyze_with_progress(
                    absa_predict_csv_chunked,
                    uploaded,
                    label=filename,
                )
                source = "CSV Upload"
                input_filename = filename
            elif mode == "sample":
                filename = payload.get("name", "sample.csv")
                sample_bytes = payload.get("bytes", b"")
                if payload.get("is_csv"):
                    uploaded = _UploadedBytes(sample_bytes, filename)
                    api_result = _analyze_with_progress(
                        absa_predict_csv_chunked,
                        uploaded,
                        label=filename,
                    )
                    source = "Sample CSV"
                else:
                    text = sample_bytes.decode("utf-8-sig", errors="replace")
                    api_result = _analyze_with_progress(
                        absa_predict_multiline_chunked,
                        text,
                        label=filename,
                    )
                    source = "Sample Multiline"
                input_filename = filename
            else:
                raise ValueError(f"Unsupported analysis mode: {mode}")

        analysis = build_analysis(api_result)
        st.session_state["analysis_result"] = {
            "api_result": api_result,
            "analysis": analysis,
        }
        st.session_state["analysis_source"] = source
        st.session_state["analysis_input_filename"] = input_filename
        st.session_state["analysis_error"] = None
        st.session_state["report_saved_for_current_result"] = False
    except (ValueError, RuntimeError, KeyError, TypeError) as exc:
        _set_analysis_error(str(exc))
    except Exception as exc:
        _LOGGER.exception("Unexpected error during %s analysis: %s", mode, exc)
        _set_analysis_error("An internal error occurred while analyzing reviews.")
    finally:
        st.session_state["is_analyzing"] = False
        st.session_state["pending_analysis"] = None
        st.session_state["pending_analysis_payload"] = None
        st.rerun()


def _render_results_section(result_bundle, is_busy):

    api_result = result_bundle["api_result"]
    analysis = result_bundle["analysis"]

    predictions_df = analysis["predictions_df"]
    unresolved_df = analysis["unresolved_df"]
    reviews_df = analysis["reviews_df"]
    sentiment_summary = analysis["sentiment_summary"]
    aspect_summary = analysis["aspect_summary"]

    st.divider()
    st.subheader("Aspect-Based Sentiment Overview")

    st.caption(f"Source: {st.session_state['analysis_source']}")
    st.caption(f"Input filename: {st.session_state['analysis_input_filename']}")

    tab_overview, tab_action = st.tabs([
        "Analytics Overview",
        "Action & Triage",
    ])

    with tab_overview:
        positive_mentions = int(
            (predictions_df["sentiment"] == "Positive").sum()
        ) if not predictions_df.empty else 0
        neutral_mentions = int(
            (predictions_df["sentiment"] == "Neutral").sum()
        ) if not predictions_df.empty else 0
        negative_mentions = int(
            (predictions_df["sentiment"] == "Negative").sum()
        ) if not predictions_df.empty else 0
        unresolved_count = int(len(unresolved_df))
        average_confidence = (
            float(predictions_df["confidence"].mean())
            if not predictions_df.empty
            else None
        )

        render_absa_kpis(
            total_reviews=len(reviews_df),
            total_mentions=len(predictions_df),
            positive_mentions=positive_mentions,
            neutral_mentions=neutral_mentions,
            negative_mentions=negative_mentions,
            unresolved_count=unresolved_count,
            average_confidence=average_confidence,
        )

        col1, col2 = st.columns(2)

        with col1:
            render_sentiment_chart(sentiment_summary)

        with col2:
            render_aspect_share_chart(aspect_summary)

        bases = analysis.get("bases", {})
        st.caption(
            "Basis: "
            f"{bases.get('total_aspect_mentions', len(predictions_df)):,} resolved aspect mentions "
            f"from {bases.get('total_reviews', len(reviews_df)):,} reviews. "
            f"{bases.get('unresolved_aspect_mentions', len(unresolved_df)):,} unresolved mentions "
            "are excluded from the percentages and reported separately. "
            "Aspect share sums to 100%, and sentiment inside each aspect sums to 100% per aspect."
        )

        st.subheader("Sentiment per Aspect")
        render_aspect_chart(aspect_summary)

        if not aspect_summary.empty:
            summary_rows = []
            for row in aspect_summary.itertuples(index=False):
                total = int(getattr(row, "total", 0))

                def _formatted(label):
                    if not hasattr(row, label):
                        return "0 (0.0%)" if label == "Neutral" else "—"
                    count = int(getattr(row, label))
                    percentage = float(getattr(row, f"{label.lower()}_percentage", 0.0))
                    return f"{count:,} ({percentage:.1f}%)"

                summary_rows.append({
                    "Aspect": getattr(row, "aspect"),
                    "Mentions": total,
                    "Share %": f"{float(getattr(row, 'share_percentage', 0.0)):.1f}%",
                    "Positive": _formatted("Positive"),
                    "Neutral": _formatted("Neutral"),
                    "Negative": _formatted("Negative"),
                })

            st.subheader("Aspect Mention Summary")
            st.dataframe(
                pd.DataFrame(summary_rows),
                width="stretch",
                hide_index=True,
            )

        resolved_display_df = predictions_df.assign(
            aspect_span=_non_empty_span_series(predictions_df)
        ).loc[:, [
            "aspect_span", "review_id", "aspect",
            "sentiment", "confidence", "detection_prob", "status",
        ]].copy()
        resolved_display_df["status"] = resolved_display_df["status"].map(_format_status_badge)

        if not unresolved_df.empty:
            unresolved_display_rows = pd.DataFrame({
                "aspect_span": unresolved_df["review"],
                "review_id": unresolved_df["review_id"],
                "aspect": unresolved_df["aspect"].where(
                    unresolved_df["aspect"].astype(str).str.strip().ne(""),
                    unresolved_df["detected_aspects"],
                ).where(lambda s: s.astype(str).str.strip().ne(""), "—"),
                "sentiment": "—",
                "confidence": float("nan"),
                "detection_prob": float("nan"),
                "status": unresolved_df["status"].map(_format_status_badge),
            })
            if resolved_display_df.empty:
                combined_table_df = unresolved_display_rows.reset_index(drop=True)
            else:
                combined_table_df = pd.concat(
                    [resolved_display_df, unresolved_display_rows],
                    ignore_index=True,
                )
        else:
            combined_table_df = resolved_display_df

        prediction_table_df = combined_table_df.rename(
            columns={
                "aspect_span": "Review (Aspect Span)",
                "review_id": "Review ID",
                "aspect": "Aspect",
                "sentiment": "Sentiment",
                "confidence": "Confidence",
                "detection_prob": "Detection Prob",
                "status": "Status",
            }
        )

        prediction_export_df = predictions_df.loc[
            :,
            [
                "review", "review_id", "aspect", "evidence_text",
                "sentiment", "confidence", "detection_prob", "status",
            ],
        ].copy()

        st.subheader("Prediction Results")
        st.caption(
            f"Showing {len(prediction_table_df):,} (review, aspect) rows "
            f"({len(predictions_df):,} resolved mentions, {len(unresolved_df):,} unresolved mentions). "
            "Each row shows only the span of the review that supports that aspect, "
            "while the full review text stays in the CSV export. "
            "Use the scrollbar inside the table to view additional rows."
        )

        st.dataframe(
            prediction_table_df,
            width="stretch",
            hide_index=True,
            height=350,
            column_config={
                "Review (Aspect Span)": st.column_config.TextColumn(
                    "Review (Aspect Span)",
                    width="large",
                    help=(
                        "Span of the review that supports this aspect (learned extractor, "
                        "or the sentence heuristic when the extraction artifact is absent). "
                        "Falls back to the full review when no narrower span was found."
                    ),
                ),
                "Review ID": st.column_config.TextColumn("Review ID", width="small"),
                "Aspect": st.column_config.TextColumn("Aspect", width="medium"),
                "Sentiment": st.column_config.TextColumn("Sentiment", width="small"),
                "Confidence": st.column_config.NumberColumn(
                    "Confidence",
                    format="percent",
                    width="small",
                ),
                "Detection Prob": st.column_config.NumberColumn(
                    "Detection Prob",
                    format="percent",
                    width="small",
                ),
                "Status": st.column_config.TextColumn("Status", width="medium"),
            },
        )

        if not unresolved_df.empty:
            unresolved_review_count = (
                int((reviews_df["status"] == "sentiment_unresolved").sum())
                if not reviews_df.empty
                else int(len(unresolved_df))
            )
            st.info(
                f"{len(unresolved_df):,} aspect mention(s) across {unresolved_review_count:,} review(s) "
                "could not be scored and are excluded from the percentages above. "
                "Open the **Action & Triage** tab → **Human Review Queue** to inspect or export them."
            )

        st.subheader("Word Cloud")

        tab_all, tab_positive, tab_neutral, tab_negative = st.tabs(
            ["All Reviews", "Positive Mentions", "Neutral Mentions", "Negative Mentions"]
        )

        with tab_all:
            render_wordcloud(
                reviews_df["review"].tolist() if not reviews_df.empty else [],
                "All Reviews",
            )

        with tab_positive:
            render_wordcloud(_unique_sentiment_spans(predictions_df, "Positive"), "Positive Mentions")

        with tab_neutral:
            render_wordcloud(_unique_sentiment_spans(predictions_df, "Neutral"), "Neutral Mentions")

        with tab_negative:
            render_wordcloud(_unique_sentiment_spans(predictions_df, "Negative"), "Negative Mentions")

        st.subheader("Top Words")
        render_top_words(predictions_df)

        st.subheader("Export Raw Predictions")
        st.caption(
            "Download one row per resolved (review, aspect) pair for custom spreadsheet or BI analysis."
        )

        st.download_button(
            "Export Prediction Results CSV",
            data=sanitize_csv_dataframe(prediction_export_df).to_csv(
                index=False,
                encoding="utf-8-sig",
                sep=";",
            ),
            file_name="prediction_results.csv",
            mime="text/csv",
            disabled=is_busy,
            key="export_prediction_results",
        )

        st.info(
            "Review text is used temporarily for analysis and visualization. "
            "Prediction results can be downloaded from Export Raw Predictions, "
            "but individual review text and predictions are not stored in report history."
        )

        st.subheader("Save Aggregate Report")

        if st.session_state["report_saved_for_current_result"]:
            st.success("The report for this result has already been saved.")
        else:
            if st.button("Save Aggregate Report", type="primary", disabled=is_busy):
                try:
                    report = save_aggregate_report(
                        api_result,
                        sentiment_summary,
                        aspect_summary,
                        source=(
                            st.session_state["analysis_input_filename"]
                            or "Unknown"
                        ),
                        unresolved_count=unresolved_count,
                    )

                    st.session_state[
                        "report_saved_for_current_result"
                    ] = True

                    st.success(
                        f"Report saved successfully: {report['batch_id']}"
                    )

                except (OSError, ValueError, KeyError) as exc:
                    _LOGGER.exception("Failed to save aggregate report: %s", exc)
                    st.error("Failed to save aggregate report. Please check server storage permissions.")

    with tab_action:
        _render_action_triage_tab(
            predictions_df,
            unresolved_df,
            reviews_df,
            aspect_summary,
        )


def render_history():
    st.title("Report History")
    st.caption(
        "Report history stores aggregate summaries, not review text "
        "or individual predictions."
    )

    history_df = load_historical_reports()

    if history_df.empty:
        st.info("No historical reports are available yet.")
        return

    display_columns = [
        column
        for column in [
            "batch_id",
            "created_at",
            "source",
            "total_reviews",
            "total_aspect_mentions",
            "positive_count",
            "neutral_count",
            "negative_count",
            "unresolved_count",
            "processed_reviews",
            "skipped_reviews",
        ]
        if column in history_df.columns
    ]

    st.dataframe(
        history_df[display_columns],
        width="stretch",
        hide_index=True,
    )

    is_busy = st.session_state.get("is_analyzing", False)
    st.download_button(
        "Export Report History CSV",
        data=sanitize_csv_dataframe(history_df[display_columns]).to_csv(
            index=False,
            encoding="utf-8-sig",
            sep=";",
        ),
        file_name="report_history.csv",
        mime="text/csv",
        disabled=is_busy,
        key="export_report_history",
    )


def render_about():
    st.title("About This Project")

    st.markdown(
        """
        ### Indonesian E-Commerce Aspect-Based Sentiment Analysis

        This project moves past single-score review sentiment so mixed complaints (such as *"produk bagus tapi pengiriman lama"*) do not get buried. Each review runs through a three-stage IndoBERT pipeline and feeds an operational triage workflow:

        - **Aspect detection (IndoBERT):** multi-label detection across five e-commerce aspects (`Pengiriman`, `Produk / Barang`, `Penjual / Toko`, `Packaging`, `Kesesuaian Produk`).
        - **Evidence & per-aspect sentiment (IndoBERT):** extracts the supporting clause and classifies `Negative`, `Neutral`, or `Positive` per aspect.
        - **Action & Triage:** routes negative mentions to five owner teams, splits multi-aspect complaints into separate tickets, isolates uncertain mentions for human review, and exports ready-to-use CSV/JSON tickets.
        - **Analytics & reporting:** static charts, sentiment-stacked top words, word clouds, raw prediction export, and privacy-safe aggregate report history.

        **What to keep in mind**

        - Reviews with no detected aspect produce zero aspect rows.
        - Failed aspect scoring is isolated per aspect under `sentiment_unresolved` and routed to the Human Review Queue rather than guessed.
        - Evidence spans come from the trained span extractor when its artifact is present, and otherwise a deterministic sentence heuristic is used.
        - Softmax confidence shows how strongly the model leaned toward a label, not guaranteed correctness.
        - Report history saves batch aggregates only, never raw review text.
        """
    )
