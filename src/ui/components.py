import functools
import math
import warnings
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

from config.settings import (
    ABSA_ASPECT_NAMES,
    MANUAL_STOPWORDS,
    URL_PATTERN,
    WORDCLOUD_BACKGROUND,
    WORDCLOUD_HEIGHT,
    WORDCLOUD_MAX_WORDS,
    WORDCLOUD_MIN_FONT_SIZE,
    WORDCLOUD_RANDOM_STATE,
    WORDCLOUD_TEXT_PATTERN,
    WORDCLOUD_WIDTH,
)

SENTIMENT_COLOR_MAP = {
    "Positive": "#6b9080",
    "Neutral": "#d9d9d9",
    "Negative": "#ff5e5b",
    "Positif": "#6b9080",
    "Netral": "#d9d9d9",
    "Negatif": "#ff5e5b",
}

# Donut palette: assigned in ABSA_ASPECT_NAMES order so a colour stays stable
# per aspect across batches, and cycled for any extra (out-of-schema) aspect.
ASPECT_COLOR_PALETTE = ["#006d77", "#83c5be", "#edf6f9", "#ffddd2", "#e29578"]

ASPECT_COLOR_MAP = {
    aspect: ASPECT_COLOR_PALETTE[index % len(ASPECT_COLOR_PALETTE)]
    for index, aspect in enumerate(ABSA_ASPECT_NAMES)
}

# Plotly donut geometry. The chart is rendered at a fixed pixel size (with
# `width="content"`), which keeps the annotation maths below predictable: pie
# slices scale with the figure, while paper-space labels stay back from the edge.
ASPECT_CHART_WIDTH = 500
ASPECT_CHART_HEIGHT = 360
ASPECT_CHART_DONUT_DIAMETER = 192  # ~30% smaller than the column-filling pie
ASPECT_CHART_MARGINS = {"l": 6, "r": 6, "t": 46, "b": 6}
ASPECT_CHART_LABEL_GAP = 16  # px between the donut edge and the label column
ASPECT_CHART_LABEL_FONT_SIZE = 12  # px, keeps the previous label size
ASPECT_CHART_LABEL_COLOR = "#30363d"
ASPECT_CHART_LEADER_COLOR = "#9aa0a6"

STATIC_PLOTLY_CONFIG = {
    "displayModeBar": False,
    "scrollZoom": False,
}


def _make_cartesian_chart_static(fig):
    """Lock axes and disable zoom/pan so bar charts stay static like the donut chart."""
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(dragmode=False)
    return fig


@functools.lru_cache(maxsize=1)
def get_indonesian_stopwords() -> set[str]:
    """Lazily combine NLTK, Sastrawi, and curated manual stopwords."""
    nltk_stopwords: set[str] = set()
    try:
        from nltk.corpus import stopwords
        nltk_stopwords = set(stopwords.words("indonesian"))
    except Exception as exc:
        warnings.warn(
            f"Could not load NLTK Indonesian stopwords; using fallback lists: {exc}",
            RuntimeWarning,
        )

    sastrawi_stopwords: set[str] = set()
    try:
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
        sastrawi_stopwords = set(StopWordRemoverFactory().get_stop_words())
    except Exception as exc:
        warnings.warn(
            f"Could not load Sastrawi stopwords; using fallback lists: {exc}",
            RuntimeWarning,
        )

    return nltk_stopwords.union(sastrawi_stopwords).union(MANUAL_STOPWORDS)


def render_absa_kpis(
    total_reviews,
    total_mentions,
    positive_mentions,
    neutral_mentions,
    negative_mentions,
    unresolved_count,
    average_confidence=None,
):
    """Render ABSA KPIs: overview row + one row of sentiment cards.

    The four sentiment cards use a single line (`Negative` / `9 (37.5%)`) in a
    4-column row, which is wide enough for the count and percentage together.
    """
    def share(count):
        return (count / total_mentions * 100) if total_mentions else 0.0

    overview_col1, overview_col2, overview_col3 = st.columns(3)
    overview_col1.metric("Total Reviews", f"{total_reviews:,}")
    overview_col2.metric("Aspect Mentions", f"{total_mentions:,}")

    confidence_is_valid = False
    confidence_value = 0.0
    if average_confidence is not None:
        try:
            confidence_value = float(average_confidence)
            confidence_is_valid = (
                math.isfinite(confidence_value)
                and 0.0 <= confidence_value <= 1.0
            )
        except (TypeError, ValueError, OverflowError):
            confidence_is_valid = False

    overview_col3.metric(
        "Average Confidence",
        f"{confidence_value * 100:.2f}%" if confidence_is_valid else "N/A",
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Positive",
        f"{positive_mentions:,} ({share(positive_mentions):.1f}%)",
    )
    col2.metric(
        "Neutral",
        f"{neutral_mentions:,} ({share(neutral_mentions):.1f}%)",
    )
    col3.metric(
        "Negative",
        f"{negative_mentions:,} ({share(negative_mentions):.1f}%)",
    )
    col4.metric(
        "Unresolved",
        f"{unresolved_count:,}",
        help="Unresolved mentions are excluded from the percentages above.",
    )


def render_sentiment_chart(sentiment_summary):
    if sentiment_summary is None or sentiment_summary.empty:
        st.info("No sentiment data available.")
        return

    plot_df = sentiment_summary.copy()
    if plot_df["count"].sum() <= 0:
        st.info("No sentiment data available.")
        return
    if "percentage" in plot_df.columns:
        plot_df["label"] = plot_df.apply(
            lambda row: f"{int(row['count'])}\n({float(row['percentage']):.1f}%)",
            axis=1,
        )
    else:
        plot_df["label"] = plot_df["count"].astype(int).astype(str)

    fig = px.bar(
        plot_df,
        x="sentiment",
        y="count",
        color="sentiment",
        color_discrete_map=SENTIMENT_COLOR_MAP,
        text="label",
        category_orders={
            "sentiment": ["Positive", "Neutral", "Negative"],
        },
        labels={
            "sentiment": "Sentiment",
            "count": "Aspect mentions",
        },
        title="Sentiment Share of Aspect Mentions",
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title=None,
        yaxis_title="Aspect mentions",
    )

    _make_cartesian_chart_static(fig)
    st.plotly_chart(fig, width="stretch", config=STATIC_PLOTLY_CONFIG)


def render_aspect_share_chart(aspect_summary):
    """Plotly donut share of each aspect, with outside labels + leader lines.

    Plotly pie traces have no built-in leader lines, so every outside label is a
    paper-space annotation whose arrow ends on the slice midpoint. The donut
    stays a regular Plotly pie (hover still works) and is ~30% smaller than the
    column-filling version, while the label font size is unchanged.
    """
    if aspect_summary is None or aspect_summary.empty:
        st.info("No aspect data available.")
        return

    if "share_percentage" not in aspect_summary.columns or "total" not in aspect_summary.columns:
        st.info("Aspect share is not available in this response.")
        return

    if aspect_summary["total"].sum() <= 0:
        st.info("No aspect matches found.")
        return

    plot_df = aspect_summary.loc[:, ["aspect", "total", "share_percentage"]].copy()
    plot_df = plot_df.loc[plot_df["total"] > 0]
    plot_df = plot_df.sort_values("share_percentage", ascending=False)

    aspects = [str(aspect) for aspect in plot_df["aspect"]]
    values = [float(value) for value in plot_df["total"]]
    total = sum(values)
    labels = [
        f"{aspect}<br>{int(row.total)} ({float(row.share_percentage):.1f}%)"
        for aspect, row in zip(aspects, plot_df.itertuples(index=False))
    ]
    colors = [
        ASPECT_COLOR_MAP.get(
            aspect,
            ASPECT_COLOR_PALETTE[index % len(ASPECT_COLOR_PALETTE)],
        )
        for index, aspect in enumerate(aspects)
    ]

    plot_width = ASPECT_CHART_WIDTH - ASPECT_CHART_MARGINS["l"] - ASPECT_CHART_MARGINS["r"]
    plot_height = ASPECT_CHART_HEIGHT - ASPECT_CHART_MARGINS["t"] - ASPECT_CHART_MARGINS["b"]
    diameter = min(ASPECT_CHART_DONUT_DIAMETER, plot_width, plot_height)
    radius = diameter / 2.0
    domain_w = diameter / plot_width
    domain_h = diameter / plot_height

    fig = go.Figure(
        go.Pie(
            labels=aspects,
            values=values,
            hole=0.45,
            sort=False,
            direction="counterclockwise",
            rotation=0,
            domain=dict(
                x=[0.5 - domain_w / 2, 0.5 + domain_w / 2],
                y=[0.5 - domain_h / 2, 0.5 + domain_h / 2],
            ),
            marker=dict(colors=colors, line=dict(color="white", width=2)),
            textinfo="none",
            hovertemplate="%{label}<br>%{value} mentions (%{percent})<extra></extra>",
        )
    )

    # Slice midpoints. With rotation=0 Plotly starts the pie at
    # `90 - first_slice_span` and then lays slices out counterclockwise (verified
    # against the rendered SVG), so the first slice ends at 12 o'clock.
    first_span = (values[0] / total * 360.0) if total else 0.0
    midpoints = []
    cursor = 90.0 - first_span
    for value in values:
        span = (value / total * 360.0) if total else 0.0
        midpoints.append((cursor + span / 2.0) % 360.0)
        cursor += span

    label_x_right = 0.5 + (radius + ASPECT_CHART_LABEL_GAP) / plot_width
    label_x_left = 0.5 - (radius + ASPECT_CHART_LABEL_GAP) / plot_width

    side_entries = {"left": [], "right": []}
    for label, midpoint in zip(labels, midpoints):
        radians = math.radians(midpoint)
        side = "right" if math.cos(radians) >= 0 else "left"
        side_entries[side].append((math.sin(radians), radians, label))

    annotations = []
    for side, entries in side_entries.items():
        # Top-to-bottom order on both sides, spread evenly so labels never overlap.
        entries.sort(key=lambda entry: entry[0], reverse=True)
        label_x = label_x_right if side == "right" else label_x_left
        count = len(entries)
        for index, (_, radians, label) in enumerate(entries):
            label_y = 0.5 if count == 1 else 0.90 - 0.80 * index / (count - 1)
            # Plotly treats `ax`/`ay` (with the pixel ref) as an offset applied to
            # the annotation anchor, so anchor on the slice edge and shift the
            # text outwards to its label column.
            edge_x = 0.5 + radius * math.cos(radians) / plot_width
            edge_y = 0.5 + radius * math.sin(radians) / plot_height
            offset_x = (label_x - edge_x) * plot_width
            offset_y = (edge_y - label_y) * plot_height
            annotations.append(
                dict(
                    text=label,
                    x=edge_x,
                    y=edge_y,
                    xref="paper",
                    yref="paper",
                    xanchor="left" if side == "right" else "right",
                    align="left" if side == "right" else "right",
                    showarrow=True,
                    arrowhead=0,
                    arrowwidth=1,
                    arrowcolor=ASPECT_CHART_LEADER_COLOR,
                    axref="pixel",
                    ayref="pixel",
                    ax=offset_x,
                    ay=offset_y,
                    font=dict(
                        size=ASPECT_CHART_LABEL_FONT_SIZE,
                        color=ASPECT_CHART_LABEL_COLOR,
                    ),
                )
            )

    fig.update_layout(
        width=ASPECT_CHART_WIDTH,
        height=ASPECT_CHART_HEIGHT,
        margin=ASPECT_CHART_MARGINS,
        showlegend=False,
        annotations=annotations,
        title=dict(
            text="Aspect Share of Aspect Mentions",
            x=0.5,
            xanchor="center",
            font=dict(size=14),
        ),
    )

    st.plotly_chart(fig, width="content", config=STATIC_PLOTLY_CONFIG)


def render_aspect_chart(aspect_summary):
    """Sentiment split inside each aspect, 100% per aspect."""
    if aspect_summary is None or aspect_summary.empty:
        st.info("No aspect data available.")
        return

    sentiment_columns = [
        column for column in ["Positive", "Neutral", "Negative"]
        if column in aspect_summary.columns
    ]
    if not sentiment_columns:
        st.info("No aspect sentiment data available.")
        return

    chart_df = aspect_summary.melt(
        id_vars=["aspect", "total"],
        value_vars=sentiment_columns,
        var_name="sentiment",
        value_name="count",
    )
    chart_df["percentage"] = chart_df.apply(
        lambda row: (float(row["count"]) / float(row["total"]) * 100)
        if row["total"] else 0.0,
        axis=1,
    )
    chart_df = chart_df[chart_df["count"] > 0]
    if chart_df.empty:
        st.info("No aspect matches found.")
        return
    chart_df["label"] = chart_df.apply(
        lambda row: f"{int(row['count'])} ({float(row['percentage']):.1f}%)",
        axis=1,
    )

    aspect_order = list(ABSA_ASPECT_NAMES) + [
        a for a in chart_df["aspect"].unique() if a not in ABSA_ASPECT_NAMES
    ]

    fig = px.bar(
        chart_df,
        x="aspect",
        y="percentage",
        color="sentiment",
        color_discrete_map=SENTIMENT_COLOR_MAP,
        barmode="stack",
        text="label",
        labels={
            "aspect": "Aspect",
            "percentage": "Share within aspect (%)",
            "sentiment": "Predicted Sentiment",
        },
        title="Sentiment within Each Aspect",
        category_orders={
            "aspect": aspect_order,
            "sentiment": ["Positive", "Neutral", "Negative"],
        },
    )

    fig.update_layout(
        xaxis_title=None,
        yaxis_title="Share within aspect (%)",
        xaxis_tickangle=-25,
        yaxis_range=[0, 100],
        legend_title_text="Sentiment",
    )

    _make_cartesian_chart_static(fig)
    st.plotly_chart(fig, width="stretch", config=STATIC_PLOTLY_CONFIG)


def _clean_tokens_for_display(texts) -> list[str]:
    stop_words = get_indonesian_stopwords()
    words: list[str] = []
    for raw in texts:
        if not isinstance(raw, str):
            continue
        cleaned = URL_PATTERN.sub(" ", raw.lower())
        cleaned = WORDCLOUD_TEXT_PATTERN.sub(" ", cleaned)
        words.extend(word for word in cleaned.split() if word not in stop_words)
    return words


def render_wordcloud(reviews, title="Word Cloud"):
    if not reviews:
        st.info("No text available for the word cloud.")
        return

    words = _clean_tokens_for_display(reviews)
    combined_text = " ".join(words)

    if not combined_text.strip():
        st.info("No words remain after stopword removal.")
        return

    title_lower = title.lower()
    if "positive" in title_lower or "positif" in title_lower:
        colormap = "Greens"
    elif "negative" in title_lower or "negatif" in title_lower:
        colormap = "Reds"
    elif "neutral" in title_lower or "netral" in title_lower:
        colormap = "Greys"
    else:
        colormap = "viridis"

    try:
        wordcloud = WordCloud(
            width=WORDCLOUD_WIDTH,
            height=WORDCLOUD_HEIGHT,
            background_color=WORDCLOUD_BACKGROUND,
            stopwords=set(),
            min_font_size=WORDCLOUD_MIN_FONT_SIZE,
            max_words=WORDCLOUD_MAX_WORDS,
            random_state=WORDCLOUD_RANDOM_STATE,
            collocations=False,
            colormap=colormap,
        ).generate(combined_text)
    except ValueError:
        st.info("Not enough valid words to generate a word cloud.")
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    try:
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title)
        st.pyplot(fig)
    finally:
        plt.close(fig)


def build_top_words_sentiment_df(
    predictions_df: pd.DataFrame,
    top_n: int = 10,
) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate top `top_n` words broken down by Positive/Neutral/Negative sentiment."""
    columns = ["word", "sentiment", "frequency", "total", "percentage"]
    if (
        predictions_df is None
        or predictions_df.empty
        or "sentiment" not in predictions_df.columns
        or "review" not in predictions_df.columns
    ):
        return pd.DataFrame(columns=columns), []

    if "evidence_text" in predictions_df.columns:
        raw_spans = predictions_df["evidence_text"]
        is_blank = raw_spans.isna() | raw_spans.astype(str).str.strip().eq("")
        resolved_spans = raw_spans.where(~is_blank, predictions_df["review"])
    else:
        resolved_spans = predictions_df["review"]

    sentiment_order = ["Positive", "Neutral", "Negative"]
    counts_by_sentiment: dict[str, Counter[str]] = {}
    totals: Counter[str] = Counter()

    for sentiment in sentiment_order:
        mask = predictions_df["sentiment"] == sentiment
        if not mask.any():
            counts_by_sentiment[sentiment] = Counter()
            continue
        unique_spans = (
            pd.DataFrame({
                "review": predictions_df.loc[mask, "review"],
                "span": resolved_spans.loc[mask],
            })
            .drop_duplicates()["span"]
            .tolist()
        )
        word_counts = Counter(_clean_tokens_for_display(unique_spans))
        counts_by_sentiment[sentiment] = word_counts
        totals.update(word_counts)

    if not totals:
        return pd.DataFrame(columns=columns), []

    top_words = [
        word
        for word, _ in sorted(
            totals.items(),
            key=lambda item: (-item[1], item[0]),
        )[:top_n]
    ]
    ordered_words = sorted(top_words, key=lambda word: (totals[word], word))

    rows: list[dict] = []
    for word in ordered_words:
        total = int(totals[word])
        for sentiment in sentiment_order:
            freq = int(counts_by_sentiment[sentiment].get(word, 0))
            if freq <= 0:
                continue
            rows.append({
                "word": word,
                "sentiment": sentiment,
                "frequency": freq,
                "total": total,
                "percentage": round(freq / total * 100.0, 1),
            })

    return pd.DataFrame(rows, columns=columns), ordered_words


def render_top_words(data, top_n=10):
    if isinstance(data, pd.DataFrame):
        chart_df, ordered_words = build_top_words_sentiment_df(data, top_n=top_n)
        if chart_df.empty:
            st.info("No words remain for frequency analysis.")
            return

        fig = px.bar(
            chart_df,
            x="frequency",
            y="word",
            color="sentiment",
            color_discrete_map=SENTIMENT_COLOR_MAP,
            barmode="stack",
            orientation="h",
            text="frequency",
            custom_data=["percentage", "total"],
            category_orders={
                "word": ordered_words,
                "sentiment": ["Positive", "Neutral", "Negative"],
            },
            labels={
                "word": "Word",
                "frequency": "Frequency",
                "sentiment": "Sentiment",
            },
            title=f"Top {top_n} Most Frequent Words by Sentiment",
        )
        fig.update_traces(
            hovertemplate=(
                "%{y} (%{fullData.name})<br>"
                "Count: %{x} (%{customdata[0]:.1f}% of %{customdata[1]})"
                "<extra></extra>"
            ),
            textposition="inside",
            insidetextanchor="middle",
            textangle=0,
            textfont=dict(size=14),
        )
        fig.update_layout(
            yaxis_title=None,
            xaxis_title="Frequency",
            xaxis=dict(showticklabels=False),
            legend_title_text="Sentiment",
        )
        _make_cartesian_chart_static(fig)
        st.plotly_chart(fig, width="stretch", config=STATIC_PLOTLY_CONFIG)
        return

    if not data:
        st.info("No text available for word frequency analysis.")
        return

    words = _clean_tokens_for_display(data)
    if not words:
        st.info("No words remain for frequency analysis.")
        return

    frequency_df = pd.DataFrame(
        Counter(words).most_common(top_n),
        columns=["word", "frequency"],
    )

    fig = px.bar(
        frequency_df.sort_values("frequency"),
        x="frequency",
        y="word",
        orientation="h",
        labels={
            "word": "Word",
            "frequency": "Frequency",
        },
        title=f"Top {top_n} Most Frequent Words",
    )

    _make_cartesian_chart_static(fig)
    st.plotly_chart(fig, width="stretch", config=STATIC_PLOTLY_CONFIG)


PRIORITY_TIER_COLORS = {
    "P1 - Immediate": "#d62828",
    "P2 - High": "#f77f00",
    "P3 - Monitor": "#fcbf49",
    "No Action": "#adb5bd",
}


def render_business_impact_kpis(impact_summary: dict):
    """Render operational business impact KPIs and top-aspect fix simulation."""
    summary = impact_summary or {}
    total_tickets = int(summary.get("total_action_tickets", 0))
    high_c = int(summary.get("high_priority_tickets", 0))
    med_c = int(summary.get("medium_priority_tickets", 0))
    low_c = int(summary.get("low_priority_tickets", 0))
    hidden_recovered = int(summary.get("hidden_complaints_recovered", 0))
    mixed_reviews = int(summary.get("mixed_sentiment_reviews_count", 0))
    auto_routed_count = int(summary.get("auto_routed_reviews_count", 0))
    total_reviews = int(summary.get("total_reviews", 0))
    auto_routed_rate = float(summary.get("auto_routed_rate_pct", 0.0))
    est_minutes = float(summary.get("estimated_minutes_saved", 0.0))
    est_hours = float(summary.get("estimated_hours_saved", 0.0))
    manual_secs = float(summary.get("manual_seconds_per_review", 45.0))

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Action Tickets",
        f"{total_tickets:,}",
        help=f"Breakdown: High {high_c:,} | Medium {med_c:,} | Low {low_c:,}",
    )
    col2.metric(
        "Hidden Complaints Recovered",
        f"{hidden_recovered:,}",
        help=(
            f"Negative aspect mentions extracted from {mixed_reviews:,} mixed-sentiment "
            "review(s) that contain both Positive/Neutral and Negative aspects."
        ),
    )
    col3.metric(
        "Auto-Routed Rate",
        f"{auto_routed_rate:.1f}%",
        help=(
            f"{auto_routed_count:,} of {total_reviews:,} review(s) processed without "
            "manual review escalation."
        ),
    )
    col4.metric(
        "Est. Triage Time Saved",
        f"{est_hours:.2f} hrs" if est_minutes >= 60.0 else f"{est_minutes:.1f} min",
        help=(
            f"Based on {auto_routed_count:,} auto-routed review(s) × "
            f"{manual_secs:.0f}s manual triage baseline."
        ),
    )

    top_aspect = summary.get("top_aspect")
    if top_aspect:
        top_owner = summary.get("top_aspect_owner", "Operations")
        top_neg = int(summary.get("top_aspect_negative_count", 0))
        top_pct = float(summary.get("top_aspect_fix_reduction_pct", 0.0))
        split_reviews = int(summary.get("split_ticket_reviews_count", 0))
        st.info(
            f"**Top Focus:** Fixing **{top_aspect}** (*{top_owner}*) addresses "
            f"**{top_neg:,}** negative mentions (**{top_pct:.1f}%** of all negative "
            f"complaints in this batch). Multi-aspect reviews split across teams: "
            f"**{split_reviews:,}**."
        )
    else:
        st.success("No negative complaints detected in this batch.")


def render_aspect_priority_matrix(aspect_priority_df: pd.DataFrame):
    """Render negative volume chart and actionable aspect priority matrix."""
    if (
        aspect_priority_df is None
        or aspect_priority_df.empty
        or int(aspect_priority_df["negative_mentions"].sum()) <= 0
    ):
        st.info("No negative aspect mentions to prioritize in this batch.")
        return

    active_df = aspect_priority_df[aspect_priority_df["negative_mentions"] > 0].copy()
    chart_df = active_df.sort_values("negative_mentions", ascending=True)

    fig = px.bar(
        chart_df,
        x="negative_mentions",
        y="aspect",
        color="priority_tier",
        color_discrete_map=PRIORITY_TIER_COLORS,
        orientation="h",
        text="negative_mentions",
        labels={
            "aspect": "Aspect",
            "negative_mentions": "Negative Mentions",
            "priority_tier": "Priority Tier",
        },
        title="Complaint Volume by Aspect & Priority Tier",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        yaxis_title=None,
        xaxis_title="Negative Mentions",
        legend_title_text="Priority Tier",
    )
    _make_cartesian_chart_static(fig)
    st.plotly_chart(fig, width="stretch", config=STATIC_PLOTLY_CONFIG)

    display_df = aspect_priority_df.loc[
        :,
        [
            "aspect",
            "owner_team",
            "negative_mentions",
            "negative_rate_pct",
            "share_of_all_negatives_pct",
            "high_priority_tickets",
            "priority_tier",
            "recommended_action",
        ],
    ].rename(
        columns={
            "aspect": "Aspect",
            "owner_team": "Owner Team",
            "negative_mentions": "Negative Mentions",
            "negative_rate_pct": "Negative Rate %",
            "share_of_all_negatives_pct": "Share of Negatives %",
            "high_priority_tickets": "High Priority",
            "priority_tier": "Priority Tier",
            "recommended_action": "Recommended Action",
        }
    )

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Negative Rate %": st.column_config.NumberColumn(
                "Negative Rate %",
                format="%.1f%%",
            ),
            "Share of Negatives %": st.column_config.NumberColumn(
                "Share of Negatives %",
                format="%.1f%%",
            ),
            "Recommended Action": st.column_config.TextColumn(
                "Recommended Action",
                width="large",
            ),
        },
    )
