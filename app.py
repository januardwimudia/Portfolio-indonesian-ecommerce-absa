import streamlit as st

from src.ui.views import render_about, render_dashboard, render_history


st.set_page_config(
    page_title="Indonesian Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main():
    st.sidebar.title("Sentiment Analysis")
    st.sidebar.caption("Indonesian E-Commerce Reviews")

    is_busy = bool(st.session_state.get("is_analyzing", False))
    page = st.sidebar.radio(
        "Navigation",
        key="Navigation",
        options=[
            "Dashboard",
            "Report History",
            "About",
        ],
        disabled=is_busy,
    )

    st.sidebar.divider()

    if page == "Dashboard":
        render_dashboard()
    elif page == "Report History":
        render_history()
    else:
        render_about()


if __name__ == "__main__":
    main()