from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cfbd_data import (  # noqa: E402
    CFBDConfigError,
    build_training_dataset,
    save_datasets,
    summarize_dataset,
)
from src.features import build_matchup_features  # noqa: E402


st.set_page_config(
    page_title="College Football Predictor",
    page_icon="🏈",
    layout="wide",
)

st.title("🏈 College Football Predictor")
st.caption("Regular-season CFBD data; 2026 is held out from training")

if st.sidebar.button("Refresh 2020–2026 data", type="primary"):
    st.cache_data.clear()

try:
    with st.spinner("Loading CFBD regular-season games..."):
        training, holdout = build_training_dataset()

    train_summary = summarize_dataset(training)
    holdout_summary = summarize_dataset(holdout)

    col1, col2, col3 = st.columns(3)
    col1.metric("Training games", f"{train_summary['games']:,}")
    col2.metric("Training seasons", ", ".join(map(str, train_summary["seasons"])))
    col3.metric("2026 holdout games", f"{holdout_summary['games']:,}")

    tab_overview, tab_training, tab_holdout = st.tabs(
        ["Data overview", "Training 2020–2025", "2026 holdout"]
    )

    with tab_overview:
        st.subheader("Dataset split")
        split = pd.DataFrame(
            {
                "split": ["Training", "2026 holdout"],
                "games": [train_summary["games"], holdout_summary["games"]],
                "completed": [train_summary["completed"], holdout_summary["completed"]],
                "teams": [train_summary["teams"], holdout_summary["teams"]],
            }
        )
        st.dataframe(split, width="stretch", hide_index=True)

        st.info(
            "No 2026 rows are used to generate training features. 2026 remains an "
            "isolated holdout for later evaluation."
        )

        if st.button("Save raw split to data/"):
            save_datasets(training, holdout)
            st.success("Saved training and holdout CSV files to data/.")

    with tab_training:
        st.subheader("Training games")
        if training.empty:
            st.warning("No training games were returned by CFBD.")
        else:
            featured_training = build_matchup_features(training)
            st.caption(f"{len(featured_training):,} completed games with pregame features")
            st.dataframe(featured_training, width="stretch", hide_index=True)

    with tab_holdout:
        st.subheader("2026 holdout games")
        if holdout.empty:
            st.warning("No 2026 games were returned by CFBD.")
        else:
            featured_holdout = build_matchup_features(holdout)
            st.caption(f"{len(featured_holdout):,} completed 2026 games")
            st.dataframe(featured_holdout, width="stretch", hide_index=True)

except CFBDConfigError as exc:
    st.error(str(exc))
    st.info("Add CFBD_API_KEY to Streamlit secrets or an environment variable.")
except requests.exceptions.HTTPError as exc:
    st.error(f"CFBD request failed: {exc}")
