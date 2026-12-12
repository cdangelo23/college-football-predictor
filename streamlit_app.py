from pathlib import Path
import sys

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cfbd_data import CFBDConfigError, build_postseason_dataset, summarize_dataset  # noqa: E402
from src.features import build_frozen_postseason_features, build_matchup_features  # noqa: E402
from src.model import chronological_validation, evaluate_holdout, train_predictor  # noqa: E402

st.set_page_config(page_title="College Football Predictor", page_icon="🏈", layout="wide")
st.title("🏈 College Football Predictor")
st.caption("2026 bowl/CFP projections use a model trained on 2020–2025 and 2026 regular-season form only.")

if st.sidebar.button("Refresh 2020–2026 data", type="primary"):
    st.cache_data.clear()

try:
    with st.spinner("Loading regular-season and postseason games..."):
        training_raw, regular_2026_raw, postseason_raw = build_postseason_dataset()

    training = build_matchup_features(training_raw)
    postseason = build_frozen_postseason_features(regular_2026_raw, postseason_raw) if not postseason_raw.empty else postseason_raw.copy()
    train_summary = summarize_dataset(training_raw)
    regular_summary = summarize_dataset(regular_2026_raw)
    postseason_summary = summarize_dataset(postseason_raw)

    col1, col2, col3 = st.columns(3)
    col1.metric("Training games", f"{train_summary['games']:,}")
    col2.metric("2026 regular-season games", f"{regular_summary['games']:,}")
    col3.metric("2026 bowl/CFP games", f"{postseason_summary['games']:,}")

    tab_overview, tab_training, tab_postseason = st.tabs(["Data overview", "Training", "2026 bowl & CFP test"])
    with tab_overview:
        st.info("2026 regular-season scores are used only to create pregame features. The 2026 model is trained on completed 2020–2025 games. Bowl/CFP results are never used to update form or fit the model.")
        st.dataframe(pd.DataFrame([
            {"split": "Training (2020–2025)", **train_summary},
            {"split": "2026 regular season (feature history only)", **regular_summary},
            {"split": "2026 bowls and CFP (test only)", **postseason_summary},
        ]), width="stretch", hide_index=True)
        st.caption("Conference championship games are excluded from the holdout; postseason predictions use regular-season history frozen before those games.")

    if st.button("Train and evaluate 2026 bowls/CFP", type="primary"):
        try:
            validation = chronological_validation(training)
            predictor = train_predictor(training)
            results, metrics = evaluate_holdout(predictor, postseason)
            st.session_state["predictor"] = predictor
            st.session_state["validation"] = validation
            st.session_state["postseason_results"] = results
            st.session_state["postseason_metrics"] = metrics
        except ValueError as exc:
            st.error(str(exc))

    if "validation" in st.session_state:
        metrics = st.session_state["validation"]
        with tab_training:
            st.subheader(f"Chronological validation: {metrics['validation_season']}")
            a, b, c = st.columns(3)
            a.metric("Spread MAE", f"{metrics['spread_mae']:.1f} pts")
            b.metric("Total MAE", f"{metrics['total_mae']:.1f} pts")
            c.metric("Winner accuracy", f"{metrics['winner_accuracy']:.1%}")
            st.caption("Historical 2020–2025 walk-forward validation; 2026 is excluded.")
            st.dataframe(pd.DataFrame(metrics["walk_forward"]), width="stretch", hide_index=True)

    with tab_postseason:
        results = st.session_state.get("postseason_results")
        if results is None:
            st.info("Click ‘Train and evaluate 2026 bowls/CFP’ to generate predictions and score completed games.")
        else:
            score = st.session_state.get("postseason_metrics")
            if score:
                a, b, c, d = st.columns(4)
                a.metric("Completed postseason games", f"{score['games']}")
                b.metric("Spread MAE", f"{score['spread_mae']:.2f} pts")
                c.metric("Total MAE", f"{score['total_mae']:.2f} pts")
                d.metric("Winner accuracy", f"{score['winner_accuracy']:.1%}")
            else:
                st.warning("No completed bowl/CFP results are available to score yet. Predictions are still shown below.")
            display_cols = [c for c in ["week", "startDate", "homeTeam", "awayTeam", "projected_home_spread", "projected_total", "predicted_winner", "point_spread", "total_points"] if c in results.columns]
            st.dataframe(results[display_cols], width="stretch", hide_index=True)

except CFBDConfigError as exc:
    st.error(str(exc))
    st.info("Add CFBD_API_KEY to Streamlit secrets or an environment variable.")
except requests.exceptions.RequestException as exc:
    st.error(f"CFBD request failed: {exc}")
