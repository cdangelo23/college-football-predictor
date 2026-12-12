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
st.caption("The postseason model trains on completed 2026 regular-season games and predicts 2026 bowl/CFP games.")

if st.sidebar.button("Refresh 2020–2026 data", type="primary"):
    st.cache_data.clear()

try:
    with st.spinner("Loading regular-season and postseason games..."):
        historical_raw, regular_2026_raw, postseason_raw = build_postseason_dataset()

    historical = build_matchup_features(historical_raw)
    regular_2026 = build_matchup_features(regular_2026_raw)
    postseason = build_frozen_postseason_features(regular_2026_raw, postseason_raw) if not postseason_raw.empty else postseason_raw.copy()
    historical_summary = summarize_dataset(historical_raw)
    regular_summary = summarize_dataset(regular_2026_raw)
    postseason_summary = summarize_dataset(postseason_raw)

    col1, col2, col3 = st.columns(3)
    col1.metric("Historical validation games", f"{historical_summary['games']:,}")
    col2.metric("2026 regular-season training games", f"{regular_summary['completed']:,} completed")
    col3.metric("2026 bowl/CFP holdout games", f"{postseason_summary['games']:,}")

    tab_overview, tab_validation, tab_postseason = st.tabs(["Data overview", "Historical validation", "2026 bowl & CFP test"])
    with tab_overview:
        st.info("The postseason predictor is fit on completed 2026 regular-season games. Its input features for every postseason matchup are frozen from 2026 regular-season results only. Bowl/CFP outcomes are excluded from model fitting and feature history.")
        st.dataframe(pd.DataFrame([
            {"split": "Historical data (2020–2025; validation context)", **historical_summary},
            {"split": "2026 regular season (model training)", **regular_summary},
            {"split": "2026 bowls and CFP (test only)", **postseason_summary},
        ]), width="stretch", hide_index=True)
        st.caption("Conference championship games are excluded from the holdout. No transfer or opt-out adjustments are included.")

    if st.button("Train on 2026 regular season and evaluate bowls/CFP", type="primary"):
        try:
            # Keep historical walk-forward reporting separate from the postseason model fit.
            validation = chronological_validation(historical)
            completed_regular = regular_2026.dropna(subset=["point_spread", "total_points"])
            if completed_regular.empty:
                raise ValueError("No completed 2026 regular-season games are available for model training.")
            predictor = train_predictor(completed_regular)
            results, metrics = evaluate_holdout(predictor, postseason)
            st.session_state["predictor"] = predictor
            st.session_state["validation"] = validation
            st.session_state["postseason_results"] = results
            st.session_state["postseason_metrics"] = metrics
            st.session_state["postseason_training_games"] = len(completed_regular)
        except ValueError as exc:
            st.error(str(exc))

    if "validation" in st.session_state:
        metrics = st.session_state["validation"]
        with tab_validation:
            st.subheader(f"Historical walk-forward validation (latest: {metrics['validation_season']})")
            a, b, c = st.columns(3)
            a.metric("Spread MAE", f"{metrics['spread_mae']:.1f} pts")
            b.metric("Total MAE", f"{metrics['total_mae']:.1f} pts")
            c.metric("Winner accuracy", f"{metrics['winner_accuracy']:.1%}")
            st.caption("Historical 2020–2025 validation is informational; the postseason predictor itself is trained on completed 2026 regular-season games.")
            st.dataframe(pd.DataFrame(metrics["walk_forward"]), width="stretch", hide_index=True)

    with tab_postseason:
        results = st.session_state.get("postseason_results")
        if results is None:
            st.info("Click ‘Train on 2026 regular season and evaluate bowls/CFP’ to generate predictions and score completed games.")
        else:
            st.caption(f"Postseason model training rows: {st.session_state.get('postseason_training_games', 0)} completed 2026 regular-season games.")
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
