from pathlib import Path
import sys

import pandas as pd
import requests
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
from src.model import chronological_validation, train_predictor  # noqa: E402

st.set_page_config(page_title="College Football Predictor", page_icon="🏈", layout="wide")
st.title("🏈 College Football Predictor")
st.caption("Model estimates home spread, game total, and winner. 2026 is held out from training.")

if st.sidebar.button("Refresh 2020–2026 data", type="primary"):
    st.cache_data.clear()

try:
    with st.spinner("Loading CFBD regular-season games..."):
        training_raw, holdout_raw = build_training_dataset()

    training = build_matchup_features(training_raw)
    holdout = build_matchup_features(holdout_raw)
    train_summary = summarize_dataset(training_raw)
    holdout_summary = summarize_dataset(holdout_raw)

    col1, col2, col3 = st.columns(3)
    col1.metric("Training games", f"{train_summary['games']:,}")
    col2.metric("Training seasons", ", ".join(map(str, train_summary["seasons"])))
    col3.metric("2026 holdout games", f"{holdout_summary['games']:,}")

    tab_overview, tab_training, tab_holdout, tab_predictions = st.tabs(
        ["Data overview", "Training", "2026 holdout", "Future-game lines"]
    )
    with tab_overview:
        split = pd.DataFrame({
            "split": ["Training", "2026 holdout"],
            "games": [train_summary["games"], holdout_summary["games"]],
            "completed": [train_summary["completed"], holdout_summary["completed"]],
            "teams": [train_summary["teams"], holdout_summary["teams"]],
        })
        st.dataframe(split, width="stretch", hide_index=True)
        st.info("2026 data is excluded from fitting and chronological validation.")
        if st.button("Save raw split to data/"):
            save_datasets(training_raw, holdout_raw)
            st.success("Saved raw training and 2026 holdout CSV files.")

    if st.button("Train model and generate 2026 projections", type="primary"):
        try:
            validation = chronological_validation(training)
            predictor = train_predictor(training)
            st.session_state["predictor"] = predictor
            st.session_state["validation"] = validation
            st.success("Trained separate spread and total models on completed 2020–2025 games without Elo features.")
        except ValueError as exc:
            st.error(str(exc))

    if "validation" in st.session_state:
        metrics = st.session_state["validation"]
        with tab_training:
            st.subheader(f"Chronological validation: {metrics['validation_season']}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Model spread MAE", f"{metrics['spread_mae']:.1f} points")
            m2.metric("Model total MAE", f"{metrics['total_mae']:.1f} points")
            m3.metric("Model winner accuracy", f"{metrics['winner_accuracy']:.1%}")
            st.caption(
                f"Latest validation season: {metrics['validation_season']}. "
                f"Validation games: {metrics['games']:,}. These are historical errors, not betting guarantees."
            )

            comparison_rows = [{
                "Approach": f"Trained model (latest: {metrics['validation_season']})",
                "Spread MAE": metrics["spread_mae"],
                "Total MAE": metrics["total_mae"],
                "Winner accuracy": metrics["winner_accuracy"],
            }]
            walk_forward_average = metrics["walk_forward_average"]
            comparison_rows.append({
                "Approach": "Trained model (walk-forward average)",
                "Spread MAE": walk_forward_average["spread_mae"],
                "Total MAE": walk_forward_average["total_mae"],
                "Winner accuracy": walk_forward_average["winner_accuracy"],
            })
            for name, scores in metrics["baselines"].items():
                comparison_rows.append({
                    "Approach": f"{name} (walk-forward average)",
                    "Spread MAE": scores["spread_mae"],
                    "Total MAE": scores["total_mae"],
                    "Winner accuracy": scores["winner_accuracy"],
                })
            comparison = pd.DataFrame(comparison_rows)
            st.subheader("Side-by-side validation comparison")
            st.caption(
                "The latest-season model result is shown separately. Compare the walk-forward-average "
                "model row with the baseline rows for an apples-to-apples summary across the same folds."
            )
            st.dataframe(
                comparison.style.format({
                    "Spread MAE": "{:.2f}",
                    "Total MAE": "{:.2f}",
                    "Winner accuracy": "{:.1%}",
                }),
                width="stretch",
                hide_index=True,
            )
            st.caption(
                "Training-set average predicts the prior seasons' mean margin and total. "
                "Team form blends each team's pregame scoring average with its opponent's "
                "points-allowed average. Lower MAE and higher winner accuracy are better."
            )

    with tab_training:
        st.subheader("Training dataset, 2020–2025")
        st.dataframe(training, width="stretch", hide_index=True)

    with tab_holdout:
        st.subheader("2026 holdout")
        st.caption("Kept out of both model fitting and chronological validation.")
        st.dataframe(holdout, width="stretch", hide_index=True)

    with tab_predictions:
        predictor = st.session_state.get("predictor")
        if predictor is None:
            st.info("Train the model first to generate projections.")
        else:
            projections = holdout.copy()
            predictions = predictor.predict(projections)
            projections = pd.concat([projections, predictions], axis=1)
            upcoming = projections[projections["point_spread"].isna()]
            if upcoming.empty:
                st.info("No unplayed 2026 fixtures are available in the returned data.")
            else:
                cols = [
                    c for c in [
                        "week", "homeTeam", "awayTeam", "projected_home_spread",
                        "projected_total", "predicted_winner", "projected_home_score",
                        "projected_away_score",
                    ] if c in upcoming.columns
                ]
                st.dataframe(upcoming[cols], width="stretch", hide_index=True)

except CFBDConfigError as exc:
    st.error(str(exc))
    st.info("Add CFBD_API_KEY to Streamlit secrets or an environment variable.")
except requests.exceptions.RequestException as exc:
    st.error(f"CFBD request failed: {exc}")
