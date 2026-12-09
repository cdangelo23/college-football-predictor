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
            predictor = train_predictor(training, use_elo=True)
            st.session_state["predictor"] = predictor
            st.session_state["validation"] = validation
            st.success("Completed matched walk-forward comparison with Elo enabled and disabled; trained final projection model with Elo enabled.")
        except ValueError as exc:
            st.error(str(exc))

    if "validation" in st.session_state:
        metrics = st.session_state["validation"]
        with tab_training:
            st.subheader(f"Walk-forward Elo comparison (average across seasons through {metrics['validation_season']})")
            elo_rows = []
            for name, scores in metrics["elo_comparison"].items():
                elo_rows.append({
                    "Approach": name,
                    "Spread MAE": scores["spread_mae"],
                    "Total MAE": scores["total_mae"],
                    "Winner accuracy": scores["winner_accuracy"],
                })
            st.dataframe(pd.DataFrame(elo_rows).style.format({"Spread MAE": "{:.2f}", "Total MAE": "{:.2f}", "Winner accuracy": "{:.1%}"}), width="stretch", hide_index=True)
            st.caption("Both configurations use the same seasons, folds, targets, and model settings. Elo-disabled excludes all three Elo columns. Lower MAE and higher accuracy are better.")

            st.subheader(f"Latest validation season: {metrics['validation_season']}")
            latest_rows = []
            for name, scores in metrics["elo_latest_season"].items():
                latest_rows.append({"Approach": name, "Spread MAE": scores["spread_mae"], "Total MAE": scores["total_mae"], "Winner accuracy": scores["winner_accuracy"]})
            st.dataframe(pd.DataFrame(latest_rows).style.format({"Spread MAE": "{:.2f}", "Total MAE": "{:.2f}", "Winner accuracy": "{:.1%}"}), width="stretch", hide_index=True)

            baseline_rows = []
            for name, scores in metrics["baselines"].items():
                baseline_rows.append({"Approach": name, "Spread MAE": scores["spread_mae"], "Total MAE": scores["total_mae"], "Winner accuracy": scores["winner_accuracy"]})
            st.subheader("Baseline comparison (walk-forward average)")
            st.dataframe(pd.DataFrame(baseline_rows).style.format({"Spread MAE": "{:.2f}", "Total MAE": "{:.2f}", "Winner accuracy": "{:.1%}"}), width="stretch", hide_index=True)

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
                cols = [c for c in ["week", "homeTeam", "awayTeam", "projected_home_spread", "projected_total", "predicted_winner", "projected_home_score", "projected_away_score"] if c in upcoming.columns]
                st.dataframe(upcoming[cols], width="stretch", hide_index=True)

except CFBDConfigError as exc:
    st.error(str(exc))
    st.info("Add CFBD_API_KEY to Streamlit secrets or an environment variable.")
except requests.exceptions.RequestException as exc:
    st.error(f"CFBD request failed: {exc}")
