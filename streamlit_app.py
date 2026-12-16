from pathlib import Path
import sys
import html
import numpy as np

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cfbd_data import (  # noqa: E402
    CFBDConfigError,
    build_postseason_dataset,
    fetch_team_assets,
    get_cfbd_api_key,
    normalize_team_name,
    summarize_dataset,
)
from src.features import build_frozen_postseason_features, build_matchup_features  # noqa: E402
from src.model import chronological_validation, evaluate_holdout, train_predictor  # noqa: E402

st.set_page_config(page_title="College Football Predictor", page_icon="🏈", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 1.5rem;}
[data-testid="stMetric"] {background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px;}
.matchup-card {border: 1px solid #e2e8f0; border-radius: 14px; padding: 12px 16px; margin-bottom: 8px; background: white;}
.matchup-grid {display: grid; grid-template-columns: 1fr 70px 1fr; align-items: center; gap: 12px;}
.team {display: flex; align-items: center; gap: 9px; min-width: 0;}
.team.away {justify-content: flex-end; text-align: right;}
.team-name {font-weight: 700; line-height: 1.15; color: #000000;}
.team-logo {width: 38px; height: 38px; object-fit: contain;}
.helmet-fallback {width: 38px; height: 38px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; color: white; font-size: 18px;}
.matchup-score {text-align: center; font-weight: 800; font-size: 1.05rem;}
.matchup-meta {text-align: center; color: #64748b; font-size: 0.82rem; margin-top: 5px;}
.winner {font-size: 0.78rem; font-weight: 700; color: #0f766e;}
</style>
""", unsafe_allow_html=True)
st.title("🏈 College Football Predictor")
st.caption("The postseason model trains on completed 2026 regular-season games and predicts 2026 bowl/CFP games.")


def team_asset(team_name: str, team_assets: dict) -> dict:
    return team_assets.get(normalize_team_name(team_name), {})


def team_mark(team_name: str, team_assets: dict, away: bool = False) -> str:
    name = html.escape(str(team_name))
    asset = team_asset(team_name, team_assets)
    logo = asset.get("logo")
    if logo:
        mark = f'<img class="team-logo" src="{html.escape(logo)}" alt="">'
    else:
        color = asset.get("color", "64748b")
        mark = f'<span class="helmet-fallback" style="background-color:#{html.escape(color)}">🏈</span>'
    team = f'<div class="team-name">{name}</div>'
    if away:
        return f'<div class="team away"><div>{team}</div>{mark}</div>'
    return f'<div class="team"><div>{mark}</div>{team}</div>'


def render_postseason_cards(results: pd.DataFrame, team_assets: dict) -> None:
    for _, row in results.iterrows():
        home = str(row.get("homeTeam", ""))
        away = str(row.get("awayTeam", ""))
        projected_spread = row.get("projected_home_spread")
        projected_total = row.get("projected_total")
        actual_spread = row.get("point_spread")
        actual_total = row.get("total_points")
        winner = row.get("predicted_winner")

        score = ""
        if pd.notna(actual_spread) and pd.notna(actual_total):
            home_score = (float(actual_total) + float(actual_spread)) / 2
            away_score = (float(actual_total) - float(actual_spread)) / 2
            score = f"{home_score:.0f}–{away_score:.0f}"
        else:
            score = "vs"

        prediction = ""
        if pd.notna(projected_spread) and pd.notna(projected_total):
            prediction = f"Spread {float(projected_spread):+.1f}  ·  Total {float(projected_total):.1f}"
        st.markdown(
            f"""
            <div class="matchup-card">
              <div class="matchup-grid">
                {team_mark(home, team_assets)}
                <div class="matchup-score">{score}<div class="matchup-meta">{html.escape(str(row.get("week", "")))}</div></div>
                {team_mark(away, team_assets, away=True)}
              </div>
              <div class="matchup-meta">{html.escape(prediction)}<br><span class="winner">Model pick: {html.escape(str(winner))}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

if st.sidebar.button("Refresh 2020–2026 data", type="primary"):
    st.cache_data.clear()

try:
    with st.spinner("Loading regular-season and postseason games..."):
        historical_raw, regular_2026_raw, postseason_raw = build_postseason_dataset()
        team_assets = fetch_team_assets(get_cfbd_api_key())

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

    tab_overview, tab_validation, tab_postseason, tab_spread_experiment, tab_opponent_experiment, tab_regular_review = st.tabs([
        "Data overview",
        "Historical validation",
        "2026 bowl & CFP test",
        "Spread MAE experiment",
        "Opponent-adjusted form",
        "2026 regular-season review",
    ])
    with tab_overview:
        st.info("The postseason predictor is fit on completed 2026 regular-season games. Its input features for every postseason matchup are frozen from 2026 regular-season results only. Bowl/CFP outcomes are excluded from model fitting and feature history.")
        with st.expander("Data coverage", expanded=False):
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
            st.caption("Historical validation uses the previous model as the production baseline. Neutral-site alternatives are compared in the Spread MAE experiment tab.")
            with st.expander("View season-by-season validation"):
                st.dataframe(pd.DataFrame(metrics["walk_forward"]), width="stretch", hide_index=True)

    with tab_spread_experiment:
        st.subheader("Neutral-site ablation: walk-forward comparison")
        st.caption(
            "Compare the previous model, each neutral-site change independently, and both together. "
            "All use the same folds: 2020 is initial training; scored folds are 2021–2025. 2026 is excluded."
        )
        if st.button("Calculate ablation MAE", key="calculate_neutral_site_mae"):
            try:
                with st.spinner("Training four variants on the 2021–2025 walk-forward folds..."):
                    variants = [
                        ("Previous model", False, False),
                        ("Neutral-site indicator only", True, False),
                        ("Home-advantage exclusion only", False, True),
                        ("Both changes", True, True),
                    ]
                    feature_sets = {
                        False: build_matchup_features(
                            historical_raw,
                            exclude_neutral_from_home_advantage=False,
                        ),
                        True: build_matchup_features(
                            historical_raw,
                            exclude_neutral_from_home_advantage=True,
                        ),
                    }
                    variant_metrics = {}
                    for label, include_indicator, exclude_neutral_games in variants:
                        variant_metrics[label] = chronological_validation(
                            feature_sets[exclude_neutral_games],
                            include_neutral_site_feature=include_indicator,
                        )

                    season_rows = []
                    for index, base_row in enumerate(variant_metrics["Previous model"]["walk_forward"]):
                        season_row = {"Season": base_row["season"], "Games": base_row["games"]}
                        for label, _, _ in variants:
                            fold = variant_metrics[label]["walk_forward"][index]
                            season_row[f"{label} spread MAE"] = fold["spread_mae"]
                        season_row["Previous total MAE"] = base_row["total_mae"]
                        season_row["Both changes total MAE"] = variant_metrics["Both changes"]["walk_forward"][index]["total_mae"]
                        season_rows.append(season_row)

                    st.session_state["neutral_site_ablation"] = {
                        "seasons": pd.DataFrame(season_rows),
                        "averages": {
                            label: metrics["walk_forward_average"]
                            for label, metrics in variant_metrics.items()
                        },
                    }
            except ValueError as exc:
                st.error(str(exc))

        if "neutral_site_ablation" not in st.session_state:
            st.info("Run the ablation to calculate and display results below the tabs.")

    with tab_opponent_experiment:
        st.subheader("Opponent-adjusted form: walk-forward comparison")
        st.caption(
            "For each prior game, adjust a team's margin by subtracting the opponent's average point margin "
            "known before that game (0 before the opponent has played). History resets each season. "
            "The feature is spread-only; 2026 is excluded."
        )
        if st.button("Calculate opponent-adjusted MAE", key="calculate_opponent_adjusted_mae"):
            try:
                with st.spinner("Training baseline and opponent-adjusted models on the 2021–2025 folds..."):
                    baseline_metrics = chronological_validation(historical)
                    adjusted_metrics = chronological_validation(
                        historical,
                        include_opponent_adjusted_features=True,
                    )
                    season_rows = []
                    for baseline_row, adjusted_row in zip(
                        baseline_metrics["walk_forward"],
                        adjusted_metrics["walk_forward"],
                    ):
                        season_rows.append({
                            "Season": baseline_row["season"],
                            "Games": baseline_row["games"],
                            "Baseline spread MAE": baseline_row["spread_mae"],
                            "Opponent-adjusted spread MAE": adjusted_row["spread_mae"],
                            "Spread MAE change": adjusted_row["spread_mae"] - baseline_row["spread_mae"],
                            "Baseline total MAE": baseline_row["total_mae"],
                            "Opponent-adjusted total MAE": adjusted_row["total_mae"],
                        })
                    st.session_state["opponent_adjusted_mae"] = {
                        "seasons": pd.DataFrame(season_rows),
                        "baseline": baseline_metrics["walk_forward_average"],
                        "adjusted": adjusted_metrics["walk_forward_average"],
                    }
            except ValueError as exc:
                st.error(str(exc))
        if "opponent_adjusted_mae" not in st.session_state:
            st.info("Run the experiment to calculate results; they will appear below the tabs.")

    with tab_regular_review:
        st.subheader("2026 regular-season predictions vs actual scores")
        st.caption(
            "The model trains on 2020–2025 only. Each 2026 game is predicted from that team's results "
            "before the game; 2026 outcomes are never used to fit the model or the game's own features."
        )
        if st.button("Calculate 2026 regular-season predictions", key="calculate_2026_regular_review"):
            try:
                with st.spinner("Training on 2020–2025 and evaluating 2026 regular-season games..."):
                    completed_historical = historical.dropna(subset=["point_spread", "total_points"])
                    if completed_historical.empty:
                        raise ValueError("No completed 2020–2025 games are available for model training.")
                    predictor = train_predictor(completed_historical)
                    results, metrics = evaluate_holdout(predictor, regular_2026)
                    results["actual_home_score"] = pd.to_numeric(results["homePoints"], errors="coerce")
                    results["actual_away_score"] = pd.to_numeric(results["awayPoints"], errors="coerce")
                    results["home_score_error"] = results["projected_home_score"] - results["actual_home_score"]
                    results["away_score_error"] = results["projected_away_score"] - results["actual_away_score"]
                    results["spread_error"] = results["predicted_home_margin"] - results["point_spread"]
                    results["total_error"] = results["projected_total"] - results["total_points"]
                    results["actual_winner"] = np.select(
                        [results["point_spread"] > 0, results["point_spread"] < 0],
                        ["Home", "Away"],
                        default="Tie",
                    )
                    results["winner_correct"] = np.where(
                        results["actual_winner"] == "Tie",
                        results["predicted_winner"] == "Pick'em",
                        results["predicted_winner"] == results["actual_winner"],
                    )
                    completed_results = results.dropna(subset=["point_spread", "total_points"]).copy()
                    weekly = completed_results.groupby("week", dropna=False).agg(
                        games=("id", "size"),
                        spread_mae=("spread_error", lambda errors: errors.abs().mean()),
                        total_mae=("total_error", lambda errors: errors.abs().mean()),
                        winner_accuracy=("winner_correct", "mean"),
                    ).reset_index()
                    st.session_state["regular_season_review"] = {
                        "results": results,
                        "metrics": metrics,
                        "weekly": weekly,
                        "training_games": len(completed_historical),
                    }
            except ValueError as exc:
                st.error(str(exc))
        if "regular_season_review" not in st.session_state:
            st.info("Run the evaluation to calculate results; they will appear below the tabs.")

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
            render_postseason_cards(results, team_assets)
            with st.expander("View game data"):
                display_cols = [c for c in ["week", "startDate", "homeTeam", "awayTeam", "projected_home_spread", "projected_total", "predicted_winner", "point_spread", "total_points"] if c in results.columns]
                st.dataframe(results[display_cols], width="stretch", hide_index=True)

    ablation = st.session_state.get("neutral_site_ablation")
    if ablation:
        st.divider()
        st.subheader("Neutral-site ablation results")
        averages = ablation["averages"]
        metric_cols = st.columns(4)
        for column, (label, average) in zip(metric_cols, averages.items()):
            baseline = averages["Previous model"]["spread_mae"]
            delta = average["spread_mae"] - baseline
            column.metric(
                label,
                f"{average['spread_mae']:.2f} pts",
                f"{delta:+.2f} pts" if label != "Previous model" else None,
                delta_color="inverse",
            )
        st.dataframe(ablation["seasons"].round(2), width="stretch", hide_index=True)
        baseline_total = averages["Previous model"]["total_mae"]
        combined_total = averages["Both changes"]["total_mae"]
        st.caption(
            f"Total MAE control (previous vs both changes): {baseline_total:.2f} vs "
            f"{combined_total:.2f} pts. Negative spread MAE change means improvement."
        )

    opponent_comparison = st.session_state.get("opponent_adjusted_mae")
    if opponent_comparison:
        st.divider()
        st.subheader("Opponent-adjusted form results")
        baseline = opponent_comparison["baseline"]
        adjusted = opponent_comparison["adjusted"]
        spread_change = adjusted["spread_mae"] - baseline["spread_mae"]
        a, b, c = st.columns(3)
        a.metric("Baseline spread MAE", f"{baseline['spread_mae']:.2f} pts")
        b.metric(
            "Opponent-adjusted spread MAE",
            f"{adjusted['spread_mae']:.2f} pts",
            f"{spread_change:+.2f} pts",
            delta_color="inverse",
        )
        c.metric(
            "Total MAE control",
            f"{adjusted['total_mae']:.2f} pts",
            f"{adjusted['total_mae'] - baseline['total_mae']:+.2f} pts",
            delta_color="inverse",
        )
        st.dataframe(opponent_comparison["seasons"].round(2), width="stretch", hide_index=True)
        st.caption("Negative spread MAE change means improvement. 2020 is the seed season; validation folds are 2021–2025.")

    regular_review = st.session_state.get("regular_season_review")
    if regular_review:
        st.divider()
        st.subheader("2026 regular-season evaluation results")
        st.caption(
            f"Training games: {regular_review['training_games']:,} from 2020–2025. "
            "Per-game 2026 features use results available before kickoff."
        )
        score = regular_review["metrics"]
        if score:
            a, b, c, d = st.columns(4)
            a.metric("Completed games", f"{score['games']}")
            b.metric("Spread MAE", f"{score['spread_mae']:.2f} pts")
            c.metric("Total MAE", f"{score['total_mae']:.2f} pts")
            d.metric("Winner accuracy", f"{score['winner_accuracy']:.1%}")
            st.dataframe(regular_review["weekly"].round(2), width="stretch", hide_index=True)

        results = regular_review["results"]
        completed_results = results.dropna(subset=["point_spread", "total_points"]).copy()
        if not completed_results.empty:
            completed_results["largest_error"] = completed_results[
                ["spread_error", "total_error"]
            ].abs().max(axis=1)
            detail_columns = [
                "week", "startDate", "homeTeam", "awayTeam",
                "projected_home_score", "actual_home_score",
                "projected_away_score", "actual_away_score",
                "predicted_home_margin", "point_spread", "spread_error",
                "projected_total", "total_points", "total_error",
                "predicted_winner", "actual_winner", "winner_correct",
            ]
            st.subheader("Largest prediction misses")
            st.dataframe(
                completed_results.nlargest(20, "largest_error")[detail_columns].round(2),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "Download all per-game results (CSV)",
                data=completed_results[detail_columns].to_csv(index=False).encode("utf-8"),
                file_name="2026_regular_season_predictions_vs_actuals.csv",
                mime="text/csv",
            )

except CFBDConfigError as exc:
    st.error(str(exc))
    st.info("Add CFBD_API_KEY to Streamlit secrets or an environment variable.")
except requests.exceptions.RequestException as exc:
    st.error(f"CFBD request failed: {exc}")
