from pathlib import Path
import sys
import html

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

    tab_overview, tab_validation, tab_postseason, tab_spread_experiment = st.tabs([
        "Data overview",
        "Historical validation",
        "2026 bowl & CFP test",
        "Spread MAE experiment",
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
            st.caption("Historical 2020–2025 validation is informational; the postseason predictor itself is trained on completed 2026 regular-season games.")
            with st.expander("View season-by-season validation"):
                st.dataframe(pd.DataFrame(metrics["walk_forward"]), width="stretch", hide_index=True)

    with tab_spread_experiment:
        st.subheader("Neutral-site feature: walk-forward comparison")
        st.caption(
            "Compares the previous model with the neutral-aware spread model on identical folds. "
            "2020 is the initial training season; scored folds are 2021–2025. 2026 is excluded."
        )
        if st.button("Calculate 2020–2025 walk-forward MAE", key="calculate_neutral_site_mae"):
            try:
                previous_features = build_matchup_features(historical_raw, neutral_site_aware=False)
                previous_metrics = chronological_validation(previous_features, neutral_site_aware=False)
                neutral_metrics = chronological_validation(historical, neutral_site_aware=True)
                previous_seasons = pd.DataFrame(previous_metrics["walk_forward"]).add_prefix("previous_")
                neutral_seasons = pd.DataFrame(neutral_metrics["walk_forward"]).add_prefix("neutral_")
                season_comparison = previous_seasons.merge(
                    neutral_seasons,
                    left_on="previous_season",
                    right_on="neutral_season",
                    validate="one_to_one",
                )
                season_comparison["spread_mae_change"] = (
                    season_comparison["neutral_spread_mae"] - season_comparison["previous_spread_mae"]
                )
                season_comparison["total_mae_change"] = (
                    season_comparison["neutral_total_mae"] - season_comparison["previous_total_mae"]
                )
                st.session_state["neutral_site_mae_comparison"] = {
                    "seasons": season_comparison,
                    "previous": previous_metrics["walk_forward_average"],
                    "neutral": neutral_metrics["walk_forward_average"],
                }
            except ValueError as exc:
                st.error(str(exc))

        comparison = st.session_state.get("neutral_site_mae_comparison")
        if comparison:
            previous_average = comparison["previous"]
            neutral_average = comparison["neutral"]
            spread_change = neutral_average["spread_mae"] - previous_average["spread_mae"]
            total_change = neutral_average["total_mae"] - previous_average["total_mae"]
            metric_cols = st.columns(4)
            metric_cols[0].metric("Previous spread MAE", f"{previous_average['spread_mae']:.2f} pts")
            metric_cols[1].metric(
                "Neutral-aware spread MAE",
                f"{neutral_average['spread_mae']:.2f} pts",
                f"{spread_change:+.2f} pts",
                delta_color="inverse",
            )
            metric_cols[2].metric("Previous total MAE", f"{previous_average['total_mae']:.2f} pts")
            metric_cols[3].metric(
                "Neutral-aware total MAE",
                f"{neutral_average['total_mae']:.2f} pts",
                f"{total_change:+.2f} pts",
                delta_color="inverse",
            )
            table = comparison["seasons"].rename(columns={
                "previous_season": "Season",
                "previous_games": "Games",
                "previous_spread_mae": "Previous spread MAE",
                "neutral_spread_mae": "Neutral-aware spread MAE",
                "spread_mae_change": "Spread MAE change",
                "previous_total_mae": "Previous total MAE",
                "neutral_total_mae": "Neutral-aware total MAE",
                "total_mae_change": "Total MAE change",
            })
            columns = [
                "Season", "Games", "Previous spread MAE", "Neutral-aware spread MAE",
                "Spread MAE change", "Previous total MAE", "Neutral-aware total MAE",
                "Total MAE change",
            ]
            st.dataframe(table[columns].round(2), width="stretch", hide_index=True)
            st.caption("Negative MAE change means the neutral-aware model improved. A positive change means it performed worse.")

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

except CFBDConfigError as exc:
    st.error(str(exc))
    st.info("Add CFBD_API_KEY to Streamlit secrets or an environment variable.")
except requests.exceptions.RequestException as exc:
    st.error(f"CFBD request failed: {exc}")
