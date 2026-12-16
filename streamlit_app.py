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
    fetch_market_lines,
    fetch_team_assets,
    get_cfbd_api_key,
    normalize_team_name,
    summarize_dataset,
)
from src.features import build_frozen_postseason_features, build_matchup_features  # noqa: E402
from src.model import (  # noqa: E402
    chronological_validation,
    compare_market_lines,
    evaluate_holdout,
    train_predictor,
)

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

    all_regular_features = build_matchup_features(
        pd.concat([historical_raw, regular_2026_raw], ignore_index=True, sort=False)
    )
    historical = all_regular_features[
        all_regular_features["season"].isin(historical_raw["season"].unique())
    ].copy()
    regular_2026 = all_regular_features[
        all_regular_features["season"].isin(regular_2026_raw["season"].unique())
    ].copy()
    postseason = (
        build_frozen_postseason_features(
            regular_2026_raw,
            postseason_raw,
            prior_seasons=historical_raw,
        )
        if not postseason_raw.empty else postseason_raw.copy()
    )
    historical_summary = summarize_dataset(historical_raw)
    regular_summary = summarize_dataset(regular_2026_raw)
    postseason_summary = summarize_dataset(postseason_raw)

    col1, col2, col3 = st.columns(3)
    col1.metric("Historical validation games", f"{historical_summary['games']:,}")
    col2.metric("2026 regular-season training games", f"{regular_summary['completed']:,} completed")
    col3.metric("2026 bowl/CFP holdout games", f"{postseason_summary['games']:,}")

    tab_overview, tab_validation, tab_postseason, tab_regular_review = st.tabs([
        "Data overview",
        "Historical validation",
        "2026 bowl & CFP test",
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
            with st.spinner(
                "Running historical validation and training the 2026 postseason model. "
                "This may take a few minutes..."
            ):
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
            st.caption(
                "The candidate adds only each team's prior-season results; sportsbook lines are not model inputs. "
                "The production predictor remains unchanged until the walk-forward results justify a change."
            )
            with st.expander("View season-by-season validation"):
                comparison_rows = []
                for label, key in (
                    ("Current model", "walk_forward"),
                    ("Prior-season experiment", "prior_season_walk_forward"),
                ):
                    for row in metrics[key]:
                        comparison_rows.append({
                            "model": label,
                            "season": row["season"],
                            "games": row["games"],
                            "spread_mae": row["spread_mae"],
                            "total_mae": row["total_mae"],
                            "winner_accuracy": row["winner_accuracy"],
                        })
                    average = metrics[
                        "walk_forward_average"
                        if key == "walk_forward"
                        else "prior_season_walk_forward_average"
                    ]
                    comparison_rows.append({
                        "model": f"{label} (all folds)",
                        "season": "weighted average",
                        "games": sum(row["games"] for row in metrics[key]),
                        "spread_mae": average["spread_mae"],
                        "total_mae": average["total_mae"],
                        "winner_accuracy": average["winner_accuracy"],
                    })
                st.dataframe(pd.DataFrame(comparison_rows), width="stretch", hide_index=True)

    with tab_regular_review:
        st.subheader("2026 regular-season predictions vs actual scores")
        st.caption(
            "The model trains on 2020–2025 only. Each 2026 game is predicted from that team's results "
            "before the game; 2026 outcomes are never used to fit the model or the game's own features."
        )
        if st.button("Calculate 2026 regular-season predictions", key="calculate_2026_regular_review"):
            st.session_state.pop("market_line_comparison", None)
            try:
                with st.spinner(
                    "Training both models on 2020–2025 and evaluating 2026 regular-season games..."
                ):
                    completed_historical = historical.dropna(subset=["point_spread", "total_points"])
                    if completed_historical.empty:
                        raise ValueError("No completed 2020–2025 games are available for model training.")
                    predictor = train_predictor(completed_historical)
                    results, metrics = evaluate_holdout(predictor, regular_2026)
                    prior_season_predictor = train_predictor(
                        completed_historical,
                        include_prior_season_features=True,
                    )
                    _, prior_season_metrics = evaluate_holdout(
                        prior_season_predictor,
                        regular_2026,
                    )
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
                        "prior_season_metrics": prior_season_metrics,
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
            prior_score = regular_review["prior_season_metrics"]
            if prior_score:
                st.subheader("2026 holdout: current model vs prior-season experiment")
                st.dataframe(pd.DataFrame([
                    {
                        "model": "Current model",
                        "games": score["games"],
                        "spread_mae": f"{score['spread_mae']:.2f}",
                        "total_mae": f"{score['total_mae']:.2f}",
                        "winner_accuracy": f"{score['winner_accuracy']:.1%}",
                    },
                    {
                        "model": "Prior-season experiment",
                        "games": prior_score["games"],
                        "spread_mae": f"{prior_score['spread_mae']:.2f}",
                        "total_mae": f"{prior_score['total_mae']:.2f}",
                        "winner_accuracy": f"{prior_score['winner_accuracy']:.1%}",
                    },
                ]), width="stretch", hide_index=True)
                st.caption(
                    "Both models use game-result features only, trained on completed 2020–2025 games. "
                    "This 2026 comparison is exploratory because the experiment was proposed after reviewing "
                    "the baseline's 2026 results; a future season is the cleaner final test."
                )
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
            st.caption(
                "The CFBD lines feed provides archived bookmaker lines without timestamps. "
                "This is a median market-line proxy, not a verified closing-line comparison."
            )
            if st.button("Compare with CFBD market lines", key="compare_2026_market_lines"):
                st.session_state.pop("market_line_comparison", None)
                try:
                    with st.spinner("Loading archived bookmaker lines and matching games by ID..."):
                        market_lines = fetch_market_lines(2026, get_cfbd_api_key())
                        matched, market_metrics = compare_market_lines(
                            completed_results,
                            market_lines,
                        )
                        st.session_state["market_line_comparison"] = {
                            "results": matched,
                            "metrics": market_metrics,
                        }
                except (CFBDConfigError, requests.exceptions.RequestException, RuntimeError, ValueError) as exc:
                    st.error(f"Could not compare market lines: {exc}")

            market_comparison = st.session_state.get("market_line_comparison")
            if market_comparison:
                market_metrics = market_comparison["metrics"]
                spread = market_metrics["spread"]
                total = market_metrics["total"]
                st.caption(
                    f"Line coverage: spread {spread['games']}/{len(completed_results)} games; "
                    f"total {total['games']}/{len(completed_results)} games."
                )
                if spread["games"]:
                    st.markdown(f"**Spread MAE** ({spread['games']} games)")
                    model_col, market_col = st.columns(2)
                    model_col.metric("Model", f"{spread['model_mae']:.2f} pts")
                    market_col.metric("CFBD median market line", f"{spread['market_mae']:.2f} pts")
                else:
                    st.info("No completed games had a matching CFBD spread line.")
                if total["games"]:
                    st.markdown(f"**Total MAE** ({total['games']} games)")
                    model_col, market_col = st.columns(2)
                    model_col.metric("Model", f"{total['model_mae']:.2f} pts")
                    market_col.metric("CFBD median market total", f"{total['market_mae']:.2f} pts")
                else:
                    st.info("No completed games had a matching CFBD total line.")
                market_results = market_comparison["results"]
                market_columns = [
                    column for column in [
                        "id", "week", "startDate", "homeTeam", "awayTeam",
                        "predicted_home_margin", "market_home_margin", "point_spread",
                        "projected_total", "market_total", "total_points",
                        "spread_provider_count", "total_provider_count",
                    ] if column in market_results.columns
                ]
                available_market_results = market_results.dropna(
                    subset=["market_home_margin", "market_total"],
                    how="all",
                )
                st.dataframe(
                    available_market_results[market_columns].round(2),
                    width="stretch",
                    hide_index=True,
                )
                st.download_button(
                    "Download matched market lines (CSV)",
                    data=available_market_results[market_columns].to_csv(index=False).encode("utf-8"),
                    file_name="2026_regular_season_market_line_comparison.csv",
                    mime="text/csv",
                )

except CFBDConfigError as exc:
    st.error(str(exc))
    st.info("Add CFBD_API_KEY to Streamlit secrets or an environment variable.")
except requests.exceptions.RequestException as exc:
    st.error(f"CFBD request failed: {exc}")
