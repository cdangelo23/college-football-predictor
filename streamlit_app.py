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
.stApp, [data-testid="stAppViewContainer"] {
    background: linear-gradient(160deg, #f8faf6 0%, #eef4ed 100%);
    color: #17324d;
}
.block-container {max-width: 1120px; padding-top: 1.2rem;}
.stApp h1, .stApp h2, .stApp h3 {color: #17324d;}
[data-testid="stHeader"] {background: rgba(248, 250, 246, 0.92);}
.brand-header {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 18px 22px;
    margin-bottom: 20px;
    color: #ffffff;
    background: linear-gradient(115deg, #17324d 0%, #1b6b4c 100%);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-bottom: 3px solid #c4a04a;
    border-radius: 16px;
    box-shadow: 0 8px 22px rgba(23, 50, 77, 0.12);
}
.brand-mark {flex: 0 0 54px; width: 54px; height: 54px;}
.brand-mark svg {display: block; width: 100%; height: 100%;}
.brand-eyebrow {
    margin: 0 0 4px;
    color: #e4d7a8;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.brand-title {
    margin: 0;
    color: #ffffff !important;
    font-size: clamp(1.4rem, 3.2vw, 2rem);
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.1;
}
.brand-subtitle {margin: 5px 0 0; color: #e1ebe5; font-size: 0.92rem;}
[data-testid="stMetric"] {
    background: #ffffff;
    color: #17324d;
    border: 1px solid #dce6dc;
    border-radius: 12px;
    padding: 12px;
    box-shadow: 0 2px 8px rgba(23, 50, 77, 0.04);
}
[data-testid="stMetricLabel"] p {color: #596b78 !important;}
[data-testid="stMetricValue"] {color: #17324d !important;}
.matchup-card {
    border: 1px solid #dce6dc;
    border-left: 3px solid #c4a04a;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 8px;
    background: #ffffff;
    box-shadow: 0 2px 8px rgba(23, 50, 77, 0.04);
}
.matchup-grid {display: grid; grid-template-columns: 1fr 70px 1fr; align-items: center; gap: 12px;}
.team {display: flex; align-items: center; gap: 9px; min-width: 0;}
.team.away {justify-content: flex-end; text-align: right;}
.team-name {font-weight: 700; line-height: 1.15; color: #17324d;}
.team-logo {width: 38px; height: 38px; object-fit: contain;}
.helmet-fallback {width: 38px; height: 38px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; color: white; font-size: 18px;}
.matchup-score {text-align: center; font-weight: 800; font-size: 1.05rem;}
.matchup-meta {text-align: center; color: #596b78; font-size: 0.82rem; margin-top: 5px;}
.winner {font-size: 0.78rem; font-weight: 700; color: #1b6b4c;}
.stTabs [data-baseweb="tab-list"] {gap: 8px; border-bottom: 1px solid #d5dfd5;}
.stTabs [data-baseweb="tab"] {padding: 10px 14px; border-radius: 8px 8px 0 0; color: #526574;}
.stTabs [data-baseweb="tab"][aria-selected="true"] {color: #1b6b4c;}
.stTabs [data-baseweb="tab-highlight"] {background: #1b6b4c;}
[data-testid="stBaseButton-primary"] {
    background: #1b6b4c;
    color: #ffffff;
    border-color: #1b6b4c;
}
[data-testid="stBaseButton-primary"]:hover {
    background: #15583e;
    color: #ffffff;
    border-color: #15583e;
}
@media (max-width: 520px) {
    .brand-header {gap: 12px; padding: 14px;}
    .brand-mark {flex-basis: 46px; width: 46px; height: 46px;}
    .brand-subtitle {font-size: 0.82rem;}
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<header class="brand-header">
  <div class="brand-mark">
    <svg viewBox="0 0 64 64" role="img" aria-labelledby="brand-icon-title">
      <title id="brand-icon-title">Football on a field</title>
      <rect x="1" y="1" width="62" height="62" rx="15" fill="#1b6b4c"/>
      <rect x="11" y="15" width="42" height="34" rx="2" fill="none" stroke="#e8f0e8" stroke-width="2"/>
      <path d="M32 15v34M11 32h42" stroke="#e8f0e8" stroke-width="1.5" opacity=".72"/>
      <ellipse cx="32" cy="32" rx="15" ry="7.5" transform="rotate(-38 32 32)"
        fill="#c4a04a" stroke="#ffffff" stroke-width="1.7"/>
      <path d="m22 40 20-16m-12 5 4 4m1-8 4 4m-13 8 4 4"
        fill="none" stroke="#ffffff" stroke-width="1.7" stroke-linecap="round"/>
    </svg>
  </div>
  <div>
    <p class="brand-eyebrow">2026 season · college football</p>
    <h1 class="brand-title">College Football Predictor</h1>
    <p class="brand-subtitle">Predictions, model performance, and data coverage.</p>
  </div>
</header>
""", unsafe_allow_html=True)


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
        week = row.get("week")
        kickoff = pd.to_datetime(row.get("startDate"), utc=True, errors="coerce")
        kickoff_label = kickoff.strftime("%a, %b %d · %I:%M %p UTC") if pd.notna(kickoff) else ""
        game_meta = " · ".join(
            value for value in (
                f"Week {week}" if pd.notna(week) else "",
                kickoff_label,
            ) if value
        )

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
                <div class="matchup-score">{score}<div class="matchup-meta">{html.escape(game_meta)}</div></div>
                {team_mark(away, team_assets, away=True)}
              </div>
              <div class="matchup-meta">{html.escape(prediction)}<br><span class="winner">Model pick: {html.escape(str(winner))}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

APP_STATE_VERSION = "clean-navigation-v2"
if st.session_state.get("_app_state_version") != APP_STATE_VERSION:
    for key in (
        "predictor", "validation", "postseason_results", "postseason_metrics",
        "postseason_training_games", "regular_season_review", "market_line_comparison",
    ):
        st.session_state.pop(key, None)
    st.session_state["_app_state_version"] = APP_STATE_VERSION

POSTSEASON_MODEL_VERSION = "original-baseline-v1"
if st.session_state.get("_postseason_model_version") != POSTSEASON_MODEL_VERSION:
    for key in (
        "predictor", "postseason_results", "postseason_metrics",
        "postseason_training_games",
    ):
        st.session_state.pop(key, None)
    st.session_state["_postseason_model_version"] = POSTSEASON_MODEL_VERSION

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

    tab_predictions, tab_performance, tab_data = st.tabs([
        "Predictions",
        "Performance",
        "Data",
    ])

    with tab_predictions:
        st.subheader("2026 postseason")
        st.caption(
            "Temporarily using the original baseline for bowl and CFP predictions "
            "while prior-season features are validated for postseason games."
        )
        if not postseason.empty and st.button("Generate bowl & CFP predictions", type="primary"):
            try:
                with st.spinner("Training the original baseline and generating postseason predictions..."):
                    completed_regular = regular_2026.dropna(subset=["point_spread", "total_points"])
                    if completed_regular.empty:
                        raise ValueError("No completed 2026 regular-season games are available for model training.")
                    predictor = train_predictor(
                        completed_regular,
                        include_prior_season_features=False,
                    )
                    results, metrics = evaluate_holdout(predictor, postseason)
                    st.session_state["predictor"] = predictor
                    st.session_state["postseason_results"] = results
                    st.session_state["postseason_metrics"] = metrics
                    st.session_state["postseason_training_games"] = len(completed_regular)
            except ValueError as exc:
                st.error(str(exc))

        results = st.session_state.get("postseason_results")
        if results is None:
            if postseason.empty:
                st.info("No 2026 bowl or CFP matchups are available.")
            else:
                st.info("Generate predictions to see the bowl and CFP matchups.")
        else:
            score = st.session_state.get("postseason_metrics")
            if score:
                a, b, c, d = st.columns(4)
                a.metric("Completed games", f"{score['games']}")
                b.metric("Spread MAE", f"{score['spread_mae']:.2f} pts")
                c.metric("Total MAE", f"{score['total_mae']:.2f} pts")
                d.metric("Winner accuracy", f"{score['winner_accuracy']:.1%}")

            prediction_view = results.copy()
            filters = st.columns([1, 2])
            week_values = sorted(
                pd.to_numeric(prediction_view.get("week", pd.Series(dtype=float)), errors="coerce")
                .dropna().astype(int).unique().tolist()
            )
            selected_week = filters[0].selectbox(
                "Week",
                ["All weeks", *[str(week) for week in week_values]],
                key="postseason_week_filter",
            )
            team_search = filters[1].text_input(
                "Find a team",
                placeholder="Search home or away team",
                key="postseason_team_filter",
            )
            if selected_week != "All weeks":
                prediction_view = prediction_view[
                    pd.to_numeric(prediction_view["week"], errors="coerce") == int(selected_week)
                ]
            if team_search.strip():
                team_mask = (
                    prediction_view["homeTeam"].astype(str).str.contains(
                        team_search, case=False, na=False, regex=False
                    )
                    | prediction_view["awayTeam"].astype(str).str.contains(
                        team_search, case=False, na=False, regex=False
                    )
                )
                prediction_view = prediction_view[team_mask]
            if "startDate" in prediction_view.columns:
                prediction_view = prediction_view.sort_values("startDate", na_position="last")
            if prediction_view.empty:
                st.info("No matchups match those filters.")
            else:
                st.caption(f"Showing {len(prediction_view)} of {len(results)} matchups.")
                render_postseason_cards(prediction_view, team_assets)
                with st.expander("Game data"):
                    display_cols = [
                        column for column in [
                            "week", "startDate", "homeTeam", "awayTeam",
                            "projected_home_spread", "projected_total", "predicted_winner",
                            "point_spread", "total_points",
                        ] if column in prediction_view.columns
                    ]
                    st.dataframe(prediction_view[display_cols], width="stretch", hide_index=True)

    with tab_performance:
        st.subheader("Model performance")
        st.caption("Compare production predictions with the original baseline and historical results.")
        if st.button("Run performance review", type="primary", key="run_performance_review"):
            st.session_state.pop("market_line_comparison", None)
            try:
                with st.spinner("Running walk-forward validation and the 2026 head-to-head..."):
                    validation = chronological_validation(historical)
                    completed_historical = historical.dropna(subset=["point_spread", "total_points"])
                    if completed_historical.empty:
                        raise ValueError("No completed 2020–2025 games are available for model training.")
                    baseline_predictor = train_predictor(
                        completed_historical,
                        include_prior_season_features=False,
                    )
                    _, baseline_metrics = evaluate_holdout(baseline_predictor, regular_2026)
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
                    st.session_state["validation"] = validation
                    st.session_state["regular_season_review"] = {
                        "results": results,
                        "metrics": metrics,
                        "baseline_metrics": baseline_metrics,
                        "weekly": weekly,
                        "training_games": len(completed_historical),
                    }
            except ValueError as exc:
                st.error(str(exc))

        validation = st.session_state.get("validation")
        regular_review = st.session_state.get("regular_season_review")
        if validation is None and regular_review is None:
            st.info("Run the review to see walk-forward and 2026 results.")

        if validation is not None:
            st.markdown("#### Historical walk-forward")
            a, b, c = st.columns(3)
            a.metric("Latest season spread MAE", f"{validation['spread_mae']:.2f} pts")
            b.metric("Latest season total MAE", f"{validation['total_mae']:.2f} pts")
            c.metric("Latest season winner accuracy", f"{validation['winner_accuracy']:.1%}")
            with st.expander("Season-by-season comparison"):
                comparison_rows = []
                for label, key, average_key in (
                    ("Original baseline", "walk_forward", "walk_forward_average"),
                    (
                        "Production (prior-season features)",
                        "prior_season_walk_forward",
                        "prior_season_walk_forward_average",
                    ),
                ):
                    for row in validation[key]:
                        comparison_rows.append({
                            "model": label,
                            "season": row["season"],
                            "games": row["games"],
                            "spread_mae": row["spread_mae"],
                            "total_mae": row["total_mae"],
                            "winner_accuracy": row["winner_accuracy"],
                        })
                    average = validation[average_key]
                    comparison_rows.append({
                        "model": f"{label} (all folds)",
                        "season": "weighted average",
                        "games": sum(row["games"] for row in validation[key]),
                        "spread_mae": average["spread_mae"],
                        "total_mae": average["total_mae"],
                        "winner_accuracy": average["winner_accuracy"],
                    })
                st.dataframe(pd.DataFrame(comparison_rows), width="stretch", hide_index=True)

        if regular_review is not None:
            st.markdown("#### 2026 regular-season holdout")
            score = regular_review["metrics"]
            baseline_score = regular_review["baseline_metrics"]
            st.caption(
                f"Both models trained on {regular_review['training_games']:,} completed 2020–2025 games. "
                "The 2026 comparison is exploratory; 2027 will be a cleaner prospective test."
            )
            st.dataframe(pd.DataFrame([
                {
                    "model": "Original baseline",
                    "games": baseline_score["games"],
                    "spread_mae": f"{baseline_score['spread_mae']:.2f}",
                    "total_mae": f"{baseline_score['total_mae']:.2f}",
                    "winner_accuracy": f"{baseline_score['winner_accuracy']:.1%}",
                },
                {
                    "model": "Production (prior-season features)",
                    "games": score["games"],
                    "spread_mae": f"{score['spread_mae']:.2f}",
                    "total_mae": f"{score['total_mae']:.2f}",
                    "winner_accuracy": f"{score['winner_accuracy']:.1%}",
                },
            ]), width="stretch", hide_index=True)
            with st.expander("Weekly results"):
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
                with st.expander("Largest misses and per-game results"):
                    st.dataframe(
                        completed_results.nlargest(20, "largest_error")[detail_columns].round(2),
                        width="stretch",
                        hide_index=True,
                    )
                    st.download_button(
                        "Download per-game results",
                        data=completed_results[detail_columns].to_csv(index=False).encode("utf-8"),
                        file_name="2026_regular_season_predictions_vs_actuals.csv",
                        mime="text/csv",
                    )

                st.markdown("#### Archived market comparison")
                st.caption("CFBD archived bookmaker medians are a proxy, not verified closing lines.")
                if st.button("Compare with CFBD market lines", key="compare_2026_market_lines"):
                    st.session_state.pop("market_line_comparison", None)
                    try:
                        with st.spinner("Loading archived lines and matching games by ID..."):
                            market_lines = fetch_market_lines(2026, get_cfbd_api_key())
                            matched, market_metrics = compare_market_lines(completed_results, market_lines)
                            st.session_state["market_line_comparison"] = {
                                "results": matched,
                                "metrics": market_metrics,
                            }
                    except (CFBDConfigError, requests.exceptions.RequestException, RuntimeError, ValueError) as exc:
                        st.error(f"Could not compare market lines: {exc}")

                market_comparison = st.session_state.get("market_line_comparison")
                if market_comparison:
                    spread = market_comparison["metrics"]["spread"]
                    total = market_comparison["metrics"]["total"]
                    st.caption(
                        f"Coverage: spread {spread['games']}/{len(completed_results)}, "
                        f"total {total['games']}/{len(completed_results)} games."
                    )
                    st.dataframe(pd.DataFrame([
                        {
                            "market": "Spread",
                            "games": spread["games"],
                            "production_mae": (
                                f"{spread['model_mae']:.2f}" if spread["model_mae"] is not None else "—"
                            ),
                            "CFBD_median_mae": (
                                f"{spread['market_mae']:.2f}" if spread["market_mae"] is not None else "—"
                            ),
                        },
                        {
                            "market": "Total",
                            "games": total["games"],
                            "production_mae": (
                                f"{total['model_mae']:.2f}" if total["model_mae"] is not None else "—"
                            ),
                            "CFBD_median_mae": (
                                f"{total['market_mae']:.2f}" if total["market_mae"] is not None else "—"
                            ),
                        },
                    ]), width="stretch", hide_index=True)
                    market_columns = [
                        column for column in [
                            "week", "startDate", "homeTeam", "awayTeam",
                            "predicted_home_margin", "market_home_margin", "point_spread",
                            "projected_total", "market_total", "total_points",
                            "spread_provider_count", "total_provider_count",
                        ] if column in market_comparison["results"].columns
                    ]
                    with st.expander("Matched market lines"):
                        available = market_comparison["results"].dropna(
                            subset=["market_home_margin", "market_total"],
                            how="all",
                        )
                        st.dataframe(available[market_columns].round(2), width="stretch", hide_index=True)
                        st.download_button(
                            "Download matched market lines",
                            data=available[market_columns].to_csv(index=False).encode("utf-8"),
                            file_name="2026_regular_season_market_line_comparison.csv",
                            mime="text/csv",
                        )

    with tab_data:
        st.subheader("Data & model")
        col1, col2, col3 = st.columns(3)
        col1.metric("Historical games", f"{historical_summary['games']:,}")
        col2.metric("2026 regular season", f"{regular_summary['completed']:,} completed")
        col3.metric("2026 postseason matchups", f"{postseason_summary['games']:,}")
        st.caption("CFBD data is cached for up to 24 hours.")
        if st.button("Refresh CFBD data"):
            st.cache_data.clear()
            for key in (
                "predictor", "validation", "postseason_results", "postseason_metrics",
                "postseason_training_games", "regular_season_review", "market_line_comparison",
            ):
                st.session_state.pop(key, None)
            st.rerun()
        with st.expander("Data coverage"):
            st.dataframe(pd.DataFrame([
                {"split": "Historical data (2020–2025)", **historical_summary},
                {"split": "2026 regular season", **regular_summary},
                {"split": "2026 bowls and CFP", **postseason_summary},
            ]), width="stretch", hide_index=True)
        with st.expander("Model notes"):
            st.markdown(
                "- Production uses current-season form and weighted results from up to three prior seasons.\n"
                "- Bowl and CFP predictions temporarily use the original baseline without prior-season features, pending postseason-specific validation.\n"
                "- Sportsbook lines are used only for evaluation, never as prediction inputs.\n"
                "- Postseason outcomes do not update team form or train the postseason model.\n"
                "- Conference championship games are excluded from the postseason holdout.\n"
                "- Transfer and opt-out adjustments are not included."
            )

except CFBDConfigError as exc:
    st.error(str(exc))
    st.info("Add CFBD_API_KEY to Streamlit secrets or an environment variable.")
except requests.exceptions.RequestException as exc:
    st.error(f"CFBD request failed: {exc}")
