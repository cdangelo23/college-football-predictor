from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd

FEATURE_COLUMNS = [
    "home_pregame_points_for",
    "home_pregame_points_against",
    "home_pregame_win_rate",
    "home_pregame_margin",
    "away_pregame_points_for",
    "away_pregame_points_against",
    "away_pregame_win_rate",
    "away_pregame_margin",
]
PRIOR_SEASON_FEATURE_COLUMNS = [
    "home_prior_points_for",
    "home_prior_points_against",
    "home_prior_win_rate",
    "home_prior_margin",
    "away_prior_points_for",
    "away_prior_points_against",
    "away_prior_win_rate",
    "away_prior_margin",
]
SPREAD_ONLY_FEATURE_COLUMNS = [
    "home_team_home_advantage",
    "away_team_home_advantage",
    "neutral_site",
    "home_pregame_opponent_adjusted_margin",
    "away_pregame_opponent_adjusted_margin",
]
OPPONENT_ADJUSTED_FEATURE_COLUMNS = [
    "home_pregame_opponent_adjusted_margin",
    "away_pregame_opponent_adjusted_margin",
]
SPREAD_FEATURE_COLUMNS = FEATURE_COLUMNS + SPREAD_ONLY_FEATURE_COLUMNS


def _neutral_site_flag(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return 1.0
    if normalized in {"false", "0", "no"}:
        return 0.0
    return float("nan")


def build_matchup_features(
    games: pd.DataFrame,
    *,
    exclude_neutral_from_home_advantage: bool = False,
) -> pd.DataFrame:
    """Build pregame team form plus recency-weighted priors from up to three prior seasons."""
    required = {"id", "season", "week", "home_team_key", "away_team_key"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"Missing required game columns: {sorted(missing)}")
    if not {"homePoints", "awayPoints"}.issubset(games.columns):
        raise ValueError("Games must include homePoints and awayPoints")

    frame = games.copy().reset_index(drop=True)
    frame["home_points_numeric"] = pd.to_numeric(frame["homePoints"], errors="coerce")
    frame["away_points_numeric"] = pd.to_numeric(frame["awayPoints"], errors="coerce")
    neutral_site = frame.get("neutralSite", pd.Series(pd.NA, index=frame.index))
    frame["neutral_site"] = neutral_site.map(_neutral_site_flag)
    date_col = "start_date" if "start_date" in frame.columns else "startDate"
    frame["_kickoff"] = (
        pd.to_datetime(frame[date_col], utc=True, errors="coerce")
        if date_col in frame.columns else pd.NaT
    )
    frame["_season_year"] = pd.to_numeric(frame["season"], errors="coerce")
    frame["_original_order"] = range(len(frame))
    frame = frame.sort_values(
        ["season", "week", "_kickoff", "_original_order"], na_position="last"
    ).reset_index(drop=True)
    frame["_date_key"] = frame["_kickoff"].dt.strftime("%Y-%m-%d").fillna("unknown")

    # PF, PA, win flag, team-perspective margin, and venue class.
    history: dict[tuple[Any, str], list[tuple[float, float, float, float, str, float]]] = defaultdict(list)
    feature_records: dict[Any, dict[str, float]] = {}
    prior_history: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    prior_feature_records: dict[Any, dict[str, float]] = {}

    for season_year, season_games in frame.groupby("_season_year", sort=True, dropna=True):
        year = int(season_year)
        season_rows = list(season_games.itertuples(index=False))
        for row in season_rows:
            record: dict[str, float] = {}
            for side in ("home", "away"):
                team_key = getattr(row, f"{side}_team_key")
                team_history = (
                    [
                        entry for entry in prior_history[str(team_key)]
                        if 0 < year - entry[0] <= 3
                    ]
                    if pd.notna(team_key) else []
                )
                prefix = f"{side}_prior_"
                if team_history:
                    weights = [0.5 ** (year - entry[0] - 1) for entry in team_history]
                    weight_total = sum(weights)
                    for offset, suffix in enumerate(
                        ("points_for", "points_against", "win_rate", "margin"), start=1
                    ):
                        record[prefix + suffix] = sum(
                            entry[offset] * weight
                            for entry, weight in zip(team_history, weights)
                        ) / weight_total
                else:
                    for suffix in ("points_for", "points_against", "win_rate", "margin"):
                        record[prefix + suffix] = float("nan")
            prior_feature_records[row.id] = record

        # A season's results become priors only for later seasons.
        for row in season_rows:
            home_points, away_points = row.home_points_numeric, row.away_points_numeric
            if pd.isna(home_points) or pd.isna(away_points):
                continue
            margin = float(home_points - away_points)
            for team_key, points_for, points_against, won, team_margin in (
                (
                    row.home_team_key, float(home_points), float(away_points),
                    float(margin > 0), margin,
                ),
                (
                    row.away_team_key, float(away_points), float(home_points),
                    float(margin < 0), -margin,
                ),
            ):
                if pd.notna(team_key):
                    prior_history[str(team_key)].append(
                        (year, points_for, points_against, won, team_margin)
                    )

    groups = frame.groupby(["season", "week", "_date_key"], sort=False, dropna=False)
    for (season, _week, _date), day in groups:
        pending_updates = []
        for row in day.itertuples(index=False):
            record: dict[str, float] = {"neutral_site": row.neutral_site}
            for side in ("home", "away"):
                team_key = getattr(row, f"{side}_team_key")
                team_history = history[(season, str(team_key))] if pd.notna(team_key) else []
                prefix = f"{side}_pregame_"
                if team_history:
                    record[prefix + "points_for"] = sum(x[0] for x in team_history) / len(team_history)
                    record[prefix + "points_against"] = sum(x[1] for x in team_history) / len(team_history)
                    record[prefix + "win_rate"] = sum(x[2] for x in team_history) / len(team_history)
                    record[prefix + "margin"] = record[prefix + "points_for"] - record[prefix + "points_against"]
                    record[f"{side}_pregame_opponent_adjusted_margin"] = (
                        sum(x[5] for x in team_history) / len(team_history)
                    )
                    home_margins = [x[3] for x in team_history if x[4] == "home"]
                    away_margins = [x[3] for x in team_history if x[4] == "away"]
                    record[f"{side}_team_home_advantage"] = (
                        sum(home_margins) / len(home_margins) - sum(away_margins) / len(away_margins)
                        if home_margins and away_margins else float("nan")
                    )
                else:
                    for suffix in ("points_for", "points_against", "win_rate", "margin"):
                        record[prefix + suffix] = float("nan")
                    record[f"{side}_pregame_opponent_adjusted_margin"] = float("nan")
                    record[f"{side}_team_home_advantage"] = float("nan")

            feature_records[row.id] = record
            home_points, away_points = row.home_points_numeric, row.away_points_numeric
            if pd.notna(home_points) and pd.notna(away_points):
                margin = float(home_points - away_points)
                home_team, away_team = str(row.home_team_key), str(row.away_team_key)
                neutral_flag = row.neutral_site if exclude_neutral_from_home_advantage else 0.0
                home_venue = "neutral" if neutral_flag == 1 else "home" if neutral_flag == 0 else "unknown"
                away_venue = "neutral" if neutral_flag == 1 else "away" if neutral_flag == 0 else "unknown"
                home_history = history[(season, home_team)]
                away_history = history[(season, away_team)]
                home_opponent_adjusted_margin = margin - (
                    sum(x[3] for x in away_history) / len(away_history) if away_history else 0.0
                )
                away_opponent_adjusted_margin = -margin - (
                    sum(x[3] for x in home_history) / len(home_history) if home_history else 0.0
                )
                pending_updates.extend([
                    (
                        season, home_team, float(home_points), float(away_points),
                        float(margin > 0), margin, home_venue, home_opponent_adjusted_margin,
                    ),
                    (
                        season, away_team, float(away_points), float(home_points),
                        float(margin < 0), -margin, away_venue, away_opponent_adjusted_margin,
                    ),
                ])
        # Same-day games do not inform one another.
        for season_key, team, scored, allowed, won, team_margin, venue, adjusted_margin in pending_updates:
            history[(season_key, team)].append((scored, allowed, won, team_margin, venue, adjusted_margin))

    all_features = FEATURE_COLUMNS + SPREAD_ONLY_FEATURE_COLUMNS
    mapped = {column: {game_id: values[column] for game_id, values in feature_records.items()} for column in all_features}
    for column in all_features:
        frame[column] = frame["id"].map(mapped[column])
    prior_mapped = {
        column: {
            game_id: values[column]
            for game_id, values in prior_feature_records.items()
        }
        for column in PRIOR_SEASON_FEATURE_COLUMNS
    }
    for column in PRIOR_SEASON_FEATURE_COLUMNS:
        frame[column] = frame["id"].map(prior_mapped[column])

    has_result = frame["home_points_numeric"].notna() & frame["away_points_numeric"].notna()
    frame["home_win"] = (frame["home_points_numeric"] > frame["away_points_numeric"]).where(has_result)
    frame["point_spread"] = (frame["home_points_numeric"] - frame["away_points_numeric"]).where(has_result)
    frame["total_points"] = (frame["home_points_numeric"] + frame["away_points_numeric"]).where(has_result)
    return frame.drop(
        columns=[
            "home_points_numeric", "away_points_numeric", "_kickoff",
            "_season_year", "_date_key", "_original_order",
        ],
        errors="ignore",
    )


def build_frozen_postseason_features(
    regular_games: pd.DataFrame,
    postseason_games: pd.DataFrame,
    prior_seasons: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Use prior- and regular-season history for postseason features; postseason scores never update form."""
    schedule = postseason_games.copy()
    schedule["homePoints"] = pd.NA
    schedule["awayPoints"] = pd.NA
    frames = [regular_games, schedule]
    if prior_seasons is not None and not prior_seasons.empty:
        frames.insert(0, prior_seasons)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    featured = build_matchup_features(combined)
    postseason_ids = set(postseason_games["id"])
    return featured[featured["id"].isin(postseason_ids)].copy()
