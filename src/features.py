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


def build_matchup_features(games: pd.DataFrame) -> pd.DataFrame:
    """Build chronological, pregame-only team-form features."""
    required = {"id", "season", "week", "home_team_key", "away_team_key"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"Missing required game columns: {sorted(missing)}")
    if not {"homePoints", "awayPoints"}.issubset(games.columns):
        raise ValueError("Games must include homePoints and awayPoints")

    frame = games.copy().reset_index(drop=True)
    # Avoid leading underscores: pandas renames those in itertuples().
    frame["home_points_numeric"] = pd.to_numeric(frame["homePoints"], errors="coerce")
    frame["away_points_numeric"] = pd.to_numeric(frame["awayPoints"], errors="coerce")
    date_col = "start_date" if "start_date" in frame.columns else "startDate"
    frame["_kickoff"] = (
        pd.to_datetime(frame[date_col], utc=True, errors="coerce")
        if date_col in frame.columns
        else pd.NaT
    )
    frame["_original_order"] = range(len(frame))
    frame = frame.sort_values(
        ["season", "week", "_kickoff", "_original_order"], na_position="last"
    ).reset_index(drop=True)
    frame["_date_key"] = frame["_kickoff"].dt.strftime("%Y-%m-%d").fillna("unknown")

    history: dict[tuple[Any, str], list[tuple[float, float, float]]] = defaultdict(list)
    feature_records: dict[Any, dict[str, float]] = {}

    groups = frame.groupby(["season", "week", "_date_key"], sort=False, dropna=False)
    for (season, _week, _date), day in groups:
        pending_updates = []
        for row in day.itertuples(index=False):
            record: dict[str, float] = {}
            for side in ("home", "away"):
                team_key = getattr(row, f"{side}_team_key")
                team_history = history[(season, str(team_key))] if pd.notna(team_key) else []
                prefix = f"{side}_pregame_"
                if team_history:
                    record[prefix + "points_for"] = sum(x[0] for x in team_history) / len(team_history)
                    record[prefix + "points_against"] = sum(x[1] for x in team_history) / len(team_history)
                    record[prefix + "win_rate"] = sum(x[2] for x in team_history) / len(team_history)
                    record[prefix + "margin"] = record[prefix + "points_for"] - record[prefix + "points_against"]
                else:
                    for suffix in ("points_for", "points_against", "win_rate", "margin"):
                        record[prefix + suffix] = float("nan")

            feature_records[row.id] = record
            home_points = row.home_points_numeric
            away_points = row.away_points_numeric
            if pd.notna(home_points) and pd.notna(away_points):
                margin = float(home_points - away_points)
                home_team = str(row.home_team_key)
                away_team = str(row.away_team_key)
                pending_updates.extend([
                    (season, home_team, float(home_points), float(away_points), float(margin > 0)),
                    (season, away_team, float(away_points), float(home_points), float(margin < 0)),
                ])

        # Apply results only after every game in this group got pregame features.
        for season_key, team, scored, allowed, won in pending_updates:
            history[(season_key, team)].append((scored, allowed, won))

    mapped_features = {
        column: {game_id: values[column] for game_id, values in feature_records.items()}
        for column in FEATURE_COLUMNS
    }
    for column in FEATURE_COLUMNS:
        frame[column] = frame["id"].map(mapped_features[column])

    has_result = frame["home_points_numeric"].notna() & frame["away_points_numeric"].notna()
    frame["home_win"] = (frame["home_points_numeric"] > frame["away_points_numeric"]).where(has_result)
    frame["point_spread"] = (frame["home_points_numeric"] - frame["away_points_numeric"]).where(has_result)
    frame["total_points"] = (frame["home_points_numeric"] + frame["away_points_numeric"]).where(has_result)
    return frame.drop(
        columns=["home_points_numeric", "away_points_numeric", "_kickoff", "_date_key", "_original_order"],
        errors="ignore",
    )
