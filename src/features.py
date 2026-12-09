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
    """Build pregame-only team form features for completed or upcoming games.

    A team's rolling summaries are updated only after the kickoff-date group is
    processed, preventing a game from using its own result or another same-day
    result. Histories reset each season; the model handles the resulting early-
    season missing values with training-set medians.
    """
    required = {"id", "season", "week", "home_team_key", "away_team_key"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"Missing required game columns: {sorted(missing)}")
    if not {"homePoints", "awayPoints"}.issubset(games.columns):
        raise ValueError("Games must include homePoints and awayPoints")

    frame = games.copy().reset_index(drop=True)
    frame["_home_points"] = pd.to_numeric(frame["homePoints"], errors="coerce")
    frame["_away_points"] = pd.to_numeric(frame["awayPoints"], errors="coerce")
    date_col = "start_date" if "start_date" in frame.columns else "startDate"
    if date_col in frame.columns:
        frame["_kickoff"] = pd.to_datetime(frame[date_col], utc=True, errors="coerce")
    else:
        frame["_kickoff"] = pd.NaT
    frame["_original_order"] = range(len(frame))
    frame = frame.sort_values(
        ["season", "week", "_kickoff", "_original_order"], na_position="last"
    ).reset_index(drop=True)

    # Each stored item is a completed game result from the team's current season.
    history: dict[tuple[Any, str], list[tuple[float, float, float]]] = defaultdict(list)
    feature_records: dict[Any, dict[str, float]] = {}

    # Group by season, week, and kickoff date. If kickoff is unknown, the whole
    # week is one group so row order cannot leak another same-week result.
    frame["_date_key"] = frame["_kickoff"].dt.strftime("%Y-%m-%d").fillna("unknown")
    for (season, week, _date), day in frame.groupby(
        ["season", "week", "_date_key"], sort=False, dropna=False
    ):
        pending_updates = []
        for row in day.itertuples(index=False):
            record: dict[str, float] = {}
            for side in ("home", "away"):
                team_key = getattr(row, f"{side}_team_key")
                prior = history[(season, str(team_key))] if pd.notna(team_key) else []
                prefix = f"{side}_pregame_"
                if prior:
                    record[prefix + "points_for"] = sum(x[0] for x in prior) / len(prior)
                    record[prefix + "points_against"] = sum(x[1] for x in prior) / len(prior)
                    record[prefix + "win_rate"] = sum(x[2] for x in prior) / len(prior)
                    record[prefix + "margin"] = record[prefix + "points_for"] - record[prefix + "points_against"]
                else:
                    for suffix in ("points_for", "points_against", "win_rate", "margin"):
                        record[prefix + suffix] = float("nan")

            feature_records[row.id] = record
            home_points = getattr(row, "_home_points")
            away_points = getattr(row, "_away_points")
            if pd.notna(home_points) and pd.notna(away_points):
                pending_updates.append(
                    (season, str(row.home_team_key), float(home_points), float(away_points), float(home_points > away_points))
                )
                pending_updates.append(
                    (season, str(row.away_team_key), float(away_points), float(home_points), float(away_points > home_points))
                )

        for season_key, team, scored, allowed, won in pending_updates:
            history[(season_key, team)].append((scored, allowed, won))

    for column in FEATURE_COLUMNS:
        frame[column] = frame["id"].map(
            {game_id: values[column] for game_id, values in feature_records.items()}
        )
    frame["home_win"] = (frame["_home_points"] > frame["_away_points"]).where(
        frame["_home_points"].notna() & frame["_away_points"].notna()
    )
    frame["point_spread"] = frame["_home_points"] - frame["_away_points"]
    frame["total_points"] = frame["_home_points"] + frame["_away_points"]
    return frame.drop(columns=["_home_points", "_away_points", "_kickoff", "_date_key", "_original_order"], errors="ignore")
