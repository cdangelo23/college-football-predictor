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
    "home_pregame_elo",
    "away_pregame_elo",
    "pregame_elo_difference",
]

ELO_WARMUP_GAMES = 3


def build_matchup_features(games: pd.DataFrame) -> pd.DataFrame:
    """Build chronological pregame features with Elo tracked but gated for warm-up games."""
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
    frame["_kickoff"] = pd.to_datetime(frame[date_col], utc=True, errors="coerce") if date_col in frame.columns else pd.NaT
    frame["_original_order"] = range(len(frame))
    frame = frame.sort_values(["season", "week", "_kickoff", "_original_order"], na_position="last").reset_index(drop=True)
    frame["_date_key"] = frame["_kickoff"].dt.strftime("%Y-%m-%d").fillna("unknown")

    history: dict[tuple[Any, str], list[tuple[float, float, float]]] = defaultdict(list)
    elo: dict[tuple[Any, str], float] = {}
    feature_records: dict[Any, dict[str, float]] = {}

    for (season, _week, _date), day in frame.groupby(["season", "week", "_date_key"], sort=False, dropna=False):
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

            home_team = str(row.home_team_key)
            away_team = str(row.away_team_key)
            home_games = len(history[(season, home_team)])
            away_games = len(history[(season, away_team)])

            if home_games >= ELO_WARMUP_GAMES:
                record["home_pregame_elo"] = elo.get((season, home_team), 1500.0)
            else:
                record["home_pregame_elo"] = float("nan")

            if away_games >= ELO_WARMUP_GAMES:
                record["away_pregame_elo"] = elo.get((season, away_team), 1500.0)
            else:
                record["away_pregame_elo"] = float("nan")

            home_usable = home_games >= ELO_WARMUP_GAMES
            away_usable = away_games >= ELO_WARMUP_GAMES
            if home_usable and away_usable:
                record["pregame_elo_difference"] = (
                    record["home_pregame_elo"] - record["away_pregame_elo"] + 35.0
                )
            else:
                record["pregame_elo_difference"] = float("nan")

            feature_records[row.id] = record

            home_points = getattr(row, "_home_points")
            away_points = getattr(row, "_away_points")
            if pd.notna(home_points) and pd.notna(away_points):
                home_elo = elo.get((season, home_team), 1500.0)
                away_elo = elo.get((season, away_team), 1500.0)
                home_margin = float(home_points - away_points)
                expected_home = 1.0 / (1.0 + 10.0 ** ((away_elo - (home_elo + 35.0)) / 400.0))
                actual_home = 1.0 if home_margin > 0 else 0.0 if home_margin < 0 else 0.5
                margin_multiplier = max(1.0, abs(home_margin) ** 0.8 / 10.0)
                elo_change = 20.0 * margin_multiplier * (actual_home - expected_home)
                pending_updates.extend([
                    (season, home_team, float(home_points), float(away_points), float(home_margin > 0), elo_change),
                    (season, away_team, float(away_points), float(home_points), float(home_margin < 0), -elo_change),
                ])

        for season_key, team, scored, allowed, won, elo_change in pending_updates:
            history[(season_key, team)].append((scored, allowed, won))
            elo[(season_key, team)] = elo.get((season_key, team), 1500.0) + elo_change

    for column in FEATURE_COLUMNS:
        frame[column] = frame["id"].map({game_id: values[column] for game_id, values in feature_records.items()})

    has_result = frame["_home_points"].notna() & frame["_away_points"].notna()
    frame["home_win"] = (frame["_home_points"] > frame["_away_points"]).where(has_result)
    frame["point_spread"] = (frame["_home_points"] - frame["_away_points"]).where(has_result)
    frame["total_points"] = (frame["_home_points"] + frame["_away_points"]).where(has_result)
    return frame.drop(columns=["_home_points", "_away_points", "_kickoff", "_date_key", "_original_order"], errors="ignore")
