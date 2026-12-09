from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def build_matchup_features(games: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-safe rolling team features for completed regular-season games.

    For each team, only games before the current game are included. The helper
    creates rolling averages for points scored, points allowed, margin, and wins.
    """
    required = {"season", "week", "homeTeam", "awayTeam", "home_team_key", "away_team_key"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"Missing required game columns: {sorted(missing)}")

    if not {"homePoints", "awayPoints"}.issubset(games.columns):
        raise ValueError("Games must include homePoints and awayPoints")

    frame = games.copy()
    frame["_start_order"] = pd.to_datetime(
        frame["start_date"] if "start_date" in frame else pd.NaT,
        utc=True,
        errors="coerce",
    )
    frame["_row_order"] = frame.groupby(["season", "week"]).cumcount()
    frame = frame.sort_values(["season", "week", "_start_order", "_row_order"])

    frame["home_points"] = pd.to_numeric(frame["homePoints"], errors="coerce")
    frame["away_points"] = pd.to_numeric(frame["awayPoints"], errors="coerce")

    team_games = []
    for side in ("home", "away"):
        team = pd.DataFrame(
            {
                "season": frame["season"],
                "week": frame["week"],
                "start_order": frame["_start_order"],
                "row_order": frame["_row_order"],
                "game_id": frame["id"],
                "team_key": frame[f"{side}_team_key"],
                "points_for": frame[f"{side}_points"],
                "points_against": frame[f"{('away' if side == 'home' else 'home')}_points"],
                "is_win": (
                    frame[f"{side}_points"] > frame[f"{('away' if side == 'home' else 'home')}_points"]
                ).astype("float") if side in ("home", "away") else None,
            }
        )
        team_games.append(team)

    team_history = pd.concat(team_games, ignore_index=True)
    team_history = team_history.dropna(subset=["team_key", "points_for", "points_against"])
    team_history = team_history.sort_values(["season", "week", "start_order", "row_order"])

    rolling = team_history.groupby(["season", "team_key"])[
        ["points_for", "points_against", "is_win"]
    ].expanding().mean()
    rolling = rolling.reset_index(level=[0, 1], drop=True)
    rolling.columns = ["pregame_points_for", "pregame_points_against", "pregame_win_rate"]

    team_history = team_history.reset_index(drop=True)
    for column in rolling.columns:
        team_history[column] = rolling[column].shift(1)

    team_history["pregame_margin"] = (
        team_history["pregame_points_for"] - team_history["pregame_points_against"]
    )

    home = team_history[team_history["team_key"].isin(frame["home_team_key"])].copy()

    home_history = team_history[team_history["team_key"].notna()].copy()
    home_history = home_history.merge(
        frame[["id", "home_team_key"]].rename(columns={"home_team_key": "team_key", "id": "game_id"}),
        on=["game_id", "team_key"],
        how="inner",
    )
    home_history = home_history.add_suffix("_home")
    home_history.rename(columns={"game_id_home": "id"}, inplace=True)

    away_frame = frame[["id", "away_team_key"]].rename(columns={"away_team_key": "team_key"})
    away_history = team_history.merge(away_frame, on=["team_key", "game_id"], how="inner")
    away_history = away_history.add_suffix("_away")
    away_history.rename(columns={"game_id_away": "id"}, inplace=True)

    feature_columns = [
        "pregame_points_for",
        "pregame_points_against",
        "pregame_win_rate",
        "pregame_margin",
    ]

    feature_frame = frame.copy()
    for column in feature_columns:
        feature_frame[f"home_{column}"] = home_history.set_index("id")[f"{column}_home"] if False else pd.NA
        feature_frame[f"away_{column}"] = pd.NA

    home_lookup = home_history.drop_duplicates("id").set_index("id")
    away_lookup = away_history.drop_duplicates("id").set_index("id")
    for column in feature_columns:
        feature_frame[f"home_{column}"] = feature_frame["id"].map(
            home_lookup[f"{column}_home"]
        )
        feature_frame[f"away_{column}"] = feature_frame["id"].map(
            away_lookup[f"{column}_away"]
        )

    feature_frame["home_win"] = (
        feature_frame["home_points"] > feature_frame["away_points"]
    ).astype("float")
    feature_frame["point_spread"] = (
        feature_frame["home_points"] - feature_frame["away_points"]
    )

    feature_frame = feature_frame.dropna(subset=["home_win", "point_spread"])
    return feature_frame
