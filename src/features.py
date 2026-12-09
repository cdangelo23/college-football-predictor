from __future__ import annotations

import pandas as pd


def build_matchup_features(games: pd.DataFrame) -> pd.DataFrame:
    """Add pregame-only rolling team features to completed regular-season games."""
    required = {
        "id",
        "season",
        "week",
        "home_team_key",
        "away_team_key",
        "homePoints",
        "awayPoints",
    }
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"Missing required game columns: {sorted(missing)}")

    frame = games.copy()
    frame["home_points"] = pd.to_numeric(frame["homePoints"], errors="coerce")
    frame["away_points"] = pd.to_numeric(frame["awayPoints"], errors="coerce")
    frame = frame.dropna(subset=["home_points", "away_points"])

    if "startDate" in frame.columns:
        frame["_start_order"] = pd.to_datetime(frame["startDate"], utc=True, errors="coerce")
    else:
        frame["_start_order"] = pd.NaT

    frame["_row_order"] = frame.groupby(["season", "week"], dropna=False).cumcount()
    frame = frame.sort_values(["season", "week", "_start_order", "_row_order"])

    team_rows = []
    for side, opponent_side in (("home", "away"), ("away", "home")):
        team_rows.append(
            pd.DataFrame(
                {
                    "game_id": frame["id"].astype("Int64"),
                    "season": frame["season"],
                    "week": frame["week"],
                    "start_order": frame["_start_order"],
                    "row_order": frame["_row_order"],
                    "team_key": frame[f"{side}_team_key"],
                    "points_for": frame[f"{side}_points"],
                    "points_against": frame[f"{opponent_side}_points"],
                    "is_win": (
                        frame[f"{side}_points"] > frame[f"{opponent_side}_points"]
                    ).astype(float),
                }
            )
        )

    history = pd.concat(team_rows, ignore_index=True)
    history = history.sort_values(["season", "week", "start_order", "row_order"])

    metric_columns = ["points_for", "points_against", "is_win"]
    for column in metric_columns:
        history[f"rolling_{column}"] = (
            history.groupby(["season", "team_key"])[column]
            .transform(lambda values: values.shift(1).expanding().mean())
        )

    history["rolling_margin"] = (
        history["rolling_points_for"] - history["rolling_points_against"]
    )

    feature_names = {
        "pregame_points_for": "rolling_points_for",
        "pregame_points_against": "rolling_points_against",
        "pregame_win_rate": "rolling_is_win",
        "pregame_margin": "rolling_margin",
    }

    home_history = history.merge(
        frame[["id", "home_team_key"]].rename(
            columns={"id": "game_id", "home_team_key": "team_key"}
        ),
        on=["game_id", "team_key"],
        how="inner",
    )
    away_history = history.merge(
        frame[["id", "away_team_key"]].rename(
            columns={"id": "game_id", "away_team_key": "team_key"}
        ),
        on=["game_id", "team_key"],
        how="inner",
    )

    result = frame.copy()
    for feature_name, rolling_name in feature_names.items():
        home_lookup = home_history.drop_duplicates("game_id").set_index("game_id")[rolling_name]
        away_lookup = away_history.drop_duplicates("game_id").set_index("game_id")[rolling_name]
        result[f"home_{feature_name}"] = result["id"].map(home_lookup)
        result[f"away_{feature_name}"] = result["id"].map(away_lookup)

    result["home_win"] = (result["home_points"] > result["away_points"]).astype(float)
    result["point_spread"] = result["home_points"] - result["away_points"]

    return result
