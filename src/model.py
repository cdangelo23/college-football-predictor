from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline

from .features import FEATURE_COLUMNS

TARGETS = {"spread": "point_spread", "total": "total_points"}
ELO_FEATURE_COLUMNS = ["home_pregame_elo", "away_pregame_elo", "pregame_elo_difference"]
BASE_FEATURE_COLUMNS = [column for column in FEATURE_COLUMNS if column not in ELO_FEATURE_COLUMNS]
SCORE_KEYS = ("spread_mae", "spread_rmse", "total_mae", "total_rmse", "winner_accuracy")


@dataclass
class Predictor:
    spread_model: object
    total_model: object
    feature_columns: list[str]

    def predict(self, games: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns) - set(games.columns)
        if missing:
            raise ValueError(f"Missing model features: {sorted(missing)}")
        x = games[self.feature_columns]
        spread = self.spread_model.predict(x)
        total = self.total_model.predict(x)
        result = pd.DataFrame(index=games.index)
        result["predicted_home_margin"] = spread
        result["projected_home_spread"] = -spread
        result["projected_total"] = total
        result["predicted_winner"] = np.where(spread > 0, "Home", np.where(spread < 0, "Away", "Pick'em"))
        result["projected_home_score"] = (total + spread) / 2
        result["projected_away_score"] = (total - spread) / 2
        return result


def _regressor() -> object:
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=150,
            learning_rate=0.06,
            l2_regularization=1.0,
            random_state=23,
        ),
    )


def train_predictor(training_games: pd.DataFrame, use_elo: bool = True) -> Predictor:
    feature_columns = FEATURE_COLUMNS if use_elo else BASE_FEATURE_COLUMNS
    required = set(feature_columns) | set(TARGETS.values()) | {"season"}
    missing = required - set(training_games.columns)
    if missing:
        raise ValueError(f"Training data missing columns: {sorted(missing)}")
    data = training_games.dropna(subset=list(TARGETS.values())).copy()
    if data.empty:
        raise ValueError("No completed training games with targets are available.")
    x = data[feature_columns]
    return Predictor(
        _regressor().fit(x, data[TARGETS["spread"]]),
        _regressor().fit(x, data[TARGETS["total"]]),
        list(feature_columns),
    )


def _scores(actual: pd.DataFrame, margin: np.ndarray, total: np.ndarray) -> dict:
    actual_margin = actual["point_spread"].to_numpy(dtype=float)
    actual_total = actual["total_points"].to_numpy(dtype=float)
    return {
        "spread_mae": float(mean_absolute_error(actual_margin, margin)),
        "spread_rmse": float(np.sqrt(mean_squared_error(actual_margin, margin))),
        "total_mae": float(mean_absolute_error(actual_total, total)),
        "total_rmse": float(np.sqrt(mean_squared_error(actual_total, total))),
        "winner_accuracy": float(((margin > 0) == (actual_margin > 0)).mean()),
    }


def _weighted_average(rows: list[dict], field: str) -> float:
    return float(np.average([row[field] for row in rows], weights=[row["games"] for row in rows]))


def chronological_validation(training_games: pd.DataFrame) -> dict:
    """Walk forward and compare identical model configurations with Elo on/off."""
    completed = training_games.dropna(subset=list(TARGETS.values())).copy()
    seasons = sorted(pd.to_numeric(completed["season"], errors="coerce").dropna().astype(int).unique())
    if len(seasons) < 3:
        raise ValueError("At least three completed seasons are needed for walk-forward validation.")

    elo_rows = []
    no_elo_rows = []
    baseline_average_rows = []
    baseline_team_rows = []

    for validation_season in seasons[1:]:
        fit = completed[completed["season"] < validation_season]
        valid = completed[completed["season"] == validation_season]
        if fit.empty or valid.empty:
            continue

        for use_elo, rows in ((True, elo_rows), (False, no_elo_rows)):
            model = train_predictor(fit, use_elo=use_elo)
            predictions = model.predict(valid)
            scores = _scores(valid, predictions["predicted_home_margin"].to_numpy(), predictions["projected_total"].to_numpy())
            scores.update(season=validation_season, games=int(len(valid)))
            rows.append(scores)

        avg_margin = np.full(len(valid), fit["point_spread"].mean())
        avg_total = np.full(len(valid), fit["total_points"].mean())
        average_scores = _scores(valid, avg_margin, avg_total)
        average_scores.update(season=validation_season, games=int(len(valid)))
        baseline_average_rows.append(average_scores)

        medians = BASE_FEATURE_COLUMNS and fit[BASE_FEATURE_COLUMNS].median().fillna(0.0)
        form = valid[BASE_FEATURE_COLUMNS].fillna(medians)
        home = (form["home_pregame_points_for"] + form["away_pregame_points_against"]) / 2
        away = (form["away_pregame_points_for"] + form["home_pregame_points_against"]) / 2
        team_scores = _scores(valid, (home - away).to_numpy(), (home + away).to_numpy())
        team_scores.update(season=validation_season, games=int(len(valid)))
        baseline_team_rows.append(team_scores)

    if not elo_rows:
        raise ValueError("Unable to form any walk-forward validation folds.")

    latest = elo_rows[-1]
    latest_no_elo = no_elo_rows[-1]
    baselines = {
        "Training-set average": {key: _weighted_average(baseline_average_rows, key) for key in SCORE_KEYS},
        "Team form": {key: _weighted_average(baseline_team_rows, key) for key in SCORE_KEYS},
    }
    comparison = {
        "Elo enabled": {key: _weighted_average(elo_rows, key) for key in SCORE_KEYS},
        "Elo disabled": {key: _weighted_average(no_elo_rows, key) for key in SCORE_KEYS},
    }
    return {
        "validation_season": latest["season"],
        "games": latest["games"],
        **{key: latest[key] for key in SCORE_KEYS},
        "walk_forward": elo_rows,
        "walk_forward_average": comparison["Elo enabled"],
        "elo_comparison": comparison,
        "elo_latest_season": {"Elo enabled": {key: latest[key] for key in SCORE_KEYS}, "Elo disabled": {key: latest_no_elo[key] for key in SCORE_KEYS}},
        "baselines": baselines,
    }
