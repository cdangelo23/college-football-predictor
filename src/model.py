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
        HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, l2_regularization=1.0, random_state=23),
    )


def train_predictor(training_games: pd.DataFrame) -> Predictor:
    required = set(FEATURE_COLUMNS) | set(TARGETS.values()) | {"season"}
    missing = required - set(training_games.columns)
    if missing:
        raise ValueError(f"Training data missing columns: {sorted(missing)}")
    data = training_games.dropna(subset=list(TARGETS.values())).copy()
    if data.empty:
        raise ValueError("No completed training games with targets are available.")
    x = data[FEATURE_COLUMNS]
    return Predictor(
        _regressor().fit(x, data[TARGETS["spread"]]),
        _regressor().fit(x, data[TARGETS["total"]]),
        FEATURE_COLUMNS,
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


def chronological_validation(training_games: pd.DataFrame) -> dict:
    """Walk forward through training seasons and compare against simple baselines."""
    completed = training_games.dropna(subset=list(TARGETS.values())).copy()
    seasons = sorted(pd.to_numeric(completed["season"], errors="coerce").dropna().astype(int).unique())
    if len(seasons) < 3:
        raise ValueError("At least three completed seasons are needed for walk-forward validation.")

    season_rows = []
    baseline_average_rows = []
    baseline_team_rows = []

    for validation_season in seasons[1:]:
        fit = completed[completed["season"] < validation_season]
        valid = completed[completed["season"] == validation_season]
        if fit.empty or valid.empty:
            continue

        model = train_predictor(fit)
        predictions = model.predict(valid)
        model_scores = _scores(valid, predictions["predicted_home_margin"].to_numpy(), predictions["projected_total"].to_numpy())
        model_scores["season"] = validation_season
        model_scores["games"] = int(len(valid))
        season_rows.append(model_scores)

        avg_margin = np.full(len(valid), fit["point_spread"].mean())
        avg_total = np.full(len(valid), fit["total_points"].mean())
        average_scores = _scores(valid, avg_margin, avg_total)
        average_scores["season"] = validation_season
        baseline_average_rows.append(average_scores)

        medians = fit[FEATURE_COLUMNS].median().fillna(0.0)
        form = valid[FEATURE_COLUMNS].fillna(medians)
        home = (form["home_pregame_points_for"] + form["away_pregame_points_against"]) / 2
        away = (form["away_pregame_points_for"] + form["home_pregame_points_against"]) / 2
        team_scores = _scores(valid, (home - away).to_numpy(), (home + away).to_numpy())
        team_scores["season"] = validation_season
        baseline_team_rows.append(team_scores)

    if not season_rows:
        raise ValueError("Unable to form any walk-forward validation folds.")

    def weighted_average(rows: list[dict], field: str) -> float:
        if field == "winner_accuracy":
            return float(np.average([row[field] for row in rows], weights=[row["games"] for row in rows]))
        return float(np.average([row[field] for row in rows], weights=[row["games"] for row in rows]))

    # The latest fold remains the primary legacy fields for the Streamlit UI.
    latest = season_rows[-1]
    baselines = {}
    baselines["Training-set average"] = {key: weighted_average(baseline_average_rows, key) for key in ("spread_mae", "spread_rmse", "total_mae", "total_rmse", "winner_accuracy")}
    baselines["Team form"] = {key: weighted_average(baseline_team_rows, key) for key in ("spread_mae", "spread_rmse", "total_mae", "total_rmse", "winner_accuracy")}

    return {
        "validation_season": latest["season"],
        "games": latest["games"],
        "spread_mae": latest["spread_mae"],
        "spread_rmse": latest["spread_rmse"],
        "total_mae": latest["total_mae"],
        "total_rmse": latest["total_rmse"],
        "winner_accuracy": latest["winner_accuracy"],
        "walk_forward": season_rows,
        "walk_forward_average": {key: weighted_average(season_rows, key) for key in ("spread_mae", "spread_rmse", "total_mae", "total_rmse", "winner_accuracy")},
        "baselines": baselines,
    }
