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
        # Sportsbook spread convention: negative means the home team is favored.
        result["projected_home_spread"] = -spread
        result["projected_total"] = total
        result["predicted_winner"] = np.where(
            spread > 0, "Home", np.where(spread < 0, "Away", "Pick'em")
        )
        result["projected_home_score"] = (total + spread) / 2
        result["projected_away_score"] = (total - spread) / 2
        return result


def _regressor() -> object:
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.06,
            l2_regularization=1.0,
            random_state=23,
        ),
    )


def train_predictor(training_games: pd.DataFrame) -> Predictor:
    """Fit spread and total regressors using completed games only."""
    required = set(FEATURE_COLUMNS) | set(TARGETS.values()) | {"season"}
    missing = required - set(training_games.columns)
    if missing:
        raise ValueError(f"Training data missing columns: {sorted(missing)}")
    data = training_games.dropna(subset=list(TARGETS.values())).copy()
    if data.empty:
        raise ValueError("No completed training games with targets are available.")

    x = data[FEATURE_COLUMNS]
    spread_model = _regressor().fit(x, data[TARGETS["spread"]])
    total_model = _regressor().fit(x, data[TARGETS["total"]])
    return Predictor(spread_model, total_model, FEATURE_COLUMNS)


def _score_predictions(actual: pd.DataFrame, margin: np.ndarray, total: np.ndarray) -> dict:
    actual_margin = actual["point_spread"].to_numpy(dtype=float)
    actual_total = actual["total_points"].to_numpy(dtype=float)
    return {
        "spread_mae": float(mean_absolute_error(actual_margin, margin)),
        "spread_rmse": float(np.sqrt(mean_squared_error(actual_margin, margin))),
        "total_mae": float(mean_absolute_error(actual_total, total)),
        "total_rmse": float(np.sqrt(mean_squared_error(actual_total, total))),
        "winner_accuracy": float(((margin > 0) == (actual_margin > 0)).mean()),
    }


def _simple_baseline_predictions(
    fit: pd.DataFrame, valid: pd.DataFrame
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Return training-mean and team-form margin/total baseline projections."""
    mean_margin = float(fit["point_spread"].mean())
    mean_total = float(fit["total_points"].mean())
    baselines = {
        "Training-set average": (
            np.full(len(valid), mean_margin),
            np.full(len(valid), mean_total),
        )
    }

    # A basic matchup projection: blend each team's pregame scoring average
    # with its opponent's pregame points-allowed average. Missing early-season
    # form is filled using training-only feature medians.
    fit_features = fit[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    valid_features = valid[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    medians = fit_features.median().fillna(0.0)
    form = valid_features.fillna(medians)
    projected_home = (
        form["home_pregame_points_for"] + form["away_pregame_points_against"]
    ) / 2
    projected_away = (
        form["away_pregame_points_for"] + form["home_pregame_points_against"]
    ) / 2
    baselines["Team form"] = (
        (projected_home - projected_away).to_numpy(dtype=float),
        (projected_home + projected_away).to_numpy(dtype=float),
    )
    return baselines, {"training_mean_margin": mean_margin, "training_mean_total": mean_total}


def chronological_validation(training_games: pd.DataFrame) -> dict:
    """Compare the model with simple baselines on the latest training season."""
    completed = training_games.dropna(subset=list(TARGETS.values())).copy()
    seasons = sorted(pd.to_numeric(completed["season"], errors="coerce").dropna().unique())
    if len(seasons) < 2:
        raise ValueError("At least two completed seasons are needed for chronological validation.")
    validation_season = seasons[-1]
    fit = completed[completed["season"] < validation_season]
    valid = completed[completed["season"] == validation_season]
    if fit.empty or valid.empty:
        raise ValueError("Unable to form a chronological train/validation split.")

    model = train_predictor(fit)
    model_predictions = model.predict(valid)
    baseline_predictions, baseline_values = _simple_baseline_predictions(fit, valid)
    baselines = {
        name: _score_predictions(valid, margin, total)
        for name, (margin, total) in baseline_predictions.items()
    }
    return {
        "validation_season": int(validation_season),
        "games": int(len(valid)),
        "spread_mae": float(mean_absolute_error(valid["point_spread"], model_predictions["predicted_home_margin"])),
        "spread_rmse": float(np.sqrt(mean_squared_error(valid["point_spread"], model_predictions["predicted_home_margin"]))),
        "total_mae": float(mean_absolute_error(valid["total_points"], model_predictions["projected_total"])),
        "total_rmse": float(np.sqrt(mean_squared_error(valid["total_points"], model_predictions["projected_total"]))),
        "winner_accuracy": float(((model_predictions["predicted_home_margin"] > 0) == (valid["point_spread"] > 0)).mean()),
        "baselines": baselines,
        **baseline_values,
    }
