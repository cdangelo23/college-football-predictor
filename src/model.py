from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline

from src.features import FEATURE_COLUMNS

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


def chronological_validation(training_games: pd.DataFrame) -> dict:
    """Validate on the latest available training season, then report errors."""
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
    predictions = model.predict(valid)
    return {
        "validation_season": int(validation_season),
        "games": int(len(valid)),
        "spread_mae": float(mean_absolute_error(valid["point_spread"], predictions["predicted_home_margin"])),
        "spread_rmse": float(np.sqrt(mean_squared_error(valid["point_spread"], predictions["predicted_home_margin"]))),
        "total_mae": float(mean_absolute_error(valid["total_points"], predictions["projected_total"])),
        "total_rmse": float(np.sqrt(mean_squared_error(valid["total_points"], predictions["projected_total"]))),
        "winner_accuracy": float(((predictions["predicted_home_margin"] > 0) == (valid["point_spread"] > 0)).mean()),
    }
