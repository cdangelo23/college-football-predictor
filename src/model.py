from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline

from .features import (
    FEATURE_COLUMNS,
    OPPONENT_ADJUSTED_FEATURE_COLUMNS,
    PRIOR_SEASON_FEATURE_COLUMNS,
    SPREAD_FEATURE_COLUMNS,
)

TARGETS = {"spread": "point_spread", "total": "total_points"}
SCORE_KEYS = ("spread_mae", "spread_rmse", "total_mae", "total_rmse", "winner_accuracy")


@dataclass
class Predictor:
    spread_model: object
    total_model: object
    spread_feature_columns: list[str]
    total_feature_columns: list[str]

    def predict(self, games: pd.DataFrame) -> pd.DataFrame:
        missing = (set(self.spread_feature_columns) | set(self.total_feature_columns)) - set(games.columns)
        if missing:
            raise ValueError(f"Missing model features: {sorted(missing)}")
        spread = self.spread_model.predict(games[self.spread_feature_columns])
        total = self.total_model.predict(games[self.total_feature_columns])
        result = pd.DataFrame(index=games.index)
        result["predicted_home_margin"] = spread
        result["projected_home_spread"] = -spread
        result["projected_total"] = total
        result["predicted_winner"] = np.where(spread > 0, "Home", np.where(spread < 0, "Away", "Pick'em"))
        result["projected_home_score"] = (total + spread) / 2
        result["projected_away_score"] = (total - spread) / 2
        return result


def _regressor() -> object:
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, l2_regularization=1.0, random_state=23))


def train_predictor(
    training_games: pd.DataFrame,
    *,
    include_neutral_site_feature: bool = False,
    include_opponent_adjusted_features: bool = False,
    include_prior_season_features: bool = True,
) -> Predictor:
    required = set(SPREAD_FEATURE_COLUMNS) | set(TARGETS.values()) | {"season"}
    missing = required - set(training_games.columns)
    if missing:
        raise ValueError(f"Training data missing columns: {sorted(missing)}")
    data = training_games.dropna(subset=list(TARGETS.values())).copy()
    if data.empty:
        raise ValueError("No completed training games with targets are available.")
    excluded_features = set()
    if not include_neutral_site_feature:
        excluded_features.add("neutral_site")
    if not include_opponent_adjusted_features:
        excluded_features.update(OPPONENT_ADJUSTED_FEATURE_COLUMNS)
    spread_features = [column for column in SPREAD_FEATURE_COLUMNS if column not in excluded_features]
    total_features = FEATURE_COLUMNS.copy()
    if include_prior_season_features:
        missing_prior_features = set(PRIOR_SEASON_FEATURE_COLUMNS) - set(data.columns)
        if missing_prior_features:
            raise ValueError(f"Training data missing prior-season features: {sorted(missing_prior_features)}")
        observed_prior_features = [
            column for column in PRIOR_SEASON_FEATURE_COLUMNS
            if data[column].notna().any()
        ]
        spread_features.extend(observed_prior_features)
        total_features.extend(observed_prior_features)
    return Predictor(
        _regressor().fit(data[spread_features], data[TARGETS["spread"]]),
        _regressor().fit(data[total_features], data[TARGETS["total"]]),
        spread_features,
        total_features,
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


def chronological_validation(
    training_games: pd.DataFrame,
    *,
    include_neutral_site_feature: bool = False,
    include_opponent_adjusted_features: bool = False,
) -> dict:
    """Walk forward through completed training seasons."""
    completed = training_games.dropna(subset=list(TARGETS.values())).copy()
    seasons = sorted(pd.to_numeric(completed["season"], errors="coerce").dropna().astype(int).unique())
    if len(seasons) < 3:
        raise ValueError("At least three completed seasons are needed for walk-forward validation.")
    season_rows, prior_season_rows = [], []
    baseline_average_rows, baseline_team_rows = [], []
    for validation_season in seasons[1:]:
        fit = completed[completed["season"] < validation_season]
        valid = completed[completed["season"] == validation_season]
        if fit.empty or valid.empty:
            continue
        predictions = train_predictor(
            fit,
            include_neutral_site_feature=include_neutral_site_feature,
            include_opponent_adjusted_features=include_opponent_adjusted_features,
            include_prior_season_features=False,
        ).predict(valid)
        model_scores = _scores(valid, predictions["predicted_home_margin"].to_numpy(), predictions["projected_total"].to_numpy())
        model_scores.update(season=validation_season, games=int(len(valid)))
        season_rows.append(model_scores)
        prior_predictions = train_predictor(
            fit,
            include_neutral_site_feature=include_neutral_site_feature,
            include_opponent_adjusted_features=include_opponent_adjusted_features,
            include_prior_season_features=True,
        ).predict(valid)
        prior_scores = _scores(
            valid,
            prior_predictions["predicted_home_margin"].to_numpy(),
            prior_predictions["projected_total"].to_numpy(),
        )
        prior_scores.update(season=validation_season, games=int(len(valid)))
        prior_season_rows.append(prior_scores)
        avg_margin = np.full(len(valid), fit["point_spread"].mean())
        avg_total = np.full(len(valid), fit["total_points"].mean())
        average_scores = _scores(valid, avg_margin, avg_total)
        average_scores.update(season=validation_season, games=int(len(valid)))
        baseline_average_rows.append(average_scores)
        medians = fit[FEATURE_COLUMNS].median().fillna(0.0)
        form = valid[FEATURE_COLUMNS].fillna(medians)
        home = (form["home_pregame_points_for"] + form["away_pregame_points_against"]) / 2
        away = (form["away_pregame_points_for"] + form["home_pregame_points_against"]) / 2
        team_scores = _scores(valid, (home - away).to_numpy(), (home + away).to_numpy())
        team_scores.update(season=validation_season, games=int(len(valid)))
        baseline_team_rows.append(team_scores)
    if not season_rows:
        raise ValueError("Unable to form any walk-forward validation folds.")
    latest = season_rows[-1]
    prior_latest = prior_season_rows[-1]
    baselines = {
        "Training-set average": {key: _weighted_average(baseline_average_rows, key) for key in SCORE_KEYS},
        "Team form": {key: _weighted_average(baseline_team_rows, key) for key in SCORE_KEYS},
    }
    return {
        "validation_season": prior_latest["season"], "games": prior_latest["games"],
        **{key: prior_latest[key] for key in SCORE_KEYS}, "walk_forward": season_rows,
        "baseline_latest": {
            "season": latest["season"],
            "games": latest["games"],
            **{key: latest[key] for key in SCORE_KEYS},
        },
        "walk_forward_average": {key: _weighted_average(season_rows, key) for key in SCORE_KEYS},
        "prior_season_latest": {
            "season": prior_latest["season"],
            "games": prior_latest["games"],
            **{key: prior_latest[key] for key in SCORE_KEYS},
        },
        "prior_season_walk_forward": prior_season_rows,
        "prior_season_walk_forward_average": {
            key: _weighted_average(prior_season_rows, key) for key in SCORE_KEYS
        },
        "baselines": baselines,
    }


def evaluate_holdout(predictor: Predictor, holdout: pd.DataFrame) -> tuple[pd.DataFrame, dict | None]:
    """Predict holdout rows and score only completed games."""
    predictions = predictor.predict(holdout)
    results = pd.concat([holdout, predictions], axis=1)
    completed = results.dropna(subset=["point_spread", "total_points"])
    metrics = _scores(completed, completed["predicted_home_margin"].to_numpy(), completed["projected_total"].to_numpy()) if not completed.empty else None
    if metrics is not None:
        metrics["games"] = int(len(completed))
    return results, metrics


def compare_market_lines(
    results: pd.DataFrame,
    market_lines: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Compare model and market MAE on completed games matched by CFBD game ID."""
    required_results = {
        "id", "point_spread", "total_points",
        "predicted_home_margin", "projected_total",
    }
    required_lines = {"id", "market_home_margin", "market_total"}
    missing_results = required_results - set(results.columns)
    missing_lines = required_lines - set(market_lines.columns)
    if missing_results or missing_lines:
        raise ValueError(
            f"Missing comparison columns: results={sorted(missing_results)}, "
            f"market_lines={sorted(missing_lines)}"
        )

    merged = results.merge(
        market_lines,
        on="id",
        how="left",
        validate="one_to_one",
    )
    comparisons = {}
    for metric, actual, model_prediction, market_prediction in (
        ("spread", "point_spread", "predicted_home_margin", "market_home_margin"),
        ("total", "total_points", "projected_total", "market_total"),
    ):
        comparable = merged.dropna(
            subset=[actual, model_prediction, market_prediction]
        )
        games = len(comparable)
        comparisons[metric] = {
            "games": games,
            "model_mae": (
                float((comparable[model_prediction] - comparable[actual]).abs().mean())
                if games else None
            ),
            "market_mae": (
                float((comparable[market_prediction] - comparable[actual]).abs().mean())
                if games else None
            ),
        }
    return merged, comparisons
