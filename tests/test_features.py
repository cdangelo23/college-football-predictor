import unittest

import pandas as pd

from src.features import build_matchup_features
from src.model import chronological_validation, train_predictor


class NeutralSiteFeatureTests(unittest.TestCase):
    def test_chronological_validation_reports_prior_season_candidate(self):
        games = []
        matchups = [
            ("Alpha", "Beta"),
            ("Gamma", "Alpha"),
            ("Beta", "Delta"),
            ("Alpha", "Gamma"),
            ("Delta", "Alpha"),
            ("Beta", "Gamma"),
        ]
        for season in (2023, 2024, 2025):
            for week, (home, away) in enumerate(matchups, start=1):
                games.append({
                    "id": season * 10 + week,
                    "season": season,
                    "week": week,
                    "startDate": f"{season}-09-{week:02d}T12:00:00Z",
                    "homeTeam": home,
                    "awayTeam": away,
                    "home_team_key": home.lower(),
                    "away_team_key": away.lower(),
                    "homePoints": 20 + week,
                    "awayPoints": 17 + (week % 2),
                    "neutralSite": False,
                })

        validation = chronological_validation(build_matchup_features(pd.DataFrame(games)))

        self.assertEqual(
            [row["season"] for row in validation["walk_forward"]],
            [2024, 2025],
        )
        self.assertEqual(
            [row["season"] for row in validation["prior_season_walk_forward"]],
            [2024, 2025],
        )
        self.assertIn("spread_mae", validation["prior_season_walk_forward_average"])

    def test_prior_season_features_use_only_completed_earlier_seasons(self):
        games = pd.DataFrame([
            {
                "id": 1, "season": 2024, "week": 1,
                "homeTeam": "Alpha", "awayTeam": "Beta",
                "home_team_key": "alpha", "away_team_key": "beta",
                "homePoints": 30, "awayPoints": 10, "neutralSite": False,
            },
            {
                "id": 2, "season": 2025, "week": 1,
                "homeTeam": "Alpha", "awayTeam": "Gamma",
                "home_team_key": "alpha", "away_team_key": "gamma",
                "homePoints": 10, "awayPoints": 20, "neutralSite": False,
            },
            {
                "id": 3, "season": 2026, "week": 1,
                "homeTeam": "Alpha", "awayTeam": "Delta",
                "home_team_key": "alpha", "away_team_key": "delta",
                "homePoints": 50, "awayPoints": 0, "neutralSite": False,
            },
        ])

        featured = build_matchup_features(games).set_index("id")

        self.assertTrue(pd.isna(featured.loc[1, "home_prior_margin"]))
        self.assertEqual(featured.loc[2, "home_prior_margin"], 20)
        self.assertAlmostEqual(featured.loc[3, "home_prior_points_for"], 50 / 3)
        self.assertAlmostEqual(featured.loc[3, "home_prior_points_against"], 50 / 3)
        self.assertAlmostEqual(featured.loc[3, "home_prior_win_rate"], 1 / 3)
        self.assertAlmostEqual(featured.loc[3, "home_prior_margin"], 0)

    def test_neutral_games_are_not_used_for_team_home_advantage(self):
        games = pd.DataFrame([
            {
                "id": 1, "season": 2026, "week": 1,
                "homeTeam": "Alpha", "awayTeam": "Beta",
                "home_team_key": "alpha", "away_team_key": "beta",
                "homePoints": 30, "awayPoints": 10, "neutralSite": True,
            },
            {
                "id": 2, "season": 2026, "week": 2,
                "homeTeam": "Alpha", "awayTeam": "Gamma",
                "home_team_key": "alpha", "away_team_key": "gamma",
                "homePoints": 21, "awayPoints": 17, "neutralSite": False,
            },
            {
                "id": 3, "season": 2026, "week": 3,
                "homeTeam": "Delta", "awayTeam": "Alpha",
                "home_team_key": "delta", "away_team_key": "alpha",
                "homePoints": 24, "awayPoints": 20, "neutralSite": False,
            },
            {
                "id": 4, "season": 2026, "week": 4,
                "homeTeam": "Alpha", "awayTeam": "Epsilon",
                "home_team_key": "alpha", "away_team_key": "epsilon",
                "homePoints": 20, "awayPoints": 20, "neutralSite": False,
            },
        ])

        featured = build_matchup_features(
            games,
            exclude_neutral_from_home_advantage=True,
        ).set_index("id")
        previous = build_matchup_features(
            games,
            exclude_neutral_from_home_advantage=False,
        ).set_index("id")
        production_default = build_matchup_features(games).set_index("id")

        self.assertEqual(featured.loc[1, "neutral_site"], 1)
        self.assertEqual(featured.loc[4, "neutral_site"], 0)
        self.assertEqual(featured.loc[4, "home_team_home_advantage"], 8)
        self.assertEqual(previous.loc[4, "home_team_home_advantage"], 16)
        self.assertEqual(
            production_default.loc[4, "home_team_home_advantage"],
            previous.loc[4, "home_team_home_advantage"],
        )

    def test_neutral_site_indicator_can_be_ablated_independently(self):
        games = pd.DataFrame([
            {
                "id": 1, "season": 2026, "week": 1,
                "homeTeam": "Alpha", "awayTeam": "Beta",
                "home_team_key": "alpha", "away_team_key": "beta",
                "homePoints": 30, "awayPoints": 10, "neutralSite": True,
            },
            {
                "id": 2, "season": 2026, "week": 2,
                "homeTeam": "Gamma", "awayTeam": "Alpha",
                "home_team_key": "gamma", "away_team_key": "alpha",
                "homePoints": 21, "awayPoints": 17, "neutralSite": False,
            },
            {
                "id": 3, "season": 2026, "week": 3,
                "homeTeam": "Alpha", "awayTeam": "Delta",
                "home_team_key": "alpha", "away_team_key": "delta",
                "homePoints": 24, "awayPoints": 17, "neutralSite": False,
            },
            {
                "id": 4, "season": 2026, "week": 4,
                "homeTeam": "Beta", "awayTeam": "Alpha",
                "home_team_key": "beta", "away_team_key": "alpha",
                "homePoints": 14, "awayPoints": 20, "neutralSite": False,
            },
            {
                "id": 5, "season": 2026, "week": 5,
                "homeTeam": "Alpha", "awayTeam": "Epsilon",
                "home_team_key": "alpha", "away_team_key": "epsilon",
                "homePoints": 28, "awayPoints": 14, "neutralSite": False,
            },
        ])
        featured = build_matchup_features(games)

        with_indicator = train_predictor(featured, include_neutral_site_feature=True)
        without_indicator = train_predictor(featured, include_neutral_site_feature=False)
        with_opponent_adjustment = train_predictor(
            featured,
            include_opponent_adjusted_features=True,
        )
        production_default = train_predictor(featured)

        self.assertIn("neutral_site", with_indicator.spread_feature_columns)
        self.assertNotIn("neutral_site", without_indicator.spread_feature_columns)
        self.assertIn(
            "home_pregame_opponent_adjusted_margin",
            with_opponent_adjustment.spread_feature_columns,
        )
        self.assertNotIn("neutral_site", production_default.spread_feature_columns)
        self.assertNotIn(
            "home_pregame_opponent_adjusted_margin",
            production_default.spread_feature_columns,
        )
        prior_season_result = games.iloc[[0]].copy()
        prior_season_result["id"] = 0
        prior_season_result["season"] = 2025
        prior_season_result["homePoints"] = 30
        prior_season_result["awayPoints"] = 10
        candidate_games = pd.concat(
            [prior_season_result, games], ignore_index=True
        )
        candidate_featured = build_matchup_features(candidate_games)
        prior_season_experiment = train_predictor(
            candidate_featured,
            include_prior_season_features=True,
        )
        self.assertIn("home_prior_margin", prior_season_experiment.spread_feature_columns)
        self.assertIn("home_prior_points_for", prior_season_experiment.total_feature_columns)

    def test_opponent_adjusted_margin_uses_only_pregame_opponent_history(self):
        games = pd.DataFrame([
            {
                "id": 1, "season": 2025, "week": 1,
                "homeTeam": "Alpha", "awayTeam": "Beta",
                "home_team_key": "alpha", "away_team_key": "beta",
                "homePoints": 28, "awayPoints": 14, "neutralSite": False,
            },
            {
                "id": 2, "season": 2025, "week": 2,
                "homeTeam": "Gamma", "awayTeam": "Beta",
                "home_team_key": "gamma", "away_team_key": "beta",
                "homePoints": 24, "awayPoints": 17, "neutralSite": False,
            },
            {
                "id": 3, "season": 2025, "week": 3,
                "homeTeam": "Alpha", "awayTeam": "Gamma",
                "home_team_key": "alpha", "away_team_key": "gamma",
                "homePoints": 24, "awayPoints": 21, "neutralSite": False,
            },
        ])

        featured = build_matchup_features(games).set_index("id")

        self.assertEqual(featured.loc[3, "home_pregame_opponent_adjusted_margin"], 14)
        self.assertEqual(featured.loc[3, "away_pregame_opponent_adjusted_margin"], 21)


if __name__ == "__main__":
    unittest.main()
