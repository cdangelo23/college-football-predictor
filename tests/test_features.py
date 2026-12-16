import unittest

import pandas as pd

from src.features import build_matchup_features
from src.model import train_predictor


class NeutralSiteFeatureTests(unittest.TestCase):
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
