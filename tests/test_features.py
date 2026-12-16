import unittest

import pandas as pd

from src.features import build_matchup_features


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

        featured = build_matchup_features(games).set_index("id")
        previous = build_matchup_features(games, neutral_site_aware=False).set_index("id")

        self.assertEqual(featured.loc[1, "neutral_site"], 1)
        self.assertEqual(featured.loc[4, "neutral_site"], 0)
        self.assertEqual(featured.loc[4, "home_team_home_advantage"], 8)
        self.assertEqual(previous.loc[4, "home_team_home_advantage"], 16)


if __name__ == "__main__":
    unittest.main()
