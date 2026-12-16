import unittest

import pandas as pd

from src.cfbd_data import normalize_market_lines
from src.model import compare_market_lines


class MarketLineTests(unittest.TestCase):
    def test_normalize_market_lines_uses_provider_median_and_home_margin_sign(self):
        lines = normalize_market_lines([
            {
                "id": 101,
                "lines": [
                    {"provider": "Book A", "spread": -3.5, "overUnder": 45.0},
                    {"provider": "Book B", "spread": -4.5, "overUnder": 47.0},
                    {"provider": "Book A", "spread": -5.5, "overUnder": 49.0},
                ],
            }
        ]).set_index("id")

        self.assertEqual(lines.loc[101, "market_home_margin"], 4.5)
        self.assertEqual(lines.loc[101, "market_total"], 47.0)
        self.assertEqual(lines.loc[101, "spread_provider_count"], 2)
        self.assertEqual(lines.loc[101, "total_provider_count"], 2)

    def test_compare_market_lines_matches_only_by_game_id_and_scores_same_games(self):
        results = pd.DataFrame([
            {
                "id": 101, "homeTeam": "Alpha", "awayTeam": "Beta",
                "point_spread": 7.0, "total_points": 48.0,
                "predicted_home_margin": 5.0, "projected_total": 50.0,
            },
            {
                "id": 102, "homeTeam": "Gamma", "awayTeam": "Delta",
                "point_spread": -3.0, "total_points": 40.0,
                "predicted_home_margin": -1.0, "projected_total": 42.0,
            },
        ])
        market_lines = pd.DataFrame([
            {"id": 101, "market_home_margin": 4.0, "market_total": 46.0},
            # Matching team text without the game ID must not attach this line to game 102.
            {"id": 999, "homeTeam": "Gamma", "awayTeam": "Delta",
             "market_home_margin": 20.0, "market_total": 60.0},
        ])

        merged, comparison = compare_market_lines(results, market_lines)

        self.assertEqual(comparison["spread"]["games"], 1)
        self.assertEqual(comparison["spread"]["model_mae"], 2.0)
        self.assertEqual(comparison["spread"]["market_mae"], 3.0)
        self.assertEqual(comparison["total"]["games"], 1)
        self.assertEqual(comparison["total"]["model_mae"], 2.0)
        self.assertEqual(comparison["total"]["market_mae"], 2.0)
        self.assertTrue(pd.isna(merged.loc[1, "market_home_margin"]))

    def test_empty_market_lines_keep_numeric_game_id_for_merge(self):
        results = pd.DataFrame([{
            "id": 101, "point_spread": 7.0, "total_points": 48.0,
            "predicted_home_margin": 5.0, "projected_total": 50.0,
        }])

        merged, comparison = compare_market_lines(
            results,
            normalize_market_lines([]),
        )

        self.assertTrue(pd.isna(merged.loc[0, "market_home_margin"]))
        self.assertEqual(comparison["spread"]["games"], 0)
        self.assertIsNone(comparison["spread"]["market_mae"])


if __name__ == "__main__":
    unittest.main()
