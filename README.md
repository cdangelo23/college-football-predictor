# College Football Predictor

A Streamlit application for college football matchup prediction. The 2026 postseason model is trained on completed 2026 regular-season games and evaluated on 2026 bowl and CFP games. The production predictor uses the baseline team-form model without neutral-site or opponent-adjusted features. Postseason scores are never used to fit the model or update the pregame feature history. Conference championship games are excluded from the postseason test set. Player transfer/opt-out adjustments are not included.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Configuration

Set `CFBD_API_KEY` as a Streamlit secret or environment variable. Never commit API keys.

## 2026 postseason test

In the app, select **Train on 2026 regular season and evaluate bowls/CFP**. This fits the postseason model using only completed 2026 regular-season games, then reports predictions and metrics for completed bowl/CFP games. The postseason results are held out from training and feature generation. Historical 2020–2025 walk-forward validation is displayed separately for context; it is not the training set for the 2026 postseason model.

The **2026 regular-season review** tab trains on completed 2020–2025 games, predicts 2026 regular-season games using only each team's prior 2026 results, and compares projections with actual scores. It includes weekly metrics, the largest misses, and a per-game CSV download.

Historical walk-forward validation also compares the production baseline with an experimental model that adds each team's weighted results from up to the three preceding seasons. Each validation fold trains only on earlier seasons. The experiment uses game results only; sportsbook lines are evaluation-only and are not model inputs. The production predictor remains unchanged until the walk-forward results support promoting the experiment.

After running the regular-season review, use **Compare with CFBD market lines** to compare model spread and total MAE with the median of available bookmaker lines. Games are joined by CFBD game ID, and each metric uses only games with both a completed result and the corresponding market line. CFBD's archived lines do not include timestamps, so this is a market-line proxy and cannot verify that each line is the closing line.
