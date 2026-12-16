# College Football Predictor

A Streamlit application for college football matchup prediction. The 2026 postseason model is trained on completed 2026 regular-season games and evaluated on 2026 bowl and CFP games. The production predictor uses current-season team form and recency-weighted results from up to three prior seasons; neutral-site and opponent-adjusted features remain excluded. Postseason scores are never used to fit the model or update pregame features. Conference championship games are excluded from the postseason test set. Player transfer/opt-out adjustments are not included.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Configuration

Set `CFBD_API_KEY` as a Streamlit secret or environment variable. Never commit API keys.

## 2026 postseason test

In the app, select **Train on 2026 regular season and evaluate bowls/CFP**. This fits the postseason model using completed 2026 regular-season games, then reports predictions and metrics for completed bowl/CFP games. The postseason results are held out from training and feature generation. Historical 2020–2025 walk-forward validation is displayed separately; prior-season results also supply carryover features.

The **2026 regular-season review** tab trains both the original baseline and production model on completed 2020–2025 games, predicts 2026 regular-season games using only pregame information, and compares their scores on the same games. It includes weekly metrics, the largest misses, and a per-game CSV download.

Historical walk-forward validation compares the production model with the original baseline. Each validation fold trains only on earlier seasons. Prior-season features use game results only; sportsbook lines are evaluation-only and are not model inputs. The 2026 comparison is exploratory because the prior-season approach was selected after reviewing the baseline's 2026 results; a future season is the cleaner final test.

After running the regular-season review, use **Compare with CFBD market lines** to compare model spread and total MAE with the median of available bookmaker lines. Games are joined by CFBD game ID, and each metric uses only games with both a completed result and the corresponding market line. CFBD's archived lines do not include timestamps, so this is a market-line proxy and cannot verify that each line is the closing line.
