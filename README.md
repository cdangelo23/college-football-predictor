# College Football Predictor

A Streamlit application for college football matchup prediction. The regular-season production predictor uses current-season team form and recency-weighted results from up to three prior seasons. Bowl and CFP predictions temporarily use the original baseline without prior-season features while those features are validated specifically for postseason games. Neutral-site and opponent-adjusted features remain excluded. Postseason scores are never used to fit the model or update pregame features. Conference championship games are excluded from the postseason test set. Player transfer/opt-out adjustments are not included.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Configuration

Set `CFBD_API_KEY` as a Streamlit secret or environment variable. Never commit API keys.

## 2026 postseason test

The app is organized into **Predictions**, **Performance**, and **Data** views. In Predictions, select **Generate bowl & CFP predictions** to fit the temporary baseline on completed 2026 regular-season games and view postseason matchups. Filter the schedule by week or team. Postseason results are held out from training and feature generation; prior-season features are disabled for postseason predictions pending bowl-specific validation.

In Performance, select **Run performance review** to compare the production model with the original baseline on historical walk-forward folds and the 2026 regular-season holdout. The page includes weekly metrics, largest misses, per-game downloads, and the optional archived market-line comparison. The Data view contains coverage summaries, model notes, and the cache refresh action.

Each walk-forward fold trains only on earlier seasons. Prior-season features use game results only; sportsbook lines are evaluation-only and are not model inputs. The 2026 comparison is exploratory because the prior-season approach was selected after reviewing the baseline's 2026 results; a future season is the cleaner final test.

After running the regular-season review, use **Compare with CFBD market lines** to compare model spread and total MAE with the median of available bookmaker lines. Games are joined by CFBD game ID, and each metric uses only games with both a completed result and the corresponding market line. CFBD's archived lines do not include timestamps, so this is a market-line proxy and cannot verify that each line is the closing line.
