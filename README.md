# College Football Predictor

A Streamlit application for college football matchup prediction. The 2026 postseason model is trained on completed 2026 regular-season games and evaluated on 2026 bowl and CFP games. The production predictor currently uses the previous model without a neutral-site indicator or neutral-game exclusion from home-advantage history; the **Spread MAE experiment** tab compares both changes separately and together. Postseason scores are never used to fit the model or update the pregame feature history. Conference championship games are excluded from the postseason test set. Player transfer/opt-out adjustments are not included.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Configuration

Set `CFBD_API_KEY` as a Streamlit secret or environment variable. Never commit API keys.

## 2026 postseason test

In the app, select **Train on 2026 regular season and evaluate bowls/CFP**. This fits the postseason model using only completed 2026 regular-season games, then reports predictions and metrics for completed bowl/CFP games. The postseason results are held out from training and feature generation. Historical 2020–2025 walk-forward validation is displayed separately for context; it is not the training set for the 2026 postseason model.

The **Spread MAE experiment** tab compares the previous model, neutral-site indicator only, home-advantage exclusion only, and both changes on the same historical walk-forward folds. The **Opponent-adjusted form** tab compares a pregame opponent-adjusted margin feature against the production baseline on those same folds. Each past game margin is adjusted by the opponent's average margin known before that game; opponents with no prior games use a zero estimate. 2020 is the initial training season, with 2021–2025 as scored folds; 2026 is excluded.

The **2026 regular-season review** tab trains on completed 2020–2025 games, predicts 2026 regular-season games using only each team's prior 2026 results, and compares projections with actual scores. It includes weekly metrics, the largest misses, and a per-game CSV download.
