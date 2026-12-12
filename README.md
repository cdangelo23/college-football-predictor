# College Football Predictor

A Streamlit application for college football matchup prediction. The postseason evaluation uses a model trained on 2020–2025, creates 2026 pregame form features from regular-season games only, and evaluates completed 2026 bowl and CFP games without training on postseason outcomes. Conference championship games are excluded from the postseason test set. Player transfer/opt-out adjustments are not included.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Configuration

Set `CFBD_API_KEY` as a Streamlit secret or environment variable. Never commit API keys.

## 2026 postseason test

In the app, select **Train and evaluate 2026 bowls/CFP**. Review predictions and metrics for completed games. To keep the holdout clean, 2026 regular-season results are used only as pregame team-form history; postseason outcomes do not update team features or model fitting. The spread model includes team-specific historical home advantage; the total model does not.
