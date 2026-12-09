import os
from pathlib import Path
from typing import Dict, Iterable

import pandas as pd
import requests
import streamlit as st


CFBD_BASE_URL = "https://api.collegefootballdata.com"
DEFAULT_TRAINING_SEASONS = list(range(2020, 2026))
DEFAULT_TEST_SEASON = 2026
DATA_DIR = Path("data")


class CFBDConfigError(RuntimeError):
    """Raised when the CFBD API key is unavailable or invalid."""


def get_cfbd_api_key() -> str:
    """Read the API key only from Streamlit secrets or environment variables."""
    key = ""
    try:
        key = str(st.secrets.get("CFBD_API_KEY", "")).strip()
    except Exception:
        key = ""

    if not key:
        key = os.getenv("CFBD_API_KEY", "").strip()

    if not key:
        raise CFBDConfigError(
            "CFBD_API_KEY is not configured. Add it to Streamlit Secrets."
        )
    return key


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def fetch_json(endpoint: str, params: Dict, api_key: str) -> list:
    """Fetch and cache a CFBD JSON endpoint."""
    url = f"{CFBD_BASE_URL}{endpoint}"
    headers = {"Authorization": f"Bearer {api_key}"}
    response = requests.get(url, headers=headers, params=params, timeout=60)

    if response.status_code == 401:
        raise CFBDConfigError("CFBD rejected the API key (401 Unauthorized).")
    if response.status_code == 403:
        raise CFBDConfigError("CFBD access is forbidden for this endpoint (403).")

    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise RuntimeError(f"Unexpected CFBD response for {endpoint}: expected a list.")
    return payload


def normalize_team_name(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip().lower()
    replacements = {"&": "and", "university": ""}
    for old, new in replacements.items():
        text = text.replace(old, new)
    return " ".join(text.replace(".", "").split())


def fetch_regular_season_games(seasons: Iterable[int], api_key: str) -> pd.DataFrame:
    """Fetch FBS regular-season games by season."""
    frames = []
    for season in seasons:
        rows = fetch_json(
            "/games",
            {"year": season, "seasonType": "regular", "classification": "fbs"},
            api_key,
        )
        if rows:
            frames.append(pd.DataFrame(rows))

    if not frames:
        return pd.DataFrame()

    games = pd.concat(frames, ignore_index=True)
    required = {"id", "season", "week", "homeTeam", "awayTeam"}
    missing = required - set(games.columns)
    if missing:
        raise RuntimeError(f"CFBD games response missing columns: {sorted(missing)}")

    games["id"] = pd.to_numeric(games["id"], errors="coerce")
    games["season"] = pd.to_numeric(games["season"], errors="coerce")
    games["week"] = pd.to_numeric(games["week"], errors="coerce")
    games["home_team_key"] = games["homeTeam"].map(normalize_team_name)
    games["away_team_key"] = games["awayTeam"].map(normalize_team_name)

    if "startDate" in games.columns:
        games["start_date"] = pd.to_datetime(games["startDate"], utc=True, errors="coerce")

    games = games.drop_duplicates(subset=["id"])
    games = games.dropna(subset=["id", "season", "week", "home_team_key", "away_team_key"])
    return games.sort_values(["season", "week", "start_date" if "start_date" in games else "id"])


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def fetch_season_team_stats(season: int, api_key: str) -> pd.DataFrame:
    """Fetch advanced team statistics for a season."""
    rows = fetch_json(
        "/stats/season/advanced",
        {"year": season, "excludeGarbageTime": "true", "classification": "fbs"},
        api_key,
    )
    if not rows:
        return pd.DataFrame()

    stats = pd.json_normalize(rows, sep="_")
    team_col = next((c for c in ("team", "school") if c in stats.columns), None)
    if team_col:
        stats["team_key"] = stats[team_col].map(normalize_team_name)
        if team_col != "team_key":
            stats.rename(columns={team_col: "team"}, inplace=True)
    stats["season"] = season
    return stats


def build_training_dataset(
    training_seasons: Iterable[int] = DEFAULT_TRAINING_SEASONS,
    test_season: int = DEFAULT_TEST_SEASON,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a regular-season training frame and isolated holdout frame."""
    api_key = get_cfbd_api_key()
    all_seasons = list(training_seasons) + [test_season]

    games = fetch_regular_season_games(all_seasons, api_key)
    if games.empty:
        return pd.DataFrame(), pd.DataFrame()

    training_games = games[games["season"].isin(list(training_seasons))].copy()
    test_games = games[games["season"] == test_season].copy()

    return training_games, test_games


def summarize_dataset(games: pd.DataFrame) -> dict:
    if games.empty:
        return {"games": 0, "seasons": [], "teams": 0, "completed": 0}

    completed = 0
    if "completed" in games.columns:
        completed = int(games["completed"].fillna(False).astype(bool).sum())
    elif {"homePoints", "awayPoints"}.issubset(games.columns):
        completed = int(games[["homePoints", "awayPoints"]].notna().all(axis=1).sum())

    teams = set(games["home_team_key"]) | set(games["away_team_key"])
    return {
        "games": len(games),
        "seasons": sorted(games["season"].dropna().astype(int).unique().tolist()),
        "teams": len(teams),
        "completed": completed,
    }


def save_datasets(training: pd.DataFrame, testing: pd.DataFrame) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    training.to_csv(DATA_DIR / "training_games_2020_2025.csv", index=False)
    testing.to_csv(DATA_DIR / "holdout_games_2026.csv", index=False)
