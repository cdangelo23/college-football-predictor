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
    key = ""
    try:
        key = str(st.secrets.get("CFBD_API_KEY", "")).strip()
    except Exception:
        key = ""
    if not key:
        key = os.getenv("CFBD_API_KEY", "").strip()
    if not key:
        raise CFBDConfigError("CFBD_API_KEY is not configured. Add it to Streamlit Secrets.")
    return key


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def fetch_json(endpoint: str, params: Dict, api_key: str) -> list:
    url = f"{CFBD_BASE_URL}{endpoint}"
    response = requests.get(url, headers={"Authorization": f"Bearer {api_key}"}, params=params, timeout=60)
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
    for old, new in {"&": "and", "university": ""}.items():
        text = text.replace(old, new)
    return " ".join(text.replace(".", "").split())


def _normalize_games(rows: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    games = pd.DataFrame(rows)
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
    games = games.drop_duplicates(subset=["id"]).dropna(subset=["id", "season", "week", "home_team_key", "away_team_key"])
    return games.sort_values(["season", "week", "start_date" if "start_date" in games else "id"])


def fetch_regular_season_games(seasons: Iterable[int], api_key: str) -> pd.DataFrame:
    frames = []
    for season in seasons:
        rows = fetch_json("/games", {"year": season, "seasonType": "regular", "classification": "fbs"}, api_key)
        if rows:
            frames.append(_normalize_games(rows))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_postseason_games(season: int, api_key: str) -> pd.DataFrame:
    rows = fetch_json("/games", {"year": season, "seasonType": "postseason", "classification": "fbs"}, api_key)
    games = _normalize_games(rows)
    if games.empty:
        return games
    # Exclude conference title games, retaining bowls and CFP games.
    notes = games.get("notes", pd.Series("", index=games.index)).fillna("").astype(str)
    conference_title = notes.str.contains(
        r"(?:ACC|SEC|Big\s*(?:Ten|12)|Big\s*East|Pac-\s*12|Pac-\s*10|WAC|Conference\s*USA|C-USA|Mountain\s*West|MAC|Sun\s*Belt|American|AAC|SWAC|MEAC|Ivy|FCS)\s+(?:Football\s+)?Championship|Conference\s+Championship",
        case=False, regex=True,
    )
    return games.loc[~conference_title].copy()


def normalize_market_lines(rows: list) -> pd.DataFrame:
    """Create one median market line per CFBD game ID from available providers."""
    columns = [
        "id", "market_home_margin", "market_total",
        "spread_provider_count", "total_provider_count",
    ]

    def empty_lines() -> pd.DataFrame:
        empty = pd.DataFrame(columns=columns)
        empty["id"] = pd.Series(dtype="int64")
        return empty

    records = []
    for row in rows:
        if not isinstance(row, dict) or row.get("id") is None:
            raise RuntimeError("Unexpected CFBD lines response: each game must include an id.")
        lines = row.get("lines") or []
        if not isinstance(lines, list):
            raise RuntimeError(f"Unexpected CFBD lines response for game {row['id']}: lines must be a list.")
        for line in lines:
            if not isinstance(line, dict):
                raise RuntimeError(f"Unexpected CFBD lines response for game {row['id']}: invalid provider line.")
            provider = str(line.get("provider") or "").strip()
            if not provider:
                raise RuntimeError(f"Unexpected CFBD lines response for game {row['id']}: provider is missing.")
            spread = pd.to_numeric(line.get("spread"), errors="coerce")
            total = pd.to_numeric(line.get("overUnder"), errors="coerce")
            records.append({
                "id": pd.to_numeric(row["id"], errors="coerce"),
                "provider": provider,
                # CFBD reports the home team's handicap; negate it for home-margin convention.
                "market_home_margin": -spread if pd.notna(spread) else float("nan"),
                "market_total": total,
            })

    if not records:
        return empty_lines()
    provider_lines = pd.DataFrame(records).dropna(subset=["id"])
    if provider_lines.empty:
        return empty_lines()
    per_provider = (
        provider_lines.groupby(["id", "provider"], as_index=False)
        .agg(
            market_home_margin=("market_home_margin", "median"),
            market_total=("market_total", "median"),
        )
    )
    return (
        per_provider.groupby("id", as_index=False)
        .agg(
            market_home_margin=("market_home_margin", "median"),
            market_total=("market_total", "median"),
            spread_provider_count=("market_home_margin", "count"),
            total_provider_count=("market_total", "count"),
        )
    )


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def fetch_market_lines(season: int, api_key: str) -> pd.DataFrame:
    rows = fetch_json("/lines", {"year": season, "seasonType": "regular"}, api_key)
    return normalize_market_lines(rows)


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def fetch_team_assets(api_key: str) -> Dict[str, Dict[str, str]]:
    rows = fetch_json("/teams", {}, api_key)
    assets: Dict[str, Dict[str, str]] = {}
    for row in rows:
        school = row.get("school")
        if not school:
            continue
        logos = row.get("logos") or []
        assets[normalize_team_name(school)] = {
            "abbreviation": str(row.get("abbreviation") or school),
            "color": str(row.get("color") or "#64748b").strip().replace("#", ""),
            "alt_color": str(row.get("altColor") or "#ffffff").strip().replace("#", ""),
            "logo": str(logos[0]) if logos else "",
        }
    return assets


def build_training_dataset(training_seasons: Iterable[int] = DEFAULT_TRAINING_SEASONS, test_season: int = DEFAULT_TEST_SEASON) -> tuple[pd.DataFrame, pd.DataFrame]:
    api_key = get_cfbd_api_key()
    games = fetch_regular_season_games(list(training_seasons) + [test_season], api_key)
    if games.empty:
        return pd.DataFrame(), pd.DataFrame()
    return games[games["season"].isin(list(training_seasons))].copy(), games[games["season"] == test_season].copy()


def build_postseason_dataset(training_seasons: Iterable[int] = DEFAULT_TRAINING_SEASONS, test_season: int = DEFAULT_TEST_SEASON) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return 2020-25 training, 2026 regular-season history, and bowl/CFP holdout."""
    api_key = get_cfbd_api_key()
    regular = fetch_regular_season_games(list(training_seasons) + [test_season], api_key)
    if regular.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    training = regular[regular["season"].isin(list(training_seasons))].copy()
    current_regular = regular[regular["season"] == test_season].copy()
    postseason = fetch_postseason_games(test_season, api_key)
    return training, current_regular, postseason


def summarize_dataset(games: pd.DataFrame) -> dict:
    if games.empty:
        return {"games": 0, "seasons": [], "teams": 0, "completed": 0}
    if "completed" in games.columns:
        completed = int(games["completed"].fillna(False).astype(bool).sum())
    elif {"homePoints", "awayPoints"}.issubset(games.columns):
        completed = int(games[["homePoints", "awayPoints"]].notna().all(axis=1).sum())
    else:
        completed = 0
    teams = set(games["home_team_key"]) | set(games["away_team_key"])
    return {"games": len(games), "seasons": sorted(games["season"].dropna().astype(int).unique().tolist()), "teams": len(teams), "completed": completed}


def save_datasets(training: pd.DataFrame, testing: pd.DataFrame) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    training.to_csv(DATA_DIR / "training_games_2020_2025.csv", index=False)
    testing.to_csv(DATA_DIR / "holdout_games_2026.csv", index=False)
