"""Download StatsBomb open-data shots and cache them locally as flat CSV files."""
from __future__ import annotations

import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from statsbombpy import sb

from .config import COMPETITIONS, RAW_DIR

SHOT_COLUMNS = [
    "id", "match_id", "period", "minute", "second", "team", "player",
    "possession_team", "play_pattern", "under_pressure", "location",
    "shot_outcome", "shot_statsbomb_xg", "shot_body_part", "shot_type",
    "shot_technique", "shot_first_time", "shot_aerial_won",
    "shot_one_on_one", "shot_open_goal", "shot_deflected",
    "shot_freeze_frame",
]


def _cache_path(competition_id: int, season_id: int, cache_dir: Path) -> Path:
    return cache_dir / f"shots_{competition_id}_{season_id}.csv"


def _flatten(events: pd.DataFrame, label: str) -> pd.DataFrame:
    """Keep only shots, make sure every expected column exists, flatten nested fields."""
    shots = events[events["type"] == "Shot"].copy()
    for col in SHOT_COLUMNS:
        if col not in shots.columns:
            shots[col] = pd.NA
    shots = shots[SHOT_COLUMNS].copy()
    shots["x"] = shots["location"].apply(lambda loc: loc[0])
    shots["y"] = shots["location"].apply(lambda loc: loc[1])
    shots["freeze_frame_json"] = shots["shot_freeze_frame"].apply(
        lambda ff: json.dumps(ff) if isinstance(ff, list) else ""
    )
    shots["competition"] = label
    return shots.drop(columns=["location", "shot_freeze_frame"])


def _fetch_match(match_id: int, label: str, match_dir: Path) -> None:
    """Download one match and save its shots atomically (safe to interrupt)."""
    out = match_dir / f"{match_id}.csv"
    if out.exists():
        return
    events = sb.events(match_id=match_id)
    shots = _flatten(events, label)
    tmp = out.with_suffix(".tmp")
    shots.to_csv(tmp, index=False)
    tmp.replace(out)


def download_competition(
    competition_id: int,
    season_id: int,
    label: str,
    cache_dir: Path = RAW_DIR,
    max_matches: int | None = None,
    workers: int = 8,
) -> pd.DataFrame:
    """Fetch every match of a competition-season and return its shots.

    Each match is cached as its own file, so an interrupted download resumes
    where it stopped and a half-written file can never corrupt the cache.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    final_path = _cache_path(competition_id, season_id, cache_dir)
    if final_path.exists():
        return pd.read_csv(final_path)

    warnings.filterwarnings("ignore")
    matches = sb.matches(competition_id=competition_id, season_id=season_id)
    match_ids = matches["match_id"].astype(int).tolist()
    if max_matches:
        match_ids = match_ids[:max_matches]

    match_dir = cache_dir / f"matches_{competition_id}_{season_id}"
    match_dir.mkdir(exist_ok=True)
    todo = [m for m in match_ids if not (match_dir / f"{m}.csv").exists()]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_fetch_match, m, label, match_dir) for m in todo]
        for fut in futures:
            fut.result()  # re-raise any download error

    frames = [pd.read_csv(match_dir / f"{m}.csv") for m in match_ids]
    shots = pd.concat(frames, ignore_index=True)
    shots.to_csv(final_path, index=False)
    return shots


def load_all_shots(cache_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load every cached competition (does not download anything)."""
    frames = []
    for comp_id, season_id, _ in COMPETITIONS:
        path = _cache_path(comp_id, season_id, cache_dir)
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(
            "No cached shot data found. Run `python scripts/download_data.py` first."
        )
    return pd.concat(frames, ignore_index=True)
