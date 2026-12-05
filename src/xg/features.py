"""Turn raw StatsBomb shot rows into model-ready features.

Geometry conventions (StatsBomb): pitch is 120 x 80, the attacking goal is at
x = 120 with posts at y = 36 and y = 44.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import GOAL_WIDTH, GOAL_X, GOAL_Y, POST_LEFT, POST_RIGHT

NUMERIC_FEATURES = [
    "distance", "angle", "n_defenders_in_cone", "gk_distance", "gk_off_line",
    "first_time", "under_pressure", "aerial_won", "one_on_one", "open_goal",
    "deflected",
]
CATEGORICAL_FEATURES = ["body_part", "shot_type", "technique", "play_pattern"]
BASELINE_FEATURES = ["distance", "angle"]


def distance_to_goal(x, y):
    """Euclidean distance from the shot to the centre of the goal mouth."""
    return np.sqrt((GOAL_X - np.asarray(x)) ** 2 + (GOAL_Y - np.asarray(y)) ** 2)


def shot_angle(x, y):
    """Angle (radians) the goal mouth subtends at the shot location.

    With a, b the distances to the two posts and w the goal width, the law of
    cosines gives  theta = arccos((a^2 + b^2 - w^2) / (2ab)).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    a = np.hypot(POST_LEFT[0] - x, POST_LEFT[1] - y)
    b = np.hypot(POST_RIGHT[0] - x, POST_RIGHT[1] - y)
    cos_theta = (a**2 + b**2 - GOAL_WIDTH**2) / (2 * a * b)
    return np.arccos(np.clip(cos_theta, -1.0, 1.0))


def _in_triangle(p, a, b, c) -> bool:
    """True if point p lies inside triangle abc (barycentric sign test)."""
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

    d1, d2, d3 = sign(p, a, b), sign(p, b, c), sign(p, c, a)
    has_neg = d1 < 0 or d2 < 0 or d3 < 0
    has_pos = d1 > 0 or d2 > 0 or d3 > 0
    return not (has_neg and has_pos)


def freeze_frame_features(x: float, y: float, freeze_json: str | float) -> dict:
    """Defender and goalkeeper context from the freeze frame at the moment of the shot.

    * n_defenders_in_cone: outfield opponents inside the triangle shot-post-post
    * gk_distance: distance from the shot to the goalkeeper
    * gk_off_line: how far the goalkeeper is in front of the goal line
    """
    empty = {"n_defenders_in_cone": np.nan, "gk_distance": np.nan, "gk_off_line": np.nan}
    if not isinstance(freeze_json, str) or not freeze_json:
        return empty
    players = json.loads(freeze_json)
    shot = (x, y)
    n_def, gk_dist, gk_off = 0, np.nan, np.nan
    for p in players:
        if p.get("teammate"):
            continue
        loc = p["location"]
        if p["position"]["name"] == "Goalkeeper":
            gk_dist = float(np.hypot(loc[0] - x, loc[1] - y))
            gk_off = float(GOAL_X - loc[0])
        elif _in_triangle(tuple(loc), shot, POST_LEFT, POST_RIGHT):
            n_def += 1
    return {"n_defenders_in_cone": n_def, "gk_distance": gk_dist, "gk_off_line": gk_off}


def filter_shots(shots: pd.DataFrame) -> pd.DataFrame:
    """Keep open-play-style shots: drop penalties and penalty shoot-outs.

    Penalties are a different process (about 0.76 xG each) and would distort
    the geometry-driven model.
    """
    keep = (shots["shot_type"] != "Penalty") & (shots["period"] <= 4)
    return shots.loc[keep].reset_index(drop=True)


def build_features(shots: pd.DataFrame) -> pd.DataFrame:
    """Return a feature frame aligned row-for-row with `shots`."""
    feats = pd.DataFrame(index=shots.index)
    feats["distance"] = distance_to_goal(shots["x"], shots["y"])
    feats["angle"] = shot_angle(shots["x"], shots["y"])

    ff = [
        freeze_frame_features(x, y, j)
        for x, y, j in zip(shots["x"], shots["y"], shots["freeze_frame_json"])
    ]
    feats = pd.concat([feats, pd.DataFrame(ff, index=shots.index)], axis=1)

    for name, col in [
        ("first_time", "shot_first_time"), ("under_pressure", "under_pressure"),
        ("aerial_won", "shot_aerial_won"), ("one_on_one", "shot_one_on_one"),
        ("open_goal", "shot_open_goal"), ("deflected", "shot_deflected"),
    ]:
        feats[name] = (shots[col] == True).astype(int)  # noqa: E712

    feats["body_part"] = shots["shot_body_part"].fillna("Unknown")
    feats["shot_type"] = shots["shot_type"].fillna("Unknown")
    feats["technique"] = shots["shot_technique"].fillna("Unknown")
    feats["play_pattern"] = shots["play_pattern"].fillna("Unknown")
    return feats


def build_target(shots: pd.DataFrame) -> pd.Series:
    """1 if the shot was a goal, else 0."""
    return (shots["shot_outcome"] == "Goal").astype(int)
