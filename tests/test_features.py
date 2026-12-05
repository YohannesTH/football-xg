"""Unit tests for the geometry and feature code. Run with: pytest"""
import json
import math

import numpy as np
import pandas as pd

from xg.features import (
    build_features, build_target, distance_to_goal, filter_shots,
    freeze_frame_features, shot_angle,
)


def test_distance_from_penalty_spot_is_12():
    assert math.isclose(float(distance_to_goal(108, 40)), 12.0)


def test_distance_is_zero_at_goal_centre():
    assert math.isclose(float(distance_to_goal(120, 40)), 0.0)


def test_angle_central_is_larger_than_tight_angle():
    central = float(shot_angle(108, 40))
    tight = float(shot_angle(118, 5))
    assert central > tight


def test_angle_closer_is_larger_when_centred():
    assert float(shot_angle(110, 40)) > float(shot_angle(100, 40))


def test_angle_on_goal_line_between_posts_is_pi():
    # Standing on the goal line between the posts, the goal spans 180 degrees.
    assert math.isclose(float(shot_angle(120, 40)), math.pi, rel_tol=1e-6)


def test_angle_is_symmetric_about_the_centre_line():
    assert math.isclose(float(shot_angle(105, 30)), float(shot_angle(105, 50)))


def _frame(players):
    return json.dumps(players)


def test_freeze_frame_counts_defenders_in_cone_and_gk():
    players = [
        {"teammate": False, "location": [116.0, 40.0], "position": {"name": "Center Back"}},   # in cone
        {"teammate": False, "location": [100.0, 10.0], "position": {"name": "Left Back"}},     # far away
        {"teammate": True, "location": [114.0, 40.0], "position": {"name": "Striker"}},        # teammate: ignored
        {"teammate": False, "location": [118.0, 40.0], "position": {"name": "Goalkeeper"}},    # keeper
    ]
    out = freeze_frame_features(108.0, 40.0, _frame(players))
    assert out["n_defenders_in_cone"] == 1
    assert math.isclose(out["gk_distance"], 10.0)
    assert math.isclose(out["gk_off_line"], 2.0)


def test_freeze_frame_missing_returns_nan():
    out = freeze_frame_features(100.0, 40.0, "")
    assert all(np.isnan(v) for v in out.values())


def _shots():
    return pd.DataFrame({
        "x": [108.0, 100.0, 108.0], "y": [40.0, 30.0, 40.0], "period": [1, 2, 5],
        "shot_type": ["Open Play", "Free Kick", "Penalty"],
        "shot_outcome": ["Goal", "Saved", "Goal"],
        "shot_body_part": ["Right Foot", "Left Foot", "Right Foot"],
        "shot_technique": ["Normal", "Normal", "Normal"],
        "play_pattern": ["Regular Play", "From Free Kick", "Regular Play"],
        "shot_first_time": [True, np.nan, np.nan], "under_pressure": [np.nan, True, np.nan],
        "shot_aerial_won": [np.nan] * 3, "shot_one_on_one": [np.nan] * 3,
        "shot_open_goal": [np.nan] * 3, "shot_deflected": [np.nan] * 3,
        "freeze_frame_json": [""] * 3,
    })


def test_filter_drops_penalties_and_shootouts():
    assert len(filter_shots(_shots())) == 2


def test_target_marks_goals():
    assert build_target(_shots()).tolist() == [1, 0, 1]


def test_build_features_handles_missing_flags():
    feats = build_features(_shots())
    assert feats.loc[0, "first_time"] == 1
    assert feats.loc[1, "first_time"] == 0
    assert feats.loc[1, "under_pressure"] == 1
