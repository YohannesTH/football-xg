"""Unit tests for the Streamlit dashboard helpers and app smoke test."""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from xg.dashboard import (
    match_summary, plot_shot_map, plot_xg_timeline, xg_timeline_series,
)


def _sample_shots():
    return pd.DataFrame({
        "match_id": [1, 1, 1, 2],
        "period": [1, 1, 2, 1],
        "minute": [10, 42, 75, 20],
        "second": [30, 0, 15, 0],
        "competition": ["PL", "PL", "PL", "PL"],
        "team": ["Team A", "Team B", "Team A", "Team A"],
        "player": ["Player 1", "Player 2", "Player 1", "Player 1"],
        "shot_outcome": ["Goal", "Saved", "Saved", "Goal"],
        "shot_body_part": ["Right Foot", "Left Foot", "Head", "Right Foot"],
        "shot_type": ["Open Play", "Open Play", "Open Play", "Open Play"],
        "x": [110.0, 102.0, 108.0, 112.0],
        "y": [40.0, 35.0, 44.0, 39.0],
    })


def test_match_summary_handles_normal_and_single_team_matches():
    shots = _sample_shots()
    xg = np.array([0.4, 0.2, 0.1, 0.5])

    summary = match_summary(shots, xg, "PL", "Team A")
    assert list(summary["match_id"]) == [1, 2]

    m1 = summary.loc[summary["match_id"] == 1].iloc[0]
    assert m1["opponent"] == "Team B"
    assert m1["team_goals"] == 1 and m1["opp_goals"] == 0
    assert math.isclose(m1["team_xg"], 0.5)
    assert math.isclose(m1["opp_xg"], 0.2)

    m2 = summary.loc[summary["match_id"] == 2].iloc[0]
    assert m2["opponent"] == "Opponent (0 shots)"
    assert m2["opp_shots"] == 0


def test_xg_timeline_series_accumulates_chronologically():
    shots = _sample_shots().iloc[:3]
    xg = np.array([0.4, 0.2, 0.1])

    series = xg_timeline_series(shots, xg, "Team A")
    assert series["cum_xg"].iloc[0] == 0.0
    assert math.isclose(series["cum_xg"].iloc[-1], 0.5)
    assert series["goal"].tolist() == [False, True, False, False]


def test_dashboard_plots_render_cleanly():
    shots = _sample_shots().iloc[:3]
    xg = np.array([0.4, 0.2, 0.1])

    fig_map = plot_shot_map(shots.loc[shots["team"] == "Team A"], xg[[0, 2]], "Test map")
    assert len(fig_map.axes) == 1
    plt.close(fig_map)

    fig_tl = plot_xg_timeline(shots, xg, "Team A", "Team B")
    assert len(fig_tl.axes) == 1
    plt.close(fig_tl)


def test_streamlit_app_smoke():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert len(at.dataframe) >= 2
