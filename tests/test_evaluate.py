"""Unit tests for team over/under-performance and Poisson-binomial uncertainty."""
import math

import numpy as np
import pandas as pd

from xg.evaluate import plot_team_over_under, team_over_under


def test_team_over_under_poisson_binomial_z_and_p():
    # Team A: heterogeneous probabilities [0.1, 0.9, 0.5, 0.5]
    # sum(p) = 2.0, sum(p*(1-p)) = 0.09 + 0.09 + 0.25 + 0.25 = 0.68
    # goals = 3 -> diff = +1.0, z = 1.0 / sqrt(0.68)
    # Team B: [0.2, 0.2, 0.2, 0.2], goals = 0 -> diff = -0.8, var = 4*0.16 = 0.64, z = -1.0
    shots = pd.DataFrame({
        "competition": ["PL"] * 8 + ["Other"],
        "team": ["A"] * 4 + ["B"] * 4 + ["A"],
        "shot_outcome": ["Goal", "Goal", "Goal", "Saved", "Saved", "Saved", "Saved", "Saved", "Goal"],
    }, index=[10, 11, 12, 13, 20, 21, 22, 23, 99])
    xg = np.array([0.1, 0.9, 0.5, 0.5, 0.2, 0.2, 0.2, 0.2, 0.99])

    table = team_over_under(shots, xg, "PL")
    assert list(table.index) == ["A", "B"]

    expected_z_a = 1.0 / math.sqrt(0.68)
    expected_p_a = math.erfc(expected_z_a / math.sqrt(2.0))
    assert math.isclose(table.loc["A", "z_score"], round(expected_z_a, 2))
    assert math.isclose(table.loc["A", "p_value"], round(expected_p_a, 4))

    expected_z_b = -0.8 / math.sqrt(0.64)
    expected_p_b = math.erfc(abs(expected_z_b) / math.sqrt(2.0))
    assert math.isclose(table.loc["B", "z_score"], round(expected_z_b, 2))
    assert math.isclose(table.loc["B", "p_value"], round(expected_p_b, 4))

    # BH adjustment across 2 teams: smallest p is p_a (rank 1 -> 2*p_a), larger is p_b (rank 2 -> p_b)
    # Since 2*p_a < p_b? Here 2*0.225 = 0.450 > 0.3173, so monotonicity sets both to p_b.
    assert math.isclose(table.loc["A", "p_adj"], round(expected_p_b, 4))
    assert math.isclose(table.loc["B", "p_adj"], round(expected_p_b, 4))


def test_team_over_under_zero_variance_when_matching_expected():
    shots = pd.DataFrame({
        "competition": ["PL", "PL"],
        "team": ["Exact", "Exact"],
        "shot_outcome": ["Goal", "Saved"],
    })
    xg = np.array([1.0, 0.0])

    table = team_over_under(shots, xg, "PL")
    assert table.loc["Exact", "z_score"] == 0.0
    assert table.loc["Exact", "p_value"] == 1.0
    assert table.loc["Exact", "p_adj"] == 1.0


def test_team_over_under_bh_adjustment_orders_and_caps():
    # Create 4 teams with distinct p-values; verify BH preserves monotonicity and caps at 1.0.
    rows = []
    xg_vals = []
    # Team High: 100 shots at p=0.1 -> mean=10, var=9, sd=3; 19 goals -> z=3.0 (p ~ 0.0027)
    for i in range(100):
        rows.append(("PL", "High", "Goal" if i < 19 else "Saved"))
        xg_vals.append(0.1)
    # Team Mid: 100 shots at p=0.1 -> 13 goals -> z=1.0 (p ~ 0.3173)
    for i in range(100):
        rows.append(("PL", "Mid", "Goal" if i < 13 else "Saved"))
        xg_vals.append(0.1)
    # Team Low: 100 shots at p=0.1 -> 10 goals -> z=0.0 (p = 1.0)
    for i in range(100):
        rows.append(("PL", "Low", "Goal" if i < 10 else "Saved"))
        xg_vals.append(0.1)
    # Team Slight: 100 shots at p=0.1 -> 8 goals -> z=-0.67 (p ~ 0.505)
    for i in range(100):
        rows.append(("PL", "Slight", "Goal" if i < 8 else "Saved"))
        xg_vals.append(0.1)

    shots = pd.DataFrame(rows, columns=["competition", "team", "shot_outcome"])
    table = team_over_under(shots, np.array(xg_vals), "PL")

    assert table.loc["High", "p_value"] < 0.01
    assert math.isclose(table.loc["High", "p_adj"], round(4 * table.loc["High", "p_value"], 4), abs_tol=5e-4)
    assert (table["p_adj"] >= table["p_value"]).all()
    assert (table["p_adj"] <= 1.0).all()
    assert table.loc["Low", "p_adj"] == 1.0


def test_plot_team_over_under_saves_png(tmp_path):
    table = pd.DataFrame({
        "shots": [500, 450],
        "goals": [60, 30],
        "xg": [50.0, 40.0],
        "goals_minus_xg": [10.0, -10.0],
        "z_score": [1.5, -1.6],
        "p_value": [0.1336, 0.1096],
        "p_adj": [0.1336, 0.1336],
    }, index=["Team A", "Team B"])
    out = tmp_path / "team_over_under.png"
    plot_team_over_under(table, "Test", path=out)
    assert out.exists() and out.stat().st_size > 0
