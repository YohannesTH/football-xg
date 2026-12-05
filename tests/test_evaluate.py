"""Unit tests for team over/under-performance and Poisson-binomial uncertainty."""
import math

import numpy as np
import pandas as pd

from xg.evaluate import (
    fit_finishing_prior, player_finishing, plot_player_finishing,
    plot_team_over_under, team_over_under,
)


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


def test_player_finishing_shrinks_low_volume_more_than_high_volume():
    # LowVol: 20 shots at 0.10 xG (E=2.0), 6 goals -> raw = 3.0
    # HighVol: 200 shots at 0.10 xG (E=20.0), 30 goals -> raw = 1.5
    rows = [("LowVol", "Goal" if i < 6 else "Saved") for i in range(20)]
    rows += [("HighVol", "Goal" if i < 30 else "Saved") for i in range(200)]
    shots = pd.DataFrame(rows, columns=["player", "shot_outcome"])
    xg = np.full(len(shots), 0.10)

    table = player_finishing(shots, xg, prior_xg=10.0)
    # Posterior means:
    # LowVol: (10 + 6) / (10 + 2) = 16 / 12 = 1.333
    # HighVol: (10 + 30) / (10 + 20) = 40 / 30 = 1.333 (same shrunk score here!)
    # LowVol shrinkage_weight = 10 / 12 = 0.833; HighVol = 10 / 30 = 0.333
    assert math.isclose(table.loc["LowVol", "raw_multiplier"], 3.0)
    assert math.isclose(table.loc["HighVol", "raw_multiplier"], 1.5)
    assert math.isclose(table.loc["LowVol", "shrunk_multiplier"], round(16 / 12, 3))
    assert math.isclose(table.loc["HighVol", "shrunk_multiplier"], round(40 / 30, 3))
    assert table.loc["LowVol", "shrinkage_weight"] > table.loc["HighVol", "shrinkage_weight"]
    assert math.isclose(table.loc["LowVol", "shrinkage_weight"], round(10 / 12, 3))
    assert math.isclose(table.loc["HighVol", "shrinkage_weight"], round(10 / 30, 3))


def test_fit_finishing_prior_recovers_dispersion_and_handles_underdispersion():
    # Overdispersed: one player 10 goals on 5 xG, one player 0 goals on 5 xG.
    rows = [("Hot", "Goal" if i < 10 else "Saved") for i in range(50)]
    rows += [("Cold", "Saved") for _ in range(50)]
    shots = pd.DataFrame(rows, columns=["player", "shot_outcome"])
    xg = np.full(100, 0.10)

    alpha, beta = fit_finishing_prior(shots, xg)
    assert math.isclose(alpha, beta)
    assert 0 < beta < 10.0  # E=5 each, V=4.5 each, (G-E)^2=25 -> excess=(50-9)/50=0.82 -> k~1.22

    # Underdispersed (zero error relative to expected): collapses prior to inf -> multiplier 1.0
    exact_rows = [("P1", "Goal" if i < 5 else "Saved") for i in range(50)]
    exact_rows += [("P2", "Goal" if i < 5 else "Saved") for i in range(50)]
    exact_shots = pd.DataFrame(exact_rows, columns=["player", "shot_outcome"])
    alpha_u, beta_u = fit_finishing_prior(exact_shots, xg)
    assert math.isinf(alpha_u) and math.isinf(beta_u)

    table = player_finishing(exact_shots, xg)
    assert (table["shrunk_multiplier"] == 1.0).all()
    assert (table["shrinkage_weight"] == 1.0).all()
    assert (table["posterior_sd"] == 0.0).all()


def test_player_finishing_handles_zero_xg_and_min_shots():
    shots = pd.DataFrame({
        "player": ["ZeroXG", "High1", "High2"],
        "shot_outcome": ["Saved", "Goal", "Saved"],
    })
    xg = np.array([0.0, 0.5, 0.5])
    table = player_finishing(shots, xg, prior_xg=10.0, min_shots=1)
    assert np.isnan(table.loc["ZeroXG", "raw_multiplier"])
    assert math.isclose(table.loc["ZeroXG", "shrunk_multiplier"], 1.0)

    filtered = player_finishing(shots, xg, prior_xg=10.0, min_shots=2)
    assert list(filtered.index) == []


def test_plot_player_finishing_saves_png(tmp_path):
    table = pd.DataFrame({
        "shots": [20, 200],
        "goals": [6, 30],
        "xg": [2.0, 20.0],
        "goals_minus_xg": [4.0, 10.0],
        "raw_multiplier": [3.0, 1.5],
        "shrunk_multiplier": [1.027, 1.06],
        "shrinkage_weight": [0.987, 0.881],
        "posterior_sd": [0.08, 0.075],
    }, index=["Player One", "Player Two"])
    out = tmp_path / "player_finishing.png"
    plot_player_finishing(table, prior_xg=147.2, min_shots=20, path=out)
    assert out.exists() and out.stat().st_size > 0
