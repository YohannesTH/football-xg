"""Metrics and plots for judging an xG model."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .config import FIGURES_DIR, PITCH_LENGTH, PITCH_WIDTH


def score(y_true, y_prob) -> dict:
    """Log loss and Brier score (lower is better), ROC AUC (higher is better)."""
    return {
        "log_loss": log_loss(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def plot_calibration(y_true, probs: dict, path=FIGURES_DIR / "calibration.png") -> None:
    """Reliability diagram: predicted xG (x) versus observed goal rate (y)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 0.6], [0, 0.6], "k--", label="Perfect calibration")
    for name, p in probs.items():
        frac, mean_pred = calibration_curve(y_true, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", label=name)
    ax.set_xlabel("Mean predicted xG")
    ax.set_ylabel("Observed goal rate")
    ax.set_title("Calibration (out-of-fold predictions)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_xg_map(shots: pd.DataFrame, xg: np.ndarray, path=FIGURES_DIR / "xg_by_location.png") -> None:
    """Average predicted xG across the attacking half (hexbin)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    hb = ax.hexbin(shots["x"], shots["y"], C=xg, reduce_C_function=np.mean,
                   gridsize=22, extent=(60, PITCH_LENGTH, 0, PITCH_WIDTH),
                   cmap="viridis", mincnt=5)
    fig.colorbar(hb, ax=ax, label="Mean xG per shot")
    ax.axvline(PITCH_LENGTH, color="white", lw=2)
    ax.set_xlim(60, PITCH_LENGTH)
    ax.set_ylim(0, PITCH_WIDTH)
    ax.set_title("Where xG comes from (attacking half)")
    ax.set_xlabel("x (yards, goal at 120)")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _normal_two_sided_pvalue(z: np.ndarray) -> np.ndarray:
    """Two-sided p-value 2 * (1 - Phi(|z|)) under the standard normal distribution."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.fromiter(
        (math.erfc(abs(float(val)) * inv_sqrt2) for val in z),
        dtype=float,
        count=len(z),
    )


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted p-values across all teams in the table."""
    m = len(p_values)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p_values)
    sorted_p = np.asarray(p_values, dtype=float)[order]
    ranks = np.arange(1, m + 1, dtype=float)
    adjusted = np.minimum.accumulate((sorted_p * m / ranks)[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adjusted
    return out


def team_over_under(shots: pd.DataFrame, xg: np.ndarray, competition: str, top: int = 8) -> pd.DataFrame:
    """Goals minus xG and Poisson-binomial uncertainty per team within one competition.

    Each shot i is modelled as an independent Bernoulli(p_i) trial where p_i is its xG,
    giving mean sum(p_i) and variance sum(p_i * (1 - p_i)). Under the normal approximation,
    z_score = (goals - sum(p_i)) / sqrt(sum(p_i * (1 - p_i))). Both raw two-sided p-values
    and Benjamini-Hochberg adjusted p-values (accounting for testing all teams) are returned.
    """
    mask = shots["competition"] == competition
    df = shots.loc[mask].copy()
    p = np.clip(np.asarray(xg, dtype=float)[mask.to_numpy()], 0.0, 1.0)
    df["xg"] = p
    df["xg_var"] = p * (1.0 - p)
    df["goal"] = (df["shot_outcome"] == "Goal").astype(int)

    out = df.groupby("team").agg(
        shots=("goal", "size"),
        goals=("goal", "sum"),
        xg=("xg", "sum"),
        _xg_var=("xg_var", "sum"),
    )
    out["goals_minus_xg"] = out["goals"] - out["xg"]
    sd = np.sqrt(out["_xg_var"].to_numpy())
    diff = out["goals_minus_xg"].to_numpy()
    z = np.zeros_like(diff, dtype=float)
    np.divide(diff, sd, out=z, where=sd > 0)
    zero_var_nonzero_diff = (sd == 0) & (diff != 0)
    z[zero_var_nonzero_diff] = np.sign(diff[zero_var_nonzero_diff]) * np.inf
    out["z_score"] = z
    out["p_value"] = _normal_two_sided_pvalue(z)
    out["p_adj"] = _benjamini_hochberg(out["p_value"].to_numpy())
    out = out.drop(columns=["_xg_var"]).sort_values("goals_minus_xg", ascending=False)
    return out.round({"xg": 2, "goals_minus_xg": 2, "z_score": 2, "p_value": 4, "p_adj": 4})


def plot_team_over_under(table: pd.DataFrame, title: str, path=FIGURES_DIR / "team_over_under.png") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = table.sort_values("goals_minus_xg")
    colors = ["#c0392b" if v < 0 else "#27ae60" for v in ordered["goals_minus_xg"]]

    if "z_score" in ordered.columns:
        fig, (ax_diff, ax_z) = plt.subplots(1, 2, figsize=(10, 7), sharey=True)
        ax_diff.barh(ordered.index, ordered["goals_minus_xg"], color=colors)
        ax_diff.axvline(0, color="black", lw=0.8)
        ax_diff.set_xlabel("Goals minus xG (season total)")

        z_vals = ordered["z_score"].to_numpy(dtype=float)
        ax_z.barh(ordered.index, z_vals, color=colors, alpha=0.85)
        ax_z.axvline(0, color="black", lw=0.8)
        ax_z.axvline(-1.96, color="#555555", ls="--", lw=1.0, label="95% bounds (|z| = 1.96)")
        ax_z.axvline(1.96, color="#555555", ls="--", lw=1.0)
        finite_z = np.abs(z_vals[np.isfinite(z_vals)])
        xlim = max(2.4, float(finite_z.max()) + 0.3) if len(finite_z) else 2.4
        ax_z.set_xlim(-xlim, xlim)
        ax_z.set_xlabel("Poisson-binomial z-score")
        ax_z.legend(loc="lower right", fontsize=8)
        fig.suptitle(title)
    else:
        fig, ax_diff = plt.subplots(figsize=(7, 7))
        ax_diff.barh(ordered.index, ordered["goals_minus_xg"], color=colors)
        ax_diff.axvline(0, color="black", lw=0.8)
        ax_diff.set_xlabel("Goals minus xG (season total)")
        ax_diff.set_title(title)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
