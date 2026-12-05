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


def _aggregate_players(shots: pd.DataFrame, xg: np.ndarray) -> pd.DataFrame:
    """Aggregate shots, goals, expected goals and Poisson-binomial variance per player."""
    p = np.clip(np.asarray(xg, dtype=float), 0.0, 1.0)
    df = pd.DataFrame({
        "player": shots["player"].to_numpy(),
        "goal": (shots["shot_outcome"] == "Goal").astype(int).to_numpy(),
        "xg": p,
        "xg_var": p * (1.0 - p),
    })
    return df.groupby("player").agg(
        shots=("goal", "size"),
        goals=("goal", "sum"),
        xg=("xg", "sum"),
        _xg_var=("xg_var", "sum"),
    )


def fit_finishing_prior(
    shots: pd.DataFrame, xg: np.ndarray, center_at_one: bool = True
) -> tuple[float, float]:
    """Estimate Gamma(alpha, beta) prior parameters for player finishing multipliers.

    Uses variance-adjusted empirical Bayes (method of moments) across all players:
        E[(G_j - E_j)^2] = V_j + Var(theta) * E_j^2
    where E_j = sum(p_i) is total expected goals and V_j = sum(p_i * (1 - p_i)) is the
    Poisson-binomial shot variance. Accounting for V_j < E_j prevents the underdispersion
    bias of a naive Poisson-Gamma marginal MLE.

    Returns (alpha, beta) where beta = 1 / Var(theta) acts as prior pseudo-xG and
    alpha = mu_0 * beta (with mu_0 = 1.0 when center_at_one=True).
    """
    if len(shots) == 0:
        raise ValueError("Cannot estimate prior from an empty shot frame.")
    agg = _aggregate_players(shots, xg)
    G = agg["goals"].to_numpy(dtype=float)
    E = agg["xg"].to_numpy(dtype=float)
    V = agg["_xg_var"].to_numpy(dtype=float)
    denom = float(np.sum(E**2))
    if denom <= 0:
        raise ValueError("Cannot estimate prior without positive expected goals.")

    mu_0 = 1.0 if center_at_one else float(np.sum(G) / np.sum(E))
    excess_var = float(np.sum((G - mu_0 * E) ** 2 - V)) / denom
    if excess_var <= 0:
        return (float("inf"), float("inf"))
    beta = (mu_0**2) / excess_var
    alpha = mu_0 * beta
    return (alpha, beta)


def player_finishing(
    shots: pd.DataFrame,
    xg: np.ndarray,
    prior_xg: float | None = None,
    min_shots: int = 1,
) -> pd.DataFrame:
    """Empirical Bayes Gamma-Poisson finishing multipliers per player.

    Models player j's goals as Poisson(theta_j * E_j) with conjugate prior
    theta_j ~ Gamma(alpha, beta), yielding posterior mean (alpha + G_j) / (beta + E_j)
    and shrinkage weight beta / (beta + E_j) pulling low-volume players toward 1.

    If prior_xg is None, (alpha, beta) are estimated across all players before applying
    min_shots so filtering does not bias the prior.
    """
    if prior_xg is None:
        alpha, beta = fit_finishing_prior(shots, xg, center_at_one=True)
    else:
        if prior_xg <= 0:
            raise ValueError("prior_xg must be positive.")
        alpha, beta = float(prior_xg), float(prior_xg)

    out = _aggregate_players(shots, xg).drop(columns=["_xg_var"])
    G = out["goals"].to_numpy(dtype=float)
    E = out["xg"].to_numpy(dtype=float)
    out["goals_minus_xg"] = G - E

    raw = np.full(len(out), np.nan, dtype=float)
    np.divide(G, E, out=raw, where=E > 0)
    out["raw_multiplier"] = raw

    if math.isinf(beta):
        out["shrunk_multiplier"] = 1.0
        out["shrinkage_weight"] = 1.0
        out["posterior_sd"] = 0.0
    else:
        out["shrunk_multiplier"] = (alpha + G) / (beta + E)
        out["shrinkage_weight"] = beta / (beta + E)
        out["posterior_sd"] = np.sqrt(alpha + G) / (beta + E)

    if min_shots > 1:
        out = out.loc[out["shots"] >= min_shots]
    out = out.sort_values("shrunk_multiplier", ascending=False)
    return out.round({
        "xg": 2,
        "goals_minus_xg": 2,
        "raw_multiplier": 3,
        "shrunk_multiplier": 3,
        "shrinkage_weight": 3,
        "posterior_sd": 3,
    })


def plot_player_finishing(
    table: pd.DataFrame,
    prior_xg: float | None = None,
    min_shots: int = 20,
    path=FIGURES_DIR / "player_finishing.png",
) -> None:
    """Compare raw goals/xG against Empirical Bayes shrunk multipliers by shot volume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sub = table.loc[table["shots"] >= min_shots].dropna(subset=["raw_multiplier"]).copy()

    fig, ax = plt.subplots(figsize=(8, 5))
    for _, row in sub.iterrows():
        ax.plot(
            [row["shots"], row["shots"]],
            [row["raw_multiplier"], row["shrunk_multiplier"]],
            color="#bdc3c7",
            lw=0.8,
            zorder=1,
        )
    ax.scatter(
        sub["shots"], sub["raw_multiplier"],
        s=22, color="#7f8c8d", alpha=0.55, label="Raw (goals / xG)", zorder=2,
    )
    ax.scatter(
        sub["shots"], sub["shrunk_multiplier"],
        s=28, color="#1f77b4", alpha=0.9, label="Posterior mean (shrunk)", zorder=3,
    )
    ax.axhline(1.0, color="black", ls="--", lw=1.0, label="Average finishing (1.0)")

    if not sub.empty:
        highlights = pd.concat([
            sub.nlargest(1, "shots"),
            sub.nlargest(2, "shrunk_multiplier"),
            sub.nsmallest(1, "shrunk_multiplier"),
            sub.nlargest(1, "raw_multiplier"),
        ])
        highlights = highlights[~highlights.index.duplicated(keep="first")]
        for name, row in highlights.iterrows():
            parts = str(name).split()
            if len(parts) >= 4 and parts[-2].lower() in {"del", "da", "de", "dos"}:
                short_name = parts[-3]
            else:
                short_name = parts[-1]
            use_raw = row["raw_multiplier"] > 2.0
            y_val = row["raw_multiplier"] if use_raw else row["shrunk_multiplier"]
            offset = (5, 4) if y_val >= 1.0 else (5, -10)
            ax.annotate(
                short_name,
                xy=(row["shots"], y_val),
                xytext=offset,
                textcoords="offset points",
                fontsize=8,
                color="#2c3e50",
            )
        ax.set_xlim(left=max(0, sub["shots"].min() - 10), right=sub["shots"].max() * 1.12)

    title = "Player finishing shrinkage (Gamma–Poisson empirical Bayes)"
    if prior_xg is not None and math.isfinite(prior_xg):
        title += f"\nPrior strength k = {prior_xg:.1f} xG (players with >= {min_shots} shots)"
    ax.set_title(title)
    ax.set_xlabel("Shots taken")
    ax.set_ylabel("Finishing multiplier (goals / xG)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
