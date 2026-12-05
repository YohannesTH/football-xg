"""Data preparation and tactical visualizations for the Streamlit xG dashboard."""
from __future__ import annotations

import joblib
import matplotlib
from matplotlib.patches import Arc, Rectangle

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import GOAL_WIDTH, GOAL_X, GOAL_Y, PITCH_LENGTH, PITCH_WIDTH, ROOT
from .features import build_features, build_target
from .model import MODELS


def predict_xg(shots: pd.DataFrame, model_path=ROOT / "models" / "xg_gbm.joblib") -> np.ndarray:
    """Predict shot xG using the saved model, or fit logistic regression if absent."""
    X = build_features(shots)
    if model_path.exists():
        model = joblib.load(model_path)
    else:
        y = build_target(shots)
        model = MODELS["Logistic regression (all features)"]().fit(X, y)
    return model.predict_proba(X)[:, 1]


def match_summary(shots: pd.DataFrame, xg: np.ndarray, competition: str, team: str) -> pd.DataFrame:
    """Summarize every match played by `team` in `competition`."""
    comp_df = shots.loc[shots["competition"] == competition].copy()
    comp_df["xg"] = np.asarray(xg, dtype=float)[(shots["competition"] == competition).to_numpy()]
    comp_df["goal"] = (comp_df["shot_outcome"] == "Goal").astype(int)

    team_match_ids = comp_df.loc[comp_df["team"] == team, "match_id"].unique()
    sub = comp_df.loc[comp_df["match_id"].isin(team_match_ids)]

    rows = []
    for match_id, grp in sub.groupby("match_id", sort=True):
        ours = grp.loc[grp["team"] == team]
        theirs = grp.loc[grp["team"] != team]
        opp_names = theirs["team"].unique().tolist()
        opponent = opp_names[0] if opp_names else "Opponent (0 shots)"
        tg, og = int(ours["goal"].sum()), int(theirs["goal"].sum())
        txg, oxg = float(ours["xg"].sum()), float(theirs["xg"].sum())
        rows.append({
            "match_id": int(match_id),
            "opponent": opponent,
            "team_shots": int(len(ours)),
            "opp_shots": int(len(theirs)),
            "team_goals": tg,
            "opp_goals": og,
            "team_xg": round(txg, 2),
            "opp_xg": round(oxg, 2),
            "label": f"vs {opponent} — {tg}–{og} (xG {txg:.2f}–{oxg:.2f})",
        })
    return pd.DataFrame(rows)


def _draw_attacking_half(ax) -> None:
    """Draw StatsBomb attacking half-pitch markings (x in [60, 120], y in [0, 80])."""
    line_kw = {"color": "#34495e", "lw": 1.2}
    ax.set_facecolor("#f7f9f7")
    # Outer boundary & halfway line
    ax.add_patch(Rectangle((60, 0), 60, PITCH_WIDTH, fill=False, **line_kw))
    # Penalty area (18 yards deep, 44 yards wide: y in [18, 62])
    ax.add_patch(Rectangle((102, 18), 18, 44, fill=False, **line_kw))
    # 6-yard box (6 yards deep, 20 yards wide: y in [30, 50])
    ax.add_patch(Rectangle((114, 30), 6, 20, fill=False, **line_kw))
    # Goal mouth (width 8 yards centred at y=40)
    ax.plot([GOAL_X, GOAL_X], [GOAL_Y - GOAL_WIDTH / 2, GOAL_Y + GOAL_WIDTH / 2], color="#111111", lw=3.0)
    # Penalty spot & arc
    ax.scatter([108], [GOAL_Y], color="#34495e", s=12, zorder=2)
    ax.add_patch(Arc((108, GOAL_Y), 20, 20, angle=0, theta1=127, theta2=233, **line_kw))
    # Centre circle arc at halfway line
    ax.add_patch(Arc((60, GOAL_Y), 20, 20, angle=0, theta1=270, theta2=90, **line_kw))

    ax.set_xlim(59, PITCH_LENGTH + 2)
    ax.set_ylim(PITCH_WIDTH + 1, -1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_shot_map(shots: pd.DataFrame, xg: np.ndarray, title: str):
    """Plot shots on an attacking half-pitch, sized by xG and coloured by outcome."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    _draw_attacking_half(ax)

    if len(shots) > 0:
        xg_arr = np.asarray(xg, dtype=float)
        is_goal = (shots["shot_outcome"] == "Goal").to_numpy()
        non_goals = shots.loc[~is_goal]
        goals = shots.loc[is_goal]

        if len(non_goals) > 0:
            ax.scatter(
                non_goals["x"], non_goals["y"],
                s=35 + 520 * xg_arr[~is_goal],
                color="#7f8c8d", alpha=0.45, edgecolors="#2c3e50", linewidths=0.6,
                label=f"No goal ({len(non_goals)})", zorder=3,
            )
        if len(goals) > 0:
            ax.scatter(
                goals["x"], goals["y"],
                s=65 + 620 * xg_arr[is_goal],
                color="#27ae60", alpha=0.9, edgecolors="#111111", linewidths=1.0,
                marker="*", label=f"Goal ({len(goals)})", zorder=4,
            )
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    return fig


def xg_timeline_series(match_shots: pd.DataFrame, xg: np.ndarray, team: str) -> pd.DataFrame:
    """Build cumulative xG step-function points ordered by match clock."""
    df = match_shots.copy()
    df["xg"] = np.asarray(xg, dtype=float)
    df["time_min"] = df["minute"].astype(float) + df["second"].fillna(0).astype(float) / 60.0
    df["goal"] = df["shot_outcome"] == "Goal"
    team_df = df.loc[df["team"] == team].sort_values(["period", "time_min"])

    max_min = max(90.0, float(df["time_min"].max()) if len(df) else 90.0)
    times = [0.0] + team_df["time_min"].tolist() + [max_min]
    cum_xg = [0.0] + team_df["xg"].cumsum().tolist()
    cum_xg.append(cum_xg[-1])
    is_goal = [False] + team_df["goal"].tolist() + [False]
    players = [""] + team_df["player"].fillna("").tolist() + [""]
    minutes = [0] + team_df["minute"].astype(int).tolist() + [int(round(max_min))]
    return pd.DataFrame({
        "time_min": times,
        "cum_xg": cum_xg,
        "goal": is_goal,
        "player": players,
        "minute": minutes,
    })


def plot_xg_timeline(match_shots: pd.DataFrame, xg: np.ndarray, team: str, opponent: str):
    """Plot cumulative xG race chart over match minutes for `team` vs `opponent`."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    xg_arr = np.asarray(xg, dtype=float)
    df = match_shots.copy()
    df["xg"] = xg_arr

    for side, color in [(team, "#1f77b4"), (opponent, "#c0392b")]:
        series = xg_timeline_series(match_shots, xg_arr, side)
        total_xg = series["cum_xg"].iloc[-1]
        goals = int(series["goal"].sum())
        ax.step(
            series["time_min"], series["cum_xg"], where="post",
            color=color, lw=2.2, label=f"{side}: {goals} G ({total_xg:.2f} xG)",
        )
        goal_pts = series.loc[series["goal"]]
        if len(goal_pts) > 0:
            ax.scatter(goal_pts["time_min"], goal_pts["cum_xg"], color=color, edgecolors="white", s=70, zorder=4)
            for _, row in goal_pts.iterrows():
                last_name = str(row["player"]).split()[-1] if row["player"] else "Goal"
                ax.annotate(
                    f"{row['minute']}' {last_name}",
                    xy=(row["time_min"], row["cum_xg"]),
                    xytext=(4, 5),
                    textcoords="offset points",
                    fontsize=8,
                    color=color,
                )

    ax.axvline(45, color="#bdc3c7", ls=":", lw=1.0)
    ax.set_xlim(0, max(92.0, float(df["minute"].max() + 2) if len(df) else 92.0))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Match minute")
    ax.set_ylabel("Cumulative xG")
    ax.set_title(f"xG timeline: {team} vs {opponent}")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig
