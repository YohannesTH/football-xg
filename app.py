"""Streamlit tactical dashboard for the Expected Goals (xG) model.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from xg.dashboard import (  # noqa: E402
    match_summary, plot_shot_map, plot_xg_timeline, predict_xg,
)
from xg.data import load_all_shots  # noqa: E402
from xg.evaluate import fit_finishing_prior, player_finishing, team_over_under  # noqa: E402
from xg.features import filter_shots  # noqa: E402


@st.cache_data(show_spinner="Loading shots and scoring xG...")
def load_scored_shots() -> pd.DataFrame:
    shots = filter_shots(load_all_shots())
    shots["xg"] = predict_xg(shots)
    return shots


def main() -> None:
    st.set_page_config(page_title="Football xG Tactical Dashboard", layout="wide")
    st.title("Football xG Tactical Dashboard")

    try:
        shots = load_scored_shots()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    xg = shots["xg"].to_numpy()
    competitions = sorted(shots["competition"].unique().tolist())
    default_comp = competitions.index("Premier League 2015/16") if "Premier League 2015/16" in competitions else 0

    with st.sidebar:
        st.header("Filters")
        competition = st.selectbox("Competition", competitions, index=default_comp)
        comp_shots = shots.loc[shots["competition"] == competition]

        teams = sorted(comp_shots["team"].unique().tolist())
        default_team = teams.index("West Ham United") if "West Ham United" in teams else 0
        team = st.selectbox("Team", teams, index=default_team)

        team_shots = comp_shots.loc[comp_shots["team"] == team]
        players = ["All players"] + sorted(team_shots["player"].dropna().unique().tolist())
        selected_player = st.selectbox("Shot map player", players)

        matches = match_summary(shots, xg, competition, team)
        match_labels = matches["label"].tolist() if len(matches) else []
        selected_label = st.selectbox("Match (xG timeline)", match_labels) if match_labels else None

    over_under = team_over_under(shots, xg, competition)
    team_row = over_under.loc[team]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Shots", int(team_row["shots"]))
    c2.metric("Goals", int(team_row["goals"]))
    c3.metric("Expected Goals (xG)", f"{team_row['xg']:.2f}")
    c4.metric(
        "Goals − xG",
        f"{team_row['goals_minus_xg']:+.2f}",
        delta=f"z = {team_row['z_score']:+.2f} (p = {team_row['p_value']:.3f})",
        delta_color="off",
    )

    st.subheader(f"{team} — Shot Map & Player Finishing ({competition})")
    left, right = st.columns([1.15, 1])

    with left:
        map_df = team_shots if selected_player == "All players" else team_shots.loc[team_shots["player"] == selected_player]
        map_title = f"{team} shots" if selected_player == "All players" else f"{selected_player} ({team}) shots"
        fig_map = plot_shot_map(map_df, map_df["xg"].to_numpy(), map_title)
        st.pyplot(fig_map)
        plt.close(fig_map)

    with right:
        _, prior_xg = fit_finishing_prior(shots, xg)
        comp_players = player_finishing(team_shots, team_shots["xg"].to_numpy(), prior_xg=prior_xg)
        st.caption(
            f"Gamma–Poisson empirical Bayes shrinkage (global prior k = {prior_xg:.1f} xG). "
            "Low-shot players shrink toward 1.0."
        )
        st.dataframe(
            comp_players[["shots", "goals", "xg", "raw_multiplier", "shrunk_multiplier", "shrinkage_weight"]]
            .sort_values("shots", ascending=False),
            use_container_width=True,
            height=390,
        )

    st.subheader("Per-Match xG Timeline")
    if selected_label is not None:
        match_row = matches.loc[matches["label"] == selected_label].iloc[0]
        match_id = int(match_row["match_id"])
        opponent = str(match_row["opponent"])
        match_df = comp_shots.loc[comp_shots["match_id"] == match_id]

        t_col, m_col = st.columns([1.2, 1])
        with t_col:
            fig_tl = plot_xg_timeline(match_df, match_df["xg"].to_numpy(), team, opponent)
            st.pyplot(fig_tl)
            plt.close(fig_tl)

        with m_col:
            match_team_df = match_df.loc[match_df["team"] == team]
            fig_m_map = plot_shot_map(
                match_team_df, match_team_df["xg"].to_numpy(), f"{team} vs {opponent} shots",
            )
            st.pyplot(fig_m_map)
            plt.close(fig_m_map)

        with st.expander("Match shot list"):
            cols = ["minute", "second", "team", "player", "shot_outcome", "shot_body_part", "shot_type", "xg"]
            st.dataframe(
                match_df[cols].sort_values(["minute", "second"]).assign(xg=lambda d: d["xg"].round(3)),
                use_container_width=True,
                hide_index=True,
            )

    st.subheader(f"{competition} — Team Over / Under-Performance")
    st.caption(
        "Poisson-binomial z-score tests whether Goals − xG exceeds shot-level Bernoulli variance "
        "sum(p_i * (1 - p_i)); p_adj applies Benjamini–Hochberg correction across all teams."
    )
    st.dataframe(over_under, use_container_width=True)


if __name__ == "__main__":
    main()
