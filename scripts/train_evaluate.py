"""Train and evaluate all models with match-grouped cross-validation, then save results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from xg.config import REPORTS_DIR, ROOT  # noqa: E402
from xg.data import load_all_shots  # noqa: E402
from xg.evaluate import (  # noqa: E402
    fit_finishing_prior, player_finishing, plot_calibration,
    plot_player_finishing, plot_team_over_under, plot_xg_map, score,
    team_over_under,
)
from xg.features import build_features, build_target, filter_shots  # noqa: E402
from xg.model import MODELS, out_of_fold_predictions  # noqa: E402


def main() -> None:
    shots = filter_shots(load_all_shots())
    X, y, groups = build_features(shots), build_target(shots), shots["match_id"]
    print(f"{len(shots)} shots, {int(y.sum())} goals ({y.mean():.1%}), {groups.nunique()} matches")

    rows, oof = [], {}
    for name, factory in MODELS.items():
        oof[name] = out_of_fold_predictions(factory, X, y, groups)
        rows.append({"model": name, **score(y, oof[name])})

    # Reference: StatsBomb's own xG (a stronger model trained on far more data).
    sb_xg = shots["shot_statsbomb_xg"].astype(float)
    rows.append({"model": "StatsBomb xG (reference)", **score(y, sb_xg)})

    metrics = pd.DataFrame(rows).round(4)
    REPORTS_DIR.mkdir(exist_ok=True)
    metrics.to_csv(REPORTS_DIR / "metrics.csv", index=False)
    print(metrics.to_string(index=False))

    ours = metrics[~metrics["model"].str.contains("reference")]
    best = ours.loc[ours["log_loss"].idxmin(), "model"]
    print(f"\nBest model by log loss: {best}")
    plot_calibration(y, {**oof, "StatsBomb xG": sb_xg.values})
    plot_xg_map(shots, oof[best])

    comp = "Premier League 2015/16"
    table = team_over_under(shots, oof[best], comp)
    table.to_csv(REPORTS_DIR / "team_over_under_premier_league.csv")
    plot_team_over_under(table, f"{comp}: goals minus xG")
    print("\nMost over/under-performing teams:")
    print(table.head(5).to_string())
    print(table.tail(5).to_string())
    n_nominal = int((table["p_value"] < 0.05).sum())
    n_fdr = int((table["p_adj"] < 0.05).sum())
    print(f"\nTeams with p < 0.05: {n_nominal}/{len(table)} nominal, {n_fdr}/{len(table)} after BH correction")

    _, prior_xg = fit_finishing_prior(shots, oof[best])
    players = player_finishing(shots, oof[best], prior_xg=prior_xg)
    players.to_csv(REPORTS_DIR / "player_finishing.csv")
    plot_player_finishing(players, prior_xg=prior_xg)
    print(f"\nPlayer finishing Empirical Bayes prior k = {prior_xg:.2f} xG")
    print("Top/bottom shrunk finishers (all players):")
    print(players.head(5).to_string())
    print(players.tail(5).to_string())

    # Fit the final model on all data for later use.
    (ROOT / "models").mkdir(exist_ok=True)
    final = MODELS[best]().fit(X, y)
    joblib.dump(final, ROOT / "models" / "xg_gbm.joblib")


if __name__ == "__main__":
    main()
