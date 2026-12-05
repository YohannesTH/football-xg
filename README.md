# Expected Goals (xG) Model

An expected goals model built from scratch on [StatsBomb open data](https://github.com/statsbomb/open-data): 16,331 non-penalty shots from 644 matches (Premier League 2015/16, Bundesliga 2023/24, World Cups 2018 and 2022, Euros 2020 and 2024).

An xG model answers: *given where and how a shot was taken, what is the probability it becomes a goal?* Summed over a season, xG shows which teams create better chances than their goals suggest, and which finish above or below what the chances deserve.

## Results

All numbers are **out-of-fold**: every shot is predicted by a model that never saw any shot from the same match (grouped 5-fold cross-validation).

| Model | Log loss ↓ | Brier ↓ | ROC AUC ↑ |
|---|---|---|---|
| Baseline (distance + angle) | 0.2787 | 0.0781 | 0.7335 |
| **Logistic regression (all features)** | **0.2525** | 0.0710 | **0.7979** |
| Gradient boosting | 0.2535 | 0.0711 | 0.7932 |
| *StatsBomb xG (reference)* | *0.2522* | *0.0703* | *0.7959* |

What the numbers say:

- **Context beats geometry alone.** Adding body part, shot type, defenders in the shooting lane and goalkeeper position cut log loss from 0.279 to 0.253.
- **My model is essentially on par with StatsBomb's own xG** (0.2525 vs 0.2522 log loss), which is trained on far more data.
- **Gradient boosting did not beat logistic regression.** With ~1,500 goals and mostly smooth, monotone relationships, extra flexibility has little to find. A simpler, more interpretable model wins here.
- **The models are well calibrated** (see `reports/figures/calibration.png`): when the model says 0.2, about 20% of those shots are goals.

### Example insight: Premier League 2015/16 (luck vs. skill)

Goals minus xG, summed over the season, with Poisson-binomial uncertainty (full table in `reports/team_over_under_premier_league.csv`, plotted in `reports/figures/team_over_under.png`):

| Overperformed | Goals − xG | z | p | Underperformed | Goals − xG | z | p |
|---|---|---|---|---|---|---|---|
| West Ham United | +9.9 | +1.58 | 0.115 | Watford | −9.4 | −1.72 | 0.086 |
| Manchester City | +8.3 | +1.26 | 0.207 | Aston Villa | −5.9 | −1.25 | 0.213 |
| Liverpool | +4.8 | +0.75 | 0.455 | Crystal Palace | −5.5 | −0.99 | 0.320 |

Treating each shot $i$ as an independent Bernoulli($p_i$) trial with probability $p_i$ equal to its predicted xG, a team's season goal total $G$ follows a **Poisson-binomial** distribution with mean $\sum p_i$ and variance $\sum p_i(1 - p_i)$, giving:

$$z = \frac{G - \sum p_i}{\sqrt{\sum p_i(1 - p_i)}}$$

- **Neither extreme is statistically unusual.** West Ham's +9.9 goals is $z = +1.58$ ($p = 0.115$), and Watford's −9.4 is $z = -1.72$ ($p = 0.086$). Across all 20 teams, **0 of 20** clear even the nominal $p < 0.05$ ($|z| > 1.96$) threshold.
- **Multiple comparisons make "outliers" even weaker.** Testing 20 teams at $\alpha = 0.05$ produces $20 \times 0.05 = 1$ expected false positive by chance alone (a $1 - 0.95^{20} \approx 64\%$ chance of seeing at least one $|z| > 1.96$ under pure noise). After Benjamini–Hochberg correction across the 20 teams, every team has `p_adj = 0.958`. Over a single 38-game season, ±10 goals from xG is well within ordinary shooting variance rather than proof of finishing skill.

### Player finishing with shrinkage (Gamma–Poisson empirical Bayes)

Raw per-player `goals / xG` is dominated by small-sample noise. Modelling player $j$'s goals $G_j$ on total expected goals $E_j = \sum p_i$ as $G_j \mid \theta_j \sim \text{Poisson}(\theta_j E_j)$ with conjugate prior $\theta_j \sim \text{Gamma}(k, k)$ centered at $1$ gives the posterior mean:

$$\hat{\theta}_j = \frac{k + G_j}{k + E_j} = w_j \cdot 1 + (1 - w_j)\frac{G_j}{E_j}, \qquad w_j = \frac{k}{k + E_j}$$

Variance-adjusted empirical Bayes across all 1,582 players (accounting for Bernoulli shot variance $\sum p_i(1 - p_i) < E_j$) estimates **$k = 147.2$ xG** (prior SD $\approx 8.2\%$), saved in `reports/player_finishing.csv` and plotted in `reports/figures/player_finishing.png`:

| Player | Shots | Goals | xG | Raw (G / xG) | Shrunk $\hat{\theta}$ | Shrinkage $w_j$ |
|---|---:|---:|---:|---:|---:|---:|
| Sergio Agüero | 119 | 22 | 14.95 | 1.472 | 1.043 | 0.908 |
| Riyad Mahrez | 81 | 13 | 6.99 | 1.860 | 1.039 | 0.955 |
| Cody Gakpo | 18 | 6 | 2.02 | 2.966 | 1.027 | 0.986 |
| Harry Kane | 209 | 31 | 26.46 | 1.172 | 1.026 | 0.848 |
| Alexander Tettey | 20 | 2 | 0.62 | 3.228 | 1.009 | 0.996 |
| Aleksandar Mitrović | 114 | 10 | 16.01 | 0.625 | 0.963 | 0.902 |

- **Low-volume spikes vanish:** 20-shot outliers like Tettey (`3.228×`) or Gakpo (`2.966×`) carry shrinkage weights $w_j > 98\%$ and collapse almost completely toward `1.0`.
- **Volume matters, and skill differences are genuinely small:** Kane (`209` shots, `26.46` xG) receives ~11× more weight on his own data than a 20-shot player (`15.2%` vs `1.4%`), yet even 200 shots is still regularized ~85% toward average because true player finishing variation across top-flight football is small relative to single-season shot noise.

## How it works

1. **Data** (`src/xg/data.py`): download every shot with its location, body part, technique and the *freeze frame* (positions of players at the moment of the shot). Cached per match so downloads resume.
2. **Features** (`src/xg/features.py`):
   - Distance to the goal centre, and the **angle the goal mouth subtends**, from the law of cosines: with `a`, `b` the distances to the two posts and goal width 8, `θ = arccos((a² + b² − 8²) / (2ab))`.
   - From the freeze frame: opponents inside the shot–post–post triangle, goalkeeper distance and how far off his line he stands.
   - Flags: first-time shot, under pressure, one-on-one, open goal, aerial, deflected; categoricals: body part, shot type, technique, play pattern.
3. **Models** (`src/xg/model.py`): logistic regression `P(goal) = σ(wᵀx + b)`, fit by minimizing log loss; plus histogram gradient boosting for comparison.
4. **Evaluation** (`src/xg/evaluate.py`): log loss, Brier score, ROC AUC, calibration curves, Poisson-binomial team z-scores / p-values (with Benjamini–Hochberg adjustment), and Gamma–Poisson empirical Bayes player finishing shrinkage.

Design decisions worth knowing:

- **Penalties and shoot-outs are excluded.** Penalties are a different process (about 0.76 xG each) and would distort a geometry-driven model.
- **Cross-validation is grouped by match** so shots from one match never appear in both training and test data.
- **Accuracy is not used.** Only about 9% of shots are goals, so predicting "no goal" every time is 91% accurate and useless.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/download_data.py     # ~5 minutes the first time, cached afterwards
python scripts/train_evaluate.py    # writes reports/ and models/
streamlit run app.py                # interactive tactical dashboard (shot maps, xG timeline, tables)
pytest                              # unit tests for geometry, features, evaluation & dashboard
```

## Project structure

```
app.py         Streamlit tactical dashboard (shot maps, match xG timeline, over/under table)
src/xg/        config, data download, features, models, evaluation, dashboard
scripts/       download_data.py, train_evaluate.py
tests/         unit tests for geometry, freeze-frame features, uncertainty, shrinkage & dashboard
reports/       metrics.csv, team_over_under_premier_league.csv, player_finishing.csv, figures/
```

## Limitations and next steps

- Only on-ball event data: no off-ball movement, pace of play or shooter ability beyond what the shot context reveals.
- Competitions mix league and tournament football with different styles and quality; adding a competition feature or fitting league-specific models would be a natural extension.
- Empirical Bayes confirms that true per-player finishing differences are small ($\text{SD} \approx 8\%$); multi-season shot histories are required before individual players can escape heavy shrinkage toward `1.0`.
- Next: expand `app.py` with pass/carry progressions into the box and shot-creation chains from the same StatsBomb event feed.
