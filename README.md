# xG-Analyzer

An expected goals (xG) model for the 2017/18 Premier League, built on the public Wyscout
event data (Pappalardo et al., Figshare).

## Main findings

- **Where and how often a player or team shoots matters much more than how well they finish.** Chance quality
  repeats over a season (r 0.68 between halves), finishing barely does (r 0.07); only Salah stands out as a clearly
  better finisher.
- **A simple model is enough:** logistic regression on distance, angle, header and counter attack is as good as
  Random Forest and XGBoost (AUC ~0.80) and is the main model (`logit_A`).
- **Big teams win on volume** (more shots, not better ones); defences differ in both volume and quality.
- **Three team styles** (K-Means): dominant, open defence and deep block; the last two reach the same level by
  opposite roads.
- **Limitations:** one season; no goalkeeper or defender positions (tight-angle shots are overrated).

The full report is [`reports/findings.md`](reports/findings.md).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs the OpenMP runtime: `brew install libomp`.

The raw data is not in Git (too large). Download these files from the Figshare dataset and put them in `data/raw/`:

- `events_England.json` (inside `events.zip`)
- `players.json` and `teams.json` (player and team names, used from step 10 on)

If `players.json` / `teams.json` disappear after a `git pull` (they were briefly tracked in Git, PR #12-#13), restore them
from history: `git show 7ca39a9:data/raw/players.json > data/raw/players.json` (same for `teams.json`).

## App

An interactive Streamlit app shows the results: an xG calculator, shot maps, player and team tables and the team
styles. Start it from the project root:

```bash
streamlit run app/streamlit_app.py
```

It reads the files of the pipeline below (`shots_xg.csv` and the raw `players.json` / `teams.json` for the shot
pages, `events_England.csv` for opponents and match results; `team_xg.csv`, `team_clusters.csv`, `player_xg.csv`
are in Git). A page that misses a file says which script creates it. `player_finishing.csv` (step 11) is optional
and adds the luck-vs-skill columns.

| Page | What it shows |
|---|---|
| Home | Season in numbers, highlights computed from the data, links to every page, method and glossary |
| xG calculator | xG of a shot from any position (quick picks, header, counter attack), the four situations at the same spot, the model's xG map and real shots nearby |
| Shot map | Every shot, filtered by team (taken or conceded), player and more filters (type, body part, game state, minute); tabs for the map with zones and biggest chances, the full shot list (CSV download) and goals vs xG by period |
| Players | Goals vs xG chart, table with the luck-vs-skill verdict (Day 6, CSV download), player profile with verdict, rank among the players shown, zones and shot map |
| Teams | League table, points vs xPts, attack vs defence, team profile with the season round by round (5-match xG average), all 38 matches and shot maps (Day 7) |
| Team styles | The K-Means groups and what they mean (Day 8) |

Every table can be downloaded as CSV; filters sit above the charts; hover any point or shot for the details.

## Pipeline

Run the scripts in this order from the project root. Each step reads the output of the previous one.

| Step | Script | Output |
|---|---|---|
| 1. JSON to CSV | `python src/convert_to_csv.py` | `data/raw/events_England.csv` |
| 2. Clean open-play shots | `python src/clean.py` | `data/processed/shots_clean.csv` |
| 3. Add penalties and free-kick shots | `python src/extra_shots.py` | `data/processed/shots_all.csv` |
| 4. Add distance and angle | `python src/features.py` | `data/processed/shots_features.csv` |
| 5. Add game state (score at the moment of the shot) | `python src/game_state.py` | `data/processed/shots_game_state.csv` |
| 6. Train/test split by match (open play, 20% test) | `python src/split.py` | `data/processed/train.csv`, `test.csv` |
| 7. Baseline logistic regression (models A and B) | `python src/model.py` | `data/processed/test_predictions.csv` |
| 8. Random Forest and XGBoost (add `--tune` to rerun the grid searches) | `python src/tree_models.py` | `data/processed/test_predictions.csv` (all models) |
| 9. xG for every shot of the season (out-of-fold by match) | `python src/season_xg.py` | `data/processed/shots_xg.csv` |
| 10. Player xG table (non-penalty totals, penalties apart) | `python src/aggregate.py` | `data/processed/player_xg.csv` |
| 11. Finishing analysis: luck vs skill (simulation, shrinkage) | `python src/finishing.py` | `data/processed/player_finishing.csv` |
| 12. Team xG: attack, defence, expected points (model A and B) | `python src/team_xg.py` | `data/processed/team_xg.csv` |
| 13. K-Means team clusters (k = 3, k = 4 kept; bootstrap stability) | `python src/clusters.py` | `data/processed/team_clusters.csv` |

Model metrics, ROC and calibration helpers are in `src/evaluate.py`. The main xG model is `logit_A`
(see `NOTES.md`, Day 5 decision). `src/aggregate.py` sums xG for any grouping (`aggregate(shots, "team")`);
the xG column is a parameter, so model B is one argument away (`xg_col="xg_logit_B"`).

## Notebooks

| Notebook | What it does |
|---|---|
| `01_eda.ipynb` | Data checks; why penalties and free kicks were missing and how they were added |
| `02_eda_plots.ipynb` | Shot distribution and goal rate plots |
| `03_features.ipynb` | Distance and angle formulas, tests and analysis |
| `04_game_state.ipynb` | Body part and game state: goal rates and checks |
| `05_baseline_model.ipynb` | Logistic regression: coefficients, cross-validation, test results, calibration |
| `06_tree_models.ipynb` | Random Forest and XGBoost: tuning, overfitting, monotone constraints, comparison with the logistic regression |
| `07_model_comparison.ipynb` | ROC curves, calibration by type of shot, comparison of all models and the choice of the main model (`logit_A`) |
| `08_player_xg.ipynb` | Player xG tables: most chances, goals above/below xG, xG per shot, model A vs B check |
| `09_player_analysis.ipynb` | Luck or finishing skill? Simulation against pure luck, split-half stability, shrinkage of goals - xG, shot zones, lucky/unlucky verdict |
| `10_team_xg.ipynb` | Team xG: check against the real table, attack vs defence map, points vs expected points, team finishing and goalkeeping, game state, hand-over to Hasan |
| `11_team_profiles.ipynb` | Team attack/defence profiles: volume vs quality, style, where over/under-performance comes from (finishing, defenders, goalkeeper), profile cards and team types |
| `12_team_clusters.ipynb` | K-Means clustering of team profiles: feature choice, scaling, choice of k against shuffled data, cluster centres, seed and bootstrap stability, k = 4 open door, facts for the interpretation |
| `13_cluster_interpretation.ipynb` | What the clusters mean: cluster names, what they share beyond the 3 features, two styles with the same level (clusters 2 and 3), points and points - xPts by cluster, teams between clusters, k = 3 vs k = 4 (aerial sub-type), comparison with the team types (helpers in `src/cluster_report.py`) |
| `14_shot_maps.ipynb` | Shot maps (mplsoccer): where shots and goals come from, the xG model and its calibration on the pitch, four player finishing profiles, shots conceded by team style (helpers in `src/shot_maps.py`; needs `player_finishing.csv` from step 11) |

The raw columns, tag ids and cleaning decisions are documented in `docs/data_dictionary.md`.

The final report is `reports/findings.md`. Figures are saved to `reports/figures/`; the team profile cards are in `reports/team_profiles.md`, the cluster
summary in `reports/team_clusters.md`, the proposed figures for the report in `reports/report_figures.md`.
Daily notes and decisions are in `NOTES.md`.

## Columns in `shots_game_state.csv`

| Column | Meaning |
|---|---|
| `playerId`, `teamId`, `matchId`, `id` | Wyscout ids (player, team, match, event) |
| `matchPeriod`, `eventSec` | Half (`1H`/`2H`) and seconds since the start of that half |
| `start_x`, `start_y` | Shot location in percent of the pitch (attacking towards x = 100) |
| `is_goal` | Target: did the shot become a goal? |
| `left_foot`, `right_foot`, `header` | Body part used |
| `counter_attack` | Shot came from a counter attack |
| `shot_type` | `shot` (open play), `free_kick_shot` or `penalty` |
| `x_m`, `y_m` | Shot location in metres (pitch assumed 105 m x 68 m) |
| `distance` | Distance from the shot to the centre of the goal (m) |
| `angle`, `angle_deg` | Angle between the lines to the two goal posts (radians / degrees) |
| `goals_for`, `goals_against` | Goals of the shooting team / the opponent before the shot (own goals included) |
| `score_diff` | `goals_for - goals_against` |
| `game_state` | `winning`, `drawing` or `losing` at the moment of the shot |

## Columns in `team_clusters.csv`

| Column | Meaning |
|---|---|
| `team` | Team name |
| `shot_share`, `xga_per_shot`, `header_xg_share` | The three clustering features (non-penalty shots) |
| `cluster` | K-Means cluster with k = 3 (main model), numbered by centre `shot_share` (1 = highest) |
| `silhouette` | How well the team sits in its cluster (+1 well inside, 0 on the border, < 0 closer to another cluster) |
| `dist_to_centre` | Distance to its own cluster centre (z units) |
| `cluster_k4` | Cluster with k = 4 (open door) |
| `with_mates`, `with_others` | Bootstrap by match (500 replays): share of replays in the same cluster as its own cluster mates / the other teams |
| `stability` | `core` (with_mates >= 0.8), `member` (0.6-0.8) or `borderline` (< 0.6) |
