# Figures for the final report

Proposed by Hasan on Day 9 (chart polish) for the Day 10 report and presentation; reviewed and approved by
Alican (one fix: the note at the end named `12`, which is not in the list; `16` is the distance figure in metres).
All files are in `reports/figures/`. The other figures stay in their notebooks as the record of each day.

| # | Figure | Section | What it shows |
|---|---|---|---|
| 1 | `50_shot_zones.png` | Data | Where shots and goals come from: 43% of shots from outside the box give 14% of goals; the central box gives 73% of goals |
| 2 | `16_goal_rate_body_part_by_distance.png` | Data | Headers score about half as often as foot shots at the same distance |
| 3 | `17_goal_rate_game_state.png` | Data | Shots taken while winning score more often (game state, model B) |
| 4 | `18_odds_ratios.png` | Model | Effect of each feature of the main model (logit_A) on the odds of a goal |
| 5 | `51_xg_model_map.png` | Model | The model's xG on the pitch (foot / header) and goals vs xG by zone: well calibrated, tight angles overrated |
| 6 | `27_roc_curves.png` | Model | All models separate goals from misses equally well (AUC ~0.80) |
| 7 | `28_calibration_by_group.png` | Model | Calibration by type of shot for every model |
| 8 | `30_player_goals_vs_xg.png` | Players | Goals vs xG for the 98 players with >= 30 shots |
| 9 | `32_finishing_split_half.png` | Players | Chance quality repeats, finishing barely does |
| 10 | `33_finishing_shrinkage.png` | Players | Most of each player's gap is luck: observed vs shrunk finishing |
| 11 | `52_player_shot_maps.png` | Players | Four profiles: Salah (finishing), Kane (volume), Benteke (positions, bad luck), Coutinho (long shots) |
| 12 | `36_team_points_vs_xpts.png` | Teams | Real points vs expected points |
| 13 | `39_attack_volume_quality.png` | Teams | Attacks differ in volume, not chance quality |
| 14 | `40_defence_volume_quality.png` | Teams | Defences differ in both volume and quality |
| 15 | `41_team_style.png` | Teams | Style shares (headers, counters, long shots) with their noise |
| 16 | `42_team_overperformance.png` | Teams | Where each team's points above / below xPts come from |
| 17 | `44_cluster_map.png` | Team styles | The K-Means clusters on the three features |
| 18 | `49_cluster_points.png` | Team styles | Points vs xPts by cluster |
| 19 | `53_cluster_shots_conceded.png` | Team styles | Two roads to the same xG: deep block concedes extra long shots, open defence more six-yard shots |

Not in the list on purpose: the early pitch drawings (`02`, `10`, `21`, `26`) and distance in % of the pitch
(`04`, `06`, `07`) are replaced by `50`, `51` and `16` (goal rate by distance in metres, foot and header).
