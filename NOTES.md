# Notes

Daily notes and decisions.

## 2026-11-09
- Understat (soccerdata) was down for maintenance, so we switched to the Wyscout event data from Figshare (Pappalardo et al.).
- `events_England.json` was converted to CSV: `data/raw/events_England.csv` (643,150 events, 380 matches).
- Coordinates are on a 0-100 scale (percent of the pitch). They will be rescaled to real pitch size when computing distance/angle.

## 2026-11-11
- `clean.py` keeps only `eventName == "Shot"`. Penalties (80) and direct free-kick shots (350) are stored under `Free Kick`, so they were missing.
- Added `src/extra_shots.py` (reuses the `clean.py` helpers, `clean.py` itself is unchanged). It adds a `shot_type` column: `shot`, `free_kick_shot`, `penalty`. Output: `data/processed/shots_all.csv`.
- Goal rate by type: shot 10.8%, free_kick_shot 5.1%, penalty 70%. Penalties behave very differently, so they should probably be modelled separately.
- EDA plots (`notebooks/02_eda_plots.ipynb`) use open-play shots only; penalties and free kicks are shown in their own plots.

## 2026-11-12 - Day 3: distance and angle (Ali)
- Added `src/features.py` and `notebooks/03_features.ipynb`. Output: `data/processed/shots_features.csv` (8,881 shots, all shot types).
- New columns: `x_m`, `y_m` (metres, pitch assumed 105 x 68 m), `distance` (m to the goal centre), `angle` (radians between the two posts), `angle_deg`.
- Angle is computed with vectors (`atan2(|cross|, dot)`); it matches the law of cosines on every shot (max difference ~1e-13 deg) and never divides by zero.
- Tests passed: penalty spot 11 m / 36.8 deg, goal line centre 0 m / 180 deg, outside the posts on the goal line 0 deg.
- Penalties in the data: median 10.6 m, 38.1 deg (recorded at x ~ 90, slightly closer than the real 11 m spot).
- Open play: median shot 17.0 m and 19.3 deg. Goal rate 50.3% under 6 m, ~2-3% beyond 20 m; 36.5% for angles above 45 deg.
- Distance and angle are strongly correlated (Pearson -0.75, Spearman -0.89), but at the same distance a wider angle still scores more, so both should go into the model.
- One shot is at x = 100 between the posts (angle 180 deg, a goal). Kept, it is physically possible.
- Decision for Day 4: train the model on open-play shots with `distance`, `angle`, `header`, `counter_attack`; read the distance/angle coefficients together because of the correlation.

## 2026-11-13 - Days 1-3 follow-up (Hasan)
- Added `docs/data_dictionary.md`: raw columns (keep/drop and why), coordinates, tag ids (known at shot time or not), missing values, useful columns. Competition: Premier League 2017/18, chosen because it is the league we follow most, so results can be checked with football knowledge.
- `clean.py`: added `drop_missing`, `drop_duplicate_events` and `validate_shots` (no missing values, unique ids, coordinates in 0-100, exactly one body part). Real data: nothing removed. Note: `extra_shots.py` calls `drop_unused_columns`/`parse_tags` directly, so these checks do not run on penalties and free kicks yet.
- Added `src/game_state.py`: score before each shot (`goals_for`, `goals_against`, `score_diff`, `game_state`). Goals = Shot / Penalty / Free kick shot with tag 101 (988) + own goals, tag 102, given to the opponent (29) = 1017. Save attempt events also carry tag 101 (keeper conceding) and are not counted.
- Check: Arsenal 4-3 Leicester goal order matches the real match. Against keeper-conceded goals, 758 of 760 match-team rows agree; the 2 others are Wyscout recording errors (a goal with no shot event, a free kick without the goal tag).
- Body part (`16_goal_rate_body_part_by_distance.png`): headers score more overall (13.5% vs 10.3%) only because they are taken closer (median 10.3 m vs 18.9 m). At the same distance headers score less (0-8 m: 27% vs 46%). Distance is a confounder, so `header` must be used together with `distance`.
- Game state (`17_goal_rate_game_state.png`, open play): losing 9.3%, drawing 10.0%, winning 13.8%. The gap stays at the same distance (0-8 m: 32.8% / 33.8% / 46.7%). Winning teams shoot more from counter attacks (7.5% vs 3.3%) and head less (10.8% vs 19.7%).
- Interpretation: the losing team pushes forward and leaves space behind, so the leading team gets cleaner chances (fits the higher counter-attack share). Psychology also plays a role: the leading team finishes more calmly and confidently (cannot be measured with this data).
- Decision for Day 4: build the baseline without game state first, then add it and check whether the model improves.

## 2026-11-13 - Day 4: train/test split and evaluation (Hasan)
- Added `src/split.py`: open-play shots only, split **by match** with `GroupShuffleSplit` (20% of matches in test, `random_state=42`). All shots of a match stay on one side, so the model is never tested on a match it has seen. Output: `data/processed/train.csv`, `test.csv`.
- Split result: train 304 matches / 6,755 shots / 738 goals (10.9%), test 76 matches / 1,696 shots / 176 goals (10.4%). `check_split` raises an error if a match is in both sets.
- Added `src/evaluate.py`: `evaluate` (log loss, Brier, ROC AUC, total xG vs goals), `baseline_prob` (every shot gets the train goal rate), `compare_models`, `calibration_table` (10 equal-size bins), `plot_calibration`.
- Added `scikit-learn` to `requirements.txt`.
- Quick check of the helpers with a plain logistic regression (`distance`, `angle`, `header`, `counter_attack`) on the test set: baseline log loss 0.334 / AUC 0.50, model 0.275 / 0.80, xG/goals 1.04. Adding `score_diff`: 0.273 / 0.80. One split only; the real comparison is part of the Day 4 model work (Ali).
- Figures 16 and 17 (body part by distance, game state) added to `reports/figures/`.

## 2026-11-21 - Day 4: baseline logistic regression (Ali)
- Added `src/model.py` and `notebooks/05_baseline_model.ipynb`. Fit with `statsmodels` (plain maximum likelihood, same coefficients as scikit-learn without a penalty, max difference 0.0003) to get standard errors and confidence intervals. Added `statsmodels` to `requirements.txt`.
- Model A = `distance`, `angle`, `header`, `counter_attack`. Model B = A + `score_diff`. All model choices made with 5-fold `GroupKFold` by match on train; test used once at the end.
- Test set: baseline log loss 0.334 / AUC 0.50; A 0.275 / Brier 0.079 / AUC 0.80 / xG 183 vs 176 goals; B 0.273 / 0.079 / 0.80.
- Odds ratios (model A): +5 m x0.57, +10 deg x1.27, header x0.43, counter attack x2.26. All p < 0.001.
- Header is positive alone (+0.31) and negative with distance and angle (-0.84): distance is a confounder (matches notebook 04).
- Distance and angle: VIF about 2.3 (moderate). Both together beat either alone in CV. Standardised effect: distance -0.90 per SD (8 m), angle +0.36 per SD (15 deg); distance is the main driver.
- `score_diff`: better in 4 of 5 folds but only ~0.0005 log loss; likelihood-ratio statistic 7.8 (p = 0.005); +1 goal ahead = x1.10 odds.
- `log(distance)` was worse in 3 of 5 folds and made angle non-significant, so plain distance stays.
- Calibration is good overall (top decile 38% predicted vs 37% real), slightly too high around 4-7% xG (about 170 shots per bin, partly noise). Long shots (25 m+): train 34.2 xG vs 38 goals, test 8.9 vs 7, no systematic bias.
- Recommendation (to agree with Hasan): model A is the main xG model, B stays an experiment. xG should measure chance quality; with the score inside, the same chance gets more xG when winning, which would mix match situation into the player/team analysis (Days 6-7).
- For Day 5: `data/processed/test_predictions.csv` has `xg_baseline`, `xg_logit_A`, `xg_logit_B` for every test shot. New models can be added as columns and compared with `compare_models`. Figures 18-21 added.

## 2026-11-23 - Day 5: Random Forest and XGBoost (Ali)
- Added `src/tree_models.py` and `notebooks/06_tree_models.ipynb`. Added `xgboost` to `requirements.txt`; on macOS it also needs `brew install libomp`.
- Same rules as Day 4: model A features, hyperparameters chosen with 5-fold `GroupKFold` by match on train (same folds as `model.cross_validate`), scored with log loss; test used once.
- Best settings: Random Forest depth 5, `min_samples_leaf` 20, `max_features` 2 (500 trees); XGBoost depth 1, learning rate 0.02, 600 trees, `min_child_weight` 10; XGBoost with monotone constraints (distance -1, angle +1) depth 2, learning rate 0.01, 600 trees. Saved in the code; `python src/tree_models.py --tune` reruns the searches.
- CV log loss: xgb_mono 0.2926, logit_A 0.2928, xgb 0.2929, rf 0.2934. Differences (~0.001) are much smaller than the fold-to-fold spread (~0.02).
- Test log loss: logit_A 0.2753, xgb 0.2762, rf 0.2765, xgb_mono 0.2765. Bootstrap by match (2,000 resamples): all tree-vs-logit_A intervals contain 0, so no real difference. logit_B is the only clearly better model (-0.0021, 95% CI -0.0039 to -0.0003).
- XGBoost depth 1 (no interactions) is as good as depth 3: the four features have no useful interactions, which is why the logistic regression is already so good.
- Overfitting: an unrestricted Random Forest scores 0.95 CV log loss and AUC 0.69 (worse than guessing the average).
- Monotonicity along the centre line (2-40 m): xG goes up 58 times for rf, 7 for xgb, 0 for xgb_mono and logit_A.
- Ends of the distance range: under 4 m the trees predict ~70% (train goal rate 67.8%, 59 shots) while the logistic regression climbs to ~85%; beyond 30 m the trees stay ~2% (train 2.4%, 548 shots) while the logistic regression drops to ~1%. Few shots there, so overall log loss barely changes.
- Permutation importance (test): distance first for logit_A, xgb and xgb_mono; the Random Forest puts angle slightly ahead of distance because it spreads the information over the two correlated features. Header and counter attack follow in all models.
- Recommendation: keep `logit_A` as the main xG model (as good as the trees, smooth, monotone, explainable with odds ratios). `xgb_mono` is the best alternative if a tree model is wanted.
- For Hasan (Day 5 analysis): `data/processed/test_predictions.csv` now has `xg_baseline`, `xg_logit_A`, `xg_logit_B`, `xg_rf`, `xg_xgb`, `xg_xgb_mono`. Figures 22-26 added.

## 2026-11-29 - Day 5: ROC, calibration and model comparison (Hasan)
- Added `notebooks/07_model_comparison.ipynb` and figures 27-29. Added `roc_points`, `plot_roc` and `calibration_stats` (slope, calibration-in-the-large, ECE) to `src/evaluate.py`. All on the same 1,696 test shots (`test_predictions.csv`).
- ROC (`27_roc_curves.png`): the five curves almost overlap. AUC logit_B 0.804, logit_A 0.798, rf 0.795, xgb 0.794, xgb_mono 0.794. Bootstrap by match: tree-vs-logit_A AUC differences all contain 0; logit_B is really better (+0.006, 95% CI +0.002 to +0.011).
- Threshold view (logit_A): shots with xG >= 0.10 are 37% of shots but hold 81% of goals; shots with xG >= 0.30 score 46.5%.
- Why the curves overlap: same four features, smooth one-direction effects, no useful interactions. The limit is the information in the data, not the model. Missing information known before the shot: goalkeeper and defender positions, the player's stronger foot (in Wyscout `players.json`). Shot power is post-shot information and does not belong in xG.
- Calibration: all models well calibrated (slope 1.02-1.08, ECE 1.1-1.6 points, about 4% more xG than goals). By body part, attack type and distance every model stays inside the expected noise (2 sd). Headers get slightly too much xG in every model (goals/xG 0.81-0.90): the model knows a shot is a header, not how hard the header was (flight of the ball, timing, a challenging defender).
- Game state is the only clear calibration miss: test losing 35 goals vs 57 xG (z = -3.3); train (out-of-fold) winning 1.19 (z = +3.1). The size is partly chance, the direction is the same in both sets: leading teams outscore their xG relative to trailing teams. logit_B corrects part of it.
- Comparison (`29_xg_agreement.png`): CV log loss logit_B 0.2922, xgb_mono 0.2926, logit_A 0.2928, xgb 0.2929, rf 0.2934; differences are ~10x smaller than the fold-to-fold spread. Shot by shot the models agree (r ~0.98, median gap 0.013 xG). The largest gaps are tap-ins under ~4 m: logit_A up to 0.96, trees ~0.70 (train goal rate 67.8%), so logit_A slightly overrates tap-ins; too few shots to matter for totals. Player xG totals (54 players in test) correlate 0.98-0.99 across models.

### Decision: main xG model = logit_A (agreed by Hasan and Ali)
- **Chosen:** `logit_A` (distance, angle, header, counter_attack).
- **Why:**
  1. As good as the tree models: no real difference in log loss or AUC (CV and bootstrap).
  2. Follows football logic: further away never gives more xG, a wider angle never gives less (0 monotonicity breaks; Random Forest 58).
  3. Explainable: every effect is an odds ratio (+5 m x0.57, header x0.43, counter attack x2.26).
  4. xG should measure **chance quality**. `logit_B` is slightly better (log loss -0.0021, AUC +0.006, both real), but it puts the score inside xG: the same chance would get more xG when winning, which mixes match situation into the player and team analysis.
- **Known weaknesses:** misses the game-state effect (studied separately on Days 6-7); slightly overrates tap-ins under ~4 m; slightly overrates headers.
- **Open door:** this is not final. `xg_logit_B` stays in `test_predictions.csv`, and the Day 6-7 code takes the xG column as a parameter (default `xg_logit_A`), so switching to B is a one-line change. Switch if the Day 6-7 analysis shows that game state distorts the player or team results.
- **For Day 6:** `test_predictions.csv` covers only the test set (~20% of the season). Player analysis needs xG for every shot of the season.

## 2026-11-29 - Day 6: player aggregation and tables (Hasan)
- Downloaded `players.json` and `teams.json` (Figshare articles 7765196 and 7765310, same dataset) into `data/raw/` (not in Git; README updated). Added `src/names.py`: decodes escaped names (`M. Özil` -> `M. Özil`), keeps `playerId` 0 (one Watford shot) as `Unknown`. All 8,881 shots get a player and team name.
- Added `src/season_xg.py` -> `data/processed/shots_xg.csv`: xG for **every shot of the season**, out-of-fold (5 folds by match, 76 matches each): each shot is predicted by models fitted on the other 4 folds. Open play: `logit_A` and `logit_B` (both kept: open door). Free kicks: free-kick goal rate of the other folds (~5%, only 18 goals: too few for a model). Penalties: penalty goal rate of the other folds (~70%).
- Checks: goals/xG by type 1.00 (open play), 0.99 (free kicks), 0.99 (penalties). Against Ali's `test_predictions.csv`: correlation 0.999, mean difference 0.003 xG. Season-wide out-of-fold AUC is 0.781 (test set 0.798, which was a slightly easy set); 0.78 is the realistic number.
- Added `src/aggregate.py` -> `data/processed/player_xg.csv`. `aggregate(shots, by, xg_col)` works for any grouping (players now, teams on Day 7). Main totals are **non-penalty** (open play + free kicks); penalties in `pens`, `pen_goals`, `pen_xg`; `z = (goals - xG) / sqrt(sum xG(1-xG))`. `check_totals` fails if the player table does not add up to the shot table. 11 players changed clubs mid-season: shown with the club of most of their shots (`n_teams`).
- Real-world check: Salah 31 + 1 penalty = 32 league goals (correct). Kane 27 + 2 = 29 (real 30; the Stoke goal re-credited from Eriksen is probably still under Eriksen in the data).
- `MIN_SHOTS = 30` for the rankings (Hasan's choice): 98 players, median 4.8 xG. Notebook `08_player_xg.ipynb`, figure 30.
- Tables: most xG Kane 22.8, Salah 17.5, Sterling 14.3. Above xG (|z| > 2): Salah +13.5, Firmino +6.1, Mahrez +5.9, Sané +5.3, Coutinho +4.0. Below: Benteke -7.4 (9.4 xG, 2 goals), Richarlison -6.0. Lowest xG per shot: Xhaka, Shelvey, De Bruyne (long-range shooters).

### Open-door check: model A vs B on players
- Model B barely changes the player picture: rank correlation 0.995, average change 0.04 xG, largest about +-1 xG, largest move in the goals-minus-xG ranking 10 of 98 places.
- The change follows game state (correlation 0.80 with the share of a player's shots taken while winning): with A, players of teams often ahead (Kane, Agüero, Sterling, Firmino) look up to about 1 goal better at finishing; players of teams often behind (Niasse, Diouf, King) slightly worse.
- **Decision (Hasan): keep `logit_A`**; the effect is small next to the differences being interpreted.
- **Warning for Ali (Day 6 analysis):** for players of teams that are often winning, up to about 1 goal of a positive goals-minus-xG can come from game state, not finishing (Firmino +6.1 with A, +5.4 with B). Check `xg_logit_B` before calling a top-team player a great finisher by 1-2 goals. With 98 players, about 5 are expected beyond |z| > 2 by chance alone.
- Future idea: `foot` in `players.json` makes it possible to test the weaker-foot effect (Day 5 idea).

## 2026-12-04 - Day 6: goals vs xG, luck or finishing skill? (Ali)
- Question: Hasan's tables show *how far* each player is from his xG; this day asks *how much of that gap is real finishing skill and how much is luck*. Added `src/finishing.py` -> `data/processed/player_finishing.csv` (98 players with >= 30 non-penalty shots, not in Git) and notebook `09_player_analysis.ipynb`, figures 31-34. Model `logit_A`, out-of-fold season xG, non-penalty totals.
- **Frequent shooters beat the model:** the 98 regulars score 630 goals from 572 xG (goals/xG 1.10, +58); the other 329 players 302 from 360 (0.84, -58). The model describes the average Premier League shooter, so "above xG" means above that, not above the average striker.
- **Test 1, simulation (20,000 seasons where every shot goes in with probability = its xG):** 7 players beyond |z| > 2, luck alone gives 4.0 on average (95% range 1-8), p = 0.11: the |z| > 2 list alone is not proof of skill. But the spread of z over all 98 players is wider than luck (sd 1.18 vs 1.00, p = 0.01): real finishing differences exist.
- **Single players (Benjamini-Hochberg, 98 tests):** only Salah has q < 0.10 (p 0.001, q 0.08). Benteke, Sané, Mahrez, Firmino, Coutinho, Richarlison: q 0.3-0.6, possible under luck. With model B Salah's q is 0.13: strong evidence, not proof.
- **Test 2, split-half (matches split in two random halves, 200 times):** correlation between halves 0.68 for chance quality (xG per shot) but only 0.07 for finishing (goals - xG per shot); full-season reliability 0.81 vs 0.14. Where a player shoots from is a stable trait; how well he finishes barely is.
- **Test 3, shrinkage (Paule-Mandel, as in meta-analysis):** I2 = 0.26 (a quarter of the spread in goals - xG is real), true finishing spread 2.2 goals per 100 shots, average regular +0.9 per 100 shots. Best guesses of true finishing: Salah +13.5 -> +6.2, Kane +4.2 -> +2.8 (z only 1.0, but 172 shots), Firmino +6.1 -> +2.5, Mahrez +5.9 -> +2.3, Eriksen +3.7 -> +2.1; Benteke -7.4 -> -0.8, Richarlison -6.0 -> -1.3 (lowest estimate).
- **By zone:** Salah's surplus is inside the box (16 goals from 9.6 xG at 11-18 m, 10 from 5.3 under 11 m); Mahrez and Coutinho's mostly from beyond 18 m (4 from 1.5 each; Coutinho 43 of 52 shots from there): long shots, the least repeatable kind. Benteke: 0 goals from 5.2 xG with his feet inside 18 m, 2 from 4.1 with headers.
- **Robustness:** model B: I2 0.22, tau 2.0, rank correlation of shrunk estimates with A 0.995, same top two (Salah, Kane) and same bottom two (Benteke, Richarlison); Liverpool/City players lose a few tenths, as Hasan predicted. Header bias: season-wide out-of-fold header goals / xG = 178 / 178.2 = 1.00, so the test-set over-prediction (notebook 07) does not hold for the whole season; no correction needed.
- Penalties not ranked: 2-8 per taker at a 70% base rate is too few (Milivojević 7/8 the most).
- **Verdict:** real elite finisher: Salah. Good finishers quietly: Kane, Eriksen. Good but lucky too: Firmino, Mahrez, Sané, Coutinho (shrunk ~ +2). Unlucky rather than bad: Benteke, Richarlison. Main message for the report: finishing skill is real but small; chance quality and volume describe a player much better than goals - xG; expect regression to the mean (+6 this season ~ +2 next season).
- Limitations: one season (the real test is season to season); no goalkeeper/defender positions in the model, so some "finishing" may be better chances the model cannot see (one-on-ones).
- Small fixes in `aggregate.py` (behaviour unchanged): (1) `main_team` breaks ties alphabetically. Mangala had the same number of shots for Everton and Man City, so the team changed between computers; now always Everton, as in Hasan's file. (2) `player_xg.csv` is saved rounded to 6 decimals, so re-running the script no longer shows the file as modified in Git because of last-digit float noise. Added `scipy` to `requirements.txt` (used directly by `finishing.py`; it was already installed with statsmodels).

## 2026-12-09 - Day 7: team xG calculations (Ali)
- Added `src/team_xg.py` -> `data/processed/team_xg.csv` (20 teams, **kept in Git** for Hasan's Day 7 analysis; `.gitignore` exception) and notebook `10_team_xg.ipynb`, figures 35-38.
- **Attack and defence with the same function:** every shot gets an `opponent` column; `aggregate(shots, "team")` gives attack (xG for), `aggregate(shots, "opponent")` gives defence (xG against). Non-penalty main totals, as in the player tables; penalties and own goals in their own columns. The opponent comes from the events (who played whom), not from the shots.
- **Scores and points** rebuilt from the goal events with Hasan's `game_state.find_goals` (own goals included): 18 of 20 teams have exactly the real 2017/18 points, 1,017 goals (real 1,018). **Data error:** City 1-0 Chelsea (Sep 2017, De Bruyne) has no goal tag in Wyscout, so it is 0-0 in the data: City 98 points instead of 100, Chelsea 71 instead of 70. Kept as is (the xG model uses the same shots), only noted.
- **Expected points (xPts):** each match replayed 10,000 times, every shot going in with probability = its xG. Points vs xPts r = 0.90; goal difference vs xG difference r = 0.95.
- **Over/under-performers (points - xPts):** Man United +19 (xPts rank 6), Burnley +11, Man City +10; West Brom -17 (20th, xPts rank 10), Palace -14, Southampton -11, Watford -9. Liverpool 75 vs 76: 2nd by xPts.
- **Where it comes from:** Man United conceded 18 fewer goals than their xGA (z -3.2; De Gea), Burnley 17 fewer (z -2.6; Pope), Newcastle 13 fewer. Attack: City +23 (z 3.2), Liverpool +15 (z 2.2), Palace -13 (z -2.2; Benteke alone -7.4).
- **Luck vs skill (shrinkage from `finishing.py`, reused unchanged):** I2 0.53 for attack, 0.45 for defence (players: 0.26): about half of a team's gap is real, because a team takes ~500 shots. Best guesses: City +13, Liverpool +9, Palace -7; Burnley -9, Man United -8 goals against.
- **Game state matters for teams:** model B gives City +5.3 xG, Liverpool +3.6, Tottenham +2.5, teams often behind -1.5 to -2. City's finishing +23.1 becomes +17.8 with B, Liverpool's +15.4 becomes +11.8. Rankings barely move (xPts rank correlation A vs B 0.998). **Decision (Ali): keep `logit_A` as the main model, but `team_xg.csv` also has the model B columns (`*_B`); quote B next to A for team finishing.**
- **Prediction (split-half, each team's matches split in two random halves of 19, 500 times):** xG predicts the other half slightly better than goals in every row (goals for 0.81 vs 0.80, goals against 0.50 vs 0.47, goal difference 0.79 vs 0.78, points 0.75 vs 0.74), but only in 56-61% of the splits. The top six were so far ahead that any measure separates strong and weak teams; xG helps most for goals against, the noisiest part.
- **Style columns for Hasan:** `header_xg_share` (Burnley, West Brom 32%, Everton 25%), `counter_xg_share` (Leicester 14%, Tottenham, Palace 12%), `long_shot_share` (Newcastle 54%, Huddersfield 53%), each also `_against`. Questions for the profiles are at the end of notebook 10.

## 2026-12-10 - Day 7: team attack and defence profiles (Hasan)
- Added `notebooks/11_team_profiles.ipynb`, figures 39-42 and `reports/team_profiles.md` (20 profile cards + team types). Answers the questions at the end of notebook 10. Reuses Ali's `team_xg.csv`, `match_table`/`add_opponent` and `shrink_finishing` unchanged.
- **Attack, volume vs quality** (`39_attack_volume_quality.png`): xG per match = shots per match x xG per shot, split exactly on a log scale. The big teams win on **volume** (Liverpool, Tottenham, Arsenal 91-97% of their extra xG, City 82%). Volume spread is ~5x its noise; chance-quality spread only ~1.2x (Kruskal-Wallis p = 0.09). Only Chelsea (0.095 xG per shot, z -2.8; 51% long shots) and Huddersfield (0.093, z -2.5) are clearly different. Man United: fewer but good chances (0.116, z +1.6, tendency). Reading (Hasan): opponents sit deep against big teams, so they attack all match (volume), and the crowded box stops their chances getting easier (quality).
- **Defence** (`40_defence_volume_quality.png`): here both are real (quality spread 1.4x noise, Kruskal-Wallis p = 0.0001). Big teams concede few shots because they have the ball (City 5.9, Liverpool 6.9 per match, league 11.6). West Brom (z -2.7) and Burnley (z -2.3) allow only poor chances; Watford (z +2.7) and Newcastle (z +2.2) good ones. Hasan's idea "they push opponents to narrow angles" was tested: the centre is closed (44-46% of shots against from the central box, league 50%) but shots go **out**, not wide (51-54% from beyond 18 m vs 47%; narrow angles 31% vs 29%). Why defence quality is real and attack quality is not (Hasan): defending is collective and organised, a team chooses where it lets the opponent shoot; in attack the space depends on the opponent's defence, which changes every week.
- **Style** (`41_team_style.png`, bootstrap by match, 2,000 replays): headers are the clearest signal (2.3x noise): Burnley and West Brom 32% of xG, Everton 25%; City and Arsenal 10% (Hasan: crosses from the wings and tall forwards vs short passing through the centre). Liverpool concede only 4% of xG from counters (gegenpressing). West Brom force the most long shots against (55%). Leicester: 14% of xG from counters (highest) but z 1.56. An independent **fast-break** measure from the event stream (shot within 15 s of winning the ball in the own half; 447 shots, 14.3% goals) also puts Leicester 3rd (z 1.47): tendency, not proof; one season is too few shots (27). Both measures confirm Swansea, Everton, Watford as clearly *not* counter-attacking.
- **Over/under-performers** (`42_team_overperformance.png`): GD - xGD split into finishing, defence + keeper, penalties, own goals (r 0.91 with points - xPts). Shrinkage I2 0.53 attack, 0.45 defence (same as Ali). Defence split with the on-target tag (post-shot, analysis only, never a model input; on-target shots score 2.13x their xG): **Man United** +18.1 = keeper +17.4 (De Gea), defenders +0.7, ~8 real; **Burnley** +16.7 = defenders +8.0 + keeper +8.6; **Newcastle** keeper +15.0; **West Brom** keeper -11.3; **Watford** defenders -10.7. Palace (Hasan): unlucky (58 xPts, 7th; Benteke -7.4 of -13.4). West Brom (Hasan: weak) refined: mid-table chances (xPts 10th), lost at both ends; ~8 of 19 goals real.
- **Stability test** (Hasan: "a team's defensive system is more stable than one keeper"): split-half inside the season gives the opposite tendency (keeper part r 0.26, defenders part r 0.01), but with 20 teams and 19 matches per half the test is weak and says nothing about the next season. Both explanations stay open.
- **Model B** for City and Liverpool: finishing +23.1 -> +17.8 and +15.4 -> +11.8; still exceptional.
- **Team types** (in `team_profiles.md`): dominant possession (City, Liverpool, Tottenham, Arsenal, Chelsea); selective attack, keeper-led defence (Man United); deep block and aerial attack (Burnley, West Brom, Everton); counter-attacking, tendency (Leicester); open defence (Watford, Newcastle, Huddersfield); outshot and under pressure (Swansea, Stoke, Brighton, West Ham, Bournemouth); balanced, let down by finishing (Palace, Southampton).
- Note for Ali: pulling main after PR #13 deletes the local `players.json` / `teams.json`; restore them from history (see README).
