# xG-Analyzer: findings

An expected goals (xG) model for the Premier League 2017/18, and what it says about shots, players and teams.
Hasan Berk Çoban and Alican Aksel. Every number comes from the notebooks in `notebooks/` (named in brackets); daily
decisions are in `NOTES.md`. Figures are in `reports/figures/`.

## Summary

**Main message: where and how often a player or a team shoots matters much more than how well they finish.**

- **Chance quality and volume repeat, finishing barely does.** Where a player shoots from is stable from one half of
  the season to the other (r 0.68); goals - xG is not (r 0.07). Only about a quarter of the spread in players'
  goals - xG is real; Salah is the only clear elite finisher. Big teams win by shooting more, not by getting
  better chances.
- **For teams finishing is more visible** (about half of the gap is real, because a team takes ~500 shots), but
  even there the shot share separates the levels of the league (r 0.85 with points).
- **A simple model is enough.** A logistic regression with four features (distance, angle, header, counter attack)
  is as good as Random Forest and XGBoost (AUC ~0.80) and is easy to explain. The limit is the information in the
  data, not the model.
- **Teams reach the same level by different roads.** Open-defence and deep-block teams concede the same xG and
  win the same points, one by allowing few good chances, the other by allowing many poor ones.

## 1. Data

- **Source:** Wyscout event data for the Premier League 2017/18 (Pappalardo et al. 2019, Figshare): 380 matches,
  643,150 events. Understat was down when we started, so we switched to Wyscout.
- **Shots:** 8,881 = 8,451 open-play shots, 350 direct free kicks and 80 penalties. Penalties and free kicks are
  stored as `Free Kick` events in Wyscout and were missing at first (notebook 01).
- **Features known at the moment of the shot:** location (percent of the pitch, rescaled to a 105 x 68 m pitch),
  distance to the goal centre, angle between the posts, body part, counter attack, and the score before the shot
  (game state, rebuilt from the goal events: 1,017 goals, real 1,018). Post-shot information (on target, where the
  ball went) never enters the model; it is used only to check results.
- **Checks:** scores and points rebuilt from the events match the real table for 18 of 20 teams; the difference is
  one Wyscout recording error (City 1-0 Chelsea has no goal tag). Salah 32 league goals (correct), Kane 29 (real 30).

![Where shots and goals come from](figures/50_shot_zones.png)

**Where goals come from** (notebook 14): 43% of non-penalty shots are taken from outside the box and give 14% of the
goals; the central lane of the box gives 38% of the shots and 73% of the goals (the six-yard box alone 6% of the
shots, 22% of the goals). Distance is the main driver: half of all shots under 6 m score, beyond 20 m only 2-3%.

![Body part by distance](figures/16_goal_rate_body_part_by_distance.png)

**Headers** look better overall (13.5% vs 10.3%) only because they are taken closer; at the same distance they score
about half as often (0-8 m: 27% vs 46%). Distance is a confounder, so the model uses both together (notebook 04).

![Game state](figures/17_goal_rate_game_state.png)

**Game state:** shots taken while winning score more often (13.8% vs 9.3% while losing), at every distance. Winning
teams get more counter-attack chances against an opponent that has to push forward (notebook 04).

## 2. The xG model

- **Setup:** open-play shots, split **by match** (all shots of a match on the same side), 5-fold cross-validation
  by match on the training matches, the test set (76 matches, 1,696 shots) used once at the end (notebooks 05-07).
- **Candidates:** logistic regression A (distance, angle, header, counter attack), B (A + score difference),
  Random Forest, XGBoost, XGBoost with monotone constraints.

![Odds ratios](figures/18_odds_ratios.png)

| Model | CV log loss | Test log loss | Test AUC |
|---|---|---|---|
| Baseline (every shot = average rate) | - | 0.334 | 0.50 |
| **logit_A (main model)** | 0.2928 | 0.2753 | 0.798 |
| logit_B (+ score difference) | 0.2922 | 0.2732 | 0.804 |
| XGBoost, monotone | 0.2926 | 0.2765 | 0.794 |
| XGBoost | 0.2929 | 0.2762 | 0.794 |
| Random Forest | 0.2934 | 0.2765 | 0.795 |

![ROC curves](figures/27_roc_curves.png)

- **All models are equally good.** The differences (~0.001 log loss) are about 10 times smaller than the spread
  between folds, and every tree-vs-logistic bootstrap interval contains 0. XGBoost works best at depth 1 (no
  interactions): with four smooth, one-direction features a logistic regression already captures everything.
  The limit is the information in the data, not the model.
- **Decision: `logit_A` is the main model** (agreed by both): as good as the trees; never gives more xG for a longer
  distance or a narrower angle (the Random Forest breaks this 58 times along the centre line); every effect is an
  odds ratio (+5 m x0.57, +10 deg x1.27, header x0.43, counter attack x2.26). `logit_B` is slightly but really
  better (log loss -0.0021, AUC +0.006), but it puts the score inside xG: the same chance would be worth more when
  winning. xG should measure chance quality, so B was kept as an open door and used to check the player and team
  results.
- **xG for the whole season:** every shot is predicted out-of-fold (by a model that did not see its match).
  Season-wide AUC 0.78, goals / xG 1.00 for open play, free kicks and penalties.

![Calibration by group](figures/28_calibration_by_group.png)

![The model on the pitch](figures/51_xg_model_map.png)

- **Calibration:** good overall (slope 1.02-1.08) and in the central lane of the box zone by zone (goals / xG
  0.98-1.06). Two known misses:
  - **Game state:** losing teams score fewer goals than their xG, winning teams more (z -3.3 and +3.1). This is the
    effect model B captures.
  - **Tight angles beside the six-yard box:** 6 goals from 15.4 xG on 151 shots (p 0.004). It was found after
    looking at 15 zones, so it is a strong tendency, not proof. A distance x angle interaction does not fix it
    (13.7 xG, same log loss): the likely missing piece is the goalkeeper's position. Kept as a limitation
    (1.8% of shots, about 9 goals in a season).

## 3. Players: luck or finishing skill?

![Goals vs xG](figures/30_player_goals_vs_xg.png)

- **Most chances** (non-penalty, 98 players with >= 30 shots): Kane 22.8 xG, Salah 17.5, Sterling 14.3. Furthest
  above xG: Salah +13.5, Firmino +6.1, Mahrez +5.9; below: Benteke -7.4, Richarlison -6.0 (notebook 08).
- **Is it skill?** (notebook 09)
  - In 20,000 seasons of pure luck (every shot scores with probability = its xG), 4 players on average land beyond
    |z| > 2; we see 7 (p 0.11). The list alone is not proof, but the spread over all 98 players is wider than luck
    (p 0.01): real finishing differences exist.
  - Only **Salah** stands out after correcting for 98 tests (q 0.08).
  - **Split-half:** where a player shoots from repeats from one half of the season to the other (r 0.68); how well
    he finishes barely does (r 0.07).
  - **Shrinkage:** about a quarter of the spread in goals - xG is real. Best guesses of real finishing: Salah +13.5
    -> +6.2, Kane +4.2 -> +2.8, Firmino +6.1 -> +2.5; Benteke -7.4 -> -0.8.

![Split-half](figures/32_finishing_split_half.png)

![Shrinkage](figures/33_finishing_shrinkage.png)

![Four finishing profiles](figures/52_player_shot_maps.png)

**Four profiles** (notebook 14):
- **Salah vs Kane:** the same chance quality (0.125 vs 0.132 xG per shot); Salah's extra goals are finishing. Part of
  Kane's high xG is volume of low-value shots (36% from outside the box, vs 24% for Salah).
- **Benteke:** the best chances in the league (0.178 xG per shot, 92% in the box). He hits the target as often as
  similar shots (18 vs 21.7); keepers saved 16 of his 18 shots on target. Mostly bad luck.
- **Coutinho:** 71% of his shots from outside the box, +4.0 from long shots, the least repeatable kind of finishing
  (best guess +1.7).

**Model B check:** the picture does not change (rank correlation 0.995). Players of teams that are often winning
lose up to about 1 goal of their surplus (Firmino +6.1 -> +5.4).

## 4. Teams

![Points vs xPts](figures/36_team_points_vs_xpts.png)

- **Expected points:** every match replayed 10,000 times from its shots. Points vs xPts r 0.90. Furthest above:
  Man United +19, Burnley +11, Man City +10; below: West Brom -17, Crystal Palace -14, Southampton -11
  (notebook 10).
- **About half of a team's gap is real** (shrinkage: 0.53 for attack, 0.45 for defence; 0.26 for players), because
  a team takes about 500 shots in a season.
- **Model B for teams:** City +5.3 xG, Liverpool +3.6. City's finishing +23.1 becomes +17.8 with B, still
  exceptional; rankings barely move (0.998).

![Attack](figures/39_attack_volume_quality.png)

![Defence](figures/40_defence_volume_quality.png)

- **Attack: volume, not quality** (notebook 11). The big teams win by shooting more (91-97% of the extra xG of
  Liverpool, Tottenham and Arsenal is volume). Chance quality barely differs (p 0.09): against big teams the
  opponent sits deep, so the extra attacks do not get easier.
- **Defence: both volume and quality** (p 0.0001). West Brom and Burnley allow only poor chances (they close the
  centre and push shots outside the box); Watford and Newcastle allow good ones.

![Style](figures/41_team_style.png)

![Over-performance](figures/42_team_overperformance.png)

- **Where the points above xPts come from:** Man United +18 goals against = mostly the goalkeeper (+17.4, De Gea);
  Burnley +17 = defenders +8 and goalkeeper +9; Newcastle goalkeeper +15. West Brom lost at both ends (goalkeeper
  -11). Crystal Palace were unlucky: 58 xPts (7th), Benteke alone -7.4 goals.

## 5. Team styles (K-Means)

![Clusters](figures/44_cluster_map.png)

- **Features** (process, not results): share of the shots in a team's matches, xG per shot conceded, share of xG
  from headers. Points and goals were left out on purpose, otherwise the clustering only rebuilds the table
  (notebook 12).
- **k = 3** is the only k clearly better than shuffled data (p 0.01); the same clusters from 100 of 100 random
  seeds. Burnley, West Brom and Everton are the most stable group (95% together in 500 replayed seasons) and are
  kept as a sub-type, not as a fourth cluster (notebook 13).

| Group | Teams | Style | Points (xPts) |
|---|---|---|---|
| **Dominant** | Man City, Liverpool, Tottenham, Arsenal, Chelsea, Man United | 64% of the shots in their matches | 77.5 (70.4) |
| **Open defence** | Newcastle, Huddersfield, Watford, Bournemouth | Concede few but good chances (0.119 xG per shot) | 41.5 (43.5) |
| **Deep block, aerial** | Burnley, West Brom, Everton | Outshot, but only from far; 30% of xG from headers | 44.7 (45.6) |
| **Deep block, outshot** | West Ham, Brighton, Southampton, Stoke, Swansea, Crystal Palace, Leicester | The same idea, less extreme | 39.3 (45.4) |

![Points by cluster](figures/49_cluster_points.png)

![Shots conceded by style](figures/53_cluster_shots_conceded.png)

- **Two roads to the same level.** Open defence and deep block concede the same xG per match (1.39 vs 1.35) and the
  same central-box shots (5.0 vs 4.9). The deep block gives away about 1.5 more cheap long shots per match; the open
  defence more six-yard shots (0.97 vs 0.77). Points 41.5 vs 40.9: style, not level (notebooks 13, 14).
- **The shot share separates the levels** (r 0.85 with points). Dominant teams also beat their xPts (+7.1 per team,
  p 0.02): finishing and game state.

## 6. Limitations

- **One season.** Every "is it skill?" test is inside 2017/18; the real test of finishing and goalkeeping is the
  next season.
- **No positions of the goalkeeper and defenders.** One-on-ones, open goals and blocked shooting lanes look the same
  to the model; this is the likely cause of the tight-angle miss and some of what looks like finishing.
- **Game state is outside the main model.** It was studied with model B: small for players (up to ~1 goal), larger
  for the top teams (City +5 xG).
- **Free kicks and penalties** get a flat rate (5% and 70%); 18 free-kick goals are too few for a model.
- **Data errors:** a few Wyscout recording errors (one missing goal tag, one goal without a shot event); the pitch
  size is assumed (105 x 68 m).
- **Clusters describe whole seasons, not single matches**, and are built from 20 teams; the tests on them are weak.

## 7. Discussion

- **What this is useful for (Hasan's reading):** understanding how the next opponent plays and how its players
  play. The data says which parts can be trusted: a team's defensive style is real (defences differ clearly in the
  quality of the shots they allow), while attacking chance quality hardly differs between teams; for players,
  chance quality and volume repeat, finishing does not. So an opponent report should describe where a team lets
  the opponent shoot and where its players shoot from, not how many goals they scored above their xG.
- **For recruitment (a suggestion, not tested):** the same logic says to judge a striker by the chances he gets,
  not by goals - xG. Benteke (best chances in the league, 2 goals) was mostly unlucky; Coutinho's +4 from long
  shots will probably not repeat.
- **Deep block or open game? (a suggestion, not a result):** both styles concede the same xG, but a deep block
  turns the danger into cheap long shots, and many small chances give slightly more clean sheets than a few big
  ones with the same xG (28.8% vs 26.8% modelled, 24.5% vs 22.4% real). A weaker team might therefore choose a deep
  block against the big teams, who will have the ball anyway, and a more open game against equals. The clusters
  describe whole seasons, not single matches, and the gain is small, so this needs a match-level test before it is
  more than an idea.

## 8. Future work

1. **Positions of the goalkeeper and defenders at the moment of the shot** (freeze-frame or tracking data; not in
   the public Wyscout data). This is the most important missing information: it would show one-on-ones, open
   goals and blocked lanes, and is the likely cause of the tight-angle miss and of part of what looks like
   finishing skill.
2. **The next season:** the real test of finishing and goalkeeping skill is whether the shrunk estimates predict
   2018/19 better than the raw goals - xG.
3. **Smaller additions:** the player's stronger foot (`foot` in `players.json`), a model for direct free kicks with
   more seasons, other leagues of the same Wyscout dataset.
