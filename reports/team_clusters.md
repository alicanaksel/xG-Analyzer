# Team clusters, Premier League 2017/18

Built in `notebooks/13_cluster_interpretation.ipynb` (Day 8) from the K-Means clusters of
`notebooks/12_team_clusters.ipynb`. Features: `shot_share`, `xga_per_shot`, `header_xg_share` (z-scored), k = 3.
Model `logit_A`, non-penalty xG. Points, goals and rank were not used for the clusters.

## The groups

| Group | Teams | In one sentence | Points (xPts) |
|---|---|---|---|
| **1. Dominant** | Man City, Liverpool, Tottenham, Arsenal, Chelsea, Man United (borderline) | Take 64% of the shots in their matches; win on volume, not on shot quality | 77.5 (70.4) |
| **2. Open defence** | Newcastle, Huddersfield, Watford, Bournemouth | Concede fewer but closer shots (0.119 xG per shot); shoot from far themselves | 41.5 (43.5) |
| **3a. Deep block, aerial** | Burnley, West Brom, Everton | Outshot, but only from far (0.096 per shot against); 30% of xG from headers | 44.7 (45.6) |
| **3b. Deep block, outshot** | West Ham, Brighton, Southampton, Stoke, Swansea, Crystal Palace, Leicester | The same idea as 3a, less extreme | 39.3 (45.4) |

## Main findings

- **The shot share separates the levels.** Clusters 2 and 3 play in opposite ways (few good shots against vs
  many poor ones) but concede the same xG per match (1.39 vs 1.35), create the same (1.07 vs 1.05) and end with
  the same points (41.5 vs 40.9). Open-defence teams do defend a little higher (1.4 points of pitch length,
  p 0.014), mostly a possession effect.
- **Dominant teams beat their chances:** +7.1 points above xPts per team (p 0.02); without Man United a tendency
  (+4.7, p 0.05). Finishing (+10.6 goals per team) and game state (model B: +8.0) are the reasons.
- **Teams between groups:** Crystal Palace (average in everything), Leicester (its counter attacks are not a
  feature), Man United (a top-six team in results, only 54% of the shots). The border between groups 2 and 3 is
  soft; the border with group 1 is hard.
- **k = 3 with a sub-type, not k = 4:** Burnley, West Brom and Everton are the most stable trio of the league
  (95% together in 500 replayed seasons), but k = 4 as a whole is less stable (median ARI 0.41 vs 0.47).
- The groups agree with the hand-made team types of `team_profiles.md` wherever the clusters are stable.

Figures: `47_cluster_profiles.png`, `48_cluster_two_roads.png`, `49_cluster_points.png`.
