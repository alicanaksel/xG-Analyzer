# Team profiles, Premier League 2017/18

Built in `notebooks/11_team_profiles.ipynb` (Day 7). Model `logit_A`, non-penalty xG.
'Real' = shrunk estimate (Paule-Mandel); 'clear' = |z| > 2; 'tendency' = suggestive, not proven.


## Team types

- **Dominant possession:** Very high shot volume and few shots conceded: they keep the ball in the opponent's half. Chelsea get there with many poor shots. *(Manchester City, Liverpool, Tottenham Hotspur, Arsenal, Chelsea)*
- **Selective attack, keeper-led defence:** Fewer but good chances, an average defence in front of an outstanding goalkeeper. *(Manchester United)*
- **Deep block and aerial attack:** Concede many shots but only poor ones (compact centre, shots pushed far out); attack through crosses and headers. *(Burnley, West Bromwich Albion, Everton)*
- **Counter-attacking (tendency):** Low volume, the highest share of xG from counter attacks; two measures agree but neither is proven. *(Leicester City)*
- **Open defence:** Let opponents shoot from close range and from good positions. *(Watford, Newcastle United, Huddersfield Town)*
- **Outshot and under pressure:** Low or average attacking volume and very many shots conceded. *(Swansea City, Stoke City, Brighton & Hove Albion, West Ham United, AFC Bournemouth)*
- **Balanced, let down by finishing:** Average volume at both ends, but finished far below their chances. *(Crystal Palace, Southampton)*

## 1. Manchester City (xPts rank 1)

*Type: Dominant possession*

- **Attack:** very high volume (16.7 shots per match); good chances (0.115 xG per shot, tendency)
- **Defence:** allows very few shots (5.9 per match)
- **Style:** few headers (10% of xG): chances come from the feet
- **Luck vs skill:** 98 points vs 88 expected (+10). Finishing +23.1 goals (real ~+13.2); defence -1.4 (real ~-0.4)

## 2. Manchester United (xPts rank 6)

*Type: Selective attack, keeper-led defence*

- **Attack:** high volume (12.8 shots per match); good chances (0.116 xG per shot, tendency)
- **Defence:** allows an average number of shots (10.8 per match)
- **Style:** -
- **Luck vs skill:** 81 points vs 62 expected (+19). Finishing +9.9 goals (real ~+4.8); defence +18.1 (real ~+7.8) - keeper +17.4, defenders/blocks +0.7

## 3. Tottenham Hotspur (xPts rank 3)

*Type: Dominant possession*

- **Attack:** very high volume (15.7 shots per match)
- **Defence:** allows few shots (8.9 per match)
- **Style:** few headers (14% of xG): chances come from the feet
- **Luck vs skill:** 77 points vs 70 expected (+7). Finishing +5.3 goals (real ~+2.7); defence +3.5 (real ~+1.3)

## 4. Liverpool (xPts rank 2)

*Type: Dominant possession*

- **Attack:** very high volume (16.4 shots per match)
- **Defence:** allows very few shots (6.9 per match)
- **Style:** concedes almost no counter attacks (4% of xG against)
- **Luck vs skill:** 75 points vs 76 expected (-1). Finishing +15.4 goals (real ~+8.7); defence -6.9 (real ~-2.3)

## 5. Chelsea (xPts rank 4)

*Type: Dominant possession*

- **Attack:** very high volume (15.0 shots per match); poor chances (0.095 xG per shot, clear)
- **Defence:** allows few shots (9.3 per match)
- **Style:** -
- **Luck vs skill:** 71 points vs 64 expected (+7). Finishing +2.9 goals (real ~+1.3); defence +2.8 (real ~+1.1)

## 6. Arsenal (xPts rank 5)

*Type: Dominant possession*

- **Attack:** very high volume (14.9 shots per match)
- **Defence:** allows few shots (10.4 per match)
- **Style:** few headers (10% of xG): chances come from the feet
- **Luck vs skill:** 63 points vs 63 expected (-0). Finishing +7.3 goals (real ~+3.7); defence -3.5 (real ~-1.5)

## 7. Burnley (xPts rank 16)

*Type: Deep block and aerial attack*

- **Attack:** low volume (9.5 shots per match)
- **Defence:** allows very many shots (14.2 per match); opponents only get poor chances (0.096, clear)
- **Style:** relies on headers (32% of xG); almost no counter attacks (5% of xG)
- **Luck vs skill:** 54 points vs 43 expected (+11). Finishing -3.9 goals (real ~-2.1); defence +16.7 (real ~+8.6) - keeper +8.6, defenders/blocks +8.0

## 8. Everton (xPts rank 12)

*Type: Deep block and aerial attack*

- **Attack:** very low volume (8.6 shots per match); good chances (0.116 xG per shot, tendency)
- **Defence:** allows very many shots (13.7 per match)
- **Style:** relies on headers (25% of xG)
- **Luck vs skill:** 49 points vs 47 expected (+2). Finishing -1.1 goals (real ~-0.8); defence -4.0 (real ~-2.1)

## 9. Leicester City (xPts rank 8)

*Type: Counter-attacking (tendency)*

- **Attack:** low volume (10.2 shots per match)
- **Defence:** allows an average number of shots (12.4 per match)
- **Style:** counter attacks (14% of xG, tendency: two measures agree)
- **Luck vs skill:** 47 points vs 52 expected (-5). Finishing +5.1 goals (real ~+2.1); defence -7.6 (real ~-3.6) - keeper -9.4, defenders/blocks +1.8

## 10. AFC Bournemouth (xPts rank 17)

*Type: Outshot and under pressure*

- **Attack:** average volume (11.3 shots per match)
- **Defence:** allows very many shots (13.9 per match)
- **Style:** few headers (14% of xG): chances come from the feet
- **Luck vs skill:** 44 points vs 41 expected (+3). Finishing -0.3 goals (real ~-0.6); defence +1.1 (real ~+0.5)

## 11. Crystal Palace (xPts rank 7)

*Type: Balanced, let down by finishing*

- **Attack:** average volume (11.7 shots per match)
- **Defence:** allows an average number of shots (11.3 per match)
- **Style:** -
- **Luck vs skill:** 44 points vs 58 expected (-14). Finishing -13.4 goals (real ~-7.1); defence -4.9 (real ~-2.2)

## 12. Newcastle United (xPts rank 13)

*Type: Open defence*

- **Attack:** average volume (11.4 shots per match)
- **Defence:** allows an average number of shots (11.8 per match); opponents get good chances (0.119, clear)
- **Style:** many long shots (54% of shots); lets opponents shoot from close (42% long shots against)
- **Luck vs skill:** 44 points vs 45 expected (-1). Finishing -7.1 goals (real ~-4.0); defence +13.3 (real ~+5.7) - keeper +15.0, defenders/blocks -1.6

## 13. West Ham United (xPts rank 15)

*Type: Outshot and under pressure*

- **Attack:** very low volume (9.0 shots per match); good chances (0.116 xG per shot, tendency)
- **Defence:** allows very many shots (14.1 per match)
- **Style:** -
- **Luck vs skill:** 42 points vs 43 expected (-1). Finishing +6.0 goals (real ~+2.3); defence -6.9 (real ~-3.6)

## 14. Watford (xPts rank 9)

*Type: Open defence*

- **Attack:** average volume (10.9 shots per match)
- **Defence:** allows few shots (10.1 per match); opponents get good chances (0.125, clear)
- **Style:** lets opponents shoot from close (42% long shots against)
- **Luck vs skill:** 41 points vs 50 expected (-9). Finishing -4.5 goals (real ~-2.6); defence -8.9 (real ~-3.5) - keeper +1.8, defenders/blocks -10.7

## 15. Brighton & Hove Albion (xPts rank 14)

*Type: Outshot and under pressure*

- **Attack:** low volume (9.4 shots per match)
- **Defence:** allows very many shots (14.0 per match)
- **Style:** -
- **Luck vs skill:** 40 points vs 44 expected (-4). Finishing -8.6 goals (real ~-4.4); defence +4.5 (real ~+2.3)

## 16. Huddersfield Town (xPts rank 19)

*Type: Open defence*

- **Attack:** very low volume (8.9 shots per match); poor chances (0.093 xG per shot, clear)
- **Defence:** allows an average number of shots (11.0 per match)
- **Style:** lets opponents shoot from close (41% long shots against)
- **Luck vs skill:** 37 points vs 38 expected (-1). Finishing -7.6 goals (real ~-3.9); defence -3.9 (real ~-1.6)

## 17. Southampton (xPts rank 11)

*Type: Balanced, let down by finishing*

- **Attack:** average volume (11.2 shots per match)
- **Defence:** allows an average number of shots (12.3 per match)
- **Style:** -
- **Luck vs skill:** 36 points vs 47 expected (-11). Finishing -9.7 goals (real ~-5.4); defence -6.0 (real ~-2.9)

## 18. Stoke City (xPts rank 18)

*Type: Outshot and under pressure*

- **Attack:** low volume (9.7 shots per match)
- **Defence:** allows very many shots (14.3 per match)
- **Style:** concedes few headed chances (13%)
- **Luck vs skill:** 33 points vs 39 expected (-6). Finishing -4.2 goals (real ~-2.3); defence -1.8 (real ~-1.0)

## 19. Swansea City (xPts rank 20)

*Type: Outshot and under pressure*

- **Attack:** very low volume (8.4 shots per match)
- **Defence:** allows very many shots (13.4 per match)
- **Style:** almost no counter attacks (1% of xG)
- **Luck vs skill:** 33 points vs 35 expected (-2). Finishing -5.9 goals (real ~-3.0); defence +3.9 (real ~+1.8)

## 20. West Bromwich Albion (xPts rank 10)

*Type: Deep block and aerial attack*

- **Attack:** low volume (9.7 shots per match)
- **Defence:** allows many shots (12.8 per match); opponents only get poor chances (0.094, clear)
- **Style:** relies on headers (32% of xG); concedes almost no counter attacks (6% of xG against); forces opponents to shoot from distance (55% long shots against)
- **Luck vs skill:** 31 points vs 48 expected (-17). Finishing -9.2 goals (real ~-4.7); defence -7.5 (real ~-3.7) - keeper -11.3, defenders/blocks +3.9
