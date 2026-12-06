# ==========================================
# Aggregate shot-level xG to players (and any other group)
# ==========================================
#
# Input : data/processed/shots_xg.csv   (from season_xg.py), data/raw/players.json, teams.json
# Output: data/processed/player_xg.csv
#
# Main totals (shots, goals, xg) are NON-PENALTY: open play + direct free kicks.
# Penalties are kept apart (pens, pen_goals, pen_xg), because a penalty is a
# 70% chance handed to whoever takes it; it says little about the player.
#
# The xG column is a parameter (default xg_logit_A, the main model). Switching
# to model B is one argument: player_table(shots, xg_col="xg_logit_B").
#
# Run from the project root:  python src/aggregate.py

from pathlib import Path

import numpy as np
import pandas as pd

from names import load_players, load_teams

BASE = Path(__file__).resolve().parent.parent
SHOTS_PATH = BASE / "data" / "processed" / "shots_xg.csv"
OUT_PATH = BASE / "data" / "processed" / "player_xg.csv"

MAIN_XG = "xg_logit_A"

# Minimum non-penalty shots for a player to appear in the over/under-performance rankings.
# With fewer shots, goals - xG is mostly chance. 30 shots keeps 98 players (median 4.8 xG).
MIN_SHOTS = 30


def load_shots(path=SHOTS_PATH):
    """All shots with out-of-fold xG, plus player and team names."""
    shots = pd.read_csv(path)
    return shots.merge(load_players()[["playerId", "player"]], on="playerId", how="left") \
                .merge(load_teams(), on="teamId", how="left")


def aggregate(shots, by, xg_col=MAIN_XG):
    """One row per value of `by` (a column name or a list of names).

    Non-penalty columns:
      shots, goals, xg       open play + free kicks
      goals_minus_xg         finishing above (+) or below (-) the model
      xg_per_shot            average chance quality
      sd                     expected noise in goals if the xG is right: sqrt(sum xG * (1 - xG))
      z                      goals_minus_xg / sd; |z| > 2 is unlikely to be chance alone
    Penalty columns: pens, pen_goals, pen_xg. Totals with penalties: goals_with_pens, xg_with_pens.
    """
    df = shots.assign(
        xg=shots[xg_col],
        is_pen=shots["shot_type"] == "penalty",
        var=shots[xg_col] * (1 - shots[xg_col]),
    )
    df["np_shot"] = ~df["is_pen"]
    df["np_goal"] = df["is_goal"] & df["np_shot"]
    df["np_xg"] = df["xg"].where(df["np_shot"], 0.0)
    df["np_var"] = df["var"].where(df["np_shot"], 0.0)
    df["pen_goal"] = df["is_goal"] & df["is_pen"]
    df["pen_xg"] = df["xg"].where(df["is_pen"], 0.0)
    df["header_shot"] = df["header"] & df["np_shot"]
    df["fk_shot"] = df["shot_type"] == "free_kick_shot"

    table = df.groupby(by).agg(
        matches=("matchId", "nunique"),
        shots=("np_shot", "sum"),
        goals=("np_goal", "sum"),
        xg=("np_xg", "sum"),
        var=("np_var", "sum"),
        headers=("header_shot", "sum"),
        free_kicks=("fk_shot", "sum"),
        pens=("is_pen", "sum"),
        pen_goals=("pen_goal", "sum"),
        pen_xg=("pen_xg", "sum"),
    )
    table["goals_minus_xg"] = table["goals"] - table["xg"]
    table["xg_per_shot"] = table["xg"] / table["shots"].replace(0, np.nan)
    table["sd"] = np.sqrt(table.pop("var"))
    table["z"] = table["goals_minus_xg"] / table["sd"].replace(0, np.nan)
    table["goals_with_pens"] = table["goals"] + table["pen_goals"]
    table["xg_with_pens"] = table["xg"] + table["pen_xg"]

    order = ["matches", "shots", "goals", "xg", "goals_minus_xg", "xg_per_shot", "sd", "z",
             "headers", "free_kicks", "pens", "pen_goals", "pen_xg", "goals_with_pens", "xg_with_pens"]
    return table[order].reset_index()


def main_team(shots):
    """Team each player took most of his shots for (a few players moved clubs mid-season).

    Ties (same number of shots for two clubs, e.g. Mangala) go to the first team name in
    alphabetical order, so the result is the same on every computer.
    """
    counts = shots.groupby(["playerId", "team"]).size().rename("n").reset_index()
    top = counts.sort_values(["n", "team"], ascending=[False, True]).drop_duplicates("playerId")
    teams = shots.groupby("playerId")["team"].nunique().rename("n_teams")
    return top.set_index("playerId")[["team"]].join(teams)


def player_table(shots, xg_col=MAIN_XG):
    """Player xG table, sorted by non-penalty xG."""
    table = aggregate(shots, ["playerId", "player"], xg_col=xg_col)
    table = table.join(main_team(shots), on="playerId")
    first = ["playerId", "player", "team", "n_teams"]
    table = table[first + [c for c in table.columns if c not in first]]
    return table.sort_values("xg", ascending=False).reset_index(drop=True)


def check_totals(shots, table, xg_col=MAIN_XG):
    """The player table must add up to the shot table: no shot lost or counted twice."""
    np_shots = shots[shots["shot_type"] != "penalty"]
    pens = shots[shots["shot_type"] == "penalty"]
    expected = {
        "shots": len(np_shots), "goals": int(np_shots["is_goal"].sum()), "xg": np_shots[xg_col].sum(),
        "pens": len(pens), "pen_goals": int(pens["is_goal"].sum()),
    }
    for col, value in expected.items():
        if not np.isclose(table[col].sum(), value):
            raise ValueError(f"player table {col} = {table[col].sum()}, shots say {value}")


if __name__ == "__main__":
    shots = load_shots()
    players = player_table(shots)
    check_totals(shots, players)
    # 6 decimals: the last digits of a float sum differ between computers, so an unrounded
    # file shows as "modified" in Git after every run even when nothing really changed.
    players.round(6).to_csv(OUT_PATH, index=False)

    cols = ["player", "team", "shots", "goals", "xg", "goals_minus_xg", "z", "pens", "pen_goals"]
    print("Top 10 by non-penalty xG:")
    print(players[cols].head(10).round(2).to_string(index=False))
    print(f"\nSaved {len(players)} players to {OUT_PATH}")
