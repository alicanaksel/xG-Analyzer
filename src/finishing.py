# ==========================================
# Finishing analysis: luck or skill? (Day 6, analysis part)
# ==========================================
#
# Input : data/processed/shots_xg.csv            (from season_xg.py, via aggregate.load_shots)
# Output: data/processed/player_finishing.csv    (one row per player with >= MIN_SHOTS non-penalty shots)
#
# player_xg.csv says HOW FAR each player is from his xG (goals - xG, z).
# This module asks the next question: how much of that gap is real finishing
# skill, and how much is luck?
#
#   1. chance_test      If every player finished exactly like the model, how many |z| > 2 players
#                       would we see by chance? (simulation, not a formula)
#   2. split_half       Is finishing a stable trait? Split each player's matches in two random halves
#                       and correlate the halves. Same for xG per shot, for comparison.
#   3. shrink_finishing How much of the observed goals - xG should we believe? Each player's number is
#                       pulled towards the group average, more strongly when his sample is noisy.
#   4. zone_table       Where did a player's extra (or missing) goals come from?
#
# All totals are NON-PENALTY, as in aggregate.py.
#
# Run from the project root:  python src/finishing.py

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from aggregate import MAIN_XG, MIN_SHOTS, load_shots, player_table

BASE = Path(__file__).resolve().parent.parent
OUT_PATH = BASE / "data" / "processed" / "player_finishing.csv"

RANDOM_STATE = 42
N_SIMS = 20000      # enough to measure p-values down to ~0.001 (Salah)
N_SPLITS = 200

# Shot zones for zone_table: headers apart, foot shots by distance to goal (m)
ZONE_EDGES = [0, 11, 18, np.inf]          # 11 m = penalty spot, 18 m ~ edge of the box
ZONE_LABELS = ["foot <11 m", "foot 11-18 m", "foot >18 m"]


def non_penalty(shots):
    """Open-play shots and direct free kicks (penalties removed)."""
    return shots[shots["shot_type"] != "penalty"]


def simulate_goals(shots, player_ids, xg_col=MAIN_XG, n_sims=N_SIMS, seed=RANDOM_STATE):
    """Simulated non-penalty goals per player if every shot went in with probability = its xG.

    Returns an array of shape (n_sims, len(player_ids)), columns in the order of `player_ids`.
    This is the "pure luck" world: same shots, same xG, no finishing skill at all.
    """
    np_shots = non_penalty(shots)
    np_shots = np_shots[np_shots["playerId"].isin(player_ids)]
    codes = pd.Index(player_ids).get_indexer(np_shots["playerId"])
    p = np_shots[xg_col].to_numpy()

    rng = np.random.default_rng(seed)
    sims = np.empty((n_sims, len(player_ids)))
    for s in range(n_sims):
        goals = rng.random(len(p)) < p
        sims[s] = np.bincount(codes, weights=goals, minlength=len(player_ids))
    return sims


def chance_test(shots, players, xg_col=MAIN_XG, n_sims=N_SIMS, seed=RANDOM_STATE):
    """Compare the real players with the "pure luck" world.

    `players` is a player table (from aggregate.player_table) already filtered to the players of interest.
    Returns (table, summary):
      table   one row per player with p_value (two-sided, from the simulation) and q_value
              (Benjamini-Hochberg: corrected for testing many players at once)
      summary observed vs simulated number of |z| > 2 players and spread (sd) of z
    """
    ids = players["playerId"].to_numpy()
    sims = simulate_goals(shots, ids, xg_col, n_sims, seed)
    xg, sd = players["xg"].to_numpy(), players["sd"].to_numpy()
    z_sim = (sims - xg) / sd

    # Two-sided p-value: how often is luck alone at least this far from xG, in either direction?
    gap = np.abs(players["goals"].to_numpy() - xg)
    p_value = (np.abs(sims - xg) >= gap - 1e-9).mean(axis=0)

    table = players.assign(p_value=p_value, q_value=benjamini_hochberg(p_value))

    count_sim = (np.abs(z_sim) > 2).sum(axis=1)
    sd_sim = z_sim.std(axis=1, ddof=1)
    observed_count = int((players["z"].abs() > 2).sum())
    observed_sd = players["z"].std()
    summary = {
        "players": len(players),
        "observed_abs_z_over_2": observed_count,
        "chance_abs_z_over_2_mean": count_sim.mean(),
        "chance_abs_z_over_2_95": tuple(np.percentile(count_sim, [2.5, 97.5])),
        "p_count": (count_sim >= observed_count).mean(),
        "observed_sd_z": observed_sd,
        "chance_sd_z_mean": sd_sim.mean(),
        "p_sd": (sd_sim >= observed_sd).mean(),
    }
    return table, summary, {"count": count_sim, "sd": sd_sim}


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg q-values. q < 0.10 means: among players flagged at this level,
    at most about 10% are expected to be false alarms (pure luck)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]      # make q-values monotone
    q = np.empty_like(p)
    q[order] = np.clip(ranked, 0, 1)
    return q


def split_half(shots, player_ids, xg_col=MAIN_XG, n_splits=N_SPLITS, seed=RANDOM_STATE):
    """Year-to-year stability test inside one season.

    The 380 matches are split into two random halves, many times. For each split we compute, per player,
      finishing   = (goals - xG) per shot
      chance_qual = xG per shot
    in both halves and correlate half 1 with half 2 across players. A real, stable skill gives a high
    correlation; pure luck gives about 0. Returns one row per split.
    """
    np_shots = non_penalty(shots)
    np_shots = np_shots[np_shots["playerId"].isin(player_ids)]
    matches = np_shots["matchId"].unique()
    rng = np.random.default_rng(seed)

    def per_player(part):
        g = part.groupby("playerId")
        n = g.size()
        return pd.DataFrame({"finishing": (g["is_goal"].sum() - g[xg_col].sum()) / n,
                             "chance_qual": g[xg_col].mean(), "shots": n})

    rows = []
    for _ in range(n_splits):
        half = rng.choice(matches, size=len(matches) // 2, replace=False)
        in_half = np_shots["matchId"].isin(half)
        both = per_player(np_shots[in_half]).join(per_player(np_shots[~in_half]), how="inner",
                                                    lsuffix="_1", rsuffix="_2")
        rows.append({"finishing": both["finishing_1"].corr(both["finishing_2"]),
                     "chance_qual": both["chance_qual_1"].corr(both["chance_qual_2"]),
                     "players": len(both)})
    return pd.DataFrame(rows)


def spearman_brown(r):
    """Reliability of a full season from the correlation between two half seasons."""
    return 2 * r / (1 + r)


def shrink_finishing(players):
    """Estimate each player's TRUE finishing by pulling the observed value towards the group average.

    Per player: f = (goals - xG) / shots, with noise variance v = sd^2 / shots^2 (known from the xG).
    tau^2 = variance of TRUE finishing between players (Paule-Mandel estimator, as in meta-analysis):
    the amount of spread left after removing the noise we expect from luck.
    weight = tau^2 / (tau^2 + v): how much of a player's own number we keep (0 = all luck, 1 = all skill).
    shrunk_goals_minus_xg = (mu + weight * (f - mu)) * shots

    Returns (table, summary). Summary has mu and tau per 100 shots and I2 = share of the observed
    spread that is real differences between players.
    """
    f = (players["goals_minus_xg"] / players["shots"]).to_numpy()
    v = (players["sd"] / players["shots"]).to_numpy() ** 2
    k = len(f)

    def excess(tau2):
        w = 1 / (v + tau2)
        m = np.average(f, weights=w)
        return np.sum(w * (f - m) ** 2) - (k - 1)

    tau2 = brentq(excess, 0, 1) if excess(0) > 0 else 0.0
    mu = np.average(f, weights=1 / (v + tau2))
    weight = tau2 / (tau2 + v)

    q = np.sum((f - np.average(f, weights=1 / v)) ** 2 / v)       # Cochran's Q
    table = players.assign(
        finishing_per_100=100 * f,
        weight=weight,
        shrunk_goals_minus_xg=(mu + weight * (f - mu)) * players["shots"],
    )
    summary = {"mu_per_100_shots": 100 * mu, "tau_per_100_shots": 100 * np.sqrt(tau2),
               "I2": max(0.0, (q - (k - 1)) / q)}
    return table, summary


def zone_table(shots, player, xg_col=MAIN_XG):
    """Goals vs xG of one player (by name) per shot zone: headers, then foot shots by distance."""
    np_shots = non_penalty(shots)
    df = np_shots[np_shots["player"] == player]
    zone = pd.cut(df["distance"], ZONE_EDGES, labels=ZONE_LABELS, right=False).astype(str)
    zone = zone.where(~df["header"].astype(bool), "header")
    table = df.groupby(zone).agg(shots=("id", "size"), goals=("is_goal", "sum"), xg=(xg_col, "sum"))
    table = table.reindex(ZONE_LABELS + ["header"], fill_value=0)
    table["goals_minus_xg"] = table["goals"] - table["xg"]
    table.index.name = "zone"
    return table


def finishing_table(shots, xg_col=MAIN_XG, min_shots=MIN_SHOTS):
    """All of the above in one table: one row per player with >= min_shots non-penalty shots."""
    players = player_table(shots, xg_col=xg_col)
    players = players[players["shots"] >= min_shots].reset_index(drop=True)
    tested, chance = chance_test(shots, players, xg_col)[:2]
    shrunk, shrink = shrink_finishing(tested)
    return shrunk.sort_values("shrunk_goals_minus_xg", ascending=False).reset_index(drop=True), chance, shrink


if __name__ == "__main__":
    shots = load_shots()
    table, chance, shrink = finishing_table(shots)
    table.round(6).to_csv(OUT_PATH, index=False)

    print(f"{chance['players']} players with >= {MIN_SHOTS} non-penalty shots")
    print(f"|z| > 2: observed {chance['observed_abs_z_over_2']}, by chance {chance['chance_abs_z_over_2_mean']:.1f} "
          f"(p = {chance['p_count']:.3f})")
    print(f"sd of z: observed {chance['observed_sd_z']:.2f}, by chance {chance['chance_sd_z_mean']:.2f} "
          f"(p = {chance['p_sd']:.3f})")
    print(f"True finishing spread: {shrink['tau_per_100_shots']:.1f} goals per 100 shots, "
          f"I2 = {shrink['I2']:.2f}")

    cols = ["player", "team", "shots", "goals", "xg", "goals_minus_xg", "z", "q_value", "weight",
            "shrunk_goals_minus_xg"]
    print("\nBest and worst estimated finishers (shrunk):")
    print(pd.concat([table.head(5), table.tail(5)])[cols].round(2).to_string(index=False))
    print(f"\nSaved {len(table)} players to {OUT_PATH}")
