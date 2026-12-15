"""Football interpretation of the K-Means team clusters (Day 8, Alican).

Reads Hasan's `team_clusters.csv` and Alican's `team_xg.csv`; clustering code in
`clusters.py` is reused unchanged. Run with src/ on the path (like the other modules).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from clean import RAW_PATH
from clusters import CLUSTER_PATH, FEATURES, MAIN_K, cluster, load_teams, scale
from names import load_teams as load_team_names
from team_xg import OUT_PATH as TEAM_FILE

BASE = Path(__file__).resolve().parent.parent
PROFILES_PATH = BASE / "reports" / "team_profiles.md"

# Names for the report (Alican's reading, notebook 13)
CLUSTER_NAMES = {
    1: "Dominant",
    2: "Open defence",
    3: "Deep block",
}
# Inside cluster 3: the most stable trio of the league (95% together in the bootstrap)
AERIAL_BLOCK = ["Burnley", "West Bromwich Albion", "Everton"]
SUBGROUP_NAMES = {True: "Deep block, aerial", False: "Deep block, outshot"}

# Columns NOT used by K-Means: they show what else the clusters share
DESCRIBE = [
    "shots_pm", "shots_against_pm", "xg_per_shot", "xga_per_shot", "xg_pm", "xga_pm",
    "header_xg_share", "counter_xg_share", "long_shot_share",
    "header_xg_share_against", "counter_xg_share_against", "long_shot_share_against",
]
RESULTS = ["points", "xpts", "points_minus_xpts", "goals_minus_xg", "ga_minus_xga"]


def load_team_types(path=PROFILES_PATH):
    # Hasan's team types: lines "- **Type:** text *(Team A, Team B)*"
    types = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"- \*\*(.+?):\*\*.*\*\((.+)\)\*\s*$", line)
        if m:
            for team in m.group(2).split(", "):
                types[team.strip()] = m.group(1)
    return pd.Series(types, name="team_type")


def load_table():
    # One row per team: results, process columns, clusters, names and team type
    teams = pd.read_csv(TEAM_FILE).set_index("team")
    clusters = pd.read_csv(CLUSTER_PATH).set_index("team")
    table = teams.join(clusters[["shot_share", "cluster", "cluster_k4", "silhouette",
                                 "with_mates", "stability"]], how="inner")
    if len(table) != 20:
        raise ValueError(f"Expected 20 teams, got {len(table)}")
    table["cluster_name"] = table["cluster"].map(CLUSTER_NAMES)
    # Cluster 3 split in two (the k = 4 idea, only where it is stable)
    in_block = pd.Series(table.index.isin(AERIAL_BLOCK), index=table.index)
    table["subgroup"] = np.where(table["cluster"] == 3, in_block.map(SUBGROUP_NAMES),
                                 table["cluster_name"])
    table = table.join(load_team_types())
    if table["team_type"].isna().any():
        raise ValueError("Some teams have no type in team_profiles.md")
    return table


def profile(table, by="cluster", cols=DESCRIBE):
    # Group means and the same in league standard deviations (z)
    means = table.groupby(by)[cols].mean()
    z = (means - table[cols].mean()) / table[cols].std()
    return means, z


def group_test(table, col, by="cluster"):
    # Kruskal-Wallis over all groups, Mann-Whitney between clusters 2 and 3
    groups = [g[col].to_numpy() for _, g in table.groupby(by)]
    c2 = table.loc[table[by] == 2, col]
    c3 = table.loc[table[by] == 3, col]
    return {
        "col": col,
        "kruskal_p": stats.kruskal(*groups).pvalue,
        "c2_vs_c3_p": stats.mannwhitneyu(c2, c3).pvalue,
    }


def residual_after(table, y="points", x="shot_share"):
    # Part of y that the shot share does not explain (straight-line fit)
    b = np.polyfit(table[x], table[y], 1)
    return table[y] - np.polyval(b, table[x])


def centre_distances(teams=None, k=MAIN_K):
    # z-scored features and Euclidean distance of every team to every centre
    teams = load_teams() if teams is None else teams
    assign, _, centres_z = cluster(teams, k)
    X, _ = scale(teams, FEATURES)
    dist = pd.DataFrame(
        {f"to_{c}": np.linalg.norm(X.to_numpy() - centres_z.loc[c].to_numpy(), axis=1)
         for c in centres_z.index}, index=X.index)
    out = X.add_suffix("_z").join(dist)
    out["cluster"] = assign["cluster"]
    own = np.array([out.loc[t, f"to_{c}"] for t, c in out["cluster"].items()])
    others = out[[f"to_{c}" for c in centres_z.index]].copy()
    for t, c in out["cluster"].items():
        others.loc[t, f"to_{c}"] = np.inf
    out["nearest_other"] = others.idxmin(axis=1).str.replace("to_", "").astype(int)
    # 1 = on the own centre, 0 = exactly halfway to the nearest other centre
    out["margin"] = 1 - own / others.min(axis=1)
    return out, centres_z


def defence_height(path=RAW_PATH):
    """Mean pitch position of each team's ground defending duels (tackles and challenges).

    Wyscout x runs from 0 (own goal) to 100 (opponent goal) for the team that acts, so a higher
    value = the team defends further up the pitch. Not a K-Means feature: an independent check.
    """
    ev = pd.read_csv(path, usecols=["subEventName", "teamId", "start_x"])
    duels = ev[ev["subEventName"] == "Ground defending duel"]
    names = load_team_names()
    out = duels.groupby("teamId")["start_x"].agg(defence_x="mean", duels="size").reset_index()
    out = out.merge(names[["teamId", "team"]], on="teamId")
    return out.set_index("team")[["defence_x", "duels"]]


def share_together(together, a, b):
    # Mean share of bootstrap replays two teams from a and b share a cluster
    pairs = [together.loc[x, y] for x in a for y in b if x != y]
    return float(np.mean(pairs))


def with_each_cluster(together, base, team):
    # How often a team sits with the other teams of each k=3 cluster
    return {c: share_together(together, [team], [t for t in base.index if base[t] == c and t != team])
            for c in sorted(base.unique())}


if __name__ == "__main__":
    table = load_table()
    cols = ["points", "xpts", "points_minus_xpts", "shot_share", "xga_per_shot", "header_xg_share"]
    print(table.groupby("subgroup", sort=False)[cols].mean().round(3).to_string())
    print(table.sort_values(["cluster", "points"], ascending=[True, False])
          [["cluster_name", "subgroup", "team_type", "points", "stability"]].to_string())
