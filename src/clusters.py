"""K-Means clustering of team playing profiles.

Run with src/ on the path (like the other modules): notebooks add it with sys.path.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

from aggregate import MAIN_XG, load_shots
from team_xg import OUT_PATH as TEAM_FILE
from team_xg import add_opponent, load_events, match_table

BASE = Path(__file__).resolve().parent.parent
CLUSTER_PATH = BASE / "data" / "processed" / "team_clusters.csv"

# Process features only: how a team plays, not how many points it won
ATTACK = ["shots_pm", "xg_per_shot"]
DEFENCE = ["shots_against_pm", "xga_per_shot"]
STYLE = ["header_xg_share", "counter_xg_share", "long_shot_share"]
STYLE_AGAINST = [
    "header_xg_share_against",
    "counter_xg_share_against",
    "long_shot_share_against",
]
CANDIDATES = ATTACK + DEFENCE + STYLE + STYLE_AGAINST

# Kept: signal / noise >= 1.4 in notebook 11, one feature per idea
# shot_share merges shots_pm and shots_against_pm (r = -0.88)
# xga_per_shot already contains long_shot_share_against (r = -0.84)
FEATURES = ["shot_share", "xga_per_shot", "header_xg_share"]

MAIN_K = 3  # only k clearly above the shuffled null (p = 0.01)
ALT_K = 4  # open door: borderline (p = 0.075)
RANDOM_STATE = 42
N_BOOT = 500
# Share of bootstrap replays with its own cluster mates (our convention)
CORE, MEMBER = 0.8, 0.6
N_INIT = 50  # many starts: K-Means can stop in a poor local optimum


def load_teams(path=TEAM_FILE):
    teams = pd.read_csv(path).set_index("team")
    teams["shot_share"] = teams["shots"] / (teams["shots"] + teams["shots_against"])
    return teams


def scale(teams, features):
    # z-score so every feature has the same weight in the distance
    missing = set(features) - set(teams.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    if teams[features].isna().any().any():
        raise ValueError("Features contain missing values")
    scaler = StandardScaler()
    X = scaler.fit_transform(teams[features])
    return pd.DataFrame(X, index=teams.index, columns=features), scaler


def high_correlations(teams, features, limit=0.8):
    # Pairs this correlated count the same idea twice in the distance
    corr = teams[features].corr()
    pairs = []
    for i, a in enumerate(features):
        for b in features[i + 1:]:
            if abs(corr.loc[a, b]) >= limit:
                pairs.append((a, b, round(corr.loc[a, b], 2)))
    return pairs


def fit_kmeans(X, k, seed=RANDOM_STATE):
    return KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit(X)


def choose_k(X, ks=range(2, 8)):
    # Inertia always falls with k; silhouette rewards tight, separated groups
    rows = []
    for k in ks:
        km = fit_kmeans(X, k)
        sizes = pd.Series(km.labels_).value_counts()
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X, km.labels_),
            "smallest": sizes.min(),
        })
    return pd.DataFrame(rows).set_index("k")


def silhouette_null(X, ks=range(2, 8), n_draws=200, seed=0):
    # Shuffle each feature on its own: same values, no real groups.
    # Share of shuffles that score at least as well = p-value
    rng = np.random.default_rng(seed)
    real = choose_k(X, ks)["silhouette"]
    null = {k: [] for k in ks}
    for _ in range(n_draws):
        Xn = X.apply(lambda col: rng.permutation(col.values))
        for k in ks:
            null[k].append(silhouette_score(Xn, fit_kmeans(Xn, k).labels_))
    rows = []
    for k in ks:
        draws = np.array(null[k])
        rows.append({
            "k": k,
            "silhouette": real[k],
            "null_mean": draws.mean(),
            "null_95": np.percentile(draws, 95),
            "p": (draws >= real[k]).mean(),
        })
    return pd.DataFrame(rows).set_index("k")


def cluster(teams, k=MAIN_K, features=FEATURES):
    # Returns per-team assignments and centroids in z and original units
    X, scaler = scale(teams, features)
    km = fit_kmeans(X, k)

    # Number clusters by centroid shot_share (1 = highest), so labels are stable
    order = np.argsort(-km.cluster_centers_[:, 0])
    relabel = {old: new + 1 for new, old in enumerate(order)}
    labels = pd.Series(km.labels_, index=X.index).map(relabel)

    centres_z = pd.DataFrame(km.cluster_centers_, columns=features)
    centres_z.index = centres_z.index.map(relabel)
    centres_z = centres_z.sort_index()
    centres = pd.DataFrame(
        scaler.inverse_transform(centres_z), index=centres_z.index, columns=features
    )
    centres["teams"] = labels.value_counts().sort_index()

    own_centre = centres_z.loc[labels].to_numpy()
    assign = teams[features].copy()
    assign["cluster"] = labels
    assign["silhouette"] = silhouette_samples(X, labels)
    assign["dist_to_centre"] = np.linalg.norm(X.to_numpy() - own_centre, axis=1)
    return assign.sort_values(["cluster", "dist_to_centre"]), centres, centres_z


# ---------- Robustness ----------

def seed_stability(X, k=MAIN_K, n_seeds=100):
    # Same data, other seeds: ARI to the seed-42 partition (1 = identical)
    base = fit_kmeans(X, k).labels_
    multi = [adjusted_rand_score(base, fit_kmeans(X, k, seed=s).labels_) for s in range(n_seeds)]
    single = [
        adjusted_rand_score(base, KMeans(n_clusters=k, n_init=1, random_state=s).fit(X).labels_)
        for s in range(n_seeds)
    ]
    return pd.DataFrame({"n_init_50": multi, "n_init_1": single})


def match_sums(shots=None, matches=None):
    # One row per team per match: the sums behind the 3 features (non-penalty shots)
    shots = load_shots() if shots is None else shots
    matches = match_table(load_events()) if matches is None else matches
    np_shots = add_opponent(shots[shots["shot_type"] != "penalty"], matches)
    np_shots["header_xg"] = np_shots[MAIN_XG].where(np_shots["header"].astype(bool), 0.0)

    attack = np_shots.groupby(["matchId", "teamId"]).agg(
        shots=("id", "size"), xg=(MAIN_XG, "sum"), header_xg=("header_xg", "sum"))
    defence = np_shots.groupby(["matchId", "opponentId"]).agg(
        shots_against=("id", "size"), xga=(MAIN_XG, "sum"))

    # Reindex on the match table: a match with no shots still counts as 0
    key = pd.MultiIndex.from_frame(matches[["matchId", "teamId"]])
    out = matches[["matchId", "team"]].copy()
    out[list(attack.columns)] = attack.reindex(key, fill_value=0).to_numpy()
    out[list(defence.columns)] = defence.reindex(key, fill_value=0).to_numpy()
    return out


SUM_COLS = ["shots", "xg", "header_xg", "shots_against", "xga"]


def features_from_sums(totals):
    # totals: per-team sums of SUM_COLS
    return pd.DataFrame({
        "shot_share": totals["shots"] / (totals["shots"] + totals["shots_against"]),
        "xga_per_shot": totals["xga"] / totals["shots_against"],
        "header_xg_share": totals["header_xg"] / totals["xg"],
    })


def bootstrap_clusters(sums, k=MAIN_K, n_boot=N_BOOT, seed=RANDOM_STATE):
    """Replay the season: each team draws its matches with replacement,
    features and clusters are rebuilt. Returns ARI per draw and a
    co-assignment matrix (share of draws two teams share a cluster)."""
    rng = np.random.default_rng(seed)
    per_team = {t: g[SUM_COLS].to_numpy(dtype=float) for t, g in sums.groupby("team")}
    names = list(per_team)
    base_features = features_from_sums(sums.groupby("team")[SUM_COLS].sum()).loc[names]
    base = cluster(base_features, k)[0]["cluster"].loc[names].to_numpy()

    together = np.zeros((len(names), len(names)))
    ari = []
    for _ in range(n_boot):
        totals = np.array([m[rng.integers(0, len(m), len(m))].sum(axis=0) for m in per_team.values()])
        feats = features_from_sums(pd.DataFrame(totals, index=names, columns=SUM_COLS))
        X, _ = scale(feats, FEATURES)
        labels = fit_kmeans(X, k).labels_
        ari.append(adjusted_rand_score(base, labels))
        together += labels[:, None] == labels[None, :]

    together = pd.DataFrame(together / n_boot, index=names, columns=names)
    return np.array(ari), together, pd.Series(base, index=names)


def team_stability(together, base):
    # Per team: how often it stays with its own cluster mates vs joins the others
    rows = {}
    for team, c in base.items():
        mates = base.index[(base == c) & (base.index != team)]
        others = base.index[base != c]
        rows[team] = {
            "cluster": c,
            "with_mates": together.loc[team, mates].mean() if len(mates) else np.nan,
            "with_others": together.loc[team, others].mean(),
        }
    return pd.DataFrame(rows).T.sort_values(["cluster", "with_mates"], ascending=[True, False])


def stability_label(with_mates):
    if with_mates >= CORE:
        return "core"
    if with_mates >= MEMBER:
        return "member"
    return "borderline"


def build(teams=None, sums=None):
    # One row per team: k=3 cluster, k=4 open door, quality and stability
    teams = load_teams() if teams is None else teams
    sums = match_sums() if sums is None else sums
    assign = cluster(teams, MAIN_K)[0]
    assign["cluster_k4"] = cluster(teams, ALT_K)[0]["cluster"]
    _, together, base = bootstrap_clusters(sums, MAIN_K)
    stab = team_stability(together, base)
    if not (stab["cluster"].astype(int) == assign["cluster"].loc[stab.index]).all():
        raise ValueError("Bootstrap base clusters differ from the main clusters")
    assign[["with_mates", "with_others"]] = stab[["with_mates", "with_others"]].astype(float)
    assign["stability"] = assign["with_mates"].map(stability_label)
    return assign.reset_index()


if __name__ == "__main__":
    table = build()
    table.round(6).to_csv(CLUSTER_PATH, index=False)
    print(table.round(3).to_string(index=False))
    print(table["stability"].value_counts().to_dict())
    print(f"Saved {len(table)} teams to {CLUSTER_PATH}")
