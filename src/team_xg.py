# ==========================================
# Team xG: attack, defence and expected points (Day 7, code part)
# ==========================================
#
# Input : data/processed/shots_xg.csv   (from season_xg.py, via aggregate.load_shots)
#         data/raw/events_England.csv   (who played whom, and every goal incl. own goals)
# Output: data/processed/team_xg.csv    (one row per team; kept in Git for Hasan's Day 7 analysis)
#
# A team has two sides:
#   attack   the shots it takes                -> xG for          (xg)
#   defence  the shots its opponents take      -> xG against      (xga)
# The defence side reuses aggregate() from aggregate.py: we only add an `opponent`
# column to every shot and group by it, so both sides are computed the same way.
#
# Expected points (xPts): every match is replayed many times, each shot going in with
# probability = its xG; xPts = average points over those replays.
#
# Main totals are NON-PENALTY, as in the player tables; penalties and own goals have
# their own columns. Points and the full score use every goal (penalties and own goals too).
#
# Run from the project root:  python src/team_xg.py

from pathlib import Path

import numpy as np
import pandas as pd

from aggregate import MAIN_XG, aggregate, load_shots
from clean import RAW_PATH
from game_state import TAG_OWN_GOAL, find_goals, has_tag
from names import load_teams

BASE = Path(__file__).resolve().parent.parent
OUT_PATH = BASE / "data" / "processed" / "team_xg.csv"

RANDOM_STATE = 42
N_SIMS = 10000
N_SPLITS = 500
LONG_RANGE_M = 18          # shots from further than this are "long range" in the style columns

EVENT_COLS = ["matchId", "teamId", "eventName", "subEventName", "tags", "matchPeriod", "eventSec"]


def load_events(path=RAW_PATH):
    """Only the event columns needed to find goals and who played whom."""
    return pd.read_csv(path, usecols=EVENT_COLS)


def match_table(events):
    """One row per team per match (2 x 380 rows): opponent, final score and points.

    The opponent comes from the events, not from the shots: a team with no shot in a match
    still played it and still conceded the other team's shots.
    """
    teams = events.groupby("matchId")["teamId"].unique().explode().rename("teamId").reset_index()
    teams["teamId"] = teams["teamId"].astype(int)
    matches = teams.merge(teams.rename(columns={"teamId": "opponentId"}), on="matchId")
    matches = matches[matches["teamId"] != matches["opponentId"]].reset_index(drop=True)

    # All goals, own goals already given to the team that benefits (game_state.find_goals)
    goals = find_goals(events).groupby(["matchId", "teamId"]).size()
    # Own goals scored BY the opponent for this team: tagged on the opponent's event
    own = events[has_tag(events["tags"], TAG_OWN_GOAL)].groupby(["matchId", "teamId"]).size()

    key_team = pd.MultiIndex.from_frame(matches[["matchId", "teamId"]])
    key_opp = pd.MultiIndex.from_frame(matches[["matchId", "opponentId"]])
    matches["goals_for"] = goals.reindex(key_team, fill_value=0).to_numpy()
    matches["goals_against"] = goals.reindex(key_opp, fill_value=0).to_numpy()
    matches["own_goals_for"] = own.reindex(key_opp, fill_value=0).to_numpy()      # gifts received
    matches["own_goals_against"] = own.reindex(key_team, fill_value=0).to_numpy()  # gifts given
    matches["points"] = np.select([matches["goals_for"] > matches["goals_against"],
                                   matches["goals_for"] == matches["goals_against"]], [3, 1], 0)

    names = load_teams().set_index("teamId")["team"]
    matches["team"] = matches["teamId"].map(names)
    matches["opponent"] = matches["opponentId"].map(names)
    return matches


def add_opponent(shots, matches):
    """Add `opponentId` and `opponent` (the team that faced the shot) to every shot."""
    return shots.merge(matches[["matchId", "teamId", "opponentId", "opponent"]], on=["matchId", "teamId"],
                       how="left", validate="many_to_one")


def expected_points(shots, matches, xg_col=MAIN_XG, n_sims=N_SIMS, seed=RANDOM_STATE, chunk=500):
    """Add xpts, p_win, p_draw, p_loss to `matches` by replaying every match n_sims times.

    In each replay every shot (penalties and free kicks included) goes in with probability = its xG.
    Own goals are not shots, so they are not replayed: xPts is about the chances each team created.
    """
    row_of = pd.Series(np.arange(len(matches)), index=pd.MultiIndex.from_frame(matches[["matchId", "teamId"]]))
    shot_row = row_of.reindex(pd.MultiIndex.from_frame(shots[["matchId", "teamId"]])).to_numpy()
    opp_row = row_of.reindex(pd.MultiIndex.from_frame(matches[["matchId", "opponentId"]])).to_numpy()
    p = shots[xg_col].to_numpy()

    rng = np.random.default_rng(seed)
    wins, draws = np.zeros(len(matches)), np.zeros(len(matches))
    done = 0
    while done < n_sims:
        k = min(chunk, n_sims - done)
        scored = rng.random((k, len(p))) < p                                   # k replays x shots
        goals = np.zeros((k, len(matches)))
        np.add.at(goals, (slice(None), shot_row), scored)                       # goals per team-match
        wins += (goals > goals[:, opp_row]).sum(axis=0)
        draws += (goals == goals[:, opp_row]).sum(axis=0)
        done += k

    out = matches.copy()
    out["p_win"], out["p_draw"] = wins / n_sims, draws / n_sims
    out["p_loss"] = 1 - out["p_win"] - out["p_draw"]
    out["xpts"] = 3 * out["p_win"] + out["p_draw"]
    return out


def style_columns(shots, by):
    """Share of non-penalty xG from headers, counter attacks and long-range shots (grouped by `by`)."""
    df = shots[shots["shot_type"] != "penalty"]
    xg = df[MAIN_XG]
    parts = pd.DataFrame({
        by: df[by],
        "xg": xg,
        "header": xg.where(df["header"].astype(bool), 0.0),
        "counter": xg.where(df["counter_attack"].astype(bool), 0.0),
        "long": xg.where(df["distance"] > LONG_RANGE_M, 0.0),
        "long_shot": df["distance"] > LONG_RANGE_M,
    }).groupby(by).sum()
    n = df.groupby(by).size()
    return pd.DataFrame({
        "header_xg_share": parts["header"] / parts["xg"],
        "counter_xg_share": parts["counter"] / parts["xg"],
        "long_shot_share": parts["long_shot"] / n,
    })


def team_table(shots, matches, xg_col=MAIN_XG):
    """One row per team: results, attack (for), defence (against), expected points and style.

    `matches` must already have xpts (expected_points). Sign convention:
      goals_minus_xg     > 0  attack scored more than its chances were worth (finishing / luck)
      ga_minus_xga       < 0  defence conceded fewer than the chances it allowed (goalkeeping / luck)
      points_minus_xpts  > 0  more points than the chances deserved
    """
    attack = aggregate(shots, "team", xg_col=xg_col).set_index("team")
    defence = aggregate(shots, "opponent", xg_col=xg_col).set_index("opponent")
    defence.index.name = "team"

    results = matches.groupby("team").agg(
        matches=("matchId", "size"), points=("points", "sum"), xpts=("xpts", "sum"),
        goals_for=("goals_for", "sum"), goals_against=("goals_against", "sum"),
        own_goals_for=("own_goals_for", "sum"), own_goals_against=("own_goals_against", "sum"),
        wins=("points", lambda s: (s == 3).sum()), draws=("points", lambda s: (s == 1).sum()),
    )
    results["losses"] = results["matches"] - results["wins"] - results["draws"]
    results["points_minus_xpts"] = results["points"] - results["xpts"]

    t = results.copy()
    n = t["matches"]
    # Attack (non-penalty)
    t["shots"], t["np_goals"], t["xg"] = attack["shots"], attack["goals"], attack["xg"]
    t["goals_minus_xg"], t["z_attack"] = attack["goals_minus_xg"], attack["z"]
    t["xg_per_shot"] = attack["xg_per_shot"]
    # Defence (non-penalty)
    t["shots_against"], t["np_goals_against"], t["xga"] = defence["shots"], defence["goals"], defence["xg"]
    t["ga_minus_xga"], t["z_defence"] = defence["goals_minus_xg"], defence["z"]
    t["xga_per_shot"] = defence["xg_per_shot"]
    # Balance and per-match rates
    t["xgd"] = t["xg"] - t["xga"]
    for col in ["shots", "xg", "shots_against", "xga", "xgd"]:
        t[f"{col}_pm"] = t[col] / n
    # Penalties
    t["pens"], t["pen_goals"] = attack["pens"], attack["pen_goals"]
    t["pens_against"], t["pen_goals_against"] = defence["pens"], defence["pen_goals"]
    # Style (for and against)
    t = t.join(style_columns(shots, "team")).join(style_columns(shots, "opponent").add_suffix("_against"))

    t = t.reset_index().sort_values(["points", "goals_for"], ascending=False).reset_index(drop=True)
    t.insert(1, "rank", np.arange(1, len(t) + 1))
    t["xpts_rank"] = t["xpts"].rank(ascending=False, method="min").astype(int)
    return t


def check_totals(shots, matches, table):
    """Team totals must add up: every shot counted once for attack and once for defence."""
    np_shots = shots[shots["shot_type"] != "penalty"]
    checks = {
        "attack shots": (table["shots"].sum(), len(np_shots)),
        "defence shots": (table["shots_against"].sum(), len(np_shots)),
        "xg = xga (league)": (table["xg"].sum(), table["xga"].sum()),
        "goals for = against": (table["goals_for"].sum(), table["goals_against"].sum()),
        "points (3 per win, 2 per draw)": (table["points"].sum(), 3 * table["wins"].sum() + table["draws"].sum()),
        "matches": (len(matches), 2 * matches["matchId"].nunique()),
    }
    if shots["opponentId"].isna().any():
        raise ValueError("some shots have no opponent")
    for name, (a, b) in checks.items():
        if not np.isclose(a, b):
            raise ValueError(f"{name}: {a} vs {b}")


def split_half(matches, n_splits=N_SPLITS, seed=RANDOM_STATE):
    """Which numbers from half a season predict the OTHER half best?

    Each team's 38 matches are split at random into two halves of 19. Across the 20 teams we
    correlate a measure in half 1 with what we want to predict in half 2, n_splits times.
    `matches` needs per-match columns xg_for / xg_against (all shots) and xpts.
    Returns one row per split.
    """
    rng = np.random.default_rng(seed)
    m = matches.assign(gd=matches["goals_for"] - matches["goals_against"],
                       xgd=matches["xg_for"] - matches["xg_against"])
    rows = []
    for _ in range(n_splits):
        half = m.groupby("team")["matchId"].transform(lambda s: rng.permutation(len(s)) < len(s) // 2)
        a = m[half].groupby("team")[["goals_for", "xg_for", "goals_against", "xg_against",
                                     "gd", "xgd", "points", "xpts"]].mean()
        b = m[~half].groupby("team")[["goals_for", "goals_against", "gd", "points"]].mean()
        rows.append({
            "goals for -> goals for": a["goals_for"].corr(b["goals_for"]),
            "xG for -> goals for": a["xg_for"].corr(b["goals_for"]),
            "goals against -> goals against": a["goals_against"].corr(b["goals_against"]),
            "xG against -> goals against": a["xg_against"].corr(b["goals_against"]),
            "goal diff -> goal diff": a["gd"].corr(b["gd"]),
            "xG diff -> goal diff": a["xgd"].corr(b["gd"]),
            "points -> points": a["points"].corr(b["points"]),
            "xPts -> points": a["xpts"].corr(b["points"]),
        })
    return pd.DataFrame(rows)


def per_match_xg(shots, matches, xg_col=MAIN_XG):
    """Add xg_for / xg_against (all shots, penalties included) to every team-match row."""
    xg = shots.groupby(["matchId", "teamId"])[xg_col].sum()
    out = matches.copy()
    out["xg_for"] = xg.reindex(pd.MultiIndex.from_frame(out[["matchId", "teamId"]]), fill_value=0).to_numpy()
    out["xg_against"] = xg.reindex(pd.MultiIndex.from_frame(out[["matchId", "opponentId"]]), fill_value=0).to_numpy()
    return out


def build(xg_col=MAIN_XG, shots=None, events=None):
    """Everything in one call: (shots with opponent, per-match table, team table)."""
    shots = load_shots() if shots is None else shots
    events = load_events() if events is None else events
    matches = match_table(events)
    shots = add_opponent(shots, matches)
    matches = per_match_xg(shots, expected_points(shots, matches, xg_col), xg_col)
    table = team_table(shots, matches, xg_col)
    check_totals(shots, matches, table)
    return shots, matches, table


def add_model_b(table, table_b):
    """Model B (game state) versions of the main xG columns, next to model A's.

    For teams game state matters much more than for players: teams that are often ahead (City,
    Liverpool) get several xG more with model B, so part of their 'finishing' is game state.
    """
    cols = ["xg", "xga", "xgd", "goals_minus_xg", "ga_minus_xga", "xpts", "points_minus_xpts"]
    return table.merge(table_b[["team"] + cols].rename(columns={c: f"{c}_B" for c in cols}), on="team")


if __name__ == "__main__":
    base_shots, events = load_shots(), load_events()
    shots, matches, table = build(shots=base_shots, events=events)
    table_b = build("xg_logit_B", shots=base_shots, events=events)[2]
    table = add_model_b(table, table_b)
    table.round(6).to_csv(OUT_PATH, index=False)

    cols = ["rank", "team", "points", "xpts", "goals_for", "goals_against", "xg", "xga", "xgd",
            "goals_minus_xg", "ga_minus_xga"]
    print(table[cols].round(1).to_string(index=False))
    print(f"\nSaved {len(table)} teams to {OUT_PATH}")
