"""Shared helpers for the Streamlit app: paths, cached data loaders, colours, chart style and the pitch.

All numbers come from the project pipeline (src/); nothing is recomputed differently here.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "src"
ASSETS = Path(__file__).resolve().parent / "assets"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aggregate import MAIN_XG  # noqa: E402
from features import (GOAL_WIDTH, GOAL_Y, PITCH_LENGTH, PITCH_WIDTH,  # noqa: E402
                      distance_to_goal, shot_angle)
from model import FEATURES_A, design_matrix, fit_logit  # noqa: E402

PROCESSED = BASE / "data" / "processed"
RAW = BASE / "data" / "raw"
SHOTS_FILE = PROCESSED / "shots_xg.csv"
TEAM_FILE = PROCESSED / "team_xg.csv"
CLUSTER_FILE = PROCESSED / "team_clusters.csv"
PLAYER_FILE = PROCESSED / "player_xg.csv"
FINISHING_FILE = PROCESSED / "player_finishing.csv"
EVENTS_FILE = RAW / "events_England.csv"

# How to create each file if it is missing (README, pipeline table)
HOW_TO_BUILD = {
    SHOTS_FILE: "python src/season_xg.py (pipeline steps 1-9 in the README)",
    TEAM_FILE: "python src/team_xg.py",
    CLUSTER_FILE: "python src/clusters.py",
    PLAYER_FILE: "python src/aggregate.py",
    FINISHING_FILE: "python src/finishing.py",
    EVENTS_FILE: "python src/convert_to_csv.py (see README, raw data)",
    RAW / "players.json": "restore data/raw/players.json (see README, raw data)",
    RAW / "teams.json": "restore data/raw/teams.json (see README, raw data)",
}

# ---------- Colours (same as the report figures, colour-blind checked) ----------

GOAL = "#e76f51"
NO_GOAL = "#9a9a9a"
BLUE = "#1f77b4"
INK = "#1d2433"
MUTED = "#6b7489"
GRID = "#edf0f5"
FOR_COLOR, AGAINST_COLOR = "#257de0", "#f47230"   # xG created / conceded (validated pair)
GROUP_ORDER = ["Dominant", "Open defence", "Deep block, outshot", "Deep block, aerial"]
GROUP_COLORS = dict(zip(GROUP_ORDER, ["#257de0", "#f47230", "#00b894", "#6a4ce2"]))
GROUP_SYMBOLS = dict(zip(GROUP_ORDER, ["circle", "square", "triangle-up", "diamond"]))
GROUP_BADGES = dict(zip(GROUP_ORDER, ["blue", "orange", "green", "violet"]))  # st.badge colours

SHOT_TYPES = {"shot": "Open play", "free_kick_shot": "Direct free kick", "penalty": "Penalty"}
PITCH_LINE = "#b8b8b8"
FONT = "Source Sans, Source Sans Pro, Helvetica Neue, Arial, sans-serif"  # Streamlit's own font first

# One plotly template for every chart (used with theme=None in show())
pio.templates["xg"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, size=13, color=INK),
    paper_bgcolor="white", plot_bgcolor="white",
    hoverlabel=dict(bgcolor="white", bordercolor="#d5dae3", font=dict(family=FONT, size=13, color=INK)),
    xaxis=dict(gridcolor=GRID, zerolinecolor="#c9ced8", linecolor="#c9ced8", automargin=True,
               title=dict(font=dict(size=13, color=MUTED))),
    yaxis=dict(gridcolor=GRID, zerolinecolor="#c9ced8", linecolor="#c9ced8", automargin=True,
               title=dict(font=dict(size=13, color=MUTED))),
    legend=dict(font=dict(size=12)),
    margin=dict(l=10, r=10, t=30, b=10),
))
pio.templates.default = "plotly_white+xg"


# ---------- Page parts ----------

def page_header(title, lead, source=None):
    """Same header on every page: title, one-line lead and where the numbers come from."""
    st.title(title)
    st.markdown(f"<p class='page-lead'>{lead}</p>", unsafe_allow_html=True)
    if source:
        st.badge(source, icon=":material/menu_book:", color="gray")


def show(fig, container=None):
    """Draw a plotly figure with the project template (not the Streamlit theme) and no toolbar."""
    (container or st).plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def download_csv(df, filename, label="Download CSV", container=None):
    (container or st).download_button(label, df.to_csv(index=False).encode("utf-8"), filename, "text/csv",
                                      icon=":material/download:")


# ---------- Data ----------

def require(*paths):
    """Stop the page with a clear message if a data file is missing."""
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        lines = "\n".join(f"- `{p.relative_to(BASE)}`: {HOW_TO_BUILD.get(p, 'see README')}" for p in missing)
        st.error(f"This page needs data that is not on this computer yet:\n\n{lines}", icon=":material/error:")
        st.stop()


@st.cache_data(show_spinner="Loading the shots...")
def load_shots():
    """Every shot of the season with out-of-fold xG, names, a readable minute and the pitch zone."""
    require(SHOTS_FILE, RAW / "players.json", RAW / "teams.json")
    from aggregate import load_shots as load_with_names
    shots = load_with_names()
    second_half = shots["matchPeriod"] == "2H"
    shots["minute"] = (shots["eventSec"] // 60 + 1 + np.where(second_half, 45, 0)).astype(int)
    shots["type"] = shots["shot_type"].map(SHOT_TYPES)
    shots["result"] = np.where(shots["is_goal"], "Goal", "No goal")
    shots["body"] = np.where(shots["header"], "Header", "Foot")
    shots["zone"] = zone(shots["x_m"], shots["y_m"])
    shots["xg"] = shots[MAIN_XG]
    return shots


ZONES = ["Six-yard box", "Rest of the box", "Outside the box"]


def zone(x_m, y_m):
    """Pitch zone of a shot from its position in metres (box sizes as in features.py)."""
    depth, side = PITCH_LENGTH - np.asarray(x_m), np.abs(np.asarray(y_m) - GOAL_Y)
    return np.select([(depth <= 5.5) & (side <= 9.16), (depth <= 16.5) & (side <= 20.16)], ZONES[:2], ZONES[2])


@st.cache_data(show_spinner="Loading the matches...")
def load_matches():
    """One row per team per match: opponent, score, points, xG for / against (team_xg.per_match_xg).

    `round` = position in the Wyscout match ids, 10 matches each; every team plays exactly once in each
    block of 10, so it is the order of the rounds.
    """
    require(EVENTS_FILE)
    from team_xg import load_events, match_table, per_match_xg
    matches = per_match_xg(load_shots(), match_table(load_events()))
    order = {mid: i // 10 + 1 for i, mid in enumerate(sorted(matches["matchId"].unique()))}
    matches["round"] = matches["matchId"].map(order)
    return matches


def conceded_shots(shots, matches, team):
    """The shots a team's opponents took against it."""
    opp = matches.loc[matches["team"] == team, ["matchId", "opponentId"]]
    return shots.merge(opp, left_on=["matchId", "teamId"], right_on=["matchId", "opponentId"])


@st.cache_data
def load_team_table():
    """One row per team: Day 7 results + Day 8 clusters, names and team types."""
    require(TEAM_FILE, CLUSTER_FILE)
    from cluster_report import load_table
    return load_table().reset_index()


FINISHING_COLS = ["p_value", "q_value", "finishing_per_100", "weight", "shrunk_goals_minus_xg"]


@st.cache_data
def load_players():
    """All players (Day 6 table); the luck-vs-skill columns are added where they exist
    (only players with >= 30 shots were tested, others get NaN)."""
    require(PLAYER_FILE)
    players = pd.read_csv(PLAYER_FILE)
    if not FINISHING_FILE.exists():
        return players, False
    finishing = pd.read_csv(FINISHING_FILE)[["playerId"] + FINISHING_COLS]
    players = players.merge(finishing, on="playerId", how="left")
    players["verdict"] = players.apply(verdict, axis=1)
    return players, True


VERDICT_COLORS = {"Clearly above xG": "green", "Clearly below xG": "red", "Tendency (could be luck)": "orange",
                  "Within luck": "gray", "Not tested (< 30 shots)": "gray"}


def verdict(row):
    """Same reading as notebook 09: simulation p-value with FDR control (q < 0.10), |z| > 2 as a flag."""
    if np.isnan(row["q_value"]):
        return "Not tested (< 30 shots)"
    if row["q_value"] < 0.10:
        return "Clearly above xG" if row["goals_minus_xg"] > 0 else "Clearly below xG"
    if abs(row["z"]) > 2:
        return "Tendency (could be luck)"
    return "Within luck"


@st.cache_resource(show_spinner="Fitting the xG model...")
def xg_model():
    """Main model (logit_A) fitted on all open-play shots of the season."""
    shots = load_shots()
    return fit_logit(shots[shots["shot_type"] == "shot"], FEATURES_A)


def predict(x_m, y_m, header=False, counter=False):
    """xG of open-play shots at pitch positions in metres (arrays allowed)."""
    x_m, y_m = np.broadcast_arrays(np.asarray(x_m, float), np.asarray(y_m, float))
    df = pd.DataFrame({
        "distance": distance_to_goal(x_m.ravel(), y_m.ravel()),
        "angle": shot_angle(x_m.ravel(), y_m.ravel()),
        "header": float(header),
        "counter_attack": float(counter),
    })
    xg = np.asarray(xg_model().predict(design_matrix(df, FEATURES_A)))
    return xg.reshape(x_m.shape)


# ---------- Chart helpers ----------

POSITIONS = ["top center", "bottom center", "middle right", "middle left"]


def text_positions(x, y, xfrac=0.09, yfrac=0.06, names=None, overrides=None, candidates=POSITIONS):
    """Spread point labels: a label moves below / right / left when a close point already uses that side.
    `overrides` = {name: position} for spots the rule cannot solve (fixed first, the others avoid them)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx, ry = (np.ptp(x) or 1) * xfrac, (np.ptp(y) or 1) * yfrac
    chosen = [None] * len(x)
    if overrides and names is not None:
        for i, name in enumerate(names):
            chosen[i] = overrides.get(name)
    for i in np.argsort(-y):
        if chosen[i] is not None:
            continue
        near = [j for j in range(len(x)) if j != i and abs(x[j] - x[i]) < rx and abs(y[j] - y[i]) < ry]
        for pos in candidates:
            if all(chosen[j] != pos for j in near):
                chosen[i] = pos
                break
        else:
            chosen[i] = POSITIONS[0]
    return chosen


def style_axes(fig, height):
    """Height and a light legend background; the rest comes from the "xg" template."""
    fig.update_layout(height=height, legend=dict(bgcolor="rgba(255,255,255,0.85)"))
    return fig


# ---------- Pitch ----------

def half_pitch(height=520, title=None):
    """Attacking half, goal at the top. x axis = width (0-68 m), y axis = length (52.5-105 m)."""
    fig = go.Figure()
    w, half = PITCH_WIDTH, PITCH_LENGTH / 2
    top = PITCH_LENGTH
    line = dict(color=PITCH_LINE, width=1.5)

    def rect(y0, y1, x0, x1):
        fig.add_shape(type="rect", x0=y0, x1=y1, y0=x0, y1=x1, line=line, layer="below")

    fig.add_shape(type="rect", x0=0, x1=w, y0=half, y1=top, line=line, fillcolor="#f7faf7", layer="below")
    rect(GOAL_Y - 20.16, GOAL_Y + 20.16, top - 16.5, top)   # penalty area
    rect(GOAL_Y - 9.16, GOAL_Y + 9.16, top - 5.5, top)      # six-yard box
    fig.add_shape(type="rect", x0=GOAL_Y - GOAL_WIDTH / 2, x1=GOAL_Y + GOAL_WIDTH / 2, y0=top, y1=top + 1.5,
                  line=dict(color="#6b6b6b", width=2), layer="below")  # goal
    # Penalty spot and the arc outside the box (radius 9.15 m around the spot)
    spot = top - 11
    fig.add_trace(go.Scatter(x=[GOAL_Y], y=[spot], mode="markers", marker=dict(size=4, color=PITCH_LINE),
                             hoverinfo="skip", showlegend=False))
    t = np.linspace(0, 2 * np.pi, 200)
    ax_, ay_ = GOAL_Y + 9.15 * np.cos(t), spot + 9.15 * np.sin(t)
    keep = ay_ < top - 16.5
    fig.add_trace(go.Scatter(x=ax_[keep], y=ay_[keep], mode="lines", line=line, hoverinfo="skip",
                             showlegend=False))
    # Centre circle (half of it)
    t = np.linspace(0, np.pi, 100)
    fig.add_trace(go.Scatter(x=GOAL_Y + 9.15 * np.cos(t), y=half + 9.15 * np.sin(t), mode="lines", line=line,
                             hoverinfo="skip", showlegend=False))

    fig.update_xaxes(range=[-1, w + 1], visible=False, fixedrange=True, showgrid=False, zeroline=False)
    fig.update_yaxes(range=[half - 1, top + 2.5], visible=False, fixedrange=True, showgrid=False, zeroline=False,
                     scaleanchor="x", scaleratio=1)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      title=dict(text=title, font=dict(size=15)) if title else None,
                      legend=dict(orientation="h", yanchor="bottom", y=0.0, xanchor="center", x=0.5,
                                  bgcolor="rgba(255,255,255,0.85)"))
    return fig


def shot_map(shots, height=520, title=None):
    """Shots on the half pitch: size = xG, orange = goal, grey ring = no goal."""
    fig = half_pitch(height, title)
    scale = 34 if len(shots) <= 200 else 22  # smaller circles when the map is crowded
    for result, color, filled in [("No goal", NO_GOAL, False), ("Goal", GOAL, True)]:
        part = shots[shots["result"] == result]
        if part.empty:
            continue
        fig.add_trace(go.Scatter(
            x=part["y_m"], y=part["x_m"], mode="markers", name=f"{result} ({len(part)})",
            marker=dict(size=5 + scale * np.sqrt(part["xg"]), color=color if filled else "rgba(0,0,0,0)",
                        line=dict(color=color if not filled else "white", width=1.5), opacity=0.9),
            customdata=np.stack([part["player"].fillna("Unknown"), part["team"], part["minute"],
                                 part["type"], part["body"], part["xg"], part["distance"]], axis=1),
            hovertemplate=("<b>%{customdata[0]}</b> (%{customdata[1]})<br>Minute %{customdata[2]} · "
                           "%{customdata[3]} · %{customdata[4]}<br>xG %{customdata[5]:.2f} · "
                           "%{customdata[6]:.1f} m from goal<extra>" + result + "</extra>"),
        ))
    return fig


def shot_summary(shots):
    """Five headline numbers for a set of shots (penalties included in the totals)."""
    cols = st.columns(5)
    goals, xg = int(shots["is_goal"].sum()), shots["xg"].sum()
    cols[0].metric("Shots", f"{len(shots):,}", border=True)
    cols[1].metric("Goals", goals, border=True)
    cols[2].metric("xG", f"{xg:.1f}", border=True, help="Sum of the goal probabilities of these shots.")
    cols[3].metric("Goals - xG", f"{goals - xg:+.1f}", border=True,
                   help="Above 0: more goals than the chances were worth (finishing, goalkeepers or luck).")
    cols[4].metric("xG per shot", f"{xg / len(shots):.3f}" if len(shots) else "-", border=True,
                   help="Average quality of a chance.")


def zone_table(shots):
    """Shots, goals and xG per pitch zone."""
    t = shots.groupby("zone").agg(shots=("xg", "size"), goals=("is_goal", "sum"), xg=("xg", "sum"))
    t = t.reindex(ZONES, fill_value=0).reset_index()
    t["share"] = 100 * t["shots"] / max(t["shots"].sum(), 1)
    return t[["zone", "shots", "share", "goals", "xg"]]


ZONE_COLUMNS = {
    "zone": "Zone",
    "shots": "Shots",
    "share": st.column_config.ProgressColumn("Share", format="%.0f%%", min_value=0, max_value=100,
                                             help="Share of the shots"),
    "goals": "Goals",
    "xg": st.column_config.NumberColumn("xG", format="%.1f"),
}
