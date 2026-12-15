import numpy as np
import plotly.graph_objects as go
import streamlit as st

from common import (AGAINST_COLOR, FOR_COLOR, SHOT_TYPES, ZONE_COLUMNS, conceded_shots, download_csv,
                    load_matches, load_shots, page_header, shot_map, shot_summary, show, style_axes,
                    zone_table)

page_header("Shot map",
            "Every shot of the season. Circle size = xG, orange = goal. Hover a shot for the details.",
            "Out-of-fold season xG")

shots = load_shots()
matches = load_matches()

ALL_TYPES, ALL_BODY, ALL_STATES = list(SHOT_TYPES.values()), ["Foot", "Header"], ["winning", "drawing", "losing"]
LAST = int(shots["minute"].max())
DEFAULTS = {"sm_types": ALL_TYPES, "sm_body": ALL_BODY, "sm_states": ALL_STATES, "sm_minutes": (1, LAST)}


def reset_filters():
    for key in ["sm_team", "sm_side", "sm_player"]:
        st.session_state.pop(key, None)
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

# ---------- Filter bar ----------
with st.container(border=True):
    c1, c2, c3, c4 = st.columns([1.4, 1, 1.4, 1], vertical_alignment="bottom")
    team = c1.selectbox("Team", ["All teams"] + sorted(shots["team"].dropna().unique()), key="sm_team")
    side = c2.segmented_control("Shots", ["Taken", "Conceded"], default="Taken", key="sm_side",
                                disabled=team == "All teams",
                                help="Conceded = the shots the team's opponents took against it.")
    side = "Taken" if team == "All teams" or side is None else side
    pool = shots if team == "All teams" else shots[shots["team"] == team]
    player = c3.selectbox("Player", ["All players"] + sorted(pool["player"].dropna().unique()), key="sm_player",
                          disabled=side == "Conceded")
    if side == "Conceded":
        player = "All players"

    types, body = st.session_state["sm_types"], st.session_state["sm_body"]
    states, minutes = st.session_state["sm_states"], st.session_state["sm_minutes"]
    n_extra = sum([len(types) < 3, len(body) < 2, len(states) < 3, tuple(minutes) != (1, LAST)])
    with c4.popover(f"More filters ({n_extra})" if n_extra else "More filters", icon=":material/tune:",
                    width="stretch"):
        types = st.multiselect("Shot type", ALL_TYPES, key="sm_types")
        body = st.multiselect("Body part", ALL_BODY, key="sm_body")
        states = st.multiselect("Game state of the shooting team", ALL_STATES, key="sm_states")
        minutes = st.slider("Minute", 1, LAST, key="sm_minutes",
                            help="Stoppage time counts on from the end of the half (90+3 = 93).")
        st.button("Reset all filters", icon=":material/restart_alt:", on_click=reset_filters, width="stretch")

# ---------- Filtering ----------
view = shots
if team != "All teams":
    view = view[view["team"] == team] if side == "Taken" else conceded_shots(view, matches, team)
if player != "All players":
    view = view[view["player"] == player]
view = view[view["type"].isin(types) & view["body"].isin(body) & view["game_state"].isin(states)
            & view["minute"].between(*minutes)]

if view.empty:
    st.info("No shots match these filters.", icon=":material/filter_alt_off:")
    st.button("Reset all filters", icon=":material/restart_alt:", on_click=reset_filters, key="reset_empty")
    st.stop()

if player != "All players":
    label = player
elif team == "All teams":
    label = "All teams"
else:
    label = f"{team}, shots {side.lower()}"
st.subheader(label)
shot_summary(view)

tab_map, tab_list, tab_time = st.tabs([":material/map: Map", ":material/table_rows: Shot list",
                                       ":material/schedule: Timing"])

with tab_map:
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        show(shot_map(view, height=520))
    with right:
        st.markdown("**Where the shots come from**")
        st.dataframe(zone_table(view), hide_index=True, width="stretch", column_config=ZONE_COLUMNS)
        st.markdown("**Biggest chances**")
        top = view.sort_values("xg", ascending=False).head(8)
        st.dataframe(
            top[["player", "team", "xg", "is_goal"]],
            hide_index=True, width="stretch",
            column_config={
                "player": "Player", "team": "Team",
                "xg": st.column_config.ProgressColumn("xG", format="%.2f", min_value=0, max_value=1, width="small"),
                "is_goal": st.column_config.CheckboxColumn("Goal", width="small"),
            },
        )
        st.caption("Goals and xG include penalties here. The player and team tables use non-penalty numbers.")

with tab_list:
    table = view.sort_values(["matchId", "minute"])[
        ["player", "team", "minute", "type", "body", "zone", "game_state", "distance", "xg", "result"]]
    st.dataframe(
        table, hide_index=True, width="stretch", height=560,
        column_config={
            "player": "Player", "team": "Team", "minute": "Min", "type": "Type", "body": "Body",
            "zone": "Zone", "game_state": "Game state",
            "distance": st.column_config.NumberColumn("Distance (m)", format="%.1f"),
            "xg": st.column_config.ProgressColumn("xG", format="%.2f", min_value=0, max_value=1),
            "result": "Result",
        },
    )
    download_csv(table, "shots.csv", f"Download these {len(table):,} shots (CSV)")

with tab_time:
    first = view["matchPeriod"] == "1H"
    m = view["minute"]
    BINS = ["1-15", "16-30", "31-45+", "46-60", "61-75", "76-90+"]
    period = np.where(first, np.select([m <= 15, m <= 30], BINS[:2], BINS[2]),
                      np.select([m <= 60, m <= 75], BINS[3:5], BINS[5]))
    t = (view.assign(period=period).groupby("period").agg(xg=("xg", "sum"), goals=("is_goal", "sum"),
                                                           shots=("xg", "size"))
         .reindex(BINS, fill_value=0).reset_index())
    fig = go.Figure()
    fig.add_trace(go.Bar(x=t["period"], y=t["xg"], name="xG", marker_color=FOR_COLOR,
                         customdata=t["shots"],
                         hovertemplate="%{x}<br>xG %{y:.1f} from %{customdata} shots<extra></extra>"))
    fig.add_trace(go.Bar(x=t["period"], y=t["goals"], name="Goals", marker_color=AGAINST_COLOR,
                         hovertemplate="%{x}<br>%{y} goals<extra></extra>"))
    style_axes(fig, 420).update_layout(
        barmode="group", bargap=0.3, bargroupgap=0.08, xaxis_title="Minutes",
        yaxis_title="Goals / xG", legend=dict(orientation="h", y=1.1, x=0))
    show(fig)
    st.caption("Stoppage time is counted in the last period of each half (31-45+ and 76-90+).")
