import numpy as np
import plotly.graph_objects as go
import streamlit as st

from common import (AGAINST_COLOR, BLUE, FOR_COLOR, GOAL, GROUP_BADGES, GROUP_COLORS, GROUP_ORDER, GROUP_SYMBOLS,
                    conceded_shots, download_csv, load_matches, load_shots, load_team_table, page_header,
                    shot_map, show, style_axes, text_positions)

page_header("Teams",
            "Points against expected points (xPts): every match replayed 10,000 times, each shot scoring with "
            "its xG. The gap is what finishing, goalkeeping and luck added.",
            "Team xG and xPts · Day 7, notebook 10")

teams = load_team_table()

tab_table, tab_luck, tab_style, tab_team = st.tabs([
    ":material/format_list_numbered: League table", ":material/balance: Points vs xPts",
    ":material/swap_horiz: Attack vs defence", ":material/shield: Team profile"])

# ---------- League table ----------
with tab_table:
    table = teams.sort_values("rank")[["rank", "team", "points", "xpts", "points_minus_xpts", "xpts_rank",
                                       "np_goals", "xg", "np_goals_against", "xga", "subgroup"]]
    st.dataframe(
        table, hide_index=True, width="stretch", height=738,
        column_config={
            "rank": st.column_config.NumberColumn("#", width="small"),
            "team": "Team", "points": "Points",
            "xpts": st.column_config.NumberColumn("xPts", format="%.1f"),
            "points_minus_xpts": st.column_config.NumberColumn("Points - xPts", format="%+.1f"),
            "xpts_rank": st.column_config.NumberColumn("# by xPts", width="small"),
            "np_goals": st.column_config.NumberColumn("Goals", help="Non-penalty, own goals excluded"),
            "xg": st.column_config.NumberColumn("xG", format="%.1f"),
            "np_goals_against": st.column_config.NumberColumn("Conceded", help="Non-penalty, own goals excluded"),
            "xga": st.column_config.NumberColumn("xGA", format="%.1f"),
            "subgroup": "Style group (Day 8)",
        },
    )
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    c1.caption("Wyscout misses one goal (Man City 1-0 at Chelsea), so City have 98 points here (real: 100) and "
               "Chelsea 71 (real: 70). All other teams match the real table.")
    download_csv(table, "teams.csv", container=c2)

# ---------- Points - xPts ----------
with tab_luck:
    st.markdown("**Who got more points than their chances?**")
    d = teams.sort_values("points_minus_xpts")
    fig = go.Figure(go.Bar(
        x=d["points_minus_xpts"], y=d["team"], orientation="h",
        marker=dict(color=np.where(d["points_minus_xpts"] >= 0, GOAL, BLUE)),
        text=[f"{v:+.1f}" for v in d["points_minus_xpts"]], textposition="outside", cliponaxis=False,
        textfont=dict(size=11, color="#333333"),
        customdata=np.stack([d["points"], d["xpts"]], axis=1),
        hovertemplate="<b>%{y}</b><br>%{customdata[0]} points · %{customdata[1]:.1f} xPts<extra></extra>",
    ))
    lim = d["points_minus_xpts"].abs().max() * 1.25
    style_axes(fig, 620).update_layout(xaxis=dict(title="Points - xPts", range=[-lim, lim],
                                                  zerolinecolor="#9a9a9a"),
                                       yaxis_tickfont_size=12, bargap=0.3)
    show(fig)
    st.caption("Orange = more points than the chances were worth, blue = fewer. A gap of a few points is "
               "normal luck over 38 matches.")

# ---------- Attack vs defence ----------
with tab_style:
    fig = go.Figure()
    # Hand-placed labels in the crowded middle (y axis reversed: "top" = up on the screen)
    crowded = {"Everton": "top center", "Burnley": "middle right", "Brighton & Hove Albion": "bottom center",
               "West Ham United": "bottom center", "Newcastle United": "bottom center"}
    # Three teams almost on the same spot: labels moved out with a short line (pixels, y down = positive)
    callouts = {"Leicester City": (-80, 0), "Watford": (70, -8), "Southampton": (25, -50)}
    pos = text_positions(teams["xg_pm"], teams["xga_pm"], names=teams["team"], overrides=crowded)
    teams_pos = teams.assign(label_pos=pos, label=np.where(teams["team"].isin(callouts), "", teams["team"]))
    for g in GROUP_ORDER:
        part = teams_pos[teams_pos["subgroup"] == g]
        fig.add_trace(go.Scatter(
            x=part["xg_pm"], y=part["xga_pm"], mode="markers+text", name=g, text=part["label"],
            textposition=part["label_pos"].tolist(), textfont=dict(size=11, color="#333333"),
            marker=dict(size=12, color=GROUP_COLORS[g], symbol=GROUP_SYMBOLS[g], line=dict(color="white", width=1)),
            customdata=part["team"],
            hovertemplate="<b>%{customdata}</b><br>xG %{x:.2f} · xGA %{y:.2f} per match<extra></extra>",
        ))
    for name, (ax, ay) in callouts.items():
        r = teams[teams["team"] == name].iloc[0]
        fig.add_annotation(x=r["xg_pm"], y=r["xga_pm"], text=name, ax=ax, ay=ay, showarrow=True, arrowhead=0,
                           arrowwidth=1, arrowcolor="#9a9a9a", standoff=6, font=dict(size=11, color="#333333"))
    style_axes(fig, 640).update_layout(
        xaxis_title="xG per match (attack, right = better)",
        yaxis=dict(title="xG conceded per match (defence, up = better)", autorange="reversed"),
        legend=dict(orientation="h", y=1.06, x=0, title_text="Style group: "))
    show(fig)
    st.caption("Top right = creates a lot and concedes little. Colours and shapes are the Day 8 style groups.")

# ---------- One team ----------
with tab_team:
    team = st.selectbox("Team", teams.sort_values("rank")["team"])
    row = teams[teams["team"] == team].iloc[0]

    head, badges = st.columns([2, 2], vertical_alignment="center")
    head.subheader(team)
    with badges:
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.badge(row["subgroup"], color=GROUP_BADGES[row["subgroup"]], icon=":material/hub:")
            st.badge(row["team_type"], color="gray", icon=":material/label:")

    cols = st.columns(6)
    cols[0].metric("Position", int(row["rank"]), f"#{int(row['xpts_rank'])} by xPts", delta_color="off",
                   delta_arrow="off", border=True)
    cols[1].metric("Points", int(row["points"]), f"{row['points_minus_xpts']:+.1f} vs xPts", border=True)
    cols[2].metric("xG per match", f"{row['xg_pm']:.2f}", border=True, help="Attack: chances created.")
    cols[3].metric("xGA per match", f"{row['xga_pm']:.2f}", border=True, help="Defence: chances conceded.")
    cols[4].metric("Finishing", f"{row['goals_minus_xg']:+.1f}", f"z {row['z_attack']:+.2f}", delta_color="off",
                   delta_arrow="off", border=True,
                   help="Non-penalty goals - xG. |z| > 2 is unlikely to be chance alone.")
    cols[5].metric("Goalkeeping", f"{row['ga_minus_xga']:+.1f}", f"z {row['z_defence']:+.2f}", delta_color="off",
                   delta_arrow="off", border=True,
                   help="Non-penalty goals conceded - xGA. Below 0 = fewer goals than the chances "
                        "(good goalkeeping or luck).")

    # Season round by round
    matches = load_matches()
    games = matches[matches["team"] == team].sort_values("round").copy()
    games["roll_for"] = games["xg_for"].rolling(5, min_periods=1).mean()
    games["roll_against"] = games["xg_against"].rolling(5, min_periods=1).mean()
    games["score"] = games["goals_for"].astype(str) + "-" + games["goals_against"].astype(str)
    games["result"] = games["points"].map({3: "W", 1: "D", 0: "L"})

    st.markdown("**Season round by round** (5-match average)")
    fig = go.Figure()
    hover = np.stack([games["opponent"], games["score"], games["xg_for"], games["xg_against"]], axis=1)
    match_info = ("<br>This match: vs %{customdata[0]} %{customdata[1]}, "
                  "xG %{customdata[2]:.2f} - %{customdata[3]:.2f}")
    for col, color, name in [("roll_for", FOR_COLOR, "xG created"), ("roll_against", AGAINST_COLOR, "xG conceded")]:
        fig.add_trace(go.Scatter(
            x=games["round"], y=games[col], mode="lines", name=name, line=dict(color=color, width=2.5),
            customdata=hover,
            hovertemplate=(f"{name} (5-match avg) %{{y:.2f}}" + (match_info if col == "roll_against" else "")
                           + "<extra></extra>"),
        ))
        last = games.iloc[-1]
        fig.add_annotation(x=last["round"], y=last[col], text=name, showarrow=False, xanchor="left", xshift=8,
                           font=dict(size=12, color=color))
    style_axes(fig, 380).update_layout(
        xaxis=dict(title="Round", range=[0.5, 38.5], dtick=5), yaxis=dict(title="xG per match", rangemode="tozero"),
        hovermode="x unified", showlegend=False, margin=dict(r=110))
    show(fig)

    with st.expander(f"All 38 matches of {team}", icon=":material/calendar_month:"):
        match_list = games[["round", "opponent", "score", "result", "xg_for", "xg_against", "points"]]
        st.dataframe(match_list, hide_index=True, width="stretch", height=420, column_config={
            "round": st.column_config.NumberColumn("Round", width="small"), "opponent": "Opponent",
            "score": "Score", "result": "Result",
            "xg_for": st.column_config.NumberColumn("xG", format="%.2f"),
            "xg_against": st.column_config.NumberColumn("xGA", format="%.2f"), "points": "Points",
        })
        st.caption("Score with every goal (penalties and own goals too); xG includes penalties. Round = order of "
                   "the Wyscout match ids.")
        download_csv(match_list, f"{team.lower().replace(' ', '_')}_matches.csv")

    shots = load_shots()
    taken = shots[shots["team"] == team]
    against = conceded_shots(shots, matches, team)
    left, right = st.columns(2, gap="large")
    show(shot_map(taken, height=470, title=f"Shots taken ({len(taken)})"), left)
    show(shot_map(against, height=470, title=f"Shots conceded ({len(against)})"), right)
