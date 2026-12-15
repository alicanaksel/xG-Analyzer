import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (BLUE, GOAL, VERDICT_COLORS, download_csv, load_players, load_shots, page_header, shot_map,
                    show, style_axes, text_positions, zone_table, ZONE_COLUMNS)

page_header("Players",
            "Non-penalty goals against non-penalty xG. Above the diagonal = more goals than the chances were "
            "worth. One season is short, so a big gap can still be luck: the verdict says how sure we are.",
            "Luck or skill · Day 6, notebook 09")

players, has_finishing = load_players()

with st.container(border=True):
    c1, c2, c3 = st.columns([1.2, 1.2, 1], vertical_alignment="bottom")
    min_shots = c1.slider("Minimum shots", 10, 100, 30, 5,
                          help="Below ~30 shots goals - xG is mostly noise (Day 6).")
    team = c2.selectbox("Team", ["All teams"] + sorted(players["team"].dropna().unique()))
    view = players[players["shots"] >= min_shots]
    if team != "All teams":
        view = view[view["team"] == team]
    c3.metric("Players shown", len(view))

if view.empty:
    st.info("No players match these filters.", icon=":material/filter_alt_off:")
    st.stop()

tab_chart, tab_table, tab_profile = st.tabs([":material/scatter_plot: Goals vs xG", ":material/table: Table",
                                             ":material/person: Player profile"])

# ---------- Goals vs xG ----------
with tab_chart:
    fig = go.Figure()
    top = max(view["xg"].max(), view["goals"].max()) * 1.08
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color="#9a9a9a", dash="dash", width=1),
                             hoverinfo="skip", showlegend=False))
    above = view["goals_minus_xg"] >= 0
    for mask, color, name in [(above, GOAL, "Goals above xG"), (~above, BLUE, "Goals below xG")]:
        part = view[mask]
        fig.add_trace(go.Scatter(
            x=part["xg"], y=part["goals"], mode="markers", name=name,
            marker=dict(size=9, color=color, line=dict(color="white", width=1)),
            customdata=np.stack([part["player"], part["team"], part["shots"], part["goals_minus_xg"]], axis=1),
            hovertemplate=("<b>%{customdata[0]}</b> (%{customdata[1]})<br>%{customdata[2]} shots · "
                           "%{y} goals · xG %{x:.1f}<br>goals - xG %{customdata[3]:+.1f}<extra></extra>"),
        ))
    # Name only the 8 biggest gaps, not every point; labels spread so close names do not overlap
    named = view.reindex(view["goals_minus_xg"].abs().sort_values(ascending=False).index).head(8)
    SHIFT = {"top center": (0, 12, "center"), "bottom center": (0, -12, "center"),
             "middle right": (8, 0, "left"), "middle left": (-8, 0, "right")}
    for (_, r), pos in zip(named.iterrows(), text_positions(
            named["xg"], named["goals"], 0.15, 0.08, names=named["player"].tolist(),
            overrides={"R. Mahrez": "middle left", "Roberto Firmino": "top center",
                       "Son Heung-Min": "middle right"})):
        dx, dy, anchor = SHIFT[pos]
        fig.add_annotation(x=r["xg"], y=r["goals"], text=r["player"], showarrow=False, xshift=dx, yshift=dy,
                           xanchor=anchor, font=dict(size=11, color="#333333"))
    style_axes(fig, 560).update_layout(
        xaxis=dict(title="Non-penalty xG", rangemode="tozero"),
        yaxis=dict(title="Non-penalty goals", rangemode="tozero"),
        legend=dict(orientation="h", y=1.06, x=0))
    show(fig)
    st.caption("Dashed line: goals = xG. The eight largest gaps are named; hover any point for the details.")

# ---------- Table ----------
with tab_table:
    cols = ["player", "team", "shots", "goals", "xg", "goals_minus_xg", "xg_per_shot", "z"]
    config = {
        "player": "Player", "team": "Team", "shots": "Shots", "goals": "Goals",
        "xg": st.column_config.NumberColumn("xG", format="%.1f"),
        "goals_minus_xg": st.column_config.NumberColumn("Goals - xG", format="%+.1f"),
        "xg_per_shot": st.column_config.NumberColumn("xG per shot", format="%.3f"),
        "z": st.column_config.NumberColumn("z", format="%+.2f", help="(goals - xG) / expected noise"),
    }
    if has_finishing:
        cols += ["shrunk_goals_minus_xg", "q_value", "verdict"]
        config.update({
            "shrunk_goals_minus_xg": st.column_config.NumberColumn(
                "Best guess of skill", format="%+.1f",
                help="Goals - xG shrunk towards the league average: the part we expect to repeat (Day 6)."),
            "q_value": st.column_config.NumberColumn("q", format="%.2f",
                                                     help="Chance-of-luck after correcting for testing ~100 "
                                                          "players"),
            "verdict": "Verdict",
        })
    else:
        st.caption("Run `python src/finishing.py` to add the luck-vs-skill columns.")
    table = view.sort_values("goals_minus_xg", ascending=False)[cols]
    st.dataframe(table, hide_index=True, width="stretch", height=560, column_config=config)
    download_csv(table, "players.csv", f"Download these {len(table)} players (CSV)")

# ---------- One player ----------
with tab_profile:
    name = st.selectbox("Player", view.sort_values("xg", ascending=False)["player"],
                        help="Type to search. The list follows the filters above.")
    row = view[view["player"] == name].iloc[0]
    mine = load_shots().query("playerId == @row.playerId")

    head, badge = st.columns([3, 1], vertical_alignment="center")
    head.subheader(f"{name} · {row['team']}")
    if has_finishing:
        with badge:
            st.badge(row["verdict"], color=VERDICT_COLORS[row["verdict"]], icon=":material/verified:")

    cols = st.columns(4)
    cols[0].metric("Non-penalty goals", int(row["goals"]), border=True)
    cols[1].metric("Non-penalty xG", f"{row['xg']:.1f}", f"{row['goals_minus_xg']:+.1f} goals vs xG",
                   border=True)
    cols[2].metric("Shots", int(row["shots"]), f"{int(row['headers'])} headers", delta_color="off",
                   delta_arrow="off", border=True)
    if has_finishing and not np.isnan(row["shrunk_goals_minus_xg"]):
        cols[3].metric("Best guess of finishing skill", f"{row['shrunk_goals_minus_xg']:+.1f}",
                       f"q = {row['q_value']:.2f}", delta_color="off", delta_arrow="off", border=True,
                       help="Goals - xG after removing the part that is expected to be luck (shrinkage).")
    else:
        cols[3].metric("xG per shot", f"{row['xg_per_shot']:.3f}", border=True)

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        show(shot_map(mine, height=460))
        st.caption("All shots, penalties included (grey ring = no goal, orange = goal).")
    with right:
        # Rank among the players shown (higher = more)
        st.markdown(f"**Compared with the {len(view)} players shown**")
        metrics = {"Non-penalty xG": ("xg", "{:.1f}"), "xG per shot": ("xg_per_shot", "{:.3f}"),
                   "Shots": ("shots", "{:.0f}"), "Goals - xG": ("goals_minus_xg", "{:+.1f}")}
        ranks = pd.DataFrame({
            "measure": list(metrics),
            "value": [fmt.format(row[c]) for c, fmt in metrics.values()],
            "percentile": [100 * (view[c] < row[c]).mean() for c, _ in metrics.values()],
        })
        st.dataframe(ranks, hide_index=True, width="stretch", column_config={
            "measure": "Measure",
            "value": st.column_config.TextColumn("Value"),
            "percentile": st.column_config.ProgressColumn("Higher than", format="%.0f%%", min_value=0,
                                                          max_value=100,
                                                          help="Share of the players shown with a lower value"),
        })
        st.markdown("**Where the shots come from**")
        st.dataframe(zone_table(mine), hide_index=True, width="stretch", column_config=ZONE_COLUMNS)
