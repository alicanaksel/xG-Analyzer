import plotly.graph_objects as go
import streamlit as st

from common import (GROUP_BADGES, GROUP_COLORS, GROUP_ORDER, GROUP_SYMBOLS, download_csv, load_team_table,
                    page_header, show, style_axes, text_positions)

page_header("Team styles",
            "K-Means grouped the teams by how they play, not by points: share of the shots in their matches, "
            "xG conceded per shot and share of xG from headers. k = 3 groups; Burnley, West Brom and Everton are "
            "named as a sub-type of the deep block because they stay together in 95% of 500 replayed seasons.",
            "Clusters · Day 8, notebooks 12-13")

teams = load_team_table()

DESCRIPTION = {
    "Dominant": "Take most of the shots in their matches; win on volume, not on shot quality.",
    "Open defence": "Concede fewer but closer shots; shoot from far themselves.",
    "Deep block, outshot": "Outshot, but the shots against come from far.",
    "Deep block, aerial": "The extreme deep block: poorest chances against, a third of the xG from headers.",
}

summary = teams.groupby("subgroup").agg(
    teams=("team", "size"), shot_share=("shot_share", "mean"), xga_per_shot=("xga_per_shot", "mean"),
    header_xg_share=("header_xg_share", "mean"), points=("points", "mean"), xpts=("xpts", "mean"),
).loc[GROUP_ORDER]

cols = st.columns(4)
for col, g in zip(cols, GROUP_ORDER):
    s = summary.loc[g]
    members = teams.loc[teams["subgroup"] == g].sort_values("points", ascending=False)["team"]
    with col.container(border=True, height="stretch"):
        st.badge(f"{g} · {int(s['teams'])} teams", color=GROUP_BADGES[g])
        st.caption(DESCRIPTION[g])
        c1, c2 = st.columns(2)
        c1.metric("Points", f"{s['points']:.1f}", help="Average per team")
        c2.metric("Shot share", f"{s['shot_share']:.0%}", help="Average per team")
        st.markdown(f"<small>{', '.join(members)}</small>", unsafe_allow_html=True)

st.subheader("The three features")
y_choice = st.segmented_control("Vertical axis", ["xG conceded per shot", "Share of xG from headers"],
                                default="xG conceded per shot")
y_choice = y_choice or "xG conceded per shot"
y = "xga_per_shot" if y_choice.startswith("xG") else "header_xg_share"
fig = go.Figure()
overrides = {"Everton": "middle left", "Burnley": "middle right"} if y == "xga_per_shot" else None
labelled = teams.assign(label_pos=text_positions(teams["shot_share"], teams[y], names=teams["team"],
                                                 overrides=overrides))
for g in GROUP_ORDER:
    part = labelled[labelled["subgroup"] == g]
    fig.add_trace(go.Scatter(
        x=part["shot_share"], y=part[y], mode="markers+text", name=g, text=part["team"],
        textposition=part["label_pos"].tolist(), textfont=dict(size=11, color="#333333"), cliponaxis=False,
        marker=dict(size=13, color=GROUP_COLORS[g], symbol=GROUP_SYMBOLS[g], line=dict(color="white", width=1)),
        customdata=part[["stability", "points"]].to_numpy(),
        hovertemplate=("<b>%{text}</b><br>shot share %{x:.1%} · " + y_choice + " %{y:.3f}<br>"
                       "stability: %{customdata[0]} · %{customdata[1]} points<extra></extra>"),
    ))
style_axes(fig, 600).update_layout(
    xaxis=dict(title="Shot share (own shots / all shots in their matches)", tickformat=".0%"),
    yaxis=dict(title=y_choice, tickformat=".0%" if y != "xga_per_shot" else ".3f"),
    legend=dict(orientation="h", y=1.06, x=0))
show(fig)

st.subheader("What the groups tell us")
c1, c2, c3 = st.columns(3)
with c1.container(border=True, height="stretch"):
    st.markdown("**The shot share separates the levels**")
    st.caption("r 0.85 with points. The open-defence and deep-block teams play in opposite ways but concede the "
               "same xG per match (1.39 vs 1.35) and end on the same points (41.5 vs 40.9).")
with c2.container(border=True, height="stretch"):
    st.markdown("**Teams between groups**")
    st.caption("Crystal Palace (average in everything), Leicester (its counter attacks are not one of the "
               "features) and Man United (a top-six team in results with only 54% of the shots).")
with c3.container(border=True, height="stretch"):
    st.markdown("**Stability (in the hover)**")
    st.caption("*Core* = with its own group in at least 80% of 500 replayed seasons, *member* 60-80%, "
               "*borderline* below 60%.")

with st.expander("All teams", icon=":material/table:"):
    table = teams.sort_values(["cluster", "points"], ascending=[True, False])[
        ["team", "subgroup", "team_type", "shot_share", "xga_per_shot", "header_xg_share", "stability",
         "points", "xpts"]]
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "team": "Team", "subgroup": "Group (K-Means)", "team_type": "Team type (by hand, Day 7)",
            "shot_share": st.column_config.NumberColumn("Shot share", format="percent"),
            "xga_per_shot": st.column_config.NumberColumn("xGA per shot", format="%.3f"),
            "header_xg_share": st.column_config.NumberColumn("Header xG", format="percent"),
            "stability": "Stability", "points": "Points",
            "xpts": st.column_config.NumberColumn("xPts", format="%.1f"),
        },
    )
    download_csv(table, "team_styles.csv")
