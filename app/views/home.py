import streamlit as st

from common import load_players, load_shots, load_team_table

shots = load_shots()
teams = load_team_table()
players, has_finishing = load_players()

st.markdown(
    "<div class='hero'><h1>xG-Analyzer</h1>"
    "<p>An expected goals (xG) model for the 2017/18 Premier League. xG is the probability that a shot "
    "becomes a goal, given where and how it was taken. Summed over a season, it shows how good a team's or a "
    "player's chances were, apart from how many went in.</p>"
    "<div class='chips'><span class='chip'>Premier League 2017/18</span><span class='chip'>Wyscout public "
    "events</span><span class='chip'>Logistic regression, out-of-fold</span></div></div>",
    unsafe_allow_html=True,
)

# ---------- Season in numbers ----------
cols = st.columns(4)
cols[0].metric("Matches", f"{shots['matchId'].nunique():,}", border=True)
cols[1].metric("Shots", f"{len(shots):,}", border=True, help="Open play, direct free kicks and penalties.")
cols[2].metric("Goals from shots", f"{int(shots['is_goal'].sum()):,}", border=True,
               help="Own goals are not shots, so they are not counted here.")
cols[3].metric("Points vs xPts, correlation", f"{teams['points'].corr(teams['xpts']):.2f}", border=True,
               help="How well the expected points from the shots alone match the real table (1 = perfect).")

# ---------- Highlights (computed from the data, not typed in) ----------
st.subheader("Season at a glance")


def card(col, kicker, value, note, page, link_label):
    with col.container(border=True, height="stretch"):
        st.markdown(f"<div class='card-kicker'>{kicker}</div><div class='card-value'>{value}</div>"
                    f"<div class='card-note'>{note}</div>", unsafe_allow_html=True)
        st.page_link(page, label=link_label, icon=":material/arrow_forward:")


top_xg = players.loc[players["xg"].idxmax()]
lucky = teams.loc[teams["points_minus_xpts"].idxmax()]
unlucky = teams.loc[teams["points_minus_xpts"].idxmin()]
cols = st.columns(4)
card(cols[0], "Most chances", top_xg["player"],
     f"{top_xg['xg']:.1f} non-penalty xG for {top_xg['team']} ({int(top_xg['goals'])} goals)",
     "views/players.py", "Players")
if has_finishing:
    best = players.loc[players["shrunk_goals_minus_xg"].idxmax()]
    card(cols[1], "Best finisher (best guess)", best["player"],
         f"{best['goals_minus_xg']:+.1f} goals vs xG; {best['shrunk_goals_minus_xg']:+.1f} after removing the "
         f"expected luck. Verdict: {best['verdict'][0].lower() + best['verdict'][1:]}.", "views/players.py",
         "Luck or skill")
else:
    best = players.loc[players["goals_minus_xg"].idxmax()]
    card(cols[1], "Most goals above xG", best["player"], f"{best['goals_minus_xg']:+.1f} goals vs xG",
         "views/players.py", "Players")
card(cols[2], "Most points above xPts", lucky["team"],
     f"{int(lucky['points'])} points from {lucky['xpts']:.1f} expected ({lucky['points_minus_xpts']:+.1f})",
     "views/teams.py", "Teams")
card(cols[3], "Most points below xPts", unlucky["team"],
     f"{int(unlucky['points'])} points from {unlucky['xpts']:.1f} expected "
     f"({unlucky['points_minus_xpts']:+.1f})", "views/teams.py", "Teams")

# ---------- Pages ----------
st.subheader("Explore")
PAGES = [
    ("views/calculator.py", ":material/target:", "xG calculator",
     "Pick a position, header or foot, counter attack or not: see the model's goal probability."),
    ("views/shot_map.py", ":material/sports_soccer:", "Shot map",
     "Every shot of the season by team, player, type, game state and minute, with zones and timing."),
    ("views/players.py", ":material/person:", "Players",
     "Goals against xG for every player, and whether the gap is finishing skill or luck."),
    ("views/teams.py", ":material/shield:", "Teams",
     "Points against expected points, attack against defence, and each team's season round by round."),
    ("views/clusters.py", ":material/hub:", "Team styles",
     "Four ways of playing found by K-Means, and what they mean for the results."),
]
rows = [PAGES[:3], PAGES[3:]]
for row in rows:
    cols = st.columns(3)
    for col, (path, icon, title, text) in zip(cols, row):
        with col.container(border=True, height="stretch"):
            st.page_link(path, label=f"**{title}**", icon=icon)
            st.caption(text)

# ---------- Method and glossary ----------
left, right = st.columns(2, gap="large")
with left:
    with st.expander("How the xG is made", icon=":material/science:", expanded=False):
        st.markdown(
            "- **Model:** logistic regression on distance, shot angle, header and counter attack (`logit_A`). "
            "It is as accurate as Random Forest and XGBoost (no real difference in log loss or AUC), never "
            "gives more xG further away, and every effect is explainable (notebooks 05-07).\n"
            "- **Out of fold:** every shot gets its xG from a model that did not see its match (5 folds by "
            "match), so the season totals are not flattered by the model having seen the goals.\n"
            "- **Free kicks and penalties:** the league goal rate of that shot type.\n"
            "- **Limits:** no information about defenders, the goalkeeper's position or the shot's power; "
            "xG measures the position and type of the chance, not the full situation."
        )
with right:
    with st.expander("Glossary", icon=":material/dictionary:", expanded=False):
        st.markdown(
            "- **xG:** expected goals, the goal probability of a shot (0-1).\n"
            "- **Non-penalty (np):** without penalties, which every player scores at about the same rate.\n"
            "- **xGA:** xG conceded, the xG of the opponents' shots.\n"
            "- **xPts:** expected points; every match replayed 10,000 times with each shot scoring with its "
            "xG.\n"
            "- **z:** goals - xG divided by the spread luck alone would give; |z| > 2 is unusual.\n"
            "- **q:** chance of a false alarm after testing ~100 players at once (FDR); q < 0.10 = clear.\n"
            "- **Best guess of skill:** goals - xG pulled towards 0 by how noisy it is (shrinkage)."
        )

st.caption("Data: Pappalardo et al. (2019), *A public data set of spatio-temporal match events in soccer "
           "competitions*, Scientific Data. Project by Alican and Hasan.")
