import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (GOAL, GOAL_Y, PITCH_LENGTH, PITCH_WIDTH, half_pitch, load_shots, page_header, predict,
                    show, xg_model)
from features import distance_to_goal, shot_angle

page_header("xG calculator",
            "Pick where an open-play shot is taken from. The pitch shows the model's xG for every position with "
            "the same body part and situation; the cross is your shot.",
            "Model logit_A · notebooks 05-07")

shots = load_shots()
model = xg_model()

# Typical spots: (distance from the goal line, distance from the centre line), metres
PRESETS = {
    "Penalty spot (open play)": (11.0, 0.0),
    "Six-yard box": (4.5, 0.0),
    "Edge of the box": (17.0, 0.0),
    "Tight angle": (5.0, 14.0),
    "Long range": (28.0, -6.0),
}
st.session_state.setdefault("depth", 11.0)
st.session_state.setdefault("side", 0.0)


def use_preset():
    choice = st.session_state.get("preset")
    if choice:
        st.session_state["depth"], st.session_state["side"] = PRESETS[choice]


def clear_preset():
    st.session_state["preset"] = None


controls, pitch = st.columns([1, 1.7], gap="large")
with controls:
    with st.container(border=True):
        st.markdown("**Position**")
        st.pills("Quick pick", list(PRESETS), key="preset", on_change=use_preset, label_visibility="collapsed")
        depth = st.slider("Distance from the goal line (m)", 1.0, 40.0, step=0.5, key="depth",
                          on_change=clear_preset)
        side = st.slider("Distance from the middle of the pitch (m)", -30.0, 30.0, step=0.5, key="side",
                         on_change=clear_preset, help="Negative = left of the goal, positive = right "
                                                      "(seen from the shooter).")
        st.markdown("**Situation**")
        c1, c2 = st.columns(2)
        header = c1.toggle("Header")
        counter = c2.toggle("Counter attack")

    x_m, y_m = PITCH_LENGTH - depth, GOAL_Y + side
    xg = float(predict(x_m, y_m, header, counter))
    dist, angle = float(distance_to_goal(x_m, y_m)), float(np.degrees(shot_angle(x_m, y_m)))

    with st.container(border=True):
        c1, c2 = st.columns(2)
        c1.metric("xG", f"{xg:.2f}", help="Probability that this shot becomes a goal (model logit_A).")
        c2.metric("1 goal in about", f"{1 / xg:.0f} shots" if xg > 0 else "-")
        st.progress(min(xg, 1.0), text=f"{dist:.1f} m from the centre of the goal · goal seen under {angle:.0f}°")

    # Same spot, the four situations
    combos = pd.DataFrame(
        [[float(predict(x_m, y_m, h, c)) for c in (False, True)] for h in (False, True)],
        index=["Foot", "Header"], columns=["Normal attack", "Counter attack"],
    )
    st.markdown("**Same spot, other situations**")
    st.dataframe(combos.style.format("{:.2f}").highlight_between(
        left=xg - 1e-9, right=xg + 1e-9, color="#fde3d9"), width="stretch")

    # Reality check: real shots of the season near this position
    open_play = shots[(shots["shot_type"] == "shot") & (shots["header"] == header)]
    near = open_play[np.hypot(open_play["x_m"] - x_m, open_play["y_m"] - y_m) <= 2.5]
    st.markdown("**Real shots within 2.5 m** (same body part, any situation)")
    if len(near) >= 10:
        c1, c2, c3 = st.columns(3)
        c1.metric("Shots", len(near))
        c2.metric("Goal rate", f"{near['is_goal'].mean():.2f}")
        c3.metric("Mean xG", f"{near['xg'].mean():.2f}")
    else:
        st.caption(f"Only {len(near)} shots here: too few for a goal rate.")

with pitch:
    xs = np.linspace(PITCH_LENGTH / 2, PITCH_LENGTH - 0.5, 120)
    ys = np.linspace(0, PITCH_WIDTH, 120)
    grid = predict(xs[:, None], ys[None, :], header, counter)
    fig = half_pitch(height=640)
    fig.add_trace(go.Heatmap(
        x=ys, y=xs, z=grid, zmin=0, zmax=0.6, colorscale="Blues", opacity=0.8,
        colorbar=dict(title=dict(text="xG", side="top"), thickness=12, len=0.55, y=0.7, outlinewidth=0),
        hovertemplate="xG %{z:.2f}<extra></extra>",
    ))
    fig.add_trace(go.Contour(
        x=ys, y=xs, z=grid, showscale=False, hoverinfo="skip", showlegend=False,
        contours=dict(start=0.05, end=0.45, size=0.1, coloring="none", showlabels=True,
                      labelfont=dict(size=10, color="#333333")),
        line=dict(color="#333333", width=0.8),
    ))
    fig.data = fig.data[-2:] + fig.data[:-2]  # heatmap under the pitch lines
    fig.add_trace(go.Scatter(x=[y_m], y=[x_m], mode="markers", showlegend=False,
                             marker=dict(symbol="x", size=18, color=GOAL, line=dict(color="white", width=2)),
                             hovertemplate=f"Your shot · xG {xg:.2f}<extra></extra>"))
    show(fig)

with st.expander("How the model works", icon=":material/functions:"):
    params = model.params.rename({"const": "intercept"})
    st.markdown(
        "Logistic regression: xG = 1 / (1 + e^-(b0 + b1 distance + b2 angle + b3 header + b4 counter)), "
        "fitted on all open-play shots of the season. Coefficients:"
    )
    st.dataframe(params.to_frame("coefficient").style.format("{:.3f}"), width="content")
    st.caption("A header lowers the odds of a goal at the same position; a counter attack raises them "
               "(fewer defenders in the way). Direct free kicks and penalties use the league goal rate instead. "
               "The tables elsewhere use out-of-fold xG, so a shot there can differ from this calculator by "
               "a few hundredths.")
