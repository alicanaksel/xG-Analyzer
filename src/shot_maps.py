"""Static shot maps for the report (mplsoccer).

Run with src/ on the path (like the other modules). Coordinates are Wyscout
percentages (start_x, start_y): mplsoccer's "wyscout" pitch knows their
orientation, so left and right are the shooter's left and right.
"""

import numpy as np
import pandas as pd
from mplsoccer import VerticalPitch

from aggregate import MAIN_XG, load_shots
from features import distance_to_goal, shot_angle, to_meters
from model import FEATURES_A, design_matrix, fit_logit

GOAL_COLOR = "#e76f51"
NO_GOAL_COLOR = "#9a9a9a"
LINE_COLOR = "#8c8c8c"
MIN_BIN_SHOTS = 30  # goal rate only where a zone has enough shots (small zones are noise)
MIN_ZONE_XG = 5  # goals vs xG only where >= 5 goals are expected (z needs it)

# Zones from the pitch markings (Wyscout %, as drawn by mplsoccer).
# Wyscout coordinates are integers: half-integer edges keep every shot off an
# edge, so any binning code puts it in the same zone.
# along: halfway, ~31 m, box edge, ~penalty spot, six-yard line, goal line
# across: wide, side of the box, six-yard width, side of the box, wide
ZONE_X = [50, 70.5, 84.5, 89.5, 94.5, 100]
ZONE_Y = [0, 19.5, 36.5, 63.5, 80.5, 100]
BINS = (ZONE_X, ZONE_Y)


def half_pitch(**kwargs):
    # Attacking half, goal at the top
    style = dict(pitch_type="wyscout", half=True, line_color=LINE_COLOR, linewidth=1, line_zorder=3)
    style.update(kwargs)
    return VerticalPitch(**style)


def open_play(shots=None):
    # Non-penalty shots: open play and direct free kicks, as in the tables
    shots = load_shots() if shots is None else shots
    return shots[shots["shot_type"] != "penalty"].copy()


def plot_shots(pitch, ax, shots, xg_col=MAIN_XG, scale=600, alpha=0.6):
    # Circle area = xG; goals on top so they are not hidden
    miss = shots[~shots["is_goal"].astype(bool)]
    goal = shots[shots["is_goal"].astype(bool)]
    pitch.scatter(miss["start_x"], miss["start_y"], s=miss[xg_col] * scale, ax=ax,
                  color=NO_GOAL_COLOR, alpha=alpha, edgecolors="white", linewidth=0.3, zorder=2)
    pitch.scatter(goal["start_x"], goal["start_y"], s=goal[xg_col] * scale, ax=ax,
                  color=GOAL_COLOR, alpha=0.9, edgecolors="black", linewidth=0.4, zorder=3)


def binned(pitch, shots, xg_col=MAIN_XG, bins=BINS):
    # Shots, goals and xG per zone; goal rate hidden where a zone is too small
    count = pitch.bin_statistic(shots["start_x"], shots["start_y"], statistic="count", bins=bins)
    goals = pitch.bin_statistic(shots["start_x"], shots["start_y"],
                                values=shots["is_goal"].astype(float), statistic="sum", bins=bins)
    xg = pitch.bin_statistic(shots["start_x"], shots["start_y"],
                             values=shots[xg_col], statistic="sum", bins=bins)
    n = count["statistic"]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (n >= MIN_BIN_SHOTS) & (xg["statistic"] >= MIN_ZONE_XG)
        rate = np.where(ok, goals["statistic"] / n, np.nan)
        xg_rate = np.where(ok, xg["statistic"] / n, np.nan)
    return {"count": count, "goals": goals, "xg": xg, "rate": rate, "xg_rate": xg_rate}


def with_statistic(stat, values):
    # Copy of a bin_statistic dict with new values (for heatmap / label)
    out = dict(stat)
    out["statistic"] = values
    return out


# ---------- Model surface ----------

def fit_surface_model(shots=None):
    # logit_A on every open-play shot of the season (for drawing only;
    # the shot tables use the out-of-fold xG)
    shots = load_shots() if shots is None else shots
    return fit_logit(shots[shots["shot_type"] == "shot"], FEATURES_A)


def xg_grid(model, header=False, counter=False, step=0.5):
    # xG at every point of the attacking half, Wyscout % grid
    x = np.arange(50, 100 + step / 2, step)
    y = np.arange(0, 100 + step / 2, step)
    X, Y = np.meshgrid(x, y, indexing="ij")
    x_m, y_m = to_meters(X.ravel(), Y.ravel())
    grid = pd.DataFrame({
        "distance": distance_to_goal(x_m, y_m),
        "angle": shot_angle(x_m, y_m),
        "header": float(header),
        "counter_attack": float(counter),
    })
    xg = np.asarray(model.predict(design_matrix(grid, FEATURES_A))).reshape(X.shape)
    return X, Y, xg


def calibration_by_zone(pitch, shots, xg_col=MAIN_XG, bins=BINS):
    # Goals vs xG per zone; z = (goals - xG) / sqrt(sum xG(1 - xG))
    b = binned(pitch, shots, xg_col, bins)
    var = pitch.bin_statistic(shots["start_x"], shots["start_y"],
                              values=shots[xg_col] * (1 - shots[xg_col]), statistic="sum", bins=bins)
    n, goals, xg = b["count"]["statistic"], b["goals"]["statistic"], b["xg"]["statistic"]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (n >= MIN_BIN_SHOTS) & (xg >= MIN_ZONE_XG)
        ratio = np.where(ok, goals / xg, np.nan)
        z = np.where(ok, (goals - xg) / np.sqrt(var["statistic"]), np.nan)
    return {**b, "ratio": ratio, "z": z}


# ---------- Player / team panels ----------

def shot_summary(shots, xg_col=MAIN_XG):
    # Numbers printed under a shot map
    box = shots["start_x"] > ZONE_X[2]
    return {
        "shots": len(shots),
        "goals": int(shots["is_goal"].sum()),
        "xg": shots[xg_col].sum(),
        "xg_per_shot": shots[xg_col].mean(),
        "in_box": box.mean(),
        "headers": shots["header"].astype(bool).mean(),
    }


def size_legend(pitch, ax, values=(0.05, 0.2, 0.5), scale=600, x=64, y=6):
    # Circle-size key in a row across the pitch (Wyscout %: x along, y across)
    pitch.annotate("xG", (x, y), ax=ax, va="center", ha="center", fontsize=7.5, color="#6b7489", zorder=4)
    for k, v in enumerate(values):
        yy = y + 8 + k * 11
        pitch.scatter(x, yy, s=v * scale, ax=ax, color=NO_GOAL_COLOR, alpha=0.6, edgecolors="white", zorder=4)
        pitch.annotate(f"{v:.2f}", (x - 4.5, yy), ax=ax, va="center", ha="center", fontsize=7,
                       color="#6b7489", zorder=4)
