# ==========================================
# xG for every shot of the season (out-of-fold)
# ==========================================
#
# Input : data/processed/shots_game_state.csv   (all shot types, from game_state.py)
# Output: data/processed/shots_xg.csv            (same rows + xG columns)
#
# The models in model.py only predict the 20% test set. For player and team
# tables we need xG for every shot, but a shot must never get its xG from a
# model that has already seen it. So the 380 matches are split into 5 folds
# (by match), and each fold is predicted by models fitted on the other 4.
#
# xG per shot type:
#   shot (open play)  logistic regression, model A and model B (both kept: open door)
#   free_kick_shot    goal rate of free-kick shots in the other folds (only 18 goals: too few for a model)
#   penalty           goal rate of penalties in the other folds (kept apart in the player tables)
#
# Run from the project root:  python src/season_xg.py

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from evaluate import evaluate
from model import FEATURES_A, FEATURES_B, TARGET, fit_logit, predict_xg

BASE = Path(__file__).resolve().parent.parent
IN_PATH = BASE / "data" / "processed" / "shots_game_state.csv"
OUT_PATH = BASE / "data" / "processed" / "shots_xg.csv"

N_SPLITS = 5
XG_MODELS = {"xg_logit_A": FEATURES_A, "xg_logit_B": FEATURES_B}
CONSTANT_RATE_TYPES = ["free_kick_shot", "penalty"]


def add_season_xg(shots, n_splits=N_SPLITS):
    """Return a copy of `shots` with out-of-fold xG columns and the fold number."""
    shots = shots.copy()
    shots["fold"] = -1
    for col in XG_MODELS:
        shots[col] = np.nan

    folds = GroupKFold(n_splits=n_splits).split(shots, groups=shots["matchId"])
    for fold, (fit_idx, pred_idx) in enumerate(folds, start=1):
        fit_part, pred_part = shots.iloc[fit_idx], shots.iloc[pred_idx]
        shots.loc[shots.index[pred_idx], "fold"] = fold

        # Open play: logistic regression fitted on the open-play shots of the other folds
        fit_open = fit_part[fit_part["shot_type"] == "shot"]
        pred_open = pred_part[pred_part["shot_type"] == "shot"]
        for col, features in XG_MODELS.items():
            result = fit_logit(fit_open, features)
            shots.loc[pred_open.index, col] = predict_xg(result, pred_open, features)

        # Free kicks and penalties: goal rate of that shot type in the other folds
        for shot_type in CONSTANT_RATE_TYPES:
            rate = fit_part.loc[fit_part["shot_type"] == shot_type, TARGET].mean()
            rows = pred_part.index[pred_part["shot_type"] == shot_type]
            shots.loc[rows, list(XG_MODELS)] = rate

    if shots[list(XG_MODELS)].isna().any().any() or (shots["fold"] < 0).any():
        raise ValueError("some shots did not get an xG value")
    return shots


def check_by_type(shots, xg_col="xg_logit_A"):
    """Shots, goals and total xG per shot type: the totals should be close."""
    table = shots.groupby("shot_type").agg(shots=("id", "size"), goals=(TARGET, "sum"), xg=(xg_col, "sum"))
    table["goals_per_xg"] = table["goals"] / table["xg"]
    return table


if __name__ == "__main__":
    shots = add_season_xg(pd.read_csv(IN_PATH))
    shots.to_csv(OUT_PATH, index=False)

    print(check_by_type(shots).round(2).to_string())
    open_play = shots[shots["shot_type"] == "shot"]
    for col in XG_MODELS:
        m = evaluate(open_play[TARGET], open_play[col])
        print(f"{col} (open play, out-of-fold): log loss {m['log_loss']:.4f}, AUC {m['roc_auc']:.3f}")
    print(f"\nSaved {len(shots)} shots to {OUT_PATH}")
