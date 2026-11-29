# ==========================================
# Player and team names (Wyscout players.json / teams.json)
# ==========================================
#
# Input : data/raw/players.json, data/raw/teams.json
#         (Figshare, Pappalardo et al.: articles 7765196 and 7765310)
#
# The files store special letters as escape codes ("M. Özil"),
# so every name is decoded before use ("M. Özil").

import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
PLAYERS_PATH = BASE / "data" / "raw" / "players.json"
TEAMS_PATH = BASE / "data" / "raw" / "teams.json"

UNKNOWN_PLAYER = "Unknown"   # playerId 0: one shot in the data has no player


def decode_name(text):
    """'M. \\u00d6zil' -> 'M. Özil'. Also drops invisible soft hyphens."""
    return text.encode("ascii").decode("unicode_escape").replace("\xad", "")


def load_players(path=PLAYERS_PATH):
    """One row per player: playerId, player name, role and preferred foot."""
    with open(path, encoding="utf-8") as f:
        raw = pd.DataFrame(json.load(f))
    players = pd.DataFrame({
        "playerId": raw["wyId"],
        "player": raw["shortName"].map(decode_name),
        "role": raw["role"].map(lambda r: r.get("name") if isinstance(r, dict) else None),
        "foot": raw["foot"].replace({"": None, "null": None}),
    })
    unknown = pd.DataFrame([{"playerId": 0, "player": UNKNOWN_PLAYER, "role": None, "foot": None}])
    return pd.concat([players, unknown], ignore_index=True)


def load_teams(path=TEAMS_PATH):
    """One row per team: teamId and team name."""
    with open(path, encoding="utf-8") as f:
        raw = pd.DataFrame(json.load(f))
    return pd.DataFrame({"teamId": raw["wyId"], "team": raw["name"].map(decode_name)})


if __name__ == "__main__":
    players, teams = load_players(), load_teams()
    print(f"{len(players)} players, {len(teams)} teams")
    print(players[players["player"].str.contains("Özil|Salah|Kane")].to_string(index=False))
