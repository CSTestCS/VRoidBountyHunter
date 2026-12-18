"""Default target the avatar is fitted to.

Once a game backend exists, height and skeleton are measured from the player's
installed game and these values are only a fallback. `game_bones` (VRM humanoid
name -> game bone name) stays empty until the game's bone names are known.
"""
import copy
import json

JANGO = {
    "height_m": 1.83,
    "game_hips": None,
    "game_bones": {},
}


def load_profile(path=None):
    if path is None:
        return copy.deepcopy(JANGO)
    with open(path) as f:
        return {**copy.deepcopy(JANGO), **json.load(f)}
