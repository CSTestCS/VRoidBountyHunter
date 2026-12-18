"""Interface the installer needs from the game's file formats.

No implementation ships yet: the archive, skeleton, mesh and animation
formats of the 2024 Steam release are undocumented. A backend has to be
written against the player's own copy (see docs/REVERSE_ENGINEERING.md)
and registered here. The installer refuses to touch the game until one is.
"""


class GameBackend:
    name = "abstract"

    def __init__(self, game_dir):
        self.game_dir = game_dir

    def player_skeleton(self):
        """Skeleton of the player character, in metres, Y up."""
        raise NotImplementedError

    def player_animations(self):
        """Iterable of Animation on player_skeleton()."""
        raise NotImplementedError

    def player_height(self):
        """Standing height of the in-game player model, in metres."""
        raise NotImplementedError

    def write_player(self, skeleton, meshes, animations, backup_dir):
        """Replace the player model/animations; back up every file touched."""
        raise NotImplementedError

    def restore(self, backup_dir):
        raise NotImplementedError


BACKENDS = []  # backend classes; each has a classmethod `detect(game_dir) -> bool`


class NoBackend(RuntimeError):
    pass


def get_backend(game_dir):
    for cls in BACKENDS:
        if cls.detect(game_dir):
            return cls(game_dir)
    raise NoBackend(
        "No reader exists yet for this game's model and animation formats, so the "
        "avatar can't be written into the game. Run `vroidbh inspect-game` and see "
        "docs/REVERSE_ENGINEERING.md. Nothing in your game folder was changed.")
