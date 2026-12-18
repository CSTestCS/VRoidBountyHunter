import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .pipeline import prepare_avatar, load_profile
from .game.locate import find_game, ARCHIVES
from .game.inspect import report
from .game.backend import get_backend, NoBackend

DEFAULT_PROFILE = Path(__file__).resolve().parent.parent / "profiles" / "jango.json"


def cmd_prepare(a):
    prof = load_profile(a.profile)
    height = a.height or prof["height_m"]
    info = prepare_avatar(a.vrm, a.out, height)
    print(json.dumps(info, indent=2))


def cmd_inspect(a):
    game = find_game(a.game)
    if not game:
        sys.exit("Couldn't find Star Wars: Bounty Hunter. Pass --game <folder>.")
    print(f"game folder: {game}")
    parts = []
    for name in ARCHIVES:
        p = game / name
        if p.is_file():
            parts.append(report(p))
    exe = sorted(x.name for x in game.iterdir() if x.suffix.lower() in (".exe", ".dll"))
    parts.insert(0, "executables: " + ", ".join(exe))
    text = "\n\n".join(parts)
    out = Path(a.out)
    out.write_text(text)
    print(text[:4000])
    print(f"\nfull report written to {out}")


def cmd_install(a):
    game = find_game(a.game)
    if not game:
        sys.exit("Couldn't find Star Wars: Bounty Hunter. Pass --game <folder>.")
    try:
        backend = get_backend(game)
    except NoBackend as e:
        sys.exit(str(e))
    from .vrm import Vrm
    from .pipeline import build_animations
    prof = load_profile(a.profile)
    height = backend.player_height()
    vrm = Vrm.load(a.vrm)
    from .scale import rescale_vrm
    rescale_vrm(vrm, height)
    anims = build_animations(vrm, backend.player_skeleton(), backend.player_animations(), prof)
    backend.write_player(vrm.skeleton(), vrm, anims, game / "vroidbh_backup")
    print("Installed. Run `vroidbh uninstall` to restore the original files.")


def cmd_uninstall(a):
    game = find_game(a.game)
    if not game:
        sys.exit("Couldn't find Star Wars: Bounty Hunter. Pass --game <folder>.")
    try:
        get_backend(game).restore(game / "vroidbh_backup")
    except NoBackend as e:
        sys.exit(str(e))


def main(argv=None):
    p = argparse.ArgumentParser(prog="vroidbh", description="VRoid avatar as the player in Star Wars: Bounty Hunter")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="scale a VRM to the player's height and report its rig and physics")
    s.add_argument("vrm"); s.add_argument("-o", "--out", default="build/avatar.vrm")
    s.add_argument("--height", type=float, help="override target height in metres")
    s.add_argument("--profile", default=str(DEFAULT_PROFILE))
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("inspect-game", help="write a report on the game's archives for format research")
    s.add_argument("--game"); s.add_argument("-o", "--out", default="buny_report.txt")
    s.set_defaults(func=cmd_inspect)

    s = sub.add_parser("install", help="put the avatar into the game (needs a format backend)")
    s.add_argument("vrm"); s.add_argument("--game"); s.add_argument("--profile", default=str(DEFAULT_PROFILE))
    s.set_defaults(func=cmd_install)

    s = sub.add_parser("uninstall", help="restore the original game files")
    s.add_argument("--game"); s.set_defaults(func=cmd_uninstall)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
