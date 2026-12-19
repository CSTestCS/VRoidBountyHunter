import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .pipeline import prepare_avatar, load_profile
from .game.locate import find_game, ARCHIVES
from .game.inspect import full_report

DEFAULT_PROFILE = None  # built-in profile, see vroidbh/profile.py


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
    text = full_report(game, ARCHIVES, progress=print)
    out = Path(a.out)
    out.write_text(text)
    print(text[:4000])
    print(f"\nfull report written to {out}")


def _game(a):
    game = find_game(a.game)
    if not game:
        sys.exit("Couldn't find Star Wars: Bounty Hunter. Pass --game <folder>.")
    return game


def cmd_install(a):
    from .game import install as inst
    from .game.convert import Options
    game = _game(a)
    opts = Options(max_bones=a.max_bones, physics=not a.no_physics, flip_v=a.flip_texture)
    try:
        stats, skipped = inst.install(game, a.vrm, opts, progress=print)
    except inst.InstallError as e:
        sys.exit(str(e))
    print(json.dumps(stats, indent=2))
    for s in skipped:
        print("skipped:", s)
    print("Installed. Run `vroidbh uninstall` to restore the original files.")


def cmd_uninstall(a):
    from .game import install as inst
    print(inst.restore(_game(a), progress=print))


def main(argv=None):
    p = argparse.ArgumentParser(prog="vroidbh", description="VRoid avatar as the player in Star Wars: Bounty Hunter")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="scale a VRM to the player's height and report its rig and physics")
    s.add_argument("vrm"); s.add_argument("-o", "--out", default="build/avatar.vrm")
    s.add_argument("--height", type=float, help="override target height in metres")
    s.add_argument("--profile", default=DEFAULT_PROFILE)
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("inspect-game", help="write a report on the game's archives for format research")
    s.add_argument("--game"); s.add_argument("-o", "--out", default="buny_report.txt")
    s.set_defaults(func=cmd_inspect)

    s = sub.add_parser("install", help="put the avatar into the game as the player")
    s.add_argument("vrm"); s.add_argument("--game")
    s.add_argument("--max-bones", type=int, default=120, help="bone limit, Jango's 47 included (default 120)")
    s.add_argument("--no-physics", action="store_true", help="don't bake hair/clothing physics")
    s.add_argument("--flip-texture", action="store_true", help="store the texture upside down")
    s.set_defaults(func=cmd_install)

    s = sub.add_parser("uninstall", help="restore the original game files")
    s.add_argument("--game"); s.set_defaults(func=cmd_uninstall)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
