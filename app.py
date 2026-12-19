"""Entry point for the packaged Windows app.

`--self-test <game folder> <report file>` writes the game report without
opening a window, and `--install-test <game folder> <avatar.vrm> <log file>`
installs and then restores an avatar; the build uses both to test the
packaged app.
"""
import sys
from pathlib import Path


def main():
    if sys.argv[1:2] == ["--self-test"]:
        from vroidbh.game.inspect import full_report
        from vroidbh.game.locate import ARCHIVES
        Path(sys.argv[3]).write_text(full_report(sys.argv[2], ARCHIVES), encoding="utf-8")
        return
    if sys.argv[1:2] == ["--install-test"]:
        import json
        from vroidbh.game import install as inst
        stats, skipped = inst.install(sys.argv[2], sys.argv[3])
        msg = inst.restore(sys.argv[2])
        Path(sys.argv[4]).write_text(json.dumps({"stats": stats, "skipped": skipped, "restore": msg}),
                                     encoding="utf-8")
        return
    from vroidbh.gui import main as gui_main
    gui_main()


if __name__ == "__main__":
    main()
