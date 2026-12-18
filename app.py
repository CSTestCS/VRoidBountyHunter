"""Entry point for the packaged Windows app.

`--self-test <game folder> <report file>` writes the game report without
opening a window; the build uses it to test the packaged app.
"""
import sys
from pathlib import Path


def main():
    if sys.argv[1:2] == ["--self-test"]:
        from vroidbh.game.inspect import full_report
        from vroidbh.game.locate import ARCHIVES
        Path(sys.argv[3]).write_text(full_report(sys.argv[2], ARCHIVES), encoding="utf-8")
        return
    from vroidbh.gui import main as gui_main
    gui_main()


if __name__ == "__main__":
    main()
