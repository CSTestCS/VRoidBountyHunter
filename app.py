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
        # The mesh simplifier is only used for large avatars; check it is in the package.
        import numpy as np
        from vroidbh.game.convert import _decimate
        g = np.array([[x, y, 0.0] for y in range(12) for x in range(12)])
        t = np.array([[i * 12 + j, i * 12 + j + 1, i * 12 + j + 12] for i in range(11) for j in range(11)]
                     + [[i * 12 + j + 1, i * 12 + j + 13, i * 12 + j + 12] for i in range(11) for j in range(11)])
        v = {"pos": g, "nrm": g, "uv": g[:, :2], "bones": np.zeros((144, 4), int), "weights": np.ones((144, 4))}
        decimated = len(_decimate(v, t, 60)[1])
        Path(sys.argv[4]).write_text(json.dumps({"stats": stats, "skipped": skipped, "restore": msg,
                                                 "decimated_triangles": decimated}),
                                     encoding="utf-8")
        return
    from vroidbh.gui import main as gui_main
    gui_main()


if __name__ == "__main__":
    main()
