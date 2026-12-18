"""Windowed app: pick an avatar, then put it in the game. No command prompt.

Double-click the .exe, or drop a .vrm onto it to start with that avatar chosen.
"""
import os
import queue
import subprocess
import sys
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from . import __version__
from .profile import load_profile
from .pipeline import prepare_avatar
from .game.locate import find_game, ARCHIVES
from .game.inspect import report
from .game.backend import get_backend, NoBackend

TITLE = "VRoid Bounty Hunter"
OUT_DIR = Path.home() / "Documents" / TITLE


def open_folder(path):
    path = str(path)
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606 - opens Explorer on a folder we wrote
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


class App:
    def __init__(self, root, avatar=None, game=None):
        self.root = root
        self.profile = load_profile()
        self.avatar = None
        self.game = None
        self.busy = False
        self._results = queue.Queue()  # (callback, result, error) from worker threads

        root.title(f"{TITLE} {__version__}")
        root.minsize(560, 420)
        pad = {"padx": 12, "pady": 6}
        f = ttk.Frame(root, padding=8)
        f.pack(fill="both", expand=True)
        f.columnconfigure(1, weight=1)

        ttk.Label(f, text="1. Your avatar", font=("", 11, "bold")).grid(row=0, column=0, sticky="w", **pad)
        self.avatar_lbl = ttk.Label(f, text="No avatar chosen", foreground="#666")
        self.avatar_lbl.grid(row=0, column=1, sticky="w", **pad)
        ttk.Button(f, text="Choose avatar…", command=self.choose_avatar).grid(row=0, column=2, sticky="e", **pad)

        ttk.Label(f, text="2. The game", font=("", 11, "bold")).grid(row=1, column=0, sticky="w", **pad)
        self.game_lbl = ttk.Label(f, text="Looking for the game…", foreground="#666")
        self.game_lbl.grid(row=1, column=1, sticky="w", **pad)
        ttk.Button(f, text="Change…", command=self.choose_game).grid(row=1, column=2, sticky="e", **pad)

        ttk.Label(f, text="Height", font=("", 11, "bold")).grid(row=2, column=0, sticky="w", **pad)
        hf = ttk.Frame(f)
        hf.grid(row=2, column=1, columnspan=2, sticky="w", **pad)
        self.height = tk.DoubleVar(value=self.profile["height_m"])
        ttk.Spinbox(hf, from_=1.0, to=2.5, increment=0.01, width=6, textvariable=self.height).pack(side="left")
        ttk.Label(hf, text="m  (the player's height, not your avatar's)",
                  foreground="#666").pack(side="left", padx=6)

        bf = ttk.Frame(f)
        bf.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(14, 4))
        bf.columnconfigure((0, 1), weight=1)
        self.install_btn = ttk.Button(bf, text="Put avatar in game", command=self.install)
        self.install_btn.grid(row=0, column=0, sticky="ew", padx=12, ipady=6)
        self.restore_btn = ttk.Button(bf, text="Restore original game", command=self.restore)
        self.restore_btn.grid(row=0, column=1, sticky="ew", padx=12, ipady=6)
        self.save_btn = ttk.Button(bf, text="Save game-ready avatar…", command=self.save_avatar)
        self.save_btn.grid(row=1, column=0, sticky="ew", padx=12, pady=(8, 0))
        self.report_btn = ttk.Button(bf, text="Create game report…", command=self.make_report)
        self.report_btn.grid(row=1, column=1, sticky="ew", padx=12, pady=(8, 0))

        self.log = tk.Text(f, height=10, wrap="word", state="disabled", relief="flat", background="#f4f4f4")
        self.log.grid(row=4, column=0, columnspan=3, sticky="nsew", padx=12, pady=(12, 4))
        f.rowconfigure(4, weight=1)

        self.say("Choose your VRoid avatar (.vrm), then press “Put avatar in game”.")
        self.set_game(game or find_game())
        if avatar:
            self.set_avatar(avatar)
        self._poll()

    def _poll(self):
        # Tk isn't thread-safe: workers post results here and the UI thread picks them up.
        try:
            while True:
                finish, res, err = self._results.get_nowait()
                finish(res, err)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    # ---- helpers -------------------------------------------------------
    def say(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def set_avatar(self, path):
        path = Path(path)
        if path.suffix.lower() != ".vrm" or not path.is_file():
            messagebox.showerror(TITLE, f"“{path.name}” isn't a .vrm file. Export your avatar from VRoid Studio as VRM.")
            return
        self.avatar = path
        self.avatar_lbl.configure(text=path.name, foreground="")

    def set_game(self, path):
        found = find_game(path) if path else None
        self.game = found
        if found:
            self.game_lbl.configure(text=str(found), foreground="")
        else:
            self.game_lbl.configure(text="Not found. Press “Change…” and pick the game's folder.", foreground="#b00")

    def run(self, label, work, done):
        """Run `work()` off the UI thread, then `done(result)` on it."""
        if self.busy:
            return
        self.busy = True
        self.say(label)
        self.root.configure(cursor="watch")

        def worker():
            try:
                res, err = work(), None
            except Exception as e:  # noqa: BLE001 - shown to the user
                res, err = None, e
                traceback.print_exc()
            self._results.put((finish, res, err))

        def finish(res, err):
            self.busy = False
            self.root.configure(cursor="")
            if err is not None:
                self.say(f"Error: {err}")
                messagebox.showerror(TITLE, str(err))
            else:
                done(res)

        threading.Thread(target=worker, daemon=True).start()

    def need_avatar(self):
        if not self.avatar:
            self.choose_avatar()
        return self.avatar is not None

    def need_game(self):
        if not self.game:
            self.choose_game()
        return self.game is not None

    # ---- actions -------------------------------------------------------
    def choose_avatar(self):
        p = filedialog.askopenfilename(title="Choose your VRoid avatar",
                                       filetypes=[("VRoid / VRM avatar", "*.vrm"), ("All files", "*.*")])
        if p:
            self.set_avatar(p)

    def choose_game(self):
        p = filedialog.askdirectory(title="Choose the Star Wars: Bounty Hunter folder")
        if p:
            self.set_game(p)
            if not self.game:
                messagebox.showerror(TITLE, f"That folder doesn't contain {ARCHIVES[0]}. "
                                            "Pick the folder Steam installed the game into.")

    def save_avatar(self):
        if not self.need_avatar():
            return
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = filedialog.asksaveasfilename(title="Save game-ready avatar", initialdir=str(OUT_DIR),
                                           initialfile=self.avatar.stem + " (game height).vrm",
                                           defaultextension=".vrm", filetypes=[("VRM avatar", "*.vrm")])
        if not out:
            return
        height = float(self.height.get())

        def done(info):
            self.say(f"Saved {Path(out).name}: {info['height_before_m']} m → {info['height_after_m']} m, "
                     f"{info['spring_chains']} physics chains and {info['colliders']} colliders kept.")
            open_folder(Path(out).parent)

        self.run("Scaling avatar…", lambda: prepare_avatar(self.avatar, out, height), done)

    def install(self):
        if not (self.need_avatar() and self.need_game()):
            return
        try:
            get_backend(self.game)
        except NoBackend:
            self.say("Can't put the avatar in the game yet: this version can't read the game's model files.")
            if messagebox.askyesno(
                    TITLE,
                    "This version can't put avatars into the game yet, because the game's model "
                    "and animation files can't be read yet. Your game hasn't been changed.\n\n"
                    "You can help finish it by creating a game report (it contains no game content) "
                    "and sending it to the mod's author.\n\nCreate the report now?"):
                self.make_report()
            return
        from .vrm import Vrm
        from .scale import rescale_vrm
        from .pipeline import build_animations

        def work():
            backend = get_backend(self.game)
            vrm = Vrm.load(self.avatar)
            rescale_vrm(vrm, backend.player_height())
            anims = build_animations(vrm, backend.player_skeleton(), backend.player_animations(), self.profile)
            backend.write_player(vrm.skeleton(), vrm, anims, self.game / "vroidbh_backup")

        self.run("Putting avatar in game…", work,
                 lambda _: (self.say("Done. Start the game from Steam."),
                            messagebox.showinfo(TITLE, "Your avatar is in the game. Start it from Steam.")))

    def restore(self):
        if not self.need_game():
            return
        try:
            backend = get_backend(self.game)
        except NoBackend:
            messagebox.showinfo(TITLE, "Nothing to restore: this version hasn't changed your game.")
            return
        self.run("Restoring original game files…", lambda: backend.restore(self.game / "vroidbh_backup"),
                 lambda _: self.say("Original game files restored."))

    def make_report(self):
        if not self.need_game():
            return
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / "game report.txt"
        game = self.game

        def work():
            parts = ["executables: " + ", ".join(sorted(x.name for x in game.iterdir()
                                                       if x.suffix.lower() in (".exe", ".dll")))]
            parts += [report(game / a) for a in ARCHIVES if (game / a).is_file()]
            out.write_text("\n\n".join(parts))
            return out

        def done(path):
            self.say(f"Report saved to {path}. Send this file to the mod's author.")
            open_folder(path.parent)

        self.run("Reading the game's data files (this can take a minute)…", work, done)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    avatar = next((a for a in argv if a.lower().endswith(".vrm")), None)
    root = tk.Tk()
    App(root, avatar=avatar)
    root.mainloop()


if __name__ == "__main__":
    main()
