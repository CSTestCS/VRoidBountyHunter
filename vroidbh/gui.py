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
from .game.inspect import full_report
from .game import install as inst
from .game.convert import Options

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
        self.history = []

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

        ttk.Label(f, text="Options", font=("", 11, "bold")).grid(row=2, column=0, sticky="nw", **pad)
        of = ttk.Frame(f)
        of.grid(row=2, column=1, columnspan=2, sticky="w", **pad)
        ttk.Label(of, text="Height: your avatar is scaled to Jango's height, read from your game.",
                  foreground="#666").pack(anchor="w")
        self.physics = tk.BooleanVar(value=True)
        ttk.Checkbutton(of, text="Hair and clothing physics", variable=self.physics).pack(anchor="w")
        self.flip = tk.BooleanVar(value=False)
        ttk.Checkbutton(of, text="Flip texture (only if the avatar's colours look scrambled in game)",
                        variable=self.flip).pack(anchor="w")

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
        self.root.after(300, self.check_for_crash)

    def _poll(self):
        # Tk isn't thread-safe: workers post results here and the UI thread picks them up.
        try:
            while True:
                finish, res, err = self._results.get_nowait()
                finish(res, err)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def check_for_crash(self):
        """With an avatar installed, record what Windows saw of any game crash."""
        game = self.game
        if not game or not inst.installed(game):
            return

        def worker():
            try:
                from .game.crashinfo import collect
                text = collect(game)
            except Exception:  # noqa: BLE001 - diagnostics must never get in the way
                text = "Couldn't read crash details:\n" + traceback.format_exc()
            self._results.put((lambda r, e: shown(text), None, None))

        def shown(text):
            try:   # keep the last install's log above the crash details
                old = (OUT_DIR / "install log.txt").read_text(encoding="utf-8")
                self.history.insert(0, "--- previous log ---\n" + old.strip() + "\n--- this session ---")
            except OSError:
                pass
            if text:
                self.say("If the game crashed, these details were saved to the log "
                         "(Documents\\VRoid Bounty Hunter\\install log.txt):")
                self.history.append(text)
            else:
                self.say("No game crash recorded by Windows.")
            self.write_log()

        threading.Thread(target=worker, daemon=True).start()

    # ---- helpers -------------------------------------------------------
    def say(self, text):
        self.history.append(text)
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def post(self, text):
        """say() from a worker thread."""
        self._results.put((lambda res, err: self.say(text), None, None))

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
            tb = ""
            try:
                res, err = work(), None
            except Exception as e:  # noqa: BLE001 - shown to the user
                res, err = None, e
                tb = traceback.format_exc()
                traceback.print_exc()
            self._results.put((lambda r, e: finish(r, e, tb), res, err))

        def finish(res, err, tb=""):
            self.busy = False
            self.root.configure(cursor="")
            if err is not None:
                self.say(f"Error: {err}")
                log = self.write_log(tb)
                messagebox.showerror(TITLE, f"{err}\n\nA log was saved to {log}. If you report the problem, "
                                            "send that file.")
            else:
                done(res)
                self.write_log()

        threading.Thread(target=worker, daemon=True).start()

    def write_log(self, tb=""):
        """Save everything shown in the window (and any error trace) for troubleshooting."""
        try:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            path = OUT_DIR / "install log.txt"
            path.write_text(f"{TITLE} {__version__}\n" + "\n".join(self.history) + ("\n\n" + tb if tb else "") + "\n",
                            encoding="utf-8")
            return path
        except OSError:
            return None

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
        game = self.game

        def work():
            height = self.profile["height_m"]
            if game:
                try:
                    height = inst.player_height(game)
                except Exception:  # noqa: BLE001 - fall back to the built-in height
                    pass
            return prepare_avatar(self.avatar, out, height)

        def done(info):
            self.say(f"Saved {Path(out).name}: {info['height_before_m']} m → {info['height_after_m']} m, "
                     f"{info['spring_chains']} physics chains and {info['colliders']} colliders kept.")
            open_folder(Path(out).parent)

        self.run("Scaling avatar…", work, done)

    def options(self):
        return Options(physics=bool(self.physics.get()), flip_v=bool(self.flip.get()))

    def install(self):
        if not (self.need_avatar() and self.need_game()):
            return
        game, avatar, opts = self.game, self.avatar, self.options()
        if inst.installed(game):
            if not messagebox.askyesno(TITLE, "An avatar is already in the game. Replace it with "
                                              f"“{avatar.name}”?"):
                return

        def work():
            if inst.installed(game):
                self.post(inst.restore(game, progress=self.post))
            return inst.install(game, avatar, opts, progress=self.post)

        def done(res):
            stats, skipped = res
            self.say(f"Done: {stats['bones']} bones ({stats['spring_bones']} for physics), "
                     f"{stats['triangles']} triangles in {stats['meshes']} parts, "
                     f"{stats['animations']} animations updated. Height {stats['jango_height_m']} m "
                     f"(your avatar was {stats['avatar_height_before_m']} m).")
            if skipped:
                self.say(f"{len(skipped)} animation(s) were left as they were: " + "; ".join(skipped[:5]))
            self.say("Start the game from Steam. “Restore original game” takes the avatar out again.")
            messagebox.showinfo(TITLE, "Your avatar is in the game. Start it from Steam.\n\n"
                                       "If anything looks wrong, press “Restore original game”.")

        self.run("Putting your avatar in the game. This takes a few minutes; the window stays usable.",
                 work, done)

    def restore(self):
        if not self.need_game():
            return
        game = self.game
        self.run("Restoring the original game files…", lambda: inst.restore(game, progress=self.post),
                 lambda msg: self.say(msg))

    def make_report(self):
        if not self.need_game():
            return
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / "game report.txt"
        game = self.game

        def work():
            out.write_text(full_report(game, ARCHIVES, progress=self.post), encoding="utf-8")
            return out

        def done(path):
            self.say(f"Report saved to {path}. Send this file to the mod's author.")
            open_folder(path.parent)

        self.run("Reading the game's data files. This can take a few minutes; the window stays usable.", work, done)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    avatar = next((a for a in argv if a.lower().endswith(".vrm")), None)
    root = tk.Tk()
    App(root, avatar=avatar)
    root.mainloop()


if __name__ == "__main__":
    main()
