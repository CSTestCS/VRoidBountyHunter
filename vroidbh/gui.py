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

        # Shown while the app is finding out what the game accepts.
        self.check_frame = ttk.Frame(f)
        self.check_frame.grid(row=5, column=0, columnspan=3, sticky="ew", padx=12, pady=(4, 8))
        self.check_frame.columnconfigure((0, 1), weight=1)
        self.check_lbl = ttk.Label(self.check_frame, text="", wraplength=520, font=("", 10, "bold"))
        self.check_lbl.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        self.ok_btn = ttk.Button(self.check_frame, text="It worked in game", command=lambda: self.answer(True))
        self.ok_btn.grid(row=1, column=0, sticky="ew", padx=(0, 6), ipady=4)
        self.crash_btn = ttk.Button(self.check_frame, text="The game crashed", command=lambda: self.answer(False))
        self.crash_btn.grid(row=1, column=1, sticky="ew", padx=(6, 0), ipady=4)
        self.check_frame.grid_remove()

        self.log = tk.Text(f, height=10, wrap="word", state="disabled", relief="flat", background="#f4f4f4")
        self.log.grid(row=4, column=0, columnspan=3, sticky="nsew", padx=12, pady=(12, 4))
        f.rowconfigure(4, weight=1)

        self.say("Choose your VRoid avatar (.vrm), then press “Put avatar in game”.")
        self.set_game(game or find_game())
        if avatar:
            self.set_avatar(avatar)
        self._poll()
        self.check = self._load_check()
        if self.check and self.check.get("pending") and self.game and inst.installed(self.game):
            self._ask_about(self.check["pending"])
        else:
            self.check = None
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

    # ---- putting the avatar in, one level at a time -------------------
    #
    # The game crashed on entering gameplay and doesn't say why, so the app
    # finds out what it accepts: the avatar with Jango's own animations first,
    # then animations fitted to the avatar, then physics. Each level is
    # tried once in game; the most complete one that works is kept.

    STAGE_TEXT = {
        "model": "your avatar, with Jango's animations left as they are",
        "anims": "your avatar, with Jango's animations fitted to its proportions",
        "full": "your avatar, with fitted animations and hair and clothing physics",
        "jango": "a test: Jango's own model written back unchanged (he will look like Jango)",
        "texture": "a test: Jango's own model wearing your avatar's texture (he will look scrambled)",
    }

    def _check_path(self):
        return OUT_DIR / "check.json"

    def _load_check(self):
        try:
            import json
            return json.loads(self._check_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _save_check(self):
        import json
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if self.check:
            self._check_path().write_text(json.dumps(self.check, indent=1), encoding="utf-8")
        else:
            try:
                self._check_path().unlink()
            except OSError:
                pass

    def install(self):
        if not (self.need_avatar() and self.need_game()):
            return
        if inst.installed(self.game) and not messagebox.askyesno(
                TITLE, f"An avatar is already in the game. Replace it with “{self.avatar.name}”?"):
            return
        self.check = {"avatar": str(self.avatar), "physics": bool(self.physics.get()),
                      "flip": bool(self.flip.get()), "results": {}, "pending": None}
        self.say("The app will try your avatar in a few steps, simplest first, and keep the most "
                 "complete one that works in game. After each step, start the game, load into gameplay, "
                 "then come back here and say how it went.")
        self._install_stage("model")

    def _install_stage(self, stage, final=False):
        game, avatar = self.game, Path(self.check["avatar"])
        opts = Options(physics=self.check["physics"], flip_v=self.check["flip"])

        def work():
            if inst.installed(game):
                self.post(inst.restore(game, progress=self.post))
            return inst.install(game, avatar, opts, progress=self.post, stage=stage)

        def done(res):
            stats, skipped = res
            if stage != "jango":
                self.say(f"Installed {self.STAGE_TEXT[stage]}: {stats['bones']} bones "
                         f"({stats['spring_bones']} for physics), {stats['triangles']} triangles in "
                         f"{stats['meshes']} parts, {stats['animations']} animations changed.")
            if skipped:
                self.say(f"{len(skipped)} animation(s) were left as they were: " + "; ".join(skipped[:5]))
            if final:
                self.check = None
                self._save_check()
                self.check_frame.grid_remove()
                self.say("Done. Start the game from Steam. “Restore original game” takes the avatar out again.")
                messagebox.showinfo(TITLE, f"In the game now: {self.STAGE_TEXT[stage]}.")
                return
            self.check["pending"] = stage
            self.check["installed_at"] = __import__("time").time()
            self._save_check()
            self._ask_about(stage)

        self.run(f"Installing {self.STAGE_TEXT[stage]}. This takes a few minutes…", work, done)

    def _ask_about(self, stage):
        n = {"model": 1, "anims": 2, "full": 3, "jango": 2, "texture": 2}[stage]
        self.check_lbl.configure(text=f"Step {n}: {self.STAGE_TEXT[stage]}.\nStart the game from Steam and "
                                      "load into gameplay, then come back and press one of these:")
        self.check_frame.grid()
        self.say(f"Step {n} is in the game. Start it from Steam, load into gameplay, then come back here.")
        self.write_log()

    def answer(self, worked):
        if self.busy or not self.check or not self.check.get("pending"):
            return
        stage = self.check["pending"]
        self.check["results"][stage] = "worked" if worked else "crashed"
        self.check["pending"] = None
        self._save_check()
        self.check_frame.grid_remove()
        self.say(f"Step result: {self.STAGE_TEXT[stage]} – {'worked' if worked else 'crashed'}.")
        if not worked:   # keep the crash details next to the result
            try:
                from .game.crashinfo import collect
                details = collect(self.game)
                if details:
                    self.history.append(details)
            except Exception:  # noqa: BLE001
                pass
        physics = self.check["physics"]
        nxt, final = None, None
        if stage == "model":
            nxt = "anims" if worked else "texture"
        elif stage == "anims":
            if worked:
                nxt, final = ("full", None) if physics else (None, "anims")
            else:
                final = "model"
        elif stage == "full":
            final = "full" if worked else "anims"
        elif stage in ("jango", "texture"):
            final = "none"
        self.write_log()
        if nxt:
            self._install_stage(nxt)
        elif final == "full":
            self.check = None
            self._save_check()
            self.say("Everything works: your avatar, fitted animations and physics are in the game.")
            self.write_log()
            messagebox.showinfo(TITLE, "Your avatar is in the game with physics. Enjoy!")
        elif final == "none":
            res = self.check["results"]
            if "texture" in res:
                why = ("Jango's model with your avatar's texture worked, so the game refuses something in the "
                       "avatar's mesh or skin" if res["texture"] == "worked" else
                       "Jango's own model crashed with your avatar's texture, so the game refuses the texture")
            else:
                why = ("the game accepted Jango's own files written back, so it refuses something in the "
                       "avatar's model" if res.get("jango") == "worked" else
                       "the game crashed even with Jango's own files written back, so it refuses the way files "
                       "are written into its archives")
            self.say(f"Nothing worked: {why}. The original game is being restored.")
            self.check = None
            self._save_check()
            self.run("Restoring the original game files…", lambda: inst.restore(self.game, progress=self.post),
                     lambda msg: (self.say(msg), messagebox.showinfo(
                         TITLE, "The game is back to normal. Please send the log "
                                "(Documents\\VRoid Bounty Hunter\\install log.txt): it now says exactly "
                                "which part the game refuses.")))
        else:
            self._install_stage(final, final=True)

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
