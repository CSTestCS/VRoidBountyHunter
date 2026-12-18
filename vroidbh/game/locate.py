"""Find the Steam install of Star Wars: Bounty Hunter (app 2419090)."""
import os
import re
import sys
from pathlib import Path

APP_ID = "2419090"
ARCHIVES = ("data.buny", "data_1.buny")


def _steam_roots():
    roots = []
    if sys.platform == "win32":
        try:
            import winreg
            for hive, key in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam"),
                              (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam")):
                try:
                    with winreg.OpenKey(hive, key) as k:
                        for val in ("SteamPath", "InstallPath"):
                            try:
                                roots.append(Path(winreg.QueryValueEx(k, val)[0]))
                            except OSError:
                                pass
                except OSError:
                    pass
        except ImportError:
            pass
        roots.append(Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Steam")
    else:
        home = Path.home()
        roots += [home / ".steam/steam", home / ".local/share/Steam",
                  home / ".var/app/com.valvesoftware.Steam/.local/share/Steam"]
    return [r for r in roots if r.is_dir()]


def _libraries(root):
    libs = [root]
    vdf = root / "steamapps" / "libraryfolders.vdf"
    if vdf.is_file():
        for m in re.finditer(r'"path"\s+"([^"]+)"', vdf.read_text(errors="replace")):
            libs.append(Path(m.group(1).replace("\\\\", "\\")))
    return libs


def find_game(explicit=None):
    """Return the game folder (the one holding data.buny) or None."""
    if explicit:
        p = Path(explicit)
        return p if (p / ARCHIVES[0]).is_file() else _search_down(p)
    for root in _steam_roots():
        for lib in _libraries(root):
            manifest = lib / "steamapps" / f"appmanifest_{APP_ID}.acf"
            if manifest.is_file():
                m = re.search(r'"installdir"\s+"([^"]+)"', manifest.read_text(errors="replace"))
                if m:
                    found = _search_down(lib / "steamapps" / "common" / m.group(1))
                    if found:
                        return found
    return None


def _search_down(base, depth=3):
    base = Path(base)
    if not base.is_dir():
        return None
    if (base / ARCHIVES[0]).is_file():
        return base
    if depth:
        for child in sorted(base.iterdir()):
            if child.is_dir():
                hit = _search_down(child, depth - 1)
                if hit:
                    return hit
    return None
