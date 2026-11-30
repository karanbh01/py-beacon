# src/beacon/analysis/risk/theme_store.py
"""
A run's theme returns kept beside it, so they are worked out once, apart
from its factor work (`beacon.analysis.risk.factor_store`).

    keep(themes, folder)      # after working them out
    restore(themes, folder)   # before, on a stored run

What is kept is keyed by the themes, the basket and the universe they were
measured over, so a run asked about other themes works them out again.
"""
# BN-490.
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..panels import read_manifest, read_panels, write_panels
from .theme_returns import ThemeReturns

FOLDER = "theme_returns"
KEY_FILE = "theme_returns.json"
VERSION = 1

RETURNS = "returns"


def fingerprint(themes: ThemeReturns) -> str:
    """A key for the theme returns *themes* measures."""
    text = json.dumps({"version": VERSION, "themes": themes.codes,
                       "basket": themes.settings.basket, "universe": themes.factors.universe},
                      sort_keys=True)

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def keep(themes: ThemeReturns,
         folder: Path) -> bool:
    """Keep the theme returns *themes* has worked out under *folder*; False,
    keeping nothing, when it has worked out none."""
    if themes._returns is None:
        return False

    write_panels(folder / FOLDER, {RETURNS: themes._returns})
    (folder / FOLDER / KEY_FILE).write_text(json.dumps({"key": fingerprint(themes)}),
                                            encoding="utf-8")

    return True


def restore(themes: ThemeReturns,
            folder: Path) -> bool:
    """Give *themes* the returns kept under *folder* for its themes; False,
    leaving it to work them out, when none were kept for them."""
    path = folder / FOLDER / KEY_FILE

    if not path.exists() or read_manifest(folder / FOLDER) is None:
        return False

    kept: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))

    if kept.get("key") != fingerprint(themes):
        return False

    table = read_panels(folder / FOLDER)[RETURNS]
    # Built as the returns are, a column a theme, so its labels are of the
    # same kind.
    returns = pd.DataFrame({name: table[name] for name in table.columns}, index=table.index)
    returns.index.name = None
    themes._returns = returns

    return True


__all__ = ["fingerprint", "keep", "restore"]
