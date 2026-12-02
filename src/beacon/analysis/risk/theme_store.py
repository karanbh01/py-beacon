# src/beacon/analysis/risk/theme_store.py
"""
A run's theme returns kept beside it, so they are worked out once, apart
from its factor work (`beacon.analysis.risk.factor_store`).

    keep(themes, folder)      # after working them out
    restore(themes, folder)   # before, on a stored run

What is kept is keyed by the themes, the basket and the universe they were
measured over, so a run asked about other themes works them out again.
`keep_table` and `restore_table` keep any such table under a key, as the
macro model's weekly returns are (`beacon.analysis.risk.macro_store`).
"""
# BN-490; BN-499 the tables kept under a key, shared with the macro model.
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

    keep_table(themes._returns, fingerprint(themes), folder / FOLDER)

    return True


def restore(themes: ThemeReturns,
            folder: Path) -> bool:
    """Give *themes* the returns kept under *folder* for its themes; False,
    leaving it to work them out, when none were kept for them."""
    found = restore_table(fingerprint(themes), folder / FOLDER)

    if found is None:
        return False

    themes._returns = found

    return True


def keep_table(table: pd.DataFrame,
               key: str,
               folder: Path) -> None:
    """Keep *table* in *folder* under *key*."""
    write_panels(folder, {RETURNS: table})
    _key_file(folder).write_text(json.dumps({"key": key}), encoding="utf-8")


def restore_table(key: str,
                  folder: Path) -> pd.DataFrame | None:
    """The table kept in *folder* under *key*; None when none was."""
    path = _key_file(folder)

    if not path.exists() or read_manifest(folder) is None:
        return None

    kept: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))

    if kept.get("key") != key:
        return None

    table = read_panels(folder)[RETURNS]
    # Built as the returns are, a column a series, so its labels are of the
    # same kind.
    returns = pd.DataFrame({name: table[name] for name in table.columns}, index=table.index)
    returns.index.name = None

    return returns


def _key_file(folder: Path) -> Path:
    """The file a kept table's key is in: named after its folder."""
    return folder / f"{folder.name}.json"


__all__ = ["fingerprint", "keep", "keep_table", "restore", "restore_table"]
