# src/beacon/analysis/risk/macro_store.py
"""
A run's macro returns kept beside it, so they are worked out once, as its
theme returns are (`beacon.analysis.risk.theme_store`).

    keep(macro, folder)      # after working them out
    restore(macro, folder)   # before, on a stored run

What is kept is keyed by the factors, their series and measures, so a run
asked about other factors works them out again.
"""
# BN-499.
import hashlib
import json
from pathlib import Path

from .macro_returns import MacroReturns
from .theme_store import keep_table, restore_table

FOLDER = "macro_returns"
VERSION = 1


def fingerprint(macro: MacroReturns) -> str:
    """A key for the macro returns *macro* measures."""
    text = json.dumps({"version": VERSION, "factors": macro.settings.fingerprint()})

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def keep(macro: MacroReturns,
         folder: Path) -> bool:
    """Keep the macro returns *macro* has worked out under *folder*; False,
    keeping nothing, when it has worked out none."""
    if macro._returns is None:
        return False

    keep_table(macro._returns, fingerprint(macro), folder / FOLDER)

    return True


def restore(macro: MacroReturns,
            folder: Path) -> bool:
    """Give *macro* the returns kept under *folder* for its factors; False,
    leaving it to work them out, when none were kept for them."""
    found = restore_table(fingerprint(macro), folder / FOLDER)

    if found is None:
        return False

    macro._returns = found

    return True


__all__ = ["fingerprint", "keep", "restore"]
