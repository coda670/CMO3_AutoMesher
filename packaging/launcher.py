"""Portable launcher for CMO3 Auto-Mesher (works from source and when frozen)."""
import sys
from pathlib import Path

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gui.app import main

if __name__ == "__main__":
    raise SystemExit(main())
