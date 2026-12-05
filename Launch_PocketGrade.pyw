# -*- coding: utf-8 -*-
"""Double-clickable Windows launcher for PocketGrade (Standalone / Resolve Free)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from resolve_grade_tool.tk_panel import launch_tk_ui

if __name__ == "__main__":
    raise SystemExit(launch_tk_ui())
