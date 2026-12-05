# PocketGrade — DaVinci Resolve Studio Color Panel & Reference Matcher

A modular, offline-capable Python color grading panel and reference-image matcher for **DaVinci Resolve Studio** (macOS & Windows) built with `DaVinciResolveScript`, Fusion `UIManager` / `UIDispatcher`, `NumPy`, and `Pillow`.

---

## Project Layout

```text
resolve_grade_tool/
├── __init__.py
├── state.py            # Typed GradeState dataclass, UI integer<->float scale, versioned JSON presets
├── cst_data.py         # Camera brand -> gamma/gamut lookup, analytical log curves & CIE matrices
├── lut_engine.py       # Vectorized 33x33x33 .cube R/W + tone, shifter, skin, film look, CST math
├── analyzer.py         # Pure Pillow+NumPy offline image analysis & palette extraction
├── resolve_bridge.py   # Sole DaVinci Resolve / Fusion API wrapper + EffectBackend probing
├── ui_panel.py         # Two-screen Fusion UIManager floating panel + debounce/worker timers
├── tests/              # Pytest suite with stateful FakeResolve & FakeUIManager mocks
└── README.md
```

---

## Requirements

- **DaVinci Resolve Studio** for the native Fusion `UIManager` floating panel and live scripting IPC.
- **DaVinci Resolve Free (20/21+):** Supported automatically via the built-in **Tkinter fallback panel** ([tk_panel.py](resolve_grade_tool/tk_panel.py)), which launches detached when `fu.UIManager` is unavailable and bakes:
  1. A combined `33x33x33` `.cube` LUT (`<Look>.cube`) in Resolve's `LUT/PocketGrade/` folder.
  2. A 7-node LUT pack (`01_CST_IN.cube` .. `07_CST_OUT.cube`) plus `~/.pocket_grade/pending_apply.json`, which you can push onto the active clip's nodes from inside Resolve via **Workspace > Scripts > Color > PocketGrade_Apply_Nodes**.
- **Python 3.9+ (64-bit)** matching the Python interpreter configured for Resolve scripting.
- Python packages installed in that interpreter:
  - `numpy`
  - `Pillow`
  - `pytest` (optional, for running the offline test suite)

---

## Installation

### 1. Where to Install the Script (`Scripts/Color` vs `Scripts/Utility`)

DaVinci Resolve scans platform script folders on startup and exposes scripts under **Workspace > Scripts**:

- **`Scripts/Color`**: Listed only when the **Color** page is active (recommended for PocketGrade).
- **`Scripts/Utility`**: Listed across **all** Resolve pages (Media, Cut, Edit, Fusion, Color, Fairlight, Deliver).

Copy the entire `resolve_grade_tool/` folder (or place a thin launcher pointing to it) into the `Color` or `Utility` folder below:

#### macOS
- **All users:**
  `/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts/Color/`
  *(or `.../Scripts/Utility/`)*
- **Current user only:**
  `~/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts/Color/`
  *(or `.../Scripts/Utility/`)*

#### Windows
- **All users:**
  `%PROGRAMDATA%\Blackmagic Design\DaVinci Resolve\Fusion\Scripts\Color\`
  *(typically `C:\ProgramData\Blackmagic Design\DaVinci Resolve\Fusion\Scripts\Color\`)*
- **Current user only:**
  `%APPDATA%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts\Color\`
  *(typically `C:\Users\<UserName>\AppData\Roaming\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts\Color\`)*

If you keep `resolve_grade_tool/` in a repository directory and want a thin menu launcher in `Scripts/Color/PocketGrade.py`:

```python
import sys
from pathlib import Path

sys.path.insert(0, r"/path/to/parent_of_resolve_grade_tool")
from resolve_grade_tool.ui_panel import launch_ui

raise SystemExit(launch_ui(
    resolve_app=globals().get("resolve"),
    fusion_app=globals().get("fu") or globals().get("fusion"),
    bmd_module=globals().get("bmd"),
))
```

Restart DaVinci Resolve after adding scripts so **Workspace > Scripts** rescans the directory.

---

### 2. Enable External Scripting in Resolve Preferences

If launching from a terminal / IDE outside Resolve (or allowing Fusion IPC):

1. Open **DaVinci Resolve > Preferences > System > General**.
2. Set **External scripting using** to **Local**.
3. Save preferences and restart DaVinci Resolve Studio.

---

### 3. Install `Pillow` and `numpy` into the Python Resolve Uses

DaVinci Resolve uses your system 64-bit Python interpreter selected in Fusion/Resolve scripting, not necessarily a project virtualenv.

1. Inside DaVinci Resolve, open **Workspace > Console**, switch the console tab to **Py3**, and run:
   ```python
   import sys
   print(sys.executable)
   ```
2. Install `Pillow` and `numpy` into **that exact Python binary**:
   - **Windows (PowerShell):**
     ```powershell
     & "C:\Path\To\ResolvePython\python.exe" -m pip install --upgrade pillow numpy
     ```
   - **macOS (Terminal):**
     ```bash
     /path/to/resolve/python3 -m pip install --upgrade pillow numpy
     ```

---

### 4. Environment Variables for External-Script Mode

When running `python -m resolve_grade_tool.ui_panel` from outside Resolve, configure these environment variables (from Resolve's official `Developer/Scripting/README.txt`):

#### macOS (`~/.zshrc` / Terminal)
```bash
export RESOLVE_SCRIPT_API="/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
export RESOLVE_SCRIPT_LIB="/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"
export PYTHONPATH="${PYTHONPATH}:${RESOLVE_SCRIPT_API}/Modules/"
```

#### Windows (PowerShell / System Environment Variables)
```powershell
$env:RESOLVE_SCRIPT_API = "$env:PROGRAMDATA\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting"
$env:RESOLVE_SCRIPT_LIB = "C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll"
$env:PYTHONPATH = "$env:PYTHONPATH;$env:RESOLVE_SCRIPT_API\Modules\"
```

Then run with DaVinci Resolve Studio open on a timeline clip:
```bash
python -m resolve_grade_tool.ui_panel
```

---

## Setting Up the Base Labeled Node Tree

DaVinci Resolve's scripting API cannot programmatically add serial nodes or rename node labels. On startup, `resolve_bridge.py` inspects the active clip's node labels and binds by label (or imports a base `.drx` template if configured, or falls back positionally when 11 unlabeled nodes exist).

To create the full standardized PowerGrade once:

1. Open a clip on the **Color** page and add **11 serial nodes** (`Alt+S` / `Opt+S`).
2. Right-click each node > **Node Label** and assign these exact names in order:
   1. `CST_IN`
   2. `EXPOSURE`
   3. `BALANCE`
   4. `SHIFTER`
   5. `FILM_LOOK`
   6. `SKIN`
   7. `HALATION`
   8. `BLOOM`
   9. `GRAIN`
   10. `VIGNETTE`
   11. `CST_OUT`
3. *(Optional, for Backend B `DRX-Node` mode)*: Drop ResolveFX **Halation**, **Glow**, **Film Grain**, and **Vignette** plugins onto nodes `7–10` (or create `_LOW` / `_MED` / `_HIGH` labeled variants for quantized intensity tiers), plus an optional `NR` node.
4. Right-click the viewer > **Grab Still**, then in the Gallery right-click the still > **Export** as a `.drx` PowerGrade template (e.g. `pocket_grade_base.drx`).

### Spatial Effect Backends (`EffectBackend`)
Because Resolve's scripting API does not expose Color-page OpenFX parameters, PocketGrade probes capabilities at startup and displays the active backend in the header & status bar:
- **`Fusion` (Backend A, default when available):** Inserts and drives scriptable Fusion tools (`SoftGlow` for Halation/Bloom, `FilmGrain`, `ColorCorrector` + `EllipseMask` for Vignette) on the clip's Fusion composition. Supports continuous sliders, with the caveat that Fusion executes before Color page nodes.
- **`DRX-Node` (Backend B):** Toggles pre-built Color-page OFX nodes via `SetNodeEnabled` and quantizes intensity to `OFF / LOW / MED / HIGH` tiers if `_LOW`/`_MED`/`_HIGH` nodes are present.

---

## Where LUTs Are Written

PocketGrade generates per-node `33x33x33` `.cube` LUTs atomically using versioned filenames (`EXPOSURE_0001.cube`, `EXPOSURE_0002.cube`, ...), calls `Project.RefreshLUTList()`, applies via `Graph.SetLUT()`, and deletes superseded versions.

Default LUT session folder (overridable with `BMD_RESOLVE_LUT_DIR`):
- **macOS:** `/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT/PocketGrade/_session/`
- **Windows:** `%PROGRAMDATA%\Blackmagic Design\DaVinci Resolve\Support\LUT\PocketGrade\_session\`

If the system LUT directory is read-only (non-administrator user), `resolve_bridge.py` automatically falls back to `~/.pocket_grade/luts/_session/` (or OS temp) and alerts you in the status bar.

---

## Running Offline Tests

All color science, analyzer, state serialization, mocked Resolve bridge, and headless UI tests run offline without DaVinci Resolve:

```bash
pytest resolve_grade_tool/tests/ -v
```

---

## Troubleshooting (Top 5 Failures)

1. **`ModuleNotFoundError: No module named 'numpy'` or `'PIL'` when launched from Resolve**
   - Resolve is executing a different Python 3 installation than your project `.venv`. Check `sys.executable` inside Resolve's **Workspace > Console (Py3)** and install `numpy` and `Pillow` directly into that Python executable.
2. **`DaVinci Resolve is not running` / `scriptapp("Resolve")` returns `None`**
   - Ensure **DaVinci Resolve Studio** is running, **Preferences > System > General > External scripting using** is set to **Local**, `RESOLVE_SCRIPT_API` / `RESOLVE_SCRIPT_LIB` / `PYTHONPATH` are exported, and Python architecture (64-bit, Apple Silicon vs Rosetta) matches Resolve.
3. **`SetLUT failed` or slider changes do not visibly update the viewer**
   - Resolve caches LUTs by path and ignores paths outside discovered LUT folders. Verify permissions on Resolve's master `LUT` directory (or add `~/.pocket_grade/luts` under **Project Settings > Color Management > Lookup Tables** and click **Update Lists**).
4. **Missing node labels (`Partial node tree` or `Positional fallback` in status bar)**
   - Your active clip doesn't have the 11 labeled nodes (`CST_IN` .. `CST_OUT`). Either apply your exported `.drx` PowerGrade to the clip or add 11 serial nodes labeled per the setup table above, then click **Connect**.
5. **Halation / Bloom / Grain sliders only toggle on/off instead of scaling smoothly**
   - Check the **Backend** badge. In **`DRX-Node`** mode, Resolve's API cannot edit Color OFX parameters directly (only `SetNodeEnabled` + preset tiers work). Switch **Spatial Backend** to **`Auto`** or **`Fusion`** for continuous parameter control on Fusion-capable clips.
