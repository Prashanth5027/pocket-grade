# Project Specification: Custom DaVinci Resolve Color Grading Panel & Reference Matcher

## 1. Overview & Architecture
Build an offline-capable Python tool for **DaVinci Resolve Studio** (macOS & Windows) using `DaVinciResolveScript` and `bmd.UIDispatcher` / `fu.UIManager`. 
The tool consists of two core layers:
1. **Floating Control Panel (`ui_panel.py`):** A dual-view floating UI inside DaVinci Resolve's Color page featuring a **Reference Match** screen and a comprehensive **Grade Panel** screen.
2. **Local Reference Analyzer & LUT/Node Engine (`analyzer.py` & `resolve_bridge.py`):** Analyzes a user-selected reference `.jpg` or `.png` offline using `Pillow` and `NumPy`, generates a matching 3D `.cube` LUT, and drives a standardized master node tree (`CST_IN`, `EXPOSURE`, `BALANCE`, `SHIFTER`, `FILM_LOOK`, `SKIN`, `HALATION`, `BLOOM`, `GRAIN`, `VIGNETTE`, `CST_OUT`) on the active timeline clip.

---

## 2. UI Layout & Two-Screen Flow

### Screen 1: Reference Match View
* **Header:** Panel title, mode toggle (`Back to Grade`), and status indicator.
* **Reference Picker:** File dialog button (`Choose Reference`) supporting `.jpg` and `.png` files, displaying the selected filename.
* **Color Space Transform (CST):**
  * **Input Camera / Brand Dropdown:** `Panasonic`, `Sony`, `ARRI`, `RED`, `Blackmagic`, `Fujifilm`, `Canon`, `Nikon`, `Standard / Rec.709`.
  * **Input Gamma / Gamut Dropdown:** Dynamically updates based on brand (e.g., `V-Log / V-Gamut`, `S-Log3 / S-Gamut3.Cine`, `LogC3 / AWG3`, `Rec.709 / Gamma 2.4`).
* **Match Controls:**
  * `Match Strength` slider (`0%` to `100%`, default `70%`).
  * Checkbox: `Separate facial skin and surroundings` (optional luminance/hue isolation).
  * Checkbox: `Protect skin tones` (default `Checked`).
* **Action Buttons:**
  * `Create Grade` button (displays progress bar `0% -> 100%` while analyzing locally and updating the node graph; also supports optional auto-run upon image selection).
  * `Restore Original` button (resets active clip nodes/LUTs to bypass state).

---

### Screen 2: Grade Panel View (`Node on the Go`)
* **Top Navigation & Profile Bar:**
  * Button to switch to `Reference Match` view.
  * Active `Input` camera and `Profile` (Gamma/Gamut) display/selector.
* **Primary Tone & Color Sliders:**
  * `Exposure` (`-2.00` to `+2.00`, default `0.00`)
  * `Highlight` (`-1.00` to `+1.00`, default `0.00`)
  * `Shadow` (`-1.00` to `+1.00`, default `0.00`)
  * `Contrast` (`-1.00` to `+1.00`, default `0.00`)
  * `Temperature` (`-100` to `+100`, default `0`)
  * `Tint` (`-100` to `+100`, default `0`)
* **Shifter Section (6-Vector Color Adjustment):**
  * Channel Dropdown: `Red`, `Yellow`, `Green`, `Cyan`, `Blue`, `Magenta`.
  * Sub-sliders for the active vector:
    * `Red` shift (`-1.00` to `+1.00`)
    * `Green` shift (`-1.00` to `+1.00`)
    * `Blue` shift (`-1.00` to `+1.00`)
* **Global Color & Look Controls:**
  * `Saturation` (`0.00` to `2.00`, default `1.00`)
  * `Skin Tone` (`-1.00` to `+1.00`, default `0.00`)
  * `Film Look` intensity slider (`0.00` to `1.00`, default `0.00`)
  * Toggle checkboxes: `NR` (Noise Reduction), `Grain`, `Glow` (with intensity slider `0.00` to `1.00`).
* **Collapsible `LAB` Section:**
  * **Halation Lab:** Toggle checkbox + style dropdown (`None`, `35mm Classic`, `Warm Halation`, `Subtle Red`) + `Intensity` slider (`0.00` to `1.00`).
  * **Bloom Lab:** Toggle checkbox + diffusion preset dropdown (`None`, `BLACKMIST`, `BLUEMIST`, `DREAMY`, `HAZY`, `GLOWY`, `SMOKE`, `VIBRANT`, `MYSTICAL`, `PEARL`, `PROMIST`, `SATURN`, `SOFTMIST`, `BLOOM`, `WARMMIST`) + `Intensity` slider (`0.00` to `1.00`).
* **LUT Selector:**
  * Dropdown to pick from custom `.cube` LUTs in the project/user LUT folder (`None` by default).
* **Collapsible `Film Module` Section:**
  * Displays active module count (e.g., `2 on`).
  * **Module Selector Dropdown** + individual `On/Off` checkbox per module:
    * `Compressor`: `White Point` (`0–100`), `Range` (`0–100`), `Soft Clip` (`0.00–1.00`).
    * `Bleach`: `Bypass Amount` (`0.00–1.00`), `Contrast Boost` (`0.00–1.00`).
    * `Black`: `Lift / Fade` (`0.00–1.00`).
    * `Vignette`: `Amount` (`-1.00` to `+1.00`), `Size` (`0–100`), `Softness` (`0–100`).
    * `Grain`: `Size` (`0–100`), `Color` (`0–100`), `Soft` (`0.00–1.00`), `Resolution` (`0–100`).
    * `Grain Tones`: `Shadows`, `Midtones`, `Highlights` (`0–100`).
    * `Film Stock`: Preset selector (`Vision3 250D`, `Vision3 500T`, `Portra 400`, `Ektachrome 100`), `Exposure`, `Print Exposure`, `Couplers`, `Development`.
    * `Film Stock Print`: Print stock emulation toggle & density.
    * `Format` & `Format Gate`: Aspect ratio crop/blanking presets (`16:9`, `1.85:1`, `2.39:1`, `4:3`).
* **Footer & Utility Bar:**
  * `Colour palette` toggle (extracts and displays top 5 dominant swatches from current frame).
  * `Before / After` toggle (bypasses/restores generated grade on the viewer).
  * `Still` button (grabs a gallery still in DaVinci Resolve).
  * `Save Preset` / `Load Preset` (JSON serialization of all slider and module states).
  * `Reset` button + live status bar (e.g., `Exposure +0.18: live`).

---

## 3. Automatic Reference Image Analysis (`analyzer.py`)
1. **Input Processing:** Load the reference `.jpg`/`.png` with `Pillow`, convert to linear/working RGB float arrays in `NumPy`, and downsample to `256x256` for fast offline processing.
2. **Statistical Extraction:**
   * **Tone Curve & Contrast:** Compute luminance percentiles (`5th`, `25th`, `50th`, `75th`, `95th`) to determine shadow lift, midtone gamma, highlight roll-off, and overall contrast ratio.
   * **Split-Toning & Color Balance:** Separate pixels into shadows (`L < 0.25`), midtones (`0.25 <= L <= 0.75`), and highlights (`L > 0.75`), calculating mean `(R, G, B)` chromaticity offsets for each zone.
   * **Saturation & 6-Vector Bias:** Convert to HSV/HSL to measure global saturation and per-sector hue/saturation shifts (`Red`, `Yellow`, `Green`, `Cyan`, `Blue`, `Magenta`).
3. **3D `.cube` LUT Synthesis:**
   * Generate a `33x33x33` RGB identity lattice.
   * Apply the extracted tone curve, split-tone matrices, and 6-vector shifts scaled by `Match Strength` (`0.0` to `1.0`).
   * **Skin-Tone Protection:** Compute a smooth Gaussian weight around standard skin hues (`~15°–45°` in HSV with moderate saturation). When `Protect skin tones` is active, attenuate hue rotation and heavy shadow/highlight color casts proportionally to the skin weight.
   * Export a valid `.cube` file to Resolve's custom LUT directory and return recommended starting values for the UI sliders.

---

## 4. DaVinci Resolve Integration (`resolve_bridge.py`)
* **Connection:** Initialize `DaVinciResolveScript.scriptapp("Resolve")`, access `ProjectManager -> CurrentProject -> CurrentTimeline -> GetCurrentVideoItem()`.
* **Node & LUT Application:**
  * Apply a base `.drx` PowerGrade template (or verify labeled nodes exist on the active clip).
  * Use `timeline_item.SetLUT(node_index, lut_path)` to load the generated `.cube` LUT and `SetNodeEnabled(node_index, bool)` to toggle `LAB` and `Film Module` nodes in real time.
  * Debounce slider drag events (`150ms`) so regenerating the `.cube` LUT or updating node states remains smooth without freezing Resolve's UI thread.

---

## 5. Prompt to Paste into Google Antigravity

```text
Build a complete, modular Python project for DaVinci Resolve Studio (macOS and Windows) based on the architecture in this specification.

Create the following files:
1. `ui_panel.py`: Uses `DaVinciResolveScript` and `bmd.UIDispatcher` (`fu.UIManager`) to render the floating dual-view panel (`Reference Match` and `Grade Panel` / `Node on the Go`) with all exact sections, dropdowns, checkboxes, collapsible `LAB` (Halation Lab & Bloom Lab) and `Film Module` (Compressor, Bleach, Black, Vignette, Grain, Film Stock, Format Gate) controls, `Shifter` 6-vector controls, `Before / After` toggle, `Still` capture, JSON `Save/Load` presets, and debounced live updates.
2. `analyzer.py`: Uses `Pillow` and `NumPy` to analyze a reference `.jpg` or `.png` offline, extract shadow/midtone/highlight color balance, contrast curve, and saturation, apply skin-tone protection masking, and write a valid 33x33x33 `.cube` 3D LUT file plus initial slider state dictionary.
3. `resolve_bridge.py`: Connects to DaVinci Resolve's scripting API to detect the active timeline clip, apply the generated `.cube` LUT to the target node, toggle node states for LAB/Film modules, capture stills, and handle Before/After bypass states cleanly with fallback error messages if Resolve Studio is not running.
4. `README.md`: Step-by-step installation instructions showing where to place the scripts in Resolve's `Scripts/Color` or `Scripts/Utility` directory, required Python packages (`Pillow`, `numpy`), and how to set up the base node labels.
```