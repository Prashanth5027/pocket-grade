"""Fusion UIManager dual-view floating panel for DaVinci Resolve Studio.

Handles Screen 1 (Reference Match) and Screen 2 (Grade Panel / Node on the Go),
integer-to-float slider mapping, 150 ms per-node debouncing, and thread-safe
background image analysis via queue.Queue polled on the UI main thread.
"""

from __future__ import annotations

from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
from typing import Any

# Support direct invocation from DaVinci Resolve's Workspace > Scripts menu
if __package__ is None or __package__ == "":
    _pkg_parent = str(Path(__file__).resolve().parent.parent)
    if _pkg_parent not in sys.path:
        sys.path.insert(0, _pkg_parent)

from resolve_grade_tool.analyzer import (
    AnalysisResult,
    analyze_reference_image,
    extract_palette,
    palette_to_hex,
)
from resolve_grade_tool.cst_data import get_profiles_for_brand
from resolve_grade_tool.resolve_bridge import ResolveBridge, _load_dvr_script_module
from resolve_grade_tool.state import (
    BLOOM_PRESETS,
    CST_BRANDS,
    FILM_MODULE_NAMES,
    FILM_STOCK_PRESETS,
    FORMAT_GATE_ASPECTS,
    HALATION_STYLES,
    SHIFTER_CHANNELS,
    SLIDER_SPECS,
    GradeState,
    format_match_strength,
    load_preset,
    save_preset,
)

DEBOUNCE_INTERVAL_MS = 150
QUEUE_POLL_INTERVAL_MS = 50
DEBOUNCE_TIMER_ID = "PGDebounceTimer"
POLL_TIMER_ID = "PGAnalysisPollTimer"

_SLIDER_TO_NODES: dict[str, set[str]] = {
    "exposure": {"EXPOSURE"},
    "highlight": {"EXPOSURE"},
    "shadow": {"EXPOSURE"},
    "contrast": {"EXPOSURE"},
    "compressor_white_point": {"EXPOSURE"},
    "compressor_range": {"EXPOSURE"},
    "compressor_soft_clip": {"EXPOSURE"},
    "black_lift_fade": {"EXPOSURE"},
    "temperature": {"BALANCE"},
    "tint": {"BALANCE"},
    "saturation": {"BALANCE"},
    "shifter_r": {"SHIFTER"},
    "shifter_g": {"SHIFTER"},
    "shifter_b": {"SHIFTER"},
    "skin_tone": {"SKIN"},
    "film_look": {"FILM_LOOK"},
    "bleach_bypass_amount": {"FILM_LOOK"},
    "bleach_contrast_boost": {"FILM_LOOK"},
    "film_stock_exposure": {"FILM_LOOK"},
    "film_stock_print_exposure": {"FILM_LOOK"},
    "film_stock_couplers": {"FILM_LOOK"},
    "film_stock_development": {"FILM_LOOK"},
    "film_stock_print_density": {"FILM_LOOK"},
    "glow_intensity": {"BLOOM"},
    "halation_intensity": {"HALATION"},
    "bloom_intensity": {"BLOOM"},
    "vignette_amount": {"VIGNETTE"},
    "vignette_size": {"VIGNETTE"},
    "vignette_softness": {"VIGNETTE"},
    "grain_size": {"GRAIN"},
    "grain_color": {"GRAIN"},
    "grain_soft": {"GRAIN"},
    "grain_resolution": {"GRAIN"},
    "grain_tones_shadows": {"GRAIN"},
    "grain_tones_midtones": {"GRAIN"},
    "grain_tones_highlights": {"GRAIN"},
}


def _set_combo_items(combo: Any, items: list[str] | tuple[str, ...], selected: str | None = None) -> None:
    """Populate a UIManager ComboBox safely and select `selected` if present."""
    if combo is None:
        return
    if hasattr(combo, "Clear"):
        combo.Clear()
    if hasattr(combo, "AddItems"):
        combo.AddItems(list(items))
    elif hasattr(combo, "AddItem"):
        for entry in items:
            combo.AddItem(entry)
    if selected and selected in items:
        combo.CurrentIndex = list(items).index(selected)
    elif items:
        combo.CurrentIndex = 0


def _set_widget_visible(widget: Any, visible: bool) -> None:
    """Toggle UIManager widget/group visibility across Fusion versions."""
    if widget is None:
        return
    if hasattr(widget, "Visible"):
        widget.Visible = bool(visible)
    if hasattr(widget, "Hidden"):
        widget.Hidden = not bool(visible)


def _contrast_text_color(rgb: tuple[int, int, int]) -> str:
    luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return "#111111" if luma > 140 else "#F4F4F4"


class PocketGradePanel:
    """Controller and UIManager view builder for PocketGrade."""

    def __init__(
        self,
        ui_manager: Any,
        dispatcher: Any,
        fusion_app: Any | None = None,
        bridge: ResolveBridge | None = None,
        state: GradeState | None = None,
    ) -> None:
        self.ui = ui_manager
        self.disp = dispatcher
        self.fusion = fusion_app
        self.bridge = bridge or ResolveBridge(fusion_app=fusion_app)
        self.state = state or GradeState()

        self.win: Any = None
        self.items: dict[str, Any] = {}
        self.debounce_timer: Any = None
        self.poll_timer: Any = None

        self._dirty_nodes: set[str] = set()
        self._suppress_events: bool = False
        self._before_active: bool = False
        self._palette_visible: bool = False
        self._lab_expanded: bool = False
        self._film_mod_expanded: bool = False
        self._last_swatches: list[tuple[int, int, int]] = []

        self._analysis_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._analysis_running: bool = False

    def build_window(self) -> Any:
        """Construct the dual-screen UIManager window and wire all signal handlers."""
        ui = self.ui
        self.win = self.disp.AddWindow(
            {
                "ID": "PocketGradeWin",
                "WindowTitle": "PocketGrade — Resolve Studio Color Panel",
                "Geometry": [120, 80, 440, 760],
                "Spacing": 6,
            },
            [
                ui.VGroup(
                    {"Spacing": 6},
                    [
                        # Persistent Header
                        ui.HGroup(
                            {"Weight": 0, "Spacing": 6},
                            [
                                ui.Label(
                                    {
                                        "ID": "HeaderTitle",
                                        "Text": "<b>PocketGrade</b>",
                                        "Weight": 1.0,
                                    }
                                ),
                                ui.Label(
                                    {
                                        "ID": "BackendBadge",
                                        "Text": "Backend: Probing...",
                                        "Alignment": {"AlignRight": True},
                                    }
                                ),
                            ],
                        ),
                        # Dual-Screen Stack
                        ui.Stack(
                            {"ID": "MainStack", "CurrentIndex": 0, "Weight": 1.0},
                            [
                                self._build_screen1_match(),
                                self._build_screen2_grade(),
                            ],
                        ),
                        # Palette Strip (toggled from Footer)
                        ui.HGroup(
                            {"ID": "PaletteRow", "Weight": 0, "Spacing": 4, "Visible": False, "Hidden": True},
                            [
                                ui.Label(
                                    {
                                        "ID": f"Swatch{i}",
                                        "Text": " -- ",
                                        "Alignment": {"AlignHCenter": True, "AlignVCenter": True},
                                        "MinimumSize": [72, 26],
                                    }
                                )
                                for i in range(5)
                            ],
                        ),
                        # Footer & Utility Bar
                        ui.HGroup(
                            {"Weight": 0, "Spacing": 4},
                            [
                                ui.Button({"ID": "PaletteBtn", "Text": "Colour palette"}),
                                ui.Button({"ID": "BeforeAfterBtn", "Text": "Before / After"}),
                                ui.Button({"ID": "StillBtn", "Text": "Still"}),
                            ],
                        ),
                        ui.HGroup(
                            {"Weight": 0, "Spacing": 4},
                            [
                                ui.Button({"ID": "SavePresetBtn", "Text": "Save Preset"}),
                                ui.Button({"ID": "LoadPresetBtn", "Text": "Load Preset"}),
                                ui.Button({"ID": "ResetBtn", "Text": "Reset"}),
                                ui.Button({"ID": "ReconnectBtn", "Text": "Connect"}),
                            ],
                        ),
                        ui.Label(
                            {
                                "ID": "StatusLabel",
                                "Text": "Ready",
                                "Weight": 0,
                                "WordWrap": True,
                            }
                        ),
                    ],
                )
            ],
        )
        self.items = self.win.GetItems()
        self._init_timers()
        self._populate_dropdowns()
        self._wire_events()
        self.sync_ui_from_state()
        self.connect_and_probe()
        return self.win

    def _slider_row(
        self,
        slider_id: str,
        label_text: str,
        spec_key: str,
    ) -> Any:
        ui = self.ui
        spec = SLIDER_SPECS[spec_key]
        return ui.HGroup(
            {"Weight": 0, "Spacing": 6},
            [
                ui.Label({"Text": label_text, "Weight": 0.34, "MinimumSize": [110, 20]}),
                ui.Slider(
                    {
                        "ID": slider_id,
                        "Minimum": spec.ui_min,
                        "Maximum": spec.ui_max,
                        "Value": spec.ui_default,
                        "Tracking": True,
                        "Weight": 0.48,
                    }
                ),
                ui.Label(
                    {
                        "ID": f"{slider_id}Val",
                        "Text": spec.format_value(spec.default),
                        "Weight": 0.18,
                        "MinimumSize": [52, 20],
                        "Alignment": {"AlignRight": True},
                    }
                ),
            ],
        )

    def _build_screen1_match(self) -> Any:
        ui = self.ui
        return ui.VGroup(
            {"ID": "Screen1Match", "Spacing": 8},
            [
                ui.HGroup(
                    {"Weight": 0, "Spacing": 6},
                    [
                        ui.Label({"Text": "<b>Reference Match</b>", "Weight": 1.0}),
                        ui.Button({"ID": "BackToGradeBtn", "Text": "Back to Grade"}),
                    ],
                ),
                # Reference Picker
                ui.HGroup(
                    {"Weight": 0, "Spacing": 6},
                    [
                        ui.Button({"ID": "ChooseRefBtn", "Text": "Choose Reference"}),
                        ui.Label({"ID": "RefFileLabel", "Text": "No image selected", "Weight": 1.0}),
                    ],
                ),
                ui.CheckBox(
                    {
                        "ID": "AutoRunChk",
                        "Text": "Auto-run analysis on image select",
                        "Checked": False,
                    }
                ),
                # CST Section
                ui.Label({"Text": "<b>Color Space Transform (Input CST)</b>", "Weight": 0}),
                ui.HGroup(
                    {"Weight": 0, "Spacing": 6},
                    [
                        ui.Label({"Text": "Camera Brand", "Weight": 0.35}),
                        ui.ComboBox({"ID": "MatchBrandCombo", "Weight": 0.65}),
                    ],
                ),
                ui.HGroup(
                    {"Weight": 0, "Spacing": 6},
                    [
                        ui.Label({"Text": "Gamma / Gamut", "Weight": 0.35}),
                        ui.ComboBox({"ID": "MatchProfileCombo", "Weight": 0.65}),
                    ],
                ),
                # Match Controls
                ui.Label({"Text": "<b>Match Controls</b>", "Weight": 0}),
                self._slider_row("MatchStrengthSlider", "Match Strength", "match_strength"),
                ui.CheckBox(
                    {
                        "ID": "SeparateSkinChk",
                        "Text": "Separate facial skin and surroundings",
                        "Checked": False,
                    }
                ),
                ui.CheckBox(
                    {
                        "ID": "ProtectSkinChk",
                        "Text": "Protect skin tones",
                        "Checked": True,
                    }
                ),
                # Action Buttons + Progress
                ui.HGroup(
                    {"Weight": 0, "Spacing": 6},
                    [
                        ui.Button({"ID": "CreateGradeBtn", "Text": "Create Grade"}),
                        ui.Button({"ID": "RestoreOrigBtn", "Text": "Restore Original"}),
                    ],
                ),
                ui.Label(
                    {
                        "ID": "ProgressLabel",
                        "Text": "Idle (0%)",
                        "Weight": 0,
                    }
                ),
                ui.VGap(1),
            ],
        )

    def _build_screen2_grade(self) -> Any:
        ui = self.ui
        return ui.VGroup(
            {"ID": "Screen2Grade", "Spacing": 5},
            [
                # Top Nav & Profile Bar
                ui.HGroup(
                    {"Weight": 0, "Spacing": 6},
                    [
                        ui.Button({"ID": "ToRefMatchBtn", "Text": "Reference Match"}),
                        ui.ComboBox({"ID": "GradeBrandCombo", "Weight": 0.42}),
                        ui.ComboBox({"ID": "GradeProfileCombo", "Weight": 0.58}),
                    ],
                ),
                ui.HGroup(
                    {"Weight": 0, "Spacing": 6},
                    [
                        ui.Label({"Text": "Spatial Backend", "Weight": 0.4}),
                        ui.ComboBox({"ID": "BackendCombo", "Weight": 0.6}),
                    ],
                ),
                # Primary Tone & Color
                ui.Label({"Text": "<b>Primary Tone & Color</b>", "Weight": 0}),
                self._slider_row("ExposureSlider", "Exposure", "exposure"),
                self._slider_row("HighlightSlider", "Highlight", "highlight"),
                self._slider_row("ShadowSlider", "Shadow", "shadow"),
                self._slider_row("ContrastSlider", "Contrast", "contrast"),
                self._slider_row("TempSlider", "Temperature", "temperature"),
                self._slider_row("TintSlider", "Tint", "tint"),
                # Shifter 6-Vector Section
                ui.HGroup(
                    {"Weight": 0, "Spacing": 6},
                    [
                        ui.Label({"Text": "<b>Shifter</b>", "Weight": 0.35}),
                        ui.ComboBox({"ID": "ShifterChannelCombo", "Weight": 0.65}),
                    ],
                ),
                self._slider_row("ShifterRSlider", "Red shift", "shifter_r"),
                self._slider_row("ShifterGSlider", "Green shift", "shifter_g"),
                self._slider_row("ShifterBSlider", "Blue shift", "shifter_b"),
                # Global Color & Look
                ui.Label({"Text": "<b>Global Color & Look</b>", "Weight": 0}),
                self._slider_row("SatSlider", "Saturation", "saturation"),
                self._slider_row("SkinToneSlider", "Skin Tone", "skin_tone"),
                self._slider_row("FilmLookSlider", "Film Look", "film_look"),
                ui.HGroup(
                    {"Weight": 0, "Spacing": 6},
                    [
                        ui.CheckBox({"ID": "NrChk", "Text": "NR"}),
                        ui.CheckBox({"ID": "GrainChk", "Text": "Grain"}),
                        ui.CheckBox({"ID": "GlowChk", "Text": "Glow"}),
                    ],
                ),
                self._slider_row("GlowIntSlider", "Glow Intensity", "glow_intensity"),
                # Custom LUT Selector
                ui.HGroup(
                    {"Weight": 0, "Spacing": 6},
                    [
                        ui.Label({"Text": "Custom LUT", "Weight": 0.35}),
                        ui.ComboBox({"ID": "CustomLutCombo", "Weight": 0.65}),
                    ],
                ),
                # Collapsible LAB Section
                ui.Button({"ID": "LabToggleBtn", "Text": "▸ LAB (0 on)", "Weight": 0}),
                ui.VGroup(
                    {"ID": "LabBody", "Weight": 0, "Spacing": 4, "Visible": False, "Hidden": True},
                    [
                        ui.HGroup(
                            {"Weight": 0, "Spacing": 6},
                            [
                                ui.CheckBox({"ID": "HalationChk", "Text": "Halation Lab"}),
                                ui.ComboBox({"ID": "HalationStyleCombo", "Weight": 1.0}),
                            ],
                        ),
                        self._slider_row("HalationIntSlider", "Halation Int", "halation_intensity"),
                        ui.HGroup(
                            {"Weight": 0, "Spacing": 6},
                            [
                                ui.CheckBox({"ID": "BloomChk", "Text": "Bloom Lab"}),
                                ui.ComboBox({"ID": "BloomPresetCombo", "Weight": 1.0}),
                            ],
                        ),
                        self._slider_row("BloomIntSlider", "Bloom Int", "bloom_intensity"),
                    ],
                ),
                # Collapsible Film Module Section
                ui.Button({"ID": "FilmModToggleBtn", "Text": "▸ Film Module (0 on)", "Weight": 0}),
                ui.VGroup(
                    {"ID": "FilmModBody", "Weight": 0, "Spacing": 4, "Visible": False, "Hidden": True},
                    [
                        ui.HGroup(
                            {"Weight": 0, "Spacing": 6},
                            [
                                ui.Label({"Text": "Module", "Weight": 0.3}),
                                ui.ComboBox({"ID": "FilmModSelectCombo", "Weight": 0.7}),
                            ],
                        ),
                        ui.Stack(
                            {"ID": "FilmModStack", "CurrentIndex": 0, "Weight": 0},
                            [
                                # 0: Compressor
                                ui.VGroup(
                                    [
                                        ui.CheckBox({"ID": "CompEnableChk", "Text": "Enable Compressor"}),
                                        self._slider_row("CompWpSlider", "White Point", "compressor_white_point"),
                                        self._slider_row("CompRangeSlider", "Range", "compressor_range"),
                                        self._slider_row("CompSoftSlider", "Soft Clip", "compressor_soft_clip"),
                                    ]
                                ),
                                # 1: Bleach
                                ui.VGroup(
                                    [
                                        ui.CheckBox({"ID": "BleachEnableChk", "Text": "Enable Bleach"}),
                                        self._slider_row("BleachAmtSlider", "Bypass Amount", "bleach_bypass_amount"),
                                        self._slider_row("BleachContrastSlider", "Contrast Boost", "bleach_contrast_boost"),
                                    ]
                                ),
                                # 2: Black
                                ui.VGroup(
                                    [
                                        ui.CheckBox({"ID": "BlackEnableChk", "Text": "Enable Black"}),
                                        self._slider_row("BlackFadeSlider", "Lift / Fade", "black_lift_fade"),
                                    ]
                                ),
                                # 3: Vignette
                                ui.VGroup(
                                    [
                                        ui.CheckBox({"ID": "VigEnableChk", "Text": "Enable Vignette"}),
                                        self._slider_row("VigAmtSlider", "Amount", "vignette_amount"),
                                        self._slider_row("VigSizeSlider", "Size", "vignette_size"),
                                        self._slider_row("VigSoftSlider", "Softness", "vignette_softness"),
                                    ]
                                ),
                                # 4: Grain
                                ui.VGroup(
                                    [
                                        ui.CheckBox({"ID": "GrainModEnableChk", "Text": "Enable Grain Module"}),
                                        self._slider_row("GrainSizeSlider", "Size", "grain_size"),
                                        self._slider_row("GrainColorSlider", "Color", "grain_color"),
                                        self._slider_row("GrainSoftSlider", "Soft", "grain_soft"),
                                        self._slider_row("GrainResSlider", "Resolution", "grain_resolution"),
                                    ]
                                ),
                                # 5: Grain Tones
                                ui.VGroup(
                                    [
                                        ui.CheckBox({"ID": "GrainTonesEnableChk", "Text": "Enable Grain Tones"}),
                                        self._slider_row("GrainShadSlider", "Shadows", "grain_tones_shadows"),
                                        self._slider_row("GrainMidSlider", "Midtones", "grain_tones_midtones"),
                                        self._slider_row("GrainHighSlider", "Highlights", "grain_tones_highlights"),
                                    ]
                                ),
                                # 6: Film Stock
                                ui.VGroup(
                                    [
                                        ui.CheckBox({"ID": "FilmStockEnableChk", "Text": "Enable Film Stock"}),
                                        ui.ComboBox({"ID": "FilmStockPresetCombo"}),
                                        self._slider_row("FilmStockExpSlider", "Exposure", "film_stock_exposure"),
                                        self._slider_row("FilmStockPrintExpSlider", "Print Exposure", "film_stock_print_exposure"),
                                        self._slider_row("FilmStockCouplersSlider", "Couplers", "film_stock_couplers"),
                                        self._slider_row("FilmStockDevSlider", "Development", "film_stock_development"),
                                    ]
                                ),
                                # 7: Film Stock Print
                                ui.VGroup(
                                    [
                                        ui.CheckBox({"ID": "FilmPrintEnableChk", "Text": "Enable Film Stock Print"}),
                                        self._slider_row("FilmPrintDensitySlider", "Print Density", "film_stock_print_density"),
                                    ]
                                ),
                                # 8: Format & Format Gate
                                ui.VGroup(
                                    [
                                        ui.CheckBox({"ID": "FormatGateEnableChk", "Text": "Enable Format Gate"}),
                                        ui.ComboBox({"ID": "FormatGateCombo"}),
                                    ]
                                ),
                            ],
                        ),
                    ],
                ),
                ui.VGap(1),
            ],
        )

    def _init_timers(self) -> None:
        if hasattr(self.ui, "Timer"):
            self.debounce_timer = self.ui.Timer(
                {"ID": DEBOUNCE_TIMER_ID, "Interval": DEBOUNCE_INTERVAL_MS, "SingleShot": True}
            )
            self.poll_timer = self.ui.Timer(
                {"ID": POLL_TIMER_ID, "Interval": QUEUE_POLL_INTERVAL_MS, "SingleShot": False}
            )
        if hasattr(self.disp, "On"):
            self.disp.On.Timeout = self._on_dispatcher_timeout

    def _populate_dropdowns(self) -> None:
        _set_combo_items(self.items.get("MatchBrandCombo"), CST_BRANDS, self.state.cst_brand)
        _set_combo_items(self.items.get("GradeBrandCombo"), CST_BRANDS, self.state.cst_brand)
        profiles = get_profiles_for_brand(self.state.cst_brand)
        _set_combo_items(self.items.get("MatchProfileCombo"), profiles, self.state.cst_profile)
        _set_combo_items(self.items.get("GradeProfileCombo"), profiles, self.state.cst_profile)

        _set_combo_items(
            self.items.get("BackendCombo"), ("Auto", "Fusion", "DRX"), self.state.backend_preference
        )
        _set_combo_items(
            self.items.get("ShifterChannelCombo"), SHIFTER_CHANNELS, self.state.active_shifter_channel
        )
        _set_combo_items(
            self.items.get("HalationStyleCombo"), HALATION_STYLES, self.state.halation_lab.style
        )
        _set_combo_items(
            self.items.get("BloomPresetCombo"), BLOOM_PRESETS, self.state.bloom_lab.preset
        )
        _set_combo_items(
            self.items.get("FilmModSelectCombo"), FILM_MODULE_NAMES, self.state.active_film_module
        )
        _set_combo_items(
            self.items.get("FilmStockPresetCombo"), FILM_STOCK_PRESETS, self.state.film_stock.preset
        )
        _set_combo_items(
            self.items.get("FormatGateCombo"), FORMAT_GATE_ASPECTS, self.state.format_gate.aspect_ratio
        )
        _set_combo_items(self.items.get("CustomLutCombo"), self.bridge.list_custom_luts(), self.state.custom_lut)

    def _wire_events(self) -> None:
        on = self.win.On

        def _on_close(_ev: Any) -> None:
            if self.debounce_timer is not None:
                self.debounce_timer.Stop()
            if self.poll_timer is not None:
                self.poll_timer.Stop()
            self.bridge.cleanup_session_luts()
            self.disp.ExitLoop()

        on.PocketGradeWin.Close = _on_close

        # Screen navigation
        on.BackToGradeBtn.Clicked = lambda _ev: self.switch_screen(1)
        on.ToRefMatchBtn.Clicked = lambda _ev: self.switch_screen(0)

        # Screen 1 handlers
        on.ChooseRefBtn.Clicked = lambda _ev: self.choose_reference_file()
        on.AutoRunChk.Clicked = lambda _ev: self._on_checkbox("auto_run_on_select", "AutoRunChk")
        on.MatchBrandCombo.CurrentIndexChanged = lambda _ev: self._on_brand_changed("MatchBrandCombo")
        on.GradeBrandCombo.CurrentIndexChanged = lambda _ev: self._on_brand_changed("GradeBrandCombo")
        on.MatchProfileCombo.CurrentIndexChanged = lambda _ev: self._on_profile_changed("MatchProfileCombo")
        on.GradeProfileCombo.CurrentIndexChanged = lambda _ev: self._on_profile_changed("GradeProfileCombo")
        on.BackendCombo.CurrentIndexChanged = lambda _ev: self._on_backend_changed()

        on.MatchStrengthSlider.ValueChanged = lambda _ev: self._on_match_strength_changed()
        on.SeparateSkinChk.Clicked = lambda _ev: self._on_checkbox("separate_skin_and_surroundings", "SeparateSkinChk")
        on.ProtectSkinChk.Clicked = lambda _ev: self._on_protect_skin_changed()
        on.CreateGradeBtn.Clicked = lambda _ev: self.start_reference_analysis()
        on.RestoreOrigBtn.Clicked = lambda _ev: self.restore_original()

        # Screen 2 primary sliders
        slider_bindings = [
            ("ExposureSlider", "exposure", "Exposure"),
            ("HighlightSlider", "highlight", "Highlight"),
            ("ShadowSlider", "shadow", "Shadow"),
            ("ContrastSlider", "contrast", "Contrast"),
            ("TempSlider", "temperature", "Temperature"),
            ("TintSlider", "tint", "Tint"),
            ("SatSlider", "saturation", "Saturation"),
            ("SkinToneSlider", "skin_tone", "Skin Tone"),
            ("FilmLookSlider", "film_look", "Film Look"),
            ("GlowIntSlider", "glow_intensity", "Glow"),
        ]
        for slider_id, attr, label in slider_bindings:
            setattr(
                getattr(on, slider_id),
                "ValueChanged",
                lambda _ev, sid=slider_id, a=attr, lbl=label: self._on_primary_slider(sid, a, lbl),
            )

        # Shifter
        on.ShifterChannelCombo.CurrentIndexChanged = lambda _ev: self._on_shifter_channel_changed()
        on.ShifterRSlider.ValueChanged = lambda _ev: self._on_shifter_slider("r", "ShifterRSlider")
        on.ShifterGSlider.ValueChanged = lambda _ev: self._on_shifter_slider("g", "ShifterGSlider")
        on.ShifterBSlider.ValueChanged = lambda _ev: self._on_shifter_slider("b", "ShifterBSlider")

        # Global toggles + Custom LUT
        on.NrChk.Clicked = lambda _ev: self._on_spatial_toggle("nr_enabled", "NrChk", "NR")
        on.GrainChk.Clicked = lambda _ev: self._on_spatial_toggle("grain_enabled", "GrainChk", "GRAIN")
        on.GlowChk.Clicked = lambda _ev: self._on_spatial_toggle("glow_enabled", "GlowChk", "BLOOM")
        on.CustomLutCombo.CurrentIndexChanged = lambda _ev: self._on_custom_lut_changed()

        # Collapsible headers
        on.LabToggleBtn.Clicked = lambda _ev: self.toggle_lab_section()
        on.FilmModToggleBtn.Clicked = lambda _ev: self.toggle_film_module_section()

        # LAB controls
        on.HalationChk.Clicked = lambda _ev: self._on_lab_changed("HALATION")
        on.HalationStyleCombo.CurrentIndexChanged = lambda _ev: self._on_lab_changed("HALATION")
        on.HalationIntSlider.ValueChanged = lambda _ev: self._on_lab_slider("HalationIntSlider", "halation", "HALATION")
        on.BloomChk.Clicked = lambda _ev: self._on_lab_changed("BLOOM")
        on.BloomPresetCombo.CurrentIndexChanged = lambda _ev: self._on_lab_changed("BLOOM")
        on.BloomIntSlider.ValueChanged = lambda _ev: self._on_lab_slider("BloomIntSlider", "bloom", "BLOOM")

        # Film Module selector & controls
        on.FilmModSelectCombo.CurrentIndexChanged = lambda _ev: self._on_film_module_selected()
        self._wire_film_module_events(on)

        # Footer utilities
        on.PaletteBtn.Clicked = lambda _ev: self.toggle_palette()
        on.BeforeAfterBtn.Clicked = lambda _ev: self.toggle_before_after()
        on.StillBtn.Clicked = lambda _ev: self.grab_still()
        on.SavePresetBtn.Clicked = lambda _ev: self.save_preset_dialog()
        on.LoadPresetBtn.Clicked = lambda _ev: self.load_preset_dialog()
        on.ResetBtn.Clicked = lambda _ev: self.reset_grade()
        on.ReconnectBtn.Clicked = lambda _ev: self.connect_and_probe()

    def _wire_film_module_events(self, on: Any) -> None:
        on.CompEnableChk.Clicked = lambda _ev: self._on_sub_flag(self.state.compressor, "CompEnableChk", {"EXPOSURE"})
        on.CompWpSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.compressor, "white_point", "CompWpSlider", "compressor_white_point", {"EXPOSURE"})
        on.CompRangeSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.compressor, "range_val", "CompRangeSlider", "compressor_range", {"EXPOSURE"})
        on.CompSoftSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.compressor, "soft_clip", "CompSoftSlider", "compressor_soft_clip", {"EXPOSURE"})

        on.BleachEnableChk.Clicked = lambda _ev: self._on_sub_flag(self.state.bleach, "BleachEnableChk", {"FILM_LOOK"})
        on.BleachAmtSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.bleach, "bypass_amount", "BleachAmtSlider", "bleach_bypass_amount", {"FILM_LOOK"})
        on.BleachContrastSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.bleach, "contrast_boost", "BleachContrastSlider", "bleach_contrast_boost", {"FILM_LOOK"})

        on.BlackEnableChk.Clicked = lambda _ev: self._on_sub_flag(self.state.black, "BlackEnableChk", {"EXPOSURE"})
        on.BlackFadeSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.black, "lift_fade", "BlackFadeSlider", "black_lift_fade", {"EXPOSURE"})

        on.VigEnableChk.Clicked = lambda _ev: self._on_sub_flag(self.state.vignette, "VigEnableChk", {"VIGNETTE"})
        on.VigAmtSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.vignette, "amount", "VigAmtSlider", "vignette_amount", {"VIGNETTE"})
        on.VigSizeSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.vignette, "size", "VigSizeSlider", "vignette_size", {"VIGNETTE"})
        on.VigSoftSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.vignette, "softness", "VigSoftSlider", "vignette_softness", {"VIGNETTE"})

        on.GrainModEnableChk.Clicked = lambda _ev: self._on_sub_flag(self.state.grain_module, "GrainModEnableChk", {"GRAIN"})
        on.GrainSizeSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.grain_module, "size", "GrainSizeSlider", "grain_size", {"GRAIN"})
        on.GrainColorSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.grain_module, "color", "GrainColorSlider", "grain_color", {"GRAIN"})
        on.GrainSoftSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.grain_module, "soft", "GrainSoftSlider", "grain_soft", {"GRAIN"})
        on.GrainResSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.grain_module, "resolution", "GrainResSlider", "grain_resolution", {"GRAIN"})

        on.GrainTonesEnableChk.Clicked = lambda _ev: self._on_sub_flag(self.state.grain_tones, "GrainTonesEnableChk", {"GRAIN"})
        on.GrainShadSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.grain_tones, "shadows", "GrainShadSlider", "grain_tones_shadows", {"GRAIN"})
        on.GrainMidSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.grain_tones, "midtones", "GrainMidSlider", "grain_tones_midtones", {"GRAIN"})
        on.GrainHighSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.grain_tones, "highlights", "GrainHighSlider", "grain_tones_highlights", {"GRAIN"})

        on.FilmStockEnableChk.Clicked = lambda _ev: self._on_sub_flag(self.state.film_stock, "FilmStockEnableChk", {"FILM_LOOK"})
        on.FilmStockPresetCombo.CurrentIndexChanged = lambda _ev: self._on_film_stock_preset()
        on.FilmStockExpSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.film_stock, "exposure", "FilmStockExpSlider", "film_stock_exposure", {"FILM_LOOK"})
        on.FilmStockPrintExpSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.film_stock, "print_exposure", "FilmStockPrintExpSlider", "film_stock_print_exposure", {"FILM_LOOK"})
        on.FilmStockCouplersSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.film_stock, "couplers", "FilmStockCouplersSlider", "film_stock_couplers", {"FILM_LOOK"})
        on.FilmStockDevSlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.film_stock, "development", "FilmStockDevSlider", "film_stock_development", {"FILM_LOOK"})

        on.FilmPrintEnableChk.Clicked = lambda _ev: self._on_sub_flag(self.state.film_stock_print, "FilmPrintEnableChk", {"FILM_LOOK"})
        on.FilmPrintDensitySlider.ValueChanged = lambda _ev: self._on_sub_slider(self.state.film_stock_print, "density", "FilmPrintDensitySlider", "film_stock_print_density", {"FILM_LOOK"})

        on.FormatGateEnableChk.Clicked = lambda _ev: self._on_sub_flag(self.state.format_gate, "FormatGateEnableChk", {"FORMAT_GATE"})
        on.FormatGateCombo.CurrentIndexChanged = lambda _ev: self._on_format_gate_aspect()

    def connect_and_probe(self) -> None:
        """Connect to Resolve and update status bar + backend badge."""
        res = self.bridge.connect(backend_preference=self.state.backend_preference)
        badge = f"Backend: {self.bridge.active_backend_name}"
        if "BackendBadge" in self.items:
            self.items["BackendBadge"].Text = badge
        self.set_status(res.message)

    def set_status(self, message: str) -> None:
        """Update bottom status bar text."""
        if "StatusLabel" in self.items:
            self.items["StatusLabel"].Text = message

    def switch_screen(self, index: int) -> None:
        """Switch MainStack between Screen 1 (0 = Reference Match) and Screen 2 (1 = Grade Panel)."""
        if "MainStack" in self.items:
            self.items["MainStack"].CurrentIndex = int(index)

    def toggle_lab_section(self) -> None:
        """Expand or collapse the LAB section."""
        self._lab_expanded = not self._lab_expanded
        _set_widget_visible(self.items.get("LabBody"), self._lab_expanded)
        self._refresh_section_headers()

    def toggle_film_module_section(self) -> None:
        """Expand or collapse the Film Module section."""
        self._film_mod_expanded = not self._film_mod_expanded
        _set_widget_visible(self.items.get("FilmModBody"), self._film_mod_expanded)
        self._refresh_section_headers()

    def _refresh_section_headers(self) -> None:
        lab_arrow = "▾" if self._lab_expanded else "▸"
        fm_arrow = "▾" if self._film_mod_expanded else "▸"
        if "LabToggleBtn" in self.items:
            self.items["LabToggleBtn"].Text = f"{lab_arrow} LAB ({self.state.active_lab_count()} on)"
        if "FilmModToggleBtn" in self.items:
            self.items["FilmModToggleBtn"].Text = (
                f"{fm_arrow} Film Module ({self.state.active_film_module_count()} on)"
            )

    def _schedule_node_update(self, nodes: set[str], status_hint: str | None = None) -> None:
        self._dirty_nodes.update(nodes)
        if status_hint:
            self.set_status(f"Backend: {self.bridge.active_backend_name} | {status_hint}")
        if self.debounce_timer is not None:
            self.debounce_timer.Stop()
            self.debounce_timer.Start()
        else:
            self.flush_pending_updates()

    def flush_pending_updates(self) -> None:
        """Push dirty nodes to ResolveBridge immediately (invoked by 150 ms debounce timer)."""
        if not self._dirty_nodes:
            return
        dirty = set(self._dirty_nodes)
        self._dirty_nodes.clear()
        res = self.bridge.apply_nodes(self.state, dirty_nodes=dirty)
        self.set_status(f"Backend: {self.bridge.active_backend_name} | {res.message}")

    def _on_dispatcher_timeout(self, ev: dict[str, Any]) -> None:
        who = ev.get("who") if isinstance(ev, dict) else getattr(ev, "who", None)
        if who == DEBOUNCE_TIMER_ID:
            self.flush_pending_updates()
        elif who == POLL_TIMER_ID:
            self.poll_analysis_queue()

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _on_checkbox(self, attr: str, chk_id: str) -> None:
        if self._suppress_events:
            return
        setattr(self.state, attr, bool(self.items[chk_id].Checked))

    def _on_protect_skin_changed(self) -> None:
        if self._suppress_events:
            return
        self.state.protect_skin_tones = bool(self.items["ProtectSkinChk"].Checked)
        self._schedule_node_update({"BALANCE", "SHIFTER", "SKIN"}, "Skin protection updated")

    def _on_brand_changed(self, combo_id: str) -> None:
        if self._suppress_events:
            return
        idx = int(self.items[combo_id].CurrentIndex)
        brand = CST_BRANDS[max(0, min(len(CST_BRANDS) - 1, idx))]
        self.state.cst_brand = brand
        profiles = get_profiles_for_brand(brand)
        self.state.cst_profile = profiles[0]
        self._suppress_events = True
        try:
            _set_combo_items(self.items.get("MatchBrandCombo"), CST_BRANDS, brand)
            _set_combo_items(self.items.get("GradeBrandCombo"), CST_BRANDS, brand)
            _set_combo_items(self.items.get("MatchProfileCombo"), profiles, self.state.cst_profile)
            _set_combo_items(self.items.get("GradeProfileCombo"), profiles, self.state.cst_profile)
        finally:
            self._suppress_events = False
        self._schedule_node_update({"CST_IN"}, f"CST {brand} / {self.state.cst_profile}")

    def _on_profile_changed(self, combo_id: str) -> None:
        if self._suppress_events:
            return
        profiles = get_profiles_for_brand(self.state.cst_brand)
        idx = int(self.items[combo_id].CurrentIndex)
        prof = profiles[max(0, min(len(profiles) - 1, idx))]
        self.state.cst_profile = prof
        self._suppress_events = True
        try:
            _set_combo_items(self.items.get("MatchProfileCombo"), profiles, prof)
            _set_combo_items(self.items.get("GradeProfileCombo"), profiles, prof)
        finally:
            self._suppress_events = False
        self._schedule_node_update({"CST_IN"}, f"CST {self.state.cst_brand} / {prof}")

    def _on_backend_changed(self) -> None:
        if self._suppress_events:
            return
        options = ("Auto", "Fusion", "DRX")
        idx = int(self.items["BackendCombo"].CurrentIndex)
        pref = options[max(0, min(len(options) - 1, idx))]
        self.state.backend_preference = pref
        res = self.bridge.set_backend_preference(pref)
        if "BackendBadge" in self.items:
            self.items["BackendBadge"].Text = f"Backend: {self.bridge.active_backend_name}"
        self.set_status(res.message)
        self._schedule_node_update({"HALATION", "BLOOM", "GRAIN", "VIGNETTE", "NR"})

    def _on_match_strength_changed(self) -> None:
        if self._suppress_events:
            return
        val = SLIDER_SPECS["match_strength"].from_ui_int(int(self.items["MatchStrengthSlider"].Value))
        self.state.match_strength = val
        self.items["MatchStrengthSliderVal"].Text = format_match_strength(val)

    def _on_primary_slider(self, slider_id: str, attr: str, label: str) -> None:
        if self._suppress_events:
            return
        spec = SLIDER_SPECS[attr]
        val = spec.from_ui_int(int(self.items[slider_id].Value))
        setattr(self.state, attr, val)
        self.items[f"{slider_id}Val"].Text = spec.format_value(val)
        nodes = _SLIDER_TO_NODES.get(attr, {"EXPOSURE"})
        self._schedule_node_update(nodes, f"{label} {spec.format_value(val)}: pending")

    def _on_shifter_channel_changed(self) -> None:
        if self._suppress_events:
            return
        idx = int(self.items["ShifterChannelCombo"].CurrentIndex)
        ch = SHIFTER_CHANNELS[max(0, min(len(SHIFTER_CHANNELS) - 1, idx))]
        self.state.active_shifter_channel = ch
        self._sync_shifter_sliders()

    def _sync_shifter_sliders(self) -> None:
        vec = self.state.shifter_vectors[self.state.active_shifter_channel]
        self._suppress_events = True
        try:
            for sid, skey, val in (
                ("ShifterRSlider", "shifter_r", vec.r),
                ("ShifterGSlider", "shifter_g", vec.g),
                ("ShifterBSlider", "shifter_b", vec.b),
            ):
                spec = SLIDER_SPECS[skey]
                self.items[sid].Value = spec.to_ui_int(val)
                self.items[f"{sid}Val"].Text = spec.format_value(val)
        finally:
            self._suppress_events = False

    def _on_shifter_slider(self, comp: str, slider_id: str) -> None:
        if self._suppress_events:
            return
        spec = SLIDER_SPECS[f"shifter_{comp}"]
        val = spec.from_ui_int(int(self.items[slider_id].Value))
        vec = self.state.shifter_vectors[self.state.active_shifter_channel]
        setattr(vec, comp, val)
        self.items[f"{slider_id}Val"].Text = spec.format_value(val)
        self._schedule_node_update(
            {"SHIFTER"},
            f"Shifter {self.state.active_shifter_channel}.{comp.upper()} {spec.format_value(val)}",
        )

    def _on_spatial_toggle(self, attr: str, chk_id: str, node: str) -> None:
        if self._suppress_events:
            return
        setattr(self.state, attr, bool(self.items[chk_id].Checked))
        self._schedule_node_update({node}, f"{node} toggled")

    def _on_custom_lut_changed(self) -> None:
        if self._suppress_events:
            return
        luts = self.bridge.list_custom_luts()
        idx = int(self.items["CustomLutCombo"].CurrentIndex)
        self.state.custom_lut = luts[max(0, min(len(luts) - 1, idx))]
        self._schedule_node_update({"FILM_LOOK"}, f"Custom LUT: {self.state.custom_lut}")

    def _on_lab_changed(self, node: str) -> None:
        if self._suppress_events:
            return
        self.state.halation_lab.enabled = bool(self.items["HalationChk"].Checked)
        h_idx = int(self.items["HalationStyleCombo"].CurrentIndex)
        self.state.halation_lab.style = HALATION_STYLES[max(0, min(len(HALATION_STYLES) - 1, h_idx))]

        self.state.bloom_lab.enabled = bool(self.items["BloomChk"].Checked)
        b_idx = int(self.items["BloomPresetCombo"].CurrentIndex)
        self.state.bloom_lab.preset = BLOOM_PRESETS[max(0, min(len(BLOOM_PRESETS) - 1, b_idx))]

        self._refresh_section_headers()
        self._schedule_node_update({node}, f"LAB {node} updated")

    def _on_lab_slider(self, slider_id: str, kind: str, node: str) -> None:
        if self._suppress_events:
            return
        skey = f"{kind}_intensity"
        spec = SLIDER_SPECS[skey]
        val = spec.from_ui_int(int(self.items[slider_id].Value))
        if kind == "halation":
            self.state.halation_lab.intensity = val
        else:
            self.state.bloom_lab.intensity = val
        self.items[f"{slider_id}Val"].Text = spec.format_value(val)
        self._schedule_node_update({node}, f"{kind.title()} {spec.format_value(val)}")

    def _on_film_module_selected(self) -> None:
        if self._suppress_events:
            return
        idx = int(self.items["FilmModSelectCombo"].CurrentIndex)
        idx = max(0, min(len(FILM_MODULE_NAMES) - 1, idx))
        self.state.active_film_module = FILM_MODULE_NAMES[idx]
        self.items["FilmModStack"].CurrentIndex = idx

    def _on_sub_flag(self, sub_obj: Any, chk_id: str, nodes: set[str]) -> None:
        if self._suppress_events:
            return
        sub_obj.enabled = bool(self.items[chk_id].Checked)
        self._refresh_section_headers()
        self._schedule_node_update(nodes, f"{self.state.active_film_module} toggled")

    def _on_sub_slider(
        self, sub_obj: Any, attr: str, slider_id: str, spec_key: str, nodes: set[str]
    ) -> None:
        if self._suppress_events:
            return
        spec = SLIDER_SPECS[spec_key]
        val = spec.from_ui_int(int(self.items[slider_id].Value))
        setattr(sub_obj, attr, val)
        self.items[f"{slider_id}Val"].Text = spec.format_value(val)
        self._schedule_node_update(nodes, f"{attr} {spec.format_value(val)}")

    def _on_film_stock_preset(self) -> None:
        if self._suppress_events:
            return
        idx = int(self.items["FilmStockPresetCombo"].CurrentIndex)
        self.state.film_stock.preset = FILM_STOCK_PRESETS[max(0, min(len(FILM_STOCK_PRESETS) - 1, idx))]
        self._schedule_node_update({"FILM_LOOK"}, f"Film Stock: {self.state.film_stock.preset}")

    def _on_format_gate_aspect(self) -> None:
        if self._suppress_events:
            return
        idx = int(self.items["FormatGateCombo"].CurrentIndex)
        self.state.format_gate.aspect_ratio = FORMAT_GATE_ASPECTS[
            max(0, min(len(FORMAT_GATE_ASPECTS) - 1, idx))
        ]
        self._schedule_node_update({"FORMAT_GATE"}, f"Format Gate: {self.state.format_gate.aspect_ratio}")

    # ------------------------------------------------------------------
    # Actions: Reference Analysis Worker, Presets, Before/After, Still, Palette
    # ------------------------------------------------------------------

    def choose_reference_file(self) -> None:
        """Open native Fusion file picker for .jpg/.png reference image."""
        chosen = None
        if self.fusion is not None and hasattr(self.fusion, "RequestFile"):
            chosen = self.fusion.RequestFile("", "", {"FReqS_Title": "Choose Reference Image"})
        if chosen:
            path_str = str(chosen)
            self.state.reference_path = path_str
            self.items["RefFileLabel"].Text = Path(path_str).name
            self.set_status(f"Selected reference: {Path(path_str).name}")
            if self.state.auto_run_on_select:
                self.start_reference_analysis()

    def start_reference_analysis(self) -> None:
        """Run offline Pillow+NumPy analysis on a worker thread and poll via queue."""
        if not self.state.reference_path:
            self.set_status("Select a .jpg or .png reference image first.")
            return
        if self._analysis_running:
            self.set_status("Reference analysis already in progress...")
            return

        self._analysis_running = True
        self.items["ProgressLabel"].Text = "Analyzing (0%)"
        if self.poll_timer is not None:
            self.poll_timer.Start()

        ref_path = self.state.reference_path
        strength = self.state.match_strength
        protect = self.state.protect_skin_tones
        separate = self.state.separate_skin_and_surroundings

        def _worker() -> None:
            try:
                result = analyze_reference_image(
                    image_path=ref_path,
                    match_strength=strength,
                    protect_skin_tones=protect,
                    separate_skin_and_surroundings=separate,
                    progress_cb=lambda pct, msg: self._analysis_queue.put(("progress", (pct, msg))),
                )
                self._analysis_queue.put(("done", result))
            except Exception as exc:
                self._analysis_queue.put(("error", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    def poll_analysis_queue(self) -> bool:
        """Drain background analysis events on the main UI thread."""
        handled_final = False
        while True:
            try:
                kind, payload = self._analysis_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "progress":
                pct, msg = payload
                if "ProgressLabel" in self.items:
                    self.items["ProgressLabel"].Text = f"{msg} ({pct}%)"
            elif kind == "done":
                self._analysis_running = False
                handled_final = True
                if self.poll_timer is not None:
                    self.poll_timer.Stop()
                result: AnalysisResult = payload
                self.state = result.apply_to_state(self.state)
                self._last_swatches = result.palette
                self.sync_ui_from_state()
                self._render_palette_swatches(result.palette)
                if "ProgressLabel" in self.items:
                    self.items["ProgressLabel"].Text = "Complete (100%)"
                apply_res = self.bridge.apply_nodes(
                    self.state,
                    dirty_nodes={"CST_IN", "EXPOSURE", "BALANCE", "SHIFTER", "FILM_LOOK", "SKIN", "CST_OUT"},
                )
                self.set_status(f"Match applied | {apply_res.message}")
            elif kind == "error":
                self._analysis_running = False
                handled_final = True
                if self.poll_timer is not None:
                    self.poll_timer.Stop()
                if "ProgressLabel" in self.items:
                    self.items["ProgressLabel"].Text = "Error"
                self.set_status(f"Analysis failed: {payload}")
        return handled_final

    def toggle_before_after(self) -> None:
        """Toggle Before/After grade bypass state."""
        self._before_active = not self._before_active
        res = self.bridge.toggle_before_after(self._before_active, self.state)
        if "BeforeAfterBtn" in self.items:
            self.items["BeforeAfterBtn"].Text = "Viewing: Before" if self._before_active else "Before / After"
        self.set_status(res.message)

    def restore_original(self) -> None:
        """Reset clip nodes/LUTs to neutral bypass state while preserving labels."""
        self._before_active = False
        res = self.bridge.restore_original(self.state)
        self.sync_ui_from_state()
        self.set_status(res.message)

    def reset_grade(self) -> None:
        """Reset all sliders/modules in GradeState and push neutral grade."""
        self._before_active = False
        self.state.reset_grade(preserve_cst=True)
        self.sync_ui_from_state()
        res = self.bridge.apply_nodes(self.state)
        self.set_status(f"Reset grade | {res.message}")

    def grab_still(self) -> None:
        """Capture Gallery Still in DaVinci Resolve."""
        res = self.bridge.grab_still()
        self.set_status(res.message)

    def toggle_palette(self) -> None:
        """Extract and toggle display of top-5 dominant swatches from current frame."""
        self._palette_visible = not self._palette_visible
        _set_widget_visible(self.items.get("PaletteRow"), self._palette_visible)
        if not self._palette_visible:
            return
        cap = self.bridge.capture_current_frame_rgb()
        if cap.ok:
            swatches = extract_palette(cap.data["rgb"], k=5)
            self._last_swatches = swatches
            self._render_palette_swatches(swatches)
            self.set_status(f"Palette: {' '.join(palette_to_hex(swatches))}")
        elif self._last_swatches:
            self._render_palette_swatches(self._last_swatches)
            self.set_status(f"Palette (ref): {' '.join(palette_to_hex(self._last_swatches))}")
        else:
            self.set_status(cap.message)

    def _render_palette_swatches(self, swatches: list[tuple[int, int, int]]) -> None:
        hex_codes = palette_to_hex(swatches)
        for i in range(5):
            lbl = self.items.get(f"Swatch{i}")
            if lbl is None:
                continue
            if i < len(swatches):
                hx = hex_codes[i]
                fg = _contrast_text_color(swatches[i])
                lbl.Text = hx
                if hasattr(lbl, "StyleSheet"):
                    lbl.StyleSheet = (
                        f"background-color: {hx}; color: {fg}; padding: 3px; border-radius: 3px;"
                    )

    def save_preset_dialog(self) -> None:
        """Prompt user for preset JSON path and write atomically."""
        if self.fusion is None or not hasattr(self.fusion, "RequestFile"):
            self.set_status("Save Preset dialog unavailable without Fusion UI.")
            return
        chosen = self.fusion.RequestFile(
            "",
            "pocket_grade_preset.json",
            {"FReqB_Saving": True, "FReqS_Title": "Save PocketGrade Preset"},
        )
        if chosen:
            path = save_preset(self.state, str(chosen))
            self.set_status(f"Saved preset: {path.name}")

    def load_preset_dialog(self) -> None:
        """Prompt user for preset JSON file, load tolerantly, and apply to clip."""
        if self.fusion is None or not hasattr(self.fusion, "RequestFile"):
            self.set_status("Load Preset dialog unavailable without Fusion UI.")
            return
        chosen = self.fusion.RequestFile(
            "", "", {"FReqS_Title": "Load PocketGrade Preset"}
        )
        if not chosen:
            return
        try:
            loaded = load_preset(str(chosen))
            self.state = loaded
            self.sync_ui_from_state()
            res = self.bridge.apply_nodes(self.state)
            self.set_status(f"Loaded preset {Path(str(chosen)).name} | {res.message}")
        except Exception as exc:
            self.set_status(f"Failed loading preset: {exc}")

    def sync_ui_from_state(self) -> None:
        """Synchronize every UI widget from `self.state` without triggering change loops."""
        self._suppress_events = True
        try:
            if "RefFileLabel" in self.items:
                self.items["RefFileLabel"].Text = (
                    Path(self.state.reference_path).name
                    if self.state.reference_path
                    else "No image selected"
                )
            if "AutoRunChk" in self.items:
                self.items["AutoRunChk"].Checked = self.state.auto_run_on_select
            if "SeparateSkinChk" in self.items:
                self.items["SeparateSkinChk"].Checked = self.state.separate_skin_and_surroundings
            if "ProtectSkinChk" in self.items:
                self.items["ProtectSkinChk"].Checked = self.state.protect_skin_tones

            profiles = get_profiles_for_brand(self.state.cst_brand)
            _set_combo_items(self.items.get("MatchBrandCombo"), CST_BRANDS, self.state.cst_brand)
            _set_combo_items(self.items.get("GradeBrandCombo"), CST_BRANDS, self.state.cst_brand)
            _set_combo_items(self.items.get("MatchProfileCombo"), profiles, self.state.cst_profile)
            _set_combo_items(self.items.get("GradeProfileCombo"), profiles, self.state.cst_profile)
            _set_combo_items(
                self.items.get("BackendCombo"),
                ("Auto", "Fusion", "DRX"),
                self.state.backend_preference,
            )

            # All simple scalar sliders
            scalar_map = [
                ("MatchStrengthSlider", "match_strength", self.state.match_strength),
                ("ExposureSlider", "exposure", self.state.exposure),
                ("HighlightSlider", "highlight", self.state.highlight),
                ("ShadowSlider", "shadow", self.state.shadow),
                ("ContrastSlider", "contrast", self.state.contrast),
                ("TempSlider", "temperature", self.state.temperature),
                ("TintSlider", "tint", self.state.tint),
                ("SatSlider", "saturation", self.state.saturation),
                ("SkinToneSlider", "skin_tone", self.state.skin_tone),
                ("FilmLookSlider", "film_look", self.state.film_look),
                ("GlowIntSlider", "glow_intensity", self.state.glow_intensity),
                ("HalationIntSlider", "halation_intensity", self.state.halation_lab.intensity),
                ("BloomIntSlider", "bloom_intensity", self.state.bloom_lab.intensity),
                ("CompWpSlider", "compressor_white_point", self.state.compressor.white_point),
                ("CompRangeSlider", "compressor_range", self.state.compressor.range_val),
                ("CompSoftSlider", "compressor_soft_clip", self.state.compressor.soft_clip),
                ("BleachAmtSlider", "bleach_bypass_amount", self.state.bleach.bypass_amount),
                ("BleachContrastSlider", "bleach_contrast_boost", self.state.bleach.contrast_boost),
                ("BlackFadeSlider", "black_lift_fade", self.state.black.lift_fade),
                ("VigAmtSlider", "vignette_amount", self.state.vignette.amount),
                ("VigSizeSlider", "vignette_size", self.state.vignette.size),
                ("VigSoftSlider", "vignette_softness", self.state.vignette.softness),
                ("GrainSizeSlider", "grain_size", self.state.grain_module.size),
                ("GrainColorSlider", "grain_color", self.state.grain_module.color),
                ("GrainSoftSlider", "grain_soft", self.state.grain_module.soft),
                ("GrainResSlider", "grain_resolution", self.state.grain_module.resolution),
                ("GrainShadSlider", "grain_tones_shadows", self.state.grain_tones.shadows),
                ("GrainMidSlider", "grain_tones_midtones", self.state.grain_tones.midtones),
                ("GrainHighSlider", "grain_tones_highlights", self.state.grain_tones.highlights),
                ("FilmStockExpSlider", "film_stock_exposure", self.state.film_stock.exposure),
                ("FilmStockPrintExpSlider", "film_stock_print_exposure", self.state.film_stock.print_exposure),
                ("FilmStockCouplersSlider", "film_stock_couplers", self.state.film_stock.couplers),
                ("FilmStockDevSlider", "film_stock_development", self.state.film_stock.development),
                ("FilmPrintDensitySlider", "film_stock_print_density", self.state.film_stock_print.density),
            ]
            for sid, skey, val in scalar_map:
                if sid in self.items:
                    spec = SLIDER_SPECS[skey]
                    self.items[sid].Value = spec.to_ui_int(val)
                    self.items[f"{sid}Val"].Text = (
                        format_match_strength(val)
                        if skey == "match_strength"
                        else spec.format_value(val)
                    )

            # Checkboxes
            chk_map = [
                ("NrChk", self.state.nr_enabled),
                ("GrainChk", self.state.grain_enabled),
                ("GlowChk", self.state.glow_enabled),
                ("HalationChk", self.state.halation_lab.enabled),
                ("BloomChk", self.state.bloom_lab.enabled),
                ("CompEnableChk", self.state.compressor.enabled),
                ("BleachEnableChk", self.state.bleach.enabled),
                ("BlackEnableChk", self.state.black.enabled),
                ("VigEnableChk", self.state.vignette.enabled),
                ("GrainModEnableChk", self.state.grain_module.enabled),
                ("GrainTonesEnableChk", self.state.grain_tones.enabled),
                ("FilmStockEnableChk", self.state.film_stock.enabled),
                ("FilmPrintEnableChk", self.state.film_stock_print.enabled),
                ("FormatGateEnableChk", self.state.format_gate.enabled),
            ]
            for cid, val in chk_map:
                if cid in self.items:
                    self.items[cid].Checked = bool(val)

            _set_combo_items(
                self.items.get("ShifterChannelCombo"),
                SHIFTER_CHANNELS,
                self.state.active_shifter_channel,
            )
            _set_combo_items(
                self.items.get("HalationStyleCombo"),
                HALATION_STYLES,
                self.state.halation_lab.style,
            )
            _set_combo_items(
                self.items.get("BloomPresetCombo"),
                BLOOM_PRESETS,
                self.state.bloom_lab.preset,
            )
            _set_combo_items(
                self.items.get("FilmModSelectCombo"),
                FILM_MODULE_NAMES,
                self.state.active_film_module,
            )
            if "FilmModStack" in self.items and self.state.active_film_module in FILM_MODULE_NAMES:
                self.items["FilmModStack"].CurrentIndex = FILM_MODULE_NAMES.index(
                    self.state.active_film_module
                )
            _set_combo_items(
                self.items.get("FilmStockPresetCombo"),
                FILM_STOCK_PRESETS,
                self.state.film_stock.preset,
            )
            _set_combo_items(
                self.items.get("FormatGateCombo"),
                FORMAT_GATE_ASPECTS,
                self.state.format_gate.aspect_ratio,
            )
            if "BeforeAfterBtn" in self.items:
                self.items["BeforeAfterBtn"].Text = (
                    "Viewing: Before" if self._before_active else "Before / After"
                )
            self._refresh_section_headers()
        finally:
            self._suppress_events = False
        self._sync_shifter_sliders()


def _find_python_gui_executable() -> str | None:
    """Locate a standalone Python executable (never Resolve.exe) for spawning Tk UI."""
    base_prefix = Path(sys.base_prefix)
    candidates: list[Path] = []
    if sys.platform.startswith("win"):
        candidates.extend([base_prefix / "pythonw.exe", base_prefix / "python.exe"])
    else:
        candidates.extend([base_prefix / "bin" / "python3", base_prefix / "bin" / "python"])
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    exe = Path(sys.executable)
    if exe.is_file() and "resolve" not in exe.name.lower():
        return str(exe)
    for name in ("pythonw", "python3", "python"):
        found = shutil.which(name)
        if found:
            return found
    return None


def launch_ui(
    resolve_app: Any | None = None,
    fusion_app: Any | None = None,
    bmd_module: Any | None = None,
    force_tk: bool = False,
) -> int:
    """Resolve Fusion UIManager entry point with automatic Tkinter fallback for Resolve Free."""
    if force_tk:
        from resolve_grade_tool.tk_panel import launch_tk_ui

        return launch_tk_ui(resolve_app=resolve_app, fusion_app=fusion_app)

    dvr = bmd_module or _load_dvr_script_module()
    if resolve_app is None and dvr is not None and hasattr(dvr, "scriptapp"):
        resolve_app = dvr.scriptapp("Resolve")
    if fusion_app is None:
        if resolve_app is not None and hasattr(resolve_app, "Fusion"):
            fusion_app = resolve_app.Fusion()
        elif dvr is not None and hasattr(dvr, "scriptapp"):
            fusion_app = dvr.scriptapp("Fusion")

    ui_mgr = getattr(fusion_app, "UIManager", None) if fusion_app is not None else None
    if ui_mgr is not None and dvr is not None and hasattr(dvr, "UIDispatcher"):
        disp = dvr.UIDispatcher(ui_mgr)
        bridge = ResolveBridge(resolve_app=resolve_app, fusion_app=fusion_app)
        panel = PocketGradePanel(
            ui_manager=ui_mgr,
            dispatcher=disp,
            fusion_app=fusion_app,
            bridge=bridge,
        )
        win = panel.build_window()
        win.Show()
        disp.RunLoop()
        win.Hide()
        return 0

    # Resolve Free / disconnected fallback: spawn detached Tkinter panel if inside Resolve host,
    # or run in-process if launched externally from Python.
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    if resolve_app is not None or fusion_app is not None:
        py_exe = _find_python_gui_executable()
        if py_exe is not None:
            kwargs: dict[str, Any] = {"cwd": pkg_parent}
            if sys.platform.startswith("win"):
                kwargs["creationflags"] = (
                    getattr(subprocess, "DETACHED_PROCESS", 0)
                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                )
            subprocess.Popen([py_exe, "-m", "resolve_grade_tool.tk_panel"], **kwargs)
            print("PocketGrade: Launched floating Tkinter panel (DaVinci Resolve Free mode).")
            return 0

    from resolve_grade_tool.tk_panel import launch_tk_ui

    return launch_tk_ui(resolve_app=resolve_app, fusion_app=fusion_app)


if __name__ == "__main__":
    _g = globals()
    _force_tk = "--tk" in sys.argv[1:]
    raise SystemExit(
        launch_ui(
            resolve_app=_g.get("resolve"),
            fusion_app=_g.get("fu") or _g.get("fusion"),
            bmd_module=_g.get("bmd"),
            force_tk=_force_tk,
        )
    )
