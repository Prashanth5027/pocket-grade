"""Tkinter fallback dual-view panel for DaVinci Resolve Free & standalone use.

Provides the full Reference Match + Grade Panel UI, 150 ms slider debouncing,
worker-thread analysis with queue polling, JSON preset I/O, and direct 33^3
.cube LUT export into DaVinci Resolve's LUT folder (so Resolve Free users can
apply generated grades directly from Resolve's LUTs browser).
"""

from __future__ import annotations

from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, ttk
from typing import Any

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
from resolve_grade_tool.resolve_bridge import (
    ResolveBridge,
    export_node_pack_and_manifest,
    get_default_lut_root,
)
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

DEBOUNCE_MS = 150
POLL_MS = 50


def _contrast_text_color(rgb: tuple[int, int, int]) -> str:
    luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return "#111111" if luma > 140 else "#F5F5F5"


class PocketGradeTkPanel:
    """Floating Tkinter panel mirroring PocketGrade's two-screen Resolve UI."""

    def __init__(
        self,
        root: tk.Tk,
        bridge: ResolveBridge | None = None,
        state: GradeState | None = None,
        lut_export_dir: Path | None = None,
    ) -> None:
        self.root = root
        self.bridge = bridge or ResolveBridge()
        self.state = state or GradeState()
        self._lut_export_dir_override = lut_export_dir

        self._dirty_nodes: set[str] = set()
        self._debounce_after_id: str | None = None
        self._poll_after_id: str | None = None
        self._suppress_events: bool = False
        self._before_active: bool = False
        self._palette_visible: bool = False
        self._lab_expanded: bool = False
        self._film_mod_expanded: bool = False
        self._last_swatches: list[tuple[int, int, int]] = []
        self._analysis_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._analysis_running: bool = False

        # Tk Variables & Widget refs
        self._vars: dict[str, tk.Variable] = {}
        self._value_labels: dict[str, ttk.Label] = {}
        self._swatches: list[tk.Label] = []
        self._module_frames: dict[str, ttk.Frame] = {}

        self._configure_theme()
        self._build_ui()
        self.sync_ui_from_state()
        self.connect_and_probe()

    def _configure_theme(self) -> None:
        self.root.title("PocketGrade — Resolve Free / Standalone Panel")
        self.root.geometry("460x820")
        self.root.minsize(420, 640)
        self.root.configure(bg="#1E1E22")
        self.root.attributes("-topmost", True)

        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        bg = "#1E1E22"
        panel_bg = "#27272C"
        fg = "#E6E6EA"
        accent = "#3D7EFF"

        style.configure(".", background=bg, foreground=fg, fieldbackground=panel_bg)
        style.configure("TFrame", background=bg)
        style.configure("Card.TFrame", background=panel_bg, relief="flat")
        style.configure("TLabel", background=bg, foreground=fg, font=("Segoe UI", 9))
        style.configure("Header.TLabel", background=bg, foreground="#FFFFFF", font=("Segoe UI", 11, "bold"))
        style.configure("Section.TLabel", background=bg, foreground="#B9C4D6", font=("Segoe UI", 9, "bold"))
        style.configure("Muted.TLabel", background=bg, foreground="#9A9AA6", font=("Segoe UI", 8))
        style.configure("TButton", background="#34343C", foreground=fg, padding=(8, 4))
        style.map("TButton", background=[("active", "#454550")])
        style.configure("Accent.TButton", background=accent, foreground="#FFFFFF", padding=(8, 5))
        style.map("Accent.TButton", background=[("active", "#5590FF")])
        style.configure("TCheckbutton", background=bg, foreground=fg)
        style.configure(
            "TCombobox",
            fieldbackground=panel_bg,
            background="#34343C",
            foreground="#F5F5F8",
            arrowcolor="#F5F5F8",
            selectbackground=accent,
            selectforeground="#FFFFFF",
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", panel_bg), ("disabled", "#1E1E22")],
            foreground=[("readonly", "#F5F5F8"), ("disabled", "#777780")],
            selectbackground=[("readonly", panel_bg)],
            selectforeground=[("readonly", "#F5F5F8")],
        )
        self.root.option_add("*TCombobox*Listbox.background", panel_bg)
        self.root.option_add("*TCombobox*Listbox.foreground", "#F5F5F8")
        self.root.option_add("*TCombobox*Listbox.selectBackground", accent)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")
        style.configure("Horizontal.TScale", background=bg, troughcolor="#35353D")
        style.configure("TProgressbar", troughcolor="#35353D", background=accent)

    def _build_ui(self) -> None:
        # Top Header
        header = ttk.Frame(self.root, padding=(10, 8, 10, 4))
        header.pack(fill="x")
        ttk.Label(header, text="PocketGrade", style="Header.TLabel").pack(side="left")

        self._topmost_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            header,
            text="Pin on Top",
            variable=self._topmost_var,
            command=lambda: self.root.attributes("-topmost", bool(self._topmost_var.get())),
        ).pack(side="right", padx=(6, 0))

        self.mode_badge = ttk.Label(header, text="Mode: Standalone", style="Muted.TLabel")
        self.mode_badge.pack(side="right", padx=6)

        # Scrollable Screen Container
        container = ttk.Frame(self.root)
        container.pack(fill="both", expand=True, padx=6, pady=2)

        self.canvas = tk.Canvas(container, bg="#1E1E22", highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=self.canvas.yview)
        self.scroll_frame = ttk.Frame(self.canvas)
        self.scroll_frame.bind(
            "<Configure>",
            lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self._canvas_win = self.canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfigure(self._canvas_win, width=e.width),
        )
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Mouse wheel scrolling
        self.canvas.bind_all(
            "<MouseWheel>",
            lambda e: self.canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"),
        )

        self.screen1_frame = ttk.Frame(self.scroll_frame, padding=6)
        self.screen2_frame = ttk.Frame(self.scroll_frame, padding=6)

        self._build_screen1(self.screen1_frame)
        self._build_screen2(self.screen2_frame)
        self.switch_screen(0)

        # Palette Swatch Row (hidden until toggled)
        self.palette_frame = ttk.Frame(self.root, padding=(10, 4))
        for _ in range(5):
            lbl = tk.Label(
                self.palette_frame,
                text="--",
                bg="#2C2C34",
                fg="#E6E6EA",
                font=("Consolas", 8, "bold"),
                pady=4,
            )
            lbl.pack(side="left", fill="x", expand=True, padx=2)
            self._swatches.append(lbl)

        # Footer & Utility Bar
        self.footer1_frame = ttk.Frame(self.root, padding=(10, 4, 10, 2))
        self.footer1_frame.pack(fill="x")
        ttk.Button(self.footer1_frame, text="Colour palette", command=self.toggle_palette).pack(
            side="left", fill="x", expand=True, padx=2
        )
        self.before_after_btn = ttk.Button(
            self.footer1_frame, text="Before / After", command=self.toggle_before_after
        )
        self.before_after_btn.pack(side="left", fill="x", expand=True, padx=2)
        ttk.Button(self.footer1_frame, text="Still", command=self.grab_still).pack(
            side="left", fill="x", expand=True, padx=2
        )

        footer2 = ttk.Frame(self.root, padding=(10, 2, 10, 4))
        footer2.pack(fill="x")
        ttk.Button(footer2, text="Export .cube", style="Accent.TButton", command=self.export_cube_dialog).pack(
            side="left", fill="x", expand=True, padx=2
        )
        ttk.Button(footer2, text="Save Preset", command=self.save_preset_dialog).pack(
            side="left", fill="x", expand=True, padx=2
        )
        ttk.Button(footer2, text="Load Preset", command=self.load_preset_dialog).pack(
            side="left", fill="x", expand=True, padx=2
        )
        ttk.Button(footer2, text="Reset", command=self.reset_grade).pack(
            side="left", fill="x", expand=True, padx=2
        )

        status_bar = ttk.Frame(self.root, padding=(10, 2, 10, 8))
        status_bar.pack(fill="x")
        self.status_label = ttk.Label(status_bar, text="Ready", style="Muted.TLabel", wraplength=420)
        self.status_label.pack(fill="x")

    def _add_slider_row(
        self,
        parent: ttk.Frame,
        key: str,
        label_text: str,
        spec_key: str,
        on_change: Any,
    ) -> None:
        spec = SLIDER_SPECS[spec_key]
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)

        ttk.Label(row, text=label_text, width=15).pack(side="left")
        var = tk.IntVar(value=spec.ui_default)
        self._vars[key] = var

        val_lbl = ttk.Label(row, text=spec.format_value(spec.default), width=7, anchor="e")
        val_lbl.pack(side="right")
        self._value_labels[key] = val_lbl

        scale = ttk.Scale(
            row,
            from_=spec.ui_min,
            to=spec.ui_max,
            orient="horizontal",
            variable=var,
            command=lambda raw, k=key, sk=spec_key, cb=on_change: self._handle_scale_move(k, sk, raw, cb),
        )
        scale.pack(side="left", fill="x", expand=True, padx=6)

    def _handle_scale_move(self, key: str, spec_key: str, raw: str, cb: Any) -> None:
        if self._suppress_events:
            return
        int_val = int(round(float(raw)))
        self._vars[key].set(int_val)
        spec = SLIDER_SPECS[spec_key]
        val = spec.from_ui_int(int_val)
        self._value_labels[key].configure(
            text=format_match_strength(val) if spec_key == "match_strength" else spec.format_value(val)
        )
        cb(val)

    def _build_screen1(self, parent: ttk.Frame) -> None:
        top = ttk.Frame(parent)
        top.pack(fill="x", pady=(0, 8))
        ttk.Label(top, text="Reference Match", style="Section.TLabel").pack(side="left")
        ttk.Button(top, text="Back to Grade →", command=lambda: self.switch_screen(1)).pack(
            side="right"
        )

        # Reference Picker
        ref_row = ttk.Frame(parent)
        ref_row.pack(fill="x", pady=4)
        ttk.Button(ref_row, text="Choose Reference (.jpg / .png)", command=self.choose_reference_file).pack(
            side="left"
        )
        self.ref_file_label = ttk.Label(ref_row, text="No image selected", style="Muted.TLabel")
        self.ref_file_label.pack(side="left", padx=8, fill="x", expand=True)

        self._vars["auto_run"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            parent,
            text="Auto-run analysis on image select",
            variable=self._vars["auto_run"],
            command=lambda: setattr(self.state, "auto_run_on_select", bool(self._vars["auto_run"].get())),
        ).pack(anchor="w", pady=2)

        # CST Section
        ttk.Label(parent, text="Color Space Transform (Input CST)", style="Section.TLabel").pack(
            anchor="w", pady=(10, 4)
        )
        b_row = ttk.Frame(parent)
        b_row.pack(fill="x", pady=2)
        ttk.Label(b_row, text="Camera Brand", width=15).pack(side="left")
        self._vars["match_brand"] = tk.StringVar(value=self.state.cst_brand)
        self.match_brand_cb = ttk.Combobox(
            b_row, textvariable=self._vars["match_brand"], values=list(CST_BRANDS), state="readonly"
        )
        self.match_brand_cb.pack(side="left", fill="x", expand=True)
        self.match_brand_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_brand_selected("match_brand"))

        p_row = ttk.Frame(parent)
        p_row.pack(fill="x", pady=2)
        ttk.Label(p_row, text="Gamma / Gamut", width=15).pack(side="left")
        self._vars["match_profile"] = tk.StringVar(value=self.state.cst_profile)
        self.match_profile_cb = ttk.Combobox(
            p_row,
            textvariable=self._vars["match_profile"],
            values=get_profiles_for_brand(self.state.cst_brand),
            state="readonly",
        )
        self.match_profile_cb.pack(side="left", fill="x", expand=True)
        self.match_profile_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_profile_selected("match_profile"))

        # Match Controls
        ttk.Label(parent, text="Match Controls", style="Section.TLabel").pack(
            anchor="w", pady=(10, 4)
        )
        self._add_slider_row(
            parent,
            "match_strength",
            "Match Strength",
            "match_strength",
            lambda v: setattr(self.state, "match_strength", v),
        )
        self._vars["separate_skin"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            parent,
            text="Separate facial skin and surroundings",
            variable=self._vars["separate_skin"],
            command=lambda: setattr(
                self.state, "separate_skin_and_surroundings", bool(self._vars["separate_skin"].get())
            ),
        ).pack(anchor="w", pady=2)

        self._vars["protect_skin"] = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            parent,
            text="Protect skin tones",
            variable=self._vars["protect_skin"],
            command=self._on_protect_skin,
        ).pack(anchor="w", pady=2)

        # Action Buttons + Progress
        act_row = ttk.Frame(parent)
        act_row.pack(fill="x", pady=(12, 6))
        ttk.Button(
            act_row, text="Create Grade", style="Accent.TButton", command=self.start_reference_analysis
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(act_row, text="Restore Original", command=self.restore_original).pack(
            side="left", fill="x", expand=True, padx=(4, 0)
        )

        self._vars["progress"] = tk.IntVar(value=0)
        self.progress_bar = ttk.Progressbar(
            parent, variable=self._vars["progress"], maximum=100, mode="determinate"
        )
        self.progress_bar.pack(fill="x", pady=(2, 2))
        self.progress_label = ttk.Label(parent, text="Idle (0%)", style="Muted.TLabel")
        self.progress_label.pack(anchor="w")

        tip = ttk.Label(
            parent,
            text="Resolve Free workflow: Click 'Create Grade' to analyze & bake 7 node LUTs + combined .cube, then click Workspace > Scripts > Color > PocketGrade_Apply_Nodes in Resolve (or drag from LUTs > PocketGrade).",
            style="Muted.TLabel",
            wraplength=410,
        )
        tip.pack(anchor="w", pady=(10, 0))

    def _build_screen2(self, parent: ttk.Frame) -> None:
        top = ttk.Frame(parent)
        top.pack(fill="x", pady=(0, 6))
        ttk.Button(top, text="← Reference Match", command=lambda: self.switch_screen(0)).pack(
            side="left"
        )
        self._vars["grade_brand"] = tk.StringVar(value=self.state.cst_brand)
        self.grade_brand_cb = ttk.Combobox(
            top, textvariable=self._vars["grade_brand"], values=list(CST_BRANDS), state="readonly", width=13
        )
        self.grade_brand_cb.pack(side="left", padx=4)
        self.grade_brand_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_brand_selected("grade_brand"))

        self._vars["grade_profile"] = tk.StringVar(value=self.state.cst_profile)
        self.grade_profile_cb = ttk.Combobox(
            top,
            textvariable=self._vars["grade_profile"],
            values=get_profiles_for_brand(self.state.cst_brand),
            state="readonly",
        )
        self.grade_profile_cb.pack(side="left", fill="x", expand=True)
        self.grade_profile_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_profile_selected("grade_profile"))

        # Primary Tone & Color
        ttk.Label(parent, text="Primary Tone & Color", style="Section.TLabel").pack(anchor="w", pady=(6, 2))
        for key, lbl, skey, nodes in (
            ("exposure", "Exposure", "exposure", {"EXPOSURE"}),
            ("highlight", "Highlight", "highlight", {"EXPOSURE"}),
            ("shadow", "Shadow", "shadow", {"EXPOSURE"}),
            ("contrast", "Contrast", "contrast", {"EXPOSURE"}),
            ("temperature", "Temperature", "temperature", {"BALANCE"}),
            ("tint", "Tint", "tint", {"BALANCE"}),
        ):
            self._add_slider_row(
                parent,
                key,
                lbl,
                skey,
                lambda v, k=key, n=nodes, l=lbl: self._set_state_and_debounce(k, v, n, l),
            )

        # Shifter Section
        sh_row = ttk.Frame(parent)
        sh_row.pack(fill="x", pady=(8, 2))
        ttk.Label(sh_row, text="Shifter (6-Vector)", style="Section.TLabel").pack(side="left")
        self._vars["shifter_ch"] = tk.StringVar(value=self.state.active_shifter_channel)
        sh_cb = ttk.Combobox(
            sh_row, textvariable=self._vars["shifter_ch"], values=list(SHIFTER_CHANNELS), state="readonly", width=12
        )
        sh_cb.pack(side="right")
        sh_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_shifter_channel_changed())

        for comp, lbl, skey in (
            ("r", "Red shift", "shifter_r"),
            ("g", "Green shift", "shifter_g"),
            ("b", "Blue shift", "shifter_b"),
        ):
            self._add_slider_row(
                parent,
                f"shifter_{comp}",
                lbl,
                skey,
                lambda v, c=comp: self._on_shifter_changed(c, v),
            )

        # Global Color & Look
        ttk.Label(parent, text="Global Color & Look", style="Section.TLabel").pack(anchor="w", pady=(8, 2))
        self._add_slider_row(
            parent,
            "saturation",
            "Saturation",
            "saturation",
            lambda v: self._set_state_and_debounce("saturation", v, {"BALANCE"}, "Saturation"),
        )
        self._add_slider_row(
            parent,
            "skin_tone",
            "Skin Tone",
            "skin_tone",
            lambda v: self._set_state_and_debounce("skin_tone", v, {"SKIN"}, "Skin Tone"),
        )
        self._add_slider_row(
            parent,
            "film_look",
            "Film Look",
            "film_look",
            lambda v: self._set_state_and_debounce("film_look", v, {"FILM_LOOK"}, "Film Look"),
        )

        chk_row = ttk.Frame(parent)
        chk_row.pack(fill="x", pady=4)
        for attr, text, node in (
            ("nr_enabled", "NR", "NR"),
            ("grain_enabled", "Grain", "GRAIN"),
            ("glow_enabled", "Glow", "BLOOM"),
        ):
            var = tk.BooleanVar(value=False)
            self._vars[attr] = var
            ttk.Checkbutton(
                chk_row,
                text=text,
                variable=var,
                command=lambda a=attr, n=node: self._toggle_attr(a, {n}),
            ).pack(side="left", padx=(0, 12))

        self._add_slider_row(
            parent,
            "glow_intensity",
            "Glow Intensity",
            "glow_intensity",
            lambda v: self._set_state_and_debounce("glow_intensity", v, {"BLOOM"}, "Glow"),
        )

        # Custom LUT Selector
        lut_row = ttk.Frame(parent)
        lut_row.pack(fill="x", pady=4)
        ttk.Label(lut_row, text="Custom LUT", width=15).pack(side="left")
        self._vars["custom_lut"] = tk.StringVar(value=self.state.custom_lut)
        self.custom_lut_cb = ttk.Combobox(
            lut_row, textvariable=self._vars["custom_lut"], values=self.bridge.list_custom_luts(), state="readonly"
        )
        self.custom_lut_cb.pack(side="left", fill="x", expand=True)
        self.custom_lut_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_custom_lut())

        # Collapsible LAB Section
        self.lab_toggle_btn = ttk.Button(parent, text="▸ LAB (0 on)", command=self.toggle_lab_section)
        self.lab_toggle_btn.pack(fill="x", pady=(8, 2))
        self.lab_body = ttk.Frame(parent, padding=(8, 4))

        hal_row = ttk.Frame(self.lab_body)
        hal_row.pack(fill="x", pady=2)
        self._vars["hal_en"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            hal_row, text="Halation Lab", variable=self._vars["hal_en"], command=self._on_lab_changed
        ).pack(side="left")
        self._vars["hal_style"] = tk.StringVar(value=self.state.halation_lab.style)
        hal_cb = ttk.Combobox(
            hal_row, textvariable=self._vars["hal_style"], values=list(HALATION_STYLES), state="readonly"
        )
        hal_cb.pack(side="right", fill="x", expand=True, padx=(8, 0))
        hal_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_lab_changed())
        self._add_slider_row(
            self.lab_body,
            "halation_intensity",
            "Halation Int",
            "halation_intensity",
            lambda v: self._set_sub_and_debounce(self.state.halation_lab, "intensity", v, {"HALATION"}),
        )

        blm_row = ttk.Frame(self.lab_body)
        blm_row.pack(fill="x", pady=2)
        self._vars["blm_en"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            blm_row, text="Bloom Lab", variable=self._vars["blm_en"], command=self._on_lab_changed
        ).pack(side="left")
        self._vars["blm_preset"] = tk.StringVar(value=self.state.bloom_lab.preset)
        blm_cb = ttk.Combobox(
            blm_row, textvariable=self._vars["blm_preset"], values=list(BLOOM_PRESETS), state="readonly"
        )
        blm_cb.pack(side="right", fill="x", expand=True, padx=(8, 0))
        blm_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_lab_changed())
        self._add_slider_row(
            self.lab_body,
            "bloom_intensity",
            "Bloom Int",
            "bloom_intensity",
            lambda v: self._set_sub_and_debounce(self.state.bloom_lab, "intensity", v, {"BLOOM"}),
        )

        # Collapsible Film Module Section
        self.fm_toggle_btn = ttk.Button(
            parent, text="▸ Film Module (0 on)", command=self.toggle_film_module_section
        )
        self.fm_toggle_btn.pack(fill="x", pady=(6, 2))
        self.fm_body = ttk.Frame(parent, padding=(8, 4))

        fm_sel_row = ttk.Frame(self.fm_body)
        fm_sel_row.pack(fill="x", pady=2)
        ttk.Label(fm_sel_row, text="Module", width=12).pack(side="left")
        self._vars["active_fm"] = tk.StringVar(value=self.state.active_film_module)
        fm_cb = ttk.Combobox(
            fm_sel_row, textvariable=self._vars["active_fm"], values=list(FILM_MODULE_NAMES), state="readonly"
        )
        fm_cb.pack(side="left", fill="x", expand=True)
        fm_cb.bind("<<ComboboxSelected>>", lambda _e: self._show_active_film_module())

        self._build_film_module_subpages(self.fm_body)
        self._show_active_film_module()

    def _build_film_module_subpages(self, parent: ttk.Frame) -> None:
        # Helper for sub-module checkbox + sliders
        def _new_page(name: str) -> ttk.Frame:
            f = ttk.Frame(parent, padding=(0, 4))
            self._module_frames[name] = f
            return f

        # Compressor
        f = _new_page("Compressor")
        self._vars["comp_en"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            f, text="Enable Compressor", variable=self._vars["comp_en"],
            command=lambda: self._toggle_sub(self.state.compressor, "comp_en", {"EXPOSURE"}),
        ).pack(anchor="w")
        self._add_slider_row(f, "comp_wp", "White Point", "compressor_white_point",
                             lambda v: self._set_sub_and_debounce(self.state.compressor, "white_point", v, {"EXPOSURE"}))
        self._add_slider_row(f, "comp_rng", "Range", "compressor_range",
                             lambda v: self._set_sub_and_debounce(self.state.compressor, "range_val", v, {"EXPOSURE"}))
        self._add_slider_row(f, "comp_soft", "Soft Clip", "compressor_soft_clip",
                             lambda v: self._set_sub_and_debounce(self.state.compressor, "soft_clip", v, {"EXPOSURE"}))

        # Bleach
        f = _new_page("Bleach")
        self._vars["bleach_en"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            f, text="Enable Bleach", variable=self._vars["bleach_en"],
            command=lambda: self._toggle_sub(self.state.bleach, "bleach_en", {"FILM_LOOK"}),
        ).pack(anchor="w")
        self._add_slider_row(f, "bleach_amt", "Bypass Amount", "bleach_bypass_amount",
                             lambda v: self._set_sub_and_debounce(self.state.bleach, "bypass_amount", v, {"FILM_LOOK"}))
        self._add_slider_row(f, "bleach_c", "Contrast Boost", "bleach_contrast_boost",
                             lambda v: self._set_sub_and_debounce(self.state.bleach, "contrast_boost", v, {"FILM_LOOK"}))

        # Black
        f = _new_page("Black")
        self._vars["black_en"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            f, text="Enable Black", variable=self._vars["black_en"],
            command=lambda: self._toggle_sub(self.state.black, "black_en", {"EXPOSURE"}),
        ).pack(anchor="w")
        self._add_slider_row(f, "black_fade", "Lift / Fade", "black_lift_fade",
                             lambda v: self._set_sub_and_debounce(self.state.black, "lift_fade", v, {"EXPOSURE"}))

        # Vignette
        f = _new_page("Vignette")
        self._vars["vig_en"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            f, text="Enable Vignette", variable=self._vars["vig_en"],
            command=lambda: self._toggle_sub(self.state.vignette, "vig_en", {"VIGNETTE"}),
        ).pack(anchor="w")
        self._add_slider_row(f, "vig_amt", "Amount", "vignette_amount",
                             lambda v: self._set_sub_and_debounce(self.state.vignette, "amount", v, {"VIGNETTE"}))
        self._add_slider_row(f, "vig_size", "Size", "vignette_size",
                             lambda v: self._set_sub_and_debounce(self.state.vignette, "size", v, {"VIGNETTE"}))
        self._add_slider_row(f, "vig_soft", "Softness", "vignette_softness",
                             lambda v: self._set_sub_and_debounce(self.state.vignette, "softness", v, {"VIGNETTE"}))

        # Grain
        f = _new_page("Grain")
        self._vars["gm_en"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            f, text="Enable Grain Module", variable=self._vars["gm_en"],
            command=lambda: self._toggle_sub(self.state.grain_module, "gm_en", {"GRAIN"}),
        ).pack(anchor="w")
        self._add_slider_row(f, "gm_size", "Size", "grain_size",
                             lambda v: self._set_sub_and_debounce(self.state.grain_module, "size", v, {"GRAIN"}))
        self._add_slider_row(f, "gm_color", "Color", "grain_color",
                             lambda v: self._set_sub_and_debounce(self.state.grain_module, "color", v, {"GRAIN"}))
        self._add_slider_row(f, "gm_soft", "Soft", "grain_soft",
                             lambda v: self._set_sub_and_debounce(self.state.grain_module, "soft", v, {"GRAIN"}))
        self._add_slider_row(f, "gm_res", "Resolution", "grain_resolution",
                             lambda v: self._set_sub_and_debounce(self.state.grain_module, "resolution", v, {"GRAIN"}))

        # Grain Tones
        f = _new_page("Grain Tones")
        self._vars["gt_en"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            f, text="Enable Grain Tones", variable=self._vars["gt_en"],
            command=lambda: self._toggle_sub(self.state.grain_tones, "gt_en", {"GRAIN"}),
        ).pack(anchor="w")
        self._add_slider_row(f, "gt_sh", "Shadows", "grain_tones_shadows",
                             lambda v: self._set_sub_and_debounce(self.state.grain_tones, "shadows", v, {"GRAIN"}))
        self._add_slider_row(f, "gt_mid", "Midtones", "grain_tones_midtones",
                             lambda v: self._set_sub_and_debounce(self.state.grain_tones, "midtones", v, {"GRAIN"}))
        self._add_slider_row(f, "gt_hi", "Highlights", "grain_tones_highlights",
                             lambda v: self._set_sub_and_debounce(self.state.grain_tones, "highlights", v, {"GRAIN"}))

        # Film Stock
        f = _new_page("Film Stock")
        self._vars["fs_en"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            f, text="Enable Film Stock", variable=self._vars["fs_en"],
            command=lambda: self._toggle_sub(self.state.film_stock, "fs_en", {"FILM_LOOK"}),
        ).pack(anchor="w")
        self._vars["fs_preset"] = tk.StringVar(value=self.state.film_stock.preset)
        fs_cb = ttk.Combobox(f, textvariable=self._vars["fs_preset"], values=list(FILM_STOCK_PRESETS), state="readonly")
        fs_cb.pack(fill="x", pady=2)
        fs_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_film_stock_preset())
        self._add_slider_row(f, "fs_exp", "Exposure", "film_stock_exposure",
                             lambda v: self._set_sub_and_debounce(self.state.film_stock, "exposure", v, {"FILM_LOOK"}))
        self._add_slider_row(f, "fs_pexp", "Print Exposure", "film_stock_print_exposure",
                             lambda v: self._set_sub_and_debounce(self.state.film_stock, "print_exposure", v, {"FILM_LOOK"}))
        self._add_slider_row(f, "fs_coup", "Couplers", "film_stock_couplers",
                             lambda v: self._set_sub_and_debounce(self.state.film_stock, "couplers", v, {"FILM_LOOK"}))
        self._add_slider_row(f, "fs_dev", "Development", "film_stock_development",
                             lambda v: self._set_sub_and_debounce(self.state.film_stock, "development", v, {"FILM_LOOK"}))

        # Film Stock Print
        f = _new_page("Film Stock Print")
        self._vars["fp_en"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            f, text="Enable Film Stock Print", variable=self._vars["fp_en"],
            command=lambda: self._toggle_sub(self.state.film_stock_print, "fp_en", {"FILM_LOOK"}),
        ).pack(anchor="w")
        self._add_slider_row(f, "fp_den", "Print Density", "film_stock_print_density",
                             lambda v: self._set_sub_and_debounce(self.state.film_stock_print, "density", v, {"FILM_LOOK"}))

        # Format & Format Gate
        f = _new_page("Format & Format Gate")
        self._vars["fg_en"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            f, text="Enable Format Gate", variable=self._vars["fg_en"],
            command=lambda: self._toggle_sub(self.state.format_gate, "fg_en", {"FORMAT_GATE"}),
        ).pack(anchor="w")
        self._vars["fg_aspect"] = tk.StringVar(value=self.state.format_gate.aspect_ratio)
        fg_cb = ttk.Combobox(f, textvariable=self._vars["fg_aspect"], values=list(FORMAT_GATE_ASPECTS), state="readonly")
        fg_cb.pack(fill="x", pady=2)
        fg_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_format_gate_aspect())

    # ------------------------------------------------------------------
    # Navigation, State Sync, Debounce & Worker Queue
    # ------------------------------------------------------------------

    def switch_screen(self, index: int) -> None:
        if index == 0:
            self.screen2_frame.pack_forget()
            self.screen1_frame.pack(fill="both", expand=True)
        else:
            self.screen1_frame.pack_forget()
            self.screen2_frame.pack(fill="both", expand=True)
        self.canvas.yview_moveto(0)

    def toggle_lab_section(self) -> None:
        self._lab_expanded = not self._lab_expanded
        if self._lab_expanded:
            self.lab_body.pack(fill="x", after=self.lab_toggle_btn)
        else:
            self.lab_body.pack_forget()
        self._refresh_section_headers()

    def toggle_film_module_section(self) -> None:
        self._film_mod_expanded = not self._film_mod_expanded
        if self._film_mod_expanded:
            self.fm_body.pack(fill="x", after=self.fm_toggle_btn)
        else:
            self.fm_body.pack_forget()
        self._refresh_section_headers()

    def _show_active_film_module(self) -> None:
        selected = str(self._vars["active_fm"].get())
        self.state.active_film_module = selected
        for name, frame in self._module_frames.items():
            if name == selected:
                frame.pack(fill="x")
            else:
                frame.pack_forget()

    def _refresh_section_headers(self) -> None:
        la = "▾" if self._lab_expanded else "▸"
        fa = "▾" if self._film_mod_expanded else "▸"
        self.lab_toggle_btn.configure(text=f"{la} LAB ({self.state.active_lab_count()} on)")
        self.fm_toggle_btn.configure(text=f"{fa} Film Module ({self.state.active_film_module_count()} on)")

    def connect_and_probe(self) -> None:
        res = self.bridge.connect(backend_preference=self.state.backend_preference)
        if res.ok and self.bridge.capabilities.connected:
            self.mode_badge.configure(text=f"Backend: {self.bridge.active_backend_name}")
            self.set_status(res.message)
        else:
            self.mode_badge.configure(text="Mode: LUT Export (Free)")
            self.set_status(
                "Resolve Free / Standalone mode: use 'Export .cube' to write LUTs directly to Resolve's PocketGrade LUT folder."
            )

    def set_status(self, message: str) -> None:
        self.status_label.configure(text=message)

    def _schedule_debounce(self, nodes: set[str], hint: str = "") -> None:
        self._dirty_nodes.update(nodes)
        if hint:
            self.set_status(f"{hint} (pending...)")
        if self._debounce_after_id is not None:
            self.root.after_cancel(self._debounce_after_id)
        self._debounce_after_id = self.root.after(DEBOUNCE_MS, self.flush_pending_updates)

    def flush_pending_updates(self) -> None:
        self._debounce_after_id = None
        if not self._dirty_nodes:
            return
        dirty = set(self._dirty_nodes)
        self._dirty_nodes.clear()
        if self.bridge.capabilities.connected:
            res = self.bridge.apply_nodes(self.state, dirty_nodes=dirty)
            self.set_status(res.message)
        else:
            self.set_status(f"Updated {', '.join(sorted(dirty))} (ready to Export .cube)")

    def _set_state_and_debounce(self, attr: str, val: float, nodes: set[str], label: str) -> None:
        setattr(self.state, attr, val)
        self._schedule_debounce(nodes, f"{label}: {val:+.2f}" if isinstance(val, float) else label)

    def _set_sub_and_debounce(self, sub_obj: Any, attr: str, val: float, nodes: set[str]) -> None:
        setattr(sub_obj, attr, val)
        self._schedule_debounce(nodes, f"Updated {attr}")

    def _toggle_attr(self, attr: str, nodes: set[str]) -> None:
        setattr(self.state, attr, bool(self._vars[attr].get()))
        self._schedule_debounce(nodes, f"Toggled {attr}")

    def _toggle_sub(self, sub_obj: Any, var_key: str, nodes: set[str]) -> None:
        sub_obj.enabled = bool(self._vars[var_key].get())
        self._refresh_section_headers()
        self._schedule_debounce(nodes, f"Toggled {self.state.active_film_module}")

    def _on_brand_selected(self, var_key: str) -> None:
        brand = str(self._vars[var_key].get())
        self.state.cst_brand = brand
        profiles = get_profiles_for_brand(brand)
        self.state.cst_profile = profiles[0]
        self._vars["match_brand"].set(brand)
        self._vars["grade_brand"].set(brand)
        self.match_profile_cb.configure(values=profiles)
        self.grade_profile_cb.configure(values=profiles)
        self._vars["match_profile"].set(self.state.cst_profile)
        self._vars["grade_profile"].set(self.state.cst_profile)
        self._schedule_debounce({"CST_IN"}, f"CST: {brand} / {self.state.cst_profile}")

    def _on_profile_selected(self, var_key: str) -> None:
        prof = str(self._vars[var_key].get())
        self.state.cst_profile = prof
        self._vars["match_profile"].set(prof)
        self._vars["grade_profile"].set(prof)
        self._schedule_debounce({"CST_IN"}, f"CST: {self.state.cst_brand} / {prof}")

    def _on_protect_skin(self) -> None:
        self.state.protect_skin_tones = bool(self._vars["protect_skin"].get())
        self._schedule_debounce({"BALANCE", "SHIFTER", "SKIN"}, "Skin protection updated")

    def _on_shifter_channel_changed(self) -> None:
        self.state.active_shifter_channel = str(self._vars["shifter_ch"].get())
        self._sync_shifter_sliders()

    def _on_shifter_changed(self, comp: str, val: float) -> None:
        vec = self.state.shifter_vectors[self.state.active_shifter_channel]
        setattr(vec, comp, val)
        self._schedule_debounce({"SHIFTER"}, f"Shifter {self.state.active_shifter_channel}.{comp.upper()}")

    def _on_custom_lut(self) -> None:
        self.state.custom_lut = str(self._vars["custom_lut"].get())
        self._schedule_debounce({"FILM_LOOK"}, f"Custom LUT: {self.state.custom_lut}")

    def _on_lab_changed(self) -> None:
        self.state.halation_lab.enabled = bool(self._vars["hal_en"].get())
        self.state.halation_lab.style = str(self._vars["hal_style"].get())
        self.state.bloom_lab.enabled = bool(self._vars["blm_en"].get())
        self.state.bloom_lab.preset = str(self._vars["blm_preset"].get())
        self._refresh_section_headers()
        self._schedule_debounce({"HALATION", "BLOOM"}, "LAB updated")

    def _on_film_stock_preset(self) -> None:
        self.state.film_stock.preset = str(self._vars["fs_preset"].get())
        self._schedule_debounce({"FILM_LOOK"}, f"Film Stock: {self.state.film_stock.preset}")

    def _on_format_gate_aspect(self) -> None:
        self.state.format_gate.aspect_ratio = str(self._vars["fg_aspect"].get())
        self._schedule_debounce({"FORMAT_GATE"}, f"Format Gate: {self.state.format_gate.aspect_ratio}")

    # ------------------------------------------------------------------
    # Reference Analysis, Export .cube, Presets & Utilities
    # ------------------------------------------------------------------

    def choose_reference_file(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Choose Reference Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png"), ("All files", "*.*")],
        )
        if chosen:
            self.state.reference_path = chosen
            self.ref_file_label.configure(text=Path(chosen).name)
            self.set_status(f"Selected reference: {Path(chosen).name}")
            if self.state.auto_run_on_select:
                self.start_reference_analysis()

    def start_reference_analysis(self) -> None:
        if not self.state.reference_path:
            self.set_status("Select a .jpg or .png reference image first.")
            return
        if self._analysis_running:
            return
        self._analysis_running = True
        self._vars["progress"].set(0)
        self.progress_label.configure(text="Analyzing (0%)")
        self._poll_after_id = self.root.after(POLL_MS, self._poll_timer_tick)

        ref_path = self.state.reference_path
        strength = self.state.match_strength
        protect = self.state.protect_skin_tones
        separate = self.state.separate_skin_and_surroundings

        def _worker() -> None:
            try:
                res = analyze_reference_image(
                    image_path=ref_path,
                    match_strength=strength,
                    protect_skin_tones=protect,
                    separate_skin_and_surroundings=separate,
                    progress_cb=lambda pct, msg: self._analysis_queue.put(("progress", (pct, msg))),
                )
                self._analysis_queue.put(("done", res))
            except Exception as exc:
                self._analysis_queue.put(("error", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    def _poll_timer_tick(self) -> None:
        if not self.poll_analysis_queue() and self._analysis_running:
            self._poll_after_id = self.root.after(POLL_MS, self._poll_timer_tick)

    def poll_analysis_queue(self) -> bool:
        handled_final = False
        while True:
            try:
                kind, payload = self._analysis_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                pct, msg = payload
                self._vars["progress"].set(int(pct))
                self.progress_label.configure(text=f"{msg} ({pct}%)")
            elif kind == "done":
                self._analysis_running = False
                handled_final = True
                result: AnalysisResult = payload
                self.state = result.apply_to_state(self.state)
                self._last_swatches = result.palette
                self.sync_ui_from_state()
                self._render_palette_swatches(result.palette)
                self._vars["progress"].set(100)
                self.progress_label.configure(text="Complete (100%)")
                if self.bridge.capabilities.connected:
                    res = self.bridge.apply_nodes(self.state)
                    self.set_status(f"Match applied | {res.message}")
                else:
                    manifest = export_node_pack_and_manifest(
                        self.state,
                        export_root=self._lut_export_dir_override,
                        manifest_dir=self._lut_export_dir_override,
                    )
                    out_path = Path(manifest["combined_lut"])
                    self.set_status(
                        f"Baked {out_path.name} + 7 node LUTs -> run Workspace > Scripts > Color > PocketGrade_Apply_Nodes in Resolve."
                    )
            elif kind == "error":
                self._analysis_running = False
                handled_final = True
                self.progress_label.configure(text="Error")
                self.set_status(f"Analysis failed: {payload}")
        return handled_final

    def export_combined_cube(self, target_path: Path | None = None) -> Path:
        """Bake combined 33^3 .cube + 7-node LUT pack + pending manifest inside Resolve's LUT dir."""
        export_dir = self._lut_export_dir_override or (get_default_lut_root() / "PocketGrade")
        if target_path is None:
            manifest = export_node_pack_and_manifest(
                self.state,
                export_root=export_dir,
                manifest_dir=self._lut_export_dir_override,
            )
            return Path(manifest["combined_lut"])

        manifest = export_node_pack_and_manifest(
            self.state,
            export_root=target_path.parent,
            look_name=target_path.stem,
            manifest_dir=self._lut_export_dir_override,
        )
        return Path(manifest["combined_lut"])

    def export_cube_dialog(self) -> None:
        default_dir = self._lut_export_dir_override or (get_default_lut_root() / "PocketGrade")
        default_dir.mkdir(parents=True, exist_ok=True)
        chosen = filedialog.asksaveasfilename(
            title="Export 3D .cube LUT for DaVinci Resolve",
            initialdir=str(default_dir),
            initialfile="PocketGrade_Look.cube",
            defaultextension=".cube",
            filetypes=[("3D Cube LUT", "*.cube")],
        )
        if not chosen:
            return
        out = self.export_combined_cube(Path(chosen))
        self.set_status(f"Exported LUT: {out} (Refresh LUTs in Resolve to apply)")

    def toggle_palette(self) -> None:
        self._palette_visible = not self._palette_visible
        if self._palette_visible:
            self.palette_frame.pack(fill="x", before=self.footer1_frame)
            if self.bridge.capabilities.connected:
                cap = self.bridge.capture_current_frame_rgb()
                if cap.ok:
                    self._last_swatches = extract_palette(cap.data["rgb"], k=5)
            elif self.state.reference_path and not self._last_swatches:
                self._last_swatches = extract_palette(self.state.reference_path, k=5)
            if self._last_swatches:
                self._render_palette_swatches(self._last_swatches)
                self.set_status(f"Palette: {' '.join(palette_to_hex(self._last_swatches))}")
            else:
                self.set_status("Select a reference image first to extract palette swatches.")
        else:
            self.palette_frame.pack_forget()

    def _render_palette_swatches(self, swatches: list[tuple[int, int, int]]) -> None:
        hex_codes = palette_to_hex(swatches)
        for i, lbl in enumerate(self._swatches):
            if i < len(swatches):
                hx = hex_codes[i]
                lbl.configure(text=hx, bg=hx, fg=_contrast_text_color(swatches[i]))

    def toggle_before_after(self) -> None:
        self._before_active = not self._before_active
        self.before_after_btn.configure(
            text="Viewing: Before" if self._before_active else "Before / After"
        )
        if self.bridge.capabilities.connected:
            res = self.bridge.toggle_before_after(self._before_active, self.state)
            self.set_status(res.message)
        else:
            self.set_status("Before / After bypass requires Resolve Studio IPC; toggle node bypass (Ctrl+D) in Resolve.")

    def restore_original(self) -> None:
        self._before_active = False
        if self.bridge.capabilities.connected:
            res = self.bridge.restore_original(self.state)
            self.sync_ui_from_state()
            self.set_status(res.message)
        else:
            self.reset_grade()

    def reset_grade(self) -> None:
        self._before_active = False
        self.state.reset_grade(preserve_cst=True)
        self.sync_ui_from_state()
        if self.bridge.capabilities.connected:
            res = self.bridge.apply_nodes(self.state)
            self.set_status(f"Reset grade | {res.message}")
        else:
            self.set_status("Reset all sliders to neutral defaults.")

    def grab_still(self) -> None:
        if self.bridge.capabilities.connected:
            res = self.bridge.grab_still()
            self.set_status(res.message)
        else:
            self.set_status("Grab Still requires Resolve Studio IPC (use Ctrl+Alt+G in Resolve Free).")

    def save_preset_dialog(self) -> None:
        chosen = filedialog.asksaveasfilename(
            title="Save PocketGrade Preset",
            defaultextension=".json",
            filetypes=[("JSON Preset", "*.json")],
        )
        if chosen:
            path = save_preset(self.state, chosen)
            self.set_status(f"Saved preset: {path.name}")

    def load_preset_dialog(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Load PocketGrade Preset",
            filetypes=[("JSON Preset", "*.json"), ("All files", "*.*")],
        )
        if not chosen:
            return
        try:
            self.state = load_preset(chosen)
            self.sync_ui_from_state()
            if self.bridge.capabilities.connected:
                res = self.bridge.apply_nodes(self.state)
                self.set_status(f"Loaded {Path(chosen).name} | {res.message}")
            else:
                self.set_status(f"Loaded preset: {Path(chosen).name}")
        except Exception as exc:
            self.set_status(f"Failed loading preset: {exc}")

    def _sync_shifter_sliders(self) -> None:
        vec = self.state.shifter_vectors[self.state.active_shifter_channel]
        self._suppress_events = True
        try:
            for comp, skey, val in (
                ("r", "shifter_r", vec.r),
                ("g", "shifter_g", vec.g),
                ("b", "shifter_b", vec.b),
            ):
                k = f"shifter_{comp}"
                spec = SLIDER_SPECS[skey]
                self._vars[k].set(spec.to_ui_int(val))
                self._value_labels[k].configure(text=spec.format_value(val))
        finally:
            self._suppress_events = False

    def sync_ui_from_state(self) -> None:
        self._suppress_events = True
        try:
            self.ref_file_label.configure(
                text=Path(self.state.reference_path).name if self.state.reference_path else "No image selected"
            )
            self._vars["auto_run"].set(self.state.auto_run_on_select)
            self._vars["separate_skin"].set(self.state.separate_skin_and_surroundings)
            self._vars["protect_skin"].set(self.state.protect_skin_tones)

            profiles = get_profiles_for_brand(self.state.cst_brand)
            self.match_profile_cb.configure(values=profiles)
            self.grade_profile_cb.configure(values=profiles)
            self._vars["match_brand"].set(self.state.cst_brand)
            self._vars["grade_brand"].set(self.state.cst_brand)
            self._vars["match_profile"].set(self.state.cst_profile)
            self._vars["grade_profile"].set(self.state.cst_profile)

            scalar_map = [
                ("match_strength", "match_strength", self.state.match_strength),
                ("exposure", "exposure", self.state.exposure),
                ("highlight", "highlight", self.state.highlight),
                ("shadow", "shadow", self.state.shadow),
                ("contrast", "contrast", self.state.contrast),
                ("temperature", "temperature", self.state.temperature),
                ("tint", "tint", self.state.tint),
                ("saturation", "saturation", self.state.saturation),
                ("skin_tone", "skin_tone", self.state.skin_tone),
                ("film_look", "film_look", self.state.film_look),
                ("glow_intensity", "glow_intensity", self.state.glow_intensity),
                ("halation_intensity", "halation_intensity", self.state.halation_lab.intensity),
                ("bloom_intensity", "bloom_intensity", self.state.bloom_lab.intensity),
                ("comp_wp", "compressor_white_point", self.state.compressor.white_point),
                ("comp_rng", "compressor_range", self.state.compressor.range_val),
                ("comp_soft", "compressor_soft_clip", self.state.compressor.soft_clip),
                ("bleach_amt", "bleach_bypass_amount", self.state.bleach.bypass_amount),
                ("bleach_c", "bleach_contrast_boost", self.state.bleach.contrast_boost),
                ("black_fade", "black_lift_fade", self.state.black.lift_fade),
                ("vig_amt", "vignette_amount", self.state.vignette.amount),
                ("vig_size", "vignette_size", self.state.vignette.size),
                ("vig_soft", "vignette_softness", self.state.vignette.softness),
                ("gm_size", "grain_size", self.state.grain_module.size),
                ("gm_color", "grain_color", self.state.grain_module.color),
                ("gm_soft", "grain_soft", self.state.grain_module.soft),
                ("gm_res", "grain_resolution", self.state.grain_module.resolution),
                ("gt_sh", "grain_tones_shadows", self.state.grain_tones.shadows),
                ("gt_mid", "grain_tones_midtones", self.state.grain_tones.midtones),
                ("gt_hi", "grain_tones_highlights", self.state.grain_tones.highlights),
                ("fs_exp", "film_stock_exposure", self.state.film_stock.exposure),
                ("fs_pexp", "film_stock_print_exposure", self.state.film_stock.print_exposure),
                ("fs_coup", "film_stock_couplers", self.state.film_stock.couplers),
                ("fs_dev", "film_stock_development", self.state.film_stock.development),
                ("fp_den", "film_stock_print_density", self.state.film_stock_print.density),
            ]
            for k, skey, val in scalar_map:
                spec = SLIDER_SPECS[skey]
                self._vars[k].set(spec.to_ui_int(val))
                self._value_labels[k].configure(
                    text=format_match_strength(val)
                    if skey == "match_strength"
                    else spec.format_value(val)
                )

            self._vars["nr_enabled"].set(self.state.nr_enabled)
            self._vars["grain_enabled"].set(self.state.grain_enabled)
            self._vars["glow_enabled"].set(self.state.glow_enabled)
            self._vars["hal_en"].set(self.state.halation_lab.enabled)
            self._vars["hal_style"].set(self.state.halation_lab.style)
            self._vars["blm_en"].set(self.state.bloom_lab.enabled)
            self._vars["blm_preset"].set(self.state.bloom_lab.preset)
            self._vars["comp_en"].set(self.state.compressor.enabled)
            self._vars["bleach_en"].set(self.state.bleach.enabled)
            self._vars["black_en"].set(self.state.black.enabled)
            self._vars["vig_en"].set(self.state.vignette.enabled)
            self._vars["gm_en"].set(self.state.grain_module.enabled)
            self._vars["gt_en"].set(self.state.grain_tones.enabled)
            self._vars["fs_en"].set(self.state.film_stock.enabled)
            self._vars["fs_preset"].set(self.state.film_stock.preset)
            self._vars["fp_en"].set(self.state.film_stock_print.enabled)
            self._vars["fg_en"].set(self.state.format_gate.enabled)
            self._vars["fg_aspect"].set(self.state.format_gate.aspect_ratio)
            self._vars["shifter_ch"].set(self.state.active_shifter_channel)
            self._vars["active_fm"].set(self.state.active_film_module)
            self._vars["custom_lut"].set(self.state.custom_lut)
            self._refresh_section_headers()
        finally:
            self._suppress_events = False
        self._sync_shifter_sliders()


def launch_tk_ui(resolve_app: Any | None = None, fusion_app: Any | None = None) -> int:
    """Launch the standalone/Free Tkinter UI window."""
    root = tk.Tk()
    bridge = ResolveBridge(resolve_app=resolve_app, fusion_app=fusion_app)
    PocketGradeTkPanel(root=root, bridge=bridge)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(launch_tk_ui())
