"""Sole DaVinci Resolve Studio / Fusion API integration module.

All Resolve API calls are feature-detected with hasattr/try-except and wrapped in
structured BridgeResult responses so UI callers remain responsive and crash-free.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass, field
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .lut_engine import (
    CubeLUT,
    build_balance_lut,
    build_cst_in_lut,
    build_cst_out_lut,
    build_exposure_lut,
    build_film_look_lut,
    build_identity_lut,
    build_shifter_lut,
    build_skin_lut,
    synthesize_match_lut,
    write_cube,
)
from .state import REQUIRED_NODE_LABELS, GradeState, save_preset

logger = logging.getLogger(__name__)

COLOR_LUT_NODES: tuple[str, ...] = (
    "CST_IN",
    "EXPOSURE",
    "BALANCE",
    "SHIFTER",
    "FILM_LOOK",
    "SKIN",
    "CST_OUT",
)
SPATIAL_EFFECT_NODES: tuple[str, ...] = (
    "HALATION",
    "BLOOM",
    "GRAIN",
    "VIGNETTE",
    "NR",
)

# Diffusion preset profiles: (glow_size_scale, spread, r_tint, g_tint, b_tint)
_BLOOM_PRESET_PARAMS: dict[str, tuple[float, float, float, float, float]] = {
    "None": (10.0, 0.5, 1.0, 1.0, 1.0),
    "BLACKMIST": (16.0, 0.55, 1.0, 0.99, 0.97),
    "BLUEMIST": (18.0, 0.60, 0.85, 0.94, 1.15),
    "DREAMY": (28.0, 0.72, 1.05, 1.00, 1.02),
    "HAZY": (35.0, 0.80, 1.02, 1.02, 1.00),
    "GLOWY": (22.0, 0.62, 1.06, 1.02, 0.96),
    "SMOKE": (30.0, 0.75, 0.96, 0.98, 1.02),
    "VIBRANT": (14.0, 0.48, 1.10, 1.02, 1.06),
    "MYSTICAL": (26.0, 0.68, 0.95, 0.98, 1.12),
    "PEARL": (20.0, 0.58, 1.04, 1.03, 1.01),
    "PROMIST": (15.0, 0.52, 1.02, 1.00, 0.98),
    "SATURN": (24.0, 0.65, 1.12, 0.98, 0.88),
    "SOFTMIST": (22.0, 0.64, 1.01, 1.00, 0.99),
    "BLOOM": (20.0, 0.60, 1.04, 1.01, 0.98),
    "WARMMIST": (18.0, 0.56, 1.14, 1.00, 0.84),
}

_HALATION_STYLE_PARAMS: dict[str, tuple[float, float, float, float]] = {
    # (glow_size, r_tint, g_tint, b_tint)
    "None": (8.0, 1.0, 0.35, 0.15),
    "35mm Classic": (12.0, 1.25, 0.32, 0.10),
    "Warm Halation": (15.0, 1.30, 0.48, 0.16),
    "Subtle Red": (8.0, 1.15, 0.22, 0.08),
}


@dataclass(frozen=True)
class BridgeResult:
    """Structured result returned by every ResolveBridge operation."""

    ok: bool
    message: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class BridgeCapabilities:
    """Probed Resolve API and EffectBackend capabilities."""

    connected: bool = False
    product_name: str = ""
    version_string: str = ""
    is_studio: bool = False
    has_get_node_graph: bool = False
    has_set_node_enabled: bool = False
    has_refresh_lut_list: bool = False
    has_apply_drx: bool = False
    has_fusion_comp: bool = False
    active_backend: str = "None"
    lut_dir_writable: bool = False
    lut_dir: Path | None = None
    notes: list[str] = field(default_factory=list)


def get_default_scripting_modules_dir() -> Path:
    """Return platform-specific DaVinci Resolve Developer/Scripting/Modules directory."""
    env_api = os.getenv("RESOLVE_SCRIPT_API")
    if env_api:
        return Path(env_api) / "Modules"
    if sys.platform.startswith("darwin"):
        return Path(
            "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting/Modules"
        )
    if sys.platform.startswith("win"):
        prog_data = Path(os.getenv("PROGRAMDATA", r"C:\ProgramData"))
        return (
            prog_data
            / "Blackmagic Design"
            / "DaVinci Resolve"
            / "Support"
            / "Developer"
            / "Scripting"
            / "Modules"
        )
    return Path("/opt/resolve/Developer/Scripting/Modules")


def get_default_lut_root() -> Path:
    """Return platform-specific DaVinci Resolve master LUT directory."""
    env_lut = os.getenv("BMD_RESOLVE_LUT_DIR")
    if env_lut:
        return Path(env_lut)
    if sys.platform.startswith("darwin"):
        return Path("/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT")
    if sys.platform.startswith("win"):
        prog_data = Path(os.getenv("PROGRAMDATA", r"C:\ProgramData"))
        return prog_data / "Blackmagic Design" / "DaVinci Resolve" / "Support" / "LUT"
    return Path("/opt/resolve/LUT")


def _safe_call(obj: Any, method_name: str, *args: Any, default: Any = None) -> tuple[bool, Any]:
    """Feature-detect and invoke a Resolve scripting method safely."""
    if obj is None:
        return False, default
    fn = getattr(obj, method_name, None)
    if fn is None or not callable(fn):
        return False, default
    try:
        return True, fn(*args)
    except Exception as exc:  # pragma: no cover - defensive boundary for COM/IPC errors
        logger.debug("Resolve API call %s failed: %s", method_name, exc)
        return False, default


def _load_dvr_script_module() -> Any | None:
    """Import DaVinciResolveScript from PYTHONPATH or platform Developer/Scripting/Modules."""
    try:
        import DaVinciResolveScript as dvr_script  # type: ignore[import-not-found]

        return dvr_script
    except ImportError:
        pass

    mod_dir = get_default_scripting_modules_dir()
    mod_file = mod_dir / "DaVinciResolveScript.py"
    if not mod_file.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("DaVinciResolveScript", str(mod_file))
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        sys.modules["DaVinciResolveScript"] = module
        spec.loader.exec_module(module)
        return sys.modules.get("DaVinciResolveScript", module)
    except Exception as exc:
        logger.warning("Failed loading DaVinciResolveScript from %s: %s", mod_file, exc)
        return None


class EffectBackend(ABC):
    """Abstraction for spatial film/optical effects (Halation, Bloom, Grain, Vignette)."""

    name: str = "None"

    @abstractmethod
    def probe(self, bridge: ResolveBridge, timeline_item: Any, graph: Any) -> bool:
        """Return True if this backend is supported on the current Resolve clip."""

    @abstractmethod
    def apply_effects(
        self, bridge: ResolveBridge, timeline_item: Any, graph: Any, state: GradeState
    ) -> BridgeResult:
        """Apply spatial effect parameters from `state`."""

    @abstractmethod
    def set_bypass(
        self,
        bridge: ResolveBridge,
        timeline_item: Any,
        graph: Any,
        bypassed: bool,
        state: GradeState,
    ) -> BridgeResult:
        """Bypass or restore spatial effects without discarding user state."""


class FusionBackend(EffectBackend):
    """Backend A: Drives scriptable Fusion composition tools on the timeline item."""

    name = "Fusion"

    def probe(self, bridge: ResolveBridge, timeline_item: Any, graph: Any) -> bool:
        if timeline_item is None:
            return False
        has_count = hasattr(timeline_item, "GetFusionCompCount")
        has_add = hasattr(timeline_item, "AddFusionComp")
        has_get = hasattr(timeline_item, "GetFusionCompByIndex")
        return bool(has_count and has_add and has_get)

    def _get_or_create_comp(self, timeline_item: Any) -> Any | None:
        ok, count = _safe_call(timeline_item, "GetFusionCompCount", default=0)
        if ok and isinstance(count, int) and count >= 1:
            ok_c, comp = _safe_call(timeline_item, "GetFusionCompByIndex", 1)
            if ok_c and comp is not None:
                return comp
        ok_add, comp = _safe_call(timeline_item, "AddFusionComp")
        return comp if ok_add else None

    @staticmethod
    def _find_tool(comp: Any, name: str) -> Any | None:
        ok, tool = _safe_call(comp, "FindTool", name)
        if ok and tool is not None:
            return tool
        ok_list, tools = _safe_call(comp, "GetToolList", default={})
        if ok_list and isinstance(tools, dict):
            for candidate in tools.values():
                if getattr(candidate, "Name", None) == name:
                    return candidate
        return None

    def _ensure_effect_chain(self, comp: Any) -> dict[str, Any]:
        """Ensure PocketGrade tools exist and are wired cleanly before MediaOut1."""
        media_in = self._find_tool(comp, "MediaIn1")
        media_out = self._find_tool(comp, "MediaOut1")

        tool_specs = [
            ("PG_Halation", "SoftGlow", 1.0, 0.0),
            ("PG_Bloom", "SoftGlow", 2.0, 0.0),
            ("PG_Grain", "FilmGrain", 3.0, 0.0),
            ("PG_Vignette", "ColorCorrector", 4.0, 0.0),
        ]
        found: dict[str, Any] = {}
        created_any = False

        _safe_call(comp, "Lock")
        try:
            for tool_name, tool_type, x_pos, y_pos in tool_specs:
                existing = self._find_tool(comp, tool_name)
                if existing is not None:
                    found[tool_name] = existing
                    continue
                ok_add, new_tool = _safe_call(comp, "AddTool", tool_type, x_pos, y_pos)
                if ok_add and new_tool is not None:
                    _safe_call(new_tool, "SetAttrs", {"TOOLS_Name": tool_name})
                    found[tool_name] = new_tool
                    created_any = True

            if created_any and media_in is not None and media_out is not None:
                prev_tool = media_in
                for tool_name, _, _, _ in tool_specs:
                    node = found.get(tool_name)
                    if node is not None:
                        _safe_call(node, "ConnectInput", "Input", prev_tool)
                        prev_tool = node
                _safe_call(media_out, "ConnectInput", "Input", prev_tool)

            # Attach EllipseMask to PG_Vignette if missing
            vig_tool = found.get("PG_Vignette")
            if vig_tool is not None:
                mask_tool = self._find_tool(comp, "PG_VignetteMask")
                if mask_tool is None:
                    ok_m, mask_tool = _safe_call(comp, "AddTool", "EllipseMask", 4.0, -1.0)
                    if ok_m and mask_tool is not None:
                        _safe_call(mask_tool, "SetAttrs", {"TOOLS_Name": "PG_VignetteMask"})
                        _safe_call(mask_tool, "SetInput", "Invert", 1)
                        _safe_call(vig_tool, "ConnectInput", "EffectMask", mask_tool)
                if mask_tool is not None:
                    found["PG_VignetteMask"] = mask_tool
        finally:
            _safe_call(comp, "Unlock")
        return found

    def apply_effects(
        self, bridge: ResolveBridge, timeline_item: Any, graph: Any, state: GradeState
    ) -> BridgeResult:
        comp = self._get_or_create_comp(timeline_item)
        if comp is None:
            return BridgeResult(
                False,
                "Could not open or create Fusion composition on active clip.",
            )
        tools = self._ensure_effect_chain(comp)
        if not tools:
            return BridgeResult(
                False,
                "Fusion composition tools could not be initialized.",
            )

        _safe_call(comp, "Lock")
        try:
            # 1. Halation
            hal = tools.get("PG_Halation")
            if hal is not None:
                hal_on = state.halation_lab.enabled and state.halation_lab.style != "None" and state.halation_lab.intensity > 1e-4
                _safe_call(hal, "SetAttrs", {"TOOLB_PassThrough": not hal_on})
                if hal_on:
                    h_size, r_t, g_t, b_t = _HALATION_STYLE_PARAMS.get(
                        state.halation_lab.style, _HALATION_STYLE_PARAMS["35mm Classic"]
                    )
                    amt = float(state.halation_lab.intensity)
                    _safe_call(hal, "SetInput", "Filter", 1)
                    _safe_call(hal, "SetInput", "Threshold", 0.72 - 0.18 * amt)
                    _safe_call(hal, "SetInput", "Gain", amt * 1.4)
                    _safe_call(hal, "SetInput", "XGlowSize", h_size * (0.5 + amt))
                    _safe_call(hal, "SetInput", "RedScale", r_t)
                    _safe_call(hal, "SetInput", "GreenScale", g_t)
                    _safe_call(hal, "SetInput", "BlueScale", b_t)

            # 2. Bloom (Bloom Lab + Global Glow toggle/intensity)
            bloom = tools.get("PG_Bloom")
            if bloom is not None:
                lab_bloom_on = (
                    state.bloom_lab.enabled
                    and state.bloom_lab.preset != "None"
                    and state.bloom_lab.intensity > 1e-4
                )
                global_glow_on = state.glow_enabled and state.glow_intensity > 1e-4
                bloom_on = lab_bloom_on or global_glow_on
                _safe_call(bloom, "SetAttrs", {"TOOLB_PassThrough": not bloom_on})
                if bloom_on:
                    preset = state.bloom_lab.preset if lab_bloom_on else "BLOOM"
                    g_size, _spread, r_t, g_t, b_t = _BLOOM_PRESET_PARAMS.get(
                        preset, _BLOOM_PRESET_PARAMS["BLOOM"]
                    )
                    eff_int = max(
                        state.bloom_lab.intensity if lab_bloom_on else 0.0,
                        state.glow_intensity if global_glow_on else 0.0,
                    )
                    _safe_call(bloom, "SetInput", "Threshold", max(0.2, 0.78 - 0.35 * eff_int))
                    _safe_call(bloom, "SetInput", "Gain", eff_int * 1.25)
                    _safe_call(bloom, "SetInput", "XGlowSize", g_size * (0.4 + 0.8 * eff_int))
                    _safe_call(bloom, "SetInput", "RedScale", r_t)
                    _safe_call(bloom, "SetInput", "GreenScale", g_t)
                    _safe_call(bloom, "SetInput", "BlueScale", b_t)

            # 3. Film Grain (Global Grain + Film Module Grain + Grain Tones)
            grain = tools.get("PG_Grain")
            if grain is not None:
                grain_on = (
                    state.grain_enabled
                    or state.grain_module.enabled
                    or state.grain_tones.enabled
                )
                _safe_call(grain, "SetAttrs", {"TOOLB_PassThrough": not grain_on})
                if grain_on:
                    gm = state.grain_module
                    gt = state.grain_tones
                    strength = 0.25 if (state.grain_enabled and not gm.enabled) else 0.35
                    _safe_call(grain, "SetInput", "MasterStrength", strength)
                    _safe_call(grain, "SetInput", "Size", 0.5 + (gm.size / 100.0) * 2.5)
                    _safe_call(grain, "SetInput", "Softness", gm.soft)
                    _safe_call(grain, "SetInput", "ColorStrength", gm.color / 100.0)
                    _safe_call(grain, "SetInput", "Resolution", gm.resolution / 100.0)
                    _safe_call(grain, "SetInput", "Shadows", gt.shadows / 100.0)
                    _safe_call(grain, "SetInput", "Midtones", gt.midtones / 100.0)
                    _safe_call(grain, "SetInput", "Highlights", gt.highlights / 100.0)

            # 4. Vignette
            vig = tools.get("PG_Vignette")
            vig_mask = tools.get("PG_VignetteMask")
            if vig is not None:
                vig_on = state.vignette.enabled and abs(state.vignette.amount) > 1e-4
                _safe_call(vig, "SetAttrs", {"TOOLB_PassThrough": not vig_on})
                if vig_on:
                    # Negative amount darkens edges, positive brightens
                    gain = max(0.05, 1.0 + state.vignette.amount * 0.85)
                    _safe_call(vig, "SetInput", "MasterRGBGain", gain)
                    if vig_mask is not None:
                        radius = 0.35 + (state.vignette.size / 100.0) * 0.60
                        soft = 0.02 + (state.vignette.softness / 100.0) * 0.45
                        _safe_call(vig_mask, "SetInput", "Width", radius)
                        _safe_call(vig_mask, "SetInput", "Height", radius)
                        _safe_call(vig_mask, "SetInput", "SoftEdge", soft)
        finally:
            _safe_call(comp, "Unlock")

        # Also handle NR Color node toggle if labeled in graph
        if graph is not None:
            nr_idx = bridge.node_map.get("NR")
            if nr_idx is not None:
                _safe_call(graph, "SetNodeEnabled", nr_idx, bool(state.nr_enabled))

        return BridgeResult(True, "Fusion spatial effects updated", {"backend": self.name})

    def set_bypass(
        self,
        bridge: ResolveBridge,
        timeline_item: Any,
        graph: Any,
        bypassed: bool,
        state: GradeState,
    ) -> BridgeResult:
        if bypassed:
            comp = self._get_or_create_comp(timeline_item)
            if comp is not None:
                _safe_call(comp, "Lock")
                try:
                    for name in ("PG_Halation", "PG_Bloom", "PG_Grain", "PG_Vignette"):
                        tool = self._find_tool(comp, name)
                        if tool is not None:
                            _safe_call(tool, "SetAttrs", {"TOOLB_PassThrough": True})
                finally:
                    _safe_call(comp, "Unlock")
            if graph is not None and "NR" in bridge.node_map:
                _safe_call(graph, "SetNodeEnabled", bridge.node_map["NR"], False)
            return BridgeResult(True, "Fusion spatial effects bypassed")
        return self.apply_effects(bridge, timeline_item, graph, state)


class DrxNodeBackend(EffectBackend):
    """Backend B: Controls pre-built labeled Color OFX nodes via SetNodeEnabled & tier selection."""

    name = "DRX-Node"

    def probe(self, bridge: ResolveBridge, timeline_item: Any, graph: Any) -> bool:
        if graph is None:
            return False
        return hasattr(graph, "SetNodeEnabled")

    @staticmethod
    def _quantize_tier(intensity: float) -> str:
        if intensity <= 0.05:
            return "OFF"
        if intensity < 0.34:
            return "LOW"
        if intensity < 0.67:
            return "MED"
        return "HIGH"

    def _apply_tiered_or_single(
        self, graph: Any, node_map: dict[str, int], base_label: str, enabled: bool, intensity: float
    ) -> str:
        tier = self._quantize_tier(intensity) if enabled else "OFF"
        tiers = ("LOW", "MED", "HIGH")
        has_tiers = any(f"{base_label}_{t}" in node_map for t in tiers)
        if has_tiers:
            for t in tiers:
                idx = node_map.get(f"{base_label}_{t}")
                if idx is not None:
                    _safe_call(graph, "SetNodeEnabled", idx, t == tier)
            idx_base = node_map.get(base_label)
            if idx_base is not None:
                _safe_call(graph, "SetNodeEnabled", idx_base, False)
            return tier
        idx = node_map.get(base_label)
        if idx is not None:
            _safe_call(graph, "SetNodeEnabled", idx, tier != "OFF")
            return "ON" if tier != "OFF" else "OFF"
        return "MISSING"

    def apply_effects(
        self, bridge: ResolveBridge, timeline_item: Any, graph: Any, state: GradeState
    ) -> BridgeResult:
        if graph is None:
            return BridgeResult(False, "No active node graph for DRX spatial effects.")
        nm = bridge.node_map
        hal_active = state.halation_lab.enabled and state.halation_lab.style != "None"
        hal_tier = self._apply_tiered_or_single(
            graph, nm, "HALATION", hal_active, state.halation_lab.intensity
        )
        bloom_active = (
            (state.bloom_lab.enabled and state.bloom_lab.preset != "None")
            or state.glow_enabled
        )
        bloom_int = max(
            state.bloom_lab.intensity if state.bloom_lab.enabled else 0.0,
            state.glow_intensity if state.glow_enabled else 0.0,
        )
        bloom_tier = self._apply_tiered_or_single(graph, nm, "BLOOM", bloom_active, bloom_int)

        grain_active = (
            state.grain_enabled or state.grain_module.enabled or state.grain_tones.enabled
        )
        grain_int = 0.5 if state.grain_enabled else max(0.3, state.grain_module.resolution / 100.0)
        grain_tier = self._apply_tiered_or_single(graph, nm, "GRAIN", grain_active, grain_int)

        vig_active = state.vignette.enabled and abs(state.vignette.amount) > 0.05
        vig_tier = self._apply_tiered_or_single(
            graph, nm, "VIGNETTE", vig_active, abs(state.vignette.amount)
        )
        if "NR" in nm:
            _safe_call(graph, "SetNodeEnabled", nm["NR"], bool(state.nr_enabled))

        return BridgeResult(
            True,
            f"DRX tiers (Hal:{hal_tier} Blm:{bloom_tier} Grn:{grain_tier} Vig:{vig_tier})",
            {"backend": self.name},
        )

    def set_bypass(
        self,
        bridge: ResolveBridge,
        timeline_item: Any,
        graph: Any,
        bypassed: bool,
        state: GradeState,
    ) -> BridgeResult:
        if graph is None:
            return BridgeResult(False, "No active node graph to bypass.")
        if bypassed:
            for base in SPATIAL_EFFECT_NODES:
                for key, idx in bridge.node_map.items():
                    if key == base or key.startswith(f"{base}_"):
                        _safe_call(graph, "SetNodeEnabled", idx, False)
            return BridgeResult(True, "DRX spatial nodes bypassed")
        return self.apply_effects(bridge, timeline_item, graph, state)


class ResolveBridge:
    """High-level safe wrapper around DaVinci Resolve Studio scripting API."""

    def __init__(
        self,
        resolve_app: Any | None = None,
        fusion_app: Any | None = None,
        lut_root: Path | None = None,
        drx_template_path: Path | None = None,
        auto_discover_resolve: bool = True,
    ) -> None:
        self._resolve = resolve_app
        self._fusion = fusion_app
        self._lut_root_override = lut_root
        self._drx_template_path = drx_template_path
        self._auto_discover_resolve = auto_discover_resolve
        self._session_lut_dir: Path | None = None
        self._node_versions: dict[str, int] = {}
        self._active_lut_files: dict[str, Path] = {}
        self.node_map: dict[str, int] = {}
        self.positional_fallback: bool = False
        self.capabilities = BridgeCapabilities()
        self._backend: EffectBackend | None = None
        self._fusion_backend = FusionBackend()
        self._drx_backend = DrxNodeBackend()
        self._pre_bypass_enabled: dict[str, bool] = {}

    @property
    def active_backend_name(self) -> str:
        """Human-readable label of active spatial EffectBackend."""
        return self._backend.name if self._backend else "None"

    def connect(self, backend_preference: str = "Auto") -> BridgeResult:
        """Connect to DaVinci Resolve, probe API capabilities, and choose EffectBackend."""
        if self._resolve is None and self._auto_discover_resolve:
            dvr_script = _load_dvr_script_module()
            if dvr_script is not None:
                try:
                    self._resolve = dvr_script.scriptapp("Resolve")
                except Exception as exc:
                    return BridgeResult(
                        False,
                        f"Failed connecting to Resolve scripting IPC: {exc}",
                    )
        if self._resolve is None:
            self.capabilities.connected = False
            return BridgeResult(
                False,
                "DaVinci Resolve is not running or external scripting is disabled in Preferences.",
            )

        if self._fusion is None:
            _, self._fusion = _safe_call(self._resolve, "Fusion")

        _, prod_name = _safe_call(self._resolve, "GetProductName", default="DaVinci Resolve")
        _, ver_str = _safe_call(self._resolve, "GetVersionString", default="unknown")
        is_studio = "studio" in str(prod_name).lower()

        self.capabilities.connected = True
        self.capabilities.product_name = str(prod_name)
        self.capabilities.version_string = str(ver_str)
        self.capabilities.is_studio = is_studio
        logger.info("Connected to %s v%s", prod_name, ver_str)

        # Resolve writable LUT session directory
        lut_dir, writable = self._resolve_session_lut_dir()
        self._session_lut_dir = lut_dir
        self.capabilities.lut_dir = lut_dir
        self.capabilities.lut_dir_writable = writable

        # Probe active project/timeline/clip & Graph methods
        ctx_res = self._get_active_context()
        if not ctx_res.ok:
            # Connected to Resolve, just no clip/timeline open yet
            self.capabilities.active_backend = self._probe_backend(None, None, backend_preference)
            return BridgeResult(
                True,
                f"Connected ({prod_name} {ver_str}), awaiting clip: {ctx_res.message}",
                {"capabilities": self.capabilities},
            )

        project = ctx_res.data["project"]
        timeline_item = ctx_res.data["timeline_item"]
        graph = ctx_res.data["graph"]

        self.capabilities.has_get_node_graph = hasattr(timeline_item, "GetNodeGraph")
        self.capabilities.has_set_node_enabled = hasattr(graph, "SetNodeEnabled")
        self.capabilities.has_refresh_lut_list = hasattr(project, "RefreshLUTList")
        self.capabilities.has_apply_drx = hasattr(graph, "ApplyGradeFromDRX")
        self.capabilities.has_fusion_comp = self._fusion_backend.probe(self, timeline_item, graph)

        node_res = self.ensure_node_tree()
        self.capabilities.active_backend = self._probe_backend(
            timeline_item, graph, backend_preference
        )

        if not is_studio:
            msg = (
                f"Free edition detected ({prod_name} {ver_str}): Studio features may be restricted. "
                f"Backend: {self.capabilities.active_backend}"
            )
            return BridgeResult(True, msg, {"capabilities": self.capabilities})

        return BridgeResult(
            True,
            f"Connected {prod_name} {ver_str} | Backend: {self.capabilities.active_backend} | {node_res.message}",
            {"capabilities": self.capabilities},
        )

    def _probe_backend(
        self, timeline_item: Any, graph: Any, preference: str = "Auto"
    ) -> str:
        """Select the best available spatial EffectBackend according to capability & preference."""
        if preference == "DRX" and self._drx_backend.probe(self, timeline_item, graph):
            self._backend = self._drx_backend
            return self._backend.name
        if preference == "Fusion" and self._fusion_backend.probe(self, timeline_item, graph):
            self._backend = self._fusion_backend
            return self._backend.name
        # Auto mode: prefer FusionBackend (continuous sliders) when scriptable, else DrxNodeBackend
        if self._fusion_backend.probe(self, timeline_item, graph):
            self._backend = self._fusion_backend
        elif self._drx_backend.probe(self, timeline_item, graph):
            self._backend = self._drx_backend
        else:
            self._backend = None
        return self.active_backend_name

    def set_backend_preference(self, preference: str) -> BridgeResult:
        """Switch spatial EffectBackend dynamically ('Auto', 'Fusion', or 'DRX')."""
        ctx = self._get_active_context()
        item = ctx.data.get("timeline_item") if ctx.ok else None
        graph = ctx.data.get("graph") if ctx.ok else None
        chosen = self._probe_backend(item, graph, preference)
        self.capabilities.active_backend = chosen
        return BridgeResult(True, f"Active spatial backend: {chosen}", {"backend": chosen})

    def _resolve_session_lut_dir(self) -> tuple[Path, bool]:
        """Find a writable session LUT directory under Resolve's LUT tree or user/temp fallback."""
        root = self._lut_root_override or get_default_lut_root()
        preferred = root / "PocketGrade" / "_session"
        if self._is_dir_writable(preferred):
            return preferred, True
        for fallback in (
            Path.home() / ".pocket_grade" / "luts" / "_session",
            Path(tempfile.gettempdir()) / "pocket_grade_luts" / "_session",
        ):
            if self._is_dir_writable(fallback):
                return fallback, False
        return preferred, False

    @staticmethod
    def _is_dir_writable(path: Path) -> bool:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / f".write_probe_{os.getpid()}.tmp"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return True
        except OSError:
            return False

    def _get_active_context(self) -> BridgeResult:
        """Resolve CurrentProject -> CurrentTimeline -> CurrentVideoItem -> Graph."""
        if self._resolve is None:
            return BridgeResult(False, "Not connected to DaVinci Resolve.")
        ok_pm, pm = _safe_call(self._resolve, "GetProjectManager")
        if not ok_pm or pm is None:
            return BridgeResult(False, "ProjectManager unavailable.")
        ok_p, project = _safe_call(pm, "GetCurrentProject")
        if not ok_p or project is None:
            return BridgeResult(False, "No open DaVinci Resolve project.")
        ok_t, timeline = _safe_call(project, "GetCurrentTimeline")
        if not ok_t or timeline is None:
            return BridgeResult(False, "No active timeline in current project.")
        ok_i, item = _safe_call(timeline, "GetCurrentVideoItem")
        if not ok_i or item is None:
            return BridgeResult(False, "No active video clip selected on the Color page.")

        # Resolve >= 17/18 exposes TimelineItem.GetNodeGraph(layerIdx); older uses item directly
        graph = None
        if hasattr(item, "GetNodeGraph"):
            ok_g, graph = _safe_call(item, "GetNodeGraph", 1)
            if not ok_g:
                graph = None
        if graph is None:
            graph = item

        return BridgeResult(
            True,
            "Active clip ready",
            {
                "project": project,
                "timeline": timeline,
                "timeline_item": item,
                "graph": graph,
            },
        )

    def _scan_node_labels(self, graph: Any) -> tuple[int, dict[str, int]]:
        ok_n, num_nodes = _safe_call(graph, "GetNumNodes", default=0)
        if not ok_n or not isinstance(num_nodes, int) or num_nodes <= 0:
            return 0, {}
        found: dict[str, int] = {}
        for idx in range(1, num_nodes + 1):
            ok_l, label = _safe_call(graph, "GetNodeLabel", idx, default="")
            if ok_l and isinstance(label, str) and label.strip():
                found[label.strip().upper()] = idx
        return num_nodes, found

    def ensure_node_tree(self, drx_path: Path | None = None) -> BridgeResult:
        """Verify standardized labeled nodes exist; import DRX template or degrade cleanly."""
        ctx = self._get_active_context()
        if not ctx.ok:
            return ctx
        graph = ctx.data["graph"]
        num_nodes, found = self._scan_node_labels(graph)
        missing = [lbl for lbl in REQUIRED_NODE_LABELS if lbl not in found]

        imported_drx = False
        candidate_drx = drx_path or self._drx_template_path
        if missing and candidate_drx is not None and Path(candidate_drx).is_file():
            ok_drx, applied = _safe_call(graph, "ApplyGradeFromDRX", str(candidate_drx), 0)
            if ok_drx and applied:
                imported_drx = True
                num_nodes, found = self._scan_node_labels(graph)
                missing = [lbl for lbl in REQUIRED_NODE_LABELS if lbl not in found]

        if not missing:
            self.node_map = found
            self.positional_fallback = False
            status = "Imported base DRX tree (11/11 nodes)" if imported_drx else "Verified 11/11 labeled nodes"
            return BridgeResult(True, status, {"node_map": dict(found)})

        # Positional fallback if user created 11 unlabeled serial nodes
        if num_nodes >= len(REQUIRED_NODE_LABELS) and not found:
            self.node_map = {
                lbl: idx + 1 for idx, lbl in enumerate(REQUIRED_NODE_LABELS)
            }
            self.positional_fallback = True
            return BridgeResult(
                True,
                f"Positional fallback across {num_nodes} unlabeled nodes (see README to label nodes)",
                {"node_map": dict(self.node_map), "missing": missing},
            )

        # Partial mapping: map whatever labels exist; bind missing core LUT nodes if node 1 exists
        self.node_map = dict(found)
        self.positional_fallback = False
        if not self.node_map and num_nodes >= 1:
            self.node_map["EXPOSURE"] = 1
        return BridgeResult(
            True,
            f"Partial node tree ({len(found)}/11 labeled; missing {', '.join(missing[:4])})",
            {"node_map": dict(self.node_map), "missing": missing},
        )

    def _apply_lut_to_node(
        self, project: Any, graph: Any, node_label: str, cube_lut: CubeLUT
    ) -> BridgeResult:
        """Write versioned .cube atomically, refresh LUT list, apply via SetLUT, prune old."""
        node_idx = self.node_map.get(node_label)
        if node_idx is None:
            return BridgeResult(
                False,
                f"Node '{node_label}' not found in clip node tree.",
            )
        if self._session_lut_dir is None:
            self._session_lut_dir, _ = self._resolve_session_lut_dir()

        ver = self._node_versions.get(node_label, 0) + 1
        self._node_versions[node_label] = ver
        new_path = self._session_lut_dir / f"{node_label}_{ver:04d}.cube"
        write_cube(cube_lut, new_path, title=f"PocketGrade_{node_label}_{ver:04d}", atomic=True)

        # Discover newly written LUT before SetLUT
        _safe_call(project, "RefreshLUTList")

        ok_set, set_res = _safe_call(graph, "SetLUT", node_idx, str(new_path))
        if not ok_set or not set_res:
            return BridgeResult(
                False,
                f"SetLUT failed on {node_label} (node {node_idx}). Ensure Resolve sees {self._session_lut_dir.parent}.",
            )

        # Prune stale versioned file after Resolve switches to the new version
        prev_path = self._active_lut_files.get(node_label)
        self._active_lut_files[node_label] = new_path
        if prev_path is not None and prev_path != new_path and prev_path.is_file():
            try:
                prev_path.unlink()
            except OSError:
                pass

        return BridgeResult(True, f"{node_label} LUT applied ({new_path.name})")

    def apply_nodes(
        self,
        state: GradeState,
        dirty_nodes: set[str] | None = None,
    ) -> BridgeResult:
        """Regenerate and push only changed LUT nodes + spatial effects + Format Gate."""
        ctx = self._get_active_context()
        if not ctx.ok:
            return ctx

        if not self.node_map:
            self.ensure_node_tree()

        project = ctx.data["project"]
        timeline = ctx.data["timeline"]
        timeline_item = ctx.data["timeline_item"]
        graph = ctx.data["graph"]

        targets = set(dirty_nodes) if dirty_nodes is not None else set(REQUIRED_NODE_LABELS)
        custom_lut_path = self._resolve_custom_lut_path(state.custom_lut)

        builders: dict[str, Any] = {
            "CST_IN": lambda: build_cst_in_lut(state),
            "EXPOSURE": lambda: build_exposure_lut(state),
            "BALANCE": lambda: build_balance_lut(state),
            "SHIFTER": lambda: build_shifter_lut(state),
            "FILM_LOOK": lambda: build_film_look_lut(state, custom_lut_path=custom_lut_path),
            "SKIN": lambda: build_skin_lut(state),
            "CST_OUT": lambda: build_cst_out_lut(state),
        }

        updated: list[str] = []
        warnings: list[str] = []

        for label in COLOR_LUT_NODES:
            if label not in targets:
                continue
            if label not in self.node_map:
                warnings.append(f"{label} unmapped")
                continue
            cube_lut = builders[label]()
            res = self._apply_lut_to_node(project, graph, label, cube_lut)
            if res.ok:
                updated.append(label)
            else:
                warnings.append(res.message)

        spatial_targets = {"HALATION", "BLOOM", "GRAIN", "VIGNETTE", "NR"}
        if targets & spatial_targets:
            if self._backend is None:
                self._probe_backend(timeline_item, graph, state.backend_preference)
            if self._backend is not None:
                eff_res = self._backend.apply_effects(self, timeline_item, graph, state)
                if eff_res.ok:
                    updated.append(f"Effects[{self.active_backend_name}]")
                else:
                    warnings.append(eff_res.message)
            else:
                warnings.append("No EffectBackend available")

        if "FORMAT_GATE" in targets or dirty_nodes is None:
            fg_res = self._apply_format_gate(project, timeline_item, state)
            if not fg_res.ok:
                warnings.append(fg_res.message)

        if warnings and not updated:
            return BridgeResult(False, "; ".join(warnings))
        summary = f"Updated {', '.join(updated) if updated else 'state'}"
        if warnings:
            summary += f" (warnings: {warnings[0]})"
        return BridgeResult(True, summary, {"updated": updated, "warnings": warnings})

    def _apply_format_gate(
        self, project: Any, timeline_item: Any, state: GradeState
    ) -> BridgeResult:
        """Apply aspect ratio crop blanking via TimelineItem.SetProperty."""
        if not hasattr(timeline_item, "SetProperty"):
            return BridgeResult(False, "TimelineItem.SetProperty unavailable for Format Gate")

        if not state.format_gate.enabled:
            _safe_call(timeline_item, "SetProperty", "CropLeft", 0.0)
            _safe_call(timeline_item, "SetProperty", "CropRight", 0.0)
            _safe_call(timeline_item, "SetProperty", "CropTop", 0.0)
            _safe_call(timeline_item, "SetProperty", "CropBottom", 0.0)
            return BridgeResult(True, "Format Gate disabled")

        _, w_str = _safe_call(project, "GetSetting", "timelineResolutionWidth", default="1920")
        _, h_str = _safe_call(project, "GetSetting", "timelineResolutionHeight", default="1080")
        try:
            width = float(w_str) if w_str else 1920.0
            height = float(h_str) if h_str else 1080.0
        except (TypeError, ValueError):
            width, height = 1920.0, 1080.0

        ratio_map = {
            "16:9": 16.0 / 9.0,
            "1.85:1": 1.85,
            "2.39:1": 2.39,
            "4:3": 4.0 / 3.0,
        }
        target_ar = ratio_map.get(state.format_gate.aspect_ratio, 16.0 / 9.0)
        cur_ar = width / max(height, 1.0)

        crop_lr = 0.0
        crop_tb = 0.0
        if target_ar > cur_ar + 1e-4:
            target_h = width / target_ar
            crop_tb = max(0.0, (height - target_h) * 0.5)
        elif target_ar < cur_ar - 1e-4:
            target_w = height * target_ar
            crop_lr = max(0.0, (width - target_w) * 0.5)

        _safe_call(timeline_item, "SetProperty", "CropLeft", crop_lr)
        _safe_call(timeline_item, "SetProperty", "CropRight", crop_lr)
        _safe_call(timeline_item, "SetProperty", "CropTop", crop_tb)
        _safe_call(timeline_item, "SetProperty", "CropBottom", crop_tb)
        return BridgeResult(True, f"Format Gate {state.format_gate.aspect_ratio}")

    def toggle_before_after(self, bypassed: bool, state: GradeState) -> BridgeResult:
        """Bypass or restore the generated grade without destroying node labels."""
        ctx = self._get_active_context()
        if not ctx.ok:
            return ctx
        project = ctx.data["project"]
        timeline_item = ctx.data["timeline_item"]
        graph = ctx.data["graph"]

        if not self.node_map:
            self.ensure_node_tree()

        if hasattr(graph, "SetNodeEnabled"):
            for label in COLOR_LUT_NODES:
                idx = self.node_map.get(label)
                if idx is not None:
                    _safe_call(graph, "SetNodeEnabled", idx, not bypassed)
        else:
            # Fallback if SetNodeEnabled is missing on older Resolve
            if bypassed:
                ident = build_identity_lut(title="BypassIdentity")
                for label in COLOR_LUT_NODES:
                    if label in self.node_map:
                        self._apply_lut_to_node(project, graph, label, ident)
            else:
                self.apply_nodes(state, dirty_nodes=set(COLOR_LUT_NODES))

        if self._backend is not None:
            self._backend.set_bypass(self, timeline_item, graph, bypassed, state)

        if bypassed:
            _safe_call(timeline_item, "SetProperty", "CropTop", 0.0)
            _safe_call(timeline_item, "SetProperty", "CropBottom", 0.0)
            _safe_call(timeline_item, "SetProperty", "CropLeft", 0.0)
            _safe_call(timeline_item, "SetProperty", "CropRight", 0.0)
            return BridgeResult(True, "Before (grade bypassed)")

        self._apply_format_gate(project, timeline_item, state)
        return BridgeResult(True, "After (grade active)")

    def restore_original(self, state: GradeState) -> BridgeResult:
        """Reset active clip LUTs and spatial effects to neutral while preserving node labels."""
        state.reset_grade(preserve_cst=True)
        ctx = self._get_active_context()
        if not ctx.ok:
            return ctx
        project = ctx.data["project"]
        timeline_item = ctx.data["timeline_item"]
        graph = ctx.data["graph"]

        if not self.node_map:
            self.ensure_node_tree()

        ident = build_identity_lut(title="ResetIdentity")
        for label in COLOR_LUT_NODES:
            if label in self.node_map:
                if label in ("CST_IN", "CST_OUT"):
                    lut = build_cst_in_lut(state) if label == "CST_IN" else build_cst_out_lut(state)
                    self._apply_lut_to_node(project, graph, label, lut)
                else:
                    self._apply_lut_to_node(project, graph, label, ident)
                if hasattr(graph, "SetNodeEnabled"):
                    _safe_call(graph, "SetNodeEnabled", self.node_map[label], True)

        if self._backend is not None:
            self._backend.set_bypass(self, timeline_item, graph, True, state)
        self._apply_format_gate(project, timeline_item, state)
        return BridgeResult(True, "Restored original grade (base nodes preserved)")

    def grab_still(self) -> BridgeResult:
        """Grab a Gallery Still from the current clip."""
        ctx = self._get_active_context()
        if not ctx.ok:
            return ctx
        timeline = ctx.data["timeline"]
        ok, still = _safe_call(timeline, "GrabStill")
        if not ok or still is None:
            return BridgeResult(False, "GrabStill failed (check Color gallery album permissions).")
        return BridgeResult(True, "Captured Gallery Still", {"still": still})

    def capture_current_frame_rgb(self) -> BridgeResult:
        """Retrieve current Color page frame as RGB uint8 NumPy array for palette extraction."""
        ctx = self._get_active_context()
        if not ctx.ok:
            return ctx
        project = ctx.data["project"]
        timeline = ctx.data["timeline"]

        ok_thumb, thumb = _safe_call(timeline, "GetCurrentClipThumbnailImage")
        if ok_thumb and isinstance(thumb, dict) and thumb.get("data"):
            try:
                width = int(thumb["width"])
                height = int(thumb["height"])
                raw = base64.b64decode(thumb["data"])
                arr = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
                return BridgeResult(True, "Decoded clip thumbnail", {"rgb": arr})
            except Exception as exc:
                logger.debug("Thumbnail decode failed: %s", exc)

        # Fallback: ExportCurrentFrameAsStill to temporary PNG
        with tempfile.TemporaryDirectory() as tmpdir:
            still_path = Path(tmpdir) / "palette_frame.png"
            ok_exp, exported = _safe_call(project, "ExportCurrentFrameAsStill", str(still_path))
            if ok_exp and exported and still_path.is_file():
                with Image.open(still_path) as img:
                    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
                return BridgeResult(True, "Exported current frame still", {"rgb": arr})

        return BridgeResult(False, "Could not capture current frame thumbnail from Resolve.")

    def list_custom_luts(self) -> list[str]:
        """Return sorted relative .cube LUT paths discovered in Resolve's LUT root."""
        root = self._lut_root_override or get_default_lut_root()
        if not root.is_dir():
            return ["None"]
        luts: list[str] = ["None"]
        try:
            for p in sorted(root.rglob("*.cube")):
                if "PocketGrade" in p.parts:
                    continue
                rel = p.relative_to(root).as_posix()
                luts.append(rel)
        except OSError:
            pass
        return luts

    def _resolve_custom_lut_path(self, rel_or_name: str) -> Path | None:
        if not rel_or_name or rel_or_name == "None":
            return None
        candidate = Path(rel_or_name)
        if candidate.is_file():
            return candidate
        root = self._lut_root_override or get_default_lut_root()
        joined = root / rel_or_name
        return joined if joined.is_file() else None

    def cleanup_session_luts(self) -> None:
        """Delete temporary session LUT files created by this bridge instance."""
        for path in list(self._active_lut_files.values()):
            if path.is_file():
                try:
                    path.unlink()
                except OSError:
                    pass
        self._active_lut_files.clear()


def get_pocketgrade_data_dir() -> Path:
    """Return user-writable ~/.pocket_grade configuration/template directory."""
    candidates = (
        Path.home() / ".pocket_grade",
        Path(tempfile.gettempdir()) / "pocket_grade_data",
    )
    for data_dir in candidates:
        try:
            data_dir.mkdir(parents=True, exist_ok=True)
            probe = data_dir / f".probe_{os.getpid()}.tmp"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return data_dir
        except OSError:
            continue
    return candidates[-1]


def find_base_drx_template() -> Path | None:
    """Locate a user-saved base .drx PowerGrade template if one exists."""
    data_dir = Path.home() / ".pocket_grade"
    if not data_dir.is_dir():
        return None
    for pattern in ("base_nodes*.drx", "*.drx"):
        matches = sorted(data_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def export_node_pack_and_manifest(
    state: GradeState,
    export_root: Path | None = None,
    look_name: str | None = None,
    custom_lut_root: Path | None = None,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    """Bake per-node .cube LUTs + combined .cube + pending apply JSON for Resolve Free/Studio."""
    root = export_root or (get_default_lut_root() / "PocketGrade")
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        root = get_pocketgrade_data_dir() / "luts"
        root.mkdir(parents=True, exist_ok=True)

    raw_stem = look_name or (
        Path(state.reference_path).stem if state.reference_path else "PocketGrade_Look"
    )
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in raw_stem).strip("_")
    if not safe_stem:
        safe_stem = "PocketGrade_Look"

    custom_lut_path: Path | None = None
    if state.custom_lut and state.custom_lut != "None":
        cand = Path(state.custom_lut)
        if cand.is_file():
            custom_lut_path = cand
        else:
            lut_base = custom_lut_root or get_default_lut_root()
            joined = lut_base / state.custom_lut
            if joined.is_file():
                custom_lut_path = joined

    # 1) Combined 33^3 .cube for single-node drag-and-drop
    cst_in = build_cst_in_lut(state)
    grade_lut = synthesize_match_lut(state, custom_lut_path=custom_lut_path)
    from .lut_engine import apply_trilinear_lut

    combined_data = apply_trilinear_lut(cst_in.data, grade_lut.data)
    combined_path = root / f"{safe_stem}.cube"
    write_cube(combined_data, combined_path, title=f"PocketGrade_{safe_stem}", atomic=True)

    # 2) Separate per-node .cube LUTs (mirroring pro colorist serial/parallel chain)
    nodes_dir = root / f"{safe_stem}_Nodes"
    nodes_dir.mkdir(parents=True, exist_ok=True)
    node_builders = [
        ("01_CST_IN", "CST_IN", cst_in),
        ("02_EXPOSURE", "EXPOSURE", build_exposure_lut(state)),
        ("03_BALANCE", "BALANCE", build_balance_lut(state)),
        ("04_SHIFTER", "SHIFTER", build_shifter_lut(state)),
        ("05_FILM_LOOK", "FILM_LOOK", build_film_look_lut(state, custom_lut_path=custom_lut_path)),
        ("06_SKIN", "SKIN", build_skin_lut(state)),
        ("07_CST_OUT", "CST_OUT", build_cst_out_lut(state)),
    ]
    node_luts: dict[str, str] = {}
    for fname, label, cube_obj in node_builders:
        p = nodes_dir / f"{fname}.cube"
        write_cube(cube_obj, p, title=f"PocketGrade_{label}", atomic=True)
        node_luts[label] = str(p)

    # 3) Write pending manifest + state preset JSON
    m_dir = manifest_dir or get_pocketgrade_data_dir()
    m_dir.mkdir(parents=True, exist_ok=True)
    state_json_path = m_dir / "pending_state.json"
    save_preset(state, state_json_path)

    manifest = {
        "look_name": safe_stem,
        "combined_lut": str(combined_path),
        "nodes_dir": str(nodes_dir),
        "node_luts": node_luts,
        "state_file": str(state_json_path),
    }
    manifest_path = m_dir / "pending_apply.json"
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(manifest_path)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def apply_pending_bundle_in_resolve(
    resolve_app: Any,
    manifest_path: Path | None = None,
    drx_path: Path | None = None,
) -> BridgeResult:
    """Apply exported per-node LUTs and optional .drx template directly inside Resolve."""
    m_path = manifest_path or (get_pocketgrade_data_dir() / "pending_apply.json")
    if not m_path.is_file():
        return BridgeResult(
            False,
            f"No pending PocketGrade look found at {m_path}. Click 'Create Grade' or 'Export .cube' first.",
        )

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    state_file = Path(manifest.get("state_file", ""))
    from .state import load_preset

    state = load_preset(state_file) if state_file.is_file() else GradeState()
    node_luts: dict[str, str] = manifest.get("node_luts", {})
    base_drx = drx_path or find_base_drx_template()

    bridge = ResolveBridge(
        resolve_app=resolve_app,
        drx_template_path=base_drx,
        auto_discover_resolve=False,
    )
    ctx = bridge._get_active_context()
    if not ctx.ok:
        return ctx

    project = ctx.data["project"]
    timeline_item = ctx.data["timeline_item"]
    graph = ctx.data["graph"]

    # Refresh LUTs so Resolve discovers newly exported .cube files
    _safe_call(project, "RefreshLUTList")

    num_nodes, found_labels = bridge._scan_node_labels(graph)
    if base_drx is not None and base_drx.is_file() and len(found_labels) < len(COLOR_LUT_NODES):
        ok_drx, applied = _safe_call(graph, "ApplyGradeFromDRX", str(base_drx), 0)
        if ok_drx and applied:
            num_nodes, found_labels = bridge._scan_node_labels(graph)

    # Map nodes by label first, else fall back cleanly across existing serial nodes
    mapping: dict[str, int] = {}
    for label in COLOR_LUT_NODES:
        if label in found_labels:
            mapping[label] = found_labels[label]

    if not mapping:
        if num_nodes >= len(COLOR_LUT_NODES):
            for idx, label in enumerate(COLOR_LUT_NODES, start=1):
                mapping[label] = idx
        elif num_nodes >= 1:
            # Apply combined LUT onto Node 1 if user only has 1 node and no .drx template
            comb = manifest.get("combined_lut", "")
            ok_set, res = _safe_call(graph, "SetLUT", 1, comb)
            if ok_set and res:
                return BridgeResult(
                    True,
                    "Applied combined PocketGrade LUT to Node 1 (add 7 nodes or save a base .drx for full multi-node split).",
                    {"mode": "single_node", "lut": comb},
                )
            return BridgeResult(
                False,
                "Clip has 1 node and SetLUT returned False. Drag the LUT from LUTs > PocketGrade or check DRX template.",
            )

    applied_nodes: list[str] = []
    failed_nodes: list[str] = []
    for label in COLOR_LUT_NODES:
        idx = mapping.get(label)
        lut_path = node_luts.get(label)
        if idx is None or not lut_path:
            continue
        ok_s, did_set = _safe_call(graph, "SetLUT", idx, lut_path)
        if ok_s and did_set:
            applied_nodes.append(f"{idx}:{label}")
        else:
            failed_nodes.append(f"{idx}:{label}")

    # Spatial toggles on labeled nodes if present + Format Gate
    bridge.node_map = found_labels
    if hasattr(graph, "SetNodeEnabled"):
        bridge._drx_backend.apply_effects(bridge, timeline_item, graph, state)
    bridge._apply_format_gate(project, timeline_item, state)

    if not applied_nodes:
        return BridgeResult(
            False,
            f"SetLUT failed on nodes ({', '.join(failed_nodes)}). Check Resolve LUT list refresh or Edition limits.",
        )
    msg = f"Applied {len(applied_nodes)} nodes ({', '.join(applied_nodes)})"
    if failed_nodes:
        msg += f" | Failed: {', '.join(failed_nodes)}"
    return BridgeResult(True, msg, {"applied": applied_nodes, "failed": failed_nodes})
