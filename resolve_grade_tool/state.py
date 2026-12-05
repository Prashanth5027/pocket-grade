"""Typed GradeState dataclass, UI slider scaling, and versioned JSON serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

CST_BRANDS: tuple[str, ...] = (
    "Panasonic",
    "Sony",
    "ARRI",
    "RED",
    "Blackmagic",
    "Fujifilm",
    "Canon",
    "Nikon",
    "Apple",
    "Samsung",
    "Standard / Rec.709",
)

SHIFTER_CHANNELS: tuple[str, ...] = (
    "Red",
    "Yellow",
    "Green",
    "Cyan",
    "Blue",
    "Magenta",
)

HALATION_STYLES: tuple[str, ...] = (
    "None",
    "35mm Classic",
    "Warm Halation",
    "Subtle Red",
)

BLOOM_PRESETS: tuple[str, ...] = (
    "None",
    "BLACKMIST",
    "BLUEMIST",
    "DREAMY",
    "HAZY",
    "GLOWY",
    "SMOKE",
    "VIBRANT",
    "MYSTICAL",
    "PEARL",
    "PROMIST",
    "SATURN",
    "SOFTMIST",
    "BLOOM",
    "WARMMIST",
)

FILM_MODULE_NAMES: tuple[str, ...] = (
    "Compressor",
    "Bleach",
    "Black",
    "Vignette",
    "Grain",
    "Grain Tones",
    "Film Stock",
    "Film Stock Print",
    "Format & Format Gate",
)

FILM_STOCK_PRESETS: tuple[str, ...] = (
    "Vision3 250D",
    "Vision3 500T",
    "Portra 400",
    "Ektachrome 100",
)

FORMAT_GATE_ASPECTS: tuple[str, ...] = (
    "16:9",
    "1.85:1",
    "2.39:1",
    "4:3",
)

REQUIRED_NODE_LABELS: tuple[str, ...] = (
    "CST_IN",
    "EXPOSURE",
    "BALANCE",
    "SHIFTER",
    "FILM_LOOK",
    "SKIN",
    "HALATION",
    "BLOOM",
    "GRAIN",
    "VIGNETTE",
    "CST_OUT",
)


@dataclass(frozen=True)
class SliderSpec:
    """Mapping between UIManager integer slider values and GradeState float values."""

    minimum: float
    maximum: float
    default: float
    scale: int = 100
    decimals: int = 2
    suffix: str = ""
    signed: bool = False

    def clamp(self, value: float) -> float:
        """Clamp float value to [minimum, maximum]."""
        return max(self.minimum, min(self.maximum, float(value)))

    def to_ui_int(self, value: float) -> int:
        """Convert float state value to UIManager integer slider position."""
        return int(round(self.clamp(value) * self.scale))

    def from_ui_int(self, raw_int: int) -> float:
        """Convert UIManager integer slider position to float state value."""
        return self.clamp(float(raw_int) / float(self.scale))

    @property
    def ui_min(self) -> int:
        """Return integer slider minimum."""
        return int(round(self.minimum * self.scale))

    @property
    def ui_max(self) -> int:
        """Return integer slider maximum."""
        return int(round(self.maximum * self.scale))

    @property
    def ui_default(self) -> int:
        """Return integer slider default."""
        return int(round(self.default * self.scale))

    def format_value(self, value: float) -> str:
        """Format float value cleanly for UI readout labels and status bar."""
        clamped = self.clamp(value)
        if abs(clamped) < 1e-9:
            clamped = 0.0
        if self.decimals == 0:
            num_str = (
                f"{int(round(clamped)):+d}"
                if self.signed and clamped != 0
                else f"{int(round(clamped))}"
            )
            if self.signed and clamped == 0:
                num_str = "0"
        else:
            fmt = f"+.{self.decimals}f" if (self.signed and clamped != 0.0) else f".{self.decimals}f"
            num_str = format(clamped, fmt)
        return f"{num_str}{self.suffix}"


SLIDER_SPECS: dict[str, SliderSpec] = {
    # Screen 1
    "match_strength": SliderSpec(0.0, 1.0, 0.70, scale=100, decimals=0, suffix="%"),
    # Screen 2 - Primary Tone & Color
    "exposure": SliderSpec(-2.0, 2.0, 0.0, scale=100, decimals=2, signed=True),
    "highlight": SliderSpec(-1.0, 1.0, 0.0, scale=100, decimals=2, signed=True),
    "shadow": SliderSpec(-1.0, 1.0, 0.0, scale=100, decimals=2, signed=True),
    "contrast": SliderSpec(-1.0, 1.0, 0.0, scale=100, decimals=2, signed=True),
    "temperature": SliderSpec(-100.0, 100.0, 0.0, scale=1, decimals=0, signed=True),
    "tint": SliderSpec(-100.0, 100.0, 0.0, scale=1, decimals=0, signed=True),
    # Shifter
    "shifter_r": SliderSpec(-1.0, 1.0, 0.0, scale=100, decimals=2, signed=True),
    "shifter_g": SliderSpec(-1.0, 1.0, 0.0, scale=100, decimals=2, signed=True),
    "shifter_b": SliderSpec(-1.0, 1.0, 0.0, scale=100, decimals=2, signed=True),
    # Global Color & Look
    "saturation": SliderSpec(0.0, 2.0, 1.0, scale=100, decimals=2),
    "skin_tone": SliderSpec(-1.0, 1.0, 0.0, scale=100, decimals=2, signed=True),
    "film_look": SliderSpec(0.0, 1.0, 0.0, scale=100, decimals=2),
    "glow_intensity": SliderSpec(0.0, 1.0, 0.0, scale=100, decimals=2),
    # LAB
    "halation_intensity": SliderSpec(0.0, 1.0, 0.0, scale=100, decimals=2),
    "bloom_intensity": SliderSpec(0.0, 1.0, 0.0, scale=100, decimals=2),
    # Film Modules
    "compressor_white_point": SliderSpec(0.0, 100.0, 100.0, scale=1, decimals=0),
    "compressor_range": SliderSpec(0.0, 100.0, 50.0, scale=1, decimals=0),
    "compressor_soft_clip": SliderSpec(0.0, 1.0, 0.0, scale=100, decimals=2),
    "bleach_bypass_amount": SliderSpec(0.0, 1.0, 0.0, scale=100, decimals=2),
    "bleach_contrast_boost": SliderSpec(0.0, 1.0, 0.0, scale=100, decimals=2),
    "black_lift_fade": SliderSpec(0.0, 1.0, 0.0, scale=100, decimals=2),
    "vignette_amount": SliderSpec(-1.0, 1.0, 0.0, scale=100, decimals=2, signed=True),
    "vignette_size": SliderSpec(0.0, 100.0, 50.0, scale=1, decimals=0),
    "vignette_softness": SliderSpec(0.0, 100.0, 50.0, scale=1, decimals=0),
    "grain_size": SliderSpec(0.0, 100.0, 25.0, scale=1, decimals=0),
    "grain_color": SliderSpec(0.0, 100.0, 35.0, scale=1, decimals=0),
    "grain_soft": SliderSpec(0.0, 1.0, 0.25, scale=100, decimals=2),
    "grain_resolution": SliderSpec(0.0, 100.0, 50.0, scale=1, decimals=0),
    "grain_tones_shadows": SliderSpec(0.0, 100.0, 50.0, scale=1, decimals=0),
    "grain_tones_midtones": SliderSpec(0.0, 100.0, 50.0, scale=1, decimals=0),
    "grain_tones_highlights": SliderSpec(0.0, 100.0, 25.0, scale=1, decimals=0),
    "film_stock_exposure": SliderSpec(-2.0, 2.0, 0.0, scale=100, decimals=2, signed=True),
    "film_stock_print_exposure": SliderSpec(-2.0, 2.0, 0.0, scale=100, decimals=2, signed=True),
    "film_stock_couplers": SliderSpec(0.0, 1.0, 0.50, scale=100, decimals=2),
    "film_stock_development": SliderSpec(0.0, 1.0, 0.50, scale=100, decimals=2),
    "film_stock_print_density": SliderSpec(0.0, 1.0, 0.50, scale=100, decimals=2),
}


def format_match_strength(value: float) -> str:
    """Format 0..1 match_strength as 0%..100% string."""
    pct = int(round(SLIDER_SPECS["match_strength"].clamp(value) * 100.0))
    return f"{pct}%"


@dataclass
class ShifterVector:
    """RGB offset for a single 6-vector hue sector."""

    r: float = 0.0
    g: float = 0.0
    b: float = 0.0

    def clamp(self) -> ShifterVector:
        """Return a clamped copy in [-1.0, +1.0]."""
        return ShifterVector(
            r=SLIDER_SPECS["shifter_r"].clamp(self.r),
            g=SLIDER_SPECS["shifter_g"].clamp(self.g),
            b=SLIDER_SPECS["shifter_b"].clamp(self.b),
        )


def _default_shifter_vectors() -> dict[str, ShifterVector]:
    return {name: ShifterVector() for name in SHIFTER_CHANNELS}


@dataclass
class HalationLabState:
    """Halation Lab configuration."""

    enabled: bool = False
    style: str = "None"
    intensity: float = 0.0


@dataclass
class BloomLabState:
    """Bloom Lab configuration."""

    enabled: bool = False
    preset: str = "None"
    intensity: float = 0.0


@dataclass
class CompressorState:
    """Highlight compressor film module."""

    enabled: bool = False
    white_point: float = 100.0
    range_val: float = 50.0
    soft_clip: float = 0.0


@dataclass
class BleachState:
    """Bleach bypass film module."""

    enabled: bool = False
    bypass_amount: float = 0.0
    contrast_boost: float = 0.0


@dataclass
class BlackState:
    """Black lift / fade film module."""

    enabled: bool = False
    lift_fade: float = 0.0


@dataclass
class VignetteState:
    """Vignette film module."""

    enabled: bool = False
    amount: float = 0.0
    size: float = 50.0
    softness: float = 50.0


@dataclass
class GrainModuleState:
    """Detailed grain film module."""

    enabled: bool = False
    size: float = 25.0
    color: float = 35.0
    soft: float = 0.25
    resolution: float = 50.0


@dataclass
class GrainTonesState:
    """Grain tonal distribution film module."""

    enabled: bool = False
    shadows: float = 50.0
    midtones: float = 50.0
    highlights: float = 25.0


@dataclass
class FilmStockState:
    """Negative film stock emulation module."""

    enabled: bool = False
    preset: str = "Vision3 250D"
    exposure: float = 0.0
    print_exposure: float = 0.0
    couplers: float = 0.50
    development: float = 0.50


@dataclass
class FilmStockPrintState:
    """Print stock emulation toggle & density."""

    enabled: bool = False
    density: float = 0.50


@dataclass
class FormatGateState:
    """Aspect ratio crop / blanking gate."""

    enabled: bool = False
    aspect_ratio: str = "16:9"


DEFAULT_LUMA_KNOTS: tuple[float, ...] = tuple(i / 16.0 for i in range(17))
DEFAULT_HUE_DELTAS: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass
class GradeState:
    """Complete typed grading state for Reference Match and Grade Panel views."""

    # Screen 1: Reference Match
    reference_path: str = ""
    auto_run_on_select: bool = False
    cst_brand: str = "Standard / Rec.709"
    cst_profile: str = "Rec.709 / Gamma 2.4"
    match_strength: float = 0.70
    separate_skin_and_surroundings: bool = False
    protect_skin_tones: bool = True

    # Screen 2: Primary Tone & Color
    exposure: float = 0.0
    highlight: float = 0.0
    shadow: float = 0.0
    contrast: float = 0.0
    temperature: float = 0.0
    tint: float = 0.0

    # Shifter
    active_shifter_channel: str = "Red"
    shifter_vectors: dict[str, ShifterVector] = field(default_factory=_default_shifter_vectors)

    # Global Color & Look
    saturation: float = 1.0
    skin_tone: float = 0.0
    film_look: float = 0.0
    nr_enabled: bool = False
    grain_enabled: bool = False
    glow_enabled: bool = False
    glow_intensity: float = 0.0

    # LAB
    halation_lab: HalationLabState = field(default_factory=HalationLabState)
    bloom_lab: BloomLabState = field(default_factory=BloomLabState)

    # Custom LUT selector
    custom_lut: str = "None"

    # Film Module
    active_film_module: str = "Compressor"
    compressor: CompressorState = field(default_factory=CompressorState)
    bleach: BleachState = field(default_factory=BleachState)
    black: BlackState = field(default_factory=BlackState)
    vignette: VignetteState = field(default_factory=VignetteState)
    grain_module: GrainModuleState = field(default_factory=GrainModuleState)
    grain_tones: GrainTonesState = field(default_factory=GrainTonesState)
    film_stock: FilmStockState = field(default_factory=FilmStockState)
    film_stock_print: FilmStockPrintState = field(default_factory=FilmStockPrintState)
    format_gate: FormatGateState = field(default_factory=FormatGateState)

    # Split-tone & curve offsets extracted by Reference Match (applied in EXPOSURE/BALANCE/SHIFTER)
    match_shadow_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    match_mid_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    match_highlight_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    match_luma_knots: tuple[float, ...] = DEFAULT_LUMA_KNOTS
    match_hue_deltas: tuple[float, ...] = DEFAULT_HUE_DELTAS

    # UI runtime preferences
    backend_preference: str = "Auto"

    def active_lab_count(self) -> int:
        """Count enabled modules inside the LAB collapsible section."""
        return int(bool(self.halation_lab.enabled)) + int(bool(self.bloom_lab.enabled))

    def active_film_module_count(self) -> int:
        """Count enabled modules inside the Film Module collapsible section."""
        modules = (
            self.compressor.enabled,
            self.bleach.enabled,
            self.black.enabled,
            self.vignette.enabled,
            self.grain_module.enabled,
            self.grain_tones.enabled,
            self.film_stock.enabled,
            self.film_stock_print.enabled,
            self.format_gate.enabled,
        )
        return sum(int(bool(flag)) for flag in modules)

    def reset_grade(self, preserve_cst: bool = True) -> None:
        """Reset grading controls back to neutral defaults."""
        fresh = GradeState()
        if preserve_cst:
            fresh.cst_brand = self.cst_brand
            fresh.cst_profile = self.cst_profile
            fresh.backend_preference = self.backend_preference
        for field_name in fresh.__dataclass_fields__:
            setattr(self, field_name, getattr(fresh, field_name))

    def to_dict(self) -> dict[str, Any]:
        """Serialize state into a versioned JSON-ready dictionary."""
        payload = asdict(self)
        payload["match_shadow_rgb"] = list(self.match_shadow_rgb)
        payload["match_mid_rgb"] = list(self.match_mid_rgb)
        payload["match_highlight_rgb"] = list(self.match_highlight_rgb)
        payload["match_luma_knots"] = list(self.match_luma_knots)
        payload["match_hue_deltas"] = list(self.match_hue_deltas)
        return {
            "schema_version": SCHEMA_VERSION,
            "app": "PocketGrade",
            "state": payload,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize state to formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GradeState:
        """Deserialize from either a versioned wrapper or raw state dict, tolerating missing keys."""
        if not isinstance(raw, dict):
            raise ValueError("Preset payload must be a JSON object.")
        data = raw.get("state", raw)
        if not isinstance(data, dict):
            raise ValueError("Preset 'state' entry must be a JSON object.")

        state = cls()

        def _f(key: str, spec_key: str, default: float) -> float:
            val = data.get(key, default)
            try:
                return SLIDER_SPECS[spec_key].clamp(float(val))
            except (TypeError, ValueError):
                return default

        def _b(key: str, default: bool) -> bool:
            val = data.get(key, default)
            return bool(val) if isinstance(val, (bool, int)) else default

        def _s(key: str, default: str, allowed: tuple[str, ...] | None = None) -> str:
            val = data.get(key, default)
            if not isinstance(val, str):
                return default
            if allowed is not None and val not in allowed:
                return default
            return val

        state.reference_path = _s("reference_path", state.reference_path)
        state.auto_run_on_select = _b("auto_run_on_select", state.auto_run_on_select)
        state.cst_brand = _s("cst_brand", state.cst_brand, CST_BRANDS)
        state.cst_profile = _s("cst_profile", state.cst_profile)
        state.match_strength = _f("match_strength", "match_strength", state.match_strength)
        state.separate_skin_and_surroundings = _b(
            "separate_skin_and_surroundings", state.separate_skin_and_surroundings
        )
        state.protect_skin_tones = _b("protect_skin_tones", state.protect_skin_tones)

        state.exposure = _f("exposure", "exposure", state.exposure)
        state.highlight = _f("highlight", "highlight", state.highlight)
        state.shadow = _f("shadow", "shadow", state.shadow)
        state.contrast = _f("contrast", "contrast", state.contrast)
        state.temperature = _f("temperature", "temperature", state.temperature)
        state.tint = _f("tint", "tint", state.tint)

        state.active_shifter_channel = _s(
            "active_shifter_channel", state.active_shifter_channel, SHIFTER_CHANNELS
        )
        raw_vectors = data.get("shifter_vectors", {})
        if isinstance(raw_vectors, dict):
            for ch in SHIFTER_CHANNELS:
                vec = raw_vectors.get(ch)
                if isinstance(vec, dict):
                    try:
                        state.shifter_vectors[ch] = ShifterVector(
                            r=SLIDER_SPECS["shifter_r"].clamp(float(vec.get("r", 0.0))),
                            g=SLIDER_SPECS["shifter_g"].clamp(float(vec.get("g", 0.0))),
                            b=SLIDER_SPECS["shifter_b"].clamp(float(vec.get("b", 0.0))),
                        )
                    except (TypeError, ValueError):
                        pass

        state.saturation = _f("saturation", "saturation", state.saturation)
        state.skin_tone = _f("skin_tone", "skin_tone", state.skin_tone)
        state.film_look = _f("film_look", "film_look", state.film_look)
        state.nr_enabled = _b("nr_enabled", state.nr_enabled)
        state.grain_enabled = _b("grain_enabled", state.grain_enabled)
        state.glow_enabled = _b("glow_enabled", state.glow_enabled)
        state.glow_intensity = _f("glow_intensity", "glow_intensity", state.glow_intensity)

        state.custom_lut = _s("custom_lut", state.custom_lut)
        state.active_film_module = _s(
            "active_film_module", state.active_film_module, FILM_MODULE_NAMES
        )
        state.backend_preference = _s(
            "backend_preference", state.backend_preference, ("Auto", "Fusion", "DRX")
        )

        # Sub-dataclasses
        if isinstance(data.get("halation_lab"), dict):
            h = data["halation_lab"]
            state.halation_lab = HalationLabState(
                enabled=bool(h.get("enabled", False)),
                style=h.get("style", "None")
                if h.get("style") in HALATION_STYLES
                else "None",
                intensity=_sub_float(h, "intensity", "halation_intensity", 0.0),
            )
        if isinstance(data.get("bloom_lab"), dict):
            b = data["bloom_lab"]
            state.bloom_lab = BloomLabState(
                enabled=bool(b.get("enabled", False)),
                preset=b.get("preset", "None")
                if b.get("preset") in BLOOM_PRESETS
                else "None",
                intensity=_sub_float(b, "intensity", "bloom_intensity", 0.0),
            )
        if isinstance(data.get("compressor"), dict):
            c = data["compressor"]
            state.compressor = CompressorState(
                enabled=bool(c.get("enabled", False)),
                white_point=_sub_float(c, "white_point", "compressor_white_point", 100.0),
                range_val=_sub_float(c, "range_val", "compressor_range", 50.0),
                soft_clip=_sub_float(c, "soft_clip", "compressor_soft_clip", 0.0),
            )
        if isinstance(data.get("bleach"), dict):
            bl = data["bleach"]
            state.bleach = BleachState(
                enabled=bool(bl.get("enabled", False)),
                bypass_amount=_sub_float(bl, "bypass_amount", "bleach_bypass_amount", 0.0),
                contrast_boost=_sub_float(bl, "contrast_boost", "bleach_contrast_boost", 0.0),
            )
        if isinstance(data.get("black"), dict):
            bk = data["black"]
            state.black = BlackState(
                enabled=bool(bk.get("enabled", False)),
                lift_fade=_sub_float(bk, "lift_fade", "black_lift_fade", 0.0),
            )
        if isinstance(data.get("vignette"), dict):
            v = data["vignette"]
            state.vignette = VignetteState(
                enabled=bool(v.get("enabled", False)),
                amount=_sub_float(v, "amount", "vignette_amount", 0.0),
                size=_sub_float(v, "size", "vignette_size", 50.0),
                softness=_sub_float(v, "softness", "vignette_softness", 50.0),
            )
        if isinstance(data.get("grain_module"), dict):
            gm = data["grain_module"]
            state.grain_module = GrainModuleState(
                enabled=bool(gm.get("enabled", False)),
                size=_sub_float(gm, "size", "grain_size", 25.0),
                color=_sub_float(gm, "color", "grain_color", 35.0),
                soft=_sub_float(gm, "soft", "grain_soft", 0.25),
                resolution=_sub_float(gm, "resolution", "grain_resolution", 50.0),
            )
        if isinstance(data.get("grain_tones"), dict):
            gt = data["grain_tones"]
            state.grain_tones = GrainTonesState(
                enabled=bool(gt.get("enabled", False)),
                shadows=_sub_float(gt, "shadows", "grain_tones_shadows", 50.0),
                midtones=_sub_float(gt, "midtones", "grain_tones_midtones", 50.0),
                highlights=_sub_float(gt, "highlights", "grain_tones_highlights", 25.0),
            )
        if isinstance(data.get("film_stock"), dict):
            fs = data["film_stock"]
            state.film_stock = FilmStockState(
                enabled=bool(fs.get("enabled", False)),
                preset=fs.get("preset", "Vision3 250D")
                if fs.get("preset") in FILM_STOCK_PRESETS
                else "Vision3 250D",
                exposure=_sub_float(fs, "exposure", "film_stock_exposure", 0.0),
                print_exposure=_sub_float(
                    fs, "print_exposure", "film_stock_print_exposure", 0.0
                ),
                couplers=_sub_float(fs, "couplers", "film_stock_couplers", 0.50),
                development=_sub_float(fs, "development", "film_stock_development", 0.50),
            )
        if isinstance(data.get("film_stock_print"), dict):
            fp = data["film_stock_print"]
            state.film_stock_print = FilmStockPrintState(
                enabled=bool(fp.get("enabled", False)),
                density=_sub_float(fp, "density", "film_stock_print_density", 0.50),
            )
        if isinstance(data.get("format_gate"), dict):
            fg = data["format_gate"]
            state.format_gate = FormatGateState(
                enabled=bool(fg.get("enabled", False)),
                aspect_ratio=fg.get("aspect_ratio", "16:9")
                if fg.get("aspect_ratio") in FORMAT_GATE_ASPECTS
                else "16:9",
            )

        state.match_shadow_rgb = _parse_rgb_tuple(data.get("match_shadow_rgb"))
        state.match_mid_rgb = _parse_rgb_tuple(data.get("match_mid_rgb"))
        state.match_highlight_rgb = _parse_rgb_tuple(data.get("match_highlight_rgb"))
        state.match_luma_knots = _parse_float_seq(
            data.get("match_luma_knots"), 17, 0.0, 1.0, DEFAULT_LUMA_KNOTS
        )
        state.match_hue_deltas = _parse_float_seq(
            data.get("match_hue_deltas"), 6, -45.0, 45.0, DEFAULT_HUE_DELTAS
        )

        return state

    @classmethod
    def from_json(cls, text: str) -> GradeState:
        """Deserialize GradeState from a JSON string."""
        return cls.from_dict(json.loads(text))


def _sub_float(mapping: dict[str, Any], key: str, spec_key: str, default: float) -> float:
    try:
        return SLIDER_SPECS[spec_key].clamp(float(mapping.get(key, default)))
    except (TypeError, ValueError):
        return default


def _parse_rgb_tuple(raw: Any) -> tuple[float, float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        try:
            vals = [max(-1.0, min(1.0, float(v))) for v in raw]
            return (vals[0], vals[1], vals[2])
        except (TypeError, ValueError):
            pass
    return (0.0, 0.0, 0.0)


def _parse_float_seq(
    raw: Any,
    expected_len: int,
    low: float,
    high: float,
    default: tuple[float, ...],
) -> tuple[float, ...]:
    if isinstance(raw, (list, tuple)) and len(raw) == expected_len:
        try:
            return tuple(max(low, min(high, float(v))) for v in raw)
        except (TypeError, ValueError):
            pass
    return default


def save_preset(state: GradeState, file_path: str | Path) -> Path:
    """Save GradeState atomically as a versioned JSON preset file."""
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(state.to_json(), encoding="utf-8")
    tmp_path.replace(target)
    return target


def load_preset(file_path: str | Path) -> GradeState:
    """Load GradeState from a JSON preset file, tolerating missing keys."""
    content = Path(file_path).read_text(encoding="utf-8")
    return GradeState.from_json(content)
