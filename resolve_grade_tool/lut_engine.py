"""Vectorized 33x33x33 3D LUT color math engine and .cube reader/writer.

All transforms operate on NumPy float32 lattices (default 33^3 = 35,937 entries)
with red-fastest C-order layout, matching DaVinci Resolve's .cube specification.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .analyzer import SECTOR_CENTERS_DEG, compute_skin_weight, hsv_to_rgb, rgb_to_hsv
from .cst_data import (
    camera_to_working_rec709,
    linear_to_rec709_gamma24,
    rec709_gamma24_to_linear,
    working_to_display_rec709,
)
from .state import DEFAULT_LUMA_KNOTS, SHIFTER_CHANNELS, GradeState

DEFAULT_LUT_SIZE = 33
FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class CubeLUT:
    """In-memory representation of a 3D .cube LUT."""

    size: int
    data: FloatArray  # shape (size, size, size, 3), indexed [b, g, r, rgb]
    title: str = "PocketGrade"
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0)


def create_identity_grid(size: int = DEFAULT_LUT_SIZE) -> FloatArray:
    """Create a 3D identity lattice of shape (size, size, size, 3) with R-fastest layout."""
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b_grid, g_grid, r_grid = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack((r_grid, g_grid, b_grid), axis=-1).astype(np.float32)


def build_identity_lut(size: int = DEFAULT_LUT_SIZE, title: str = "Identity") -> CubeLUT:
    """Return an identity CubeLUT."""
    return CubeLUT(size=size, data=create_identity_grid(size), title=title)


def write_cube(
    lut: CubeLUT | FloatArray,
    file_path: str | Path,
    title: str = "PocketGrade",
    atomic: bool = True,
) -> Path:
    """Serialize a 3D LUT array (N, N, N, 3) to a valid .cube file.

    Emits TITLE, LUT_3D_SIZE, DOMAIN_MIN, DOMAIN_MAX headers and red-fastest
    RGB rows. When `atomic=True`, writes to a sibling temporary file and replaces
    atomically so DaVinci Resolve never reads a partially written LUT.
    """
    if isinstance(lut, CubeLUT):
        data = lut.data
        lut_title = lut.title or title
        d_min = lut.domain_min
        d_max = lut.domain_max
    else:
        data = np.asarray(lut, dtype=np.float32)
        lut_title = title
        d_min = (0.0, 0.0, 0.0)
        d_max = (1.0, 1.0, 1.0)

    if data.ndim != 4 or data.shape[0] != data.shape[1] or data.shape[1] != data.shape[2] or data.shape[3] != 3:
        raise ValueError(f"Expected 3D LUT shape (N, N, N, 3), got {data.shape}")

    size = data.shape[0]
    flat = np.clip(data, d_min[0], d_max[0]).reshape(-1, 3)

    header = (
        f'TITLE "{lut_title}"\n'
        f"LUT_3D_SIZE {size}\n"
        f"DOMAIN_MIN {d_min[0]:.6f} {d_min[1]:.6f} {d_min[2]:.6f}\n"
        f"DOMAIN_MAX {d_max[0]:.6f} {d_max[1]:.6f} {d_max[2]:.6f}\n"
    )
    buf = io.BytesIO()
    buf.write(header.encode("utf-8"))
    np.savetxt(buf, flat, fmt="%.6f", delimiter=" ", newline="\n")
    payload = buf.getvalue()

    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if atomic:
        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, target)
    else:
        target.write_bytes(payload)
    return target


def read_cube(file_path: str | Path) -> CubeLUT:
    """Parse a 3D .cube LUT file into a CubeLUT with shape (N, N, N, 3)."""
    path = Path(file_path)
    lines = path.read_text(encoding="utf-8").splitlines()

    size: int | None = None
    title = path.stem
    d_min = (0.0, 0.0, 0.0)
    d_max = (1.0, 1.0, 1.0)
    rows: list[list[float]] = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if upper.startswith("TITLE"):
            parts = line.split(None, 1)
            if len(parts) == 2:
                title = parts[1].strip().strip('"')
        elif upper.startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
        elif upper.startswith("DOMAIN_MIN"):
            vals = [float(x) for x in line.split()[1:4]]
            d_min = (vals[0], vals[1], vals[2])
        elif upper.startswith("DOMAIN_MAX"):
            vals = [float(x) for x in line.split()[1:4]]
            d_max = (vals[0], vals[1], vals[2])
        elif upper.startswith("LUT_3D_INPUT_RANGE"):
            vals = [float(x) for x in line.split()[1:3]]
            d_min = (vals[0], vals[0], vals[0])
            d_max = (vals[1], vals[1], vals[1])
        elif upper.startswith(("LUT_1D_SIZE", "LUT_1D_INPUT_RANGE", "LUT_IN_VIDEO_RANGE", "LUT_OUT_VIDEO_RANGE")):
            continue
        else:
            parts = line.split()
            if len(parts) >= 3:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])

    if size is None:
        raise ValueError(f"Missing LUT_3D_SIZE header in {path}")
    expected = size ** 3
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} entries in {path}, found {len(rows)}")

    arr = np.asarray(rows, dtype=np.float32).reshape((size, size, size, 3))
    return CubeLUT(size=size, data=arr, title=title, domain_min=d_min, domain_max=d_max)


def apply_trilinear_lut(rgb: FloatArray, lut_data: FloatArray) -> FloatArray:
    """Evaluate a 3D LUT (N, N, N, 3) on arbitrary RGB array (..., 3) via trilinear interpolation."""
    arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    n = lut_data.shape[0]
    max_idx = float(n - 1)

    r_coord = arr[..., 0] * max_idx
    g_coord = arr[..., 1] * max_idx
    b_coord = arr[..., 2] * max_idx

    r0 = np.floor(r_coord).astype(np.int32)
    g0 = np.floor(g_coord).astype(np.int32)
    b0 = np.floor(b_coord).astype(np.int32)

    r1 = np.minimum(r0 + 1, n - 1)
    g1 = np.minimum(g0 + 1, n - 1)
    b1 = np.minimum(b0 + 1, n - 1)

    fr = (r_coord - r0)[..., None]
    fg = (g_coord - g0)[..., None]
    fb = (b_coord - b0)[..., None]

    c000 = lut_data[b0, g0, r0]
    c001 = lut_data[b0, g0, r1]
    c010 = lut_data[b0, g1, r0]
    c011 = lut_data[b0, g1, r1]
    c100 = lut_data[b1, g0, r0]
    c101 = lut_data[b1, g0, r1]
    c110 = lut_data[b1, g1, r0]
    c111 = lut_data[b1, g1, r1]

    c00 = c000 * (1.0 - fr) + c001 * fr
    c01 = c010 * (1.0 - fr) + c011 * fr
    c10 = c100 * (1.0 - fr) + c101 * fr
    c11 = c110 * (1.0 - fr) + c111 * fr

    c0 = c00 * (1.0 - fg) + c01 * fg
    c1 = c10 * (1.0 - fg) + c11 * fg

    return np.clip(c0 * (1.0 - fb) + c1 * fb, 0.0, 1.0).astype(np.float32)


def _smoothstep(edge0: float, edge1: float, x: FloatArray) -> FloatArray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _luma_rec709(rgb: FloatArray) -> FloatArray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(
        np.float32
    )


def apply_exposure_transform(grid: FloatArray, state: GradeState) -> FloatArray:
    """Apply Exposure, Highlight, Shadow, Contrast, Reference Curve, Compressor, and Black Lift."""
    has_compressor = state.compressor.enabled and (
        state.compressor.white_point < 99.9 or state.compressor.soft_clip > 0.0
    )
    has_black = state.black.enabled and state.black.lift_fade > 0.0
    has_knots = len(state.match_luma_knots) == 17 and any(
        abs(a - b) > 1e-5 for a, b in zip(state.match_luma_knots, DEFAULT_LUMA_KNOTS)
    )
    if (
        abs(state.exposure) < 1e-6
        and abs(state.highlight) < 1e-6
        and abs(state.shadow) < 1e-6
        and abs(state.contrast) < 1e-6
        and not has_compressor
        and not has_black
        and not has_knots
    ):
        return grid.copy()

    out = grid.astype(np.float32).copy()
    luma_disp = _luma_rec709(out)

    # Apply extracted 17-knot luminance curve smoothly preserving RGB chromatic ratios
    if has_knots:
        knot_x = np.array(DEFAULT_LUMA_KNOTS, dtype=np.float32)
        knot_y = np.array(state.match_luma_knots, dtype=np.float32)
        mapped_luma = np.interp(luma_disp, knot_x, knot_y).astype(np.float32)
        ratio = np.where(luma_disp > 1e-4, mapped_luma / np.maximum(luma_disp, 1e-4), 1.0)
        # Blend toe additive lift smoothly near black
        luma_delta = mapped_luma - luma_disp
        out = np.where(
            luma_disp[..., None] > 0.04,
            out * np.clip(ratio[..., None], 0.3, 2.2),
            out + luma_delta[..., None],
        )
        out = np.clip(out, 0.0, 1.0).astype(np.float32)
        luma_disp = _luma_rec709(out)

    # Convert to linear for Exposure + Contrast
    lin = rec709_gamma24_to_linear(out)
    if abs(state.exposure) > 1e-6:
        gain = np.float32(2.0 ** state.exposure)
        lin = lin * gain

    if abs(state.contrast) > 1e-6:
        pivot = np.float32(0.18)
        gamma_c = np.float32(2.0 ** (0.85 * state.contrast))
        lin = pivot * np.power(np.maximum(lin / pivot, 0.0), gamma_c)

    # Smooth highlight shoulder back into [0, 1] before display re-encoding
    out = linear_to_rec709_gamma24(np.maximum(lin, 0.0))

    # Zone Shadow & Highlight sculpting in display-referred space
    if abs(state.shadow) > 1e-6:
        w_sh = (1.0 - _smoothstep(0.02, 0.48, luma_disp))[..., None]
        sh_delta = np.float32(0.22 * state.shadow) * w_sh * (1.0 - out)
        out = out + sh_delta

    if abs(state.highlight) > 1e-6:
        w_hi = _smoothstep(0.45, 0.96, luma_disp)[..., None]
        hi_delta = np.float32(0.25 * state.highlight) * w_hi * out
        out = out + hi_delta

    # Film Module: Compressor (White Point, Range, Soft Clip)
    if has_compressor:
        wp = max(0.50, min(1.0, state.compressor.white_point / 100.0))
        knee_span = 0.45 * (state.compressor.range_val / 100.0)
        knee = max(0.15, wp - knee_span)
        soft = max(0.0, min(1.0, state.compressor.soft_clip))
        if soft > 0.0:
            excess = np.maximum(out - knee, 0.0)
            scale = max(wp - knee, 1e-4)
            compressed = knee + scale * (excess / (excess + scale * (0.35 + 1.15 * soft)))
            out = np.where(out > knee, compressed, out)
        out = np.minimum(out, wp)

    # Film Module: Black Lift / Fade
    if has_black:
        lift = np.float32(0.12 * state.black.lift_fade)
        out = out + lift * np.power(np.maximum(1.0 - out, 0.0), 2.0)

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_balance_transform(grid: FloatArray, state: GradeState) -> FloatArray:
    """Apply Temperature, Tint, Saturation, and Reference Match split-tone casts."""
    has_split = any(
        abs(v) > 1e-6
        for tup in (state.match_shadow_rgb, state.match_mid_rgb, state.match_highlight_rgb)
        for v in tup
    )
    if (
        abs(state.temperature) < 1e-6
        and abs(state.tint) < 1e-6
        and abs(state.saturation - 1.0) < 1e-6
        and not has_split
    ):
        return grid.copy()

    out = grid.astype(np.float32).copy()
    hsv = rgb_to_hsv(out)
    skin_attenuation = np.ones(out.shape[:-1], dtype=np.float32)
    if state.protect_skin_tones:
        skin_w = compute_skin_weight(hsv)
        skin_attenuation = (1.0 - 0.92 * skin_w).astype(np.float32)

    # Temperature & Tint in linear space with luminance preservation
    if abs(state.temperature) > 1e-6 or abs(state.tint) > 1e-6:
        t_norm = state.temperature / 100.0
        ti_norm = state.tint / 100.0
        r_mul = 1.0 + 0.35 * t_norm + 0.18 * ti_norm
        g_mul = 1.0 - 0.25 * ti_norm
        b_mul = 1.0 - 0.35 * t_norm + 0.18 * ti_norm
        mult = np.array([r_mul, g_mul, b_mul], dtype=np.float32)
        # Normalize multiplier by Rec.709 luminance weight to keep exposure neutral
        luma_norm = 0.2126 * mult[0] + 0.7152 * mult[1] + 0.0722 * mult[2]
        mult = mult / max(luma_norm, 1e-4)

        lin = rec709_gamma24_to_linear(out)
        wb_lin = lin * mult[None, None, None, :]
        eff_w = skin_attenuation[..., None]
        lin = lin + eff_w * (wb_lin - lin)
        out = linear_to_rec709_gamma24(np.clip(lin, 0.0, 1.0))

    # Reference Match split-tone offsets (shadows, midtones, highlights)
    if has_split:
        perc_l = _luma_rec709(out)
        w_sh = np.power(np.clip((0.35 - perc_l) / 0.35, 0.0, 1.0), 1.5)[..., None]
        w_hi = np.power(np.clip((perc_l - 0.65) / 0.35, 0.0, 1.0), 1.5)[..., None]
        w_mid = np.clip(1.0 - w_sh - w_hi, 0.0, 1.0)

        sh_vec = np.array(state.match_shadow_rgb, dtype=np.float32)
        mid_vec = np.array(state.match_mid_rgb, dtype=np.float32)
        hi_vec = np.array(state.match_highlight_rgb, dtype=np.float32)

        split_delta = (w_sh * sh_vec + w_mid * mid_vec + w_hi * hi_vec) * np.float32(0.65)
        split_delta *= skin_attenuation[..., None]
        # Fade gently near pure 0 and pure 1 endpoints
        endpoint_guard = (4.0 * out * (1.0 - out))
        out = np.clip(out + split_delta * endpoint_guard, 0.0, 1.0)

    # Global Saturation
    if abs(state.saturation - 1.0) > 1e-6:
        luma = _luma_rec709(out)[..., None]
        sat_factor = np.float32(state.saturation)
        if state.protect_skin_tones and sat_factor > 1.0:
            # Avoid over-saturating skin tones when boosting global saturation
            eff_sat = 1.0 + (sat_factor - 1.0) * (1.0 - 0.45 * (1.0 - skin_attenuation[..., None]))
        else:
            eff_sat = sat_factor
        out = np.clip(luma + eff_sat * (out - luma), 0.0, 1.0)

    return out.astype(np.float32)


def apply_shifter_transform(grid: FloatArray, state: GradeState) -> FloatArray:
    """Apply 6-vector Hue-vs-Hue rotations & RGB shifts with optional skin protection."""
    active_vecs = {
        ch: state.shifter_vectors[ch]
        for ch in SHIFTER_CHANNELS
        if (
            abs(state.shifter_vectors[ch].r) > 1e-6
            or abs(state.shifter_vectors[ch].g) > 1e-6
            or abs(state.shifter_vectors[ch].b) > 1e-6
        )
    }
    has_hue_rot = len(state.match_hue_deltas) == 6 and any(
        abs(d) > 1e-4 for d in state.match_hue_deltas
    )
    if not active_vecs and not has_hue_rot:
        return grid.copy()

    out = grid.astype(np.float32).copy()
    hsv = rgb_to_hsv(out)
    h = hsv[..., 0]
    s = hsv[..., 1]
    v = hsv[..., 2]

    # Gate chromatic shift smoothly away from neutral grays
    sat_gate = np.clip(s / 0.14, 0.0, 1.0)
    skin_guard = np.ones(out.shape[:-1], dtype=np.float32)
    if state.protect_skin_tones:
        skin_guard = (1.0 - 0.94 * compute_skin_weight(hsv)).astype(np.float32)

    # Hue-vs-Hue rotation from Reference Match
    if has_hue_rot:
        h_shift = np.zeros_like(h)
        for idx, ch in enumerate(SHIFTER_CHANNELS):
            rot_deg = float(state.match_hue_deltas[idx])
            if abs(rot_deg) < 1e-4:
                continue
            center = SECTOR_CENTERS_DEG[ch]
            ang = np.abs(((h - center + 180.0) % 360.0) - 180.0)
            w = np.where(ang < 60.0, 0.5 * (1.0 + np.cos(np.pi * ang / 60.0)), 0.0).astype(
                np.float32
            )
            h_shift += w * np.float32(rot_deg)
        hsv_rot = hsv.copy()
        hsv_rot[..., 0] = np.mod(h + h_shift * sat_gate * skin_guard, 360.0)
        out = hsv_to_rgb(hsv_rot)
        hsv = rgb_to_hsv(out)
        h = hsv[..., 0]
        s = hsv[..., 1]
        v = hsv[..., 2]
        sat_gate = np.clip(s / 0.14, 0.0, 1.0)

    if active_vecs:
        delta = np.zeros_like(out)
        for ch, vec in active_vecs.items():
            center = SECTOR_CENTERS_DEG[ch]
            ang = np.abs(((h - center + 180.0) % 360.0) - 180.0)
            w = np.where(ang < 60.0, 0.5 * (1.0 + np.cos(np.pi * ang / 60.0)), 0.0).astype(
                np.float32
            )
            shift_rgb = np.array([vec.r, vec.g, vec.b], dtype=np.float32) * np.float32(0.38)
            delta += (w * sat_gate * v)[..., None] * shift_rgb[None, None, None, :]
        delta *= skin_guard[..., None]
        out = np.clip(out + delta, 0.0, 1.0).astype(np.float32)

    return out.astype(np.float32)


_FILM_STOCK_PARAMS: dict[str, tuple[float, float, NDArray[np.float32]]] = {
    # (contrast_gamma, sat_bias, 3x3 cross-talk matrix)
    "Vision3 250D": (
        1.08,
        1.06,
        np.array([[1.03, -0.02, -0.01], [-0.01, 1.02, -0.01], [-0.02, 0.01, 1.01]], dtype=np.float32),
    ),
    "Vision3 500T": (
        1.06,
        1.03,
        np.array([[1.01, -0.01, 0.00], [-0.01, 1.01, 0.00], [-0.03, 0.02, 1.04]], dtype=np.float32),
    ),
    "Portra 400": (
        0.96,
        1.05,
        np.array([[1.04, -0.02, -0.02], [0.00, 1.01, -0.01], [-0.01, 0.02, 0.99]], dtype=np.float32),
    ),
    "Ektachrome 100": (
        1.16,
        1.14,
        np.array([[1.05, -0.03, -0.02], [-0.02, 1.04, -0.02], [-0.02, -0.01, 1.05]], dtype=np.float32),
    ),
}


def apply_film_look_transform(
    grid: FloatArray,
    state: GradeState,
    custom_lut_path: str | Path | None = None,
) -> FloatArray:
    """Apply Film Look intensity, Film Stock, Film Stock Print, Bleach, and optional custom .cube."""
    has_stock = state.film_stock.enabled
    has_print = state.film_stock_print.enabled and state.film_stock_print.density > 0.0
    has_bleach = state.bleach.enabled and (
        state.bleach.bypass_amount > 0.0 or state.bleach.contrast_boost > 0.0
    )
    has_custom = custom_lut_path is not None and state.custom_lut != "None"

    if (
        state.film_look <= 1e-6
        and not has_stock
        and not has_print
        and not has_bleach
        and not has_custom
    ):
        return grid.copy()

    out = grid.astype(np.float32).copy()

    # Optional external custom LUT first
    if has_custom and custom_lut_path is not None:
        p = Path(custom_lut_path)
        if p.is_file():
            loaded = read_cube(p)
            out = apply_trilinear_lut(out, loaded.data)

    # Film Look intensity: subtle Kodak 2383-inspired S-curve + cool shadow / warm highlight split
    if state.film_look > 1e-6:
        amt = np.float32(state.film_look)
        s_curve = out * out * (3.0 - 2.0 * out)
        # Blend 45% toward smooth S-curve at full film_look
        filmic = out + np.float32(0.45) * amt * (s_curve - out)
        luma = _luma_rec709(filmic)[..., None]
        tint_split = (
            np.array([-0.015, 0.003, 0.020], dtype=np.float32) * np.maximum(0.45 - luma, 0.0)
            + np.array([0.020, 0.008, -0.018], dtype=np.float32) * np.maximum(luma - 0.55, 0.0)
        )
        out = np.clip(filmic + amt * tint_split, 0.0, 1.0)

    # Film Module: Negative Film Stock
    if has_stock:
        fs = state.film_stock
        gamma_base, sat_base, mat = _FILM_STOCK_PARAMS.get(
            fs.preset, _FILM_STOCK_PARAMS["Vision3 250D"]
        )
        lin = rec709_gamma24_to_linear(out)
        # Exposure + Print Exposure stops
        tot_ev = fs.exposure + 0.6 * fs.print_exposure
        if abs(tot_ev) > 1e-6:
            lin = lin * np.float32(2.0 ** tot_ev)
        # Couplers control color matrix richness
        c_mix = np.float32(fs.couplers)
        eff_mat = np.eye(3, dtype=np.float32) + c_mix * (mat - np.eye(3, dtype=np.float32))
        lin = np.maximum(lin @ eff_mat.T, 0.0)
        # Development adjusts contrast slope
        dev_gamma = np.float32(1.0 + (gamma_base - 1.0) * (0.5 + fs.development))
        pivot = np.float32(0.18)
        lin = pivot * np.power(np.maximum(lin / pivot, 0.0), dev_gamma)
        out = linear_to_rec709_gamma24(np.clip(lin, 0.0, 1.0))
        # Subtle stock saturation via couplers
        luma = _luma_rec709(out)[..., None]
        eff_sat = np.float32(1.0 + (sat_base - 1.0) * (0.4 + 0.8 * fs.couplers))
        out = np.clip(luma + eff_sat * (out - luma), 0.0, 1.0)

    # Film Module: Print Stock Emulation
    if has_print:
        d = np.float32(state.film_stock_print.density)
        s_curve = out * out * (3.0 - 2.0 * out)
        # Richer black density + subtle toe/shoulder
        out = np.clip(out + np.float32(0.55) * d * (s_curve - out), 0.0, 1.0)

    # Film Module: Bleach Bypass
    if has_bleach:
        bypass = np.float32(state.bleach.bypass_amount)
        boost = np.float32(state.bleach.contrast_boost)
        luma = _luma_rec709(out)[..., None]
        desat = luma + np.float32(1.0 - 0.72 * bypass) * (out - luma)
        s_curve = desat * desat * (3.0 - 2.0 * desat)
        out = np.clip(desat + np.float32(0.65) * boost * (s_curve - desat), 0.0, 1.0)

    return out.astype(np.float32)


def apply_skin_transform(grid: FloatArray, state: GradeState) -> FloatArray:
    """Apply localized Gaussian-weighted Skin Tone hue/saturation/warmth control."""
    if abs(state.skin_tone) < 1e-6:
        return grid.copy()

    out = grid.astype(np.float32).copy()
    hsv = rgb_to_hsv(out)
    skin_w = compute_skin_weight(hsv)

    # Positive skin_tone warms slightly toward ~23 deg golden peach + gentle richness
    # Negative skin_tone cools/cleans slightly toward neutral rose-porcelain
    amt = np.float32(state.skin_tone)
    hue_shift = np.float32(-6.0) * amt * skin_w
    sat_shift = np.float32(0.14) * amt * skin_w
    val_shift = np.float32(0.03) * amt * skin_w

    hsv_adj = hsv.copy()
    hsv_adj[..., 0] = np.mod(hsv[..., 0] + hue_shift, 360.0)
    hsv_adj[..., 1] = np.clip(hsv[..., 1] * (1.0 + sat_shift), 0.0, 1.0)
    hsv_adj[..., 2] = np.clip(hsv[..., 2] + val_shift * hsv[..., 2], 0.0, 1.0)

    adjusted = hsv_to_rgb(hsv_adj)
    return np.clip(out + skin_w[..., None] * (adjusted - out), 0.0, 1.0).astype(
        np.float32
    )


def build_cst_in_lut(state: GradeState, size: int = DEFAULT_LUT_SIZE) -> CubeLUT:
    """Bake camera log/gamut -> Rec.709 working space LUT for CST_IN."""
    grid = create_identity_grid(size)
    transformed = camera_to_working_rec709(grid, state.cst_brand, state.cst_profile)
    return CubeLUT(size=size, data=transformed, title=f"CST_IN_{state.cst_brand}")


def build_cst_out_lut(state: GradeState, size: int = DEFAULT_LUT_SIZE) -> CubeLUT:
    """Bake working Rec.709 -> display output LUT for CST_OUT."""
    grid = create_identity_grid(size)
    transformed = working_to_display_rec709(grid)
    return CubeLUT(size=size, data=transformed, title="CST_OUT_Rec709")


def build_exposure_lut(state: GradeState, size: int = DEFAULT_LUT_SIZE) -> CubeLUT:
    """Bake EXPOSURE node 3D LUT."""
    grid = create_identity_grid(size)
    return CubeLUT(size=size, data=apply_exposure_transform(grid, state), title="EXPOSURE")


def build_balance_lut(state: GradeState, size: int = DEFAULT_LUT_SIZE) -> CubeLUT:
    """Bake BALANCE node 3D LUT."""
    grid = create_identity_grid(size)
    return CubeLUT(size=size, data=apply_balance_transform(grid, state), title="BALANCE")


def build_shifter_lut(state: GradeState, size: int = DEFAULT_LUT_SIZE) -> CubeLUT:
    """Bake SHIFTER 6-vector node 3D LUT."""
    grid = create_identity_grid(size)
    return CubeLUT(size=size, data=apply_shifter_transform(grid, state), title="SHIFTER")


def build_film_look_lut(
    state: GradeState,
    custom_lut_path: str | Path | None = None,
    size: int = DEFAULT_LUT_SIZE,
) -> CubeLUT:
    """Bake FILM_LOOK node 3D LUT."""
    grid = create_identity_grid(size)
    return CubeLUT(
        size=size,
        data=apply_film_look_transform(grid, state, custom_lut_path=custom_lut_path),
        title="FILM_LOOK",
    )


def build_skin_lut(state: GradeState, size: int = DEFAULT_LUT_SIZE) -> CubeLUT:
    """Bake SKIN node 3D LUT."""
    grid = create_identity_grid(size)
    return CubeLUT(size=size, data=apply_skin_transform(grid, state), title="SKIN")


def synthesize_match_lut(
    state: GradeState,
    custom_lut_path: str | Path | None = None,
    size: int = DEFAULT_LUT_SIZE,
) -> CubeLUT:
    """Synthesize a single combined 33^3 .cube LUT chaining EXPOSURE->BALANCE->SHIFTER->FILM_LOOK->SKIN."""
    grid = create_identity_grid(size)
    grid = apply_exposure_transform(grid, state)
    grid = apply_balance_transform(grid, state)
    grid = apply_shifter_transform(grid, state)
    grid = apply_film_look_transform(grid, state, custom_lut_path=custom_lut_path)
    grid = apply_skin_transform(grid, state)
    return CubeLUT(size=size, data=grid, title="PocketGrade_Match")
