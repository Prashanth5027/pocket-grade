"""Offline reference image analyzer using Pillow and NumPy only.

Loads a .jpg/.png reference image, downsamples to 256x256, converts sRGB -> linear
Rec.709 light, extracts luminance percentiles, split-tone chromaticity offsets,
global saturation, 6-sector hue/saturation bias, optional skin-vs-surroundings
separation, and top-5 dominant palette swatches.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from .cst_data import linear_rec709_to_oklab, oklab_to_linear_rec709, srgb_to_linear
from .state import (
    DEFAULT_HUE_DELTAS,
    DEFAULT_LUMA_KNOTS,
    SHIFTER_CHANNELS,
    SLIDER_SPECS,
    GradeState,
    ShifterVector,
)

FloatArray = NDArray[np.float32]
ProgressCallback = Callable[[int, str], None]

ANALYSIS_SIZE = (256, 256)
SECTOR_CENTERS_DEG: dict[str, float] = {
    "Red": 0.0,
    "Yellow": 60.0,
    "Green": 120.0,
    "Cyan": 180.0,
    "Blue": 240.0,
    "Magenta": 300.0,
}


def rgb_to_hsv(rgb: FloatArray) -> FloatArray:
    """Vectorized RGB [0, 1] -> HSV (H in degrees [0, 360), S in [0, 1], V in [0, 1])."""
    arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax, dtype=np.float32)
    mask = delta > 1e-6

    r_max = mask & (cmax == r)
    g_max = mask & (cmax == g) & ~r_max
    b_max = mask & ~r_max & ~g_max

    safe_delta = np.where(mask, delta, 1.0)
    h = np.where(r_max, 60.0 * (((g - b) / safe_delta) % 6.0), h)
    h = np.where(g_max, 60.0 * (((b - r) / safe_delta) + 2.0), h)
    h = np.where(b_max, 60.0 * (((r - g) / safe_delta) + 4.0), h)
    h = np.mod(h, 360.0)

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return np.stack((h, s, v), axis=-1).astype(np.float32)


def hsv_to_rgb(hsv: FloatArray) -> FloatArray:
    """Vectorized HSV (H in [0, 360), S in [0, 1], V in [0, 1]) -> RGB [0, 1]."""
    arr = np.asarray(hsv, dtype=np.float32)
    h = np.mod(arr[..., 0], 360.0) / 60.0
    s = np.clip(arr[..., 1], 0.0, 1.0)
    v = np.clip(arr[..., 2], 0.0, 1.0)

    c = v * s
    x = c * (1.0 - np.abs(np.mod(h, 2.0) - 1.0))
    m = v - c

    sector = np.floor(h).astype(np.int32) % 6
    zeros = np.zeros_like(c)

    r_p = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
        [c, x, zeros, zeros, x, c],
    )
    g_p = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
        [x, c, c, x, zeros, zeros],
    )
    b_p = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
        [zeros, zeros, x, c, c, x],
    )
    return np.clip(np.stack((r_p + m, g_p + m, b_p + m), axis=-1), 0.0, 1.0).astype(
        np.float32
    )


def compute_skin_weight(hsv: FloatArray) -> FloatArray:
    """Compute smooth Gaussian skin-tone protection weight in [0, 1].

    Targets human skin hues centered near ~28 degrees (spanning ~15-45 deg HSV)
    with moderate saturation (0.12..0.75) and mid luminance (0.12..0.94).
    """
    h = hsv[..., 0]
    s = hsv[..., 1]
    v = hsv[..., 2]

    # Shortest circular angular distance around 30 degrees with smooth Gaussian falloff (~15-45 deg band)
    dh = np.abs(((h - 30.0 + 180.0) % 360.0) - 180.0)
    dh_soft = np.maximum(dh - 7.0, 0.0)
    hue_w = np.exp(-0.5 * (dh_soft / 11.0) ** 2)

    # Smooth saturation gate: ramp in [0.08, 0.16], fade out [0.68, 0.85]
    sat_low = np.clip((s - 0.08) / 0.10, 0.0, 1.0)
    sat_high = np.clip((0.85 - s) / 0.18, 0.0, 1.0)
    sat_w = sat_low * sat_high

    # Avoid near-black noise or clipped specular highlights
    val_low = np.clip((v - 0.10) / 0.10, 0.0, 1.0)
    val_high = np.clip((0.97 - v) / 0.07, 0.0, 1.0)

    return np.clip(hue_w * sat_w * val_low * val_high, 0.0, 1.0).astype(np.float32)


def load_image_rgb_float(image_path: str | Path, size: tuple[int, int] = ANALYSIS_SIZE) -> FloatArray:
    """Load JPG/PNG with EXIF orientation, convert to RGB, and downsample."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Reference image not found: {path}")
    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img).convert("RGB")
        resized = oriented.resize(size, Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def extract_palette(
    source: str | Path | NDArray[np.uint8] | FloatArray,
    k: int = 5,
    max_iter: int = 12,
) -> list[tuple[int, int, int]]:
    """Extract top-k dominant RGB uint8 colors using deterministic vectorized k-means."""
    if isinstance(source, (str, Path)):
        rgb_f = load_image_rgb_float(source, size=(64, 64))
    else:
        arr = np.asarray(source)
        if arr.dtype == np.uint8:
            rgb_f = arr.astype(np.float32) / np.float32(255.0)
        else:
            rgb_f = np.clip(arr.astype(np.float32), 0.0, 1.0)
        # Uniform stride downsample to <= 4096 pixels for fast clustering
        if rgb_f.ndim == 3 and rgb_f.shape[0] * rgb_f.shape[1] > 4096:
            step_y = max(1, rgb_f.shape[0] // 64)
            step_x = max(1, rgb_f.shape[1] // 64)
            rgb_f = rgb_f[::step_y, ::step_x, :3]

    pixels = rgb_f.reshape(-1, 3)
    if pixels.shape[0] == 0:
        return [(128, 128, 128)] * k

    # Deterministic initialization by quantile spacing along perceptual luminance
    luma = 0.2126 * pixels[:, 0] + 0.7152 * pixels[:, 1] + 0.0722 * pixels[:, 2]
    order = np.argsort(luma)
    sorted_px = pixels[order]
    init_idx = np.linspace(0, len(sorted_px) - 1, num=k, dtype=np.int32)
    centroids = sorted_px[init_idx].copy()

    labels = np.zeros(len(pixels), dtype=np.int32)
    for _ in range(max_iter):
        # (N, 1, 3) - (1, K, 3) -> squared Euclidean distance (N, K)
        dists = np.sum((pixels[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for idx in range(k):
            mask = labels == idx
            if np.any(mask):
                centroids[idx] = np.mean(pixels[mask], axis=0)

    counts = np.bincount(labels, minlength=k)
    ranked = np.argsort(-counts)
    swatches: list[tuple[int, int, int]] = []
    for idx in ranked:
        rgb_u8 = tuple(int(round(float(c) * 255.0)) for c in np.clip(centroids[idx], 0.0, 1.0))
        swatches.append((rgb_u8[0], rgb_u8[1], rgb_u8[2]))
    return swatches


def palette_to_hex(swatches: list[tuple[int, int, int]]) -> list[str]:
    """Convert RGB uint8 tuples to #RRGGBB strings."""
    return [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in swatches]


@dataclass(frozen=True)
class AnalysisResult:
    """Structured output from offline reference image analysis."""

    recommended_sliders: dict[str, Any]
    stats: dict[str, Any]
    palette: list[tuple[int, int, int]]

    def apply_to_state(self, base_state: GradeState | None = None) -> GradeState:
        """Return a GradeState populated with the extracted slider recommendations."""
        state = replace(base_state) if base_state is not None else GradeState()
        rec = self.recommended_sliders
        state.exposure = float(rec["exposure"])
        state.highlight = float(rec["highlight"])
        state.shadow = float(rec["shadow"])
        state.contrast = float(rec["contrast"])
        state.temperature = float(rec["temperature"])
        state.tint = float(rec["tint"])
        state.saturation = float(rec["saturation"])
        state.skin_tone = float(rec["skin_tone"])
        state.match_shadow_rgb = tuple(rec["match_shadow_rgb"])
        state.match_mid_rgb = tuple(rec["match_mid_rgb"])
        state.match_highlight_rgb = tuple(rec["match_highlight_rgb"])
        state.match_luma_knots = tuple(rec.get("match_luma_knots", DEFAULT_LUMA_KNOTS))
        state.match_hue_deltas = tuple(rec.get("match_hue_deltas", DEFAULT_HUE_DELTAS))

        vectors: dict[str, ShifterVector] = {}
        raw_vecs = rec.get("shifter_vectors", {})
        for ch in SHIFTER_CHANNELS:
            vec = raw_vecs.get(ch, {"r": 0.0, "g": 0.0, "b": 0.0})
            vectors[ch] = ShifterVector(
                r=float(vec["r"]),
                g=float(vec["g"]),
                b=float(vec["b"]),
            ).clamp()
        state.shifter_vectors = vectors
        return state


def _zone_chromaticity_offset(
    lin_rgb: FloatArray, lin_y: FloatArray, mask: NDArray[np.bool_]
) -> tuple[float, float, float]:
    """Compute normalized mean (R-Y, G-Y, B-Y) chromaticity offset for a tonal mask."""
    if not np.any(mask):
        return (0.0, 0.0, 0.0)
    y_vals = np.maximum(lin_y[mask], 0.05)
    diff = (lin_rgb[mask] - lin_y[mask, None]) / y_vals[:, None]
    mean_offset = np.mean(diff, axis=0)
    return (
        float(np.clip(mean_offset[0], -0.4, 0.4)),
        float(np.clip(mean_offset[1], -0.4, 0.4)),
        float(np.clip(mean_offset[2], -0.4, 0.4)),
    )


def analyze_rgb_array(
    srgb_array: FloatArray,
    match_strength: float = 0.70,
    protect_skin_tones: bool = True,
    separate_skin_and_surroundings: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> AnalysisResult:
    """Analyze an sRGB [0, 1] float32 image array and recommend GradeState sliders.

    Returns documented slider dictionary scaled by `match_strength` in [0, 1].
    At `match_strength == 0.0`, all sliders resolve exactly to neutral defaults.
    """
    strength = SLIDER_SPECS["match_strength"].clamp(match_strength)

    if progress_cb:
        progress_cb(10, "Converting sRGB to linear Rec.709...")

    srgb = np.clip(np.asarray(srgb_array, dtype=np.float32), 0.0, 1.0)
    lin_rgb = srgb_to_linear(srgb)
    lin_y = (
        0.2126 * lin_rgb[..., 0]
        + 0.7152 * lin_rgb[..., 1]
        + 0.0722 * lin_rgb[..., 2]
    ).astype(np.float32)
    perc_l = np.power(np.clip(lin_y, 0.0, 1.0), 1.0 / 2.4).astype(np.float32)

    if progress_cb:
        progress_cb(30, "Extracting luminance curve and percentiles...")

    p05, p25, p50, p75, p95 = [
        float(v) for v in np.percentile(perc_l, [5.0, 25.0, 50.0, 75.0, 95.0])
    ]

    # Map percentiles against a balanced neutral photographic baseline:
    # p50 ~ 0.45, IQR (p75 - p25) ~ 0.36, p05 ~ 0.05, p95 ~ 0.90
    raw_exposure = float(np.clip((p50 - 0.45) * 3.0, -2.0, 2.0))
    iqr = p75 - p25
    spread_90 = p95 - p05
    raw_contrast = float(
        np.clip(((iqr - 0.36) * 1.8 + (spread_90 - 0.85) * 0.8), -1.0, 1.0)
    )
    raw_shadow = float(np.clip((p05 - 0.05) * 3.5, -1.0, 1.0))
    raw_highlight = float(np.clip((p95 - 0.90) * 3.5, -1.0, 1.0))

    # 17-knot tonal silhouette (captures lifted film toe, mid curve, and highlight roll-off)
    base_knots = np.array(DEFAULT_LUMA_KNOTS, dtype=np.float32)
    if spread_90 > 0.18:
        q_probs = np.linspace(2.0, 98.0, 17)
        ref_q = np.percentile(perc_l, q_probs).astype(np.float32)
        # Re-center around base curve so overall brightness goes into Exposure slider,
        # while relative toe/mid/shoulder curvature transfers via match_luma_knots
        ref_norm = (ref_q - ref_q[0]) / max(float(ref_q[-1] - ref_q[0]), 1e-4)
        toe_lift = float(np.clip(ref_q[0] - 0.02, 0.0, 0.12))
        ceil_drop = float(np.clip(1.0 - max(0.86, float(ref_q[-1])), 0.0, 0.12))
        shaped = toe_lift + ref_norm * (1.0 - toe_lift - ceil_drop)
        # Smooth blend toward shaped tonal curve scaled by match_strength
        raw_knots = base_knots + 0.65 * (shaped - base_knots)
        raw_knots = np.maximum.accumulate(np.clip(raw_knots, 0.0, 1.0))
        luma_knots = tuple(
            float(b + strength * (k - b)) for b, k in zip(base_knots, raw_knots)
        )
    else:
        luma_knots = DEFAULT_LUMA_KNOTS

    if progress_cb:
        progress_cb(55, "Analyzing Oklab shadow/mid/highlight split-toning...")

    hsv = rgb_to_hsv(srgb)
    skin_w = compute_skin_weight(hsv)
    skin_coverage = float(np.mean(skin_w))

    # Optional isolation: compute ambient casts from surroundings when skin is significant
    scene_mask = np.ones(perc_l.shape, dtype=bool)
    if separate_skin_and_surroundings:
        non_skin = skin_w < 0.30
        if np.sum(non_skin) >= int(0.10 * perc_l.size):
            scene_mask = non_skin

    oklab = linear_rec709_to_oklab(lin_rgb)
    neutral_50 = oklab_to_linear_rec709(np.array([0.5, 0.0, 0.0], dtype=np.float32))

    def _oklab_zone_offset(mask: NDArray[np.bool_]) -> tuple[float, float, float]:
        if not np.any(mask):
            return (0.0, 0.0, 0.0)
        mean_a = float(np.mean(oklab[..., 1][mask]))
        mean_b = float(np.mean(oklab[..., 2][mask]))
        # Convert perceptual Oklab (a, b) chromaticity into luminance-neutral linear Rec.709 delta
        rgb_shifted = oklab_to_linear_rec709(
            np.array([0.5, np.clip(mean_a * 1.35, -0.25, 0.25), np.clip(mean_b * 1.35, -0.25, 0.25)], dtype=np.float32)
        )
        delta = rgb_shifted - neutral_50
        return (
            float(np.clip(delta[0] * 1.4, -0.75, 0.75)),
            float(np.clip(delta[1] * 1.4, -0.75, 0.75)),
            float(np.clip(delta[2] * 1.4, -0.75, 0.75)),
        )

    shadow_mask = scene_mask & (perc_l < 0.25)
    mid_mask = scene_mask & (perc_l >= 0.25) & (perc_l <= 0.75)
    high_mask = scene_mask & (perc_l > 0.75)

    sh_off = _oklab_zone_offset(shadow_mask)
    mid_off = _oklab_zone_offset(mid_mask)
    hi_off = _oklab_zone_offset(high_mask)

    # Derive global temperature (warm R vs cool B) and tint (green vs magenta)
    eff_mid = mid_off if np.any(mid_mask) else _oklab_zone_offset(scene_mask)
    raw_temp = float(np.clip((eff_mid[0] - eff_mid[2]) * 145.0, -100.0, 100.0))
    raw_tint = float(np.clip((-eff_mid[1] + 0.5 * (eff_mid[0] + eff_mid[2])) * 145.0, -100.0, 100.0))

    # Richer split-toning preserved per zone (e.g. teal shadows + warm amber highlights)
    match_shadow = tuple(float(np.clip(sh_off[i] - 0.5 * eff_mid[i], -0.70, 0.70)) for i in range(3))
    match_mid = tuple(float(np.clip(eff_mid[i] * 0.35, -0.45, 0.45)) for i in range(3))
    match_high = tuple(float(np.clip(hi_off[i] - 0.5 * eff_mid[i], -0.70, 0.70)) for i in range(3))

    if progress_cb:
        progress_cb(80, "Measuring saturation and 6-vector Hue-vs-Hue bias...")

    chroma_valid = scene_mask & (hsv[..., 2] > 0.08) & (hsv[..., 2] < 0.96)
    if np.any(chroma_valid):
        mean_sat = float(np.mean(hsv[..., 1][chroma_valid]))
    else:
        mean_sat = 0.35
    raw_sat_delta = float(np.clip((mean_sat - 0.35) * 1.4, -1.0, 1.0))

    # 6-sector hue rotation & RGB shifter bias (analogous to Hue-vs-Hue + Color Adjust nodes)
    shifter_rec: dict[str, dict[str, float]] = {}
    hue_deltas: list[float] = []
    h_vals = hsv[..., 0]
    s_vals = hsv[..., 1]
    colorful = chroma_valid & (s_vals > 0.14)
    for ch in SHIFTER_CHANNELS:
        center = SECTOR_CENTERS_DEG[ch]
        signed_diff = ((h_vals - center + 180.0) % 360.0) - 180.0
        ang_dist = np.abs(signed_diff)
        sec_mask = colorful & (ang_dist <= 30.0)
        if np.sum(sec_mask) >= 16:
            sec_off = _zone_chromaticity_offset(lin_rgb, lin_y, sec_mask)
            r_shift = float(np.clip((sec_off[0] - eff_mid[0]) * 0.65, -1.0, 1.0))
            g_shift = float(np.clip((sec_off[1] - eff_mid[1]) * 0.65, -1.0, 1.0))
            b_shift = float(np.clip((sec_off[2] - eff_mid[2]) * 0.65, -1.0, 1.0))
            mean_h_shift = float(np.clip(np.mean(signed_diff[sec_mask]) * 0.75, -24.0, 24.0))
        else:
            r_shift, g_shift, b_shift = 0.0, 0.0, 0.0
            mean_h_shift = 0.0
        shifter_rec[ch] = {
            "r": r_shift * strength,
            "g": g_shift * strength,
            "b": b_shift * strength,
        }
        hue_deltas.append(mean_h_shift * strength)

    # Skin tone evaluation
    skin_pixels = skin_w >= 0.35
    if np.sum(skin_pixels) >= 12:
        skin_hue_mean = float(np.mean(h_vals[skin_pixels]))
        skin_sat_mean = float(np.mean(s_vals[skin_pixels]))
        # Ideal warm healthy skin near ~24 deg; positive skin_tone warms/enriches slightly
        hue_err = ((26.0 - skin_hue_mean + 180.0) % 360.0) - 180.0
        sat_err = skin_sat_mean - 0.36
        raw_skin_tone = float(np.clip(hue_err * 0.02 + sat_err * 0.6, -1.0, 1.0))
        if protect_skin_tones and not separate_skin_and_surroundings:
            raw_skin_tone *= 0.5
    else:
        raw_skin_tone = 0.0

    # Apply match_strength scaling cleanly around neutral defaults
    recommended_sliders: dict[str, Any] = {
        "exposure": SLIDER_SPECS["exposure"].clamp(raw_exposure * strength),
        "highlight": SLIDER_SPECS["highlight"].clamp(raw_highlight * strength),
        "shadow": SLIDER_SPECS["shadow"].clamp(raw_shadow * strength),
        "contrast": SLIDER_SPECS["contrast"].clamp(raw_contrast * strength),
        "temperature": SLIDER_SPECS["temperature"].clamp(raw_temp * strength),
        "tint": SLIDER_SPECS["tint"].clamp(raw_tint * strength),
        "saturation": SLIDER_SPECS["saturation"].clamp(1.0 + raw_sat_delta * strength),
        "skin_tone": SLIDER_SPECS["skin_tone"].clamp(raw_skin_tone * strength),
        "shifter_vectors": shifter_rec,
        "match_shadow_rgb": tuple(v * strength for v in match_shadow),
        "match_mid_rgb": tuple(v * strength for v in match_mid),
        "match_highlight_rgb": tuple(v * strength for v in match_high),
        "match_luma_knots": luma_knots,
        "match_hue_deltas": tuple(hue_deltas),
    }

    if progress_cb:
        progress_cb(95, "Extracting dominant palette...")

    palette = extract_palette(srgb, k=5)

    if progress_cb:
        progress_cb(100, "Reference analysis complete")

    stats = {
        "percentiles": {"p05": p05, "p25": p25, "p50": p50, "p75": p75, "p95": p95},
        "zone_offsets": {
            "shadow": sh_off,
            "midtone": mid_off,
            "highlight": hi_off,
        },
        "mean_saturation": mean_sat,
        "skin_coverage": skin_coverage,
        "separate_skin_and_surroundings": separate_skin_and_surroundings,
        "protect_skin_tones": protect_skin_tones,
        "match_strength": strength,
    }
    return AnalysisResult(
        recommended_sliders=recommended_sliders,
        stats=stats,
        palette=palette,
    )


def analyze_reference_image(
    image_path: str | Path,
    match_strength: float = 0.70,
    protect_skin_tones: bool = True,
    separate_skin_and_surroundings: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> AnalysisResult:
    """Load a .jpg/.png reference image and run offline color analysis at 256x256."""
    if progress_cb:
        progress_cb(0, "Loading reference image...")
    srgb = load_image_rgb_float(image_path, size=ANALYSIS_SIZE)
    return analyze_rgb_array(
        srgb_array=srgb,
        match_strength=match_strength,
        protect_skin_tones=protect_skin_tones,
        separate_skin_and_surroundings=separate_skin_and_surroundings,
        progress_cb=progress_cb,
    )
