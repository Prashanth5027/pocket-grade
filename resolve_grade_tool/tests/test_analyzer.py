"""Tests for offline Pillow + NumPy reference analyzer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from resolve_grade_tool.analyzer import (
    analyze_reference_image,
    analyze_rgb_array,
    extract_palette,
    hsv_to_rgb,
    palette_to_hex,
    rgb_to_hsv,
)
from resolve_grade_tool.state import GradeState


def test_rgb_hsv_round_trip() -> None:
    rng = np.random.default_rng(42)
    rgb = rng.uniform(0.05, 0.95, size=(64, 64, 3)).astype(np.float32)
    round_trip = hsv_to_rgb(rgb_to_hsv(rgb))
    assert np.allclose(rgb, round_trip, atol=1e-5)


def test_strength_zero_returns_neutral_defaults() -> None:
    img = np.full((128, 128, 3), [0.85, 0.45, 0.20], dtype=np.float32)
    res = analyze_rgb_array(img, match_strength=0.0)
    rec = res.recommended_sliders
    assert rec["exposure"] == 0.0
    assert rec["highlight"] == 0.0
    assert rec["shadow"] == 0.0
    assert rec["contrast"] == 0.0
    assert rec["temperature"] == 0.0
    assert rec["tint"] == 0.0
    assert rec["saturation"] == 1.0
    assert rec["skin_tone"] == 0.0
    for vec in rec["shifter_vectors"].values():
        assert vec == {"r": 0.0, "g": 0.0, "b": 0.0}


def test_warm_high_contrast_and_cool_low_key_directions(tmp_path: Path) -> None:
    # Build synthetic warm bright high-contrast image and save as PNG
    h, w = 256, 256
    grad = np.linspace(0.05, 0.96, w, dtype=np.float32)[None, :, None]
    warm = np.repeat(grad, h, axis=0)
    warm_rgb = np.concatenate(
        [
            np.clip(warm * 1.15, 0.0, 1.0),
            np.clip(warm * 0.98, 0.0, 1.0),
            np.clip(warm * 0.72, 0.0, 1.0),
        ],
        axis=-1,
    )
    warm_path = tmp_path / "warm.png"
    Image.fromarray((warm_rgb * 255).astype(np.uint8)).save(warm_path)

    progress_events: list[int] = []
    res_warm = analyze_reference_image(
        warm_path,
        match_strength=1.0,
        progress_cb=lambda pct, _msg: progress_events.append(pct),
    )
    assert progress_events[0] == 0
    assert progress_events[-1] == 100
    assert sorted(progress_events) == progress_events
    assert res_warm.recommended_sliders["temperature"] > 10.0

    # Cool dark low-key image
    cool_rgb = np.full((128, 128, 3), [0.15, 0.22, 0.38], dtype=np.float32)
    res_cool = analyze_rgb_array(cool_rgb, match_strength=1.0)
    assert res_cool.recommended_sliders["temperature"] < -10.0
    assert res_cool.recommended_sliders["exposure"] < 0.0


def test_separate_skin_and_surroundings_isolates_ambient_cast() -> None:
    # Left half: skin-tone patch (~28 deg HSV); right half: cool teal backdrop
    img = np.zeros((128, 128, 3), dtype=np.float32)
    img[:, :64] = [0.76, 0.52, 0.39]  # natural skin tone
    img[:, 64:] = [0.22, 0.42, 0.62]  # cool blue background

    res_combined = analyze_rgb_array(
        img, match_strength=1.0, separate_skin_and_surroundings=False
    )
    res_separated = analyze_rgb_array(
        img, match_strength=1.0, separate_skin_and_surroundings=True
    )
    # Combined mixes warm skin with cool backdrop; separated sees cooler surroundings
    assert res_separated.recommended_sliders["temperature"] < res_combined.recommended_sliders["temperature"]

    # Ensure apply_to_state populates GradeState cleanly
    populated = res_separated.apply_to_state(GradeState(cst_brand="ARRI"))
    assert populated.cst_brand == "ARRI"
    assert populated.temperature == res_separated.recommended_sliders["temperature"]


def test_palette_extraction_returns_five_dominant_colors() -> None:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    colors = [
        (220, 40, 40),
        (30, 180, 70),
        (35, 90, 220),
        (230, 200, 40),
        (40, 40, 45),
    ]
    for idx, col in enumerate(colors):
        img[idx * 20 : (idx + 1) * 20, :] = col

    swatches = extract_palette(img, k=5)
    assert len(swatches) == 5
    hex_codes = palette_to_hex(swatches)
    assert len(hex_codes) == 5
    assert all(code.startswith("#") and len(code) == 7 for code in hex_codes)
    # Every injected color should be closely represented in extracted swatches
    for target in colors:
        min_dist = min(
            sum((a - b) ** 2 for a, b in zip(target, s)) for s in swatches
        )
        assert min_dist < 400
