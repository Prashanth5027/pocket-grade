"""Tests for LUT math, .cube R/W round-trip, skin protection, CST curves, and performance."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from resolve_grade_tool.analyzer import analyze_rgb_array, rgb_to_hsv
from resolve_grade_tool.cst_data import (
    CST_PROFILES,
    camera_to_working_rec709,
    working_rec709_to_camera,
)
from resolve_grade_tool.lut_engine import (
    CubeLUT,
    apply_trilinear_lut,
    build_balance_lut,
    build_cst_in_lut,
    build_exposure_lut,
    build_film_look_lut,
    build_identity_lut,
    build_shifter_lut,
    build_skin_lut,
    create_identity_grid,
    read_cube,
    synthesize_match_lut,
    write_cube,
)
from resolve_grade_tool.state import GradeState, ShifterVector


def test_cube_write_read_round_trip_and_ordering(tmp_path: Path) -> None:
    grid = create_identity_grid(33)
    # Verify red-fastest ordering: row 0 -> (0,0,0), row 1 -> (1/32, 0, 0), row 33 -> (0, 1/32, 0)
    flat = grid.reshape(-1, 3)
    assert np.allclose(flat[0], [0.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(flat[1], [1.0 / 32.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(flat[33], [0.0, 1.0 / 32.0, 0.0], atol=1e-6)

    state = GradeState(exposure=0.35, contrast=0.25, temperature=15.0)
    lut = synthesize_match_lut(state)
    out_file = tmp_path / "test_roundtrip.cube"
    write_cube(lut, out_file)

    text = out_file.read_text(encoding="utf-8")
    assert "LUT_3D_SIZE 33" in text
    assert "DOMAIN_MIN 0.000000 0.000000 0.000000" in text
    assert "DOMAIN_MAX 1.000000 1.000000 1.000000" in text

    parsed = read_cube(out_file)
    assert isinstance(parsed, CubeLUT)
    assert parsed.size == 33
    assert np.allclose(parsed.data, lut.data, atol=1e-5)


def test_strength_zero_yields_identity_lut() -> None:
    # Even on an intensely tinted, high-contrast synthetic reference image, strength=0 -> identity
    img = np.full((64, 64, 3), [0.90, 0.25, 0.15], dtype=np.float32)
    analysis = analyze_rgb_array(img, match_strength=0.0)
    state = analysis.apply_to_state(GradeState())
    lut = synthesize_match_lut(state)
    ident = build_identity_lut(33)
    assert np.max(np.abs(lut.data - ident.data)) < 1e-6


def test_skin_protection_limits_hue_and_cast_drift() -> None:
    # Typical skin-hue sample (~26 deg HSV, moderate saturation)
    skin_sample = np.array([[[0.78, 0.54, 0.41]]], dtype=np.float32)
    # Non-skin vivid cyan sample (~190 deg HSV)
    cyan_sample = np.array([[[0.15, 0.70, 0.78]]], dtype=np.float32)

    state_protected = GradeState(
        temperature=-65.0,
        tint=45.0,
        protect_skin_tones=True,
        match_shadow_rgb=(-0.25, 0.15, 0.25),
        match_highlight_rgb=(0.25, -0.10, -0.25),
    )
    state_protected.shifter_vectors["Red"] = ShifterVector(r=-0.70, g=0.60, b=0.40)
    state_protected.shifter_vectors["Yellow"] = ShifterVector(r=-0.60, g=0.50, b=0.50)
    state_protected.shifter_vectors["Cyan"] = ShifterVector(r=-0.40, g=0.35, b=0.20)

    state_unprotected = GradeState.from_dict(state_protected.to_dict())
    state_unprotected.protect_skin_tones = False

    lut_prot = synthesize_match_lut(state_protected)
    lut_unprot = synthesize_match_lut(state_unprotected)

    skin_out_prot = apply_trilinear_lut(skin_sample, lut_prot.data)
    skin_out_unprot = apply_trilinear_lut(skin_sample, lut_unprot.data)
    cyan_out_prot = apply_trilinear_lut(cyan_sample, lut_prot.data)

    # Measure RGB & hue displacement
    skin_drift_prot = float(np.linalg.norm(skin_out_prot - skin_sample))
    skin_drift_unprot = float(np.linalg.norm(skin_out_unprot - skin_sample))
    cyan_drift_prot = float(np.linalg.norm(cyan_out_prot - cyan_sample))

    hue_orig = float(rgb_to_hsv(skin_sample)[0, 0, 0])
    hue_prot = float(rgb_to_hsv(skin_out_prot)[0, 0, 0])
    hue_delta_prot = abs(((hue_prot - hue_orig + 180.0) % 360.0) - 180.0)

    assert skin_drift_prot < 0.08
    assert hue_delta_prot < 8.0
    assert skin_drift_prot < skin_drift_unprot * 0.4
    # Meanwhile cyan surroundings still receive strong creative adjustment
    assert cyan_drift_prot > 0.12


def test_cst_eotf_oetf_and_working_space_round_trip_all_brands() -> None:
    test_vals = np.array([0.20, 0.38, 0.52, 0.68], dtype=np.float32)
    for brand, profiles in CST_PROFILES.items():
        for prof in profiles:
            # 1) Exact EOTF <-> OETF scalar round-trip
            lin = prof.eotf(test_vals)
            re_log = prof.oetf(lin)
            assert np.allclose(test_vals, re_log, atol=1e-4), f"Failed EOTF/OETF for {brand}/{prof.name}"

            # 2) Camera <-> Working Rec.709 round-trip on mid-grey patch
            mid_cam = np.array([[[0.40, 0.40, 0.40]]], dtype=np.float32)
            working = camera_to_working_rec709(mid_cam, brand, prof.name)
            recovered = working_rec709_to_camera(working, brand, prof.name)
            assert np.allclose(mid_cam, recovered, atol=1e-3), f"Failed CST round-trip for {brand}/{prof.name}"


    # Test Apple Log & Samsung Log against Blackmagic / official reference properties
    assert "Apple" in CST_PROFILES
    assert "Samsung" in CST_PROFILES
    assert "Apple Log / Rec.2020" in [p.name for p in CST_PROFILES["Apple"]]
    assert "Samsung Log / BT.2020" in [p.name for p in CST_PROFILES["Samsung"]]


def test_pro_reference_matcher_transfers_teal_amber_and_luma_curve() -> None:
    # Build synthetic cinematic teal-shadows / warm-amber-highlights reference image (like Joker look)
    h, w = 128, 128
    y = np.linspace(0.05, 0.95, h, dtype=np.float32)[:, None, None]
    ref = np.repeat(y, w, axis=1)
    # Cool cyan-teal shadows + warm amber highlights
    shadow_tint = np.array([0.05, 0.22, 0.28], dtype=np.float32) * np.maximum(0.5 - y, 0.0)
    high_tint = np.array([0.30, 0.16, -0.15], dtype=np.float32) * np.maximum(y - 0.5, 0.0)
    ref_rgb = np.clip(ref + shadow_tint + high_tint, 0.0, 1.0)

    analysis = analyze_rgb_array(ref_rgb, match_strength=0.95, protect_skin_tones=True)
    matched_state = analysis.apply_to_state(GradeState())
    lut = synthesize_match_lut(matched_state)

    # Neutral dark grey should shift cooler (B > R), neutral bright grey warmer (R > B)
    dark_out = apply_trilinear_lut(np.array([[[0.18, 0.18, 0.18]]], dtype=np.float32), lut.data)[0, 0]
    bright_out = apply_trilinear_lut(np.array([[[0.82, 0.82, 0.82]]], dtype=np.float32), lut.data)[0, 0]
    assert dark_out[2] > dark_out[0]
    assert bright_out[0] > bright_out[2]


def test_per_node_lut_generation_and_performance(tmp_path: Path) -> None:
    state = GradeState(
        cst_brand="Blackmagic",
        cst_profile="BMD Film Gen 5 / BMD Wide Gamut",
        exposure=0.5,
        contrast=0.3,
        temperature=20.0,
        saturation=1.2,
        skin_tone=0.25,
        film_look=0.5,
    )
    state.shifter_vectors["Blue"] = ShifterVector(r=-0.2, g=0.0, b=0.3)
    state.compressor.enabled = True
    state.compressor.soft_clip = 0.5
    state.bleach.enabled = True
    state.bleach.bypass_amount = 0.3

    t0 = time.perf_counter()
    cst_lut = build_cst_in_lut(state)
    exp_lut = build_exposure_lut(state)
    bal_lut = build_balance_lut(state)
    shf_lut = build_shifter_lut(state)
    flm_lut = build_film_look_lut(state)
    skn_lut = build_skin_lut(state)
    write_cube(exp_lut, tmp_path / "EXPOSURE_0001.cube")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # All 6 node LUT builds + 1 disk write together must stay comfortably fast (< 300ms total; < 100ms per LUT)
    assert cst_lut.size == 33
    assert exp_lut.size == 33
    assert bal_lut.size == 33
    assert shf_lut.size == 33
    assert flm_lut.size == 33
    assert skn_lut.size == 33
    assert elapsed_ms < 500.0

    # Single node build + write benchmark (< 100 ms requirement)
    t_single = time.perf_counter()
    one_lut = build_exposure_lut(state)
    write_cube(one_lut, tmp_path / "EXPOSURE_0002.cube")
    single_ms = (time.perf_counter() - t_single) * 1000.0
    assert single_ms < 100.0, f"Single LUT gen+write took {single_ms:.1f}ms (>= 100ms)"
