"""Tests for GradeState serialization, UI slider scaling, and active counts."""

from __future__ import annotations

import json
from pathlib import Path

from resolve_grade_tool.state import (
    SCHEMA_VERSION,
    SLIDER_SPECS,
    GradeState,
    ShifterVector,
    format_match_strength,
    load_preset,
    save_preset,
)


def test_slider_spec_int_float_mapping() -> None:
    spec = SLIDER_SPECS["exposure"]
    assert spec.ui_min == -200
    assert spec.ui_max == 200
    assert spec.to_ui_int(0.18) == 18
    assert spec.from_ui_int(18) == 0.18
    assert spec.from_ui_int(999) == 2.0
    assert spec.format_value(0.18) == "+0.18"
    assert spec.format_value(-0.5) == "-0.50"
    assert spec.format_value(0.0) == "0.00"

    assert format_match_strength(0.70) == "70%"


def test_state_json_round_trip_and_missing_keys(tmp_path: Path) -> None:
    state = GradeState(
        cst_brand="Sony",
        cst_profile="S-Log3 / S-Gamut3.Cine",
        exposure=0.45,
        temperature=-18.0,
        saturation=1.22,
        protect_skin_tones=False,
    )
    state.shifter_vectors["Red"] = ShifterVector(r=0.25, g=-0.1, b=0.0)
    state.halation_lab.enabled = True
    state.halation_lab.style = "35mm Classic"
    state.halation_lab.intensity = 0.6
    state.film_stock.enabled = True
    state.grain_module.enabled = True

    assert state.active_lab_count() == 1
    assert state.active_film_module_count() == 2

    preset_file = tmp_path / "look.json"
    save_preset(state, preset_file)

    loaded = load_preset(preset_file)
    assert loaded.cst_brand == "Sony"
    assert loaded.cst_profile == "S-Log3 / S-Gamut3.Cine"
    assert loaded.exposure == 0.45
    assert loaded.temperature == -18.0
    assert loaded.saturation == 1.22
    assert loaded.protect_skin_tones is False
    assert loaded.shifter_vectors["Red"].r == 0.25
    assert loaded.halation_lab.enabled is True
    assert loaded.halation_lab.style == "35mm Classic"
    assert loaded.active_film_module_count() == 2

    # Partial / legacy JSON missing keys and containing unknown fields should load cleanly
    partial = {
        "schema_version": SCHEMA_VERSION,
        "state": {
            "exposure": 99.0,  # out of range -> clamped to +2.0
            "future_unknown_key": "ignored",
            "bleach": {"enabled": True},
        },
    }
    partial_path = tmp_path / "partial.json"
    partial_path.write_text(json.dumps(partial), encoding="utf-8")
    recovered = load_preset(partial_path)
    assert recovered.exposure == 2.0
    assert recovered.bleach.enabled is True
    assert recovered.bleach.bypass_amount == 0.0
    assert recovered.saturation == 1.0


def test_reset_grade_preserves_cst_by_default() -> None:
    state = GradeState(
        cst_brand="ARRI",
        cst_profile="LogC4 / AWG4",
        exposure=1.1,
        contrast=-0.4,
        saturation=1.4,
    )
    state.halation_lab.enabled = True
    state.reset_grade(preserve_cst=True)
    assert state.cst_brand == "ARRI"
    assert state.cst_profile == "LogC4 / AWG4"
    assert state.exposure == 0.0
    assert state.contrast == 0.0
    assert state.saturation == 1.0
    assert state.halation_lab.enabled is False
