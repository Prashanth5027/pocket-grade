"""Tests for Tkinter fallback panel and Resolve Free detached launcher behavior."""

from __future__ import annotations

from pathlib import Path
import time
import tkinter as tk

import numpy as np
from PIL import Image
import pytest

from resolve_grade_tool import ui_panel
from resolve_grade_tool.lut_engine import read_cube
from resolve_grade_tool.resolve_bridge import ResolveBridge
from resolve_grade_tool.tk_panel import PocketGradeTkPanel


def _create_tk_root() -> tk.Tk:
    try:
        root = tk.Tk()
        root.withdraw()
        return root
    except tk.TclError as exc:
        pytest.skip(f"No display available for Tk tests: {exc}")
        raise


def test_tk_panel_screens_analysis_and_cube_export(tmp_path: Path) -> None:
    root = _create_tk_root()
    try:
        bridge = ResolveBridge(resolve_app=None, lut_root=tmp_path, auto_discover_resolve=False)
        panel = PocketGradeTkPanel(root=root, bridge=bridge, lut_export_dir=tmp_path / "PocketGrade")

        # Screen switch & collapsibles
        panel.switch_screen(1)
        panel.toggle_lab_section()
        assert panel._lab_expanded is True
        panel.toggle_film_module_section()
        assert panel._film_mod_expanded is True

        # Reference analysis + auto-export combined 33^3 .cube
        ref_img = tmp_path / "sunset.png"
        arr = np.full((64, 64, 3), [215, 130, 75], dtype=np.uint8)
        Image.fromarray(arr).save(ref_img)
        panel.state.reference_path = str(ref_img)
        panel.start_reference_analysis()

        deadline = time.monotonic() + 5.0
        finished = False
        while time.monotonic() < deadline:
            root.update()
            if not panel._analysis_running:
                finished = True
                break
            time.sleep(0.02)

        assert finished is True
        expected_cube = tmp_path / "PocketGrade" / "sunset.cube"
        assert expected_cube.is_file()
        parsed = read_cube(expected_cube)
        assert parsed.size == 33
    finally:
        root.destroy()


def test_launch_ui_spawns_detached_tk_on_resolve_free(monkeypatch) -> None:
    spawned: list[list[str]] = []

    class DummyPopen:
        def __init__(self, cmd, **_kwargs) -> None:
            spawned.append(cmd)

    class FreeFusion:
        UIManager = None

    class FreeResolve:
        def Fusion(self):
            return FreeFusion()

    class DummyBmd:
        pass

    monkeypatch.setattr(ui_panel.subprocess, "Popen", DummyPopen)
    monkeypatch.setattr(ui_panel, "_find_python_gui_executable", lambda: r"C:\Python314\pythonw.exe")

    rc = ui_panel.launch_ui(resolve_app=FreeResolve(), fusion_app=FreeFusion(), bmd_module=DummyBmd())
    assert rc == 0
    assert len(spawned) == 1
    assert spawned[0] == [r"C:\Python314\pythonw.exe", "-m", "resolve_grade_tool.tk_panel"]
