"""Headless tests for ui_panel.py wiring, integer<->float mapping, debounce, and thread queue."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image

from resolve_grade_tool.resolve_bridge import ResolveBridge
from resolve_grade_tool.tests.fake_resolve import (
    FakeGraph,
    FakeProject,
    FakeResolve,
    FakeTimeline,
    FakeTimelineItem,
)
from resolve_grade_tool.ui_panel import DEBOUNCE_TIMER_ID, PocketGradePanel


class _SignalSlot:
    def __init__(self) -> None:
        self._callbacks: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        def _setter(fn: Any) -> None:
            self._callbacks[name] = fn

        return _setter

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_callbacks":
            super().__setattr__(name, value)
        else:
            self._callbacks[name] = value

    def fire(self, event_name: str, ev: dict[str, Any] | None = None) -> None:
        cb = self._callbacks.get(event_name)
        if cb is not None:
            cb(ev or {})


class _OnProxy:
    def __init__(self) -> None:
        self._widgets: dict[str, _SignalSlot] = {}

    def __getattr__(self, widget_id: str) -> _SignalSlot:
        if widget_id not in self._widgets:
            self._widgets[widget_id] = _SignalSlot()
        return self._widgets[widget_id]


class FakeWidget:
    """Mock UIManager widget tracking attributes and items."""

    def __init__(self, props: dict[str, Any] | None = None, children: list[Any] | None = None) -> None:
        props = props or {}
        self.ID = props.get("ID")
        self.Text = props.get("Text", "")
        self.Value = props.get("Value", 0)
        self.Minimum = props.get("Minimum", 0)
        self.Maximum = props.get("Maximum", 100)
        self.Checked = props.get("Checked", False)
        self.CurrentIndex = props.get("CurrentIndex", 0)
        self.Visible = props.get("Visible", True)
        self.Hidden = props.get("Hidden", False)
        self.StyleSheet = props.get("StyleSheet", "")
        self.items_list: list[str] = []
        self.children = children or []

    def Clear(self) -> None:
        self.items_list.clear()

    def AddItem(self, text: str) -> None:
        self.items_list.append(text)

    def AddItems(self, items: list[str]) -> None:
        self.items_list.extend(items)


class FakeTimer:
    """Mock ui.Timer verifying Start/Stop debounce behavior."""

    def __init__(self, props: dict[str, Any]) -> None:
        self.ID = props["ID"]
        self.Interval = props["Interval"]
        self.SingleShot = props.get("SingleShot", False)
        self.active = False
        self.start_count = 0
        self.stop_count = 0

    def Start(self) -> None:
        self.active = True
        self.start_count += 1

    def Stop(self) -> None:
        self.active = False
        self.stop_count += 1


class FakeWindow:
    """Mock UIManager window returned by FakeDispatcher.AddWindow."""

    def __init__(self, root: FakeWidget) -> None:
        self.root = root
        self.On = _OnProxy()
        self.shown = False

    def GetItems(self) -> dict[str, FakeWidget]:
        found: dict[str, FakeWidget] = {}

        def _walk(node: Any) -> None:
            if isinstance(node, FakeWidget):
                if node.ID:
                    found[node.ID] = node
                for ch in node.children:
                    _walk(ch)

        _walk(self.root)
        return found

    def Show(self) -> None:
        self.shown = True

    def Hide(self) -> None:
        self.shown = False


class FakeUIManager:
    """Factory mimicking Fusion's UIManager widget constructors."""

    def _make(self, *args: Any) -> FakeWidget:
        props: dict[str, Any] = {}
        children: list[Any] = []
        for a in args:
            if isinstance(a, dict):
                props = a
            elif isinstance(a, list):
                children = a
        return FakeWidget(props, children)

    def VGroup(self, *args: Any) -> FakeWidget:
        return self._make(*args)

    def HGroup(self, *args: Any) -> FakeWidget:
        return self._make(*args)

    def Stack(self, *args: Any) -> FakeWidget:
        return self._make(*args)

    def Label(self, props: dict[str, Any] | None = None) -> FakeWidget:
        return FakeWidget(props)

    def Button(self, props: dict[str, Any] | None = None) -> FakeWidget:
        return FakeWidget(props)

    def CheckBox(self, props: dict[str, Any] | None = None) -> FakeWidget:
        return FakeWidget(props)

    def ComboBox(self, props: dict[str, Any] | None = None) -> FakeWidget:
        return FakeWidget(props)

    def Slider(self, props: dict[str, Any] | None = None) -> FakeWidget:
        return FakeWidget(props)

    def VGap(self, _weight: int = 1) -> FakeWidget:
        return FakeWidget()

    def Timer(self, props: dict[str, Any]) -> FakeTimer:
        return FakeTimer(props)


class FakeDispatcher:
    """Mock bmd.UIDispatcher."""

    def __init__(self) -> None:
        self.On = _OnProxy()
        self.loop_running = False

    def AddWindow(self, props: dict[str, Any], children: list[Any]) -> FakeWindow:
        root = FakeWidget(props, children)
        return FakeWindow(root)

    def RunLoop(self) -> None:
        self.loop_running = True

    def ExitLoop(self) -> None:
        self.loop_running = False


class FakeFusionApp:
    """Mock Fusion app providing RequestFile for picker & preset tests."""

    def __init__(self, file_responses: list[str] | None = None) -> None:
        self._responses = list(file_responses or [])

    def RequestFile(self, *_args: Any) -> str:
        return self._responses.pop(0) if self._responses else ""


def _build_test_panel(tmp_path: Path, fusion_responses: list[str] | None = None):
    graph = FakeGraph(
        [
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
        ]
    )
    item = FakeTimelineItem(graph=graph, support_fusion=True)
    tl = FakeTimeline(current_item=item)
    proj = FakeProject(timeline=tl)
    res = FakeResolve(project=proj)
    bridge = ResolveBridge(resolve_app=res, lut_root=tmp_path, auto_discover_resolve=False)
    ui = FakeUIManager()
    disp = FakeDispatcher()
    fusion = FakeFusionApp(fusion_responses)
    panel = PocketGradePanel(ui_manager=ui, dispatcher=disp, fusion_app=fusion, bridge=bridge)
    win = panel.build_window()
    return panel, win, bridge, graph, proj, tl


def test_two_screen_navigation_cst_and_collapsible_counts(tmp_path: Path) -> None:
    panel, win, _bridge, _graph, _proj, _tl = _build_test_panel(tmp_path)

    assert panel.items["MainStack"].CurrentIndex == 0
    win.On.BackToGradeBtn.fire("Clicked")
    assert panel.items["MainStack"].CurrentIndex == 1
    win.On.ToRefMatchBtn.fire("Clicked")
    assert panel.items["MainStack"].CurrentIndex == 0

    # Dynamic CST dropdown update (Sony -> S-Log3 / S-Gamut3.Cine)
    panel.items["MatchBrandCombo"].CurrentIndex = 1  # Sony
    win.On.MatchBrandCombo.fire("CurrentIndexChanged")
    assert panel.state.cst_brand == "Sony"
    assert "S-Log3 / S-Gamut3.Cine" in panel.items["GradeProfileCombo"].items_list

    # Collapsible LAB & Film Module counts
    win.On.LabToggleBtn.fire("Clicked")
    assert panel.items["LabBody"].Visible is True
    panel.items["HalationChk"].Checked = True
    win.On.HalationChk.fire("Clicked")
    assert "1 on" in panel.items["LabToggleBtn"].Text

    win.On.FilmModToggleBtn.fire("Clicked")
    assert panel.items["FilmModBody"].Visible is True
    panel.items["CompEnableChk"].Checked = True
    win.On.CompEnableChk.fire("Clicked")
    panel.items["BleachEnableChk"].Checked = True
    win.On.BleachEnableChk.fire("Clicked")
    assert "2 on" in panel.items["FilmModToggleBtn"].Text

    # Module selector switches sub-stack page
    panel.items["FilmModSelectCombo"].CurrentIndex = 3  # Vignette
    win.On.FilmModSelectCombo.fire("CurrentIndexChanged")
    assert panel.items["FilmModStack"].CurrentIndex == 3


def test_slider_debounce_and_dirty_node_isolation(tmp_path: Path) -> None:
    panel, win, _bridge, graph, proj, _tl = _build_test_panel(tmp_path)

    # Rapid slider drags coalesce into debounce timer without rebuilding LUTs prematurely
    panel.items["ExposureSlider"].Value = 50
    win.On.ExposureSlider.fire("ValueChanged")
    panel.items["ExposureSlider"].Value = 75
    win.On.ExposureSlider.fire("ValueChanged")

    assert panel.state.exposure == 0.75
    assert panel.items["ExposureSliderVal"].Text == "+0.75"
    assert panel.debounce_timer.start_count == 2
    assert graph.GetLUT(2) == ""  # Not yet flushed before 150ms timer fires

    # Timer fires -> only EXPOSURE node regenerated
    panel._on_dispatcher_timeout({"who": DEBOUNCE_TIMER_ID})
    assert "EXPOSURE_0001.cube" in graph.GetLUT(2)
    assert graph.GetLUT(3) == ""  # BALANCE untouched
    assert proj.refresh_lut_calls == 1

    # Shifter channel switching updates sub-sliders without dirtying SHIFTER
    panel.items["ShifterChannelCombo"].CurrentIndex = 4  # Blue
    win.On.ShifterChannelCombo.fire("CurrentIndexChanged")
    panel.items["ShifterBSlider"].Value = 40
    win.On.ShifterBSlider.fire("ValueChanged")
    panel._on_dispatcher_timeout({"who": DEBOUNCE_TIMER_ID})
    assert panel.state.shifter_vectors["Blue"].b == 0.40
    assert "SHIFTER_0001.cube" in graph.GetLUT(4)


def test_background_worker_analysis_queue_and_utilities(tmp_path: Path) -> None:
    ref_img = tmp_path / "ref.png"
    arr = np.full((64, 64, 3), [220, 140, 80], dtype=np.uint8)
    Image.fromarray(arr).save(ref_img)

    preset_file = tmp_path / "my_preset.json"
    panel, win, _bridge, graph, _proj, tl = _build_test_panel(
        tmp_path, fusion_responses=[str(ref_img), str(preset_file), str(preset_file)]
    )

    win.On.ChooseRefBtn.fire("Clicked")
    assert panel.items["RefFileLabel"].Text == "ref.png"

    win.On.CreateGradeBtn.fire("Clicked")
    # Poll until worker thread finishes
    deadline = time.monotonic() + 5.0
    finished = False
    while time.monotonic() < deadline:
        if panel.poll_analysis_queue():
            finished = True
            break
        time.sleep(0.02)
    assert finished is True
    assert panel.items["ProgressLabel"].Text == "Complete (100%)"
    assert "EXPOSURE_0001.cube" in graph.GetLUT(2)

    # Save preset, Reset, Load preset
    win.On.SavePresetBtn.fire("Clicked")
    assert preset_file.is_file()
    saved_temp = panel.state.temperature

    win.On.ResetBtn.fire("Clicked")
    assert panel.state.temperature == 0.0

    win.On.LoadPresetBtn.fire("Clicked")
    assert abs(panel.state.temperature - saved_temp) < 1e-4

    # Before / After, Still, Palette
    win.On.BeforeAfterBtn.fire("Clicked")
    assert graph.nodes[1].enabled is False
    win.On.BeforeAfterBtn.fire("Clicked")
    assert graph.nodes[1].enabled is True

    win.On.StillBtn.fire("Clicked")
    assert tl.stills_grabbed == 1

    win.On.PaletteBtn.fire("Clicked")
    assert panel.items["PaletteRow"].Visible is True
    assert panel.items["Swatch0"].Text.startswith("#")


def test_corrupted_preset_auto_run_and_custom_lut(tmp_path: Path) -> None:
    # Create a custom .cube in LUT root and verify LUT selector picks it up
    custom_dir = tmp_path / "Custom"
    custom_dir.mkdir(parents=True, exist_ok=True)
    custom_cube = custom_dir / "Kodak_Test.cube"
    from resolve_grade_tool.lut_engine import build_identity_lut, write_cube

    write_cube(build_identity_lut(33), custom_cube)

    ref_img = tmp_path / "auto_ref.jpg"
    arr = np.full((64, 64, 3), [90, 140, 210], dtype=np.uint8)
    Image.fromarray(arr).save(ref_img)

    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    panel, win, _bridge, graph, _proj, _tl = _build_test_panel(
        tmp_path, fusion_responses=[str(ref_img), str(bad_json)]
    )

    # Custom LUT selector contains the discovered LUT
    assert "Custom/Kodak_Test.cube" in panel.items["CustomLutCombo"].items_list
    idx = panel.items["CustomLutCombo"].items_list.index("Custom/Kodak_Test.cube")
    panel.items["CustomLutCombo"].CurrentIndex = idx
    win.On.CustomLutCombo.fire("CurrentIndexChanged")
    panel._on_dispatcher_timeout({"who": DEBOUNCE_TIMER_ID})
    assert panel.state.custom_lut == "Custom/Kodak_Test.cube"
    assert "FILM_LOOK_0001.cube" in graph.GetLUT(5)

    # Auto-run on image select triggers worker thread automatically
    panel.items["AutoRunChk"].Checked = True
    win.On.AutoRunChk.fire("Clicked")
    win.On.ChooseRefBtn.fire("Clicked")
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if panel.poll_analysis_queue():
            break
        time.sleep(0.02)
    assert panel.items["ProgressLabel"].Text == "Complete (100%)"

    # Corrupted preset JSON keeps UI alive with clear status error
    prev_lut = panel.state.custom_lut
    win.On.LoadPresetBtn.fire("Clicked")
    assert "failed loading preset" in panel.items["StatusLabel"].Text.lower()
    assert panel.state.custom_lut == prev_lut

