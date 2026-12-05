"""Tests for ResolveBridge against FakeResolve (no live Resolve required)."""

from __future__ import annotations

from pathlib import Path

from resolve_grade_tool.analyzer import extract_palette
from resolve_grade_tool.resolve_bridge import ResolveBridge
from resolve_grade_tool.state import GradeState
from resolve_grade_tool.tests.fake_resolve import (
    FakeGraph,
    FakeProject,
    FakeResolve,
    FakeTimeline,
    FakeTimelineItem,
)


def _make_full_fake(
    labels: list[str] | None = None,
    support_fusion: bool = True,
    product_name: str = "DaVinci Resolve Studio",
) -> tuple[FakeResolve, FakeProject, FakeTimeline, FakeTimelineItem, FakeGraph]:
    graph = FakeGraph(
        labels
        if labels is not None
        else [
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
    item = FakeTimelineItem(graph=graph, support_fusion=support_fusion)
    tl = FakeTimeline(current_item=item)
    proj = FakeProject(timeline=tl)
    res = FakeResolve(project=proj, product_name=product_name)
    return res, proj, tl, item, graph


def test_connect_disconnected_and_missing_clip_graceful(tmp_path: Path) -> None:
    bridge = ResolveBridge(resolve_app=None, auto_discover_resolve=False)
    res = bridge.connect()
    assert res.ok is False
    assert "not running" in res.message.lower() or "resolve" in res.message.lower()

    # Connected but no open timeline/clip (also covers read-only LUT root fallback)
    proj = FakeProject(timeline=FakeTimeline(current_item=None))
    bridge2 = ResolveBridge(
        resolve_app=FakeResolve(project=proj),
        lut_root=tmp_path,
        auto_discover_resolve=False,
    )
    res2 = bridge2.connect()
    assert res2.ok is True
    assert "awaiting clip" in res2.message.lower()
    apply_res = bridge2.apply_nodes(GradeState())
    assert apply_res.ok is False
    assert "no active video clip" in apply_res.message.lower()


def test_read_only_lut_root_falls_back_gracefully(monkeypatch, tmp_path: Path) -> None:
    fake_res, _p, _t, _i, _g = _make_full_fake()
    bad_root = tmp_path / "locked_lut_root"
    bridge = ResolveBridge(
        resolve_app=fake_res, lut_root=bad_root, auto_discover_resolve=False
    )
    orig_writable = bridge._is_dir_writable

    def mock_writable(path: Path) -> bool:
        if bad_root in path.parents or path == bad_root:
            return False
        return orig_writable(path)

    monkeypatch.setattr(bridge, "_is_dir_writable", mock_writable)
    res = bridge.connect()
    assert res.ok is True
    assert bridge.capabilities.lut_dir_writable is False
    assert bridge.capabilities.lut_dir is not None


def test_versioned_atomic_lut_writes_and_stale_cleanup(tmp_path: Path) -> None:
    fake_res, proj, _tl, _item, graph = _make_full_fake()
    bridge = ResolveBridge(resolve_app=fake_res, lut_root=tmp_path)
    conn = bridge.connect()
    assert conn.ok is True
    assert bridge.active_backend_name == "Fusion"

    state = GradeState(exposure=0.4)
    r1 = bridge.apply_nodes(state, dirty_nodes={"EXPOSURE"})
    assert r1.ok is True
    lut_1 = Path(graph.GetLUT(2))
    assert lut_1.name == "EXPOSURE_0001.cube"
    assert lut_1.is_file()
    assert proj.refresh_lut_calls >= 1

    # Second update writes _0002.cube and removes stale _0001.cube
    state.exposure = 0.8
    r2 = bridge.apply_nodes(state, dirty_nodes={"EXPOSURE"})
    assert r2.ok is True
    lut_2 = Path(graph.GetLUT(2))
    assert lut_2.name == "EXPOSURE_0002.cube"
    assert lut_2.is_file()
    assert not lut_1.exists()

    # Unchanged nodes were not touched
    assert graph.GetLUT(3) == ""


def test_missing_nodes_imports_drx_or_uses_positional_fallback(tmp_path: Path) -> None:
    # Case 1: DRX template available -> imported via ApplyGradeFromDRX
    drx_file = tmp_path / "base.drx"
    drx_file.write_text("DRX_TEMPLATE", encoding="utf-8")
    fake_res, _proj, _tl, _item, graph = _make_full_fake(labels=["Unlabeled1"])
    bridge = ResolveBridge(resolve_app=fake_res, lut_root=tmp_path, drx_template_path=drx_file)
    conn = bridge.connect()
    assert conn.ok is True
    assert str(drx_file) in graph.drx_loaded_paths
    assert bridge.node_map["EXPOSURE"] == 2
    assert bridge.positional_fallback is False

    # Case 2: 11 unlabeled nodes, no DRX -> positional fallback
    fake_res2, _p2, _t2, _i2, _g2 = _make_full_fake(labels=[""] * 11)
    bridge2 = ResolveBridge(resolve_app=fake_res2, lut_root=tmp_path)
    conn2 = bridge2.connect()
    assert conn2.ok is True
    assert bridge2.positional_fallback is True
    assert bridge2.node_map["CST_IN"] == 1
    assert bridge2.node_map["CST_OUT"] == 11


def test_fusion_backend_and_drx_backend_probing_and_quantization(tmp_path: Path) -> None:
    # FusionBackend drives scriptable tool inputs on active clip
    fake_res, _proj, _tl, item, _graph = _make_full_fake(support_fusion=True)
    bridge = ResolveBridge(resolve_app=fake_res, lut_root=tmp_path)
    bridge.connect()
    assert bridge.active_backend_name == "Fusion"

    state = GradeState()
    state.halation_lab.enabled = True
    state.halation_lab.style = "35mm Classic"
    state.halation_lab.intensity = 0.75
    state.bloom_lab.enabled = True
    state.bloom_lab.preset = "BLACKMIST"
    state.bloom_lab.intensity = 0.50
    state.vignette.enabled = True
    state.vignette.amount = -0.45
    state.format_gate.enabled = True
    state.format_gate.aspect_ratio = "2.39:1"

    res = bridge.apply_nodes(state, dirty_nodes={"HALATION", "BLOOM", "VIGNETTE", "FORMAT_GATE"})
    assert res.ok is True
    comp = item.GetFusionCompByIndex(1)
    assert comp is not None
    hal_tool = comp.FindTool("PG_Halation")
    assert hal_tool is not None
    assert hal_tool.attrs["TOOLB_PassThrough"] is False
    assert hal_tool.GetInput("Gain") > 0.5

    # Format gate sets top/bottom crop on 1920x1080 -> 2.39:1 (1920 / 2.39 = 803.35 -> crop ~138.3px)
    assert item.GetProperty("CropTop") > 130.0
    assert item.GetProperty("CropBottom") > 130.0

    # Fallback to DrxNodeBackend when Fusion comp API unavailable, with quantized tiers
    tier_labels = [
        "CST_IN",
        "EXPOSURE",
        "BALANCE",
        "SHIFTER",
        "FILM_LOOK",
        "SKIN",
        "HALATION_LOW",
        "HALATION_MED",
        "HALATION_HIGH",
        "BLOOM",
        "GRAIN",
        "VIGNETTE",
        "CST_OUT",
    ]
    fake_res_drx, _p, _t, _i, graph_drx = _make_full_fake(
        labels=tier_labels, support_fusion=False
    )
    bridge_drx = ResolveBridge(resolve_app=fake_res_drx, lut_root=tmp_path)
    bridge_drx.connect()
    assert bridge_drx.active_backend_name == "DRX-Node"

    state.halation_lab.intensity = 0.85  # -> HIGH tier
    bridge_drx.apply_nodes(state, dirty_nodes={"HALATION"})
    assert graph_drx.nodes[6].enabled is False  # LOW
    assert graph_drx.nodes[7].enabled is False  # MED
    assert graph_drx.nodes[8].enabled is True  # HIGH


def test_before_after_restore_still_and_palette(tmp_path: Path) -> None:
    fake_res, _proj, tl, item, graph = _make_full_fake()
    bridge = ResolveBridge(resolve_app=fake_res, lut_root=tmp_path)
    bridge.connect()

    state = GradeState(exposure=0.5, contrast=0.3)
    state.format_gate.enabled = True
    state.format_gate.aspect_ratio = "2.39:1"
    bridge.apply_nodes(state)
    assert graph.nodes[1].enabled is True
    assert item.GetProperty("CropTop") > 100.0

    # Before bypasses nodes & crops
    b_res = bridge.toggle_before_after(True, state)
    assert b_res.ok is True
    assert graph.nodes[1].enabled is False
    assert item.GetProperty("CropTop") == 0.0

    # After restores nodes & crops
    a_res = bridge.toggle_before_after(False, state)
    assert a_res.ok is True
    assert graph.nodes[1].enabled is True
    assert item.GetProperty("CropTop") > 100.0

    # GrabStill
    st_res = bridge.grab_still()
    assert st_res.ok is True
    assert tl.stills_grabbed == 1

    # Capture frame RGB -> extract_palette
    cap_res = bridge.capture_current_frame_rgb()
    assert cap_res.ok is True
    swatches = extract_palette(cap_res.data["rgb"], k=5)
    assert len(swatches) == 5

    # Restore original resets state & preserves node tree
    rst_res = bridge.restore_original(state)
    assert rst_res.ok is True
    assert state.exposure == 0.0
    assert graph.GetNumNodes() == 11


def test_legacy_graph_without_set_node_enabled_and_free_edition(tmp_path: Path) -> None:
    fake_res, _proj, _tl, _item, graph = _make_full_fake(
        product_name="DaVinci Resolve", support_fusion=False
    )

    class LegacyGraph(FakeGraph):
        def __getattribute__(self, name: str):
            if name == "SetNodeEnabled":
                raise AttributeError("SetNodeEnabled unavailable in legacy Resolve")
            return super().__getattribute__(name)

    legacy = LegacyGraph(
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
    fake_res.GetProjectManager().GetCurrentProject().GetCurrentTimeline().GetCurrentVideoItem()._graph = legacy
    bridge = ResolveBridge(resolve_app=fake_res, lut_root=tmp_path, auto_discover_resolve=False)
    conn = bridge.connect()
    assert conn.ok is True
    assert "free edition" in conn.message.lower()
    assert bridge.capabilities.has_set_node_enabled is False

    state = GradeState(exposure=0.6)
    bridge.apply_nodes(state, dirty_nodes={"EXPOSURE"})
    assert "EXPOSURE_0001.cube" in legacy.GetLUT(2)

    # Bypass falls back to writing BypassIdentity LUT when SetNodeEnabled is missing
    b_res = bridge.toggle_before_after(True, state)
    assert b_res.ok is True
    assert "EXPOSURE_0002.cube" in legacy.GetLUT(2)
    a_res = bridge.toggle_before_after(False, state)
    assert a_res.ok is True
    assert "EXPOSURE_0003.cube" in legacy.GetLUT(2)


def test_export_node_pack_and_apply_pending_bundle(tmp_path: Path) -> None:
    from resolve_grade_tool.resolve_bridge import (
        apply_pending_bundle_in_resolve,
        export_node_pack_and_manifest,
    )

    state = GradeState(
        cst_brand="Apple",
        cst_profile="Apple Log / Rec.2020",
        exposure=0.35,
        temperature=12.0,
    )
    manifest = export_node_pack_and_manifest(
        state,
        export_root=tmp_path / "LUT_PocketGrade",
        look_name="Cinematic_Test",
        manifest_dir=tmp_path / "data",
    )
    assert Path(manifest["combined_lut"]).is_file()
    assert len(manifest["node_luts"]) == 7
    for lut_file in manifest["node_luts"].values():
        assert Path(lut_file).is_file()

    # Apply onto FakeResolve with unlabeled 1-node clip + DRX template
    drx_file = tmp_path / "base_nodes.drx"
    drx_file.write_text("DRX", encoding="utf-8")
    fake_res, _p, _t, _i, graph = _make_full_fake(labels=["Node1"])
    res = apply_pending_bundle_in_resolve(
        fake_res,
        manifest_path=Path(manifest["manifest_path"]),
        drx_path=drx_file,
    )
    assert res.ok is True
    assert graph.GetNumNodes() == 11
    assert "02_EXPOSURE.cube" in graph.GetLUT(2)
    assert "03_BALANCE.cube" in graph.GetLUT(3)
    assert "07_CST_OUT.cube" in graph.GetLUT(11)

