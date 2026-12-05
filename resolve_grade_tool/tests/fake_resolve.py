"""Stateful FakeResolve mock implementing DaVinci Resolve Scripting API signatures."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class FakeFusionTool:
    """Mock Fusion node supporting SetInput/GetInput/ConnectInput/SetAttrs."""

    def __init__(self, name: str, tool_type: str) -> None:
        self.Name = name
        self.ID = tool_type
        self.inputs: dict[str, Any] = {}
        self.connections: dict[str, Any] = {}
        self.attrs: dict[str, Any] = {"TOOLB_PassThrough": False, "TOOLS_Name": name}

    def SetInput(self, key: str, value: Any) -> None:
        self.inputs[key] = value

    def GetInput(self, key: str) -> Any:
        return self.inputs.get(key)

    def ConnectInput(self, input_name: str, source_tool: Any) -> bool:
        self.connections[input_name] = source_tool
        return True

    def SetAttrs(self, attrs: dict[str, Any]) -> None:
        self.attrs.update(attrs)
        if "TOOLS_Name" in attrs:
            self.Name = str(attrs["TOOLS_Name"])


class FakeFusionComp:
    """Mock Fusion composition attached to a TimelineItem."""

    def __init__(self) -> None:
        self.locked = False
        self.tools: list[FakeFusionTool] = [
            FakeFusionTool("MediaIn1", "MediaIn"),
            FakeFusionTool("MediaOut1", "MediaOut"),
        ]

    def Lock(self) -> None:
        self.locked = True

    def Unlock(self) -> None:
        self.locked = False

    def FindTool(self, name: str) -> FakeFusionTool | None:
        for tool in self.tools:
            if tool.Name == name:
                return tool
        return None

    def GetToolList(self) -> dict[int, FakeFusionTool]:
        return {idx + 1: t for idx, t in enumerate(self.tools)}

    def AddTool(self, tool_type: str, x: float = 0.0, y: float = 0.0) -> FakeFusionTool:
        name = f"{tool_type}{len(self.tools) + 1}"
        tool = FakeFusionTool(name, tool_type)
        self.tools.append(tool)
        return tool


@dataclass
class FakeNode:
    """Single Color page node inside FakeGraph."""

    index: int
    label: str = ""
    lut_path: str = ""
    enabled: bool = True
    tools: list[str] = field(default_factory=list)


class FakeGraph:
    """Mock Resolve Color Graph object matching README.txt signatures."""

    def __init__(self, labels: list[str] | None = None, allow_drx: bool = True) -> None:
        self.nodes: list[FakeNode] = []
        self.allow_drx = allow_drx
        self.drx_loaded_paths: list[str] = []
        if labels:
            for idx, lbl in enumerate(labels, start=1):
                self.nodes.append(FakeNode(index=idx, label=lbl))

    def GetNumNodes(self) -> int:
        return len(self.nodes)

    def GetNodeLabel(self, node_index: int) -> str:
        if 1 <= node_index <= len(self.nodes):
            return self.nodes[node_index - 1].label
        return ""

    def SetLUT(self, node_index: int, lut_path: str) -> bool:
        if 1 <= node_index <= len(self.nodes):
            self.nodes[node_index - 1].lut_path = lut_path
            return True
        return False

    def GetLUT(self, node_index: int) -> str:
        if 1 <= node_index <= len(self.nodes):
            return self.nodes[node_index - 1].lut_path
        return ""

    def SetNodeEnabled(self, node_index: int, is_enabled: bool) -> bool:
        if 1 <= node_index <= len(self.nodes):
            self.nodes[node_index - 1].enabled = bool(is_enabled)
            return True
        return False

    def GetToolsInNode(self, node_index: int) -> list[str]:
        if 1 <= node_index <= len(self.nodes):
            return list(self.nodes[node_index - 1].tools)
        return []

    def ApplyGradeFromDRX(self, path: str, grade_mode: int = 0) -> bool:
        if not self.allow_drx:
            return False
        self.drx_loaded_paths.append(path)
        self.nodes = [
            FakeNode(index=i + 1, label=lbl)
            for i, lbl in enumerate(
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
        ]
        return True

    def ResetAllGrades(self) -> bool:
        self.nodes = [FakeNode(index=1, label="")]
        return True


class FakeTimelineItem:
    """Mock Resolve TimelineItem."""

    def __init__(
        self,
        name: str = "Clip_001.mov",
        graph: FakeGraph | None = None,
        support_fusion: bool = True,
    ) -> None:
        self._name = name
        self._graph = graph or FakeGraph(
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
        self.properties: dict[str, Any] = {
            "CropLeft": 0.0,
            "CropRight": 0.0,
            "CropTop": 0.0,
            "CropBottom": 0.0,
        }
        self._fusion_comps: list[FakeFusionComp] = []
        self.cdl_calls: list[dict[str, str]] = []
        if not support_fusion:
            # Remove Fusion comp methods dynamically on this instance if testing DRX fallback
            self._no_fusion = True
        else:
            self._no_fusion = False

    def __getattribute__(self, name: str) -> Any:
        if name in ("GetFusionCompCount", "AddFusionComp", "GetFusionCompByIndex"):
            if object.__getattribute__(self, "_no_fusion"):
                raise AttributeError(name)
        return object.__getattribute__(self, name)

    def GetName(self) -> str:
        return self._name

    def GetNodeGraph(self, layer_idx: int = 1) -> FakeGraph:
        return self._graph

    def SetProperty(self, key: str, value: Any) -> bool:
        self.properties[key] = value
        return True

    def GetProperty(self, key: str | None = None) -> Any:
        if key is None:
            return dict(self.properties)
        return self.properties.get(key)

    def SetCDL(self, cdl_map: dict[str, str]) -> bool:
        self.cdl_calls.append(cdl_map)
        return True

    def GetFusionCompCount(self) -> int:
        return len(self._fusion_comps)

    def AddFusionComp(self) -> FakeFusionComp:
        comp = FakeFusionComp()
        self._fusion_comps.append(comp)
        return comp

    def GetFusionCompByIndex(self, idx: int) -> FakeFusionComp | None:
        if 1 <= idx <= len(self._fusion_comps):
            return self._fusion_comps[idx - 1]
        return None


class FakeTimeline:
    """Mock Resolve Timeline."""

    def __init__(self, current_item: FakeTimelineItem | None = None) -> None:
        self.current_item = current_item
        self.stills_grabbed: int = 0
        # Synthetic 16x16 RGB8 thumbnail
        arr = np.zeros((16, 16, 3), dtype=np.uint8)
        arr[:8, :8] = (200, 60, 40)
        arr[:8, 8:] = (40, 180, 70)
        arr[8:, :8] = (40, 80, 210)
        arr[8:, 8:] = (230, 190, 60)
        self._thumb_arr = arr

    def GetName(self) -> str:
        return "Timeline 1"

    def GetCurrentVideoItem(self) -> FakeTimelineItem | None:
        return self.current_item

    def GrabStill(self) -> dict[str, str]:
        self.stills_grabbed += 1
        return {"id": f"still_{self.stills_grabbed}"}

    def GetCurrentClipThumbnailImage(self) -> dict[str, Any]:
        return {
            "width": 16,
            "height": 16,
            "format": "RGB8",
            "data": base64.b64encode(self._thumb_arr.tobytes()).decode("ascii"),
        }


class FakeProject:
    """Mock Resolve Project."""

    def __init__(self, timeline: FakeTimeline | None = None) -> None:
        self.timeline = timeline
        self.refresh_lut_calls = 0
        self.settings = {
            "timelineResolutionWidth": "1920",
            "timelineResolutionHeight": "1080",
        }

    def GetName(self) -> str:
        return "Test Project"

    def GetCurrentTimeline(self) -> FakeTimeline | None:
        return self.timeline

    def RefreshLUTList(self) -> bool:
        self.refresh_lut_calls += 1
        return True

    def GetSetting(self, key: str) -> str:
        return self.settings.get(key, "")

    def ExportCurrentFrameAsStill(self, file_path: str) -> bool:
        return False


class FakeProjectManager:
    """Mock Resolve ProjectManager."""

    def __init__(self, project: FakeProject | None = None) -> None:
        self.project = project

    def GetCurrentProject(self) -> FakeProject | None:
        return self.project


class FakeResolve:
    """Top-level mock Resolve object."""

    def __init__(
        self,
        project: FakeProject | None = None,
        product_name: str = "DaVinci Resolve Studio",
        version_string: str = "20.2.2.0010",
    ) -> None:
        self._pm = FakeProjectManager(project)
        self._product_name = product_name
        self._version_string = version_string
        self._current_page = "color"

    def GetProjectManager(self) -> FakeProjectManager:
        return self._pm

    def GetProductName(self) -> str:
        return self._product_name

    def GetVersionString(self) -> str:
        return self._version_string

    def GetVersion(self) -> list[Any]:
        return [20, 2, 2, 10, ""]

    def GetCurrentPage(self) -> str:
        return self._current_page

    def OpenPage(self, page: str) -> bool:
        self._current_page = page
        return True

    def Fusion(self) -> Any:
        return None
