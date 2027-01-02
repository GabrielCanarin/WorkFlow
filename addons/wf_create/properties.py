# Machine detection lives on the WindowManager so it is never saved into the .blend file. The
# retopology settings live on the mesh they are for, so each piece keeps its own; a card writes its
# choices there when it runs.
import math

import bpy
from bpy.props import (
    BoolProperty,
    BoolVectorProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    IntVectorProperty,
    PointerProperty,
    StringProperty,
)

from . import redraw
from .core.heat import Brush
from .core.install_plan import EngineStatus
from .core.mirror import BELOW_AT_FIRST
from .core.pen import FlowTool
from .core.profiles import Profile
from .core.requirements import Finding, Level


def _redraw(_settings: bpy.types.PropertyGroup, _context: bpy.types.Context) -> None:
    redraw.redraw_views()


class WF_CREATE_PG_finding(bpy.types.PropertyGroup):
    item: StringProperty(name="Item")
    found: StringProperty(name="Found")
    minimum: StringProperty(name="Minimum")
    recommended: StringProperty(name="Recommended")
    level: StringProperty(name="Level", default=Level.OK.value)


class WF_CREATE_PG_settings(bpy.types.PropertyGroup):
    profile: EnumProperty(
        name="Profile",
        description="Model profile chosen for this machine",
        items=tuple((profile.value, profile.value.capitalize(), "") for profile in Profile),
        default=Profile.LIGHT.value,
    )
    download_gb: FloatProperty(
        name="Download Size",
        description="About how much the install downloads for this profile, in GB",
        default=0.0,
        min=0.0,
        unit="NONE",
    )
    engine_status: StringProperty(
        name="Engine Status",
        description="Install state of the engine, refreshed outside the panel redraw",
        default=EngineStatus.NOT_INSTALLED.value,
    )
    update_available: BoolProperty(
        name="Update Available",
        description="Whether the shipped engine pins differ from the installed ones",
        default=False,
    )
    findings: CollectionProperty(type=WF_CREATE_PG_finding)
    accept_below_minimum: BoolProperty(
        name="I understand it may not work",
        description="Install even though this machine is below the minimum requirements",
        default=False,
    )
    detected: BoolProperty(
        name="Detected",
        description="Whether the GPU was checked in this session",
        default=False,
    )
    show_mirror: BoolProperty(
        name="Show Mirror",
        description="Show where the model is mirrored and, beside the settings, tint the part that "
        "is kept",
        default=True,
        update=_redraw,
    )
    retopology_tab: EnumProperty(
        name="Settings",
        description="The settings on screen",
        items=(
            (
                "SETTINGS",
                "Settings",
                "Fine-tune the new mesh before it is made",
            ),
            (
                "HEAT",
                "Heat Map",
                "Small quads where the model is red, large ones where it is blue",
            ),
            (
                "FLOW",
                "Flow",
                "Draw lines over the model to guide the way the edges run",
            ),
        ),
        update=_redraw,
    )
    show_lines: BoolProperty(
        name="Show Lines",
        description="Show the lines drawn over the model and its cuts",
        default=True,
        update=_redraw,
    )
    flow_tool: EnumProperty(
        name="Tool",
        description="The tool in hand to draw over the model",
        items=[(tool.name, tool.value, "") for tool in FlowTool],
        default=FlowTool.DRAW.name,
        update=_redraw,
    )
    pen_mirror: BoolProperty(
        name="Mirror Lines",
        description="Repeat each new line across the axes of the mirror, and erase both sides of "
        "one. Off, each side is on its own, and with the mirror on only the lines on the side that "
        "is kept guide the edges",
        default=True,
        update=_redraw,
    )
    knife_mirror: BoolProperty(
        name="Mirror Cuts",
        description="Repeat each new cut across the axes of the mirror, and erase both sides of "
        "one. Off, each side is on its own",
        default=True,
        update=_redraw,
    )
    show_heat: BoolProperty(
        name="Show Heat Map",
        description="Paint the model: red where the quads are small, blue where they are large",
        default=True,
        update=_redraw,
    )
    heat_brush: EnumProperty(
        name="Brush",
        description="The brush in hand to paint over the heat map",
        items=[(brush.name, brush.value, "") for brush in Brush],
        update=_redraw,
    )
    brush_mirror: BoolProperty(
        name="Mirror Paint",
        description="Repeat each new stroke across the axes of the mirror. Off, each side is on "
        "its own, and with the mirror on only the one that is kept sizes the quads",
        default=True,
        update=_redraw,
    )
    brush_size: IntProperty(
        name="Size",
        description="How far the brush reaches",
        default=50,
        min=1,
        max=1000,
        soft_min=5,
        soft_max=300,
        subtype="PIXEL",
        update=_redraw,
    )
    brush_strength: FloatProperty(
        name="Strength",
        description="How much the brush changes each time it passes",
        default=50,
        min=0,
        max=100,
        precision=0,
        subtype="PERCENTAGE",
    )


class WF_CREATE_PG_place(bpy.types.PropertyGroup):
    place: FloatVectorProperty(name="Place", size=3, subtype="TRANSLATION")


class WF_CREATE_PG_line(bpy.types.PropertyGroup):
    places: CollectionProperty(type=WF_CREATE_PG_place)
    closed: BoolProperty(name="Closed", description="Whether its last place is its first one")
    cut: BoolProperty(
        name="Cut",
        description="Whether the mesh is divided there, and not a line for the edges to follow",
    )
    around: BoolProperty(
        name="Around",
        description="Whether it was drawn around a place, which stays whole: the cuts made before "
        "stop there",
    )
    behind: BoolProperty(
        name="Behind",
        description="Whether it goes through another wall of the same thing as the cut before it, "
        "like the inside of a cup",
    )
    mirror: BoolVectorProperty(
        name="Mirror",
        description="The axes across which it is repeated: the ones that were on when it was drawn",
        size=3,
        subtype="XYZ",
    )
    mirror_at: FloatVectorProperty(
        name="Middle",
        description="Where the mesh was divided on each of those axes",
        size=3,
        subtype="TRANSLATION",
    )


def _share(name: str, description: str, default: float) -> object:
    return FloatProperty(
        name=name,
        description=description,
        default=default,
        min=0,
        max=100,
        precision=0,
        subtype="PERCENTAGE",
        update=_redraw,
    )


class WF_CREATE_PG_part(bpy.types.PropertyGroup):
    mesh: PointerProperty(
        type=bpy.types.Object, name="Mesh", description="One of the meshes this one was cut into"
    )


class _Choices:
    # What the Retopology card and the panel both let the user choose.
    auto_quads: BoolProperty(
        name="Auto",
        description="Use as many quads as the shape needs: few on a plain model, more on one full "
        "of parts",
        default=True,
    )
    quads: IntProperty(
        name="Quads",
        description="About how many quads the new mesh has. It has more when the shape needs them",
        default=2_500,
        min=100,
        max=50_000,
        soft_min=500,
        step=100,
    )
    detail: _share(
        "Detail",
        "How much smaller the quads are where the model is red than where it is blue. "
        "At 0% they are all alike, at 100% less than half the side",
        75,
    )
    smooth: _share(
        "Smooth",
        "Take the bumps out of the new mesh. Raise it for a dented surface, at the cost of the "
        "small details",
        0,
    )
    hard_edges: BoolProperty(
        name="Hard Edges",
        description="The corners of the new mesh stay crisp, both in the shading (Mark Sharp) and "
        "under a Subdivision modifier (Edge Crease)",
        default=False,
    )


class WF_CREATE_PG_low_poly(_Choices, bpy.types.PropertyGroup):
    auto_mirror: BoolProperty(
        name="Auto Mirror",
        description="Make only one side of a mesh that mirrors itself and reflect it to the other",
        default=True,
    )


class WF_CREATE_PG_retopology(_Choices, bpy.types.PropertyGroup):
    relief: _share(
        "Relief",
        "How high a detail stands before it gets small quads. Raise it to leave "
        "scratches and grain to the normal map",
        50,
    )
    hard_angle: FloatProperty(
        name="Angle",
        description="How much an edge turns to be a hard one",
        default=math.radians(40),
        min=math.radians(1),
        max=math.radians(179),
        subtype="ANGLE",
    )
    paint_mark: IntProperty(
        name="Paint Mark",
        description="Another number for each stroke over the heat map, 0 with nothing painted",
        min=0,
    )
    lines: CollectionProperty(
        type=WF_CREATE_PG_line,
        name="Lines",
        description="Drawn over the mesh for the edges of the quads to follow",
    )
    anchors: IntVectorProperty(
        name="Anchors",
        description="A few vertices of the mesh that tell when a new origin or an applied "
        "transform moved it all, so that the lines go along",
        size=8,
    )
    anchors_at: FloatVectorProperty(
        name="Anchors At",
        description="Where the anchors were when the lines were drawn",
        size=24,
    )
    mirror: BoolVectorProperty(
        name="Mirror",
        description="Make only one side and reflect it to the other, so both are identical",
        size=3,
        subtype="XYZ",
        update=_redraw,
    )
    mirror_below: BoolVectorProperty(
        name="Keep",
        description="Whether the side that is kept is the negative one",
        default=BELOW_AT_FIRST,
        size=3,
        subtype="XYZ",
        update=_redraw,
    )
    mirror_at: FloatVectorProperty(
        name="Middle",
        description="Where the mesh is divided on each axis, found by comparing its sides",
        size=3,
        subtype="TRANSLATION",
    )
    alike: FloatVectorProperty(
        name="Alike",
        description="How much of the mesh matches its own reflection on each axis",
        size=3,
        min=0,
        max=1,
    )
    measured_faces: IntProperty(
        name="Measured Faces",
        description="The faces the mesh had when its sides were compared, 0 before that",
        min=0,
    )
    measured_places: FloatVectorProperty(
        name="Measured Places",
        description="Where a few of its vertices were then: a new origin or an applied transform "
        "moves them all",
        size=9,
    )
    source: PointerProperty(
        type=bpy.types.Object,
        name="Source",
        description="The mesh this one was generated from",
    )
    result: PointerProperty(
        type=bpy.types.Object,
        name="Result",
        description="The last mesh generated from this one, replaced by the next",
    )
    parts: CollectionProperty(
        type=WF_CREATE_PG_part,
        name="Parts",
        description="All the meshes generated last, when this one was cut",
    )


def retopology_source(obj: bpy.types.Object) -> bpy.types.Object:
    # A generated mesh stands for the one it came from, while that one is still in the file.
    source = obj.wf_create_retopology.source
    return source if source is not None and source.users_scene else obj


def store_findings(settings: bpy.types.PropertyGroup, findings: list[Finding]) -> None:
    settings.findings.clear()
    for finding in findings:
        entry = settings.findings.add()
        entry.item = finding.item
        entry.found = finding.found
        entry.minimum = finding.minimum
        entry.recommended = finding.recommended
        entry.level = finding.level.value


def stored_findings(settings: bpy.types.PropertyGroup) -> list[Finding]:
    return [
        Finding(entry.item, entry.found, entry.minimum, entry.recommended, Level(entry.level))
        for entry in settings.findings
    ]


classes = (
    WF_CREATE_PG_finding,
    WF_CREATE_PG_settings,
    WF_CREATE_PG_place,
    WF_CREATE_PG_line,
    WF_CREATE_PG_part,
    WF_CREATE_PG_low_poly,
    WF_CREATE_PG_retopology,
)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)


def register() -> None:
    _register_classes()
    bpy.types.WindowManager.wf_create = PointerProperty(type=WF_CREATE_PG_settings)
    bpy.types.Object.wf_create_retopology = PointerProperty(type=WF_CREATE_PG_retopology)


def unregister() -> None:
    del bpy.types.Object.wf_create_retopology
    del bpy.types.WindowManager.wf_create
    _unregister_classes()
