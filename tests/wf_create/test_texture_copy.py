import bpy
import numpy
import pytest
from blend_builders import save_image
from engine_doubles import FakeSession

from wf_create import completion, state
from wf_create.canvas import cards
from wf_create.canvas.tree import ensure_canvas
from wf_create.core.texture_graph import MapKind
from wf_create.runtime.jobs import Outcome
from wf_create.services.retopology import place_parts, place_quads
from wf_create.services.texture import build_material, earlier_maps, painted, store_maps

pytestmark = pytest.mark.blender

STEPS = 16
EDGES = numpy.min, numpy.max


@pytest.fixture
def flow(registered, tmp_path, monkeypatch):
    # A painted high poly with a bump in the middle and the single quad made from it.
    bpy.ops.wm.read_homefile(use_empty=True)
    monkeypatch.setattr(state, "session", FakeSession())
    tree = ensure_canvas(bpy.data)
    mesh_card = card(tree, "Mesh")
    retopology = tree.nodes.new("WF_CreateNodeRetopology")
    tree.links.new(mesh_card.outputs[0], retopology.inputs[0])
    tree.links.new(retopology.outputs[0], card(tree, "Texture").inputs[0])
    high = bumpy_sheet()
    mesh_card.last_mesh = high
    white = save_image(tmp_path / "white.png", 8, 8, white_rows=range(8))
    black = save_image(tmp_path / "black.png", 8, 8)
    build_material(high, store_maps({MapKind.COLOR: white, MapKind.METAL: black}, high, ""))
    corners = numpy.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=float)
    faces = numpy.array([(0, 1, 2, 3)])
    low = place_quads(high, corners, faces, high.matrix_world.inverted(), bpy.context.scene)
    card(tree, "Texture").size = "1024"
    return card(tree, "Texture"), high, low


def card(tree: bpy.types.NodeTree, kind: str) -> bpy.types.Node:
    return next(node for node in tree.nodes if node.bl_idname == f"WF_CreateNode{kind}")


def bumpy_sheet() -> bpy.types.Object:
    side = numpy.linspace(0, 1, STEPS + 1)
    points = [(x, y, 0.02 * max(0, 1 - 4 * abs(x - 0.5))) for y in side for x in side]
    faces = [
        (a, a + 1, a + STEPS + 2, a + STEPS + 1)
        for row in range(STEPS)
        for a in range(row * (STEPS + 1), row * (STEPS + 1) + STEPS)
    ]
    mesh = bpy.data.meshes.new("Sheet")
    mesh.from_pydata(points, [], faces)
    mesh.uv_layers.new(name="UVMap")
    obj = bpy.data.objects.new("Sheet", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def generate(texture: bpy.types.Node) -> None:
    names = {"tree_name": texture.id_data.name, "node_name": texture.name}
    assert bpy.ops.wf_create.generate_texture(**names) == {"FINISHED"}


def finish_job() -> None:
    state.job.join(60)
    completion.poll()


def pixels(image: bpy.types.Image) -> numpy.ndarray:
    values = numpy.empty(image.size[0] * image.size[1] * 4, dtype=numpy.float32)
    image.pixels.foreach_get(values)
    return values.reshape(image.size[1], image.size[0], 4)[..., :3]


def test_a_painted_high_poly_is_copied_without_the_engine(flow):
    texture, high, low = flow
    high.location = (5.0, 0.0, 0.0)
    assert cards.only_copies(texture)

    generate(texture)
    folder = state.export_folder(texture.run_token)
    assert folder.is_dir()
    finish_job()

    assert not folder.exists()
    assert state.job.snapshot().outcome is Outcome.DONE, state.job.snapshot().error
    assert (texture.run_token, texture.error) == ("", "")
    assert painted(low)
    assert not cards.only_copies(texture)
    assert len(low.data.uv_layers) == 1
    maps = earlier_maps(low, frozenset())
    assert set(maps) == {MapKind.COLOR, MapKind.METAL, MapKind.NORMAL}
    middle = slice(500, 524)
    assert pixels(maps[MapKind.COLOR])[middle, middle] == pytest.approx(1.0, abs=0.01)
    assert pixels(maps[MapKind.METAL])[middle, middle] == pytest.approx(0.0, abs=0.01)
    # Flat at the borders, turned to each side of the bump.
    bend = pixels(maps[MapKind.NORMAL])
    turned = numpy.abs(bend[..., :2] - 0.5).max(axis=2)
    assert turned.max() > 0.03
    assert numpy.median(turned) < 0.03


def place_halves(high: bpy.types.Object) -> list[bpy.types.Object]:
    # As when the user cut the sheet in two.
    points = numpy.array([(x, y, 0) for x in (0, 0.5, 1) for y in (0, 1)], dtype=float)
    faces = numpy.array([(0, 2, 3, 1), (2, 4, 5, 3)])
    given = high.matrix_world.inverted(), bpy.context.scene
    return place_parts(high, points, faces, *given, part=numpy.array([0, 1]))


def places_of(low: bpy.types.Object) -> numpy.ndarray:
    places = numpy.empty(len(low.data.loops) * 2, dtype=numpy.float32)
    low.data.uv_layers.active.uv.foreach_get("vector", places)
    return places.reshape(-1, 2)


def test_the_parts_of_a_low_poly_share_one_set_of_maps(flow):
    texture, high, _low = flow
    parts = place_halves(high)
    meshes = len(bpy.data.meshes)

    generate(texture)
    finish_job()

    assert state.job.snapshot().outcome is Outcome.DONE, state.job.snapshot().error
    assert texture.error == ""
    first, second = ([*low.data.materials] for low in parts)
    assert len(first) == 1
    assert first == second
    assert not cards.only_copies(texture)
    assert len(bpy.data.meshes) == meshes
    # Each of them has a place of its own on the maps.
    lows, highs = (numpy.array([edge(places_of(low), axis=0) for low in parts]) for edge in EDGES)
    assert ((highs - lows) > 0.1).all()
    assert (lows[0] >= highs[1]).any() or (lows[1] >= highs[0]).any()


def test_the_high_poly_and_the_scene_keep_what_they_had(flow):
    texture, high, _low = flow
    before = {obj.name for obj in bpy.data.objects}, list(high.data.materials)

    generate(texture)
    finish_job()

    assert ({obj.name for obj in bpy.data.objects}, list(high.data.materials)) == before
    assert set(earlier_maps(high, frozenset())) == {MapKind.COLOR, MapKind.METAL}


def test_a_low_poly_made_again_during_the_copy_is_left_alone(flow):
    texture, high, _low = flow

    generate(texture)
    points = numpy.array([(0, 0, 0), (1, 0, 0), (1, 1, 0)], dtype=float)
    faces, to_local = numpy.array([(0, 1, 2)]), high.matrix_world.inverted()
    again = place_quads(high, points, faces, to_local, bpy.context.scene)
    finish_job()

    assert "gone" in texture.error
    assert not painted(again)


def test_a_cancelled_copy_says_nothing_and_leaves_the_low_poly_unpainted(flow):
    texture, _high, low = flow

    generate(texture)
    bpy.ops.wf_create.cancel_generation(node_name=texture.name)
    finish_job()

    assert state.job.snapshot().outcome is Outcome.CANCELLED
    assert (texture.run_token, texture.error) == ("", "")
    assert not painted(low)
