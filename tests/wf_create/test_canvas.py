from pathlib import Path

import bpy
import bpy.utils.previews
import pytest
from bpy.utils.previews import ImagePreviewCollection

import wf_create
from wf_create.canvas import cards
from wf_create.canvas.tree import CANVAS_NAME, ensure_canvas
from wf_create.runtime.jobs import JobState

pytestmark = pytest.mark.blender


@pytest.fixture
def canvas_file(registered):
    bpy.ops.wm.read_homefile(use_empty=True)
    return bpy.data


@pytest.fixture
def make_image(tmp_path):
    def make(name: str, width: int, height: int) -> Path:
        image = bpy.data.images.new(name, width, height)
        path = tmp_path / f"{name}.png"
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
        bpy.data.images.remove(image)
        return path

    return make


def cards_of(tree: bpy.types.NodeTree) -> tuple[bpy.types.Node, bpy.types.Node]:
    image = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeImage")
    mesh = next(node for node in tree.nodes if node.bl_idname == "WF_CreateNodeMesh")
    return image, mesh


def test_ensure_canvas_creates_image_wired_to_mesh(canvas_file):
    tree = ensure_canvas(canvas_file)

    assert tree.bl_idname == "WF_CreateTree"
    assert tree.name == CANVAS_NAME
    image, mesh = cards_of(tree)
    assert len(tree.nodes) == 2
    assert len(tree.links) == 1
    assert tree.links[0].from_node == image
    assert tree.links[0].to_node == mesh
    assert image.remove_background
    assert mesh.target_height == pytest.approx(1.0)
    assert mesh.final_faces == 30_000


def test_image_card_is_a_file_without_reference_or_height(canvas_file):
    image, mesh = cards_of(ensure_canvas(canvas_file))

    image_names = {item.identifier for item in image.bl_rna.properties if item.is_runtime}
    [mesh_height] = [item for item in mesh.bl_rna.properties if item.identifier == "target_height"]

    assert {"image_path", "remove_background"} <= image_names
    assert not image_names & {"source", "reference", "height"}
    assert mesh_height.hard_min > 0


def test_ensure_canvas_keeps_an_existing_tree(canvas_file):
    tree = ensure_canvas(canvas_file)
    image, _ = cards_of(tree)
    image.remove_background = False
    tree.nodes.remove(tree.links[0].to_node)

    again = ensure_canvas(canvas_file)

    assert again == tree
    assert (
        len([group for group in canvas_file.node_groups if group.bl_idname == "WF_CreateTree"]) == 1
    )
    assert len(again.nodes) == 1
    assert not again.nodes[0].remove_background


def test_canvas_survives_save_and_reload(canvas_file, tmp_path, make_image):
    path = make_image("shark", 64, 128)
    tree = ensure_canvas(canvas_file)
    image, mesh = cards_of(tree)
    image.image_path = str(path)
    image.remove_background = False
    mesh.target_height = 2.5
    mesh.final_faces = 12_000
    blend = tmp_path / "canvas.blend"

    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False)
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(blend))

    assert bpy.types.NodeTree.bl_rna_get_subclass_py("WF_CreateTree") is not None
    assert bpy.types.Node.bl_rna_get_subclass_py("WF_CreateNodeMesh") is not None
    tree = bpy.data.node_groups[CANVAS_NAME]
    image, mesh = cards_of(tree)
    assert len(tree.links) == 1
    assert Path(image.image_path) == path
    assert not image.remove_background
    assert mesh.target_height == pytest.approx(2.5)
    assert mesh.final_faces == 12_000


def test_image_source_reads_the_loaded_file(canvas_file, make_image):
    path = make_image("car", 64, 64)
    image, _ = cards_of(ensure_canvas(canvas_file))
    image.image_path = str(path)

    assert cards.image_source(image) == path


def test_a_card_saved_with_the_old_reference_and_height_still_opens(
    canvas_file, tmp_path, make_image
):
    path = make_image("shark", 64, 64)
    image, mesh = cards_of(ensure_canvas(canvas_file))
    image.image_path = str(path)
    image["source"] = 0
    image["reference"] = bpy.data.objects.new("REF_shark", None)
    image["height"] = 2.5
    blend = tmp_path / "old.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False)
    bpy.ops.wm.read_homefile(use_empty=True)

    bpy.ops.wm.open_mainfile(filepath=str(blend))

    image, mesh = cards_of(bpy.data.node_groups[CANVAS_NAME])
    assert cards.image_source(image) == path
    assert mesh.target_height == pytest.approx(1.0)


def test_image_source_rejects_a_card_without_an_image(canvas_file):
    image, _ = cards_of(ensure_canvas(canvas_file))

    with pytest.raises(ValueError, match="Load an image file"):
        cards.image_source(image)


def test_load_image_sets_the_file_on_the_card(canvas_file, make_image):
    path = make_image("lantern", 64, 64)
    tree = ensure_canvas(canvas_file)
    image, _ = cards_of(tree)

    result = bpy.ops.wf_create.load_image(
        filepath=str(path), tree_name=tree.name, node_name=image.name
    )

    assert result == {"FINISHED"}
    assert Path(image.image_path) == path


def test_load_image_rejects_an_unsupported_file(canvas_file, tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("x", encoding="utf-8")
    tree = ensure_canvas(canvas_file)
    image, _ = cards_of(tree)

    with pytest.raises(RuntimeError, match="Unsupported image type"):
        bpy.ops.wf_create.load_image(filepath=str(text), tree_name=tree.name, node_name=image.name)

    assert image.image_path == ""


def test_preview_collection_is_freed_on_unregister(registered, make_image, monkeypatch):
    path = str(make_image("witch", 32, 32))
    freed: list[list[str]] = []
    remove = bpy.utils.previews.remove

    def spy(collection: ImagePreviewCollection) -> None:
        freed.append(list(collection))
        remove(collection)

    monkeypatch.setattr(bpy.utils.previews, "remove", spy)
    cards.thumbnail(path)

    wf_create.unregister()
    try:
        after = cards.thumbnail(path)
    finally:
        wf_create.register()

    assert freed == [[path]]
    assert after == 0


class LayoutDouble:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.enabled = True
        self.scale_y = 1.0

    def row(self, align: bool = False) -> "LayoutDouble":
        return self

    def column(self, align: bool = False) -> "LayoutDouble":
        return self

    def prop(self, data: object, name: str, **options: object) -> None:
        self.calls.append(("prop", name))

    def operator(self, idname: str, **options: object) -> None:
        self.calls.append(("operator", idname))

    def label(self, text: str = "", icon: str = "NONE") -> None:
        self.calls.append(("label", text))

    def progress(self, **options: object) -> None:
        self.calls.append(("progress", options.get("text")))

    def template_icon(self, icon_value: int, scale: float = 1.0) -> None:
        self.calls.append(("icon", icon_value))


def test_mesh_card_draws_generate_without_an_engine_job(canvas_file, monkeypatch):
    _, mesh = cards_of(ensure_canvas(canvas_file))
    mesh.error = "Out of video memory. Close other GPU apps and try again."
    monkeypatch.setattr(cards.state, "job", None)
    layout = LayoutDouble()

    mesh.draw_buttons(bpy.context, layout)

    assert ("operator", "wf_create.generate") in layout.calls
    assert ("label", mesh.error) in layout.calls


def test_mesh_card_draws_the_height_under_the_final_faces(canvas_file, monkeypatch):
    _, mesh = cards_of(ensure_canvas(canvas_file))
    monkeypatch.setattr(cards.state, "job", None)
    layout = LayoutDouble()

    mesh.draw_buttons(bpy.context, layout)

    props = [name for kind, name in layout.calls if kind == "prop"]
    assert props[:2] == ["final_faces", "target_height"]


class RunningJob:
    def __init__(self, tag: str | None) -> None:
        self.tag = tag

    def snapshot(self) -> JobState:
        return JobState(running=True, progress=0.4, message="Shaping", tag=self.tag)


@pytest.fixture
def running_job(canvas_file):
    # Restored before the stage unregisters, which aborts the real job.
    real = cards.state.job

    def run(tag: str | None) -> None:
        cards.state.job = RunningJob(tag)

    yield run
    cards.state.job = real


def test_mesh_card_draws_progress_and_cancel_for_its_own_generation(canvas_file, running_job):
    _, mesh = cards_of(ensure_canvas(canvas_file))
    mesh.run_token = "a" * 32
    running_job("a" * 32)
    layout = LayoutDouble()

    mesh.draw_buttons(bpy.context, layout)

    assert ("progress", "Shaping") in layout.calls
    assert ("operator", "wf_create.cancel_generation") in layout.calls
    assert ("operator", "wf_create.generate") not in layout.calls


@pytest.mark.parametrize("tag", [None, "b" * 32])
def test_mesh_card_disables_generate_while_another_job_runs(canvas_file, running_job, tag):
    _, mesh = cards_of(ensure_canvas(canvas_file))
    mesh.run_token = "a" * 32
    running_job(tag)
    layout = LayoutDouble()

    mesh.draw_buttons(bpy.context, layout)

    assert ("operator", "wf_create.generate") in layout.calls
    assert not layout.enabled
    assert not [call for call in layout.calls if call[0] == "progress"]


def test_image_card_loads_the_thumbnail_of_its_file(canvas_file, make_image, monkeypatch):
    path = make_image("shark", 32, 32)
    image, _ = cards_of(ensure_canvas(canvas_file))
    image.image_path = str(path)
    loaded: list[str] = []
    load = ImagePreviewCollection.load

    def spy(collection: ImagePreviewCollection, name: str, *arguments: object) -> object:
        loaded.append(name)
        return load(collection, name, *arguments)

    monkeypatch.setattr(ImagePreviewCollection, "load", spy)
    layout = LayoutDouble()

    image.draw_buttons(bpy.context, layout)

    assert loaded == [str(path)]
    assert ("prop", "image_path") in layout.calls
    assert ("prop", "height") not in layout.calls
