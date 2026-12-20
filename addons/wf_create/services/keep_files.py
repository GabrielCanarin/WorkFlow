# Keeps in the project what it needs once the engine's files are gone: on save, the chosen image of
# each part and each pasted image are copied beside the .blend; textures of meshes gone from the
# file are found to be moved out; and variations whose files were deleted leave their Part card.
import shutil
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import bpy

from ..core.keep import REFERENCE_DIRECTORY, kept_name, made_textures
from ..core.texture_files import TEXTURE_DIRECTORY
from .part_cards import IMAGE_CARD_ID, PART_CARD_ID, VIEWS_CARD_ID

_RELATIVE = "//"


@dataclass(frozen=True)
class Place:
    # Where a card keeps a path: on itself, or on one item of one of its collections. Blender
    # cannot give the path of an item inside a node, so the card is found again by its name.
    key: str
    collection: str = ""
    index: int = -1

    def owner(self, card: bpy.types.Node) -> bpy.types.bpy_struct:
        return getattr(card, self.collection)[self.index] if self.collection else card


@dataclass(frozen=True)
class Change:
    card: str
    place: Place
    old: str


def keep_references(
    tree: bpy.types.NodeTree, blend_path: Path, temporary: Sequence[Path]
) -> list[Change]:
    folder = blend_path.parent / REFERENCE_DIRECTORY
    changes: list[Change] = []
    for card in tree.nodes:
        holder = _image_holder(card)
        if holder is None:
            continue
        place, name = holder
        stored = getattr(place.owner(card), place.key)
        path = Path(bpy.path.abspath(stored))
        if not path.is_file() or not _needs_copy(stored, path, folder, temporary):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        taken = {entry.name for entry in folder.iterdir()}
        target = folder / kept_name(name or path.stem, path.suffix, taken)
        shutil.copy2(path, target)
        changes += _restamp(tree, path, target)
        changes.append(_rewrite(card, place, f"{_RELATIVE}{REFERENCE_DIRECTORY}/{target.name}"))
    return changes


def _rewrite(card: bpy.types.Node, place: Place, value: str) -> Change:
    owner = place.owner(card)
    change = Change(card.name, place, getattr(owner, place.key))
    setattr(owner, place.key, value)
    return change


def undo_changes(tree: bpy.types.NodeTree, changes: Sequence[Change]) -> None:
    for change in reversed(changes):
        card = tree.nodes.get(change.card)
        if card is not None:
            setattr(change.place.owner(card), change.place.key, change.old)


def _image_holder(card: bpy.types.Node) -> tuple[Place, str] | None:
    # Where the card keeps the image the project keeps, and the name to keep it under.
    if card.bl_idname == IMAGE_CARD_ID:
        return Place("image_path"), ""
    if card.bl_idname == PART_CARD_ID and 0 <= card.chosen < len(card.images):
        return Place("path", "images", card.chosen), card.part
    return None


def _needs_copy(stored: str, path: Path, folder: Path, temporary: Sequence[Path]) -> bool:
    if any(path.is_relative_to(root) for root in temporary):
        return True
    # A kept image of another .blend: saving it elsewhere would leave the relative path dangling.
    return stored.startswith(_RELATIVE) and not path.is_relative_to(folder)


def _restamp(tree: bpy.types.NodeTree, old: Path, new: Path) -> list[Change]:
    # Views remember the image they were drawn from; the kept copy is that same image.
    changes = []
    for card in tree.nodes:
        if card.bl_idname != VIEWS_CARD_ID:
            continue
        for index, slot in enumerate(card.views):
            reference, _, source = slot.made_from.partition("|")
            if source == str(old):
                place = Place("made_from", "views", index)
                changes.append(_rewrite(card, place, f"{reference}|{new}"))
    return changes


def held_paths(tree: bpy.types.NodeTree) -> list[Path]:
    # Every path the cards hold, however deep, so the engine files a project uses are kept.
    return [Path(bpy.path.abspath(text)) for card in tree.nodes for text in _texts(card)]


def _texts(struct: bpy.types.bpy_struct) -> Iterator[str]:
    for prop in struct.bl_rna.properties:
        # Only the add-on's own properties: Blender's lead back to the tree and round again.
        if not prop.is_runtime:
            continue
        value = getattr(struct, prop.identifier)
        if prop.type == "STRING" and value:
            yield value
        elif prop.type == "POINTER" and isinstance(value, bpy.types.PropertyGroup):
            yield from _texts(value)
        elif prop.type == "COLLECTION":
            for item in value:
                yield from _texts(item)


def prune_missing(tree: bpy.types.NodeTree) -> None:
    for card in tree.nodes:
        if card.bl_idname != PART_CARD_ID:
            continue
        chosen = card.chosen
        for index in reversed(range(len(card.images))):
            if Path(bpy.path.abspath(card.images[index].path)).is_file():
                continue
            card.images.remove(index)
            if index < chosen:
                chosen -= 1
        card.chosen = min(max(chosen, 0), max(len(card.images) - 1, 0))


def leftover_textures(blend_path: Path) -> list[Path]:
    root = blend_path.parent / TEXTURE_DIRECTORY
    if not root.is_dir():
        return []
    used = _used_image_files()
    leftovers = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        files = [entry.name for entry in folder.iterdir()]
        if not made_textures(folder.name, files):
            continue
        if not any(path.is_relative_to(folder) for path in used):
            leftovers.append(folder)
    return leftovers


def _used_image_files() -> list[Path]:
    # By the images the meshes paint with, so renaming a mesh keeps its textures. A mesh deleted
    # since the file was opened stays in it until it is opened again, and undo can bring it back.
    materials = {material for mesh in bpy.data.meshes for material in mesh.materials}
    for obj in bpy.data.objects:
        materials.update(slot.material for slot in obj.material_slots if slot.link == "OBJECT")
    paths = []
    for material in materials:
        if material is None or material.node_tree is None:
            continue
        for node in material.node_tree.nodes:
            image = getattr(node, "image", None)
            if image is not None and image.filepath:
                paths.append(Path(bpy.path.abspath(image.filepath, library=image.library)))
    return paths
