import bpy
import pytest

import wf_reference


@pytest.fixture(scope="session")
def addon():
    wf_reference.register()
    yield wf_reference
    wf_reference.unregister()


@pytest.fixture
def scene(addon, clean_scene):
    return clean_scene


@pytest.fixture
def make_image(tmp_path):
    def make(name: str, width: int, height: int):
        image = bpy.data.images.new(name, width, height)
        path = tmp_path / f"{name}.png"
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
        bpy.data.images.remove(image)
        return path

    return make
