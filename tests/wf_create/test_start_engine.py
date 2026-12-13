from pathlib import Path

import bpy
import pytest

import wf_create
from wf_create import preferences, state
from wf_create.core.install_plan import dump_state, install_steps
from wf_create.core.profiles import Profile
from wf_create.state import CORE_TIERS


@pytest.fixture
def registered(tmp_path, monkeypatch):
    root = tmp_path / "engine"
    monkeypatch.setattr(state, "engine_root", lambda: root)
    wf_create.register()
    yield root
    wf_create.unregister()


def install_fake_engine(root: Path, finished: bool = True) -> None:
    paths = state.engine_paths()
    paths.venv_python.parent.mkdir(parents=True)
    paths.venv_python.write_bytes(b"")
    paths.comfyui.mkdir(parents=True)
    (paths.comfyui / "main.py").write_bytes(b"")
    manifest = state.load_engine_manifest()
    steps = install_steps(manifest, Profile.LIGHT, state.platform_name(), frozenset(), CORE_TIERS)
    done = frozenset(step.id for step in steps) if finished else frozenset({"uv"})
    paths.state_file.write_text(dump_state(done), encoding="utf-8")


class FakeSession:
    def __init__(self) -> None:
        self.started = False
        self.extra_models = None

    def relocate(self, command, cwd, log) -> None:
        self.relocated = (cwd, log)

    def start(self, cancelled) -> int:
        self.started = True
        return 1

    def running(self) -> bool:
        return self.started

    def stop(self) -> None:
        self.started = False


def test_start_engine_cancels_when_the_engine_is_not_installed(registered):
    with pytest.raises(RuntimeError, match="not installed"):
        bpy.ops.wf_create.start_engine()

    assert not registered.exists()


def test_start_engine_cancels_when_the_install_is_unfinished(registered):
    install_fake_engine(registered, finished=False)

    with pytest.raises(RuntimeError, match="not finished"):
        bpy.ops.wf_create.start_engine()


def test_start_engine_reports_an_unreadable_manifest(registered, monkeypatch):
    def broken():
        raise OSError("engine.toml is missing")

    monkeypatch.setattr(state, "load_engine_manifest", broken)

    with pytest.raises(RuntimeError, match=r"engine\.toml is missing"):
        bpy.ops.wf_create.start_engine()


def test_engine_command_passes_the_extra_models_file_set_on_the_session(registered):
    install_fake_engine(registered)
    paths = state.engine_paths()
    state.session.extra_models = paths.extra_paths_file

    command = state.session._command(8123)

    assert command[command.index("--extra-model-paths-config") + 1] == str(paths.extra_paths_file)


def test_start_engine_writes_the_extra_models_file_and_launches(registered, tmp_path, monkeypatch):
    install_fake_engine(registered)
    models = tmp_path / "my models"
    monkeypatch.setattr(preferences, "extra_models_folder", lambda context: models)
    fake = FakeSession()
    monkeypatch.setattr(state, "session", fake)

    result = bpy.ops.wf_create.start_engine()
    state.job.join(5)

    paths = state.engine_paths()
    assert result == {"FINISHED"}
    assert fake.started
    assert str(models.as_posix()) in paths.extra_paths_file.read_text(encoding="utf-8")
    assert fake.extra_models == paths.extra_paths_file


def test_engine_command_uses_the_venv_python_and_listens_locally(registered):
    install_fake_engine(registered)
    paths = state.engine_paths()

    command = state.session._command(8123)

    assert command[:2] == [str(paths.venv_python), str(paths.comfyui / "main.py")]
    assert command[command.index("--listen") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "8123"
    assert "--extra-model-paths-config" not in command


def test_stop_engine_stops_the_running_session(registered, monkeypatch):
    fake = FakeSession()
    fake.started = True
    monkeypatch.setattr(state, "session", fake)

    result = bpy.ops.wf_create.stop_engine()

    assert result == {"FINISHED"}
    assert not fake.started
