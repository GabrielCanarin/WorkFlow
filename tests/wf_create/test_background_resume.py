import atexit
from dataclasses import replace

import bpy
import pytest

import wf_create
from wf_create import state
from wf_create.core.install_plan import EngineStatus, InstallState, dump_state
from wf_create.core.manifest import CustomNode, EngineManifest, RemoteFile, Tier
from wf_create.core.profiles import Profile
from wf_create.core.updates import engine_pins
from wf_create.runtime.background import QueueState
from wf_create.runtime.install_state import read_state

HASH = "a" * 64
ENGINE_STEPS = frozenset(
    {"uv", "python", "venv", "torch", "comfyui", "comfyui-requirements", "node:node"}
)


def remote(file_id: str, tier: Tier = Tier.CORE) -> RemoteFile:
    return RemoteFile(
        id=file_id,
        url=f"https://example.org/{file_id}",
        size=2 * 1024**3,
        sha256=HASH,
        license="MIT",
        target=f"ComfyUI/models/vae/{file_id}.bin",
        profiles=frozenset(Profile),
        tier=tier,
    )


MANIFEST = EngineManifest(
    uv={"linux-x86_64": remote("uv-linux")},
    python="3.13",
    torch_index="https://example.org/whl",
    torch_packages=("torch",),
    comfyui=remote("comfyui"),
    nodes=(CustomNode("node", remote("node"), False),),
    models=(remote("core_model"), remote("extra_a", Tier.EXTRA), remote("extra_b", Tier.EXTRA)),
)


class FakeBackground:
    instances: list["FakeBackground"] = []

    def __init__(self, files, paths, updates=None, idle=None, unload=None) -> None:
        self.files = files
        self.unload = unload
        self.paths = paths
        self.updates = updates
        self.idle = idle
        self.started = 0
        self.stopped = 0
        self.running = False
        self.thread_alive = False
        FakeBackground.instances.append(self)

    def start(self) -> bool:
        self.started += 1
        self.running = True
        return True

    def stop(self) -> None:
        self.stopped += 1
        self.running = False

    def alive(self) -> bool:
        return self.thread_alive

    def snapshot(self):
        return QueueState(running=self.running)


@pytest.fixture
def engine(tmp_path, monkeypatch):
    root = tmp_path / "engine"
    FakeBackground.instances = []
    monkeypatch.setattr(state, "engine_root", lambda: root)
    monkeypatch.setattr(state, "load_engine_manifest", lambda: MANIFEST)
    monkeypatch.setattr(state, "BackgroundDownloads", FakeBackground)
    monkeypatch.setattr(state, "online", lambda: True)
    return root


def write_state(done: frozenset[str], profile: str = "LIGHT", **fields) -> None:
    paths = state.engine_paths()
    paths.root.mkdir(parents=True, exist_ok=True)
    stored = InstallState(done, profile=profile, **fields)
    paths.state_file.write_text(dump_state(stored), encoding="utf-8")
    return state.background


@pytest.fixture
def unregister_after():
    yield
    wf_create.unregister()


def test_register_resumes_the_queue_when_the_core_is_installed_and_extras_remain(
    engine, unregister_after
):
    write_state(ENGINE_STEPS | {"model:core_model"})

    wf_create.register()

    background = state.background
    assert background is FakeBackground.instances[0]
    assert [file.id for file in background.files] == ["extra_a", "extra_b"]
    assert background.paths.root == engine
    assert background.started == 1


def test_register_does_not_start_anything_when_online_access_is_off(
    engine, monkeypatch, unregister_after
):
    monkeypatch.setattr(state, "online", lambda: False)
    write_state(ENGINE_STEPS | {"model:core_model"})

    wf_create.register()

    assert state.background is FakeBackground.instances[0]
    assert state.background.started == 0


def test_register_does_not_resume_before_the_core_install_is_complete(engine, unregister_after):
    write_state(ENGINE_STEPS)

    wf_create.register()

    assert state.background is None
    assert not FakeBackground.instances


def test_register_does_not_resume_when_no_extra_file_remains(engine, unregister_after):
    done = ENGINE_STEPS | {"model:core_model", "model:extra_a", "model:extra_b"}
    write_state(done)

    wf_create.register()

    assert state.background is None


def test_register_does_not_resume_without_a_stored_profile(engine, unregister_after):
    write_state(ENGINE_STEPS | {"model:core_model"}, profile="")

    wf_create.register()

    assert state.background is None


def test_register_without_an_install_state_does_nothing(engine, unregister_after):
    wf_create.register()

    assert state.background is None
    assert not engine.exists()


def test_register_survives_an_unreadable_manifest(engine, monkeypatch, unregister_after):
    def broken():
        raise OSError("engine.toml is missing")

    monkeypatch.setattr(state, "load_engine_manifest", broken)
    write_state(ENGINE_STEPS | {"model:core_model"})

    wf_create.register()

    assert state.background is None


def test_unregister_stops_the_background_downloads(engine):
    write_state(ENGINE_STEPS | {"model:core_model"})
    wf_create.register()
    background = state.background

    wf_create.unregister()

    assert background.stopped == 1
    assert state.background is None


def test_the_exit_hook_stops_the_background_downloads(engine, monkeypatch, unregister_after):
    hooks = []
    monkeypatch.setattr(atexit, "register", hooks.append)
    write_state(ENGINE_STEPS | {"model:core_model"})
    wf_create.register()
    background = state.background

    for hook in hooks:
        hook()

    assert background.stopped >= 1


def test_start_background_rebuilds_the_queue_from_the_stored_state(engine, unregister_after):
    wf_create.register()
    write_state(ENGINE_STEPS | {"model:core_model", "model:extra_a"})

    started = state.start_background(state.engine_paths())

    assert started
    assert [file.id for file in state.background.files] == ["extra_b"]
    assert state.background.started == 1


def test_start_background_returns_false_when_nothing_is_left(engine, unregister_after):
    wf_create.register()
    write_state(ENGINE_STEPS | {"model:core_model", "model:extra_a", "model:extra_b"})

    assert not state.start_background(state.engine_paths())
    assert state.background is None


def test_background_running_reports_a_running_queue(engine, unregister_after):
    write_state(ENGINE_STEPS | {"model:core_model"})
    wf_create.register()

    assert state.background_running()
    state.stop_background()
    assert not state.background_running()


def test_bpy_online_access_is_what_online_reads(monkeypatch):
    monkeypatch.undo()

    assert state.online() == bpy.app.online_access


NEW_HASH = "b" * 64


def test_register_hands_the_update_plan_to_the_background_queue(engine, unregister_after):
    stale = {remote("core_model").target: NEW_HASH}
    done = ENGINE_STEPS | {"model:core_model", "model:extra_a", "model:extra_b"}
    write_state(done, downloaded=stale, pins=engine_pins(MANIFEST, "linux-x86_64"))

    wf_create.register()

    background = state.background
    assert [file.id for file in background.updates.download] == ["core_model"]
    assert background.files == []
    assert background.started == 1
    assert background.idle() is True


def test_register_does_not_update_models_when_online_access_is_off(
    engine, monkeypatch, unregister_after
):
    monkeypatch.setattr(state, "online", lambda: False)
    stale = {remote("core_model").target: NEW_HASH}
    done = ENGINE_STEPS | {"model:core_model", "model:extra_a", "model:extra_b"}
    write_state(done, downloaded=stale, pins=engine_pins(MANIFEST, "linux-x86_64"))
    before = state.engine_paths().state_file.read_bytes()

    wf_create.register()

    assert state.background.started == 0
    assert state.engine_paths().state_file.read_bytes() == before


def test_register_keeps_a_working_engine_startable_when_an_engine_pin_changed(
    engine, unregister_after
):
    pins = engine_pins(replace(MANIFEST, torch_packages=("torch==1.0",)), "linux-x86_64")
    done = ENGINE_STEPS | {"model:core_model"}
    write_state(done, pins=pins)

    wf_create.register()

    stored = read_state(state.engine_paths())
    assert stored.done == done
    assert state.engine_status_for(Profile.LIGHT) is EngineStatus.INSTALLED
    assert state.engine_update_available()


def test_an_engine_pin_change_is_reported_but_nothing_is_written_offline(
    engine, monkeypatch, unregister_after
):
    monkeypatch.setattr(state, "online", lambda: False)
    pins = engine_pins(replace(MANIFEST, torch_packages=("torch==1.0",)), "linux-x86_64")
    write_state(ENGINE_STEPS | {"model:core_model"}, pins=pins)
    before = state.engine_paths().state_file.read_bytes()

    wf_create.register()

    assert state.engine_paths().state_file.read_bytes() == before
    assert state.engine_update_available()
    assert state.engine_status_for(Profile.LIGHT) is EngineStatus.INSTALLED
    assert state.background.started == 0


def test_no_engine_update_is_reported_when_the_pins_match(engine):
    write_state(ENGINE_STEPS | {"model:core_model"}, pins=engine_pins(MANIFEST, "linux-x86_64"))

    assert not state.engine_update_available()
    assert state.engine_status_for(Profile.LIGHT) is EngineStatus.INSTALLED


def test_register_fills_unknown_hashes_of_files_that_still_match_by_size(engine, unregister_after):
    known = remote("core_model")
    path = engine / known.target
    path.parent.mkdir(parents=True)
    with path.open("wb") as output:
        output.truncate(known.size)
    done = ENGINE_STEPS | {"model:core_model", "model:extra_a", "model:extra_b"}
    write_state(done, downloaded={known.target: ""})

    wf_create.register()

    assert read_state(state.engine_paths()).downloaded == {known.target: known.sha256}
    assert state.background is None


def test_the_queue_unloads_engine_models_through_the_running_session(
    engine, monkeypatch, unregister_after
):
    write_state(ENGINE_STEPS | {"model:core_model"})
    wf_create.register()
    freed: list[int] = []
    monkeypatch.setattr(state.session, "running", lambda: True)
    monkeypatch.setattr(state.session, "free_memory", lambda: freed.append(1))

    state.background.unload()

    assert freed == [1]


def test_unloading_does_nothing_while_the_engine_is_stopped(engine, unregister_after):
    write_state(ENGINE_STEPS | {"model:core_model"})
    wf_create.register()

    state.free_engine_memory()


def test_a_background_object_whose_thread_is_alive_is_never_replaced(engine, unregister_after):
    write_state(ENGINE_STEPS | {"model:core_model"})
    wf_create.register()
    first = state.background
    first.running = False
    first.thread_alive = True

    assert state.prepare_background(state.engine_paths())

    assert state.background is first
