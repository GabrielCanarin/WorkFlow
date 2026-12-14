# Stand-ins for an installed engine and its process, shared by the wf_create tests.
import threading
from pathlib import Path

from wf_create import state
from wf_create.core.install_plan import InstallState, dump_state, install_steps
from wf_create.core.manifest import CORE_TIERS
from wf_create.core.profiles import Profile


def install_fake_engine(root: Path, finished: bool = True) -> None:
    paths = state.engine_paths()
    paths.venv_python.parent.mkdir(parents=True)
    paths.venv_python.write_bytes(b"")
    paths.comfyui.mkdir(parents=True)
    (paths.comfyui / "main.py").write_bytes(b"")
    manifest = state.load_engine_manifest()
    every_step = {
        step.id
        for profile in Profile
        for step in install_steps(manifest, profile, state.platform_name(), frozenset(), CORE_TIERS)
    }
    done = frozenset(every_step) if finished else frozenset({"uv"})
    paths.state_file.write_text(dump_state(InstallState(done)), encoding="utf-8")


class FakeSession:
    def __init__(self, port: int = 1, release: threading.Event | None = None) -> None:
        self.started = False
        self.extra_models = None
        self.port = port
        self._release = release

    def start(self, cancelled) -> int:
        while self._release is not None and not self._release.wait(0.02):
            if cancelled():
                raise RuntimeError("Engine start cancelled.")
        self.started = True
        return self.port

    def running(self) -> bool:
        return self.started

    def idle(self) -> bool:
        return True

    def stop(self) -> None:
        self.started = False
