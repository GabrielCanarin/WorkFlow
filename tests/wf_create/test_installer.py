import hashlib
import io
import json
import os
import sys
import threading
import time
import zipfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from wf_create.core.engine_cli import EnginePaths, uv_environment
from wf_create.core.manifest import CustomNode, EngineManifest, RemoteFile, Tier
from wf_create.core.profiles import Profile
from wf_create.core.updates import engine_pins
from wf_create.runtime.fetch import DownloadCancelled, DownloadError
from wf_create.runtime.gpu import query_gpus
from wf_create.runtime.installer import (
    install,
    read_state,
    subprocess_runner,
    validate_reused,
)

PLATFORM = "linux-x86_64"
UV_BYTES = b"#!uv-binary"
MODEL_BYTES = b"model-weights" * 1000
MODEL_SHA = hashlib.sha256(MODEL_BYTES).hexdigest()


def zip_bytes(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def remote(file_id: str, url: str, target: str, data: bytes, pinned: bool = True) -> RemoteFile:
    return RemoteFile(
        id=file_id,
        url=url,
        size=len(data) if pinned else 0,
        sha256=hashlib.sha256(data).hexdigest() if pinned else "",
        license="MIT",
        target=target,
        profiles=frozenset(Profile),
        tier=Tier.CORE,
    )


class Recorder:
    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[tuple[list[str], Path, dict[str, str]]] = []
        self.fail_on = fail_on

    def __call__(
        self, command: list[str], cwd: Path, env: dict[str, str], cancelled: Callable[[], bool]
    ) -> None:
        self.calls.append((command, cwd, env))
        if self.fail_on and self.fail_on in command:
            raise RuntimeError("boom")


@pytest.fixture
def manifest(file_server) -> EngineManifest:
    wheel = zip_bytes({"uv-0.13.15.data/scripts/uv": UV_BYTES, "uv-0.13.15.dist-info/X": b"x"})
    comfy = zip_bytes({"ComfyUI-abc/requirements.txt": b"numpy\n", "ComfyUI-abc/main.py": b"x"})
    node = zip_bytes({"node-abc/__init__.py": b"x", "node-abc/requirements.txt": b"einops\n"})
    return EngineManifest(
        uv={
            PLATFORM: remote(
                "uv-linux", file_server.add("/uv.whl", wheel), "downloads/uv.whl", wheel
            )
        },
        python="3.13",
        torch_index="https://example.org/whl/cu130",
        torch_packages=("torch==2.11.0",),
        comfyui=remote(
            "comfyui",
            file_server.add("/comfy.zip", comfy),
            "downloads/ComfyUI.zip",
            comfy,
            pinned=False,
        ),
        nodes=(
            CustomNode(
                "mynode",
                remote("mynode", file_server.add("/node.zip", node), "downloads/mynode.zip", node),
                True,
            ),
        ),
        models=(
            remote(
                "model",
                file_server.add("/model.bin", MODEL_BYTES),
                "ComfyUI/models/vae/model.bin",
                MODEL_BYTES,
            ),
        ),
    )


@pytest.fixture
def paths(tmp_path) -> EnginePaths:
    return EnginePaths(tmp_path / "engine")


def never() -> bool:
    return False


def run_install(manifest, paths, run, reports=None, **options) -> None:
    def report(fraction: float, label: str) -> None:
        if reports is not None:
            reports.append((fraction, label))

    install(
        manifest,
        Profile.LIGHT,
        paths,
        PLATFORM,
        run,
        report,
        options.get("cancelled", never),
        roots=list(options.get("roots", ())),
    )


def test_install_runs_uv_commands_in_order(manifest, paths):
    recorder = Recorder()

    run_install(manifest, paths, recorder)

    commands = [call[0] for call in recorder.calls]
    assert [command[1:3] for command in commands] == [
        ["python", "install"],
        ["venv", str(paths.venv)],
        ["pip", "install"],
        ["pip", "install"],
        ["pip", "install"],
    ]
    assert str(paths.comfyui / "requirements.txt") in commands[3]
    assert str(paths.comfyui / "custom_nodes" / "mynode" / "requirements.txt") in commands[4]
    assert all(command[0] == str(paths.uv) for command in commands)


def test_install_extracts_uv_comfyui_node_and_model(manifest, paths):
    run_install(manifest, paths, Recorder())

    assert paths.uv.read_bytes() == UV_BYTES
    assert os.access(paths.uv, os.X_OK)
    assert (paths.comfyui / "requirements.txt").read_bytes() == b"numpy\n"
    assert (paths.comfyui / "custom_nodes" / "mynode" / "__init__.py").exists()
    assert (paths.models / "vae" / "model.bin").read_bytes() == MODEL_BYTES


def test_install_passes_the_uv_environment_to_every_command(manifest, paths):
    recorder = Recorder()

    run_install(manifest, paths, recorder)

    assert recorder.calls
    assert all(call[2] == uv_environment(paths) for call in recorder.calls)
    assert all(call[1] == paths.root for call in recorder.calls)


def test_install_second_run_does_nothing(manifest, paths, file_server):
    run_install(manifest, paths, Recorder())
    requests = len(file_server.requests)
    recorder = Recorder()

    run_install(manifest, paths, recorder)

    assert recorder.calls == []
    assert len(file_server.requests) == requests


def test_install_keeps_state_of_finished_steps_after_a_failure(manifest, paths):
    recorder = Recorder(fail_on="torch==2.11.0")

    with pytest.raises(RuntimeError, match="boom"):
        run_install(manifest, paths, recorder)

    state = json.loads(paths.state_file.read_text())
    assert state["done"] == ["python", "uv", "venv"]


def test_install_resumes_after_a_failure_with_the_remaining_steps(manifest, paths):
    with pytest.raises(RuntimeError):
        run_install(manifest, paths, Recorder(fail_on="torch==2.11.0"))
    recorder = Recorder()

    run_install(manifest, paths, recorder)

    assert [call[0][1:3] for call in recorder.calls] == [["pip", "install"]] * 3
    assert len(json.loads(paths.state_file.read_text())["done"]) == 9


def test_install_never_deletes_existing_models(manifest, paths):
    other = paths.models / "checkpoints" / "mine.safetensors"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"precious")
    existing = paths.models / "vae" / "model.bin"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(MODEL_BYTES)

    run_install(manifest, paths, Recorder())

    assert other.read_bytes() == b"precious"
    assert existing.read_bytes() == MODEL_BYTES


def test_install_reports_increasing_progress_ending_at_one(manifest, paths):
    reports: list[tuple[float, str]] = []

    run_install(manifest, paths, Recorder(), reports)

    fractions = [fraction for fraction, _ in reports]
    assert fractions == sorted(fractions)
    assert fractions[-1] == pytest.approx(1.0)
    assert all(0.0 <= fraction <= 1.0 for fraction in fractions)
    assert all(label for _, label in reports)


def test_install_stops_when_cancelled_and_keeps_finished_steps(manifest, paths):
    recorder = Recorder()

    def cancel_after_python() -> bool:
        return len(recorder.calls) >= 1

    with pytest.raises(DownloadCancelled):
        run_install(manifest, paths, recorder, cancelled=cancel_after_python)

    state = json.loads(paths.state_file.read_text())
    assert "python" in state["done"]
    assert "model:model" not in state["done"]


def test_install_creates_the_log_folder(manifest, paths):
    run_install(manifest, paths, Recorder())

    assert paths.log.parent.is_dir()


def test_subprocess_runner_appends_output_to_the_log(tmp_path):
    log = tmp_path / "logs" / "engine.log"
    run = subprocess_runner(log)
    command = [
        sys.executable,
        "-c",
        "import os,sys;print('out', os.environ['WF_X']);print('err',file=sys.stderr)",
    ]

    run(command, tmp_path, {"WF_X": "1"}, never)
    run(command, tmp_path, {"WF_X": "2"}, never)

    text = log.read_text()
    assert text.count("out") == 2
    assert "out 1" in text and "out 2" in text
    assert text.count("err") == 2


def test_subprocess_runner_failure_names_the_command_and_the_log(tmp_path):
    log = tmp_path / "engine.log"
    run = subprocess_runner(log)
    script = tmp_path / "uv.py"
    script.write_text("raise SystemExit(3)")

    with pytest.raises(RuntimeError, match=r"uv pip install.*exit code 3.*engine\.log"):
        run([sys.executable, str(script), "pip", "install", "torch"], tmp_path, {}, never)


def test_subprocess_runner_strips_python_variables_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/blender/site")
    monkeypatch.setenv("PYTHONHOME", "/blender/home")
    log = tmp_path / "engine.log"
    code = "import os;print('seen', os.environ.get('PYTHONPATH'), os.environ.get('PYTHONHOME'))"

    subprocess_runner(log)([sys.executable, "-c", code], tmp_path, {}, never)

    assert "seen None None" in log.read_text()


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return stat != "Z"


def wait_gone(pid: int) -> bool:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return False


SLEEPER = (
    "import subprocess,sys,time,os;"
    "c=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
    "open(sys.argv[1],'w').write(str(os.getpid())+' '+str(c.pid));time.sleep(60)"
)


def wait_for_pids(marker: Path) -> list[int]:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if marker.exists() and marker.read_text().count(" ") == 1:
            return [int(part) for part in marker.read_text().split()]
        time.sleep(0.05)
    raise AssertionError("the command never started")


def test_subprocess_runner_kills_the_process_tree_when_cancelled(tmp_path):
    marker = tmp_path / "pids"
    flag = threading.Event()
    run = subprocess_runner(tmp_path / "engine.log")
    errors: list[BaseException] = []

    def work() -> None:
        try:
            run([sys.executable, "-c", SLEEPER, str(marker)], tmp_path, {}, flag.is_set)
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=work)
    worker.start()
    pids = wait_for_pids(marker)
    flag.set()
    worker.join(10)

    assert not worker.is_alive()
    assert isinstance(errors[0], DownloadCancelled)
    assert all(wait_gone(pid) for pid in pids)


def test_subprocess_runner_stop_kills_a_running_command(tmp_path):
    marker = tmp_path / "pids"
    run = subprocess_runner(tmp_path / "engine.log")
    errors: list[BaseException] = []

    def work() -> None:
        try:
            run([sys.executable, "-c", SLEEPER, str(marker)], tmp_path, {}, never)
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=work)
    worker.start()
    pids = wait_for_pids(marker)
    run.stop()
    worker.join(10)

    assert not worker.is_alive()
    assert isinstance(errors[0], DownloadCancelled)
    assert all(wait_gone(pid) for pid in pids)


def test_subprocess_runner_refuses_to_start_after_stop(tmp_path):
    run = subprocess_runner(tmp_path / "engine.log")
    run.stop()

    with pytest.raises(DownloadCancelled):
        run([sys.executable, "-c", "pass"], tmp_path, {}, never)


def test_query_gpus_returns_empty_without_nvidia_smi(monkeypatch):
    monkeypatch.setenv("PATH", "")

    assert query_gpus() == []


def test_query_gpus_parses_the_query_output():
    seen: list[list[str]] = []

    def run_text(command: list[str]) -> str:
        seen.append(command)
        return "NVIDIA GeForce RTX 4090, 24564, 581.15\n"

    gpus = query_gpus(run_text)

    assert [(gpu.name, gpu.vram_mib, gpu.driver) for gpu in gpus] == [
        ("NVIDIA GeForce RTX 4090", 24564, "581.15")
    ]
    assert seen[0][0] == "nvidia-smi"


@pytest.mark.parametrize("error", [FileNotFoundError(), TimeoutError(), OSError("x")])
def test_query_gpus_returns_empty_when_the_query_fails(error):
    def run_text(command: list[str]) -> str:
        raise error

    assert query_gpus(run_text) == []


def test_install_core_tier_does_not_download_extra_models(manifest, paths, file_server):
    extra_bytes = b"extra-weights" * 100
    extra = remote(
        "extra", file_server.add("/extra.bin", extra_bytes), "downloads/extra.bin", extra_bytes
    )
    extra = replace(extra, tier=Tier.EXTRA)
    manifest = replace(manifest, models=(*manifest.models, extra))

    install(
        manifest,
        Profile.LIGHT,
        paths,
        PLATFORM,
        Recorder(),
        lambda fraction, label: None,
        never,
        frozenset({Tier.CORE}),
    )

    assert not (paths.root / "downloads" / "extra.bin").exists()
    assert (paths.models / "vae" / "model.bin").exists()


def test_install_deletes_a_damaged_downloaded_archive_so_the_next_run_fetches_it_again(
    manifest, paths, file_server
):
    run_install(manifest, paths, Recorder())
    archive = paths.root / "downloads" / "ComfyUI.zip"
    archive.write_bytes(b"not a zip")
    state = json.loads(paths.state_file.read_text())
    state["done"].remove("comfyui")
    paths.state_file.write_text(json.dumps(state))

    with pytest.raises(DownloadError, match="damaged"):
        run_install(manifest, paths, Recorder())

    assert not archive.exists()
    run_install(manifest, paths, Recorder())
    assert (paths.comfyui / "main.py").exists()


def own_copy(tmp_path: Path, data: bytes = MODEL_BYTES) -> Path:
    path = tmp_path / "mine" / "models" / "vae" / "model.bin"
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    return path


def test_install_skips_downloads_for_reused_files_and_never_writes_to_them(
    manifest, paths, file_server, tmp_path
):
    mine = own_copy(tmp_path)
    mine.chmod(0o444)
    mine.parent.chmod(0o555)
    before = (mine.read_bytes(), mine.stat().st_mtime_ns, mine.stat().st_ino)
    listing = sorted(path.name for path in mine.parent.iterdir())
    manifest = replace(
        manifest, models=(replace(manifest.models[0], url=file_server.base + "/never.bin"),)
    )

    try:
        run_install(manifest, paths, Recorder(), roots=[tmp_path / "mine"])
    finally:
        mine.parent.chmod(0o755)
        mine.chmod(0o644)

    state = read_state(paths)
    assert (mine.read_bytes(), mine.stat().st_mtime_ns, mine.stat().st_ino) == before
    assert sorted(path.name for path in mine.parent.iterdir()) == listing
    assert not (paths.models / "vae" / "model.bin").exists()
    assert state.reused == {"model": str(mine)}
    assert "model:model" in state.done


def test_install_does_not_request_a_model_it_reuses(manifest, paths, file_server, tmp_path):
    own_copy(tmp_path)
    file_server.routes.pop("/model.bin")

    run_install(manifest, paths, Recorder(), roots=[tmp_path / "mine"])

    assert read_state(paths).reused


def test_install_records_the_models_it_downloads_but_not_the_reused_ones(manifest, paths, tmp_path):
    run_install(manifest, paths, Recorder(), roots=[tmp_path / "nothing-here"])

    state = read_state(paths)
    assert state.downloaded == {"ComfyUI/models/vae/model.bin": MODEL_SHA}
    assert state.reused == {}


def test_install_records_the_pins_of_the_steps_it_finishes(manifest, paths):
    run_install(manifest, paths, Recorder())

    assert read_state(paths).pins == engine_pins(manifest, PLATFORM)


def test_install_runs_again_only_the_steps_behind_a_changed_pin(manifest, paths):
    run_install(manifest, paths, Recorder())
    newer = replace(manifest, torch_packages=("torch==9.9.9",))
    recorder = Recorder()

    run_install(newer, paths, recorder)

    assert [call[0][1:3] for call in recorder.calls] == [["pip", "install"], ["pip", "install"]]
    assert read_state(paths).pins == engine_pins(newer, PLATFORM)


def test_install_reports_that_it_is_looking_for_existing_models(manifest, paths, tmp_path):
    own_copy(tmp_path)
    reports: list[tuple[float, str]] = []

    run_install(manifest, paths, Recorder(), reports, roots=[tmp_path / "mine"])

    assert reports[0][1] == "Looking for models you already have"


def test_install_stops_a_scan_that_is_cancelled_and_downloads_nothing(
    manifest, paths, file_server, tmp_path
):
    own_copy(tmp_path)
    reports: list[tuple[float, str]] = []

    with pytest.raises(DownloadCancelled):
        run_install(
            manifest,
            paths,
            Recorder(),
            reports,
            cancelled=lambda: bool(reports),
            roots=[tmp_path / "mine"],
        )

    assert file_server.requests == []
    assert read_state(paths).reused == {}


def test_install_downloads_a_model_whose_reused_file_changed(
    manifest, paths, file_server, tmp_path
):
    mine = own_copy(tmp_path)
    run_install(manifest, paths, Recorder(), roots=[tmp_path / "mine"])
    mine.write_bytes(b"edited")

    run_install(manifest, paths, Recorder(), roots=[tmp_path / "mine"])

    state = read_state(paths)
    assert state.reused == {}
    assert (paths.models / "vae" / "model.bin").read_bytes() == MODEL_BYTES
    assert state.downloaded == {"ComfyUI/models/vae/model.bin": MODEL_SHA}
    assert mine.read_bytes() == b"edited"


def test_validate_reused_drops_vanished_files_and_unfinishes_their_steps(manifest, paths, tmp_path):
    mine = own_copy(tmp_path)
    run_install(manifest, paths, Recorder(), roots=[tmp_path / "mine"])
    mine.unlink()

    dropped = validate_reused(paths)

    state = read_state(paths)
    assert dropped == ["model"]
    assert state.reused == {}
    assert "model:model" not in state.done
    assert "uv" in state.done


def test_validate_reused_keeps_untouched_files(manifest, paths, tmp_path):
    own_copy(tmp_path)
    run_install(manifest, paths, Recorder(), roots=[tmp_path / "mine"])

    assert validate_reused(paths) == []
    assert "model" in read_state(paths).reused


def test_install_records_the_profile_it_installed_for(manifest, paths):
    run_install(manifest, paths, Recorder())

    assert read_state(paths).profile == Profile.LIGHT.value
