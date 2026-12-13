import importlib
import os
import stat
from pathlib import Path, PureWindowsPath

import bpy
import pytest

from wf_create import state
from wf_create.core.engine_cli import EnginePaths
from wf_create.core.install_plan import InstallState, dump_state
from wf_create.operators.remove_engine import WF_CREATE_OT_remove_engine
from wf_create.runtime.background import QueueState
from wf_create.runtime.removal import RemovalReport, extended_path, remove_engine, summary

OWNED = "ComfyUI/models/vae/owned.bin"
STRANGER = "ComfyUI/models/vae/stranger.bin"


def write(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.fixture
def layout(tmp_path):
    root = state.engine_root()
    paths = EnginePaths(root)
    for name in (
        "tools/uv",
        "python/cpython/bin/python",
        "venv/bin/python",
        "ComfyUI/main.py",
        "ComfyUI/comfy/model.py",
        "ComfyUI/custom_nodes/node/__init__.py",
        "ComfyUI/models/checkpoints/put_checkpoints_here",
        "ComfyUI/models/clip_vision/put_clip_vision_here",
        "downloads/uv.whl",
        "cache/model_hashes.json",
        "logs/comfyui.log",
        "extra_model_paths.yaml",
        "input/photo.png",
        "output/mesh.glb",
        "user/default/workflow.json",
    ):
        write(root / name)
    write(root / OWNED, b"downloaded")
    write(root / STRANGER, b"the user put this here")
    reused = write(tmp_path / "mine" / "reused.bin", b"reused")
    stored = InstallState(
        done=frozenset({"uv", "model:a", "model:b"}),
        reused={"b": str(reused)},
        downloaded={OWNED: "a" * 64},
    )
    write(paths.state_file, dump_state(stored).encode())
    return paths, stored, reused


def test_remove_engine_deletes_only_owned_files(layout):
    paths, stored, reused = layout
    unrelated = write(paths.root.parent / "notes.txt", b"mine")

    report = remove_engine(paths, stored, [])

    assert not (paths.root / OWNED).exists()
    assert (paths.root / STRANGER).read_bytes() == b"the user put this here"
    assert reused.read_bytes() == b"reused"
    assert unrelated.read_bytes() == b"mine"
    assert OWNED in report.removed
    assert STRANGER in report.kept
    assert str(reused) in report.kept


@pytest.mark.parametrize(
    "gone", ["tools", "python", "venv", "downloads", "cache", "logs", "ComfyUI/main.py"]
)
def test_remove_engine_deletes_the_engines_own_folders_and_files(layout, gone):
    paths, stored, _ = layout

    remove_engine(paths, stored, [])

    assert not (paths.root / gone).exists()
    assert not paths.state_file.exists()
    assert not paths.extra_paths_file.exists()


def test_remove_engine_keeps_the_users_own_files_and_empty_engine_folders_go(layout):
    paths, stored, _ = layout

    report = remove_engine(paths, stored, [], ("node",))

    assert (paths.root / "input/photo.png").is_file()
    assert (paths.root / "output/mesh.glb").is_file()
    assert (paths.root / "user/default/workflow.json").is_file()
    assert not (paths.root / "ComfyUI/models/checkpoints").exists()
    assert not (paths.root / "ComfyUI/custom_nodes").exists()
    assert (paths.root / STRANGER).is_file()
    assert "input/photo.png" in report.kept


def test_remove_engine_keeps_custom_nodes_the_manifest_does_not_list(layout):
    paths, stored, _ = layout
    own = write(paths.root / "ComfyUI/custom_nodes/node/extra.py")
    theirs = write(paths.root / "ComfyUI/custom_nodes/their_node/__init__.py")

    report = remove_engine(paths, stored, [], ("node",))

    assert not own.exists()
    assert theirs.is_file()
    assert "ComfyUI/custom_nodes/their_node/__init__.py" in report.kept


def test_remove_engine_removes_the_whole_folder_when_nothing_of_the_users_is_left(layout):
    paths, stored, _ = layout
    for folder in ("input", "output", "user"):
        for item in sorted((paths.root / folder).rglob("*"), reverse=True):
            item.unlink() if item.is_file() else item.rmdir()
        (paths.root / folder).rmdir()
    (paths.root / STRANGER).unlink()

    remove_engine(paths, stored, [], ("node",))

    assert not paths.root.exists()
    assert paths.root.parent.is_dir()


def test_remove_engine_deletes_leftover_partial_downloads_of_manifest_targets(layout):
    paths, stored, _ = layout
    partial = write(paths.root / "ComfyUI/models/vae/pending.bin.part")
    staged = write(paths.root / "ComfyUI/models/vae/pending.bin.new")
    staged_partial = write(paths.root / "ComfyUI/models/vae/pending.bin.new.part")

    remove_engine(paths, stored, ["ComfyUI/models/vae/pending.bin"])

    assert not partial.exists()
    assert not staged.exists()
    assert not staged_partial.exists()


def test_remove_engine_deletes_the_staged_partial_of_an_owned_file(layout):
    paths, stored, _ = layout
    staged_partial = write(paths.root / (OWNED + ".new.part"))

    remove_engine(paths, stored, [])

    assert not staged_partial.exists()


def test_remove_engine_never_deletes_outside_the_root(layout):
    paths, _, _ = layout
    outside = write(paths.root.parent / "outside.bin")
    hostile = InstallState(downloaded={"../outside.bin": "", str(outside): "", OWNED: ""})

    remove_engine(paths, hostile, [])

    assert outside.is_file()
    assert not (paths.root / OWNED).exists()


def test_remove_engine_does_not_follow_a_link_out_of_an_engine_folder(layout, tmp_path):
    paths, stored, _ = layout
    precious = write(tmp_path / "precious" / "keep.txt")
    (paths.root / "venv" / "linked").symlink_to(precious.parent, target_is_directory=True)

    remove_engine(paths, stored, [])

    assert precious.is_file()
    assert not (paths.root / "venv").exists()


def test_remove_engine_deletes_a_folder_that_is_itself_a_link_without_touching_its_target(
    layout, tmp_path
):
    paths, stored, _ = layout
    precious = write(tmp_path / "precious" / "keep.txt")
    for item in sorted((paths.root / "cache").rglob("*"), reverse=True):
        item.unlink()
    (paths.root / "cache").rmdir()
    (paths.root / "cache").symlink_to(precious.parent, target_is_directory=True)

    remove_engine(paths, stored, [])

    assert precious.is_file()
    assert not os.path.lexists(paths.root / "cache")


class ScanProxy:
    def __init__(self, scan, marked: set[Path]) -> None:
        self._scan = scan
        self._marked = marked

    def __enter__(self):
        self._scan.__enter__()
        return self

    def __exit__(self, *arguments):
        return self._scan.__exit__(*arguments)

    def __iter__(self):
        return self

    def __next__(self):
        return EntryProxy(next(self._scan), self._marked)

    def close(self) -> None:
        self._scan.close()


class EntryProxy:
    def __init__(self, entry, marked: set[Path]) -> None:
        self._entry = entry
        self._marked = marked

    def __getattr__(self, name):
        return getattr(self._entry, name)

    def is_symlink(self) -> bool:
        return Path(self._entry.path) not in self._marked and self._entry.is_symlink()


@pytest.fixture
def junctions(monkeypatch):
    # Linux has no junctions: a symlink that every check reports as a Windows junction instead.
    marked: set[Path] = set()
    real_is_symlink = Path.is_symlink
    real_scandir = os.scandir
    real_rmdir = os.rmdir

    def rmdir(path, *arguments, **options):
        if Path(path) in marked:
            Path(path).unlink()
            return
        real_rmdir(path, *arguments, **options)

    monkeypatch.setattr(
        Path, "is_symlink", lambda self: self not in marked and real_is_symlink(self)
    )
    monkeypatch.setattr(Path, "is_junction", lambda self: self in marked)
    monkeypatch.setattr(
        os, "scandir", lambda *arguments: ScanProxy(real_scandir(*arguments), marked)
    )
    monkeypatch.setattr(os, "rmdir", rmdir)
    return marked


def test_remove_engine_does_not_follow_a_junction_out_of_an_engine_folder(
    layout, tmp_path, junctions
):
    paths, stored, _ = layout
    precious = write(tmp_path / "precious" / "keep.txt")
    link = paths.root / "venv" / "linked"
    link.symlink_to(precious.parent, target_is_directory=True)
    junctions.add(link)

    remove_engine(paths, stored, [])

    assert precious.is_file()
    assert not (paths.root / "venv").exists()


def test_remove_engine_does_not_follow_a_junction_out_of_the_engine_code(
    layout, tmp_path, junctions
):
    paths, stored, _ = layout
    precious = write(tmp_path / "precious" / "keep.txt")
    empty = tmp_path / "elsewhere"
    empty.mkdir()
    for target, name in ((precious.parent, "linked"), (empty, "empty")):
        link = paths.root / "ComfyUI" / "comfy" / name
        link.symlink_to(target, target_is_directory=True)
        junctions.add(link)

    remove_engine(paths, stored, [], ("node",))

    assert precious.is_file()
    assert empty.is_dir()
    assert not (paths.root / "ComfyUI/comfy").exists()


def test_remove_engine_removes_a_junction_folder_without_touching_its_target(
    layout, tmp_path, junctions
):
    paths, stored, _ = layout
    precious = write(tmp_path / "precious" / "keep.txt")
    for item in sorted((paths.root / "cache").rglob("*"), reverse=True):
        item.unlink()
    (paths.root / "cache").rmdir()
    (paths.root / "cache").symlink_to(precious.parent, target_is_directory=True)
    junctions.add(paths.root / "cache")

    report = remove_engine(paths, stored, [])

    assert precious.is_file()
    assert not os.path.lexists(paths.root / "cache")
    assert "cache" in report.removed


@pytest.mark.skipif(os.name != "nt", reason="directory junctions exist only on Windows")
def test_remove_engine_leaves_the_target_of_a_real_junction_alone(layout, tmp_path):
    _winapi = importlib.import_module("_winapi")
    paths, stored, _ = layout
    precious = write(tmp_path / "precious" / "keep.txt")
    _winapi.CreateJunction(str(precious.parent), str(paths.root / "venv" / "linked"))

    remove_engine(paths, stored, [])

    assert precious.is_file()
    assert not (paths.root / "venv").exists()


def test_remove_engine_clears_read_only_files_and_folders(layout):
    paths, stored, _ = layout
    locked = paths.root / "venv" / "locked"
    write(locked / "tool.exe")
    (locked / "tool.exe").chmod(stat.S_IREAD)
    locked.chmod(stat.S_IREAD | stat.S_IEXEC)

    remove_engine(paths, stored, [])

    assert not (paths.root / "venv").exists()


def test_remove_engine_twice_is_safe(layout):
    paths, stored, _ = layout
    remove_engine(paths, stored, [])

    report = remove_engine(paths, InstallState(), [])

    assert report.removed == ()


def test_remove_engine_refuses_a_folder_without_a_parent():
    with pytest.raises(ValueError, match="root"):
        remove_engine(EnginePaths(Path("/")), InstallState(), [])


class Recorder:
    def __init__(self, events: list[str], name: str, root: Path) -> None:
        self.events = events
        self.name = name
        self.root = root
        self.running_flag = True

    def stop(self) -> None:
        self.events.append(f"{self.name}:{(self.root / 'venv').exists()}")
        self.running_flag = False

    def running(self) -> bool:
        return self.running_flag

    def alive(self) -> bool:
        return False

    def snapshot(self):
        return QueueState(running=self.running_flag)


@pytest.fixture
def registered(layout, registered):
    return layout[0]


def test_remove_engine_stops_engine_and_downloads_first(registered, monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(state, "background", Recorder(events, "downloads", registered.root))
    monkeypatch.setattr(state, "session", Recorder(events, "engine", registered.root))

    result = bpy.ops.wf_create.remove_engine("EXEC_DEFAULT")

    assert result == {"FINISHED"}
    assert events == ["downloads:True", "engine:True"]
    assert not (registered.root / "venv").exists()
    assert state.background is None


def test_summary_names_what_was_removed_and_what_was_kept():
    report = RemovalReport(("venv", "tools"), ("input/a.png", "input/b.png"))

    text = summary(report)

    assert "2 item(s) deleted" in text
    assert "Kept 2" in text
    assert "input/a.png" in text


def test_summary_of_a_clean_removal_mentions_nothing_kept():
    assert "Kept" not in summary(RemovalReport(("venv",), ()))


def test_remove_engine_is_unavailable_while_a_task_runs(registered, monkeypatch):
    class Busy:
        def snapshot(self):
            return QueueState(running=True)

        def start(self, *arguments, **options):
            return False

        def abort(self) -> None:
            return None

        def join(self, timeout: float) -> None:
            return None

    monkeypatch.setattr(state, "job", Busy())

    assert not bpy.ops.wf_create.remove_engine.poll()


def test_remove_engine_asks_for_confirmation_before_it_deletes():
    assert "invoke" in vars(WF_CREATE_OT_remove_engine)


def test_remove_engine_refuses_while_the_downloads_are_still_stopping(registered, monkeypatch):
    class Stubborn(Recorder):
        def alive(self) -> bool:
            return True

    events: list[str] = []
    monkeypatch.setattr(state, "background", Stubborn(events, "downloads", registered.root))

    with pytest.raises(RuntimeError, match="Still stopping downloads"):
        bpy.ops.wf_create.remove_engine("EXEC_DEFAULT")

    assert (registered.root / "venv").exists()
    assert state.background is not None


def test_windows_removal_uses_extended_length_paths():
    long = extended_path(PureWindowsPath(r"C:\Users\me\AppData\Local\WorkFlow\Engine"))

    assert str(long) == "\\\\?\\C:\\Users\\me\\AppData\\Local\\WorkFlow\\Engine"
    assert extended_path(long) == long


def test_remove_engine_does_not_resolve_the_real_path_of_every_file_it_deletes(layout, monkeypatch):
    paths, stored, _ = layout
    for number in range(20):
        write(paths.root / "venv" / "lib" / f"module{number}.py")
        write(paths.root / "ComfyUI" / "comfy" / f"file{number}.py")
    resolved: list[str] = []
    real_realpath = os.path.realpath

    def watched(path, *arguments, **options):
        resolved.append(os.fspath(path))
        return real_realpath(path, *arguments, **options)

    monkeypatch.setattr(os.path, "realpath", watched)

    remove_engine(paths, stored, [])

    inside = [
        text
        for text in resolved
        if os.sep + "venv" in text or str(Path("ComfyUI") / "comfy") in text
    ]
    assert inside == []
    assert not (paths.root / "venv").exists()
    assert not (paths.root / "ComfyUI" / "comfy").exists()


def test_discard_background_forgets_the_finished_queue(registered, monkeypatch):
    monkeypatch.setattr(state, "background", object())

    state.discard_background()

    assert state.background is None
