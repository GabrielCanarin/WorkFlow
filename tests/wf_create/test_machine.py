from pathlib import Path

from wf_create.core.profiles import Gpu
from wf_create.runtime import gpu, machine


def test_describe_machine_reads_ram_and_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "query_gpus", lambda: [Gpu("RTX 4090", 24576, "581.15")])

    described = machine.describe_machine(tmp_path / "not" / "created" / "yet")

    assert described.ram_mib > 0
    assert described.free_disk_mib > 0
    assert described.system
    assert described.gpus == (Gpu("RTX 4090", 24576, "581.15"),)
    assert not (tmp_path / "not").exists()


def test_describe_machine_measures_the_disk_of_the_nearest_existing_parent(tmp_path, monkeypatch):
    seen: list[Path] = []

    def usage(path: Path):
        seen.append(Path(path))
        return type("Usage", (), {"free": 50 * 1024**3})()

    monkeypatch.setattr(machine.shutil, "disk_usage", usage)
    monkeypatch.setattr(gpu, "query_gpus", lambda: [])

    described = machine.describe_machine(tmp_path / "a" / "b")

    assert seen == [tmp_path]
    assert described.free_disk_mib == 50 * 1024


def test_windows_11_is_detected_from_the_build_number(monkeypatch):
    monkeypatch.setattr(machine.platform, "system", lambda: "Windows")
    monkeypatch.setattr(machine.platform, "release", lambda: "10")
    monkeypatch.setattr(machine, "_windows_build", lambda: 22631)

    assert machine.os_release() == ("Windows", "11")


def test_windows_10_keeps_its_release_below_build_22000(monkeypatch):
    monkeypatch.setattr(machine.platform, "system", lambda: "Windows")
    monkeypatch.setattr(machine.platform, "release", lambda: "10")
    monkeypatch.setattr(machine, "_windows_build", lambda: 19045)

    assert machine.os_release() == ("Windows", "10")


def test_list_drives_returns_free_space():
    drives = machine.list_drives()

    assert drives
    assert all(isinstance(path, Path) and free > 0 for path, free in drives)
    assert len({path for path, _ in drives}) == len(drives)


def test_nearest_existing_stops_at_the_filesystem_root(monkeypatch):
    calls: list[Path] = []

    def never_exists(self: Path) -> bool:
        calls.append(self)
        assert len(calls) < 50, "walked past the root"
        return False

    monkeypatch.setattr(Path, "exists", never_exists)

    assert machine.nearest_existing(Path("/a/b")) == Path("/")


def test_list_drives_skips_a_drive_that_cannot_be_read(monkeypatch):
    real_usage = machine.shutil.disk_usage

    def usage(path):
        if Path(path) == Path("/"):
            raise OSError("not ready")
        return real_usage(path)

    monkeypatch.setattr(machine, "_posix_roots", lambda: [Path("/"), Path("/tmp")])
    monkeypatch.setattr(machine.shutil, "disk_usage", usage)

    assert [root for root, _ in machine.list_drives()] == [Path("/tmp")]
