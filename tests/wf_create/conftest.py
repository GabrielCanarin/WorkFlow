import contextlib
import functools
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fake_comfy import FakeComfy
from quad_doubles import script_engine

import wf_create
from wf_create import state
from wf_create.core import quads as quad_numbers
from wf_create.core.engine_cli import EnginePaths
from wf_create.runtime import shape_run


@pytest.fixture(autouse=True)
def engine_home(tmp_path, monkeypatch) -> Path:
    home = tmp_path / "data"
    monkeypatch.setenv("XDG_DATA_HOME", str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(home))
    return home


@pytest.fixture
def few_dense_quads(monkeypatch) -> None:
    # Small shapes need no more, and the steps take seconds instead of a minute.
    monkeypatch.setattr(quad_numbers, "_DENSE", 1_000)
    monkeypatch.setattr(shape_run, "_PLAIN", 1_000)


@pytest.fixture
def registered() -> Iterator[Path]:
    wf_create.register()
    yield state.engine_root()
    wf_create.unregister()


@pytest.fixture
def paths() -> EnginePaths:
    engine = state.engine_paths()
    engine.root.mkdir(parents=True)
    return engine


class FileServer:
    def __init__(self) -> None:
        self.routes: dict[str, tuple[bytes, bool, int]] = {}
        self.requests: list[dict[str, str | None]] = []
        self.base = ""

    def add(self, path: str, data: bytes, honor_range: bool = True, missing: int = 0) -> str:
        self.routes[path] = (data, honor_range, missing)
        return self.base + path


@pytest.fixture
def file_server(monkeypatch):
    server = FileServer()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            server.requests.append({"Range": self.headers.get("Range")})
            route = server.routes.get(self.path)
            if route is None:
                self.send_error(404)
                return

            data, honor_range, missing = route
            start = 0
            header = self.headers.get("Range")
            if header and honor_range:
                start = int(header.removeprefix("bytes=").removesuffix("-"))
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(data) - start + missing))
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(data[start:])
                if missing:
                    self.close_connection = True

        def log_message(self, format: str, *args: object) -> None:
            return None

    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.base = f"http://127.0.0.1:{httpd.server_address[1]}"
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    yield server
    httpd.shutdown()
    httpd.server_close()
    thread.join()


@pytest.fixture
def fake_comfy(tmp_path) -> Iterator[FakeComfy]:
    fake = FakeComfy(tmp_path / "output")
    fake.output_root.mkdir()
    fake.start()
    yield fake
    fake.stop()


@pytest.fixture
def scripted_engine(tmp_path):
    return functools.partial(script_engine, tmp_path / "files")
