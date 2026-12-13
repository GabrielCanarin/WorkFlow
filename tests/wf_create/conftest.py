import contextlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import wf_create


@pytest.fixture(scope="session")
def addon():
    wf_create.register()
    yield wf_create
    wf_create.unregister()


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
