# In-process stand-in for the ComfyUI HTTP and WebSocket API, scripted per test.
import base64
import contextlib
import hashlib
import json
import socket
import struct
import threading
from collections.abc import Callable
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
PROMPT_ID = "prompt-1"
TEXT, CONTINUATION, BINARY, CLOSE, PING, PONG = 0x1, 0x0, 0x2, 0x8, 0x9, 0xA


def frame(opcode: int, payload: bytes, fin: bool = True) -> bytes:
    first = bytes([(0x80 if fin else 0) | opcode])
    size = len(payload)
    if size < 126:
        return first + bytes([size]) + payload
    if size < 65536:
        return first + bytes([126]) + struct.pack("!H", size) + payload
    return first + bytes([127]) + struct.pack("!Q", size) + payload


def event(kind: str, **data: object) -> dict:
    return {"type": kind, "data": data}


def output(filename: str, subfolder: str = "") -> dict:
    return {"filename": filename, "subfolder": subfolder, "type": "output"}


def _receive_exactly(connection: socket.socket, size: int) -> bytes:
    data = b""
    while len(data) < size:
        chunk = connection.recv(size - len(data))
        if not chunk:
            raise ConnectionError("client went away")
        data += chunk
    return data


def read_client_frame(connection: socket.socket) -> tuple[int, bytes, bool]:
    first, second = _receive_exactly(connection, 2)
    size = second & 0x7F
    if size == 126:
        size = struct.unpack("!H", _receive_exactly(connection, 2))[0]
    elif size == 127:
        size = struct.unpack("!Q", _receive_exactly(connection, 8))[0]
    masked = bool(second & 0x80)
    mask = _receive_exactly(connection, 4) if masked else b"\0\0\0\0"
    payload = bytes(
        byte ^ mask[index % 4] for index, byte in enumerate(_receive_exactly(connection, size))
    )
    return first & 0x0F, payload, masked


class FakeComfy:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root
        self.script: list[dict | bytes] = []
        self.after_script = "finish"
        self.history_entry: dict | None = None
        # One entry per queued prompt, in order, for runs that queue several graphs.
        self.history_entries: list[dict] = []
        # Builds the entry from the last queued graph, for runs whose graphs depend on answers.
        self.respond: Callable[[dict[str, dict]], dict] | None = None
        self.history_misses = 0
        self.refuse_socket = False
        self.bad_accept = False
        self.prompt_error: dict | None = None
        self.uploads: list[dict] = []
        self.prompts: list[dict] = []
        self.client_ids: list[str] = []
        self.interrupts = 0
        self.interrupted: list[dict] = []
        self.deleted: list[str] = []
        self.frees: list[tuple[int, dict]] = []
        self.history_requests = 0
        self.pongs: list[bytes] = []
        self.unmasked_client_frames = 0
        self.socket_closed = threading.Event()
        self.queued = threading.Event()
        self.finished = threading.Event()
        self.stopping = threading.Event()
        self.port = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def write_output(self, filename: str, data: bytes = b"data", subfolder: str = "") -> dict:
        path = self.output_root / subfolder / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return output(filename, subfolder)

    def start(self) -> None:
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self.stopping.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join()

    def _queue(self, body: dict) -> tuple[int, dict]:
        self.prompts.append(body)
        if self.prompt_error is not None:
            return 400, self.prompt_error
        if self.after_script == "finish":
            self.finished.set()
        self.queued.set()
        return 200, {"prompt_id": PROMPT_ID, "number": 0, "node_errors": {}}

    def _history(self, prompt_id: str) -> dict:
        self.history_requests += 1
        ready = self.finished.is_set() and self.history_requests > self.history_misses
        entry = self.history_entry
        if self.history_entries:
            entry = self.history_entries[min(len(self.prompts), len(self.history_entries)) - 1]
        if self.respond is not None and self.prompts:
            entry = self.respond(self.prompts[-1]["prompt"])
        if not ready or entry is None or prompt_id != PROMPT_ID:
            return {}
        return {PROMPT_ID: entry}

    def _upload(self, content_type: str, body: bytes) -> dict:
        message = BytesParser(policy=default).parsebytes(
            b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
        )
        fields: dict[str, str] = {}
        record: dict = {"fields": fields}
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            data = part.get_payload(decode=True)
            if name == "image":
                record["filename"], record["data"] = part.get_filename(), data
            else:
                fields[name] = data.decode()
        self.uploads.append(record)
        return {
            "name": record["filename"],
            "subfolder": fields.get("subfolder", ""),
            "type": "input",
        }

    def _serve_socket(self, handler: BaseHTTPRequestHandler) -> None:
        key = handler.headers.get("Sec-WebSocket-Key", "")
        accept = base64.b64encode(hashlib.sha1(key.encode() + GUID).digest()).decode()
        if self.bad_accept:
            accept = base64.b64encode(b"wrong").decode()
        handler.wfile.write(
            b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
            b"Connection: Upgrade\r\nSec-WebSocket-Accept: " + accept.encode() + b"\r\n\r\n"
        )
        handler.wfile.flush()
        connection = handler.connection
        with contextlib.suppress(OSError):
            connection.sendall(frame(TEXT, json.dumps(event("status", sid="s")).encode()))
            while not self.queued.wait(0.05):
                if self.stopping.is_set():
                    return
            for item in self.script:
                raw = frame(TEXT, json.dumps(item).encode()) if isinstance(item, dict) else item
                connection.sendall(raw)
            if self.after_script == "drop":
                connection.shutdown(socket.SHUT_RDWR)
                self.finished.set()
                return
            self._read_client(connection)

    def _read_client(self, connection: socket.socket) -> None:
        connection.settimeout(0.05)
        while not self.stopping.is_set():
            try:
                opcode, payload, masked = read_client_frame(connection)
            except TimeoutError:
                continue
            self.unmasked_client_frames += 0 if masked else 1
            if opcode == PONG:
                self.pongs.append(payload)
            elif opcode == CLOSE:
                self.socket_closed.set()
                connection.sendall(frame(CLOSE, payload))
                return

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                url = urlparse(self.path)
                if url.path == "/ws":
                    fake.client_ids.extend(parse_qs(url.query).get("clientId", []))
                    if fake.refuse_socket:
                        self.send_error(404)
                        return
                    self.close_connection = True
                    fake._serve_socket(self)
                elif url.path.startswith("/history/"):
                    self._reply(200, fake._history(url.path.removeprefix("/history/")))
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path == "/prompt":
                    self._reply(*fake._queue(json.loads(body)))
                elif self.path == "/upload/image":
                    self._reply(200, fake._upload(self.headers["Content-Type"], body))
                elif self.path == "/interrupt":
                    fake.interrupts += 1
                    fake.interrupted.append(json.loads(body or b"{}"))
                    self._reply(200, {})
                elif self.path == "/free":
                    fake.frees.append((len(fake.prompts), json.loads(body)))
                    self._reply(200, {})
                elif self.path == "/queue":
                    fake.deleted.extend(json.loads(body).get("delete", []))
                    self._reply(200, {})
                else:
                    self.send_error(404)

            def _reply(self, status: int, payload: dict) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:
                return None

        return Handler
