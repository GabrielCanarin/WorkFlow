# Minimal RFC 6455 client for ComfyUI progress events: text frames only, pings answered,
# binary preview frames skipped.
import base64
import contextlib
import hashlib
import json
import os
import socket
import struct
import time
from collections import deque
from collections.abc import Iterator
from urllib.parse import quote

CONTINUATION, TEXT, BINARY, CLOSE, PING, PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
_DATA_OPCODES = {CONTINUATION, TEXT, BINARY}
_CONTROL_OPCODES = {CLOSE, PING, PONG}
_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_HEAD = 64 * 1024
_MAX_MESSAGE = 64 * 1024 * 1024
_MAX_CONTROL = 125
_CHUNK = 64 * 1024
_SEND_TIMEOUT_SECONDS = 5.0
_NORMAL_CLOSURE = 1000


class WebSocketError(ConnectionError):
    pass


def encode_frame(opcode: int, payload: bytes, mask: bytes | None = None, fin: bool = True) -> bytes:
    first = (0x80 if fin else 0) | opcode
    mask_bit = 0x80 if mask is not None else 0
    size = len(payload)
    if size < 126:
        header = struct.pack("!BB", first, mask_bit | size)
    elif size < 1 << 16:
        header = struct.pack("!BBH", first, mask_bit | 126, size)
    else:
        header = struct.pack("!BBQ", first, mask_bit | 127, size)
    if mask is None:
        return header + payload
    return header + mask + _apply_mask(payload, mask)


def _apply_mask(payload: bytes, mask: bytes) -> bytes:
    # One big-integer XOR instead of a per-byte loop keeps large frames fast.
    size = len(payload)
    key = (mask * (size // 4 + 1))[:size]
    return (int.from_bytes(payload) ^ int.from_bytes(key)).to_bytes(size)


class FrameParser:
    def __init__(self) -> None:
        self._buffer = bytearray()
        self._fragments = bytearray()
        self._fragment_opcode: int | None = None

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        self._buffer += data
        messages: list[tuple[int, bytes]] = []
        while (frame := self._next_frame()) is not None:
            message = self._assemble(*frame)
            if message is not None:
                messages.append(message)
        return messages

    def _next_frame(self) -> tuple[bool, int, bytes] | None:
        buffer = self._buffer
        if len(buffer) < 2:
            return None
        first, second = buffer[0], buffer[1]
        if first & 0x70:
            raise WebSocketError(f"Unexpected reserved bits in frame byte {first:#04x}.")
        size, offset = second & 0x7F, 2
        if size == 126:
            if len(buffer) < 4:
                return None
            size, offset = struct.unpack_from("!H", buffer, 2)[0], 4
        elif size == 127:
            if len(buffer) < 10:
                return None
            size, offset = struct.unpack_from("!Q", buffer, 2)[0], 10
        if size > _MAX_MESSAGE:
            raise WebSocketError(f"Frame of {size} bytes is larger than {_MAX_MESSAGE}.")
        mask = b""
        if second & 0x80:
            if len(buffer) < offset + 4:
                return None
            mask = bytes(buffer[offset : offset + 4])
            offset += 4
        if len(buffer) < offset + size:
            return None
        payload = bytes(buffer[offset : offset + size])
        del buffer[: offset + size]
        if mask:
            payload = _apply_mask(payload, mask)
        return bool(first & 0x80), first & 0x0F, payload

    def _assemble(self, fin: bool, opcode: int, payload: bytes) -> tuple[int, bytes] | None:
        if opcode in _CONTROL_OPCODES:
            if not fin or len(payload) > _MAX_CONTROL:
                raise WebSocketError(f"Invalid control frame with opcode {opcode:#x}.")
            return opcode, payload
        if opcode not in _DATA_OPCODES:
            raise WebSocketError(f"Unknown frame opcode {opcode:#x}.")
        if opcode == CONTINUATION and self._fragment_opcode is None:
            raise WebSocketError("Received a continuation frame without a message start.")
        if opcode != CONTINUATION:
            if self._fragment_opcode is not None:
                raise WebSocketError("A new message started inside a fragmented one.")
            self._fragment_opcode = opcode
        self._fragments += payload
        if len(self._fragments) > _MAX_MESSAGE:
            raise WebSocketError(f"Message larger than {_MAX_MESSAGE} bytes.")
        if not fin:
            return None
        message = (self._fragment_opcode, bytes(self._fragments))
        self._fragment_opcode, self._fragments = None, bytearray()
        return message


class ProgressSocket:
    def __init__(self, connection: socket.socket) -> None:
        self._connection = connection
        self._parser = FrameParser()
        self._pending: deque[dict] = deque()
        self._closed = False

    @classmethod
    def connect(cls, port: int, client_id: str, timeout: float = 5.0) -> "ProgressSocket":
        key = base64.b64encode(os.urandom(16)).decode()
        request = (
            f"GET /ws?clientId={quote(client_id)} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            "Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        connection = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        try:
            connection.sendall(request.encode())
            head, rest = _read_head(connection)
            _check_handshake(head, key)
            progress = cls(connection)
            progress._receive(rest)
        except OSError:
            connection.close()
            raise
        return progress

    def events(self, timeout: float) -> Iterator[dict]:
        deadline = time.monotonic() + timeout
        while True:
            while self._pending:
                yield self._pending.popleft()
            if self._closed:
                raise WebSocketError("The engine closed the progress connection.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._connection.settimeout(remaining)
            try:
                data = self._connection.recv(_CHUNK)
            except TimeoutError:
                return
            except OSError as error:
                self._shutdown()
                raise WebSocketError(f"The progress connection failed: {error}") from error
            if not data:
                self._shutdown()
                raise WebSocketError("The engine closed the progress connection.")
            self._receive(data)

    def close(self) -> None:
        if self._closed:
            return
        with contextlib.suppress(OSError):
            self._send(CLOSE, struct.pack("!H", _NORMAL_CLOSURE))
        self._shutdown()

    def _receive(self, data: bytes) -> None:
        for opcode, payload in self._parser.feed(data):
            if opcode == TEXT:
                self._queue_event(payload)
            elif opcode == PING:
                self._send(PONG, payload)
            elif opcode == CLOSE:
                with contextlib.suppress(OSError):
                    self._send(CLOSE, payload[:2])
                self._shutdown()
                return

    def _queue_event(self, payload: bytes) -> None:
        try:
            message = json.loads(payload)
        except ValueError:
            return
        if isinstance(message, dict):
            self._pending.append(message)

    def _send(self, opcode: int, payload: bytes) -> None:
        self._connection.settimeout(_SEND_TIMEOUT_SECONDS)
        self._connection.sendall(encode_frame(opcode, payload, os.urandom(4)))

    def _shutdown(self) -> None:
        self._closed = True
        with contextlib.suppress(OSError):
            self._connection.close()


def _read_head(connection: socket.socket) -> tuple[bytes, bytes]:
    data = b""
    while b"\r\n\r\n" not in data:
        if len(data) > _MAX_HEAD:
            raise WebSocketError("The engine sent an oversized handshake.")
        chunk = connection.recv(_CHUNK)
        if not chunk:
            raise WebSocketError("The engine closed the connection during the handshake.")
        data += chunk
    head, _, rest = data.partition(b"\r\n\r\n")
    return head, rest


def _check_handshake(head: bytes, key: str) -> None:
    status, *lines = head.decode("latin-1").split("\r\n")
    parts = status.split()
    if len(parts) < 2 or parts[1] != "101":
        raise WebSocketError(f"The engine refused the progress connection: {status!r}.")
    headers = {}
    for line in lines:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    expected = base64.b64encode(hashlib.sha1(key.encode() + _GUID).digest()).decode()
    accept = headers.get("sec-websocket-accept")
    if accept != expected:
        raise WebSocketError(f"The engine sent a wrong Sec-WebSocket-Accept: {accept!r}.")
