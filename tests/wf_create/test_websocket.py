import base64
import hashlib
import re
import socket
import struct
import threading

import pytest
from fake_comfy import BINARY, CONTINUATION, GUID, PING, TEXT, event, frame

from wf_create.runtime.websocket import (
    FrameParser,
    ProgressSocket,
    WebSocketError,
    encode_frame,
)

MASK = b"\x01\x02\x03\x04"


def feed_bytewise(parser: FrameParser, data: bytes) -> list[tuple[int, bytes]]:
    messages: list[tuple[int, bytes]] = []
    for index in range(len(data)):
        messages.extend(parser.feed(data[index : index + 1]))
    return messages


def collect(socket: ProgressSocket, count: int) -> list[dict]:
    seen: list[dict] = []
    for _ in range(40):
        seen.extend(socket.events(0.05))
        if len(seen) >= count:
            break
    return seen


def test_websocket_reads_fragmented_and_masked_frames():
    data = (
        encode_frame(TEXT, b'{"type": ', MASK, fin=False)
        + encode_frame(PING, b"hi", MASK)
        + encode_frame(CONTINUATION, b'"done"}', MASK)
    )

    messages = feed_bytewise(FrameParser(), data)

    assert messages == [(PING, b"hi"), (TEXT, b'{"type": "done"}')]


@pytest.mark.parametrize("size", [125, 126, 65535, 65536, 200_000])
def test_websocket_reads_every_length_encoding(size):
    payload = bytes(index % 251 for index in range(size))

    messages = FrameParser().feed(frame(BINARY, payload))

    assert messages == [(BINARY, payload)]


def test_encode_frame_masks_the_payload_and_uses_long_lengths():
    payload = b"x" * 70_000

    data = encode_frame(TEXT, payload, MASK)

    assert data[1] == 0x80 | 127
    assert struct.unpack("!Q", data[2:10])[0] == 70_000
    assert data[10:14] == MASK
    assert data[14:18] == bytes(byte ^ key for byte, key in zip(b"xxxx", MASK, strict=True))


def test_websocket_rejects_a_continuation_without_a_start():
    with pytest.raises(WebSocketError, match="continuation"):
        FrameParser().feed(frame(CONTINUATION, b"orphan"))


def test_progress_socket_yields_text_events_and_skips_previews(fake_comfy):
    fake_comfy.script = [
        frame(BINARY, b"\x89PNG preview"),
        frame(TEXT, b'{"type": "progress",', fin=False),
        frame(CONTINUATION, b' "data": {"value": 1}}'),
        event("executing", node="3"),
    ]
    socket = ProgressSocket.connect(fake_comfy.port, "client-a")
    fake_comfy.queued.set()

    seen = collect(socket, 3)
    socket.close()

    assert [item["type"] for item in seen] == ["status", "progress", "executing"]
    assert seen[1]["data"] == {"value": 1}
    assert fake_comfy.client_ids == ["client-a"]


def test_progress_socket_answers_ping_and_closes_cleanly(fake_comfy):
    fake_comfy.script = [frame(PING, b"are you there"), event("executing", node="1")]
    socket = ProgressSocket.connect(fake_comfy.port, "client-a")
    fake_comfy.queued.set()

    collect(socket, 2)
    socket.close()

    assert fake_comfy.socket_closed.wait(2.0)
    assert fake_comfy.pongs == [b"are you there"]
    assert fake_comfy.unmasked_client_frames == 0


def test_progress_socket_returns_when_nothing_arrives_in_time(fake_comfy):
    socket = ProgressSocket.connect(fake_comfy.port, "client-a")

    first = list(socket.events(0.2))
    second = list(socket.events(0.05))
    socket.close()

    assert [item["type"] for item in first] == ["status"]
    assert second == []


def test_progress_socket_raises_when_the_engine_drops_the_connection(fake_comfy):
    fake_comfy.after_script = "drop"
    fake_comfy.script = [event("executing", node="1")]
    socket = ProgressSocket.connect(fake_comfy.port, "client-a")
    fake_comfy.queued.set()

    with pytest.raises(WebSocketError, match="closed"):
        collect(socket, 99)
    socket.close()


def test_progress_socket_rejects_a_wrong_accept_key(fake_comfy):
    fake_comfy.bad_accept = True

    with pytest.raises(WebSocketError, match="Accept"):
        ProgressSocket.connect(fake_comfy.port, "client-a")


def test_progress_socket_reports_a_refused_upgrade(fake_comfy):
    fake_comfy.refuse_socket = True

    with pytest.raises(WebSocketError, match="404"):
        ProgressSocket.connect(fake_comfy.port, "client-a")


def test_progress_socket_skips_text_that_is_not_json(fake_comfy):
    fake_comfy.script = [frame(TEXT, b"not json"), event("executing", node="1")]
    socket = ProgressSocket.connect(fake_comfy.port, "client-a")
    fake_comfy.queued.set()

    seen = collect(socket, 2)
    socket.close()

    assert [item["type"] for item in seen] == ["status", "executing"]


def serve_one_handshake(listener: socket.socket, extra: bytes, closed: threading.Event) -> None:
    connection, _ = listener.accept()
    with connection:
        connection.settimeout(5.0)
        request = b""
        while b"\r\n\r\n" not in request:
            request += connection.recv(4096)
        key = re.search(rb"Sec-WebSocket-Key: (\S+)", request)[1]
        accept = base64.b64encode(hashlib.sha1(key + GUID).digest())
        connection.sendall(
            b"HTTP/1.1 101 Switching Protocols\r\nSec-WebSocket-Accept: "
            + accept
            + b"\r\n\r\n"
            + extra
        )
        if connection.recv(1) == b"":
            closed.set()


def test_progress_socket_closes_the_connection_when_the_first_frame_is_broken():
    closed = threading.Event()
    with socket.create_server(("127.0.0.1", 0)) as listener:
        server = threading.Thread(
            target=serve_one_handshake, args=(listener, b"\xf1\x00", closed), daemon=True
        )
        server.start()

        with pytest.raises(WebSocketError, match="reserved") as raised:
            ProgressSocket.connect(listener.getsockname()[1], "client-a")

        assert closed.wait(5.0)
        assert raised.value is not None
        server.join(5.0)
