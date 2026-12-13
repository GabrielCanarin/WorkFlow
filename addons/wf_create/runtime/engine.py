# Starts, probes and stops the private ComfyUI process, killing its whole process tree.
import json
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import IO

from .fetch import Cancelled
from .processes import clean_environment, kill_tree, process_options

_POLL_SECONDS = 0.25
_REQUEST_TIMEOUT_SECONDS = 5
# Engine traffic is local; a system proxy would send it away from 127.0.0.1.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class EngineError(RuntimeError):
    pass


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class EngineSession:
    def __init__(
        self,
        command: Callable[[int], list[str]],
        cwd: Path,
        log: Path,
        startup_timeout: float = 300.0,
    ) -> None:
        self._command = command
        self._cwd = cwd
        self._log = log
        self._startup_timeout = startup_timeout
        self._process: subprocess.Popen[bytes] | None = None
        self._log_file: IO[bytes] | None = None
        self.port: int | None = None
        self.extra_models: Path | None = None
        self._state = threading.RLock()
        self._starting = threading.Lock()

    def relocate(self, command: Callable[[int], list[str]], cwd: Path, log: Path) -> None:
        with self._state:
            self._command = command
            self._cwd = cwd
            self._log = log

    def start(self, cancelled: Cancelled) -> int:
        with self._starting:
            with self._state:
                if self._process is not None and self._process.poll() is None and self.port:
                    return self.port
                self._release()
                port = free_port()
                process = self._spawn(port)
                self._process, self.port = process, port
            self._wait_until_ready(process, port, cancelled)
            return port

    def running(self) -> bool:
        with self._state:
            return self._process is not None and self._process.poll() is None

    def alive(self) -> bool:
        with self._state:
            process, port = self._process, self.port
        if process is None or port is None or process.poll() is not None:
            return False
        try:
            self._request(port, "/system_stats")
        except (urllib.error.URLError, OSError, ValueError):
            return False
        return True

    def idle(self) -> bool:
        with self._state:
            port = self.port
        if not self.running() or port is None:
            return True
        try:
            queue = json.loads(self._request(port, "/queue"))
            return not queue["queue_running"] and not queue["queue_pending"]
        except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError):
            # An engine that cannot say it is idle is treated as busy.
            return False

    def free_memory(self) -> None:
        with self._state:
            port = self.port
        if port is None:
            raise EngineError("The engine is not running.")
        body = json.dumps({"unload_models": True, "free_memory": True}).encode()
        try:
            self._request(port, "/free", body)
        except (urllib.error.URLError, OSError) as error:
            raise EngineError(
                f"The engine did not accept the free-memory request: {error}"
            ) from error

    def stop(self) -> None:
        with self._state:
            process = self._process
            if process is not None:
                kill_tree(process)
            self._release()

    def _spawn(self, port: int) -> subprocess.Popen[bytes]:
        self._log.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self._log.open("ab")
        try:
            return subprocess.Popen(
                self._command(port),
                cwd=self._cwd,
                env=clean_environment(),
                stdin=subprocess.DEVNULL,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                **process_options(),
            )
        except OSError as error:
            self._release()
            raise EngineError(f"Cannot start the engine: {error}") from error

    def _wait_until_ready(
        self, process: subprocess.Popen[bytes], port: int, cancelled: Cancelled
    ) -> None:
        deadline = time.monotonic() + self._startup_timeout
        while True:
            if cancelled() or self._superseded(process):
                self._stop_if_current(process)
                raise EngineError("Engine start cancelled.")
            if process.poll() is not None:
                self._stop_if_current(process)
                raise EngineError(
                    f"The engine exited with code {process.returncode} while starting. "
                    f"See the log at {self._log}."
                )
            try:
                self._request(port, "/system_stats")
                return
            except (urllib.error.URLError, OSError, ValueError):
                pass
            if time.monotonic() >= deadline:
                self._stop_if_current(process)
                raise EngineError(
                    f"The engine did not answer within {self._startup_timeout:g} seconds. "
                    f"See the log at {self._log}."
                )
            time.sleep(_POLL_SECONDS)

    def _superseded(self, process: subprocess.Popen[bytes]) -> bool:
        with self._state:
            return self._process is not process

    def _stop_if_current(self, process: subprocess.Popen[bytes]) -> None:
        with self._state:
            if self._process is process:
                self.stop()
            else:
                kill_tree(process)

    def _release(self) -> None:
        self._process = None
        self.port = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    @staticmethod
    def _request(port: int, path: str, body: bytes | None = None) -> bytes:
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body)
        if body is not None:
            request.add_header("Content-Type", "application/json")
        with _OPENER.open(request, timeout=_REQUEST_TIMEOUT_SECONDS) as response:
            return response.read()
