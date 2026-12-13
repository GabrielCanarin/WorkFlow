# Stand-in for ComfyUI used only by the engine session tests.
import json
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def main() -> None:
    port, folder, delay, mode = int(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    if mode == "exit":
        print("fake engine failing on purpose", file=sys.stderr)
        sys.exit(3)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    (folder / "child.pid").write_text(str(child.pid))
    (folder / "engine.pid").write_text(str(os.getpid()))
    time.sleep(delay)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._reply(b'{"system": {}}')

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            with (folder / "free.log").open("ab") as record:
                record.write(self.path.encode() + b" " + body + b"\n")
            self._reply(json.dumps({}).encode())

        def _reply(self, payload: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            pass

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


main()
