"""Managed embedding fixture: controlled valid and malformed results."""
import argparse
import json
import pathlib
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--runner")
parser.add_argument("--published", type=int)
parser.add_argument("--host")
parser.add_argument("--stopped-file", type=pathlib.Path)
args, _ = parser.parse_known_args()
if args.runner == "pooling":
    # vLLM refuses anything between "serve" and the model.
    assert not sys.argv[sys.argv.index("serve") + 1].startswith("-")
    assert args.published == args.port and args.host == "0.0.0.0"
if args.stopped_file:
    def stop(*_):
        args.stopped_file.touch()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
busy = threading.Event()
# A request for ["hold"] stays in flight until GET /release.
released = threading.Event()


class Handler(BaseHTTPRequestHandler):
    def send(self, body):
        encoded = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path == "/release":
            released.set()
        self.send({"busy": busy.is_set()})

    def do_POST(self):
        assert self.path == "/v1/embeddings"
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if args.runner == "pooling":  # as vLLM
            assert data["truncate_prompt_tokens"] == 512
            assert data["priority"] == len(data["input"])
        busy.set()
        if data["input"] == ["hold"]:
            released.wait(120)
        else:
            time.sleep(.3)
        rows = []
        for i, text in enumerate(data["input"]):
            vector = [0.] * (3 if text == "bad-dimension" else 1024)
            vector[i] = 2. if text == "bad-norm" else 1.
            rows.append({"index": 10 if text == "bad-index" else i, "embedding": vector})
        self.send({"data": rows})
        busy.clear()

    def log_message(self, *_):
        pass


ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
