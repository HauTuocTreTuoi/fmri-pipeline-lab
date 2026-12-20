"""Local-only browser interface for fMRI Pipeline Lab."""
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import json
import os
import re
import secrets
import subprocess
import sys
import webbrowser

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab.config import ROOT, RUNS, discover, read, write, validate

PUBLIC = {"index.html":"text/html", "lab.css":"text/css",
          "archive.js":"text/javascript", "lab.js":"text/javascript", "mark.svg":"image/svg+xml"}
IDENTIFIER = r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}"


class LocalLab(HTTPServer):
    child = None
    active = None

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Request)
        self.host = "127.0.0.1:" + str(self.server_port)
        self.url = "http://" + self.host
        RUNS.mkdir(exist_ok=True)
        self.data = discover()

    def snapshot(self):
        if self.child and self.child.poll() is not None:
            path = RUNS / self.active / "state.json"
            if read(path, {}).get("state") == "running":
                write(path, dict(state="failed", percent=0, message="Worker stopped. See the local run log."))
            self.child = None
        history = []
        for path in sorted(RUNS.iterdir(), reverse=True):
            if not re.fullmatch(IDENTIFIER, path.name):
                continue
            state, c = read(path / "state.json"), read(path / "settings.json")
            if state and c:
                if state["state"] == "running" and path.name != self.active:
                    state.update(state="interrupted", message="Outside this server session")
                history.append(dict(id=path.name, settings=c, **state))
        return dict(data=self.data, runs=history, active=self.active if self.child else None)

    def start(self, raw):
        if self.snapshot()["active"]:
            raise ValueError("A run is already in progress.")
        c = validate(raw)
        self.data = discover()
        req = {"roi": f"roi_{c['cohort']}.npz", "saved": f"features_{c['cohort']}.npz",
               "paper": "paper_40.npz", "paper_saved": "paper_40.npz"}.get(c["mode"])
        if req and req not in self.data["files"]:
            raise ValueError("Missing study file. Add the original ZIP and rescan.")
        name = datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        folder = RUNS / name
        folder.mkdir()
        write(folder / "settings.json", c)
        write(folder / "state.json", dict(state="running", percent=0, message="Starting local Python"))
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", PYTHONUTF8="1")
        with (folder / "run.log").open("wb") as log:
            self.child = subprocess.Popen(
                [sys.executable, "-s", "-u", str(ROOT / "app.py"), name],
                env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        self.active = name

    def stop(self):
        if self.child and self.child.poll() is None:
            self.child.terminate()
            self.child.wait()
            write(RUNS / self.active / "state.json", dict(state="stopped", percent=0, message="Run stopped"))
        self.child = None


class Request(BaseHTTPRequestHandler):
    def reply(self, data, mime="application/json", status=200):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        if mime == "application/zip":
            self.send_header("Content-Disposition", 'attachment; filename="fmri-' + self.path.split("/")[2] + '.zip"')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.reply({}, status=403)
        path = urlsplit(self.path).path
        key = path[1:] or "index.html"
        if key in PUBLIC:
            return self.reply((ROOT / key).read_bytes(), PUBLIC[key])
        if path == "/api/status":
            return self.reply(self.server.snapshot())
        match = re.fullmatch(r"/api/(" + IDENTIFIER + r")/(report\.json|results\.zip|views/[0-9]{1,3}\.json|run\.log)", path)
        if match:
            file = RUNS / match[1] / match[2]
            if file.is_file():
                mime = {".zip":"application/zip", ".log":"text/plain; charset=utf-8"}.get(file.suffix, "application/json")
                return self.reply(file.read_bytes(), mime)
        return self.reply({"error":"Unknown resource."}, status=404)

    def do_POST(self):
        if (self.headers.get("Host") != self.server.host or
                self.headers.get("Origin") != self.server.url or
                self.headers.get("X-Lab") != "local"):
            return self.reply({}, status=403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError("Invalid request size.")
            options = json.loads(self.rfile.read(size))
            if self.path == "/api/run":
                self.server.start(options)
            elif self.path == "/api/stop":
                if options.get("id") != self.server.active:
                    raise ValueError("The active run has changed.")
                self.server.stop()
            elif self.path == "/api/rescan":
                self.server.data = discover()
            else:
                raise ValueError("Unknown action.")
            self.reply(self.server.snapshot())
        except (ValueError, OSError, TypeError, AttributeError) as exc:
            self.reply({"error":str(exc)}, status=400)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    if os.environ.get("FMRI_LAB_CHECK") == "1" and len(sys.argv) == 1:
        # Exercise the standard launcher without starting an interactive server.
        import numpy, scipy, sklearn, nilearn, xgboost, umap
        from lab.model import synthetic
        b, y = synthetic()
        assert len(b) == len(y) == 40
        print("Launcher and numerical imports passed on " + sys.platform)
    elif len(sys.argv) == 2 and re.fullmatch(IDENTIFIER, sys.argv[1]):
        from lab.run import main
        main()
    else:
        with LocalLab() as lab:
            print("fMRI Pipeline Lab is running at " + lab.url)
            print("Keep this window open. Press Ctrl+C to close the lab and stop any active job.")
            webbrowser.open(lab.url)
            try:
                lab.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                lab.stop()
