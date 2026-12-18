"""Run the local BioVideoAgent interface or replay approved historical runs."""
import argparse
import json
import re
import signal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import PAGE, ROOT, SAMPLE
from .catalog import KEY, describe, list_runs, load_demos, lookup, video_content
from .jobs import Queue, IdempotencyConflict, metrics, production_command


class Handler(BaseHTTPRequestHandler):
    def send_content(self, content, mime, status=200, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def reply(self, data, status=200):
        self.send_content(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def valid_host(self):
        if self.headers.get("Host") not in self.server.hosts:
            self.reply({"error": "无效的服务地址。"}, 403)
            return False
        return True

    def do_POST(self):
        if not self.valid_host():
            return
        origin = self.headers.get("Origin")
        if origin != "http://" + self.headers["Host"]:
            return self.reply({"error": "请从同一网页地址发起操作。"}, 403)
        queue = self.server.queue
        if queue is None:
            return self.reply({"error": "当前为离线演示模式。"}, 403)
        cancel = re.fullmatch(r"/runs/([0-9a-f]{32})/cancel", self.path)
        if cancel:
            row = queue.cancel(cancel[1])
            if row is None:
                return self.reply({}, 404)
            return self.reply({"id": row["id"], "job_state": row["state"]})
        if self.path != "/runs":
            return self.reply({}, 404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size < 8192 or self.headers.get_content_type() != "application/json":
                raise ValueError()
            payload = json.loads(self.rfile.read(size))
            request = payload["request"].strip()
            raw_duration = payload["duration"]
            if type(raw_duration) is not int and not (isinstance(raw_duration, str) and raw_duration.isdecimal()):
                raise ValueError()
            duration = int(raw_duration)
            backend = payload["backend"]
            key = self.headers.get("Idempotency-Key")
            if (not request or "\x00" in request or not 15 <= duration <= 40 or backend not in ("auto", "manim")
                    or (key is not None and not KEY.fullmatch(key))):
                raise ValueError()
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
            return self.reply({"error": "请输入教学主题，并选择 15–40 秒和有效的动画方式。"}, 400)
        try:
            job, created = queue.submit({"request": request, "duration": duration, "backend": backend}, key)
        except IdempotencyConflict as error:
            return self.reply({"error": str(error)}, 409)
        return self.reply({"id": job}, 201 if created else 200)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self.valid_host():
            return
        try:
            path = urlsplit(self.path).path
        except ValueError:
            return self.reply({}, 404)
        if path == "/":
            return self.send_content((PAGE).read_bytes(), "text/html; charset=utf-8")
        if path == "/sample.gif":
            return self.send_content((SAMPLE).read_bytes(), "image/gif")
        if path == "/config":
            return self.reply({"live": self.server.queue is not None, "demo_count": len(self.server.demos)})
        if path == "/runs":
            return self.reply(list_runs(self.server.queue, self.server.demos))
        if path == "/metrics":
            return self.reply(metrics(self.server.queue.list() if self.server.queue else []))
        match = re.fullmatch(r"/(status|video)/([a-z0-9-]{1,64})", path)
        if match is None:
            return self.reply({}, 404)
        kind, job = match.groups()
        info = lookup(self.server.queue, self.server.demos, job)
        if info is None:
            return self.reply({}, 404)
        if kind == "status":
            return self.reply(describe(job, *info))
        video = video_content(info.root, info.result, self.headers.get("Range")) if info.playable else None
        if video is None:
            return self.reply({}, 404)
        content, status, headers = video
        return self.send_content(content, "video/mp4", status, headers)


def create_server(host, port, data_dir=None, manifest=None, command=production_command):
    if data_dir is not None and host not in {"localhost", "127.0.0.1"}:
        raise ValueError("实时生成仅可绑定本机回环地址。")
    demos = load_demos(manifest)
    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.queue = Queue(data_dir, command) if data_dir is not None else None
    except BaseException:
        server.server_close()
        raise
    server.hosts = {f"{name}:{server.server_port}" for name in ("localhost", "127.0.0.1")}
    server.demos = demos
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int, nargs="?", default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "outputs" / "web")
    parser.add_argument("--demo-manifest", type=Path)
    parser.add_argument("--enable-live", action="store_true")
    args = parser.parse_args()
    try:
        server = create_server(args.host, args.port, args.data_dir if args.enable_live else None, args.demo_manifest)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    print(f"BioVideoAgent http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server.queue is not None:
            server.queue.close()
        server.server_close()


if __name__ == "__main__":
    main()
