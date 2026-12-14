"""Optional FastAPI workbench. Reads use exactly the same release checks as web_demo."""
import argparse
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from web_demo import HERE, KEY, describe, list_runs, load_demos, lookup, video_content
from web_queue import IdempotencyConflict, metrics
from web_redis import RedisQueue


class LessonRequest(BaseModel):
    request: str
    duration: Annotated[int, Field(ge=15, le=40)]
    backend: Literal["auto", "manim"]

    @field_validator("request")
    @classmethod
    def topic(cls, value):
        if not value.strip() or "\x00" in value:
            raise ValueError("Invalid topic")
        return value.strip()

    @field_validator("duration", mode="before")
    @classmethod
    def seconds(cls, value):
        if type(value) is int or (isinstance(value, str) and value.isdecimal()):
            return int(value)
        raise ValueError("Expected whole seconds")


def create_app(*, port: int = 8765, manifest: Path | None = None,
               data_dir: Path | None = None, redis_url: str | None = None):
    demos = load_demos(manifest)
    queue = None

    @asynccontextmanager
    async def lifespan(app):
        nonlocal queue
        if data_dir is not None:
            queue = RedisQueue(data_dir, redis_url or os.environ["BIOVIDEO_REDIS_URL"])
        try:
            yield
        finally:
            if queue is not None:
                queue.close()
                queue = None

    app = FastAPI(title="BioVideoAgent", lifespan=lifespan, redoc_url=None, docs_url=None,
                  redirect_slashes=False)
    allowed = {f"{host}:{port}" for host in ("127.0.0.1", "localhost")}

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host")
        if host not in allowed:
            return JSONResponse({"error": "无效的服务地址。"}, 403)
        if request.method == "POST":
            if queue is None or request.headers.get("origin") != "http://" + host:
                return JSONResponse({"error": "写入需要启用实时模式并从本机同源访问。"}, 403)
            if request.url.path == "/runs":
                size = request.headers.get("content-length", "")
                mime = request.headers.get("content-type", "").split(";")[0].lower().strip()
                if (not size.isdecimal() or len(size) > 6 or not 0 < int(size) < 8192
                        or "transfer-encoding" in request.headers or mime != "application/json"):
                    return JSONResponse({"error": "请提交有效的 JSON 请求。"}, 400)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def workbench():
        return FileResponse(HERE / "web_demo.html")

    @app.api_route("/sample.gif", methods=["GET", "HEAD"], include_in_schema=False)
    def sample():
        return FileResponse(HERE / "docs" / "assets" / "osmosis.gif")

    @app.get("/config")
    def config():
        return {"live": queue is not None, "demo_count": len(demos)}

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"error": "请输入教学主题，并选择 15–40 秒和有效的动画方式。"}, 400)

    @app.post("/runs", status_code=201)
    def submit(payload: LessonRequest, request: Request):
        key = request.headers.get("idempotency-key")
        if key is not None and not KEY.fullmatch(key):
            return JSONResponse({"error": "请求标识无效。"}, 400)
        try:
            job, created = queue.submit(payload.model_dump(), key)
        except IdempotencyConflict as exc:
            return JSONResponse({"error": str(exc)}, 409)
        return JSONResponse({"id": job}, 201 if created else 200)

    @app.post("/runs/{job}/cancel")
    def cancel(job: str):
        row = queue.cancel(job)
        return {"id": row["id"], "job_state": row["state"]} if row else JSONResponse({}, 404)

    @app.get("/runs")
    def runs():
        return list_runs(queue, demos)

    @app.get("/metrics")
    def performance():
        if queue is None:
            return metrics([])
        rows = queue.list()
        return metrics(rows) | {
            "broker_available": queue.broker_available(),
            "queued_jobs": sum(row["state"] == "queued" for row in rows),
            "running_jobs": sum(row["state"] == "running" for row in rows),
        }

    @app.get("/status/{job}")
    def status(job: str):
        info = lookup(queue, demos, job)
        return describe(job, *info) if info else JSONResponse({}, 404)

    @app.api_route("/video/{job}", methods=["GET", "HEAD"], include_in_schema=False)
    def video(job: str, request: Request):
        info = lookup(queue, demos, job)
        if info and info.playable:
            snap = video_content(info.root, info.result, request.headers.get("range"))
            if snap:
                content, code, headers = snap
                return Response(content, code, headers=headers, media_type="video/mp4")
        return JSONResponse({}, 404)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--demo-manifest", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--enable-live", action="store_true")
    args = parser.parse_args()
    if args.enable_live and not (args.data_dir and os.getenv("BIOVIDEO_REDIS_URL")):
        parser.error("--enable-live requires --data-dir and BIOVIDEO_REDIS_URL")
    app = create_app(port=args.port, manifest=args.demo_manifest,
                     data_dir=args.data_dir if args.enable_live else None)
    uvicorn.run(app, host="127.0.0.1", port=args.port, proxy_headers=False)


if __name__ == "__main__":
    main()
