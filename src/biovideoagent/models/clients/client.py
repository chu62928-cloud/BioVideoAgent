import time
import os
import base64
from openai import OpenAI
import json
import pathlib


def resolve_api_config(workspace=None):
    """Find the local or shared configuration without exposing its contents."""
    root = pathlib.Path(workspace).resolve() if workspace else pathlib.Path(__file__).resolve().parents[5]
    candidates = []
    override = os.getenv("BIOVIDEO_API_CONFIG")
    if override:
        path = pathlib.Path(override).expanduser()
        candidates.append(path if path.is_absolute() else root / path)
    for directory in (root, root.parent):
        candidates.extend(directory / relative for relative in (
            "api_config.json", "Code2Video/src/api_config.json", "src/api_config.json",
            "shared/api_config.json",
        ))
    paths = list(dict.fromkeys(path.resolve() for path in candidates))
    for path in paths:
        if path.is_file():
            return path
    raise FileNotFoundError("api_config.json was not found. Checked: " + ", ".join(map(str, paths)))


def cfg(svc: str, key: str, default=None):
    override = os.getenv(f"{svc}_{key}".upper())
    if override is not None:
        return override
    with resolve_api_config().open("r", encoding="utf-8") as source:
        return json.load(source).get(svc, {}).get(key, default)


def request_deepseek_token(prompt, log_id=None, max_tokens=10000, max_retries=2, json_mode=False, *, sleep_fn=None, model=None, chat_options):
    """OpenAI-compatible provider; all connection settings come from environment."""
    import uuid
    from biovideoagent.models.clients.transport import http_status, retry_transport
    required = ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL")
    model = model or os.environ.get(required[2])
    missing = [k for k in required[:2] if not os.environ.get(k)]
    if not model:
        missing.append(required[2])
    if missing:
        raise ValueError("Missing environment variables: " + ", ".join(missing))
    client = OpenAI(api_key=os.environ[required[0]], base_url=os.environ[required[1]],
                    max_retries=0, timeout=180)
    call_id = log_id or uuid.uuid4().hex
    audit_dir = pathlib.Path(os.environ.get("CODE2VIDEO_AUDIT_DIR", "deepseek_audit"))
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / (call_id + ".prompt.txt")).write_text(prompt, encoding="utf-8")
    attempt = 0

    def send():
        nonlocal attempt
        attempt += 1
        started = time.monotonic()
        record = {"call_id": call_id, "attempt": attempt, "provider": "deepseek",
                  "requested_model": model, "max_tokens": max_tokens,
                  "stage": os.environ.get("CODE2VIDEO_STAGE", "unknown"),
                  "thinking": os.environ.get("DEEPSEEK_THINKING", "enabled"),
                  "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        try:
            response = client.chat.completions.create(
                model=model, **chat_options,
                max_tokens=max_tokens,
                **({"response_format":{"type":"json_object"}} if json_mode else {}),
                extra_body={"thinking": {"type": os.environ.get("DEEPSEEK_THINKING", "enabled")}})
            usage = response.usage.model_dump() if response.usage else {}
            record.update(status="ok", model=response.model, usage=usage,
                          finish_reason=response.choices[0].finish_reason)
            (audit_dir / (call_id + ".response.json")).write_text(response.model_dump_json(indent=2), encoding="utf-8")
            if response.choices[0].finish_reason == "length":
                raise ValueError("MODEL_OUTPUT_TRUNCATED: DeepSeek response truncated at token limit")
            return response, usage
        except Exception as exc:
            status_code = http_status(exc)
            record.update(status="error", error_type=type(exc).__name__, status_code=status_code)
            raise
        finally:
            record["elapsed_seconds"] = round(time.monotonic() - started, 3)
            with (audit_dir / "requests.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return retry_transport(send, max_retries=min(3, max(0, max_retries - 1)), sleep_fn=sleep_fn)


def request_qwen_video_img(turns, video_path, image_path, log_id=None, max_tokens=10000, max_retries=3, *, sleep_fn=None):
    """Qwen visual Critic via the OpenAI-compatible protocol; bounded transient transport retries."""
    import uuid
    from biovideoagent.models.clients.transport import retry_transport
    import hashlib
    import re
    required = ("DASHSCOPE_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL")
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        raise ValueError("Missing Critic configuration: " + ", ".join(missing))
    audit = pathlib.Path(os.environ.get("QWEN_CRITIC_AUDIT_DIR", "qwen_critic_audit"))
    audit.mkdir(parents=True, exist_ok=True)
    call_id = log_id or uuid.uuid4().hex
    record = {"call_id": call_id, "provider": "qwen", "requested_model": os.environ["QWEN_MODEL"],
              "stage": os.environ.get("CODE2VIDEO_STAGE", "critic"), "retries": 0,
              "max_tokens": max_tokens,
              "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (audit / (call_id + ".prompt.txt")).write_text(json.dumps(turns, ensure_ascii=False), encoding="utf-8")
    video = pathlib.Path(video_path)
    grid = pathlib.Path(image_path)
    record["video_path"] = str(video)
    record["video_sha256"] = hashlib.sha256(video.read_bytes()).hexdigest()
    video_url = "data:video/mp4;base64," + base64.b64encode(video.read_bytes()).decode()
    grid_url = "data:image/png;base64," + base64.b64encode(grid.read_bytes()).decode()
    client = OpenAI(api_key=os.environ["DASHSCOPE_API_KEY"], base_url=os.environ["QWEN_BASE_URL"],
                    max_retries=0, timeout=180)
    started = time.monotonic()

    def failed_attempt(error, retry):
        record.setdefault("transport_errors", []).append(type(error).__name__)
        record["retries"] += int(retry)

    def send():
        return client.chat.completions.create(
            model=os.environ["QWEN_MODEL"],
            messages=[turns[0], {"role": "user", "content": [
                {"type": "text", "text": turns[1]["content"]},
                {"type": "video_url", "video_url": {"url": video_url}},
                {"type": "image_url", "image_url": {"url": grid_url}},
            ]}],
            max_tokens=max_tokens)

    try:
        response = retry_transport(send, max_retries=min(3, max(0, max_retries - 1)),
                                   sleep_fn=sleep_fn, on_failure=failed_attempt)
        record.update(status="ok", model=response.model,
                      usage=response.usage.model_dump() if response.usage else None,
                      finish_reason=response.choices[0].finish_reason)
        (audit / (call_id + ".response.json")).write_text(response.model_dump_json(indent=2), encoding="utf-8")
        text = response.choices[0].message.content or ""
        match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
        data = json.loads(match.group(1) if match else text)
        assert isinstance(data["layout"]["has_issues"], bool), "Invalid Critic has_issues"
        assert isinstance(data["layout"]["improvements"], list), "Invalid Critic improvements"
        if response.choices[0].finish_reason != "stop":
            raise ValueError("Incomplete Critic response")
        record["valid_feedback"] = True
        record["has_issues"] = data["layout"]["has_issues"]
        record["improvements"] = len(data["layout"]["improvements"])
        return response
    except Exception as exc:
        record.update(status="error", error_type=type(exc).__name__,
                      http_status=getattr(exc, "status_code", None))
        body = getattr(exc, "body", None)
        if body:
            clean = json.dumps(body, ensure_ascii=False).replace(os.environ["DASHSCOPE_API_KEY"], "[REDACTED]")
            (audit / (call_id + ".error.json")).write_text(clean, encoding="utf-8")
        raise
    finally:
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
        with (audit / "requests.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
