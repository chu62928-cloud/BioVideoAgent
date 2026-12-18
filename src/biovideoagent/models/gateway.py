"""Provider calls with a persistent Phase 1 budget."""
import base64
import ast
import json
import re
import os
import time
from pathlib import Path

from .providers import parse_json
from ..state import digest
from biovideoagent.models.clients.transport import http_status, retry_transport
from ..workflows.artifacts import load, save

CAPS = {"deepseek": 45, "wan_t2i": 6, "wan_i2v": 4, "qwen": 16}
QWEN_SCENE_CAPS = {"baseplate_review":3, "sprite_review": 6, "width_landmarks": 6, "keyframe_review": 3, "l1_review": 4, "l2_review": 1, "renderer_suitability": 2}


LIMIT_OPTIONS = {
    "keyframe_review_limit": "keyframe-review-limit",
    "video_review_limit": "video-review-limit",
    "wan_t2i_limit": "wan-t2i-limit",
    "wan_i2v_limit": "wan-i2v-limit",
    "qwen_limit": "qwen-limit",
}


def _architect_token_usage(usage):
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    output = usage.get("completion_tokens")
    return dict(reasoning_tokens=reasoning, output_tokens=output,
                answer_tokens=output-reasoning if output is not None and reasoning is not None else None)


def add_limit_arguments(parser):
    def positive(value):
        import argparse
        try:
            result = int(value)
        except ValueError:
            result = 0
        if result < 1:
            raise argparse.ArgumentTypeError("must be a positive integer")
        return result
    for option, flag in LIMIT_OPTIONS.items():
        parser.add_argument("--" + flag, dest=option, type=positive)


def limit_overrides(args):
    return {name: getattr(args, name) for name in LIMIT_OPTIONS if getattr(args, name) is not None}


class BudgetExhausted(RuntimeError):
    pass


class CallLedger:
    def __init__(self, root, deepseek_limit=30, overrides=None, *, sleep_fn=None):
        self.sleep_fn = sleep_fn
        self.path = Path(root) / "model_calls.json"
        self.rows = load(self.path, [])
        limits = overrides or {}
        if any(name not in LIMIT_OPTIONS or type(value) is not int or value < 1
               for name, value in limits.items()):
            raise ValueError("Invalid budget overrides")
        self.caps = CAPS | {"deepseek": deepseek_limit}
        for provider in ("wan_t2i", "wan_i2v", "qwen"):
            self.caps[provider] = limits.get(provider + "_limit", self.caps[provider])
        self.qwen_caps = QWEN_SCENE_CAPS | {
            "keyframe_review": limits.get("keyframe_review_limit", 3),
            "l1_review": limits.get("video_review_limit", QWEN_SCENE_CAPS["l1_review"]),
        }
        self.scene_caps = {"wan_t2i": self.qwen_caps["keyframe_review"],
                           "wan_i2v": limits.get("video_review_limit", 2)}

    def remaining(self, provider, scene=None, purpose=None):
        rows = [row for row in self.rows if row["provider"] == provider]
        remaining = self.caps[provider] - len(rows)
        if scene and provider in self.scene_caps:
            count = sum(row["scene_id"] == scene and not (
                provider == "wan_i2v" and row.get("status") == "error"
                and row.get("provider_code") == "INSUFFICIENT_BALANCE_FOR_POSTPAY_ORDER"
            ) for row in rows)
            remaining = min(remaining, self.scene_caps[provider] - count)
        if provider == "qwen" and scene and purpose is not None:
            if purpose not in QWEN_SCENE_CAPS:
                raise ValueError("Unknown Qwen audit purpose: " + purpose)
            used = sum(row["scene_id"] == scene and row["purpose"] == purpose
                       and not (purpose == "l1_review" and row.get("format_retry")) for row in rows)
            remaining = min(remaining, self.qwen_caps[purpose] - used)
        return max(0, remaining)

    def call(self, provider, purpose, scene, metadata, send, *, retryable=None):
        reserve = getattr(self, "first_pass_reserve", {}).get(provider, 0)
        if reserve and self.remaining(provider) <= reserve:
            raise BudgetExhausted(f"{provider} reserved for first passes: {self.protected_scenes}")
        # A format correction belongs to the current review. Charge each actual
        # call to the global budget while counting one review against the shot.
        correcting = provider == "qwen" and purpose == "l1_review" and metadata.get("format_retry")
        available = self.remaining(provider) if correcting else self.remaining(provider, scene, purpose)
        if available == 0:
            raise BudgetExhausted(f"{provider} budget exhausted for {scene or 'task'}")
        row = {"call_id": f"v6_{len(self.rows) + 1:03}", "provider": provider, "purpose": purpose,
               "scene_id": scene, "status": "pending", "started": time.time(),
               "transport_retries": 0, "transport_errors": [], **metadata}
        self.rows.append(row)
        save(self.path, self.rows)
        try:
            value, usage, extra = self.transport(row, lambda: send(row["call_id"]), retryable=retryable)
            row.update(status="ok", usage=usage, **extra)
            return value
        except Exception as error:
            self._mark_error(row, error)
            raise
        finally:
            row["elapsed_seconds"] = round(time.time() - row["started"], 3)
            save(self.path, self.rows)

    def _mark_error(self, row, error):
        row.update(status="error", error_type=type(error).__name__,
                   http_status=http_status(error), usage=getattr(error, "usage", None))
        if "architect_model" in row:
            row.update(_architect_token_usage(row["usage"] or {}))
            if getattr(error, "response_model", None):
                row["architect_model"] = error.response_model
        row.update({field: getattr(error, field) for field in
                    ("provider_code", "provider_message", "provider_request_id")
                    if getattr(error, field, None) is not None})

    def transport(self, row, send, *, retryable=None, phase=None):
        def record(error, retry):
            cause = error.__cause__
            row.setdefault("transport_errors", []).append({
                "error_type": type(error).__name__, "http_status": http_status(error),
                "cause_type": type(cause).__name__ if cause else None,
                "will_retry": retry, **({"phase": phase} if phase else {}),
            })
            row["transport_retries"] += int(retry)
            save(self.path, self.rows)

        return retry_transport(send, sleep_fn=self.sleep_fn, on_failure=record,
                               **({"retryable": retryable} if retryable else {}))

    def poll(self, call_id, send):
        row = next((item for item in self.rows if item["call_id"] == call_id), None)
        if row is None:
            return retry_transport(send, sleep_fn=self.sleep_fn)
        row.setdefault("transport_retries", 0)
        try:
            return self.transport(row, send, phase="poll")
        except Exception as error:
            self._mark_error(row, error)
            row["error_phase"] = "poll"
            save(self.path, self.rows)
            raise

    def record_reuse(self, purpose, provenance, scene=None):
        if any(row["provider"] == "reuse" and row["purpose"] == purpose and row["scene_id"] == scene
               for row in self.rows):
            return
        self.rows.append({"call_id": f"reuse_{len(self.rows) + 1:03}", "provider": "reuse",
                          "purpose": purpose, "scene_id": scene, "status": "verified",
                          "billed": False, "provenance": provenance})
        save(self.path, self.rows)

    def summary(self):
        result = {}
        for provider, cap in self.caps.items():
            rows = [row for row in self.rows if row["provider"] == provider]
            result[provider] = {
                "calls": len(rows), "limit": cap,
                "known_tokens": sum((row.get("usage") or {}).get("total_tokens") or 0 for row in rows),
                "known_input_tokens": sum((row.get("usage") or {}).get("prompt_tokens") or 0 for row in rows),
                "known_output_tokens": sum((row.get("usage") or {}).get("completion_tokens") or 0 for row in rows),
                "calls_without_token_usage": sum(
                    (row.get("usage") or {}).get("total_tokens") is None for row in rows
                ) if provider in {"deepseek", "qwen"} else None,
            }
        return result

def decode_diagram_response(raw):
    """Extract one authored code artifact from the provider's text envelope."""
    if not isinstance(raw, str):
        raise ValueError("Missing diagram response")
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.IGNORECASE | re.DOTALL)
    marker = "<｜end▁of▁thinking｜>"
    if marker in raw:
        raw = raw.rsplit(marker, 1)[-1]

    decoder = json.JSONDecoder()
    objects = []
    offset = 0
    while (start := raw.find("{", offset)) >= 0:
        try:
            value, end = decoder.raw_decode(raw, start)
        except ValueError:
            offset = start + 1
            continue
        if isinstance(value, dict):
            objects.append(value)
        offset = end
    codes = [value for value in objects if "code" in value]
    if len(codes) > 1:
        raise ValueError("Unrecognized trailing diagram response content: multiple code objects")
    if codes and isinstance(codes[0]["code"], str) and codes[0]["code"].strip():
        return codes[0]

    fence = chr(96) * 3
    blocks = re.findall(r"(?im)^\s*" + fence + r"(?:python|py)?[^\S\n]*\n"
                        r"([\s\S]*?)^\s*" + fence + r"[^\S\n]*(?:\n|$)", raw)
    can_run = [block.strip() for block in blocks if re.search(r"(?m)^class[ \t]+\w+", block)]
    if not codes and len(can_run) == 1:
        return {"code": can_run[0] + "\n"}
    if len(can_run) > 1:
        raise ValueError("Multiple diagram code blocks are ambiguous")
    if not codes and not blocks:
        source = raw.strip() + "\n"
        try:
            tree = ast.parse(source)
        except SyntaxError:
            tree = None
        if tree and any(isinstance(node, ast.ClassDef)
                        and any(isinstance(base, ast.Name) and base.id == "Scene" for base in node.bases)
                        for node in tree.body):
            return {"code": source}
    if objects:
        raise ValueError("Response JSON missing required string field 'code'; return a complete JSON object containing valid Manim Python code.")
    raise ValueError("No complete diagram code object in provider response")


class PhaseModels:
    def __init__(self, root, limit, overrides=None, *, sleep_fn=None):
        self.root = Path(root) / "calls"
        self.root.mkdir(parents=True, exist_ok=True)
        self.ledger = CallLedger(self.root, limit, overrides, sleep_fn=sleep_fn)

    def ask(self, purpose, instruction, context, scene=None, *, architect_model=None):
        from biovideoagent.models.clients.client import request_deepseek_token

        needed = ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL")
        if architect_model and purpose != "primitive_synthesis":
            raise ValueError("Architect model overrides require primitive_synthesis")
        _require(needed[:2] if architect_model else needed)
        prompt = instruction + "\nInput JSON:\n" + json.dumps(context, ensure_ascii=False)
        identity = digest({"model": architect_model, "prompt": prompt}) if architect_model else digest(prompt)
        from .research_protocol import request_options, decode_action
        options = request_options(purpose, instruction, context)
        if options:
            identity = digest([purpose, options, os.getenv("DEEPSEEK_MODEL"), os.getenv("DEEPSEEK_THINKING")])
            prompt = json.dumps(options, ensure_ascii=False)
        cached = self.root / f"text_{identity}.json"
        if cached.exists():
            return load(cached)
        def send(call_id):
            os.environ["CODE2VIDEO_AUDIT_DIR"] = str(self.root / "deepseek_raw")
            os.environ["CODE2VIDEO_STAGE"] = "v6_" + purpose
            try:
                response, usage = request_deepseek_token(
                    prompt, log_id=call_id, max_tokens=12288 if architect_model else
                    6144 if purpose.startswith("diagram_") or purpose=="primitive_synthesis" else 4600,
                    max_retries=1, json_mode=not purpose.startswith("diagram_") and "tools" not in options,
                    **({"research_options": options} if options else {}),
                    **({"model": architect_model} if architect_model else {})
                )
            except ValueError as error:
                raw = load(self.root / "deepseek_raw" / f"{call_id}.response.json", {})
                error.usage = raw.get("usage")
                if architect_model:
                    error.response_model = raw.get("model")
                raise
            details = {"response_model": response.model}
            if architect_model:
                details.update(architect_model=response.model, **_architect_token_usage(usage))
            message = response.choices[0].message
            if "tools" in options:
                return json.dumps(decode_action(message)), usage, details
            return message.content, usage, details
        metadata = {"prompt_sha256": identity}
        if architect_model:
            metadata.update(architect_model=architect_model, requested_architect_model=architect_model)
        raw = self.ledger.call("deepseek", purpose, scene, metadata, send)
        if purpose == "scene_plan_review":
            for attempt in range(2):
                try:
                    # A second verdict or trailing commentary makes approval ambiguous.
                    value = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
                    if not isinstance(value, dict) or value.get("decision") not in ("PASS", "REVISE"):
                        raise ValueError("Missing storyboard review decision")
                    issues = value.get("blocker_issues", value.get("issues"))
                    if not isinstance(issues, list) or not all(isinstance(i, str) and i.strip() for i in issues):
                        raise ValueError("Missing storyboard review findings")
                    save(cached, value)
                    return value
                except (TypeError, ValueError) as error:
                    if attempt:
                        raise ValueError("Storyboard reviewer failed to return one valid verdict after retry") from error
                    correction = "\nReassess the unchanged storyboard. Return exactly one JSON verdict with decision, blocker_issues and minor_notes. No second object or trailing prose."
                    if options:
                        options["messages"][0]["content"] += correction
                        prompt = json.dumps(options, ensure_ascii=False)
                    else:
                        prompt += correction
                    raw = self.ledger.call("deepseek", purpose, scene, {"prompt_sha256": digest(prompt)}, send)
        try:
            value = decode_diagram_response(raw) if purpose.startswith("diagram_") else parse_json(raw)
            if not isinstance(value, dict):
                raise ValueError("Expected a JSON object")
        except (ValueError, TypeError):
            if purpose.startswith("diagram_"):
                raise
            return {}
        save(cached, value)
        return value

    def vision(self, purpose, prompt, image, scene, *, references=(), system_prompt=None):
        from openai import OpenAI

        _require(("DASHSCOPE_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL"))
        model = "qwen3.8-max" if purpose in {"blind_fidelity_review", "blind_motion_description"} else os.environ["QWEN_MODEL"]
        thinking = {"enable_thinking":purpose=="l1_review"}
        if thinking["enable_thinking"]:
            thinking["thinking_budget"]=512
        identity = digest({"model": model, **thinking, "image_sha256": digest(image), "prompt": prompt, "purpose": purpose})
        if system_prompt:
            identity = digest({"request": identity, "system": system_prompt})
        if references:
            identity = digest({"request": identity, "ordered_references": [digest(path) for path in references]})
        cached = self.root / f"vision_{identity}.json"
        if purpose in {"sprite_review","l1_review"}:
            cached = self.root / f"vision_review_v2_{identity}.json"
        if cached.exists():
            return load(cached)
        def send(call_id):
            audit = json.dumps({"system": system_prompt, "user": prompt}, ensure_ascii=False) if system_prompt else prompt
            (self.root / f"{call_id}_prompt.txt").write_text(audit, encoding="utf-8")
            content = [{"type": "text", "text": prompt}]
            for path in (image, *references):
                mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
                content.append({"type": "image_url", "image_url": {
                    "url": f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()
                }})
            client = OpenAI(api_key=os.environ["DASHSCOPE_API_KEY"], base_url=os.environ["QWEN_BASE_URL"],
                            max_retries=0, timeout=180)
            messages = [{"role": "user", "content": content}]
            if system_prompt:
                messages.insert(0, {"role": "system", "content": system_prompt})
            response = client.chat.completions.create(
                model=model, messages=messages,
                max_completion_tokens=4096 if purpose in {"visual_morphology_reference","l1_review","blind_motion_description","blind_fidelity_review"} else 1600, response_format={"type": "json_object"},
                extra_body=thinking,
            )
            (self.root / f"{call_id}_response.json").write_text(
                response.model_dump_json(indent=2), encoding="utf-8"
            )
            usage = response.usage.model_dump() if response.usage else None
            if purpose == "l1_review" and response.choices[0].finish_reason == "length":
                return "", usage, {"response_model":response.model,"finish_reason":"length"}
            if response.choices[0].finish_reason != "stop":
                error = ValueError("Incomplete vision response")
                error.usage = usage
                raise error
            return response.choices[0].message.content, usage, {"response_model": response.model}
        def decode(raw):
            if not isinstance(raw,str):
                raise ValueError("Expected a structured image review")
            try:
                value = parse_json(raw)
            except json.JSONDecodeError:
                if purpose != "visual_morphology_reference" or not isinstance(raw, str):
                    raise
                match = re.search(r'\{\s*"entities"\s*:', raw)
                if not match:
                    raise
                value, _ = json.JSONDecoder().raw_decode(raw[match.start():])
            if not isinstance(value, dict):
                raise ValueError("Expected a structured image review")
            return value

        reviewed = purpose in {"sprite_review", "l1_review", "keyframe_review"}
        format_error = ""
        attempts = 3 if purpose == "l1_review" else 2 if reviewed else 1
        for attempt in range(attempts):
            if attempt:
                prompt += "\nCorrect the response fields: " + format_error + ". Return ONLY one valid JSON object matching the required schema, with no prose or markdown fences."
            raw = self.ledger.call("qwen", purpose, scene, {"requested_model": model, **thinking,
                "request_sha256": identity if not attempt else digest([identity,prompt]), "format_retry": bool(attempt),
                "reference_sha256": [digest(path) for path in references]}, send)
            try:
                value = decode(raw)
                if purpose == "keyframe_review":
                    flags=("morphology_pass","initial_state_pass","no_embedded_text_pass","spatial_topology_pass")
                    if any(type(value.get(k)) is not bool for k in flags):
                        raise ValueError("Return boolean keyframe review fields: "+", ".join(flags))
                if purpose == "sprite_review":
                    if type(value.get("approved")) is not bool or not isinstance(value.get("reason"),str):
                        raise ValueError("Missing sprite review decision or reason")
                if purpose == "l1_review":
                    flags = ("morphology_pass","mechanism_pass",
                             "visual_clarity_pass" if "visual_clarity_pass" in prompt else "no_embedded_text_pass")
                    invalid=[key for key in flags if type(value.get(key,value.get("return_"+key))) is not bool]
                    if value.get("verdict") not in ("PASS","UNCERTAIN","REVISE"):
                        invalid.append("verdict")
                    if not isinstance(value.get("findings"),list):
                        invalid.append("findings")
                    if "actionable_fix" not in value:
                        invalid.append("actionable_fix")
                    if invalid:
                        raise ValueError("Missing or invalid fields: "+", ".join(invalid))
                break
            except ValueError as error:
                format_error = str(error)
                if attempt+1 == attempts:
                    raise
        if purpose == "cut_continuity":
            from ..workflows.video_continuity import verdict
            if verdict(value) == "UNMEASURED" or not value.get("frame_tags"):
                return value
        save(cached, value)
        return value


def _require(names):
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        from ..workflows.preflight import InfrastructureError
        raise InfrastructureError("Missing provider settings: " + ", ".join(missing))

