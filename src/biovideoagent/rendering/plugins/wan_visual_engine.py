"""Wan text-to-image and approved-keyframe image-to-video."""
import base64
import json
import os
import re
import time
from colorsys import rgb_to_hls
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image

from ...planning.style import locked_layer_palette, scope_entity_style_guide
from ...state import digest
from biovideoagent.models.clients.transport import http_status, is_transient
from ...models.gateway import _require
from ...workflows.artifacts import load, save
from ...planning.visual_spec import (FULL_SUBJECT_FRAMING, microscopic_render, negative_prompt,
                          opening_prompt_state, visual_prompt_parts)

IMAGE_MODEL = "wan2.6-t2i"
VIDEO_MODEL = "wan3.0-video"


HEX_COLOR = re.compile(r"#[0-9a-f]{6}", re.I)
COLOR_WORD = (r"(?:orange-red|blue-green|yellow-green|brown|green|blue|red|orange|yellow|"
              r"purple|violet|pink|gray|grey|black|white|cyan|teal|magenta|beige)")
NAMED_HEX = re.compile(
    rf"(\b{COLOR_WORD})\s+\(?{HEX_COLOR.pattern}\)?|\(?{HEX_COLOR.pattern}\)?\s+"
    rf"((?:(?:pale|warm|light|medium|dark|vivid|mint|sky|leaf)\s+)*{COLOR_WORD})\b", re.I)
PARTICLE_WORDING = re.compile(
    r"\b((?:tiny|small|little|minuscule|particle|[a-z]+)\s+)?"
    r"(circles|rings|ripples)\b", re.I)
TRANSPORT_MARKERS = re.compile(
    r"\b(?:tiny|small|little|minuscule|particles?|markers?|tracers?|ions?|molecules?|"
    r"water|solute|dye|salt|gas|discrete)\b", re.I)


def hex_to_color_name(hex_code: str) -> str:
    if not HEX_COLOR.fullmatch(hex_code):
        raise ValueError("Expected a six-digit RGB color")
    rgb = [int(hex_code[index:index + 2], 16) / 255 for index in (1, 3, 5)]
    hue, lightness, saturation = rgb_to_hls(*rgb)
    angle = hue * 360
    if lightness <= .08:
        return "black"
    if lightness >= .94:
        return "white"
    if saturation < .15:
        return "dark gray" if lightness < .34 else "light gray" if lightness > .66 else "medium gray"
    if angle < 9 or angle >= 345:
        name = "red"
    elif angle < 21:
        return "vivid orange-red" if saturation >= .65 and lightness >= .43 else "warm brown"
    elif angle < 46:
        if lightness < .43:
            return "warm brown"
        name = "orange"
    elif angle < 70:
        name = "yellow"
    elif angle < 155:
        if .65 <= lightness:
            return "pale mint green"
        name = "leaf green"
    elif angle < 190:
        name = "teal"
    elif angle < 230:
        name = "sky blue"
    elif angle < 258:
        name = "blue"
    elif angle < 307:
        name = "purple"
    else:
        name = "pink"
    shade = "dark" if lightness < .34 else "pale" if lightness >= .68 else "medium"
    return f"{shade} {name}"


def sanitize_wan_hex_codes(text: str) -> str:
    # Preserve an authored natural color name and fill in names for bare codes.
    text = NAMED_HEX.sub(lambda match: match[1] or match[2], text)
    text = re.sub(r"\((#[0-9a-f]{6})\)", r"\1", text, flags=re.I)
    return HEX_COLOR.sub(lambda match: hex_to_color_name(match[0]), text)


def _sanitize_particle_action(action):
    def replace(match):
        prefix = match[1] or ""
        if not TRANSPORT_MARKERS.search(prefix):
            return match[0]
        if prefix.strip().casefold() in {"tiny", "small", "little", "minuscule", "particle", "discrete"}:
            return "tiny dots"
        return f"tiny {prefix.strip()} particles"
    return PARTICLE_WORDING.sub(replace, action)


def _clause_key(clause):
    key = " ".join(clause.casefold().split())
    if re.fullmatch(r"(?:(?:pure|dark|clean|scientific|studio) +)*dark"
                    r"(?: (?:clean|scientific|studio))* (?:background|backdrop)", key):
        return "dark background"
    style = key.removeprefix("clean ").removesuffix(" scientific textbook illustration")
    if style in {"2d flat vector", "orthographic 2d flat vector"}:
        return "2d flat vector"
    return key


def _compact(text, max_chars, separator):
    clauses = []
    seen = set()
    length = 0
    for item in re.split(r"[,;!?\n]+|\.(?!\d)", text):
        clause = " ".join(item.split()).strip(" :")
        key = _clause_key(clause)
        available = max_chars - length - (len(separator) if clauses else 0)
        if not key or key in seen or available <= 0:
            continue
        if len(clause) > available:
            if clauses:
                continue
            clause = clause[:available+1].rsplit(" ", 1)[0] if " " in clause[:available+1] else ""
            if not clause:
                continue
        seen.add(key)
        length += len(clause) + (len(separator) if clauses else 0)
        clauses.append(clause)
    return separator.join(clauses)


def compact_wan_prompt(prompt, max_chars=750):
    return _compact(prompt, max_chars, ". ")


def compact_wan_negative_prompt(negative_prompt, max_chars=450):
    return _compact(negative_prompt, max_chars, ", ")


def media_prompt(purpose, context):
    """Compile a registered media task to Wan's native prompt format."""
    from ...prompts.composition import role_for

    role = role_for(purpose, "media")
    if purpose == "baseplate":
        template = ("Anatomically recognizable flat textbook illustration of {subject} within its surrounding organ. "
                    "Show the unobstructed, fully open baseline of the area acted on by {moving}. Face-on, centered, "
                    "landscape, generous dark #080D15 margins, no writing, leaders, symbols, arrows or borders. {reason}")
        return sanitize_wan_hex_codes(template.format_map(context))
    if purpose == "silhouette":
        return ("Single isolated solid black silhouette of {subject}. Centered, solid filled outline on pure white "
                "background. No markings, shadows, lettering or detached strokes.").format_map(context)
    if purpose not in {"opening_frame", "animate_frame"}:
        raise ValueError(f"No Wan template for {purpose}")
    moving = role == "production"
    return _compile_prompt(context["scene"], context["spec"], moving,
                           550 if moving and context.get("strict") else 750, opening=context.get("opening", ""))


def image_payload(prompt, *, negative=None):
    parameters = {"size": "1600*900", "n": 1, "watermark": False, "prompt_extend": False}
    if negative is not None:
        parameters["negative_prompt"] = negative
    return {"model": IMAGE_MODEL, "input": {"messages": [{"role": "user", "content": [{"text": prompt}]}]},
            "parameters": parameters}


def _compile_prompt(scene, spec, moving, limit, *, opening=""):
    style, morphology, anchors, action, camera, framing = map(
        sanitize_wan_hex_codes, visual_prompt_parts(spec, moving, scene))
    microscopic = microscopic_render(spec, scene)
    palette = []
    if microscopic:
        guide = scope_entity_style_guide(scene, scene.get("entity_style_guide", []))
        palette = list(dict.fromkeys(
            f"{sanitize_wan_hex_codes(layer['entity_name'])} in {hex_to_color_name(layer['color'])}"
            for layer in locked_layer_palette(scene, guide)
        ))
        action = _sanitize_particle_action(action)
    layers = "Layers outside inward: " + ", ".join(palette) if palette else ""
    action = action.strip()
    if moving and not action:
        raise ValueError("Wan I2V requires a complete single_motion_action")
    width_rule = scene.get("observable_contract", {}).get("relative_width", {})
    if moving and width_rule.get("fixed_framing"):
        framing = f"Lock viewpoint and keep {width_rule['reference']} at its opening screen width. " + framing
    framing_text = ". ".join(filter(None, (framing, layers)))
    support = ("Keep the subject's existing physical support and contact unchanged through the final pose."
               if moving and framing else "")
    core = ". ".join(filter(None, (style.rstrip("."), opening.rstrip("."), action.rstrip("."),
                                   framing_text, support)))
    if len(core) > limit:
        raise ValueError("Wan prompt budget cannot fit the complete action and required framing or layers; "
                         "rewrite single_motion_action as one shorter sentence")
    optional_room = limit - len(core) - 2
    optional = compact_wan_prompt(". ".join(filter(None, (morphology, anchors, camera))),
                                  min(optional_room, 380) if microscopic else optional_room)
    seen = {_clause_key(clause) for clause in re.split(r"[,;.!?]", core)}
    optional = ". ".join(clause for clause in optional.split(". ")
                         if _clause_key(clause) not in seen)
    return ". ".join(filter(None, (core, optional)))


def wan_error_details(error):
    return {name: getattr(error, name) for name in
            ("http_status", "provider_code", "provider_message", "provider_request_id")
            if getattr(error, name, None) is not None}


def _check_response(response):
    try:
        response.raise_for_status()
    except requests.HTTPError as error:
        try:
            body = response.json()
        except ValueError:
            body = None
        body = body if isinstance(body, dict) else {}
        error.http_status = response.status_code
        error.provider_code = body.get("code") or f"HTTP_{response.status_code}"
        error.provider_message = body.get("message") or response.text[:400]
        error.provider_request_id = body.get("request_id") or response.headers.get("x-request-id")
        raise


def compact_retry_needed(rejected):
    text = f"{rejected.get('provider_code', '')} {rejected.get('provider_message', '')}"
    return rejected.get("http_status") == 400 and bool(re.search(
        r"parameter|invalid.?input|length|too long|prompt|参数|长度|过长", text, re.I))


class WanError(RuntimeError):
    def __init__(self, code):
        self.provider_code = str(code)
        super().__init__("Wan service: " + self.provider_code)


class WanVisualEngine:
    def __init__(self, ledger, session=None):
        self.ledger = ledger
        self.session = session or requests.Session()

    def image_request(self, scene, spec):
        return self.opening_request(scene, spec)[0]

    def opening_request(self, scene, spec):
        initial, scoped, removed = opening_prompt_state(scene, spec)
        opening = sanitize_wan_hex_codes(initial)
        prompt = media_prompt("opening_frame", dict(scene=scene, spec=scoped, opening=opening))
        underscore_free = sanitize_wan_hex_codes(negative_prompt(scoped, scene))
        negative = compact_wan_negative_prompt(underscore_free)
        if opening and opening.rstrip(".") not in prompt:
            raise ValueError("The final image request lost its opening-state declaration")
        payload = image_payload(prompt, negative=negative)
        anchors = scene.get("entity_visual_anchor", {})
        audit = {"initial_state": initial, "initial_state_source": "observable_contract.initial_state",
                 "anchor_sources": {key: row.get("source_scene_id") for key, row in anchors.items()},
                 "inherited_fields": ["component_shape", "layer_structure", "material", "palette"] if anchors else [],
                 "removed_conflicting_clauses": removed, "request_sha256": digest(payload)}
        return payload, audit

    def video_request(self, scene, spec, keyframe, *, strict=False):
        # Wan3.0 does not document a negative_prompt parameter.
        return {"model": VIDEO_MODEL,
                "input": {"prompt": media_prompt("animate_frame", dict(scene=scene, spec=spec, strict=strict)),
                          "media": [{"type": "first_frame", "url":
                                     "data:image/png;base64," + base64.b64encode(keyframe.read_bytes()).decode()}]},
                "parameters": {"resolution": "480P", "duration": 5, "ratio": "adaptive",
                               "audio": False, "watermark": False, "prompt_extend": False}}

    def keyframe(self, scene, spec, folder):
        payload, audit = self.opening_request(scene, spec)
        folder.mkdir(parents=True, exist_ok=True)
        save(folder / "opening_prompt_audit.json", audit)
        prompt = payload["input"]["messages"][0]["content"][0]["text"]
        path = folder / "keyframe.png"
        link, meta = self._request("wan_t2i", scene["scene_id"], folder, payload, prompt, digest(payload))
        if not path.exists():
            download = folder / "keyframe_download"
            self._download(link, download)
            with Image.open(download) as image:
                if abs(image.width / image.height - 16 / 9) > .03:
                    raise WanError("UNEXPECTED_IMAGE_RATIO")
                image.convert("RGB").save(path)
        save(folder / "keyframe_asset.json", meta | {"sha256": digest(path), "path": path.name})
        return path

    def motion(self, scene, spec, keyframe, approval, folder, *, strict=False):
        if (approval.get("passed") is not True or approval.get("spatial_topology_pass") is not True
            or approval.get("keyframe_sha256") != digest(keyframe)):
            raise ValueError("Image-to-video requires this exact approved keyframe")
        payload = self.video_request(scene, spec, keyframe, strict=strict)
        prompt = payload["input"]["prompt"]
        path = folder / "wan_raw.mp4"
        identity = digest({"prompt": prompt, "keyframe_sha256": digest(keyframe)})
        link, meta = self._request("wan_i2v", scene["scene_id"], folder, payload, prompt, identity)
        if not path.exists():
            self._download(link, path)
        save(folder / "video_asset.json", meta | {"sha256": digest(path), "path": path.name,
             "keyframe_source": approval.get("keyframe_source", "wan_t2i")})
        return path

    def _request(self, provider, scene_id, folder, payload, prompt, identity=None):
        _require(("DASHSCOPE_API_KEY", "WAN_WORKSPACE_ID"))
        workspace = os.environ["WAN_WORKSPACE_ID"]
        if not re.fullmatch(r"[a-zA-Z0-9-]+", workspace):
            raise ValueError("Invalid WAN_WORKSPACE_ID")
        base = f"https://{workspace}.cn-beijing.maas.aliyuncs.com/api/v1"
        headers = {"Authorization": "Bearer " + os.environ["DASHSCOPE_API_KEY"],
                   "Content-Type": "application/json"}
        folder.mkdir(parents=True, exist_ok=True)
        submission = folder / f"{provider}_submission.json"
        identity = identity or digest(prompt)
        existing = load(submission)
        if existing and existing["sha256"] != identity:
            raise ValueError("Wan request changed inside an immutable attempt")
        if existing and existing.get("response"):
            value = existing["response"]
        else:
            if existing:
                raise WanError("AMBIGUOUS_SUBMISSION")
            negative = payload["parameters"].get("negative_prompt", "")
            metrics = {"prompt_chars": len(prompt), "negative_prompt_chars": len(negative),
                       "prompt_hex_literals": len(HEX_COLOR.findall(prompt)),
                       "negative_prompt_hex_literals": len(HEX_COLOR.findall(negative))}
            if metrics["prompt_hex_literals"] or metrics["negative_prompt_hex_literals"]:
                raise ValueError("Wan generation payload contains a literal HEX color")
            def send(call_id):
                record = {"sha256": identity, "call_id": call_id, "prompt": prompt,
                          "negative_prompt": negative, **metrics}
                save(submission, record)
                video = provider == "wan_i2v"
                endpoint = ("video-generation/video-synthesis" if video else
                            "multimodal-generation/generation")
                response = self.session.post(
                    base + "/services/aigc/" + endpoint, json=payload,
                    headers=headers | ({"X-DashScope-Async": "enable"} if video else {}),
                    timeout=120, allow_redirects=False,
                )
                try:
                    _check_response(response)
                except requests.HTTPError as error:
                    save(folder / "rejected.json", {"reason": str(error), **metrics, **wan_error_details(error)})
                    raise
                reply = response.json()
                if reply.get("code") or not isinstance(reply.get("output"), dict):
                    raise WanError(reply.get("code") or "MISSING_OUTPUT")
                save(submission, record | {"response": reply})
                return reply, reply.get("usage"), {"request_id": reply.get("request_id"),
                       "task_id": reply["output"].get("task_id"), "model": payload["model"]}
            def retry_submit(error):
                # A lost response may hide a submitted generation. Only repeat known rejections
                # or connection failures that occurred before sending the POST.
                return is_transient(error) and (http_status(error) is not None or
                                                isinstance(error, requests.ConnectTimeout))
            value = self.ledger.call(provider, "submit", scene_id, {"input_sha256": identity, **metrics},
                                     send, retryable=retry_submit)
            existing = load(submission)
        if provider == "wan_t2i":
            images = [item["image"] for choice in value["output"].get("choices", [])
                      for item in choice["message"]["content"] if item.get("image")]
            if len(images) != 1:
                raise WanError("MISSING_IMAGE")
            return images[0], {"model": payload["model"], "prompt": prompt,
                              "request_id": value.get("request_id"), "usage": value.get("usage")}
        task_id = value["output"]["task_id"]
        if not re.fullmatch(r"[a-zA-Z0-9-]+", task_id):
            raise WanError("INVALID_TASK_ID")
        status_path = folder / "wan_i2v_status.json"
        status = load(status_path, {})
        for _ in range(120):
            if status.get("output", {}).get("task_status") in {"SUCCEEDED", "FAILED", "CANCELED", "UNKNOWN"}:
                break
            def poll():
                response = self.session.get(base + "/tasks/" + task_id, headers=headers, timeout=30,
                                            allow_redirects=False)
                _check_response(response)
                return response.json()

            status = self.ledger.poll((existing or {}).get("call_id"), poll)
            save(status_path, status)
            if status.get("output", {}).get("task_status") in {"PENDING", "RUNNING"}:
                time.sleep(5)
        output = status.get("output", {})
        if output.get("task_status") != "SUCCEEDED" or not output.get("video_url"):
            raise WanError(output.get("code") or output.get("task_status") or "POLL_INCOMPLETE")
        usage = status.get("usage")
        for row in self.ledger.rows:
            if row.get("task_id") == task_id:
                row.update(usage=usage, task_status="SUCCEEDED")
                save(self.ledger.path, self.ledger.rows)
        return output["video_url"], {"model": payload["model"], "prompt": prompt,
                                     "task_id": task_id, "usage": usage}

    def _download(self, url, path):
        if urlparse(url).scheme != "https":
            raise WanError("INSECURE_OUTPUT_URL")
        working = path.with_suffix(".partial")
        with self.session.get(url, timeout=90, stream=True, allow_redirects=False) as result:
            result.raise_for_status()
            if result.status_code != 200:
                raise WanError("OUTPUT_DOWNLOAD_FAILED")
            with working.open("wb") as target:
                for chunk in result.iter_content(chunk_size=1 << 18):
                    target.write(chunk)
        os.replace(working, path)


def review_keyframe(models, scene, spec, keyframe, *, references=()):
    from ...planning.style import MICRO, infer_visual_scale, locked_layer_palette, scope_entity_style_guide
    from ...planning.visual_spec import MACRO_GUIDANCE, MICRO_GUIDANCE, MORPHOLOGY_FIDELITY, NATURAL_CONTEXT

    contract = scene["observable_contract"]
    guide = scope_entity_style_guide(scene, scene.get("entity_style_guide", []))
    scale = infer_visual_scale(scene, guide)
    palette = locked_layer_palette(scene, guide) if scale == MICRO else []
    context = {"entity_style_guide": guide, "visual_scale": scale, "locked_layer_palette": palette,
               "visual_morphology_reference": scope_entity_style_guide(
                   scene, scene.get("visual_morphology_reference", [])),
               "entity_visual_anchor": scene.get("entity_visual_anchor", {}), "entity_morphology": spec["entity_morphology"],
               "forbidden_errors": contract["forbidden_errors"],
               "initial_state": contract["initial_state"], "visible_action": contract.get("visible_action"),
               "end_state": contract.get("end_state")}
    prompt = """Inspect this actual no-text biomedical image.
Return JSON {morphology_pass:bool,no_embedded_text_pass:bool,spatial_topology_pass:bool,
initial_state_pass:bool,actionable_fix:string,entity_appearances:[{entity,outline_geometry,layer_order,material,layer_palette:[HEX]}]}.
For approved core subjects visible in the scoped style guide, describe their observed
invariant appearance in entity_appearances. List exact declared HEX colors by layer,
outermost first. Describe the outer contour, layer order and material without current
size, pose, motion, orientation or direction. Omit entities you cannot characterize.
Independently verify the visible object morphology, absence of text,
and containment, attachment and connectivity relationships. For a stated containment or connection, the entire subject and relevant boundaries
must visibly demonstrate the specified spatial relationship. Reject separated boundaries,
missing contacts, or subjects in front of or outside their required enclosing space. Ambiguous or uninspectable containment must fail.
On a topology failure, name the concrete composition change needed. Isolated subjects with
no container must still have coherent spatial relationships.
Hard blocker: compare initial_state, visible_action and end_state. The actual opening
image must show the pre-transition baseline pose, geometry, integrity and declared
baseline hue. If it already shows the resulting deformation, collapse, loss of
integrity or degraded color that should develop during the action, or the baseline
cannot be verified, set initial_state_pass and morphology_pass to false. In
actionable_fix, specify the baseline pose, geometry and hue to restore. If the
contract declares a steady state, verify that baseline with no required change.
"""
    prompt += "\n" + MORPHOLOGY_FIDELITY + (
        " Set morphology_pass = false if the actual image violates that geometry, topology or appearance."
    )
    natural=scene.get("archetype")=="natural_motion"
    prompt += "\n" + (NATURAL_CONTEXT if natural else FULL_SUBJECT_FRAMING) + (
        " If an external subject is clipped at the tip, apex, base or a key moving end, "
        "set spatial_topology_pass = false and ask for wider framing."
    )
    if scale == MICRO:
        prompt += "\n" + MICRO_GUIDANCE + (
            " Verify characteristic non-spherical contours and the correct nested layer topology. "
            "Missing or visually merged layers fail. Minor hue or brightness shifts around a declared HEX "
            "alone must not fail morphology when layer boundaries and color identities are clear."
        )
    else:
        prompt += "\n" + (NATURAL_CONTEXT if natural else MACRO_GUIDANCE)
    if references or getattr(references, "assignments", None):
        from ...retrieval.textbook_figures import reference_rules

        prompt += "\n" + reference_rules(references)
        context = context | {"source_assignments": getattr(references, "assignments", [])}
    review = models.vision("keyframe_review", prompt, keyframe, scene["scene_id"], context=context,
                           **({"references": references} if references else {}))
    flags = ("morphology_pass", "no_embedded_text_pass", "spatial_topology_pass")
    if contract.get("visible_action") and contract.get("end_state"):
        flags += ("initial_state_pass",)
    if review.get("initial_state_pass") is False:
        review["morphology_pass"] = False
    if context["entity_visual_anchor"]:
        review["entity_visual_anchor"] = context["entity_visual_anchor"]
    return review | {"visual_scale": scale, "locked_layer_palette": palette, "keyframe_sha256": digest(keyframe), "textbook_reference_sha256": [digest(path) for path in references],
                     "passed": all(review.get(name) is True for name in flags)}
