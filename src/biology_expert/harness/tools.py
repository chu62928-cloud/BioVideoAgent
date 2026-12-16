"""Agent-visible tool contracts. Runtime services supply lesson-specific I/O."""
import json
import math
import re
from pathlib import Path
from jsonschema import validate

from ..renderers.flow_chain import LayoutConflict
from ..agents.planner import locked_layer_palette
from ..state import digest


PALETTE = ("#CBD5E1", "#94A3B8", "#334155", "#E2E8F0", "#1E293B", "#22C55E", "#F59E0B",
           "#E11D48", "#2588EB", "#A855F7", "#FDE047", "#67E8F9", "#FB7185", "#D8B4FE")
HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
COLOR_CONTRAST_ERROR = re.compile(r"must be distinct|rgb channel diff|colou?r (?:contrast|separation)", re.I)
COLOR_FIELD = re.compile(r"\bcolors\.([\w-]+)")
DRAFT_STRUCTURE_ERROR = re.compile(r"missing=|extra=|requires two fractions|\bexpected\b|\brequires?\b|\bmust be\b", re.I)
AUXILIARY_ROLES = {"connector", "auxiliary", "grid", "divider", "guide", "accent"}
PRIMARY_ROLES = {"reference", "output", "attachment", "primary", "main"}
ADDITIVE_COLOR_CONTROLS = {"output": "growth", "attachment": "attachment"}
REFERENCE_ROLE = re.compile(
    r"\b(?:reference|parental|(?:non[- ]?)?template) (?:tracks?|rails?|paths?|strands?|structures?)\b", re.I
)
PRODUCT_ROLE = re.compile(r"\b(?:new|output|product|synthesized|growing|complementary)\b", re.I)
SCHEMA_ANCHOR_RULE = (
    "Use ONLY these exact keys and value types; do not invent extra keys. "
    "Submit them inside update_scene_spec.spec. The host binds archetype. "
    "Read state_windows and event_windows as tool feedback. Put timing values in the schema's own fields. "
)


HANDOFF_RULES = (
    "For a same-primitive cut use previous_scene_handoff. Start each carried state at its prior terminal value. "
    "To hold it, write [end, end] and use a full-span window [0.0, 1.0]. Continue new changes from end. "
    "Replay an earlier state only when this scene explicitly declares a reset or replay. "
    "Prefer reusing colors of visible carried roles and compatible scalar settings. "
    "Use the current storyboard palette when a previously disabled role becomes visible. "
    "Never copy *_window or label_events.start_frac from the previous scene; "
    "recompute all fractions using THIS scene's duration. "
)


DRAFT_TO_RENDER = (
    "Draft validated and saved (unrendered). Call render_and_check_l0 next to render and evaluate this draft; "
    "do not call update_scene_spec again before rendering."
)
DUPLICATE_UNRENDERED_DRAFT = (
    "This exact draft is already saved on disk and has NOT been rendered yet. "
    "Your next tool call MUST be render_and_check_l0."
)
TIME_ANCHOR_RULE = (
    "Use state_time_anchors as the timeline for this shot. Example specs demonstrate field types, not action timing. "
    "For an action that starts in a later state, set its *_window[0] to that state's start_frac. "
    "Use the intended completion boundary for *_window[1] and retain the initial pose until onset. "
    "Use label_time_anchors for declared label onsets. For another timed label, use a current state or action onset. "
)


def _finite_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def state_time_anchors(contract):
    duration = contract.get("duration")
    if not _finite_number(duration) or duration <= 0:
        return []
    anchors = []
    for row in (contract.get("states") or contract.get("state_time_anchors") or []):
        if not isinstance(row, dict) or not isinstance(row.get("state_id"), str):
            continue
        start = row.get("start", row.get("start_s"))
        end = row.get("end", row.get("end_s"))
        if _finite_number(start) and _finite_number(end) and 0 <= start < end <= duration:
            anchors.append({"state_id":row["state_id"],"start_s":start,"end_s":end,
                            "start_frac":round(start/duration,6),"end_frac":round(end/duration,6)})
    return anchors


def label_time_anchors(contract, states):
    if not states:
        return []
    duration = contract["duration"]
    starts = {state["state_id"]:state["start_s"] for state in states}
    labels = contract.get("diagram_labels") or []
    texts = (row.get("text") if isinstance(row, dict) else row for row in labels)
    declared = {text.strip().casefold():text for text in texts if isinstance(text, str)}
    events = [row for row in labels if isinstance(row, dict)]
    events.extend(row for row in (contract.get("events") or [])
                  if isinstance(row, dict) and row.get("kind", "label") == "label")
    anchors = {}
    for event in events:
        text = event.get("text", event.get("label"))
        if not isinstance(text, str) or (key := text.strip().casefold()) not in declared:
            continue
        state_id = event.get("state_id")
        start = event.get("start_s", starts.get(state_id) if isinstance(state_id, str) else None)
        if _finite_number(start) and 0 <= start < duration:
            anchors[key] = {"text":declared[key],"start_s":start,"start_frac":start/duration}
    return list(anchors.values())


def scene_timing_context(contract):
    states = state_time_anchors(contract)
    return {"state_time_anchors":states, "label_time_anchors":label_time_anchors(contract, states)}


def _numeric_pair(value):
    return isinstance(value, list) and len(value) == 2 and all(map(_finite_number, value))


def _check_label_timing(ir, contract):
    labels = ir.get("label_events")
    if not isinstance(labels, list) or not labels:
        return []
    timing = scene_timing_context(contract)
    duration = contract.get("duration")
    starts = {row["start_s"] for row in timing["state_time_anchors"]}
    if len(starts) < 2:
        return []
    anchors = sorted({0.0, *(start/duration for start in starts),
                      *(value[0] for key,value in ir.items() if key.endswith("_window")
                        and _numeric_pair(value) and 0 <= value[0] < value[1] <= 1)})
    explicit = {row["text"].strip().casefold():row for row in timing["label_time_anchors"]}
    errors = []
    for index, event in enumerate(labels):
        fraction = event.get("start_frac") if isinstance(event, dict) else None
        if not _finite_number(fraction) or not 0 <= fraction <= 1:
            continue
        seconds = fraction*duration
        prefix = (f"label_events[{index}] (target={event.get('target_id')!r}) start_frac={fraction} "
                  f"resolves to {seconds:.2f}s in this {duration:.1f}s scene")
        text = event.get("text")
        expected = explicit.get(text.strip().casefold()) if isinstance(text, str) else None
        if expected and abs(seconds-expected["start_s"]) > .35 + 1e-9:
            errors.append(f"{prefix}, but the label contract requires {expected['start_s']:.2f}s. "
                          f"Use target_frac={expected['start_frac']:.6f}.")
            continue
        valid = sorted({*anchors, expected["start_frac"]}) if expected else anchors
        if fraction > 0 and min(abs(fraction-anchor) for anchor in valid) > .025 + 1e-9:
            choices = ", ".join(f"{anchor:.4f} ({anchor*duration:.1f}s)" for anchor in valid)
            errors.append(f"{prefix}, which misses all state/action onset anchors. "
                          f"Use one of this scene's exact anchors: [{choices}].")
    return errors


def _carry_field(key):
    return key != "label_events" and not key.endswith("_window")


def producer_scene_view(state, compiled_plugins):
    previous = state.get("previous_scene_closing_state")
    if not previous or state["contract"].get("archetype") not in compiled_plugins:
        return state
    return state | {"previous_scene_closing_state": previous | {
        group: {key:value for key,value in previous.get(group, {}).items() if _carry_field(key)}
        for group in ("approved_spec","visible")
    }}


def previous_scene_handoff(state, compiled_plugins):
    previous = state.get("previous_scene_closing_state")
    archetype = state["contract"].get("archetype")
    if not previous or previous["archetype"] != archetype or archetype not in compiled_plugins:
        return {}
    spec = previous["approved_spec"]
    return {
        "previous_scene_handoff": {
            "scene_id": previous["scene_id"],
            "archetype": archetype,
            "colors": spec.get("colors", {}),
            "terminal_values": {key: value[1] for key, value in spec.items()
                                if _carry_field(key) and _numeric_pair(value)},
            "scalar_controls": {key: value for key, value in spec.items()
                                if key != "archetype" and _carry_field(key) and type(value) in (str, int, float, bool)},
        }
    }


def _rgb(value):
    if isinstance(value, str) and HEX_COLOR.fullmatch(value):
        return tuple(bytes.fromhex(value[1:]))
    return None


def _rgb_distance(left, right):
    return max(abs(a-b) for a,b in zip(left, right))


def _contrasting_colors(used):
    canvas = _rgb("#080D15")
    for color in PALETTE:
        rgb = _rgb(color)
        if _rgb_distance(rgb, canvas) >= 45 and all(_rgb_distance(rgb, other) >= 80 for other in used):
            yield color


def _locked_color_keys(colors, palette):
    if isinstance(palette, dict):
        names = set(palette)
        unnamed_rgb = {_rgb(value) for key, value in palette.items() if key not in colors}
    else:
        names, unnamed_rgb = set(), set()
        for row in palette:
            if isinstance(row, str):
                if row in colors:
                    names.add(row)
                else:
                    unnamed_rgb.add(_rgb(row))
            elif isinstance(row, dict):
                key = row.get("key", row.get("entity_name"))
                if isinstance(key, str) and key in colors:
                    names.add(key)
                else:
                    unnamed_rgb.add(_rgb(row.get("color")))
    unnamed_rgb.discard(None)
    return {key for key, value in colors.items() if key in names or _rgb(value) in unnamed_rgb}


def _repair_palette(colors, error, palette, inactive_colors):
    rgb_values = {key: rgb for key, value in colors.items() if (rgb := _rgb(value)) is not None}
    conflict_keys = set()
    for line in str(error).splitlines():
        if COLOR_CONTRAST_ERROR.search(line):
            conflict_keys.update(COLOR_FIELD.findall(line))
    if not conflict_keys:
        for left, left_rgb in rgb_values.items():
            conflict_keys.update(key for key, rgb in rgb_values.items()
                                 if left != key and _rgb_distance(left_rgb, rgb) < 65)

    locked = _locked_color_keys(colors, palette)
    inactive, auxiliary, unlocked = [], [], []
    for key in sorted((conflict_keys & rgb_values.keys()) - locked):
        role = set(re.split(r"[_-]", key.casefold()))
        if key in inactive_colors:
            inactive.append(key)
        elif role & AUXILIARY_ROLES:
            auxiliary.append(key)
        elif locked and not role & PRIMARY_ROLES:
            unlocked.append(key)
    for key in inactive + auxiliary + unlocked:
        used = [rgb for other, rgb in rgb_values.items() if other != key]
        replacement = next(_contrasting_colors(used), None)
        if replacement and replacement != colors[key]:
            return key, replacement
    return None


def _locked_reference_rgb(palette):
    if isinstance(palette, dict):
        return _rgb(palette.get("reference"))
    explicit, inferred = set(), set()
    for row in palette:
        if not isinstance(row, dict) or (rgb := _rgb(row.get("color"))) is None:
            continue
        name = row.get("entity_name", row.get("entity", "")).replace("_", " ")
        geometry = row.get("geometry", "")
        if "reference" in (row.get("key"), row.get("role"), name.casefold()):
            explicit.add(rgb)
        elif not PRODUCT_ROLE.search(name) and (REFERENCE_ROLE.search(name) or
                (not PRODUCT_ROLE.search(geometry) and REFERENCE_ROLE.search(geometry))):
            inferred.add(rgb)
    colors = explicit or inferred
    return next(iter(colors)) if len(colors) == 1 else None


def _reference_placeholder_issue(plugin, ir, locked_palette, scene):
    if getattr(plugin, "visual_limits", {}).get("max_reference_colors") != 1:
        return None
    colors = ir.get("colors")
    current = _rgb(colors.get("reference")) if isinstance(colors, dict) else None
    example = getattr(plugin, "example_specs", {}).get("default", {}).get("colors", {})
    if current is None or len(set(current)) != 1 or current != _rgb(example.get("reference")):
        return None
    locked = _locked_reference_rgb(locked_palette)
    if locked is None and scene:
        locked = _locked_reference_rgb(scene.get("entity_style_guide", []))
    if locked and max(locked) - min(locked) >= 60 and _rgb_distance(current, locked) >= 60:
        return (f"colors.reference={colors['reference']} copies the placeholder from EXAMPLE_SPEC. "
                f"Use the storyboard's locked reference color #{bytes(locked).hex().upper()}.")
    return None


def validate_draft(plugin, ir, *, locked_palette=(), auto_adjusted_colors=None,
                   auto_normalized_windows=None, scene=None):
    errors = _check_label_timing(ir, scene) if scene is not None else []
    if palette_issue := _reference_placeholder_issue(plugin, ir, locked_palette, scene):
        errors.append(palette_issue)
    normalized = {}
    for key, initial_and_final in ir.items():
        if key.endswith("_window") or not _numeric_pair(initial_and_final):
            continue
        window_key = f"{key}_window"
        window = ir.get(window_key)
        if _numeric_pair(window) and window[0] > .05 and abs(initial_and_final[1] - initial_and_final[0]) < 1e-6:
            if initial_and_final == [0, 0] and window[0] < window[1] <= 1:
                normalized[window_key] = {"from": window, "to": [0.0, 1.0]}
                continue
            errors.append(
                f"{key}={initial_and_final} is static and contradicts delayed {key}_window={window}; "
                f"use a changing range such as [0.0, 1.0] to animate at {window[0]}, "
                f"or set {key}_window=[0.0, 1.0] if holding a static state from t=0."
            )
    if errors:
        raise ValueError("\n".join(errors))
    ir = ir | {key: change["to"] for key, change in normalized.items()}
    original = ir
    inactive_colors = {color for color, control in ADDITIVE_COLOR_CONTROLS.items()
                       if _numeric_pair(ir.get(control)) and ir[control] == [0, 0]}
    adjustments = {}
    first_error = last_error = None
    for attempt in range(3):
        try:
            validated = plugin.validate(ir)
        except ValueError as error:
            last_error = error
            if first_error is None:
                first_error = error
            colors = ir.get("colors")
            if attempt == 2 or not isinstance(colors, dict) or not COLOR_CONTRAST_ERROR.search(str(error)):
                break
            repair = _repair_palette(colors, error, locked_palette, inactive_colors)
            if repair is None:
                break
            key, replacement = repair
            adjustments[key] = {"from":original["colors"][key], "to":replacement}
            ir = ir | {"colors": colors | {key:replacement}}
        else:
            if auto_adjusted_colors is not None:
                auto_adjusted_colors.update(adjustments)
            if auto_normalized_windows is not None:
                auto_normalized_windows.update(normalized)
            return validated

    message = str(first_error)
    if first_error is not last_error and str(last_error) != message:
        message += "\nValidation after the auxiliary color adjustment also reported:\n" + str(last_error)
    colors = original.get("colors")
    if isinstance(colors, dict) and COLOR_CONTRAST_ERROR.search(message):
        used = [rgb for value in colors.values() if (rgb := _rgb(value)) is not None]
        if used:
            options = list(_contrasting_colors(used))[:3]
            if options:
                message += ("\nSuggested high-contrast replacement hex values "
                            f"(RGB diff >= 80 against current colors): {json.dumps(options)}")
    if DRAFT_STRUCTURE_ERROR.search(message):
        anchor = plugin.draft_schema() if hasattr(plugin, "draft_schema") else None
        if anchor is not None:
            message += ("\nAllowed top-level spec keys: " + json.dumps(anchor["allowed_top_level_keys"])
                        + "\nExample spec (JSON): " + anchor["example_spec_json"])
    if message == str(first_error):
        raise first_error
    raise ValueError(message) from first_error


def schema(**fields):
    return {"type":"object","properties":fields,"required":list(fields),"additionalProperties":False}


ENVELOPE_KEYS = {
    "states", "captions", "entity_style_guide", "diagram_labels", "duration",
    "forbidden_errors", "presentation", "modality_route", "view_mode", "visual_scale",
    "title", "design", "route_reason", "observable_contract", "continuity_from_previous", "events",
}

TEXT = {"type":"string","minLength":1}
SCENE = schema(scene_id=TEXT)
PARAMETERS = {
    "inspect_scene_state": SCENE,
    "manage_sprite": schema(entity_id=TEXT,mode={"enum":["fetch","regenerate_t2i"]},reject_reason={"type":"string"}),
    "update_scene_spec": schema(scene_id=TEXT,archetype=TEXT,spec={"type":"object"}),
    "render_and_check_l0": SCENE,
    "request_l1_review": SCENE,
    "escalate_to_director": schema(scene_id=TEXT,reason=TEXT,conflicting_requirements={"type":"array","items":TEXT}),
    "declare_gap_and_stop": schema(scene_id=TEXT,missing_capability=TEXT,evidence=TEXT),
}
PARAMETERS["manage_sprite"]["required"].remove("reject_reason")


RESULTS = {
    "inspect_scene_state": {"type":"object","required":["contract","draft","sprites","candidate","rejected","budget"]},
    "manage_sprite": schema(ok={"const":True},sprite_sha256=TEXT),
    "update_scene_spec": schema(ok={"const":True},candidate_fingerprint=TEXT,previously_rejected={"type":"boolean"},
                                state_windows={"type":"array"},event_windows={"type":"array"},
                                stripped_envelope_keys={"type":"array","items":TEXT}),
    "render_and_check_l0": schema(ok={"type":"boolean"},candidate_id=TEXT,report={"type":"object"},ready_for_l1={"type":"boolean"}),
    "request_l1_review": {"type":"object","required":["ok","verdict"],"properties":{
        "ok":{"const":True},"verdict":{"enum":["PASS","REVISE","SERVICE_INTERRUPTED"]},"report":{"type":"object"}},
        "additionalProperties":False},
    "escalate_to_director": schema(ok={"const":True},contract={"type":"object"}),
    "declare_gap_and_stop": schema(ok={"const":True}),
}
RESULTS["update_scene_spec"]["properties"].update(
    auto_adjusted_colors={"type":"object","additionalProperties":schema(**{"from":TEXT,"to":TEXT})},
    auto_normalized_windows={"type":"object","additionalProperties":schema(**{
        key: {"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2} for key in ("from","to")
    })},
    message=TEXT, next_tool={"const":"render_and_check_l0"}, draft_already_saved={"type":"boolean"},
)


ERROR_RESULT = schema(ok={"const":False},error=TEXT)
ERROR_RESULT["properties"]["hint"] = TEXT
REJECTED_CUT_VIDEO = {
    "ok":False,
    "error":"NO_OP_IDENTICAL_TO_CUT_REJECTED_VIDEO",
    "hint":"Change parameters that visibly correct the cut and render again. The previous draft changes produced identical video bytes.",
}


class SceneTools:
    schemas = {name: {"parameters":params, "returns":{"anyOf":[RESULTS[name],ERROR_RESULT]}}
               for name,params in PARAMETERS.items()}

    def __init__(self,runner):
        self.runner = runner
        self.ledger = runner.ledger

    def execute(self,sid,name,args):
        result = getattr(self,name)(sid,**{k:v for k,v in args.items() if k!="scene_id"})
        validate(result,self.schemas[name]["returns"])
        return result

    def inspect_scene_state(self,sid):
        state = self.runner.inspect(sid)
        compiled = self.runner.registry.compiled_plugins()
        return producer_scene_view(state, compiled) | previous_scene_handoff(state, compiled) | {"approved_archetype":state["contract"].get("archetype"), "has_saved_draft":bool(state["draft"])}

    def manage_sprite(self,sid,entity_id,mode,reject_reason=""):
        state = self.runner.inspect(sid,full=True)
        nodes = state.get("draft",{}).get("spec",{}).get("nodes",[])
        token = entity_id.strip().casefold()
        matches = [n for n in nodes if n["id"].strip().casefold()==token]
        if not matches:
            matches = [n for n in nodes if n["entity_name"].strip().casefold()==token]
        if nodes and len(matches)!=1:
            raise ValueError(f"Unknown or ambiguous draft entity {entity_id!r}; valid entities are {[n['id'] for n in nodes]}")
        if matches:
            entity_id = matches[0]["id"]
        asset = self.runner.services.sprite(state,entity_id,mode,reject_reason)
        path = Path(asset["path"])
        sha = digest(path)
        old = state["sprites"].get(entity_id,{})
        if mode=="regenerate_t2i" and sha==old.get("sha256"):
            return {"ok":False,"error":"UNCHANGED_SPRITE"}
        sprites = state["sprites"] | {entity_id:asset | {"sha256":sha}}
        self._draft_change(sid,"sprites",sprites)
        return {"ok":True,"sprite_sha256":sha}

    def _draft_change(self,sid,column,value):
        assert column in {"draft","sprites"}
        encoded = json.dumps(value,sort_keys=True)
        if json.loads(self.ledger.scene(sid)[column]) == value:
            return False
        self.ledger.db.execute(f"""UPDATE scenes SET {column}=?,status='NEEDS_PRODUCE',
            active_candidate_id=NULL,approved_candidate_id=NULL,updated_at=unixepoch() WHERE scene_id=?""",(encoded,sid))
        return True

    def update_scene_spec(self,sid,archetype,spec):
        plugin = self.runner.registry.plugins[archetype]
        state = self.runner.inspect(sid)
        contract = state["contract"]
        previous = state.get("previous_scene_closing_state") or {}
        if archetype == "hinge_valve_aperture" and previous.get("archetype") == archetype:
            expected_mode = previous["approved_spec"]["mechanism_mode"]
            if spec.get("mechanism_mode") != expected_mode:
                raise ValueError(f"Adjacent mechanism shots must preserve mechanism_mode={expected_mode}")
        declared = contract.get("archetype")
        if declared and declared != archetype:
            raise ValueError("Use the archetype approved in the storyboard")
        if declared:
            if spec.get("archetype", archetype) != archetype:
                raise ValueError("Conflicting archetypes in tool arguments and spec")
            spec = spec | {"archetype": archetype}
        stripped = sorted((spec.keys() & ENVELOPE_KEYS) - plugin.allowed_fields) if plugin.allowed_fields is not None else []
        full_contract = json.loads(self.ledger.scene(sid)["contract"])
        palette = full_contract.get("locked_layer_palette")
        if palette is None:
            guide = full_contract.get("entity_style_guide", [])
            palette = locked_layer_palette(full_contract, guide)
        adjusted, normalized = {}, {}
        valid = validate_draft(plugin, {k:v for k,v in spec.items() if k not in stripped},
                               locked_palette=palette, auto_adjusted_colors=adjusted,
                               auto_normalized_windows=normalized,
                               scene=full_contract if archetype in self.runner.registry.compiled_plugins() else None)
        draft = {"archetype":archetype,"spec":valid}
        changed = self._draft_change(sid,"draft",draft)
        fp = self.runner.fingerprint(sid)
        rejected = self.ledger.is_rejected_fingerprint(sid,fp)
        rendered = self.ledger.db.execute(
            "SELECT 1 FROM candidates WHERE scene_id=? AND candidate_fingerprint=? LIMIT 1", (sid,fp)).fetchone()
        render_hint = {}
        if not rejected and not rendered:
            render_hint = {"next_tool":"render_and_check_l0","draft_already_saved":not changed,
                           "message":DRAFT_TO_RENDER if changed else DUPLICATE_UNRENDERED_DRAFT}
        state_windows = [{k: state[k] for k in ("state_id","start_frac","end_frac")}
                         for state in state_time_anchors(full_contract)]
        event_windows = []
        for group in ("transitions","edges","phases","node_events","label_events","flow_cue"):
            rows = draft["spec"].get(group) or []
            if isinstance(rows,dict):
                rows = [rows]
            for index,row in enumerate(rows):
                event_windows.append({"event":f"{group}[{index}]"} | {
                    k:row[k] for k in ("id","from","to","node_id","target_id","start_frac","end_frac") if k in row})
        return {"ok":True,"candidate_fingerprint":fp,"previously_rejected":rejected,
                "state_windows":state_windows,"event_windows":event_windows,"stripped_envelope_keys":stripped} | {
                    key: value for key, value in (("auto_adjusted_colors", adjusted),
                                                  ("auto_normalized_windows", normalized)) if value
                } | render_hint

    def render_and_check_l0(self,sid):
        fp = self.runner.fingerprint(sid)
        if self.ledger.is_rejected_fingerprint(sid,fp):
            return {"ok":False,"error":"NO_OP_IDENTICAL_TO_REJECTED_CANDIDATE"}
        rejected_hashes = self.ledger.rejected_cut_video_sha256(sid)
        current = self.ledger.candidate(sid)
        if current.get("candidate_fingerprint")==fp and self.runner.intact(current):
            if current["video_sha256"] in rejected_hashes:
                return REJECTED_CUT_VIDEO.copy()
            return {"ok":bool(current["l0_passed"]),"candidate_id":current["candidate_id"],
                    "ready_for_l1":bool(current["l0_passed"]) and current["l1_verdict"] not in ("PASS","REVISE"),
                    "report":json.loads(current["l0_report_json"])}
        state = self.runner.inspect(sid,full=True)
        draft = state["draft"]
        if not draft or "archetype" not in draft:
            declared = state["contract"].get("archetype")
            return {"ok":False,"error":f"NO_DRAFT_SAVED: call update_scene_spec first for archetype {declared!r}."}
        plugin = self.runner.registry.plugins[draft["archetype"]]
        if draft["archetype"] in self.runner.registry.compiled_plugins():
            errors = _check_label_timing(draft["spec"], state["contract"])
            if errors:
                return {"ok":False,"error":"\n".join(errors)}
        folder = self.ledger.root/"harness_candidates"/digest([sid,fp])
        folder.mkdir(parents=True,exist_ok=True)
        try:
            code = plugin.compile(draft["spec"],state["contract"],folder,self.runner.services.context(state))
        except LayoutConflict as error:
            return {"ok":False,"error":f"LAYOUT_CONFLICT: {error.details}. Shorten the overflowing label text via update_scene_spec and retry."}
        video,report = self.runner.services.render(code,state,folder,plugin)
        video = Path(video)
        video_sha256 = digest(video)
        if video_sha256 in rejected_hashes:
            return REJECTED_CUT_VIDEO.copy()
        cid = self.ledger.bind(sid,fp,video,report,video_sha256=video_sha256)
        return {"ok":bool(report.get("passed")),"candidate_id":cid,"ready_for_l1":bool(report.get("passed")),"report":report}

    def request_l1_review(self,sid):
        candidate = self.ledger.candidate(sid)
        if not candidate.get("l0_passed") or not self.runner.intact(candidate):
            return {"ok":False,"error":"L0_OR_ARTIFACT_REQUIRED"}
        if candidate["video_sha256"] in self.ledger.rejected_cut_video_sha256(sid):
            return REJECTED_CUT_VIDEO.copy()
        if candidate.get("l1_verdict") in {"PASS","REVISE"}:
            return {"ok":True,"verdict":candidate["l1_verdict"]}
        prior=self.ledger.db.execute("""SELECT verdict,payload_json FROM reviews
            WHERE scene_id=? AND storyboard_scene_sha256=? AND video_sha256=?
            AND review_stage='l1' AND verdict IN ('PASS','REVISE')""",
            (sid,candidate["storyboard_scene_sha256"],candidate["video_sha256"])).fetchone()
        if prior:
            return self.runner.ingest_review_result(sid,candidate["video_sha256"],"l1",
                                                  prior["verdict"],json.loads(prior["payload_json"]))
        try:
            report = self.runner.services.review(self.runner.inspect(sid,full=True),candidate)
        except (ConnectionError,TimeoutError) as error:
            report = {"verdict":"SERVICE_INTERRUPTED","reason":str(error)}
        return self.runner.ingest_review_result(sid,candidate["video_sha256"],"l1",report["verdict"],report)

    def reconcile_if_needed(self, sid):
        reconcile = getattr(self.runner.services, "reconcile_scene_contract", None)
        if reconcile is None:
            return None
        row = self.ledger.scene(sid)
        scene = json.loads(row["contract"])
        archetype = scene.get("archetype")
        if archetype not in self.runner.registry.compiled_plugins():
            return None
        contract_sha = row["storyboard_scene_sha256"]
        past = self.ledger.reconciliation(sid)
        if past is not None:
            result = json.loads(past["result_json"] or "{}")
            if result.get("reconciled_sha256")==contract_sha and row["status"]=="REVISE":
                candidate = self.ledger.candidate(sid)
                if candidate.get("l1_verdict")=="REVISE":
                    self.runner.stop(sid, "Reconciled contract candidate was rejected at L1")
                    return {"decision":"STOP_AFTER_RECONCILIATION"}
            return None
        findings = self.ledger.recent_l1_blockers(sid, contract_sha)
        if len(findings)!=2 or not all(findings):
            return None
        with self.ledger.lock,self.ledger.db:
            reserved = self.ledger.db.execute(
                "INSERT OR IGNORE INTO contract_reconciliations VALUES(?,?,NULL)", (sid,contract_sha)).rowcount
        if not reserved:
            return None

        limits = self.runner.registry.plugins[archetype].visual_limits
        try:
            result = reconcile(scene, limits, findings)
            if result["decision"]=="RECONCILE_WORDING":
                updated = result.pop("scene")
                self.runner.replace_scene(updated)
                result["reconciled_sha256"] = self.ledger.scene(sid)["storyboard_scene_sha256"]
            elif result["decision"]=="CAPABILITY_GAP":
                self.runner.stop(sid, json.dumps(result), "CAPABILITY_GAP")
        except ValueError as error:
            result = {"decision":"KEEP_CONTRACT","reason":str(error)}
        with self.ledger.db:
            self.ledger.db.execute("UPDATE contract_reconciliations SET result_json=? WHERE scene_id=?",
                                   (json.dumps(result),sid))
        self.ledger.snapshot({"tool_name":"reconcile_scene_contract","scene_id":sid,"observation":result})
        return result

    def escalate_to_director(self,sid,reason,conflicting_requirements):
        scene = self.runner.services.revise(self.runner.inspect(sid,full=True),reason,conflicting_requirements,
                                            self.runner.registry.capability_manifest())
        if scene.get("scene_id")!=sid:
            raise ValueError("Director changed scene identity")
        self.runner.replace_scene(scene)
        return {"ok":True,"contract":scene}

    def declare_gap_and_stop(self,sid,missing_capability,evidence):
        self.runner.stop(sid,json.dumps({"missing_capability":missing_capability,"evidence":evidence}),"CAPABILITY_GAP")
        return {"ok":True}
