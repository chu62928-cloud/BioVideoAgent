"""Normalize author data and assemble reproducible primitive modules without importing them."""
import ast
import json
import re
from dataclasses import dataclass
from pprint import pformat

from .behavior_checks import DELAYED_PROBE, PROBE_NAMES
from .behavior_profiles import behavior_profile, normalize_separation_probes, probe_names, profile_capabilities
from ..harness.visual_limits import validate_visual_limits
from .evolution_gate import (BASE_EXPORTS, BEHAVIOR_EXPORTS, EXPORTS, HOST_PRELUDE_CODE, LEGACY_HOST_PRELUDE_CODE,
                             uses_host_labels, parse_source, prepare_host_logic, validate_logic, words)

MANIFEST_FIELDS = {"name", "summary", "visual_conventions", "prompt", "example_spec"}
_HOST_VALIDATOR = """def validate(ir, *, labels_required=False):
    c = ValidationCollector()
    if not c.add(isinstance(ir, dict), f"{NAME}: expected dict, got {type(ir).__name__}"):
        c.raise_if_any(NAME)
    c.check_choice(ir, NAME, "archetype", [NAME])
    c.raise_if_any(NAME)
    payload = {key: value for key, value in ir.items() if key != "archetype"}
    result = validate_payload(payload, labels_required=labels_required)
    if result is None:
        return payload
    check(isinstance(result, dict) and "archetype" not in result,
          "validate_payload must return a dict containing only payload fields")
    return result
"""
_LABEL_VALIDATOR = """def validate(ir, *, labels_required=False):
    c = ValidationCollector()
    if not c.add(isinstance(ir, dict), f"{NAME}: expected dict, got {type(ir).__name__}"):
        c.raise_if_any(NAME)
    c.check_choice(ir, NAME, "archetype", [NAME])
    c.raise_if_any(NAME)
    payload = {key: value for key, value in ir.items() if key not in ("archetype", "label_events")}
    ids = validate_payload(payload)
    check(isinstance(ids, (list, set)) and all(isinstance(key, str) and key for key in ids),
          "validate_payload must return a list or set of nonempty entity IDs")
    c.add(len(ids) == len(set(ids)), "validate_payload returned duplicate entity IDs")
    c.labels({"label_events": ir.get("label_events", [])}, ids, required=ids if labels_required else ())
    c.raise_if_any(NAME)
    if "label_events" in ir:
        payload["label_events"] = ir["label_events"]
    return payload
"""
_HOST_VALIDATOR_AST = ast.dump(ast.parse(_HOST_VALIDATOR).body[0])
# The prior generated wrapper did not permit a None return.
_LEGACY_VALIDATOR_AST = ast.dump(ast.parse(_HOST_VALIDATOR.replace(
    "    if result is None:\n        return payload\n", "")).body[0])
_LABEL_VALIDATOR_AST = ast.dump(ast.parse(_LABEL_VALIDATOR).body[0])


def _payload_validator(nodes):
    return next((node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == "validate_payload"), None)


@dataclass(frozen=True)
class PrimitiveManifest:
    name: str
    summary: str
    visual_conventions: str
    prompt: str
    example_spec: dict
    capabilities: tuple[str, ...] = ()
    behavior_probes: dict | None = None
    visual_limits: dict | None = None

    def exports(self, host_fields=()):
        fields = self.example_spec.keys() - set(host_fields)
        exports = dict(NAME=self.name, SUMMARY=self.summary, VISUAL_CONVENTIONS=self.visual_conventions,
                       PROMPT=self.prompt, EXAMPLE_SPEC=self.example_spec, ALLOWED_FIELDS=tuple(sorted(fields)))
        if self.behavior_probes:
            exports.update(CAPABILITIES=self.capabilities, BEHAVIOR_PROBES=self.behavior_probes)
        if self.visual_limits is not None:
            exports["VISUAL_LIMITS"] = self.visual_limits
        return exports


def _text(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(filter(None, map(_text, value)))
    if isinstance(value, dict):
        return "; ".join(f"{key}: {text}" for key, item in sorted(value.items())
                         if (text := _text(item)))
    if type(value) in (bool, int, float):
        return str(value)
    return ""


def _normalize_probes(probes, name, example):
    fields = {"product_color", "reference_colors", "disjoint_color_counts", *PROBE_NAMES}
    if not isinstance(probes, dict) or probes.keys() - {"connector_color", DELAYED_PROBE} != fields:
        raise ValueError(f"behavior_probes must contain {sorted(fields)}")
    colors = probes["reference_colors"]
    if not isinstance(colors, (list, tuple)) or not colors or len(colors) > 3:
        raise ValueError("Declare one to three continuous primary reference colors. Exclude connectors, rungs and decorative colors.")
    palette = [probes["product_color"], *colors]
    if any(not isinstance(c, str) or not re.fullmatch(r"#[0-9A-Fa-f]{6}", c) for c in palette):
        raise ValueError("Use #RRGGBB probe colors")
    if len({c.upper() for c in palette}) != len(palette):
        raise ValueError("Probe color roles must be distinct")
    counts = probes["disjoint_color_counts"]
    if not isinstance(counts, dict) or counts.keys() != set(palette):
        raise ValueError(f"disjoint_color_counts must contain only the primary colors {palette}. "
                         "Exclude connector, rung and decoration colors from both disjoint_color_counts and reference_colors.")
    if counts[palette[0]] != 2 or any(type(n) is not int or not 1 <= n <= 32 for n in counts.values()):
        raise ValueError("Count exactly two product groups and a positive number of groups for each primary reference color.")
    normalized = {key: probes[key] for key in probes.keys() - set(PROBE_NAMES)}
    if "connector_color" in probes:
        connector = probes["connector_color"]
        if (not isinstance(connector, str) or not re.fullmatch(r"#[0-9A-Fa-f]{6}", connector)
                or connector.upper() in {c.upper() for c in palette}):
            raise ValueError("behavior_probes.connector_color must be distinct from the primary palette")
    for key, channels in zip(PROBE_NAMES, (0, 1, 2, 2)):
        spec = probes[key]
        if (not isinstance(spec, dict) or not spec.keys() <= example.keys()
                or type(spec.get("channels")) is not int or spec["channels"] != channels
                or spec.get("opening_mode") != ("local" if key == PROBE_NAMES[1] else "full")):
            raise ValueError(f"{key} must use the example schema, channels={channels} and the required opening_mode")
        normalized[key] = spec | {"archetype": name}
    if DELAYED_PROBE in probes:
        spec = probes[DELAYED_PROBE]
        if (not isinstance(spec, dict) or not spec.keys() <= example.keys()
                or type(spec.get("channels")) is not int or spec["channels"] not in (1, 2)
                or spec.get("opening_mode") not in ("full", "local")):
            raise ValueError("delayed_onset_spec must use the example schema and channels=1 or 2")
        for key in ("opening", "growth"):
            if spec.get(key) != [0, 1]:
                raise ValueError(f"delayed_onset_spec.{key} must be [0, 1]")
            pair = spec.get(key + "_window")
            if (not isinstance(pair, list) or len(pair) != 2
                    or not all(type(value) in (float, int) for value in pair)
                    or not .35 < pair[0] < pair[1] <= .95):
                raise ValueError(f"delayed_onset_spec.{key}_window must start after .35 and finish by .95")
        normalized[DELAYED_PROBE] = spec | {"archetype": name}
    return json.loads(json.dumps(normalized, allow_nan=False))


def _profile_probes(capabilities, probes, name, example):
    profile = behavior_profile(capabilities)
    return (normalize_separation_probes(probes, name, example) if profile == "separation"
            else _normalize_probes(probes, name, example))


def normalize_manifest(raw, banned_topic_tokens=(), registered_names=()):
    extended = MANIFEST_FIELDS | {"behavior_probes", "capabilities"}
    if not isinstance(raw, dict) or raw.keys() - {"visual_limits"} not in (MANIFEST_FIELDS, extended):
        raise ValueError(f"manifest must contain {sorted(MANIFEST_FIELDS)} with both optional behavior fields")
    name = raw["name"]
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{2,47}", name):
        raise ValueError("manifest.name must be a 3–48 character lower-case abstract identifier")
    if words(name) & set(banned_topic_tokens):
        raise ValueError(f"Topic-specific manifest.name: {name}")
    if name in registered_names:
        raise ValueError(f"Choose a new abstract plugin name: {name} is registered")
    text = {}
    for field in ("summary", "visual_conventions", "prompt"):
        value = raw[field]
        text[field] = _text(value)
        if not isinstance(value, (str, dict, list)) or not text[field]:
            raise ValueError(f"manifest.{field} must contain nonempty text")
    example = raw["example_spec"]
    if not isinstance(example, dict) or not example:
        raise ValueError("manifest.example_spec must be a nonempty JSON object")
    example = json.loads(json.dumps(example | {"archetype": name}, sort_keys=True, allow_nan=False))
    capabilities, probes = (), None
    if "behavior_probes" in raw:
        declared = raw["capabilities"]
        if not isinstance(declared, (list, tuple)) or not all(isinstance(c, str) for c in declared):
            raise ValueError("Declare a list of capabilities measured by the host")
        profile = behavior_profile(declared)
        capabilities = tuple(sorted(profile_capabilities(profile)))
        probes = _profile_probes(capabilities, raw["behavior_probes"], name, example)
    limits = validate_visual_limits(raw["visual_limits"]) if "visual_limits" in raw else None
    if limits is not None:
        names = probe_names(behavior_profile(capabilities)) if probes else ()
        specs = [example, *(probes[key] for key in names if key in probes)]
        if any(isinstance(spec.get("label_events"), list) and len(spec["label_events"]) > limits["max_managed_labels"]
               for spec in specs):
            raise ValueError("Example or behavior probe exceeds visual_limits.max_managed_labels")
        if probes and (len(probes["reference_colors"]) > limits["max_reference_colors"] or limits["max_output_colors"] < 1):
            raise ValueError("Behavior probe primary palette exceeds visual_limits color bounds")
    if probes and behavior_profile(capabilities) == "separation" and (
            limits is None or limits.get("max_attachment_colors") != 1 or not limits["supports_extra_sprites"]
            or limits["max_reference_colors"] != 1 or limits["max_output_colors"] != 1
            or limits["max_managed_labels"] != 2):
        raise ValueError("Separation profile requires one hue per track, output and attachment, two labels and supports_extra_sprites=true")
    return PrimitiveManifest(name, **text, example_spec=example, capabilities=capabilities,
                             behavior_probes=probes, visual_limits=limits)


def assemble_primitive_module(manifest, logic_code, *, banned_topic_tokens=(), record_stripped=None):
    if isinstance(manifest, dict):
        manifest = normalize_manifest(manifest, banned_topic_tokens)
    tree, stripped = prepare_host_logic(logic_code, banned_topic_tokens)
    validator = _payload_validator(tree.body)
    host_labels = validator is not None and uses_host_labels(validator)
    host_fields = ("archetype", "label_events") if host_labels else ("archetype",) if validator else ()
    exports = manifest.exports(host_fields)
    constants = "\n".join(f"{key} = {pformat(value, sort_dicts=True)}" for key, value in exports.items())
    wrapper = _LABEL_VALIDATOR if host_labels else _HOST_VALIDATOR if validator else ""
    if wrapper:
        wrapper += "\n"
    source = f"{HOST_PRELUDE_CODE}\n{constants}\n\n{wrapper}{ast.unparse(tree)}\n"
    parse_source(source)
    if stripped and record_stripped is not None:
        record_stripped(stripped)
    return source


def read_primitive_metadata(source, banned_topic_tokens=()):
    """Read the unchanged on-disk export format of both current and older plugins."""
    tree = parse_source(source)
    metadata = {}
    prelude = next((value for value in (HOST_PRELUDE_CODE, LEGACY_HOST_PRELUDE_CODE) if source.startswith(value)), "")
    prelude_lines = prelude.count("\n")
    logic = []
    for node in tree.body:
        if node.lineno <= prelude_lines:
            continue
        if not isinstance(node, ast.Assign) or not any(
                isinstance(target, ast.Name) and target.id in EXPORTS for target in node.targets):
            logic.append(node)
            continue
        if len(node.targets) != 1 or node.targets[0].id in metadata:
            raise ValueError("Use one assignment per exported constant")
        metadata[node.targets[0].id] = ast.literal_eval(node.value)
    if metadata.keys() - {"VISUAL_LIMITS"} not in (BASE_EXPORTS, BASE_EXPORTS | BEHAVIOR_EXPORTS):
        raise ValueError("Missing plugin SDK exports")
    name = metadata["NAME"]
    if (not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{2,63}", name)
            or words(name) & set(banned_topic_tokens)):
        raise ValueError("Invalid registered NAME")
    for field in ("SUMMARY", "PROMPT", "VISUAL_CONVENTIONS"):
        if not isinstance(metadata[field], str) or not metadata[field].strip():
            raise ValueError(f"{field} must be a nonempty string")
    fields, example = metadata["ALLOWED_FIELDS"], metadata["EXAMPLE_SPEC"]
    if not isinstance(fields, (list, tuple, set)) or not all(isinstance(field, str) for field in fields):
        raise ValueError("Invalid ALLOWED_FIELDS")
    validator = _payload_validator(logic)
    expected_fields = set(fields)
    if validator:
        wrappers = [node for node in logic if isinstance(node, ast.FunctionDef) and node.name == "validate"]
        host_labels = uses_host_labels(validator)
        valid_wrappers = {_LABEL_VALIDATOR_AST} if host_labels else {_HOST_VALIDATOR_AST, _LEGACY_VALIDATOR_AST}
        if not prelude or len(wrappers) != 1 or ast.dump(wrappers[0]) not in valid_wrappers:
            raise ValueError("Expected exactly the host-generated validate wrapper")
        host_fields = {"archetype", "label_events"} if host_labels else {"archetype"}
        if expected_fields & host_fields:
            raise ValueError("Payload fields cannot contain host-owned envelope fields")
        expected_fields |= host_fields
        logic.remove(wrappers[0])
    if not isinstance(example, dict) or example.get("archetype") != name or not example.keys() <= expected_fields:
        raise ValueError("Invalid EXAMPLE_SPEC archetype or fields")
    if "BEHAVIOR_PROBES" in metadata:
        metadata["BEHAVIOR_PROBES"] = _profile_probes(metadata["CAPABILITIES"], metadata["BEHAVIOR_PROBES"], name, example)
    if "VISUAL_LIMITS" in metadata:
        metadata["VISUAL_LIMITS"] = validate_visual_limits(metadata["VISUAL_LIMITS"])
    validate_logic(ast.Module(body=logic, type_ignores=[]), banned_topic_tokens, legacy_imports=not prelude)
    return metadata
