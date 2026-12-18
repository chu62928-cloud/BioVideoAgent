"""Single source of truth for producer tool parameters and return schemas."""

from jsonschema.validators import validator_for

from ..models.structured import OutputError, schema_issues


def schema(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


ENVELOPE_KEYS = {
    "states",
    "captions",
    "entity_style_guide",
    "diagram_labels",
    "duration",
    "forbidden_errors",
    "presentation",
    "modality_route",
    "view_mode",
    "visual_scale",
    "title",
    "design",
    "route_reason",
    "observable_contract",
    "continuity_from_previous",
    "events",
}

TEXT = {"type": "string", "minLength": 1}
SCENE = schema(scene_id=TEXT)
PARAMETERS = {
    "inspect_scene_state": SCENE,
    "manage_sprite": schema(
        entity_id=TEXT, mode={"enum": ["fetch", "regenerate_t2i"]}, reject_reason={"type": "string"}
    ),
    "update_scene_spec": schema(scene_id=TEXT, archetype=TEXT, spec={"type": "object"}),
    "render_and_check_l0": SCENE,
    "request_l1_review": SCENE,
    "escalate_to_director": schema(
        scene_id=TEXT, reason=TEXT, conflicting_requirements={"type": "array", "items": TEXT}
    ),
    "declare_gap_and_stop": schema(scene_id=TEXT, missing_capability=TEXT, evidence=TEXT),
}
PARAMETERS["manage_sprite"]["required"].remove("reject_reason")


RESULTS = {
    "inspect_scene_state": {
        "type": "object",
        "required": ["contract", "draft", "sprites", "candidate", "rejected", "budget"],
    },
    "manage_sprite": schema(ok={"const": True}, sprite_sha256=TEXT),
    "update_scene_spec": schema(
        ok={"const": True},
        candidate_fingerprint=TEXT,
        previously_rejected={"type": "boolean"},
        state_windows={"type": "array"},
        event_windows={"type": "array"},
        stripped_envelope_keys={"type": "array", "items": TEXT},
    ),
    "render_and_check_l0": schema(
        ok={"type": "boolean"}, candidate_id=TEXT, report={"type": "object"}, ready_for_l1={"type": "boolean"}
    ),
    "request_l1_review": {
        "type": "object",
        "required": ["ok", "verdict"],
        "properties": {
            "ok": {"const": True},
            "verdict": {"enum": ["PASS", "REVISE", "SERVICE_INTERRUPTED"]},
            "report": {"type": "object"},
        },
        "additionalProperties": False,
    },
    "escalate_to_director": schema(ok={"const": True}, contract={"type": "object"}),
    "declare_gap_and_stop": schema(ok={"const": True}),
}
RESULTS["update_scene_spec"]["properties"].update(
    auto_adjusted_colors={"type": "object", "additionalProperties": schema(**{"from": TEXT, "to": TEXT})},
    auto_normalized_windows={
        "type": "object",
        "additionalProperties": schema(
            **{
                key: {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
                for key in ("from", "to")
            }
        ),
    },
    message=TEXT,
    next_tool={"const": "render_and_check_l0"},
    draft_already_saved={"type": "boolean"},
)


ERROR_RESULT = schema(ok={"const": False}, error=TEXT)
ERROR_RESULT["properties"]["hint"] = TEXT

TOOL_SCHEMAS = {
    name: {"parameters": params, "returns": {"anyOf": [RESULTS[name], ERROR_RESULT]}}
    for name, params in PARAMETERS.items()
}


def _validator(schema):
    cls = validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


# Compile both sides of every contract once, keeping schemas serializable for the producer.
_INPUT = {name: _validator(item["parameters"]) for name, item in TOOL_SCHEMAS.items()}
_OUTPUT = {name: _validator(item["returns"]) for name, item in TOOL_SCHEMAS.items()}


def validate_call(scene_id, name, arguments):
    if not isinstance(name, str) or name not in _INPUT:
        raise ValueError(f"Unknown scene tool: {name}")
    errors = schema_issues(_INPUT[name], arguments, ("arguments",))
    if errors:
        raise OutputError(errors)
    if arguments.get("scene_id", scene_id) != scene_id:
        raise ValueError("Tool scoped to current scene")


def validate_result(name, result):
    _OUTPUT[name].validate(result)
