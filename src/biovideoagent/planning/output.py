"""Static storyboard fields shared by generation and post-normalization checks.

Only the core is closed over here. Plugins can attach relations, geometry and
timelines. Their context-dependent checks run in planning.validation.
"""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..models.structured import problem

Text = Annotated[str, Field(pattern=r"\S")]


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow", allow_inf_nan=False)


class Style(Record):
    entity: Text
    geometry: Text
    color: Text


class State(Record):
    state_id: Text
    start: float
    end: float
    condition_label: Text
    visual_state: Text


class Caption(Record):
    state_id: Text | None = None
    text: Text


class Observable(Record):
    claim_ids: list[Text] = Field(min_length=1)
    subject_ids: list[Text] = Field(default_factory=list)
    initial_state: Text
    visible_action: Text
    end_state: Text
    forbidden_errors: list[Text] = Field(min_length=1)
    transition: dict | None = Field(None, json_schema_extra={"x-omit-when-unused": True})


class Shot(Record):
    title: Text
    design: Text
    duration: int
    archetype: str | None = None
    modality_route: Text
    route_reason: str = ""
    view_mode: str = Field("schematic", json_schema_extra={"x-new-line": True})
    visual_scale: str | None = None
    diagram_labels: list[Text] = Field(default_factory=list)
    states: list[State] = Field(min_length=1, max_length=4)
    captions: list[Caption] = Field(min_length=1, max_length=3, json_schema_extra={"x-new-line": True})
    events: list[dict] | None = Field(None, json_schema_extra={"x-omit-when-unused": True})
    observable_contract: Observable


class StoryboardDraft(Record):
    entity_style_guide: list[Style] = Field(min_length=1, max_length=12)
    scenes: list[Shot] = Field(min_length=1, max_length=5)


def field_outline(model=StoryboardDraft):
    """Project the schema to the short outline used in the planning prompt."""
    schema = model.model_json_schema(mode="validation")

    def describe(node):
        if "$ref" in node:
            return describe(schema["$defs"][node["$ref"].split("/")[-1]])
        if "items" in node:
            child = describe(node["items"])
            return "[" + child + "]" if child else ""
        if not node.get("properties"):
            return ""
        fields = []
        for key, child in node["properties"].items():
            # Layout and omission hints for the model, not a second field list.
            prefix = "\n" if child.get("x-new-line") else ""
            suffix = "?" if child.get("x-omit-when-unused") else ""
            nested = describe(child)
            fields.append(prefix + key + suffix + (":" + nested if nested else ""))
        return "{" + ",".join(fields) + "}"

    return describe(schema)


def draft_errors(value):
    """Map Pydantic locations onto the existing scene-scoped repair protocol."""
    try:
        StoryboardDraft.model_validate(value)
    except ValidationError as exc:
        for error in exc.errors(include_url=False):
            loc = error["loc"]
            scene = "storyboard"
            if len(loc) >= 2 and loc[0] == "scenes" and isinstance(loc[1], int):
                scene = f"scene_{loc[1] + 1:02}"
                loc = loc[2:] or ("scene",)
            item = problem(loc, error["msg"], None if error["type"] == "missing" else error["input"],
                           code=error["type"])
            yield dict(scene_id=scene, field=item["path"], got=item["received"],
                       expected=item["expected"], code=item["code"])
