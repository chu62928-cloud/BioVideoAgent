"""Executable planning constraints. Detailed rendering IR remains plugin-owned."""
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

FIELD_RULES = {
    "open_medium": (("diffuse",), ("outward",)),
    "selective_membrane": (("diffuse", "osmosis_net_flow"), ("left_to_right", "right_to_left")),
    "equilibrium_exchange": (("dynamic_equilibrium",), ("balanced_zero",)),
}
BARRIERS = ("none", "permeable", "semi_permeable")
SPECIES_LIMIT = 2
APERTURES = ("curtain_cover", "radial_aperture", "paired_pore", "hinged_valve")
SIDES = ("left", "right", "top")
ROLES = ("actuator", "nerve", "stimulus", "context")
HOLDS = {"forward": "open", "reverse_blocked": "closed"}


class Intent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    rules: ClassVar[dict]

    @classmethod
    def view(cls):
        schema = cls.model_json_schema()
        fields = {k: {a: b for a, b in item.items() if a != "title"}
                  for k, item in schema["properties"].items()}
        return {"render_intent": fields, "required": schema["required"], "rules": cls.rules}

    @classmethod
    def check(cls, raw, labels, state_count):
        try:
            intent = cls.model_validate(raw)
        except ValidationError as exc:
            return [(".".join(map(str, e["loc"])), e["msg"]) for e in exc.errors(include_url=False)]
        return list(intent.problems(labels, state_count))


class GradientIntent(Intent):
    mode: Literal[tuple(FIELD_RULES)]
    species: list[str] = Field(min_length=1, max_length=SPECIES_LIMIT)
    barrier: Literal[BARRIERS]
    retained: list[str]
    direction: str
    rules = {
        "directions_per_mode": {m: v[1] for m, v in FIELD_RULES.items()},
        "retained": "Subset of species. If nonempty use semi_permeable.",
        "open_medium": "Single central region, no membrane.",
        "two_region_labels": "Include both compartments and each species; barrier label optional.",
        "arrow": "Built in by default for net movement. Balanced exchange has no single net arrow.",
        "producer_fields": ["field_mode", "phases", "label_events", "show_arrow", "arrow_scale"],
    }

    def problems(self, labels, state_count):
        if self.direction not in FIELD_RULES[self.mode][1]:
            yield "direction", f"Choose from {FIELD_RULES[self.mode][1]} for {self.mode}"
        if self.mode == "open_medium" and self.barrier != "none":
            yield "barrier", "Use none in open_medium"
        if self.retained and self.barrier != "semi_permeable":
            yield "barrier", "An impermeant species requires semi_permeable"
        if not set(self.retained) <= set(self.species):
            yield "retained", "Only reference declared species"
        if len(set(self.species)) != len(self.species) or any(not s.strip() for s in self.species):
            yield "species", "Use distinct nonempty species names"
        required = len(self.species) + (0 if self.mode == "open_medium" else 2)
        if len(set(labels)) < required:
            yield "diagram_labels", f"Need at least {required} distinct labels for species and compartments"


class ApertureIntent(Intent):
    mode: Literal[APERTURES]
    dot_sides: list[Literal[SIDES]] = Field(max_length=len(SIDES))
    flow: Literal["none", *HOLDS]
    flow_during: Literal["none", "open", "closed", "moving"]
    rules = {
        "native_dots": {"roles": ROLES, "placement": "one per side", "activation": "white outline only"},
        "flow_mode": "hinged_valve", "stable_hold_for_flow": HOLDS,
        "flow_during": "none for no tracers; otherwise use only a stable hold, never gate motion.",
        "arrows": False, "producer_fields": ["mechanism_mode", "auxiliary_structures", "flow_cue", "label_events"],
    }

    def problems(self, labels, state_count):
        if len(self.dot_sides) != len(set(self.dot_sides)):
            yield "dot_sides", "Use each side at most once"
        if self.flow != "none" and self.mode != self.rules["flow_mode"]:
            yield "flow", "Tracer flow requires hinged_valve"
        hold = HOLDS.get(self.flow, "none")
        if self.flow_during != hold:
            yield "flow_during", f"Use {hold} for {self.flow}; no flow during rotation"
        if self.dot_sides and len(set(labels)) < 2 + len(self.dot_sides):
            yield "diagram_labels", "Label both main structures and each peripheral dot"
