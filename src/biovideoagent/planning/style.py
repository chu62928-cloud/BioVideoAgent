"""Visual scale, entity style and palette inheritance."""
import re

from ..state import digest
from .constraints import PlanStructureError, _count, _length, _reporter
from .guidance import DIAGRAM, GENERATIVE


def _check_style_guide(value, report):
    if not isinstance(value, list) or not 1 <= len(value) <= 12:
        report("entity_style_guide", _count(value), "1–12 recurring entity style entries")
    if not isinstance(value, list):
        return
    seen = set()
    layer_positions = set()
    for index, item in enumerate(value):
        path = f"entity_style_guide[{index}]"
        if not isinstance(item, dict):
            report(path, item, "an object")
            continue
        entity, shape, color = (item.get(k) for k in ("entity", "geometry", "color"))
        if not isinstance(entity, str) or not 1 <= len(entity.strip()) <= 60:
            report(f"{path}.entity", _length(entity), "a unique name of 1–60 characters")
        elif entity_key(entity) in seen:
            report(f"{path}.entity", entity, "a unique entity name")
        else:
            seen.add(entity_key(entity))
        if not isinstance(shape, str) or not shape.strip():
            report(f"{path}.geometry", _length(shape), "nonempty drawing description")
        if "layer_order" in item:
            order = item["layer_order"]
            if type(order) is not int or order < 1 or order in layer_positions:
                report(f"{path}.layer_order", order, "a unique positive outer-to-inner layer position")
            else:
                layer_positions.add(order)
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            report(f"{path}.color", color, "a #RRGGBB color")


def validate_style_guide(value):
    errors = []
    _check_style_guide(value, _reporter(errors, "storyboard"))
    if errors:
        raise PlanStructureError(errors)
    return value


def _entity_tokens(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    return tuple(word[:-3] + "y" if len(word) > 4 and word.endswith("ies")
                 else word[:-2] if len(word) > 4 and word.endswith(("ches", "shes", "xes", "zes"))
                 else word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is"))
                 else word for word in words)


def entity_key(name):
    return "_".join(_entity_tokens(name))


def _macro_style_entry(entry):
    description = " ".join(str(entry.get(field, "")) for field in ("entity", "geometry"))
    return bool(MACRO_SCALE.search(description)) and not MICRO_SCALE.search(description)


def scope_entity_style_guide(scene, full_guide, *, inherit_layers=True):
    contract = scene.get("observable_contract", {})
    fields = [scene.get("title"), scene.get("design"), *scene.get("diagram_labels", []),
              *(contract.get(key) for key in ("initial_state", "visible_action", "end_state"))]
    fields.extend(state.get(key) for state in scene.get("states", [])
                  for key in ("visual_state", "condition_label"))
    declared = contract.get("visible_relations", [])
    if isinstance(declared, list):
        fields.extend(row.get(key) for row in declared if isinstance(row, dict)
                      for key in ("source", "target"))
    states = contract.get("entity_states")
    visible_ids = {entity_key(key) for key, state in states.items()
                   if isinstance(key, str) and isinstance(state, dict) and state.get("visible", True) is True
                   } if isinstance(states, dict) else set()
    subjects = contract.get("subject_ids", [])
    if isinstance(subjects, list):
        visible_ids.update(entity_key(key) for key in subjects if isinstance(key, str))
    mentions = [_entity_tokens(field) for field in fields if isinstance(field, str)]
    names = [(item, _entity_tokens(item["entity"])) for item in full_guide]
    # A standalone head noun can refer to an entity only when it is unique.
    # Shared heads require a full phrase match.
    heads = [tokens[-1] for _, tokens in names if tokens]
    scoped = [item for item, tokens in names if tokens and (scene.get("modality_route") != DIAGRAM or not _macro_style_entry(item)) and (
        entity_key(item["entity"]) in visible_ids or any(phrase[i:i+len(tokens)] == tokens for phrase in mentions for i in range(len(phrase)))
        or (len(tokens) > 1 and len(tokens[-1]) >= 4 and heads.count(tokens[-1]) == 1
            and ((tokens[-1],) in mentions or
                 (scene.get("modality_route") == GENERATIVE and
                  any(tokens[-1] in phrase for phrase in mentions))))
    )]

    if not inherit_layers or scene.get("modality_route") != DIAGRAM:
        return scoped
    if scene.get("visual_scale") != MICRO and not any(_ordered_layer(item) for item in scoped):
        return scoped
    layers = sorted((item for item in full_guide if _ordered_layer(item)),
                    key=lambda item: item["layer_order"])
    return layers + [item for item in scoped if not _ordered_layer(item)]


def _ordered_layer(item):
    order = item.get("layer_order")
    return type(order) is int and order > 0 and not _macro_style_entry(item)


MICRO, MACRO = "micro_cellular", "macro_organism"


MICRO_SCALE = re.compile(r"\b(?:microscopic|microcellular|subcellular|cellular|cells?|membranes?|organelles?|molecular|molecules?)\b", re.I)


MACRO_SCALE = re.compile(r"\b(?:macroscopic|whole (?:body|organism|organ|specimen)|posture|limb|gait|organ-scale|tissue-scale)\b", re.I)


def infer_visual_scale(scene, scoped_style_guide):
    explicit = scene.get("visual_scale")
    if explicit in (MICRO, MACRO):
        return explicit
    contract = scene.get("observable_contract", {})
    groups = ((scene.get("title"), scene.get("design")),
              (contract.get("initial_state"), contract.get("end_state")),
              (value for row in scoped_style_guide
               for value in (row.get("entity"), row.get("geometry"))))
    for group in groups:
        description = " ".join(value for value in group if isinstance(value, str)).replace("_", " ")
        if MICRO_SCALE.search(description):
            return MICRO
        if MACRO_SCALE.search(description):
            return MACRO
    return MACRO


def locked_layer_palette(scene, guide):
    ordered = sorted(guide, key=lambda row: row.get("layer_order", 99))
    rows = []
    anchors = scene.get("entity_visual_anchor", {})
    for item in ordered:
        anchor = anchors.get(entity_key(item["entity"]), {}).get("appearance", {})
        colors = anchor.get("layer_palette", [])
        geometry = anchor.get("outline_geometry", item["geometry"])
        for index, color in enumerate(colors or [item["color"]]):
            rows.append({"entity_name": item["entity"], "geometry": geometry if index == 0 else
                         f"Layer {index + 1} in approved topology: {anchor['layer_order']}", "color": color.upper()})
        if item["color"].upper() not in {row["color"] for row in rows if row["entity_name"] == item["entity"]}:
            rows.append({"entity_name": item["entity"], "geometry": item["geometry"], "color": item["color"].upper()})
    return rows


def scene_context(scene, facts):
    guide = scope_entity_style_guide(scene, scene.get("entity_style_guide", []))
    reference = scope_entity_style_guide(scene, scene.get("visual_morphology_reference", []),
                                         inherit_layers=False)
    ids = set(scene["observable_contract"]["claim_ids"])
    anchors = scene.get("entity_visual_anchor", {})
    visual = {}
    if scene.get("modality_route") == GENERATIVE or scene.get("visual_scale") in (MICRO, MACRO):
        scale = infer_visual_scale(scene, guide + reference)
        visual["visual_scale"] = scale
        if scale == MICRO:
            visual["locked_layer_palette"] = locked_layer_palette(scene, guide)
    return {
        **visual,
        **({"entity_visual_anchor": anchors} if anchors else {}),
        "scene": scene | visual | {"entity_style_guide": guide, "visual_morphology_reference": reference},
        "visual_morphology_reference": reference,
        "entity_style_guide": guide,
        "state_time_anchors": [{k: state[k] for k in ("state_id", "start", "end", "visual_state")
                                if k in state} for state in scene.get("states", [])],
        "fact_sheet_sha256": digest(facts),
        "claims": [claim for claim in facts["claims"] if claim["id"] in ids],
        "forbidden_outcomes": facts.get("forbidden_outcomes", []),
        "allowed_simplifications": facts.get("allowed_simplifications", []),
    }
