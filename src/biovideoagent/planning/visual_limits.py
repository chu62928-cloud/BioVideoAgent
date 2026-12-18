"""Check whether a proposed storyboard respects visual constraints."""
from copy import deepcopy

from .constraints import _text
from .guidance import DIAGRAM, GENERATIVE
from .style import scope_entity_style_guide


def visual_limit_blockers(storyboard, plugin_limits):
    from ..harness.visual_limits import (
        conflicting_kinematics,
        conflicting_template_side,
        explicit_extra_sprite,
        explicit_object_translation,
        single_output_in,
        unsupported_region_fill,
    )

    def texts(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for key, child in value.items():
                if key not in {"forbidden_errors", "allowed_simplifications", "claim_ids", "subject_ids"}:
                    yield from texts(child)
        elif isinstance(value, list):
            for child in value:
                yield from texts(child)

    blockers = []
    for index, shot in enumerate(storyboard["scenes"], 1):
        plugin = shot.get("archetype")
        limits = plugin_limits.get(plugin, {})
        checks = [(key, detect) for key, detect in (
            ("supports_extra_sprites", explicit_extra_sprite),
            ("supports_independent_object_translation", explicit_object_translation),
        ) if limits.get(key) is False]
        unsupported = limits.get("unsupported_kinematics", [])
        side = limits.get("single_channel_side")
        restricted_fill = (limits.get("supports_extra_sprites") is False
                           and limits.get("max_reference_colors") == limits.get("max_output_colors") == 1)
        if shot.get("modality_route") != DIAGRAM or not (checks or unsupported or side):
            continue
        styles = scope_entity_style_guide(shot, shot.get("entity_style_guide") or storyboard.get("entity_style_guide", []))
        local_styles = shot.get("entity_style_guide") or styles
        state_texts = [state.get("visual_state") or "" for state in shot.get("states", [])]
        fields = {"design":shot.get("design"), "entity_style_guide":[e["geometry"] for e in styles],
                  "visual_state":[state.get("visual_state") for state in shot.get("states", [])],
                  "observable_contract":shot.get("observable_contract")}
        sid = shot.get("scene_id", f"scene_{index:02}")
        if side in ("upper", "lower") and single_output_in(shot, state_texts):
            wrong_side = "upper" if side == "lower" else "lower"
            if mismatch := conflicting_template_side(local_styles, state_texts, wrong_side):
                field, subject = mismatch
                blockers.append(f"{sid} {field}: {subject} binds the single output to the {wrong_side} track. "
                                f"Use the {side} track for the active template and align the managed labels "
                                f"with single_channel_side={side}.")
        if restricted_fill and (fill := unsupported_region_fill(local_styles, state_texts)):
            field, description = fill
            blockers.append(f"{sid} {field}: unsupported independent interior fill '{description}'. "
                            "Describe a hollow opening bounded by the reference geometry. "
                            "Remove the separate fill color from the visual states and style guide.")
        for field, value in fields.items():
            for capability, detect in checks:
                match = next((match for text in texts(value) if (match := detect(text))), None)
                if match:
                    blockers.append(f"{sid} {field}: {plugin} has {capability}=false. "
                                    f"Remove the visual promise '{match}' and keep the supported geometry. "
                                    "Explain the context in captions or condition strips using permitted simplifications.")
        fields["forbidden_errors"] = (shot.get("observable_contract") or {}).get("forbidden_errors")
        for capability in unsupported:
            for field, value in fields.items():
                match = next((hit for text in texts(value)
                              if (hit := conflicting_kinematics(text, capability, forbidden=field=="forbidden_errors"))), None)
                if match:
                    blockers.append(f"{sid} {field}: UNSAT {capability}. Visual instruction '{match}' "
                                    "conflicts with realized_geometry_semantics. Align the visual wording to the "
                                    "realized geometry. Record any permitted omission in allowed_simplifications.")
    return blockers


def contract_wording_paths(scene):
    """Writable prose fields, with all claim bindings and timing retained."""
    fields = {"design":("design",)}
    for collection, keys in (
        ("states", ("visual_state","condition_label")),
        ("captions", ("text",)),
        ("entity_style_guide", ("geometry",)),
    ):
        for index, _ in enumerate(scene.get(collection, [])):
            for key in keys:
                fields[f"{collection}[{index}].{key}"] = (collection,index,key)
    for key in ("initial_state","visible_action","end_state","forbidden_errors"):
        fields[f"observable_contract.{key}"] = ("observable_contract",key)
    if (scene.get("observable_contract") or {}).get("transition"):
        for key in ("cue","allowed_change"):
            fields[f"observable_contract.transition.{key}"] = ("observable_contract","transition",key)
    return fields


def reconciled_wording(scene, reply):
    paths = contract_wording_paths(scene)
    edits = reply.get("edits")
    omissions = reply.get("allowed_simplifications")
    if (not isinstance(edits, dict) or not edits or not edits.keys() <= paths.keys()
            or not isinstance(omissions, list) or not omissions or any(not _text(item) for item in omissions)):
        raise ValueError("Require scoped wording edits and explicit allowed_simplifications")
    updated = deepcopy(scene)
    for field, value in edits.items():
        if field == "observable_contract.forbidden_errors":
            if not isinstance(value, list) or not value or any(not _text(item) for item in value):
                raise ValueError("Require a nonempty list of forbidden_errors")
        elif not _text(value):
            raise ValueError("Require nonempty wording")
        *parents, key = paths[field]
        target = updated
        for parent in parents:
            target = target[parent]
        target[key] = value
    if updated == scene:
        raise ValueError("No wording was changed")
    contract = updated["observable_contract"]
    contract["allowed_simplifications"] = list(dict.fromkeys([*contract.get("allowed_simplifications", []),*omissions]))
    return updated


class CapabilityGap(ValueError):
    def __init__(self, required, available, *, conflicts=()):
        self.details = {"required_capabilities": sorted(required),
                        "available_capabilities": available,
                        "recommended_interface": {"capabilities": sorted(required)}}
        if conflicts:
            self.details["non_negotiable_visual_events"] = list(conflicts)
        super().__init__("No eligible plugin supports the required visual capabilities: " + ", ".join(sorted(required)))


def check_visual_intent_capabilities(intent, manifest):
    from ..planning.visual_intent import unsupported_events

    if blocked := unsupported_events(intent, manifest):
        needed = {key for row in blocked for key in row.get("required_capabilities", ())}
        raise CapabilityGap(needed, {key: plugin["capabilities"] for key, plugin in manifest.items()},
                            conflicts=blocked)


def storyboard_visual_intent_blockers(board, intent, manifest):
    from ..planning.visual_intent import omission_blockers

    scenes = board["scenes"]
    names = {s.get("archetype") or ("natural_motion" if s.get("modality_route") == GENERATIVE else None)
             for s in scenes}
    check_visual_intent_capabilities(intent, {name: manifest[name] for name in names if name in manifest})
    return omission_blockers(board, intent)
