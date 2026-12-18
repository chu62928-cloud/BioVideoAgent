"""Validate scene drafts against timing, color and renderer constraints."""
import json
import re

from .context import _finite_number, _numeric_pair, scene_timing_context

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
