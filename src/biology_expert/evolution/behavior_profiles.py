"""Contracts for probes selected by declared visual capabilities."""
import math
import re

from .behavior_checks import BEHAVIOR_CHECKS, DELAYED_PROBE, PROBE_NAMES

TRACK_CAPABILITIES = frozenset({"continuous_track", "template_guided_growth", "independent_stage_control"})
LOCAL_CAPABILITIES = TRACK_CAPABILITIES | {"local_opening"}
SEPARATION_CAPABILITIES = TRACK_CAPABILITIES | {"full_span_separation", "independent_attachment"}
SEPARATION_SELECTORS = SEPARATION_CAPABILITIES - TRACK_CAPABILITIES
SEPARATION_PROBES = ("separate_only_spec", "dual_full_duplex_spec", "attachment_off_spec",
                     "attachment_only_spec", "full_sequence_spec")
SEPARATION_CHECKS = ("substate_absence", "multi_frame_disjoint_groups", "midstate_hold",
                     "delayed_onset_gating", "full_span_separation_check", "independent_attachment_check")


def behavior_profile(capabilities):
    if SEPARATION_SELECTORS & set(capabilities):
        if not SEPARATION_CAPABILITIES <= set(capabilities) or "local_opening" in capabilities:
            raise ValueError(f"Separation profile requires {sorted(SEPARATION_CAPABILITIES)}")
        return "separation"
    if not LOCAL_CAPABILITIES <= set(capabilities):
        raise ValueError(f"Local profile requires {sorted(LOCAL_CAPABILITIES)}")
    return "local"


def profile_capabilities(profile):
    return SEPARATION_CAPABILITIES if profile == "separation" else LOCAL_CAPABILITIES


def profile_checks(profile):
    return SEPARATION_CHECKS if profile == "separation" else BEHAVIOR_CHECKS


def probe_names(profile):
    return SEPARATION_PROBES if profile == "separation" else (*PROBE_NAMES, DELAYED_PROBE)


def _window(pair):
    return (isinstance(pair, (tuple, list)) and len(pair) == 2 and
            all(type(v) in (int, float) and math.isfinite(v) for v in pair)
            and 0 <= pair[0] < pair[1] <= 1)


def normalize_separation_probes(probes, name, example):
    roles = ("reference", "output", "attachment", "connector")
    controls = ("separation", "attachment", "growth")
    windows = tuple(key + "_window" for key in controls)
    fields = {*controls, *windows, "colors"}
    directional = "opposite_direction" in example
    if directional:
        fields.add("opposite_direction")
    if not fields <= example.keys() or len(example.keys() - {"archetype"}) > 10:
        raise ValueError("Separation example needs the three endpoint pairs, three windows, colors and labels")
    fields_with_probes = {"reference_colors", "product_color", "attachment_color", "connector_color",
                          "disjoint_color_counts", *SEPARATION_PROBES}
    if not isinstance(probes, dict) or probes.keys() != fields_with_probes:
        raise ValueError(f"Separation behavior_probes must contain {sorted(fields_with_probes)}")
    colors = example["colors"]
    if not isinstance(colors, dict) or colors.keys() != set(roles) or any(
            not isinstance(v, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", v) for v in colors.values()):
        raise ValueError("Provide four named #RRGGBB calibration colors")
    rgb = [tuple(bytes.fromhex(colors[role][1:])) for role in roles]
    if any(max(abs(a-b) for a,b in zip(first, second)) < 60
           for i, first in enumerate(rgb) for second in rgb[i+1:]):
        raise ValueError("Keep all four calibration colors at least 60 apart in maximum-channel RGB distance")
    header = {"reference_colors": [colors["reference"]], "product_color": colors["output"],
              "attachment_color": colors["attachment"], "connector_color": colors["connector"],
              "disjoint_color_counts": {colors["reference"]: 2, colors["output"]: 2}}
    if any(probes[k] != value for k, value in header.items()):
        raise ValueError("Declare matching calibration colors and exactly two reference and output groups")
    endpoints = (
        ([0, 1], [0, 0], [0, 0]),
        ([1, 1], [0, 0], [0, 1]),
        ([1, 1], [0, 0], [0, 1]),
        ([1, 1], [0, 1], [0, 0]),
        ([0, 1], [0, 1], [0, 1]),
    )
    normalized = dict(header)
    for key, pairs in zip(SEPARATION_PROBES, endpoints):
        spec = probes[key]
        if (not isinstance(spec, dict) or not fields <= spec.keys() or not spec.keys() <= example.keys()
                or spec["colors"] != colors or (directional and type(spec["opposite_direction"]) is not bool)
                or any(spec[c] != pair for c, pair in zip(controls, pairs))
                or any(not _window(spec[window]) for window in windows)):
            raise ValueError(f"{key} must use the common palette, example schema, valid windows and endpoints {pairs}")
        for control, window, pair in zip(controls, windows, pairs):
            if pair[0] != pair[1] and spec[window][1] > .90:
                raise ValueError(f"{key}.{window} must settle by .90")
        normalized[key] = spec | {"archetype": name}
    full = normalized["full_sequence_spec"]
    a, b, c = (full[window] for window in windows)
    if not (.05 < a[0] < a[1] + .04 <= b[0] and b[1] + .04 <= c[0] < c[1] <= .90
            and normalized["attachment_only_spec"]["attachment_window"][0] >= .15
            and (not directional or full["opposite_direction"])):
        raise ValueError("Use distinct ordered full-sequence windows with room to sample and exercise opposite_direction=true")
    return normalized
