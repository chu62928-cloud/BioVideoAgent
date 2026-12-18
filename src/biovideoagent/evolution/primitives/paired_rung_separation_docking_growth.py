import math
import numpy
import numpy as np
from PIL import Image, ImageDraw
from biology_expert.ir_fields import ValidationCollector
from biology_expert.parametric_scene import Samples, check, compile_scene, fraction, identities, mask, windows
from biology_expert.parametric_scene import allocate_label_slots

NAME = 'paired_rung_separation_docking_growth'
SUMMARY = ('Paired tracks with rung connectors separate across their whole span, '
 'optionally receive short docking marks, and then each track grows its own '
 'continuous output pair.')
VISUAL_CONVENTIONS = ('Two continuous reference tracks connected by rungs draw as solid bands. '
 'Separation spreads their y positions, removing all rungs. Optional short '
 "marks move toward each track's inner face, dock, and remain. Growth extends "
 "colored output strokes along each track's own lane, creating a separate "
 'paired output behind the dereferenced path. Opposite direction places the '
 'right origin on the lower track and left origin on the upper track.')
PROMPT = ('Specify separation, attachment, and growth with endpoint pairs and '
 'normalized activation windows separation_window, attachment_window, '
 'growth_window. Use 0 or 1 endpoints for separated tracks, 0 or 1 attachment '
 'marks, and 0 or 1 growth output. Windows should be ordered and '
 'non-overlapping. Colors require roles reference, output, attachment, '
 'connector. Label IDs are upper and lower track centroids.')
EXAMPLE_SPEC = {'archetype': 'paired_rung_separation_docking_growth',
 'attachment': [0, 1],
 'attachment_window': [0.38, 0.56],
 'colors': {'attachment': '#E8A020',
            'connector': '#663399',
            'output': '#2A6EE8',
            'reference': '#7C7C7C'},
 'growth': [0, 1],
 'growth_window': [0.66, 0.88],
 'label_events': [{'start_frac': 0,
                   'target_id': 'upper',
                   'text': 'Upper track'},
                  {'start_frac': 0,
                   'target_id': 'lower',
                   'text': 'Lower track'}],
 'opposite_direction': True,
 'separation': [0, 1],
 'separation_window': [0.08, 0.28]}
ALLOWED_FIELDS = ('attachment',
 'attachment_window',
 'colors',
 'growth',
 'growth_window',
 'opposite_direction',
 'separation',
 'separation_window')
CAPABILITIES = ('continuous_track',
 'full_span_separation',
 'independent_attachment',
 'independent_stage_control',
 'template_guided_growth')
BEHAVIOR_PROBES = {'attachment_color': '#E8A020',
 'attachment_off_spec': {'archetype': 'paired_rung_separation_docking_growth',
                         'attachment': [0, 0],
                         'attachment_window': [0, 1],
                         'colors': {'attachment': '#E8A020',
                                    'connector': '#663399',
                                    'output': '#2A6EE8',
                                    'reference': '#7C7C7C'},
                         'growth': [0, 1],
                         'growth_window': [0, 0.82],
                         'label_events': [{'start_frac': 0,
                                           'target_id': 'upper',
                                           'text': 'Upper track'},
                                          {'start_frac': 0,
                                           'target_id': 'lower',
                                           'text': 'Lower track'}],
                         'opposite_direction': False,
                         'separation': [1, 1],
                         'separation_window': [0, 1]},
 'attachment_only_spec': {'archetype': 'paired_rung_separation_docking_growth',
                          'attachment': [0, 1],
                          'attachment_window': [0.38, 0.66],
                          'colors': {'attachment': '#E8A020',
                                     'connector': '#663399',
                                     'output': '#2A6EE8',
                                     'reference': '#7C7C7C'},
                          'growth': [0, 0],
                          'growth_window': [0, 1],
                          'label_events': [{'start_frac': 0,
                                            'target_id': 'upper',
                                            'text': 'Upper track'},
                                           {'start_frac': 0,
                                            'target_id': 'lower',
                                            'text': 'Lower track'}],
                          'opposite_direction': True,
                          'separation': [1, 1],
                          'separation_window': [0, 1]},
 'connector_color': '#663399',
 'disjoint_color_counts': {'#2A6EE8': 2, '#7C7C7C': 2},
 'dual_full_duplex_spec': {'archetype': 'paired_rung_separation_docking_growth',
                           'attachment': [0, 0],
                           'attachment_window': [0, 1],
                           'colors': {'attachment': '#E8A020',
                                      'connector': '#663399',
                                      'output': '#2A6EE8',
                                      'reference': '#7C7C7C'},
                           'growth': [0, 1],
                           'growth_window': [0, 0.82],
                           'label_events': [{'start_frac': 0,
                                             'target_id': 'upper',
                                             'text': 'Upper track'},
                                            {'start_frac': 0,
                                             'target_id': 'lower',
                                             'text': 'Lower track'}],
                           'opposite_direction': True,
                           'separation': [1, 1],
                           'separation_window': [0, 1]},
 'full_sequence_spec': {'archetype': 'paired_rung_separation_docking_growth',
                        'attachment': [0, 1],
                        'attachment_window': [0.38, 0.56],
                        'colors': {'attachment': '#E8A020',
                                   'connector': '#663399',
                                   'output': '#2A6EE8',
                                   'reference': '#7C7C7C'},
                        'growth': [0, 1],
                        'growth_window': [0.66, 0.88],
                        'label_events': [{'start_frac': 0,
                                          'target_id': 'upper',
                                          'text': 'Upper track'},
                                         {'start_frac': 0,
                                          'target_id': 'lower',
                                          'text': 'Lower track'}],
                        'opposite_direction': True,
                        'separation': [0, 1],
                        'separation_window': [0.08, 0.28]},
 'product_color': '#2A6EE8',
 'reference_colors': ['#7C7C7C'],
 'separate_only_spec': {'archetype': 'paired_rung_separation_docking_growth',
                        'attachment': [0, 0],
                        'attachment_window': [0, 1],
                        'colors': {'attachment': '#E8A020',
                                   'connector': '#663399',
                                   'output': '#2A6EE8',
                                   'reference': '#7C7C7C'},
                        'growth': [0, 0],
                        'growth_window': [0, 1],
                        'label_events': [{'start_frac': 0,
                                          'target_id': 'upper',
                                          'text': 'Upper track'},
                                         {'start_frac': 0,
                                          'target_id': 'lower',
                                          'text': 'Lower track'}],
                        'opposite_direction': False,
                        'separation': [0, 1],
                        'separation_window': [0.08, 0.28]}}
VISUAL_LIMITS = {'grammar_constraints': ['Move both continuous tracks apart across their '
                         'entire length. Draw rungs only on the paired '
                         'starting span.',
                         'Each track can receive one independent short mark '
                         'toward its inner face. Draw no other independent '
                         'object.',
                         'Extend output on each separated track; keep a clear '
                         'empty band between the two completed pairs.'],
 'max_attachment_colors': 1,
 'max_managed_labels': 2,
 'max_output_colors': 1,
 'max_reference_colors': 1,
 'supports_direction_arrows': False,
 'supports_extra_sprites': True,
 'supports_independent_object_translation': False}

def validate(ir, *, labels_required=False):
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

def validate_payload(payload):
    c = ValidationCollector()
    fields = 'separation attachment growth separation_window attachment_window growth_window colors opposite_direction'
    if not c.check_fields(payload, NAME, fields):
        c.raise_if_any(NAME)
    for key in ('separation', 'attachment', 'growth'):
        values = payload[key]
        c.add(isinstance(values, list) and len(values) == 2 and all((fraction(v) for v in values)), f'{key} needs two normalized endpoint values')
        window = payload[key + '_window']
        c.add(isinstance(window, list) and len(window) == 2 and all((fraction(v) for v in window)) and (window[0] < window[1]), f'{key}_window needs two increasing normalized values')
    c.add(type(payload['opposite_direction']) is bool, 'opposite_direction must be a boolean')
    colors = payload['colors']
    keys = ('reference', 'output', 'attachment', 'connector')
    if c.add(isinstance(colors, dict) and set(colors) == set(keys), 'Use the four role colors'):
        rgb = {}
        for key in keys:
            value = colors[key]
            if c.add(isinstance(value, str) and len(value) == 7 and (value[0] == '#') and all((ch in '0123456789abcdefABCDEF' for ch in value[1:])), f'colors.{key} must be #RRGGBB'):
                rgb[key] = [int(value[i:i + 2], 16) for i in (1, 3, 5)]
        for i, key in enumerate(keys):
            for other in keys[i + 1:]:
                if key in rgb and other in rgb:
                    c.add(max((abs(x - y) for x, y in zip(rgb[key], rgb[other]))) >= 60, f'colors.{key} {colors[key]} and colors.{other} {colors[other]} need RGB channel diff >=60')
    c.raise_if_any(NAME)
    return ['upper', 'lower']

def compile_ir(ir, scene, folder, ctx):
    spec = validate(ir, labels_required=bool(scene.get('diagram_labels')))
    anchors = {'upper': (355, 290), 'lower': (355, 430)}
    slots = allocate_label_slots([{'id': e['target_id'], 'text': e['text'], 'target': anchors[e['target_id']], 'side': 'left'} for e in spec.get('label_events', [])])
    objects = [{'id': key, 'role': 'track'} | slots.get(key, {}) for key in anchors]
    return compile_scene(spec, scene, folder, ctx, {'objects': objects, 'control': spec}, draw_frame)

def phase(spec, key, t):
    start, end = spec[key + '_window']
    first, last = spec[key]
    return first + (last - first) * max(0, min(1, (t - start) / (end - start)))

def draw_frame(draw, r, t):
    spec = r['control']
    color = spec['colors']
    separation = phase(spec, 'separation', t)
    docking = phase(spec, 'attachment', t)
    growth = phase(spec, 'growth', t)
    top, bottom = [round(360 + s * (14 + 88 * separation)) for s in (-1, 1)]
    if separation < 0.15:
        for x in range(400, 896, 26):
            draw.line((x, top, x, bottom), fill=color['connector'], width=4)
    for index, y in enumerate((top, bottom)):
        inward = 1 if index == 0 else -1
        backwards = index == 1 and spec['opposite_direction']
        origin, end = (900, 380) if backwards else (380, 900)
        step = -1 if backwards else 1
        if docking > 0:
            other = origin + round(24 * docking) * step
            dy = round(y + inward * (14 + 16 * (1 - docking)))
            draw.rectangle((min(origin, other), dy - 4, max(origin, other), dy + 4), fill=color['attachment'])
        start = origin + step * 25 if docking >= 0.99 else origin
        if growth > 0:
            tip = round(start + growth * (end - start))
            py = y + inward * 14
            draw.line((start, py, tip, py), fill=color['output'], width=9)
    draw.line((380, top, 900, top), fill=color['reference'], width=11)
    draw.line((380, bottom, 900, bottom), fill=color['reference'], width=11)

def audit(video, r):
    spec = r['control']
    samples = Samples(video)
    try:

        def metrics(t):
            image = samples.frame(t)[184:536, 376:906]
            ref = np.where(mask(image, spec['colors']['reference']))[0]
            return [int(ref.size), float(np.percentile(ref, 95) - np.percentile(ref, 5)) if ref.size else 0, int(np.count_nonzero(mask(image, spec['colors']['attachment']))), int(np.count_nonzero(mask(image, spec['colors']['output'])))]
        events = []
        for i, key in enumerate(('separation', 'attachment', 'growth'), 1):
            start, end = spec[key + '_window']
            first, last = spec[key]
            before, after = (metrics(max(0, start - 0.04)), metrics(min(1, end + 0.04)))
            change = last - first
            observed = after[i] - before[i]
            valid = min(before[0], after[0]) > 300
            if i == 1:
                valid = valid and (abs(observed) < 7 if abs(change) <= 0.05 else observed * change > 8)
            elif max(first, last) == 0:
                valid = valid and max(before[i], after[i]) <= 15
            elif abs(change) > 0.05:
                valid = valid and observed * change > 24
            else:
                valid = valid and min(before[i], after[i]) >= 20
            events.append({'id': key, 'passed': bool(valid), 'observed': [before[i], after[i]]})
        return {'passed': all((event['passed'] for event in events)), 'events': events}
    finally:
        samples.cap.release()
