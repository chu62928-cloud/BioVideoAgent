import math
import numpy
import numpy as np
from PIL import Image, ImageDraw
from biology_expert.ir_fields import ValidationCollector
from biology_expert.parametric_scene import Samples, check, compile_scene, fraction, identities, mask, windows
from biology_expert.parametric_scene import allocate_label_slots

NAME = 'paired_local_span_growth'
SUMMARY = ('Paired fixed reference tracks with rungs on both closed flanks locally open '
 'a selected span; one or two output traces grow inside that span along the '
 'exposed inner side of each template.')
VISUAL_CONVENTIONS = ('Two neutral reference tracks remain visible with rungs on closed flanks. The '
 'selected local span opens, exposing inner sides. Enabled output traces grow '
 'inside the opening along the inner side of each reference, in one shared '
 'output color. Connectors/rungs in connector color remain on closed flanks.')
PROMPT = ('opening_mode is full or local. local_window is the normalized affected span '
 'when local. opening and growth are [start,end] endpoint pairs. '
 'opening_window and growth_window independently control normalized onset and '
 'completion times, default [0,1]. channels is 0,1,2. colors provides '
 'reference, output, and connector hex colors. Use upper and lower label IDs.')
EXAMPLE_SPEC = {'archetype': 'paired_local_span_growth',
 'channels': 2,
 'colors': {'connector': '#526370',
            'output': '#2588EB',
            'reference': '#A8A8A8'},
 'growth': [0.0, 1.0],
 'growth_window': [0.0, 1.0],
 'label_events': [{'start_frac': 0.0,
                   'target_id': 'upper',
                   'text': 'Upper path'},
                  {'start_frac': 0.0,
                   'target_id': 'lower',
                   'text': 'Lower path'}],
 'local_window': [0.12, 0.88],
 'opening': [0.0, 1.0],
 'opening_mode': 'full',
 'opening_window': [0.0, 0.9]}
ALLOWED_FIELDS = ('channels',
 'colors',
 'growth',
 'growth_window',
 'local_window',
 'opening',
 'opening_mode',
 'opening_window')
CAPABILITIES = ('continuous_track',
 'independent_stage_control',
 'local_opening',
 'template_guided_growth')
BEHAVIOR_PROBES = {'connector_color': '#526370',
 'delayed_onset_spec': {'archetype': 'paired_local_span_growth',
                        'channels': 2,
                        'colors': {'connector': '#526370',
                                   'output': '#2588EB',
                                   'reference': '#A8A8A8'},
                        'growth': [0.0, 1.0],
                        'growth_window': [0.55, 0.9],
                        'label_events': [{'start_frac': 0.0,
                                          'target_id': 'upper',
                                          'text': 'Upper path'},
                                         {'start_frac': 0.0,
                                          'target_id': 'lower',
                                          'text': 'Lower path'}],
                        'local_window': [0.12, 0.88],
                        'opening': [0.0, 1.0],
                        'opening_mode': 'local',
                        'opening_window': [0.45, 0.85]},
 'disjoint_color_counts': {'#2588EB': 2, '#A8A8A8': 2},
 'dual_channel_full_spec': {'archetype': 'paired_local_span_growth',
                            'channels': 2,
                            'colors': {'connector': '#526370',
                                       'output': '#2588EB',
                                       'reference': '#A8A8A8'},
                            'growth': [0.3, 1.0],
                            'growth_window': [0.0, 1.0],
                            'label_events': [{'start_frac': 0.0,
                                              'target_id': 'upper',
                                              'text': 'Upper path'},
                                             {'start_frac': 0.0,
                                              'target_id': 'lower',
                                              'text': 'Lower path'}],
                            'local_window': [0.12, 0.88],
                            'opening': [1.0, 1.0],
                            'opening_mode': 'full',
                            'opening_window': [0.0, 0.9]},
 'hold_completed_spec': {'archetype': 'paired_local_span_growth',
                         'channels': 2,
                         'colors': {'connector': '#526370',
                                    'output': '#2588EB',
                                    'reference': '#A8A8A8'},
                         'growth': [1.0, 1.0],
                         'growth_window': [0.0, 1.0],
                         'label_events': [{'start_frac': 0.0,
                                           'target_id': 'upper',
                                           'text': 'Upper path'},
                                          {'start_frac': 0.0,
                                           'target_id': 'lower',
                                           'text': 'Lower path'}],
                         'local_window': [0.12, 0.88],
                         'opening': [1.0, 1.0],
                         'opening_mode': 'full',
                         'opening_window': [0.0, 0.9]},
 'product_color': '#2588EB',
 'reference_colors': ['#A8A8A8'],
 'separate_only_spec': {'archetype': 'paired_local_span_growth',
                        'channels': 0,
                        'colors': {'connector': '#526370',
                                   'output': '#2588EB',
                                   'reference': '#A8A8A8'},
                        'growth': [0.0, 0.0],
                        'growth_window': [0.0, 1.0],
                        'label_events': [{'start_frac': 0.0,
                                          'target_id': 'upper',
                                          'text': 'Upper path'},
                                         {'start_frac': 0.0,
                                          'target_id': 'lower',
                                          'text': 'Lower path'}],
                        'local_window': [0.12, 0.88],
                        'opening': [0.0, 1.0],
                        'opening_mode': 'full',
                        'opening_window': [0.0, 0.9]},
 'single_channel_local_spec': {'archetype': 'paired_local_span_growth',
                               'channels': 1,
                               'colors': {'connector': '#526370',
                                          'output': '#2588EB',
                                          'reference': '#A8A8A8'},
                               'growth': [0.3, 1.0],
                               'growth_window': [0.0, 1.0],
                               'label_events': [{'start_frac': 0.0,
                                                 'target_id': 'upper',
                                                 'text': 'Upper path'},
                                                {'start_frac': 0.0,
                                                 'target_id': 'lower',
                                                 'text': 'Lower path'}],
                               'local_window': [0.12, 0.88],
                               'opening': [1.0, 1.0],
                               'opening_mode': 'local',
                               'opening_window': [0.0, 0.9]}}
VISUAL_LIMITS = {'grammar_constraints': ['Draw two fixed reference tracks in one shared color '
                         'with rung connectors on closed flanks.',
                         'Open a selected local span and grow one or two '
                         'output traces inside it along the exposed inner side '
                         'of each reference in one shared output color.',
                         'Use two managed path labels. Explain auxiliary '
                         'shapes and cues in captions.'],
 'max_managed_labels': 2,
 'max_output_colors': 1,
 'max_reference_colors': 1,
 'supports_direction_arrows': False,
 'supports_extra_sprites': False,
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
    if not c.check_fields(payload, NAME, 'opening_mode opening local_window growth channels colors', 'opening_window growth_window'):
        c.raise_if_any(NAME)
    c.check_choice(payload, NAME, 'opening_mode', ['full', 'local'])
    n = payload['channels']
    c.add(type(n) is int and 0 <= n <= 2, 'channels must be an integer from 0 to 2')
    for key in ('opening', 'growth', 'local_window'):
        pair = payload[key]
        c.add(isinstance(pair, list) and len(pair) == 2 and all((fraction(v) for v in pair)), f'{key} requires two fractions')
    for key in ('opening_window', 'growth_window'):
        pair = payload.get(key, [0, 1])
        c.add(isinstance(pair, list) and len(pair) == 2 and all((fraction(v) for v in pair)) and (pair[0] < pair[1]), f'{key} requires a strictly increasing pair of fractions')
    colors = payload['colors']
    if c.check_fields(colors, 'colors', 'reference output connector'):
        for key in ('reference', 'output', 'connector'):
            color = colors[key]
            c.add(isinstance(color, str) and len(color) == 7 and (color[0] == '#') and all((ch in '0123456789abcdefABCDEF' for ch in color[1:])), f'Invalid {key} color')
    c.raise_if_any(NAME)
    keys = ('reference', 'output', 'connector')
    for index, left in enumerate(keys):
        for right in keys[index + 1:]:
            a, b = (colors[left], colors[right])
            delta = max((abs(int(a[i:i + 2], 16) - int(b[i:i + 2], 16)) for i in (1, 3, 5)))
            c.add(delta >= 60, f'colors.{left} ({a}) and colors.{right} ({b}) must be distinct (RGB channel diff >= 60)')
    c.add(payload['local_window'][0] < payload['local_window'][1], 'Inverted local window')
    c.raise_if_any(NAME)
    return ['upper', 'lower']

def compile_ir(ir, scene, folder, ctx):
    spec = validate(ir, labels_required=bool(scene.get('diagram_labels')))
    ys = {'upper': 313, 'lower': 407}
    slots = allocate_label_slots([{'id': event['target_id'], 'text': event['text'], 'target': (355, ys[event['target_id']]), 'side': 'left'} for event in spec.get('label_events', [])])
    objects = [{'id': key, 'role': 'path'} | slots.get(key, {}) for key in ys]
    return compile_scene(spec, scene, folder, ctx, {'objects': objects, 'control': spec}, draw_frame)

def at_window(t, window):
    start, end = window
    return max(0, min(1, (t - start) / (end - start)))

def draw_frame(draw, r, t):
    spec = r['control']
    op = spec['opening']
    growth = spec['growth']
    opening = op[0] + at_window(t, spec.get('opening_window', [0, 1])) * (op[1] - op[0])
    progress = growth[0] + at_window(t, spec.get('growth_window', [0, 1])) * (growth[1] - growth[0])
    start, end = spec['local_window']
    local = spec['opening_mode'] == 'local'
    first_x = math.ceil(520 * start) + 3 if local else 0
    last_x = math.floor(520 * end) - 3 if local else 520
    paths, traces = ([], [])
    for i, sign in enumerate((-1, 1)):
        path = []
        for x in range(380, 901):
            u = (x - 380) / 520
            effect = 1
            if spec['opening_mode'] == 'local':
                effect = max(0, min(1, (u - start) / 0.015, (end - u) / 0.015))
            y = 360 + sign * (32 + 24 * opening * effect)
            path.append((x, y))
        paths.append(path)
        if i < spec['channels'] and progress > 0 and (last_x > first_x):
            length = max(2, round((last_x - first_x + 1) * progress))
            trace = [(x, y - 12 * sign) for x, y in path[first_x:first_x + length]]
            traces.append(trace)
    for index in range(10, len(paths[0]) - 10, 24):
        u = index / 520
        if opening <= 0.15 or (spec['opening_mode'] == 'local' and (u < start or u > end)):
            draw.line((paths[0][index], paths[1][index]), fill=spec['colors']['connector'], width=3)
    for path in paths:
        draw.line(path, fill=spec['colors']['reference'], width=11)
    for trace in traces:
        draw.line(trace, fill=spec['colors']['output'], width=6)

def audit(video, r):
    spec = r['control']
    samples = Samples(video)
    try:

        def stats(t):
            image = samples.frame(t)[184:536, 380:901]
            ref = np.where(mask(image, spec['colors']['reference']))[0]
            output = np.count_nonzero(mask(image, spec['colors']['output']))
            spread = float(np.percentile(ref, 95) - np.percentile(ref, 5)) if ref.size else 0.0
            return (int(ref.size), spread, int(output))
        o_start, o_end = spec.get('opening_window', [0, 1])
        g_start, g_end = spec.get('growth_window', [0, 1])
        first, final = (stats(0), stats(1))
        before_open, after_open = (stats(max(0, o_start - 0.035)), stats(min(1, o_end + 0.035)))
        before_growth, after_growth = (stats(max(0, g_start - 0.035)), stats(min(1, g_end + 0.035)))
        ref = min(first[0], final[0], before_open[0], after_open[0]) > 300
        opening = spec['opening'][1] - spec['opening'][0]
        geometry = abs(opening) <= 0.2 or (after_open[1] - before_open[1]) * opening > 5
        geometry = geometry and abs(first[1] - before_open[1]) <= 3 and (abs(final[1] - after_open[1]) <= 3)
        growth = spec['growth'][1] - spec['growth'][0]
        if spec['channels'] == 0 or max(spec['growth']) == 0:
            measured = max(first[2], final[2], before_growth[2], after_growth[2]) <= 15
        elif abs(growth) > 0.1:
            measured = (after_growth[2] - before_growth[2]) * growth > 50
            if spec['growth'][0] == 0:
                measured = measured and before_growth[2] <= 15
        else:
            measured = min(first[2], before_growth[2], after_growth[2], final[2]) >= 25
        events = [{'id': 'reference', 'passed': bool(ref and geometry), 'window': [o_start, o_end]}, {'id': 'output', 'passed': bool(measured), 'window': [g_start, g_end], 'pixels': [first[2], before_growth[2], after_growth[2], final[2]]}]
        return {'passed': all((event['passed'] for event in events)), 'events': events}
    finally:
        samples.cap.release()
