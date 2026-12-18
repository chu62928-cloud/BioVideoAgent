import math
import numpy
import numpy as np
from PIL import Image, ImageDraw
from biology_expert.ir_fields import ValidationCollector
from biology_expert.parametric_scene import Samples, check, compile_scene, fraction, identities, mask, windows
from biology_expert.parametric_scene import allocate_label_slots

NAME = 'paired_rung_track_growth'
SUMMARY = ('Two continuous reference tracks pair with transverse connector rungs, open '
 'fully or locally, and support zero, one, or two independent output growths.')
VISUAL_CONVENTIONS = ('Neutral gray reference tracks remain visible. Auxiliary connector rungs join '
 'the tracks where paired. Colored outputs grow along enabled tracks.')
PROMPT = ("opening_mode is 'full' or 'local'. opening is a normalized [start,end] pair "
 'controlling track separation. local_window bounds the separated span when '
 "opening_mode is 'local'. growth is a normalized [start,end] pair controlling "
 'output growth along enabled tracks. channels is 0, 1, or 2 (0=output on '
 'lower track only, 1=output on upper track only, 2=outputs on both tracks). '
 'colors provides reference, output, and connector hex colors. Label IDs are '
 "'upper' and 'lower'.")
EXAMPLE_SPEC = {'archetype': 'paired_rung_track_growth',
 'channels': 2,
 'colors': {'connector': '#526370',
            'output': '#2588EB',
            'reference': '#A8A8A8'},
 'growth': [0.0, 1.0],
 'label_events': [{'start_frac': 0,
                   'target_id': 'upper',
                   'text': 'Upper track'},
                  {'start_frac': 0,
                   'target_id': 'lower',
                   'text': 'Lower track'}],
 'local_window': [0.12, 0.88],
 'opening': [0.0, 1.0],
 'opening_mode': 'full'}
ALLOWED_FIELDS = ('channels', 'colors', 'growth', 'local_window', 'opening', 'opening_mode')
CAPABILITIES = ('continuous_track',
 'independent_stage_control',
 'local_opening',
 'template_guided_growth')
BEHAVIOR_PROBES = {'connector_color': '#526370',
 'disjoint_color_counts': {'#2588EB': 2, '#A8A8A8': 2},
 'dual_channel_full_spec': {'archetype': 'paired_rung_track_growth',
                            'channels': 2,
                            'colors': {'connector': '#526370',
                                       'output': '#2588EB',
                                       'reference': '#A8A8A8'},
                            'growth': [0.3, 1],
                            'label_events': [{'start_frac': 0,
                                              'target_id': 'upper',
                                              'text': 'Upper track'},
                                             {'start_frac': 0,
                                              'target_id': 'lower',
                                              'text': 'Lower track'}],
                            'local_window': [0.12, 0.88],
                            'opening': [1, 1],
                            'opening_mode': 'full'},
 'hold_completed_spec': {'archetype': 'paired_rung_track_growth',
                         'channels': 2,
                         'colors': {'connector': '#526370',
                                    'output': '#2588EB',
                                    'reference': '#A8A8A8'},
                         'growth': [1, 1],
                         'label_events': [{'start_frac': 0,
                                           'target_id': 'upper',
                                           'text': 'Upper track'},
                                          {'start_frac': 0,
                                           'target_id': 'lower',
                                           'text': 'Lower track'}],
                         'local_window': [0.12, 0.88],
                         'opening': [1, 1],
                         'opening_mode': 'full'},
 'product_color': '#2588EB',
 'reference_colors': ['#A8A8A8'],
 'separate_only_spec': {'archetype': 'paired_rung_track_growth',
                        'channels': 0,
                        'colors': {'connector': '#526370',
                                   'output': '#2588EB',
                                   'reference': '#A8A8A8'},
                        'growth': [0, 0],
                        'label_events': [{'start_frac': 0,
                                          'target_id': 'upper',
                                          'text': 'Upper track'},
                                         {'start_frac': 0,
                                          'target_id': 'lower',
                                          'text': 'Lower track'}],
                        'local_window': [0.12, 0.88],
                        'opening': [0.0, 1.0],
                        'opening_mode': 'full'},
 'single_channel_local_spec': {'archetype': 'paired_rung_track_growth',
                               'channels': 1,
                               'colors': {'connector': '#526370',
                                          'output': '#2588EB',
                                          'reference': '#A8A8A8'},
                               'growth': [0.3, 1],
                               'label_events': [{'start_frac': 0,
                                                 'target_id': 'upper',
                                                 'text': 'Upper track'},
                                                {'start_frac': 0,
                                                 'target_id': 'lower',
                                                 'text': 'Lower track'}],
                               'local_window': [0.12, 0.88],
                               'opening': [1, 1],
                               'opening_mode': 'local'}}
VISUAL_LIMITS = {'grammar_constraints': ['Draw two reference tracks in one shared color and '
                         'grow one or two traces in one shared output color.',
                         'Use two managed track labels. Explain auxiliary '
                         'connectors in captions.',
                         'Keep a single active trace on its own track. '
                         'Preserve paired flanks outside a local opening.'],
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
    NAME = 'paired_rung_track_growth'
    if not c.check_fields(payload, NAME, 'opening_mode opening local_window growth channels colors'):
        c.raise_if_any(NAME)
    c.check_choice(payload, NAME, 'opening_mode', ['full', 'local'])
    n = payload['channels']
    c.add(type(n) is int and 0 <= n <= 2, 'channels must be an integer from 0 to 2')
    for key in ('opening', 'growth', 'local_window'):
        pair = payload[key]
        c.add(isinstance(pair, list) and len(pair) == 2 and all((fraction(v) for v in pair)), f'{key} requires two fractions')
    colors = payload['colors']
    if c.check_fields(colors, 'colors', 'reference output connector'):
        for key in ('reference', 'output', 'connector'):
            color = colors[key]
            c.add(isinstance(color, str) and len(color) == 7 and (color[0] == '#') and all((ch in '0123456789abcdefABCDEF' for ch in color[1:])), f'Invalid {key} color')
    c.raise_if_any(NAME)
    c.add(len(set(colors.values())) == 3, 'Use distinct colors')
    c.add(payload['local_window'][0] < payload['local_window'][1], 'Inverted local window')
    c.raise_if_any(NAME)
    return ['upper', 'lower']

def compile_ir(ir, scene, folder, ctx):
    spec = validate(ir, labels_required=bool(scene.get('diagram_labels')))
    ys = {'upper': 313, 'lower': 407}
    slots = allocate_label_slots([{'id': event['target_id'], 'text': event['text'], 'target': (355, ys[event['target_id']]), 'side': 'left'} for event in spec.get('label_events', [])])
    objects = [{'id': key, 'role': 'path'} | slots.get(key, {}) for key in ys]
    return compile_scene(spec, scene, folder, ctx, {'objects': objects, 'control': spec}, draw_frame)

def draw_frame(draw, r, t):
    spec = r['control']
    op = spec['opening']
    opening = op[0] + min(1, t / 0.9) * (op[1] - op[0])
    growth = spec['growth']
    progress = growth[0] + t * (growth[1] - growth[0])
    start, end = spec['local_window']
    paths = []
    for sign in (-1, 1):
        path = []
        for x in range(380, 901):
            u = (x - 380) / 520.0
            effect = 1.0
            if spec['opening_mode'] == 'local':
                effect = max(0.0, min(1.0, (u - start) / 0.015, (end - u) / 0.015))
            y = 360 + sign * (32 + 24 * opening * effect)
            path.append((x, y))
        paths.append(path)
    connector_color = spec['colors']['connector']
    if spec['opening_mode'] == 'full':
        if opening < 1.0:
            for index in range(10, len(paths[0]) - 10, 25):
                draw.line((paths[0][index], paths[1][index]), fill=connector_color, width=3)
    else:
        for index in range(10, len(paths[0]) - 10, 25):
            u = index / 520.0
            if u < start or u > end:
                draw.line((paths[0][index], paths[1][index]), fill=connector_color, width=3)
    for path in paths:
        draw.line(path, fill=spec['colors']['reference'], width=11)
    channels = spec['channels']
    output_color = spec['colors']['output']
    for i, path in enumerate(paths):
        active = False
        if channels == 0 and i == 1:
            active = True
        elif channels == 1 and i == 0:
            active = True
        elif channels == 2:
            active = True
        if active and progress > 0:
            count = max(2, round(len(path) * progress))
            trace = path[:count]
            sign = -1 if i == 0 else 1
            trace_points = [(x, y + sign * 12) for x, y in trace]
            draw.line(trace_points, fill=output_color, width=6)

def audit(video, r):
    spec = r['control']
    samples = Samples(video)
    try:
        observations = []
        for t in (0, 0.5, 1):
            image = samples.frame(t)[184:536, 380:901]
            ref = np.where(mask(image, spec['colors']['reference']))[0]
            output = np.count_nonzero(mask(image, spec['colors']['output']))
            observations.append((ref.size, float(np.percentile(ref, 95) - np.percentile(ref, 5)) if ref.size else 0, int(output)))
        first, middle, last = observations
        ref = min((row[0] for row in observations)) > 300
        opening = spec['opening'][1] - spec['opening'][0]
        geometry = abs(opening) <= 0.2 or (last[1] - first[1]) * opening > 5
        growth = spec['growth'][1] - spec['growth'][0]
        if spec['channels'] == 0 or max(spec['growth']) == 0:
            measured = max((row[2] for row in observations)) <= 15
        elif abs(growth) > 0.1:
            measured = (last[2] - first[2]) * growth > 50
        else:
            measured = min((row[2] for row in observations)) >= 25
        events = [{'id': 'reference', 'passed': bool(ref and geometry)}, {'id': 'output', 'passed': bool(measured), 'pixels': [first[2], middle[2], last[2]]}]
        return {'passed': all((event['passed'] for event in events)), 'events': events}
    finally:
        samples.cap.release()
