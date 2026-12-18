import math
import numpy
import numpy as np
from PIL import Image, ImageDraw
from biology_expert.ir_fields import ValidationCollector
from biology_expert.parametric_scene import Samples, check, compile_scene, fraction, identities, mask, windows
from biology_expert.parametric_scene import allocate_label_slots

NAME = 'semiconservative_strand_separation'
SUMMARY = ('Depicts semiconservative replication: two gray parental strands separate, '
 'each guides assembly of a blue complementary strand, and two daughter DNA '
 'molecules, each with one gray and one blue strand, are shown side by side.')
VISUAL_CONVENTIONS = ('Parental strands are gray, newly synthesized strands are blue. The two '
 'daughter molecules appear side by side at the end, each composed of one gray '
 'and one blue strand. Labels are placed in safe margins to avoid occluding '
 'the strands.')
PROMPT = ('Use exactly two parental strands with distinct IDs, two daughter molecules '
 'with IDs, and one label event per strand or molecule as appropriate. Strands '
 'are drawn as helical lines; separation and synthesis are shown by moving and '
 'adding blue strokes.')
EXAMPLE_SPEC = {'archetype': 'semiconservative_strand_separation',
 'daughter_molecules': [{'color': '#0000FF',
                         'id': 'daughter_1',
                         'label': 'Daughter 1'},
                        {'color': '#0000FF',
                         'id': 'daughter_2',
                         'label': 'Daughter 2'}],
 'label_events': [{'start_frac': 0,
                   'target_id': 'strand_A',
                   'text': 'Parental strand A'},
                  {'start_frac': 0,
                   'target_id': 'strand_B',
                   'text': 'Parental strand B'},
                  {'start_frac': 0.5,
                   'target_id': 'daughter_1',
                   'text': 'Daughter 1'},
                  {'start_frac': 0.5,
                   'target_id': 'daughter_2',
                   'text': 'Daughter 2'}],
 'strands': [{'color': '#808080',
              'id': 'strand_A',
              'label': 'Parental strand A'},
             {'color': '#A0A0A0',
              'id': 'strand_B',
              'label': 'Parental strand B'}]}
ALLOWED_FIELDS = ('daughter_molecules', 'strands')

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
    if not c.check_fields(payload, NAME, ['strands', 'daughter_molecules']):
        c.raise_if_any(NAME)
    ids = set()
    colors = set()
    strands = list(c.rows(payload, 'strands'))
    c.add(len(strands) == 2, 'Expected exactly two strands')
    for path, strand in strands:
        if c.check_fields(strand, path, ['id', 'label', 'color']):
            c.structure(strand, path, ids)
            if isinstance(strand.get('color'), str):
                colors.add(strand['color'].lower())
    daughters = list(c.rows(payload, 'daughter_molecules'))
    c.add(len(daughters) == 2, 'Expected exactly two daughter molecules')
    for path, mol in daughters:
        if c.check_fields(mol, path, ['id', 'label', 'color']):
            c.structure(mol, path, ids)
            if isinstance(mol.get('color'), str):
                colors.add(mol['color'].lower())
    c.raise_if_any(NAME)
    return ids

def compile_ir(ir, scene, folder, ctx):
    payload = validate(ir, labels_required=bool(scene.get('diagram_labels')))
    strands = payload['strands']
    daughters = payload['daughter_molecules']
    anchors = []
    for i, strand in enumerate(strands):
        for event in payload.get('label_events', []):
            if event['target_id'] == strand['id']:
                anchors.append({'id': event['target_id'], 'text': event['text'], 'target': (400, 250 + 200 * i), 'side': 'left'})
    for i, mol in enumerate(daughters):
        for event in payload.get('label_events', []):
            if event['target_id'] == mol['id']:
                anchors.append({'id': event['target_id'], 'text': event['text'], 'target': (900, 250 + 200 * i), 'side': 'right'})
    layout = allocate_label_slots(anchors)
    objects = []
    for strand in strands:
        obj = dict(strand)
        obj['role'] = 'strand'
        obj.update(layout.get(strand['id'], {}))
        objects.append(obj)
    for mol in daughters:
        obj = dict(mol)
        obj['role'] = 'daughter'
        obj.update(layout.get(mol['id'], {}))
        objects.append(obj)
    geometry = {'objects': objects}
    return compile_scene(payload, scene, folder, ctx, geometry, draw_frame)

def draw_frame(draw, r, t):
    duration = r.get('duration', 8.0)
    strands = [obj for obj in r['objects'] if obj['role'] == 'strand']
    daughters = [obj for obj in r['objects'] if obj['role'] == 'daughter']
    init_A_y = 280
    init_B_y = 320
    final_d1_y = 500
    final_d2_y = 500
    sep_progress = min(1.0, t / 0.4)
    sep_offset = sep_progress * 100
    synth_progress = min(1.0, (t - 0.4) / 0.2) if t >= 0.4 else 0.0
    move_progress = min(1.0, (t - 0.6) / 0.4) if t >= 0.6 else 0.0
    for strand in strands:
        idx = strands.index(strand)
        init_y = init_A_y if idx == 0 else init_B_y
        target_y_final = final_d1_y if idx == 0 else final_d2_y
        if t < 0.4:
            cur_y = init_y + (sep_offset if idx == 0 else -sep_offset)
        elif t < 0.6:
            cur_y = init_y + (100 if idx == 0 else -100)
        else:
            start_y = init_y + (100 if idx == 0 else -100)
            start_x = 640
            end_x = 400 if idx == 0 else 880
            end_y = 500
            cur_y = start_y + (end_y - start_y) * move_progress
            cur_x = start_x + (end_x - start_x) * move_progress
        x_points = np.linspace(300, 980, 100)
        y_points = cur_y + 20 * np.sin((x_points - 300) / 30)
        if t < 0.4:
            y_points = cur_y + 20 * np.sin((x_points - 300) / 30 + (0 if idx == 0 else np.pi))
        points = list(zip(x_points, y_points))
        draw.line(points, fill=strand['color'], width=3)
        if synth_progress > 0:
            new_y = cur_y + 30 * synth_progress * (1 if idx == 0 else -1)
            new_points = list(zip(x_points, new_y + 20 * np.sin((x_points - 300) / 30 + (np.pi if idx == 0 else 0))))
            draw.line(new_points, fill='#0000FF', width=3)
        if move_progress > 0 and t >= 0.6:
            pass

    def draw_strand(draw, x_start, x_end, y_center, color, phase=0):
        x = np.linspace(x_start, x_end, 100)
        y = y_center + 20 * np.sin((x - x_start) / 30 + phase)
        pts = list(zip(x, y))
        draw.line(pts, fill=color, width=3)
    if t < 0.4:
        sep = t / 0.4 * 80
        yA = 280 - sep
        yB = 320 + sep
        draw_strand(draw, 300, 980, yA, '#808080', phase=0)
        draw_strand(draw, 300, 980, yB, '#A0A0A0', phase=np.pi)
    elif t < 0.6:
        yA = 280 - 80
        yB = 320 + 80
        draw_strand(draw, 300, 980, yA, '#808080', phase=0)
        draw_strand(draw, 300, 980, yB, '#A0A0A0', phase=np.pi)
        prog = (t - 0.4) / 0.2
        draw_strand(draw, 300, 980, yA - 30 * prog, '#0000FF', phase=0)
        draw_strand(draw, 300, 980, yB + 30 * prog, '#0000FF', phase=np.pi)
    else:
        prog = (t - 0.6) / 0.4
        start_x = 640
        end_x = 400
        x1 = start_x + (end_x - start_x) * prog
        y1 = 300 + (500 - 300) * prog
        x2 = start_x + (880 - start_x) * prog
        y2 = 300 + (500 - 300) * prog
        draw_strand(draw, x1 - 340, x1 + 340, y1, '#808080', phase=0)
        draw_strand(draw, x1 - 340, x1 + 340, y1 - 30, '#0000FF', phase=0)
        draw_strand(draw, x2 - 340, x2 + 340, y2, '#A0A0A0', phase=np.pi)
        draw_strand(draw, x2 - 340, x2 + 340, y2 + 30, '#0000FF', phase=np.pi)

def audit(video, r):
    samples = Samples(video)
    try:
        start = samples.frame(0)
        mid = samples.frame(0.5)
        end = samples.frame(1)
        events = []
        gray_start = mask(start, '#808080') | mask(start, '#A0A0A0')
        gray_pixels_start = int(np.count_nonzero(gray_start))
        gray_mid = mask(mid, '#808080') | mask(mid, '#A0A0A0')
        blue_mid = mask(mid, '#0000FF')
        gray_pixels_mid = int(np.count_nonzero(gray_mid))
        blue_pixels_mid = int(np.count_nonzero(blue_mid))
        blue_end = mask(end, '#0000FF')
        gray_end = mask(end, '#808080') | mask(end, '#A0A0A0')
        blue_pixels_end = int(np.count_nonzero(blue_end))
        gray_pixels_end = int(np.count_nonzero(gray_end))
        blue_coords = np.where(blue_end)
        if len(blue_coords[1]) > 0:
            x_min, x_max = (blue_coords[1].min(), blue_coords[1].max())
            spread = x_max - x_min
        else:
            spread = 0
        pass_initial = gray_pixels_start > 500
        pass_mid = gray_pixels_mid > 500 and blue_pixels_mid > 200
        pass_end = blue_pixels_end > 500 and gray_pixels_end > 500 and (spread > 300)
        events.append({'id': 'initial_duplex', 'passed': bool(pass_initial), 'gray_pixels': gray_pixels_start})
        events.append({'id': 'separated_and_synthesis', 'passed': bool(pass_mid), 'gray_pixels': gray_pixels_mid, 'blue_pixels': blue_pixels_mid})
        events.append({'id': 'side_by_side_daughters', 'passed': bool(pass_end), 'blue_pixels': blue_pixels_end, 'gray_pixels': gray_pixels_end, 'spread': int(spread)})
        overall = all((event['passed'] for event in events))
        return {'passed': overall, 'events': events}
    finally:
        samples.cap.release()
