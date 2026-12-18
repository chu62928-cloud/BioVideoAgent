import math
import numpy
import numpy as np
from PIL import Image, ImageDraw
from biology_expert.ir_fields import ValidationCollector
from biology_expert.parametric_scene import Samples, check, compile_scene, fraction, identities, mask, windows
from biology_expert.parametric_scene import allocate_label_slots

NAME = 'template_copy_process'
SUMMARY = ('Depicts the semiconservative nature of DNA replication: parental strands '
 'separate, each serves as a template for a new complementary strand, '
 'resulting in two daughter molecules each containing one original and one new '
 'strand.')
VISUAL_CONVENTIONS = ('Parental strands are gray, newly synthesized strands are blue. The initial '
 'double helix is at the top, and the two daughter duplexes are at the bottom. '
 'Labels are placed in the safe margins.')
PROMPT = ('Use one initial double helix with two gray strands. The strands separate, '
 'new blue strands are synthesized, and two daughter duplexes form side by '
 'side, each with one gray and one blue strand. Include one label event for '
 'each parental strand and each daughter duplex.')
EXAMPLE_SPEC = {'archetype': 'template_copy_process',
 'daughter_duplexes': [{'color': '#808080',
                        'id': 'left_duplex',
                        'label': 'Left daughter duplex'},
                       {'color': '#808080',
                        'id': 'right_duplex',
                        'label': 'Right daughter duplex'}],
 'label_events': [{'start_frac': 0,
                   'target_id': 'top_parental',
                   'text': 'Top parental strand'},
                  {'start_frac': 0,
                   'target_id': 'bottom_parental',
                   'text': 'Bottom parental strand'},
                  {'start_frac': 0.5,
                   'target_id': 'left_duplex',
                   'text': 'Left daughter duplex'},
                  {'start_frac': 0.5,
                   'target_id': 'right_duplex',
                   'text': 'Right daughter duplex'}],
 'parental_strands': [{'color': '#808080',
                       'id': 'top_parental',
                       'label': 'Top parental strand'},
                      {'color': '#A9A9A9',
                       'id': 'bottom_parental',
                       'label': 'Bottom parental strand'}]}
ALLOWED_FIELDS = ('daughter_duplexes', 'parental_strands')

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
    if not c.check_fields(payload, NAME, ['parental_strands', 'daughter_duplexes']):
        c.raise_if_any(NAME)
    ids = set()
    colors = set()
    for path, strand in c.rows(payload, 'parental_strands'):
        if c.check_fields(strand, path, ['id', 'label', 'color']):
            c.structure(strand, path, ids)
            if isinstance(strand['color'], str):
                colors.add(strand['color'].lower())
    for path, duplex in c.rows(payload, 'daughter_duplexes'):
        if c.check_fields(duplex, path, ['id', 'label', 'color']):
            c.structure(duplex, path, ids)
            if isinstance(duplex['color'], str):
                colors.add(duplex['color'].lower())
    c.add(len(list(c.rows(payload, 'parental_strands'))) == 2, 'Expected two parental strands')
    c.add(len(list(c.rows(payload, 'daughter_duplexes'))) == 2, 'Expected two daughter duplexes')
    c.add(len(ids) == 4, 'Expected four unique IDs')
    c.add(len(colors) >= 2, 'Expected at least two distinct colors')
    c.add(all(('#' in col for col in colors)), 'Colors must be hex strings')
    c.raise_if_any(NAME)
    return ids

def compile_ir(ir, scene, folder, ctx):
    payload = validate(ir, labels_required=bool(scene.get('diagram_labels')))
    parental_strands = payload['parental_strands']
    daughter_duplexes = payload['daughter_duplexes']
    anchors = []
    for strand in parental_strands:
        for event in payload.get('label_events', []):
            if event['target_id'] == strand['id']:
                if strand['id'] == 'top_parental':
                    target = (640, 100)
                    side = 'left'
                else:
                    target = (640, 260)
                    side = 'right'
                anchors.append({'id': strand['id'], 'text': event['text'], 'target': target, 'side': side})
    for duplex in daughter_duplexes:
        for event in payload.get('label_events', []):
            if event['target_id'] == duplex['id']:
                if duplex['id'] == 'left_duplex':
                    target = (320, 500)
                    side = 'left'
                else:
                    target = (960, 500)
                    side = 'right'
                anchors.append({'id': duplex['id'], 'text': event['text'], 'target': target, 'side': side})
    layout = allocate_label_slots(anchors)
    objects = []
    for strand in parental_strands:
        obj = strand | {'role': 'parental_strand'} | layout.get(strand['id'], {})
        objects.append(obj)
    for duplex in daughter_duplexes:
        obj = duplex | {'role': 'daughter_duplex'} | layout.get(duplex['id'], {})
        objects.append(obj)
    geometry = {'objects': objects}
    return compile_scene(payload, scene, folder, ctx, geometry, draw_frame)

def draw_frame(draw, r, t):
    objects = r['objects']
    parental_strands = [obj for obj in objects if obj['role'] == 'parental_strand']
    daughter_duplexes = [obj for obj in objects if obj['role'] == 'daughter_duplex']
    if t < 0.5:
        sep = t / 0.5
        top_y = 180 - 80 * sep
        bottom_y = 180 + 80 * sep
        top_color = parental_strands[0]['color'] if parental_strands else '#808080'
        bottom_color = parental_strands[1]['color'] if len(parental_strands) > 1 else '#A9A9A9'
        points_top = []
        points_bottom = []
        for x in range(300, 981, 10):
            amp = 10 * (1 - sep * 0.5)
            y_offset = amp * math.sin((x - 300) / 50 * 2 * math.pi)
            points_top.append((x, top_y + y_offset))
            points_bottom.append((x, bottom_y - y_offset))
        draw.line(points_top, fill=top_color, width=3)
        draw.line(points_bottom, fill=bottom_color, width=3)
    else:
        left_x_center = 400
        right_x_center = 880
        y_center = 500
        strand_amplitude = 15
        strand_frequency = 2 * math.pi / 100
        for x in range(left_x_center - 150, left_x_center + 151, 10):
            y_offset = strand_amplitude * math.sin((x - (left_x_center - 150)) / 50 * 2 * math.pi)
            gray_color = daughter_duplexes[0]['color'] if len(daughter_duplexes) > 0 else '#808080'
            draw.line([(x, y_center - 10 + y_offset), (x + 10, y_center - 10 + y_offset + strand_amplitude * 0.5)], fill=gray_color, width=3)
            draw.line([(x, y_center + 10 - y_offset), (x + 10, y_center + 10 - y_offset - strand_amplitude * 0.5)], fill='#4169E1', width=3)
        for x in range(right_x_center - 150, right_x_center + 151, 10):
            y_offset = strand_amplitude * math.sin((x - (right_x_center - 150)) / 50 * 2 * math.pi)
            gray_color = daughter_duplexes[1]['color'] if len(daughter_duplexes) > 1 else '#808080'
            draw.line([(x, y_center - 10 + y_offset), (x + 10, y_center - 10 + y_offset + strand_amplitude * 0.5)], fill=gray_color, width=3)
            draw.line([(x, y_center + 10 - y_offset), (x + 10, y_center + 10 - y_offset - strand_amplitude * 0.5)], fill='#4169E1', width=3)

def audit(video, r):
    samples = Samples(video)
    try:
        start = samples.frame(0)
        end = samples.frame(1)
        gray_colors = ['#808080', '#A9A9A9']
        start_gray_mask = mask(start, gray_colors[0]) | mask(start, gray_colors[1])
        start_gray_pixels = int(np.count_nonzero(start_gray_mask))
        end_gray_mask = mask(end, gray_colors[0]) | mask(end, gray_colors[1])
        end_gray_pixels = int(np.count_nonzero(end_gray_mask))
        end_blue_mask = mask(end, '#4169E1')
        end_blue_pixels = int(np.count_nonzero(end_blue_mask))
        left_blue_mask = mask(end[400:720, 0:640], '#4169E1')
        right_blue_mask = mask(end[400:720, 640:1280], '#4169E1')
        left_blue_pixels = int(np.count_nonzero(left_blue_mask))
        right_blue_pixels = int(np.count_nonzero(right_blue_mask))
        start_blue_mask = mask(start, '#4169E1')
        start_blue_pixels = int(np.count_nonzero(start_blue_mask))
        passed = start_gray_pixels > 200 and end_gray_pixels > 200 and (end_blue_pixels > 200) and (left_blue_pixels > 100) and (right_blue_pixels > 100)
        events = [{'id': 'initial_gray_strands', 'passed': start_gray_pixels > 200, 'start_gray_pixels': start_gray_pixels}, {'id': 'final_gray_strands', 'passed': end_gray_pixels > 200, 'end_gray_pixels': end_gray_pixels}, {'id': 'final_blue_strands', 'passed': end_blue_pixels > 200, 'end_blue_pixels': end_blue_pixels}, {'id': 'daughter_duplexes_side_by_side', 'passed': left_blue_pixels > 100 and right_blue_pixels > 100, 'left_blue_pixels': left_blue_pixels, 'right_blue_pixels': right_blue_pixels}]
        return {'passed': passed, 'events': events}
    finally:
        samples.cap.release()
