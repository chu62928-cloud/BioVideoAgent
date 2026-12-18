"""Opening and closing relative to a fixed anatomical reference."""
import math
import re

import cv2
import numpy as np

from ...ir_fields import ValidationCollector
from ...parametric_scene import Samples, check, compile_scene, fraction, identities, mask, windows

NAME = "hinge_valve_aperture"
MODES = ("curtain_cover","radial_aperture","paired_pore","hinged_valve")
DEFAULT_TRACER_COLOR = "#FF39E2"
TRACER_TRAIL_COLOR = "#B797BA"
TRACER_LANES = ((588, .08), (640, 0), (692, -.08))
APERTURE_LIMITS = """hinge_valve_aperture draws one fixed container or pair of walls, one moving assembly in a single
color and up to three labeled peripheral status dots outside the main frame. Only a white ring signals activation.
Do not promise nested organelles (including resizing internal compartments), particle migration across a wall,
or a macroscopic net-flow arrow. Net-flow arrows and arrow_scale belong only to spatial_gradient. Teach upstream
drivers through captions, the condition strip or labeled peripheral status dots. Keep those drivers out of
entity_style_guide and visible_action as internal graphics. paired_pore has a dark opening and both curved
cells share one moving_structure color. hinged_valve shows exactly three circular in-lumen tracers only within
the flow_cue window on a fully open or fully closed hold. Keep tracers out of initial_state and visual_state
whenever those states precede that window or include leaflet rotation. Do not add an auxiliary dot as a tracer legend. If the style guide specifies a tracer
color, carry it into flow_cue.color."""
PROMPT = """{archetype:hinge_valve_aperture,mechanism_mode:curtain_cover|radial_aperture|paired_pore|hinged_valve,
reference_structure:{id,label,color}, moving_structure:{id,label,color}, auxiliary_structures:[{id,label,color,role:actuator|nerve|stimulus|context,side:left|right|top}],
initial_value:0..1, transitions:[{id,start_frac,end_frac,to_value,active_auxiliary_ids:[]}],
flow_cue:null or {start_frac,end_frac,direction:forward|reverse_blocked,color?:#RRGGBB},label_events:[{target_id,text,start_frac}]}. When labeling, include both the reference and moving structure.
Use active_auxiliary_ids only for active contraction or neural firing, never for a relaxing or resting actuator. Use distinct high contrast colors. For curtain_cover 1 means covered; for other modes 1 means open.
Use curtain_cover for covering/uncovering, radial_aperture for concentric resizing. Preserve reference and moving structure roles across neighboring shots. Place flow cues on an open (forward) or closed (reverse_blocked) hold. Keep mechanism_mode identical across adjacent shots of this mechanism. In paired_pore use background tissue or pore region as the reference and paired moving cells as the moving structure. Label every auxiliary dot. Set transitions=[] for a static hold. With timed transitions, change value by at least 0.15 or hold it steady with flow_cue or active_auxiliary_ids. For a white activation ring that persists after rotation, add an unchanged hold segment in transitions:
{"id":"hold_open","start_frac":0.5,"end_frac":1.0,"to_value":1,"active_auxiliary_ids":["status_dot"]}.
Use the attained opening value and actual declared auxiliary IDs. flow_cue.color defaults to #FF39E2 and must differ from the moving structure by at least 75 in one RGB channel.""" + "\n" + APERTURE_LIMITS


TOP_LEVEL_REQUIRED = "archetype mechanism_mode reference_structure moving_structure initial_value transitions"
TOP_LEVEL_OPTIONAL = "static_contrast auxiliary_structures label_events flow_cue"
ALLOWED_FIELDS = frozenset((TOP_LEVEL_REQUIRED + " " + TOP_LEVEL_OPTIONAL).split())


def validate(ir,*,labels_required=False):
    c = ValidationCollector()
    ir = dict(auxiliary_structures=[], label_events=[], flow_cue=None) | ir if isinstance(ir,dict) else {}
    c.check_fields(ir,NAME,TOP_LEVEL_REQUIRED,TOP_LEVEL_OPTIONAL)
    c.check_choice(ir,NAME,"archetype",[NAME])
    c.check_choice(ir,NAME,"mechanism_mode",MODES)
    ids,aux_ids,sides=set(),set(),set()
    for path in ("reference_structure","moving_structure"):
        row=ir.get(path)
        c.check_fields(row,path,"id label color")
        if isinstance(row,dict):
            c.structure(row,path,ids)
    colors=set()
    for path,row in c.rows(ir,"auxiliary_structures"):
        color=row.get("color")
        if isinstance(color,str):
            c.add(color.lower() not in colors,f"{path}.color: auxiliary colors must be distinct")
            colors.add(color.lower())
        c.check_fields(row,path,"id label color role side")
        c.structure(row,path,ids)
        if isinstance(row.get("id"),str):
            aux_ids.add(row["id"])
        c.check_choice(row,path,"role",("actuator","nerve","stimulus","context"))
        if c.check_choice(row,path,"side",("left","right","top")):
            side=row["side"]
            c.add(side not in sides,f"{path}.side={side!r} already occupied; available {sorted({'left','right','top'}-sides)}")
            sides.add(side)
    c.labels(ir,ids,ids if labels_required or ir.get("label_events") else aux_ids)
    initial=ir.get("initial_value")
    valid_curve=c.add(fraction(initial),f"initial_value={initial!r}; expected [0,1]")
    previous=0
    previous_value=initial
    changed=False
    stable=True
    active_hold=False
    label_onsets = {row["target_id"]: row["start_frac"] for row in ir["label_events"]
                    if isinstance(row, dict) and isinstance(row.get("target_id"), str)
                    and fraction(row.get("start_frac"))} if isinstance(ir["label_events"], list) else {}
    transitions=list(c.rows(ir,"transitions"))
    c.add(len(transitions)<=64,"transitions: maximum 64 windows")
    for path,row in transitions:
        c.check_fields(row,path,"id start_frac end_frac to_value","active_auxiliary_ids")
        previous=c.window(row,path,previous)
        value=row.get("to_value")
        valid_curve &= c.add(fraction(value),f"{path}.to_value={value!r}; expected [0,1]")
        valid_curve &= fraction(row.get("start_frac")) and fraction(row.get("end_frac")) and row["start_frac"]<row["end_frac"]
        if fraction(value) and fraction(previous_value):
            changed |= abs(value-previous_value) >= .15-1e-12
            stable &= abs(value-previous_value) < 1e-12
        active=row.get("active_auxiliary_ids",[])
        valid_active = c.add(isinstance(active,list) and all(isinstance(k,str) and k in aux_ids for k in active),
                             f"{path}.active_auxiliary_ids={active!r}; expected IDs from {sorted(aux_ids)}")
        if valid_active and fraction(value) and fraction(previous_value) and fraction(row.get("end_frac")):
            active_hold |= abs(value-previous_value) < 1e-12 and any(
                label_onsets.get(key, 1) < row["end_frac"] for key in active)
        previous_value=value
    c.add(not transitions or ir.get("static_contrast") is not True,
          "static_contrast requires empty transitions; remove static_contrast for timed transitions")
    cue=ir.get("flow_cue")
    if ir.get("transitions") == []:
        ir["static_contrast"] = True
    else:
        c.add(changed or (stable and (cue is not None or active_hold)),
              "Missing observable change: include a transition changing value by >=0.15, set transitions=[] "
              "for a static hold, or provide a stable hold with flow_cue or active_auxiliary_ids")
    if cue is not None:
        c.check_fields(cue,"flow_cue","start_frac end_frac direction","color")
        if isinstance(cue,dict):
            c.add(ir.get("mechanism_mode")=="hinged_valve","flow_cue requires hinged_valve")
            c.check_choice(cue,"flow_cue","direction",("forward","reverse_blocked"))
            tracer_color = cue.get("color", DEFAULT_TRACER_COLOR)
            moving = ir.get("moving_structure")
            moving_color = moving.get("color") if isinstance(moving, dict) else None
            valid_color = isinstance(tracer_color, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", tracer_color)
            c.add(valid_color, "flow_cue.color: expected #RRGGBB")
            if valid_color and isinstance(moving_color, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", moving_color):
                contrast = max(abs(a-b) for a,b in zip(bytes.fromhex(tracer_color[1:]), bytes.fromhex(moving_color[1:])))
                c.add(contrast >= 75, f"flow_cue.color: maximum RGB channel difference from moving_structure.color must be >=75; got {contrast}")
            c.window(cue,"flow_cue")
            if valid_curve and isinstance(ir.get("transitions"),list) and len(transitions)==len(ir["transitions"]) and fraction(cue.get("start_frac")) and fraction(cue.get("end_frac")):
                a,b=cue["start_frac"],cue["end_frac"]
                for _,row in transitions:
                    start,end=row["start_frac"],row["end_frac"]
                    if max(a,start) < min(b,end):
                        c.add(abs(row["to_value"]-state(ir,start)) < 1e-12,"flow_cue overlaps a moving transition")
                times=[a,b]+[r["end_frac"] for _,r in transitions if a<r["end_frac"]<b]
                c.add(all(abs(state(ir,t)-(cue.get("direction")=="forward"))<.1 for t in times),"flow_cue requires a stable hold")
    c.raise_if_any(NAME)
    return ir


def state(ir,t):
    value = ir["initial_value"]
    for row in ir["transitions"]:
        p = np.clip((t-row["start_frac"])/(row["end_frac"]-row["start_frac"]),0,1)
        value += (row["to_value"]-value)*p
    return float(value)


def compile_ir(ir,scene,folder,ctx):
    ir = validate(ir,labels_required=bool(scene.get("diagram_labels")))
    ref, moving = ir["reference_structure"], ir["moving_structure"]
    objects = [dict(**ref,role="reference",slot=[65,205,390,275],leader=[390,240,520,310]),
               dict(**moving,role="moving",slot=[890,350,1215,420],leader=[890,385,752,365])]
    if ir["mechanism_mode"] == "curtain_cover":
        objects[1].update(slot=[890,205,1215,275],leader=[890,240,690,250],preserve_anchor=True)
    if ir["mechanism_mode"] == "paired_pore":
        objects[0]["leader"][-2:] = [515,310]
        objects[1].update(slot=[890,295,1215,365], leader=[890,330,695,330],
                          preserve_anchor=True)
    if ir["mechanism_mode"] == "hinged_valve":
        objects[0]["leader"][-2:] = [516,310]
        objects[1]["leader"][-2:] = [770,360]
    slots = {"left":[65,425,390,500],"right":[890,185,1215,260],"top":[450,110,830,172]}
    for a in ir.get("auxiliary_structures",[]):
        anchors = {"left":[390,462,406,460],"right":[890,222,877,225],"top":[640,172,640,188]}
        if ir["mechanism_mode"]=="curtain_cover":
            slots["right"]=[890,350,1215,420]
            anchors["right"]=[890,385,865,385]
        objects.append(a | {"slot":slots[a["side"]],"leader":anchors[a["side"]]})
    geom = dict(objects=objects, ir=ir, mechanism_mode=ir["mechanism_mode"],ref_box=[510,235,770,485],
                moving_box=[515,240,765,480],transitions=[tr | {"start_s":tr["start_frac"]*scene["duration"],"end_s":tr["end_frac"]*scene["duration"],
                    "direction":int(np.sign(tr["to_value"]-state(ir,tr["start_frac"])))} for tr in ir["transitions"]])
    return compile_scene(ir,scene,folder,ctx,geom,draw_frame)


def draw_frame(draw,r,t):
    draw_mechanism(draw,r,t)
    draw_auxiliary(draw,r,t)


def draw_mechanism(draw,r,t):
    ir = r["ir"]
    mode, value = ir["mechanism_mode"], state(ir,t)
    ref, moving = ir["reference_structure"]["color"], ir["moving_structure"]["color"]
    box = r["ref_box"]
    if mode in ("curtain_cover","radial_aperture"):
        draw.ellipse(box,fill=ref,outline="#F9E7A5",width=5)
        if mode=="curtain_cover":
            # Clip each vertical span to the ellipse and bend the leading margin.
            left, top, right, bottom = r["moving_box"]
            rx, ry = (right-left)/2, (bottom-top)/2
            cx, cy = left+rx, top+ry
            depth = .09 + .91*value
            edge = []
            for x in range(left, right+1):
                u = (x-cx)/rx
                radius = ry*math.sqrt(max(0, 1-u*u))
                boundary = top + 2*ry*depth - 15*u*u
                if boundary < cy-radius:
                    continue
                end = min(cy+radius, boundary)
                draw.line((x,cy-radius,x,end),fill=moving)
                if boundary <= cy+radius:
                    edge.append((x,end))
            if len(edge)>1:
                draw.line(edge,fill="#DDD5BD",width=2)
        else:
            for angle in range(0,360,12):
                theta=math.radians(angle)
                dx,dy=math.cos(theta),math.sin(theta)
                draw.line((640+103*dx,360+99*dy,640+123*dx,360+117*dy),fill="#778F99",width=2)
            radius = 16+80*value
            draw.ellipse((640-radius,360-radius,640+radius,360+radius),fill=moving)
    elif mode=="paired_pore":
        draw.rounded_rectangle(box,radius=26,fill=ref,outline="#F9E7A5",width=4)
        draw.rounded_rectangle((519,244,761,476),radius=22,outline="#829492",width=1)
        throat=[]
        for side in (-1,1):
            inner,outer=[],[]
            for y in range(-94,95,2):
                arc=math.sqrt(max(0,1-(y/94)**2))
                offset=45*value*arc
                inner.append((640+side*offset,360+y))
                outer.append((640+side*(offset+68*arc),360+y))
            throat.extend(inner if side==-1 else reversed(inner))
            draw.polygon(inner+list(reversed(outer)),fill=moving)
            draw.line(outer,fill="#CCCFBB",width=2)
            draw.line(inner,fill="#344952",width=3)
        if value>.02:
            draw.polygon(throat,fill="#182C36")
    else:
        draw.rectangle(box,fill="#263F4C")
        for x in (510,756):
            draw.rounded_rectangle((x,235,x+14,485),radius=7,fill=ref,outline="#F9E7A5",width=3)
        theta=value*1.39
        for x,sign in ((517,1),(763,-1)):
            upper,lower=[],[]
            for i in range(25):
                u=i/24
                cx=x+sign*123*math.cos(theta)*u
                cy=360-123*math.sin(theta)*u-10*math.sin(math.pi*u)*(1-.6*value)
                width=7*(1-u)
                upper.append((cx-sign*math.sin(theta)*width,cy-math.cos(theta)*width))
                lower.append((cx+sign*math.sin(theta)*width,cy+math.cos(theta)*width))
            draw.polygon(upper+list(reversed(lower)),fill=moving)
            draw.line(upper,fill=moving,width=3)
            tx,ty=upper[-1]
            draw.ellipse((tx-2,ty-2,tx+2,ty+2),fill=moving)
            draw.ellipse((x-6,354,x+6,366),fill=moving,outline="#E2D9BF",width=2)
        cue=ir.get("flow_cue")
        if cue and cue["start_frac"]<=t<=cue["end_frac"]:
            progress=(t-cue["start_frac"])/(cue["end_frac"]-cue["start_frac"])
            tracer_color = cue.get("color", DEFAULT_TRACER_COLOR)
            for x,lag in TRACER_LANES:
                p=max(0,min(1,progress+lag))
                forward=cue["direction"]=="forward"
                y=456-192*p if forward else 257+80*(1-abs(2*p-1))
                direction=-1 if forward or p>=.5 else 1
                draw.line((x,y-direction*20,x,y),fill=TRACER_TRAIL_COLOR,width=2)
                draw.polygon([(x,y+direction*20),(x-6,y+direction*12),(x+6,y+direction*12)],fill=tracer_color)
                draw.ellipse((x-8,y-8,x+8,y+8),fill=tracer_color,outline="white",width=1)


def draw_auxiliary(draw,r,t):
    ir=r["ir"]
    mode=ir["mechanism_mode"]
    left,top,right,bottom=r["ref_box"]
    for a in ir.get("auxiliary_structures",[]):
        onset=min((event["start_frac"] for event in ir.get("label_events",[])
                   if event["target_id"]==a["id"]),default=0)
        if t<onset:
            continue
        x,y={"left":(418,460),"right":(865,225),"top":(640,200)}[a["side"]]
        if mode=="curtain_cover" and a["side"]=="right":
            y=385
        target={"left":(left,(top+bottom)//2),"right":(right,(top+bottom)//2),"top":((left+right)//2,top)}[a["side"]]
        dx,dy=target[0]-x,target[1]-y
        length=max(1,math.hypot(dx,dy))
        for offset in range(12,int(length)-3,10):
            draw.line((x+dx*offset/length,y+dy*offset/length,x+dx*(offset+4)/length,y+dy*(offset+4)/length),fill="#667785",width=1)
        active=any(row["start_frac"]<=t<=row["end_frac"] and a["id"] in row.get("active_auxiliary_ids",[])
                   for row in ir["transitions"])
        draw.ellipse((x-12,y-12,x+12,y+12),fill=a["color"],outline="white" if active else a["color"],width=4)


def audit(video,r):
    samples=Samples(video)
    ir=r["ir"]
    mode=ir["mechanism_mode"]
    cue = ir.get("flow_cue")
    tracer_color = cue.get("color", DEFAULT_TRACER_COLOR) if cue else DEFAULT_TRACER_COLOR
    def measure(t):
        left,top,right,bottom=r["ref_box"]
        pad_x,pad_y=15,10
        img=samples.frame(t)[top-pad_y:bottom+pad_y,left-pad_x:right+pad_x]
        width,height=right-left,bottom-top
        mid_y=height//2+pad_y
        ref=mask(img,"#F9E7A5",28)
        ys,xs=np.where(ref)
        fixed=bool(len(xs) and abs(np.ptp(xs)-width)<=width*.1
                   and abs(int(xs.max())+int(xs.min())-width-2*pad_x)<width*.1
                   and abs(int(ys.max())+int(ys.min())-height-2*pad_y)<height*.1)
        moving=mask(img,ir["moving_structure"]["color"])
        if mode=="curtain_cover":
            open_area = 0.041 * math.pi * 123 * 118
            full_area = math.pi * 123 * 118
            val = (moving.sum()-open_area)/(full_area-open_area)
        elif mode=="radial_aperture":
            val=(moving[mid_y].sum()-32)/160
        elif mode=="paired_pore":
            mid_x = width // 2 + pad_x
            ix = np.flatnonzero(moving[mid_y])
            left_cells, right_cells = ix[ix < mid_x], ix[ix >= mid_x]
            if left_cells.size and right_cells.size:
                # The central gap includes the closed pore's three-pixel seam.
                gap = max(0, int(right_cells.min()) - int(left_cells.max()) - 3)
                val = gap / 90.0
            else:
                val = -1
        else:
            frame_frac = round(t*(samples.count-1)) / max(1,samples.count-1)
            if cue and cue["start_frac"] <= frame_frac <= cue["end_frac"]:
                # Restrict exclusion to the tracer lanes and include blended edge pixels.
                for x,_ in TRACER_LANES:
                    col = x-left+pad_x
                    lane = slice(col-10,col+11)
                    band = img[:,lane]
                    traces = mask(band,tracer_color,30) | mask(band,TRACER_TRAIL_COLOR,30)
                    moving[:,lane] &= ~cv2.dilate(traces.astype(np.uint8), np.ones((5,5),np.uint8)).astype(bool)
            _,ix=np.where(moving)
            mid_x=width//2+pad_x
            left_tip=ix[ix<mid_x]
            right_tip=ix[ix>=mid_x]
            if len(left_tip) and len(right_tip):
                gap=max(0,int(right_tip.min())-int(left_tip.max())-1)
                val=math.acos(np.clip(1-gap/246,-1,1))/1.39
            else:
                val=-1
        return bool(fixed),float(val)
    try:
        rows=samples.labels(r)
        rows.append(dict(id="fixed_reference",passed=all(measure(t)[0] for t in (0,.5,1))))
        if not ir["transitions"]:
            rows.append(dict(id="static_contrast",passed=all(abs(measure(t)[1]-ir["initial_value"])<.16
                                                            for t in (0,.5,1))))
        for tr in ir["transitions"]:
            times=np.linspace(tr["start_frac"],tr["end_frac"],5)
            values=np.array([measure(t)[1] for t in times])
            expected=np.array([state(ir,t) for t in times])
            sign=np.sign(expected[-1]-expected[0])
            passed=np.max(abs(values-expected))<.16 and np.min(np.diff(values)*sign)>=-.04
            if sign:
                passed &= (values[-1]-values[0])*sign >= abs(expected[-1]-expected[0])*.55
            rows.append(dict(id=tr["id"],passed=bool(passed),measured=values.tolist()))
        if cue:
            positions=[]
            lanes=[]
            for p in (.1,.5,.9):
                img=samples.frame(cue["start_frac"]+p*(cue["end_frac"]-cue["start_frac"]))
                centers=[]
                for x,_ in TRACER_LANES:
                    paint = mask(img[235:485,x-8:x+9],tracer_color)
                    # The direction marker is shorter vertically than the circle.
                    circles = cv2.morphologyEx(paint.astype(np.uint8),cv2.MORPH_OPEN,np.ones((10,5),np.uint8))
                    ys=np.where(circles)[0]
                    centers.append(float(np.median(ys))+235 if len(ys)>10 else None)
                lanes.append(centers)
                positions.append(float(np.median(centers)) if None not in centers else 999)
            a,b,c=positions
            passed=(a>395 and a>b>c and c<320) if cue["direction"]=="forward" else (a<b and c<b<=360 and abs(a-c)<25)
            for start,middle,end in zip(*lanes):
                if None in (start,middle,end):
                    passed=False
                elif cue["direction"]=="forward":
                    passed &= start>middle>end and start>375 and end<325
                else:
                    passed &= start<middle and end<middle<=360
            rows.append(dict(id="valve_flow",passed=bool(passed),positions=positions,lane_positions=lanes))
        return dict(passed=all(row["passed"] for row in rows),events=rows)
    finally:
        samples.cap.release()
