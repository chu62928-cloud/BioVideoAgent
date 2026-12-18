"""Conserved particles in a continuous field or two communicating regions."""
import hashlib
import json
import math
import random
import re

import cv2
import numpy as np

from ...ir_fields import ValidationCollector
from ...parametric_scene import Samples, check, compile_scene, identities, mask, particle, windows

NAME = "spatial_gradient"
MODES = ("open_medium","selective_membrane","equilibrium_exchange")
FIELD_MODE_RULES = (
    'The archetype is always "spatial_gradient". open_medium, selective_membrane and equilibrium_exchange are '
    'field_mode values. For a continuous medium without a membrane use barrier.style="none" and permeant=true '
    'for all species. If any species has permeant=false, use barrier.style="semi_permeable".'
)
MODE_GUIDE = FIELD_MODE_RULES + " " + ("Use only circle, square or diamond for particle shape throughout design, entity_style_guide and observable_contract. Use open_medium only for one center region spreading radially outward. "
              "For all left/right net migration use selective_membrane, including continuous media with style none. "
              "For dynamic equilibrium use equilibrium_exchange with equal bidirectional exchange in left and right regions. "
              "Both two-region modes with style none paint one continuous field. Label this Continuous medium or omit its label. The macro net-flux arrow above the field is on by default; set show_arrow: false in phases where the storyboard forbids direction arrows. Use arrow_scale: small for a shorter, thinner arrow when net flux weakens while keeping its direction. Label every species and both region IDs in two-compartment label_events.")
PROMPT = MODE_GUIDE + "\n" + """{archetype:spatial_gradient,field_mode:open_medium|selective_membrane|equilibrium_exchange,
regions:[{id,label,side:left|right|center,tint_color}],barrier:{id,label,style:none|permeable|semi_permeable},
species:[{id,label,color,shape:circle|square|diamond,permeant:boolean,initial_counts:{region_id:int},final_counts:{region_id:int}}],
phases:[{id,start_frac,end_frac,show_arrow?:boolean,arrow_scale?:normal|small,process:diffuse|osmosis_net_flow|dynamic_equilibrium,active_species_ids:[id],net_flux_direction:left_to_right|right_to_left|outward|balanced_zero}],
label_events:[{target_id,text,start_frac}]}. open_medium is radial diffusion in one center region. Use selective_membrane for left/right net migration, with barrier style none for a continuous medium and all species permeant. Use equilibrium_exchange for balanced exchange. Particle shapes: circle, square, diamond.
arrow_scale defaults to normal. Use 12-36 particles per species and distinct colors. Transfer then equilibrate in separate shots."""


TOP_LEVEL_REQUIRED = "archetype field_mode regions barrier species phases label_events"
TOP_LEVEL_OPTIONAL = ""
ALLOWED_FIELDS = frozenset((TOP_LEVEL_REQUIRED + " " + TOP_LEVEL_OPTIONAL).split())


def validate(ir):
    c=ValidationCollector()
    ir=dict(label_events=[]) | ir if isinstance(ir,dict) else {}
    c.check_fields(ir,NAME,TOP_LEVEL_REQUIRED,TOP_LEVEL_OPTIONAL)
    c.check_choice(ir,NAME,"archetype",[NAME])
    mode=ir.get("field_mode")
    known=c.check_choice(ir,NAME,"field_mode",MODES)
    ids=set()
    regions=list(c.rows(ir,"regions"))
    species=list(c.rows(ir,"species"))
    phases=list(c.rows(ir,"phases"))
    for path,row in regions:
        c.check_fields(row,path,"id label side tint_color")
        c.structure(row,path,ids)
        c.check_choice(row,path,"side",("left","right","center"))
    sides=[r.get("side") for _,r in regions]
    expected=["center"] if mode=="open_medium" else ["left","right"]
    if known:
        c.add(sorted(sides,key=str)==expected,f"regions[*].side={sides!r} for field_mode={mode!r}; expected {expected!r}")
    region_ids=ids.copy()
    left=next((r.get("id") for _,r in regions if r.get("side")=="left"),None)
    barrier=ir.get("barrier")
    c.check_fields(barrier,"barrier","id label style")
    if isinstance(barrier,dict):
        c.structure(barrier,"barrier",ids)
        c.check_choice(barrier,f"barrier (field_mode={mode!r})","style",("none",) if mode=="open_medium" else ("none","permeable","semi_permeable"))
    c.add(1<=len(species)<=2,"species: expected 1 or 2 entries")
    species_ids=[r.get("id") for _,r in species if isinstance(r.get("id"),str)]
    allowed={"open_medium":(("diffuse",),("outward",)), "selective_membrane":(("diffuse","osmosis_net_flow"),("left_to_right","right_to_left")),
             "equilibrium_exchange":(("dynamic_equilibrium",),("balanced_zero",))}
    c.add(0<len(phases)<=12,"phases: expected 1-12 entries")
    previous=0
    for path,row in phases:
        c.check_fields(row,path,"id start_frac end_frac process active_species_ids net_flux_direction","show_arrow arrow_scale")
        if "arrow_scale" in row:
            c.check_choice(row,path,"arrow_scale",("normal","small"))
        c.add(type(row.get("show_arrow",True)) is bool,f"{path}.show_arrow: expected boolean")
        previous=c.window(row,path,previous)
        active=row.get("active_species_ids")
        c.add(isinstance(active,list) and active and all(k in species_ids for k in active),f"{path}.active_species_ids={active!r}; expected nonempty IDs from {species_ids}")
        if known:
            processes,directions=allowed[mode]
            c.check_choice(row,path,"process",processes)
            c.check_choice(row,path,"net_flux_direction",directions)
    for path,row in species:
        c.check_fields(row,path,"id label color shape permeant initial_counts final_counts")
        c.structure(row,path,ids)
        c.check_choice(row,path,"shape",("circle","square","diamond"))
        c.add(type(row.get("permeant")) is bool,f"{path}.permeant: expected boolean")
        if row.get("permeant") is False and isinstance(barrier,dict):
            c.add(barrier.get("style") == "semi_permeable",
                  f'{path}.permeant=false requires barrier.style="semi_permeable"')
        a,b=row.get("initial_counts"),row.get("final_counts")
        valid=True
        for key,counts in (("initial_counts",a),("final_counts",b)):
            valid &= c.add(isinstance(counts,dict) and all(type(n) is int and n>=0 for n in counts.values()),
                           f"{path}.{key}={counts!r}; expected nonnegative integer counts")
            if isinstance(counts,dict):
                c.add(counts.keys()<=region_ids,f"{path}.{key} contains unknown regions {sorted(counts.keys()-region_ids)}")
        if not valid:
            continue
        start,end=sum(a.values()),sum(b.values())
        c.add(start==end,f"{path} ({row.get('id')!r}) is not conserved: sum(initial_counts)={start} != sum(final_counts)={end} (difference={end-start})")
        c.add(1<=start<=36,f"{path}: initial particle total {start}, expected 1-36")
        if row.get("permeant") is False or mode=="equilibrium_exchange":
            c.add(all(a.get(k,0)==b.get(k,0) for k in region_ids),f"{path}: forbidden redistribution {a} -> {b}")
        if mode=="equilibrium_exchange":
            c.add(len({a.get(k,0) for k in region_ids})==1,f"{path}: unequal equilibrium counts {a}")
        if mode=="selective_membrane" and isinstance(left,str):
            before,after=a.get(left,0),b.get(left,0)
            active=[(p,r) for p,r in phases if isinstance(r.get("active_species_ids"),list) and row.get("id") in r["active_species_ids"]]
            if before!=after or (row.get("permeant") and active):
                direction="left_to_right" if before>after else "right_to_left"
                if before == after:
                    c.add(False, f"{path}: left count did not change ({before}); remove this species from net-flow phases or specify a transfer")
                else:
                    c.add(active and all(r.get("net_flux_direction")==direction for _,r in active),
                          f"{path}: left count {before}->{after} requires net_flux_direction={direction!r} "
                          f"in every active phase; got {[r.get('net_flux_direction') for _,r in active]}")
                initial_offset, final_offset = 2*before-start, 2*after-start
                if before != after and (abs(final_offset) >= abs(initial_offset) or initial_offset*final_offset < 0):
                    lo = min(before, start-before)+1
                    hi = max(before, start-before)-1
                    midpoint = start/2
                    reason = "overshoots equilibrium" if initial_offset*final_offset < 0 else "does not reduce the gradient"
                    bounds = (lo, min(hi, start//2)) if before < midpoint else (max(lo, (start+1)//2), hi)
                    target = (f"choose final left count in {bounds[0]}..{bounds[1]} without crossing the midpoint"
                              if bounds[0] <= bounds[1] else "no integer target reduces this starting gradient without crossing the midpoint")
                    c.add(False, f"{path}: final left count {after} {reason} (total={start}, midpoint={midpoint:g}) "
                          f"from initial left={before}; convergence requires the range {lo}..{hi}; {target}")
    for path, row in species:
        for region_path, region in regions:
            colors = [row.get("color"), region.get("tint_color")]
            if all(isinstance(color,str) and re.fullmatch("#[0-9a-fA-F]{6}",color) for color in colors):
                rgb, background = (bytes.fromhex(color[1:]) for color in colors)
                contrast = max(abs(a-b) for a,b in zip(rgb,background))
                c.add(contrast>=75, f"{path}.color and {region_path}.tint_color need channel difference >=75; got {contrast}")
    c.labels(ir,ids,set(species_ids) | (region_ids if mode in ("selective_membrane","equilibrium_exchange") else set()))
    c.raise_if_any(NAME)
    return ir


def compile_ir(ir,scene,folder,ctx):
    validate(ir)
    rng=random.Random(int(hashlib.sha256((scene["scene_id"]+json.dumps(ir,sort_keys=True,separators=(",",":"))).encode()).hexdigest()[:8],16))
    regions=sorted(ir["regions"],key=lambda r:r["side"])
    objects=[]
    tracks=[]
    top,bottom=220,495
    for r in regions:
        x0,x1={"left":(195,640),"right":(640,1085),"center":(195,1085)}[r["side"]]
        objects.append(r|dict(role="region",box=[x0,top,x1,bottom],slot=[x0,115,x1,190]))
    barrier=ir["barrier"]
    objects.append(barrier|dict(role="barrier",slot=[450,526,830,610]))
    mode=ir["field_mode"]
    # Reserve both endpoints of every crossing before allocating stationary slots.
    grid=[(32+32*column,244+32*row) for column in range(13) for row in range(8)]
    used={-1:set(),1:set()}
    def shuffled_slots(slots):
        # Deal one slot per column each round to spread sparse populations.
        columns={}
        for x,y in slots:
            columns.setdefault(x,[]).append((x,y))
        for column in columns.values():
            rng.shuffle(column)
        ordered=[]
        while any(columns.values()):
            xs=[x for x,column in columns.items() if column]
            rng.shuffle(xs)
            # Separate the first pair for sparse populations.
            if len(xs)>1:
                low,high=min(xs),max(xs)
                edges=[low,high]
                rng.shuffle(edges)
                xs=edges+[x for x in xs if x not in edges]
            ordered.extend(columns[x].pop() for x in xs)
        return iter(ordered)
    crossings={side:shuffled_slots(grid) for side in (-1,1)}
    exchange_lane=0
    core=sorted(((x,y) for x in range(-5,6) for y in range(-3,4)),
                key=lambda xy:(xy[0]**2+xy[1]**2,xy))
    for k,s in enumerate(ir["species"]):
        objects.append(s|dict(role="species",slot=([60,526,430,610] if k==0 else [850,526,1220,610])))
        counts=s["initial_counts"]
        n=sum(counts.values())
        left=counts.get(regions[0]["id"],0)
        new_left=s["final_counts"].get(regions[0]["id"],0)
        pairs=min(left,4,max(2,left//4)) if mode=="equilibrium_exchange" and s["permeant"] else 0
        for i in range(n):
            side=-1 if i<left else 1
            dest=-1 if i<new_left else 1
            if i<pairs or left<=i<left+pairs:
                dest=-side
            if mode=="open_medium":
                # Interleave species near the origin and expand the field horizontally.
                rank=sum(min(i,sum(other["initial_counts"].values())) for other in ir["species"])
                rank+=sum(i<sum(other["initial_counts"].values()) for other in ir["species"][:k])
                x,y=core[rank]
                start=[640+28*x,356+28*y]
                end=[640+80*x,356+38*y]
            elif side!=dest:
                if pairs:
                    # Opposite flows use different rows. Offset each paired crossing in time.
                    lane=exchange_lane+(i if side<0 else i-left)*2+(side>0)
                    distance=32+32*(lane//8)
                    y=244+32*(lane%8)
                    source=target=(distance,y)
                else:
                    source=next(crossings[side])
                    target=next(crossings[dest])
                used[side].add(source)
                used[dest].add(target)
                start=[640+side*source[0],source[1]]
                end=[640+dest*target[0],target[1]]
            else:
                start=end=None
            tracks.append(dict(species=s["id"],start=start,end=end,side=side,phase=rng.uniform(0,2*math.pi)))
        exchange_lane+=2*pairs
    available={}
    for side,occupied in used.items():
        free=[slot for slot in grid if slot not in occupied]
        available[side]=shuffled_slots(free)
    for track in tracks:
        if track["start"] is None:
            side=track["side"]
            distance,y=next(available[side])
            track["start"]=track["end"]=[640+side*distance,y]
    if mode=="selective_membrane":
        for species in ir["species"]:
            movers=[tr for tr in tracks if tr["species"]==species["id"] and tr["start"]!=tr["end"]]
            rng.shuffle(movers)
            for index,track in enumerate(movers):
                track.update(transfer_index=index,transfer_count=len(movers))
    geometry=dict(objects=objects,ir=ir,field_mode=mode,tracks=tracks,barrier_x=640,
                  phases=ir["phases"],expected_counts={s["id"]:{"start":s["initial_counts"],"end":s["final_counts"]} for s in ir["species"]},
                  paired_crossings=sum(t["start"][0]<640<t["end"][0] for t in tracks) if mode=="equilibrium_exchange" else 0)
    return compile_scene(ir,scene,folder,ctx,geometry,draw_frame)


def progress(ir,sid,t):
    phases=[p for p in ir["phases"] if sid in p["active_species_ids"]]
    span=sum(p["end_frac"]-p["start_frac"] for p in phases)
    return sum(max(0,min(t,p["end_frac"])-p["start_frac"]) for p in phases)/span if span else 0


def draw_frame(draw,r,t):
    ir=r["ir"]
    free = ir["field_mode"] != "open_medium" and ir["barrier"]["style"] == "none"
    if free:
        left=next(obj for obj in r["objects"] if obj["role"]=="region" and obj["side"]=="left")
        draw.rectangle((195,220,1085,495),fill=left["tint_color"],outline="#ACB7C1",width=2)
    else:
        for obj in r["objects"]:
            if obj["role"]=="region":
                draw.rectangle(obj["box"],fill=obj["tint_color"],outline="#ACB7C1",width=2)
    if ir["barrier"]["style"]!="none":
        for y in range(220,496,24):
            draw.line((640,y,640,y+13),fill="#C6CED6",width=4)
    for p in ir["phases"]:
        if p.get("show_arrow",True) and (p["start_frac"] <= t < p["end_frac"] or t == p["end_frac"] == 1):
            direction=p["net_flux_direction"]
            active = [s for s in ir["species"] if s["id"] in p["active_species_ids"]]
            if ir["field_mode"]=="selective_membrane" and all(
                    all(s["initial_counts"].get(k,0)==s["final_counts"].get(k,0) for k in
                        s["initial_counts"].keys() | s["final_counts"].keys()) for s in active):
                continue
            signs={"outward":(-1,1),"balanced_zero":(-1,1),"left_to_right":(1,),"right_to_left":(-1,)}[direction]
            length, width, head, half_height = (34,2,6,3) if p.get("arrow_scale") == "small" else (60,3,9,5)
            for sign in signs:
                x = 640 + sign * length
                draw.line((640,204,x,204),fill="#DEE7EB",width=width)
                draw.polygon([(x,204),(x-sign*head,204-half_height),(x-sign*head,204+half_height)],fill="#DEE7EB")
    for s in ir["species"]:
        p=progress(ir,s["id"],t)
        for track in r["tracks"]:
            if track["species"]!=s["id"]:
                continue
            a,b=track["start"],track["end"]
            phase=track["phase"]
            if ir["field_mode"]=="equilibrium_exchange" and a!=b:
                # Symmetric offsets preserve paired flux; avoid coincident center samples.
                pair_row=(a[1]-244)//64
                progress_shifted=p+.12*math.sin(math.pi*p)*(pair_row-1.4)/2
                x=a[0]+(b[0]-a[0])*progress_shifted
                y=a[1]
            elif ir["field_mode"]!="open_medium" and a==b:
                envelope=math.sin(math.pi*t)
                amplitude=7 if ir["field_mode"]=="selective_membrane" else 22
                x=a[0]+amplitude*envelope*math.sin(2*math.pi*t+phase)
                y=a[1]+amplitude*envelope*math.cos(3*math.pi*t+phase)
                x=float(np.clip(x,209 if a[0]<640 else 654,626 if a[0]<640 else 1071))
                y=float(np.clip(y,234,481))
            else:
                envelope=math.sin(math.pi*t)
                local=np.clip(p*track["transfer_count"]-track["transfer_index"],0,1) if "transfer_index" in track else p
                x=a[0]+(b[0]-a[0])*local+4*envelope*math.sin(2*math.pi*t+phase)
                y=a[1]+(b[1]-a[1])*local+4*envelope*math.cos(4*math.pi*t+phase)
            particle(draw,x,y,s)


def audit(video,r):
    samples=Samples(video)
    ir=r["ir"]
    try:
        rows=samples.labels(r)
        for s in ir["species"]:
            times=sorted({float(t) for phase in ir["phases"] for t in np.linspace(phase["start_frac"],phase["end_frac"],11)})
            points=[]
            for t in times:
                binary=mask(samples.frame(t)[220:496,195:1086],s["color"]).astype(np.uint8)
                _,_,stats,centers=cv2.connectedComponentsWithStats(binary)
                points.append(centers[1:][stats[1:,cv2.CC_STAT_AREA]>=35]+[195,220])
            n=sum(s["initial_counts"].values())
            passed=all(len(q)>0 for q in points)
            counts=[int(sum(q[:,0]<640)) for q in points]
            metrics={"sample_fractions":times,"left_counts":counts,"total_counts":[len(q) for q in points],"expected_total":n}
            if passed and ir["field_mode"]=="open_medium":
                spread=[float(np.std(q[:,0])) for q in points]
                core=[bool(np.any(((q[:,0]-640)/54)**2+((q[:,1]-356)/48)**2<1)) for q in points]
                passed=all(core) and spread[-1]>spread[0]*2 and all(np.diff(spread)>-8)
                metrics.update(spread=spread,center_occupied=core)
            elif passed:
                left=next(obj["id"] for obj in ir["regions"] if obj["side"]=="left")
                a,b=s["initial_counts"].get(left,0),s["final_counts"].get(left,0)
                passed=counts[0]==a and counts[-1]==b and all(len(q)==n for q in (points[0],points[-1]))
                if not s["permeant"]:
                    passed &= all(c==a and len(q)==n for c,q in zip(counts,points))
                elif ir["field_mode"]=="equilibrium_exchange":
                    # Match actual detections across adjacent samples around the interface.
                    from scipy.optimize import linear_sum_assignment
                    forward=reverse=0
                    for u,v in zip(points,points[1:]):
                        costs=np.linalg.norm(u[:,None]-v,axis=2)
                        i,j=linear_sum_assignment(costs)
                        good=costs[i,j]<65
                        x,y=u[i[good],0],v[j[good],0]
                        forward+=int(sum((x<640)&(y>=640)))
                        reverse+=int(sum((x>=640)&(y<640)))
                    passed &= max(abs(c-a) for c in counts)<=1 and min(forward,reverse)>0 and abs(forward-reverse)<=1
                    metrics.update(forward=forward,reverse=reverse)
                elif a!=b:
                    passed &= all(np.diff(counts)*np.sign(b-a)>=-1)
            rows.append(dict(id=s["id"],passed=bool(passed),**metrics))
        return dict(passed=all(row["passed"] for row in rows),events=rows)
    finally:
        samples.cap.release()
