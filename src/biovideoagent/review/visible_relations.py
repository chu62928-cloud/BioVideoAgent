"""Check declared relations on flat, palette-bound raster plates."""
import math

import av
import numpy as np
from scipy import ndimage as ndi


KINDS = ("terminal_inside", "boundary_follows", "first_arrival")
CAPABILITIES = (
    "visible_relations measures " + " or ".join(KINDS) + " on flat diagram frames. "
    "Supply distinct source and target palette entity names, target component count (targets), "
    "and start/end in seconds. boundary_follows also needs side. "
    "For first_arrival, start/end are the allowed first-contact window. Use one reliably visible target and two unique opaque fills. The pair must be identifiable and initially separated. "
    "Assess changes of shape, movement and other functional observations "
    "through the visible action, entity timeline and independent visual review. "
    "A functional dependency does not imply geometric contact or separation."
)


def contract_error(rows, guide, duration):
    if not isinstance(rows, list) or len(rows) > 12:
        return "expected up to twelve visible relations"
    names = {row["entity"]: row["color"].lower() for row in guide
             if isinstance(row, dict) and isinstance(row.get("entity"), str) and isinstance(row.get("color"), str)}
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip() or row["id"] in seen:
            return "expected a unique visible relation id"
        seen.add(row["id"])
        if row.get("kind") not in KINDS:
            return f"unsupported visible relation {row.get('kind')!r}. {CAPABILITIES}"
        pair = [row.get(k) for k in ("source", "target")]
        if any(not isinstance(k, str) or k not in names or list(names.values()).count(names[k]) != 1 for k in pair) or pair[0] == pair[1]:
            return "expected distinct scoped source and target with unique palette colors"
        if type(row.get("targets")) is not int or not 1 <= row["targets"] <= 8:
            return "expected number of visible, separated target components (1 to 8)"
        if row["kind"] == "boundary_follows" and row.get("side") not in ("bottom", "top", "left", "right"):
            return "expected a target boundary side"
        if row["kind"] == "first_arrival" and row["targets"] != 1:
            return "first_arrival requires one target"
        times = [row.get(k) for k in ("start", "end")]
        if not duration or any(type(t) not in (float, int) or not math.isfinite(t) for t in times) or not 0 <= times[0] < times[1] <= duration:
            return "invalid visible relation time window"


def color_masks(image, colors):
    # Match colors and their opacity blends against the plate background.
    h,w = image.shape[:2]
    corners = image[[0,0,h-1,h-1],[0,w-1,0,w-1]]
    bg = np.median(corners.astype(float), axis=0)
    rgb = image.astype(np.float32) - bg.astype(np.float32)
    scores = {}
    for name, color in colors.items():
        delta = np.array(list(bytes.fromhex(color.lstrip("#"))), dtype=np.float32) - bg
        alpha = np.sum(rgb * delta, axis=2) / max(1., delta @ delta)
        residual = np.max(np.abs(rgb - np.clip(alpha,0,1)[:,:,None] * delta), axis=2)
        scores[name] = np.where((alpha > .19) & (np.max(np.abs(rgb),axis=2) > 22), residual, 255.)
    return {name:(score < 15) & (score + 2 < np.minimum.reduce([value for other,value in scores.items() if other != name]))
            for name,score in scores.items()}


def components(mask):
    labels, n = ndi.label(mask, np.ones((3,3)))
    counts = np.bincount(labels.ravel())
    return [labels == i for i in range(1,n+1) if counts[i] >= max(6, mask.size * .00008)]


def terminals(mask):
    # Zhang-Suen thinning preserves the ends of a branched foreground stroke.
    yy,xx = np.nonzero(mask)
    if not len(xx):
        return []
    y0,x0 = yy.min(),xx.min()
    a = np.pad(mask[y0:yy.max()+1,x0:xx.max()+1],1).astype(np.uint8)
    while True:
        changed = False
        for phase in (0,1):
            c = a[1:-1,1:-1]
            n = [a[:-2,1:-1],a[:-2,2:],a[1:-1,2:],a[2:,2:],a[2:,1:-1],a[2:,:-2],a[1:-1,:-2],a[:-2,:-2]]
            count = sum(n)
            turns = sum(((u==0)&(v==1)).astype(np.uint8) for u,v in zip(n,n[1:]+n[:1]))
            p,q,r,s = n[::2]
            zeros = ((p*q*r==0)&(q*r*s==0)) if phase == 0 else ((p*q*s==0)&(p*r*s==0))
            cut = (c==1)&(count>=2)&(count<=6)&(turns==1)&zeros
            if cut.any():
                c[cut] = 0
                changed = True
        if not changed:
            break
    neighbors = ndi.convolve(a,np.ones((3,3),dtype=np.uint8),mode="constant")
    return [(int(y+y0-1),int(x+x0-1)) for y,x in zip(*np.where((a==1)&(neighbors==2)))]


def observe(source, target, relation):
    # At the 640-pixel analysis scale, isolated codec speckles are too small to be
    # a measurable filled target. Small subjects yield UNMEASURED instead of a pass.
    targets = [part for part in components(ndi.binary_closing(target, iterations=2))
               if part.sum() >= max(16, target.size * .00025)]
    if len(targets) != relation["targets"] or not source.any():
        return {"status":"UNMEASURED","reason":"missing or ambiguous palette components", "target_count":len(targets)}
    readings = []
    if relation["kind"] == "terminal_inside":
        paths = components(source)
        if len(paths) != 1:
            return {"status":"UNMEASURED","reason":"expected one continuous branching path"}
        tips = terminals(paths[0])
        width = ndi.distance_transform_edt(source)
        used = set()
        if not tips:
            return {"status":"UNMEASURED","reason":"no visible path ends"}
        for region in targets:
            best = 0.
            point = None
            nearest_distance = float("inf")
            distance = ndi.distance_transform_edt(~region)
            for y,x in tips:
                if (x,y) in used:
                    continue
                radius = max(8, int(math.ceil(4 * width[y,x])))
                y0,y1=max(0,y-radius),min(y+radius+1,target.shape[0])
                x0,x1=max(0,x-radius),min(x+radius+1,target.shape[1])
                gy,gx = np.ogrid[y0:y1,x0:x1]
                d = (gy-y)**2 + (gx-x)**2
                ring = (d<=radius**2)&(d>=(.7*radius)**2)
                support = float(np.mean(region[y0:y1,x0:x1][ring]))
                if point is None or support>best or (support == best and distance[y,x]<nearest_distance):
                    best,point,nearest_distance=support,[x,y],distance[y,x]
            if point and best >= .62:
                used.add(tuple(point))
            readings.append({"point_px":point,"surrounding_target_fraction":round(best,3),"passed":best>=.62})
    else:
        side = relation["side"]
        for region in targets:
            band = source
            if side in ("right","left"):
                region,band=region.T,band.T
            if side in ("top","left"):
                region,band=region[::-1],band[::-1]
            x = np.flatnonzero(region.any(axis=0))
            span = x[len(x)//5:len(x)-len(x)//5]
            errors = []
            for col in span:
                edge = np.flatnonzero(region[:,col])[-1]
                line = np.flatnonzero(band[:,col])
                if line.size:
                    # Signed distance beyond or short of the painted band.
                    nearest = line[np.argmin(np.abs(line-edge))]
                    # Pixel cells that are immediate neighbors share an edge.
                    # Report the width of the empty interval, not center-to-center distance.
                    delta = int(edge-nearest)
                    errors.append(int(np.sign(delta)) * max(0,abs(delta)-1))
            if not errors or len(errors)<.9*len(span):
                return {"status":"UNMEASURED","reason":"insufficient shared scanlines"}
            deviation = float(np.percentile(np.abs(errors),90))
            readings.append({"median_signed_gap_px":round(float(np.median(errors)),1),
                             "p90_deviation_px":round(deviation,1),"passed":deviation<=max(2,target.shape[0]/180)})
    return {"status":"PASS" if all(v["passed"] for v in readings) else "FAIL","components":readings}


def measure_video(path, scene):
    rows = scene["observable_contract"]["visible_relations"]
    names = {r[k] for r in rows for k in ("source","target")}
    colors = {r["entity"]:r["color"] for r in scene["entity_style_guide"] if r["entity"] in names}
    results = {r["id"]:[] for r in rows}
    with av.open(str(path)) as video:
        rate = video.streams.video[0].average_rate
        period = 1 / float(rate) if rate else 0
        origin = None
        last_image = None
        last_readings = {}
        for frame in video.decode(video=0):
            if frame.time is None:
                continue
            if origin is None:
                origin = float(frame.time)
            t = float(frame.time) - origin
            active = [r for r in rows if (0 if r["kind"] == "first_arrival" else r["start"]) <= t < r["end"]]
            if not active:
                continue
            rgb = frame.reformat(width=640,height=round(frame.height*640/frame.width),format="rgb24").to_ndarray()
            if last_image is None or not np.array_equal(last_image, rgb):
                masks = color_masks(rgb, colors)
                last_image = rgb
                last_readings.clear()
            for r in active:
                key = r["id"]
                if key not in last_readings:
                    if r["kind"] == "first_arrival":
                        # Opaque fills only. Blended edges and labels can imitate contact.
                        fills = []
                        for name in (r["source"], r["target"]):
                            color = np.array(list(bytes.fromhex(colors[name].lstrip("#"))))
                            fills.append(np.abs(rgb.astype(np.int16) - color).max(axis=2) < 35)
                        subject, target = fills
                        visible = subject.sum() >= 6 and target.sum() >= 16
                        touching = (subject & ndi.binary_dilation(target, iterations=2)).sum() >= 3
                        last_readings[key] = {"status": ("CONTACT" if touching else "SEPARATE")
                                              if visible else "UNMEASURED"}
                    else:
                        last_readings[key] = observe(masks[r["source"]], masks[r["target"]], r)
                results[key].append({"time_s": round(t,4), **last_readings[key]})
    report = {}
    for relation in rows:
        samples = results[relation["id"]]
        times = [sample["time_s"] for sample in samples]
        # One video frame of quantization is allowed at window endpoints.
        limit = period + .0002
        covered = bool(times and period and times[0] - (0 if relation["kind"] == "first_arrival" else relation["start"]) <= limit and
                       relation["end"] - times[-1] <= limit and
                       all(0 < b-a <= limit for a,b in zip(times,times[1:])))
        report[relation["id"]] = {"definition": relation, "samples": samples,
                                  "window_covered": covered,
                                  "passed": covered and all(v["status"] == "PASS" for v in samples)}
        if relation["kind"] == "first_arrival":
            first = next((s["time_s"] for s in samples if s["status"] == "CONTACT"), None)
            observed = (first is not None and samples[0]["status"] == "SEPARATE"
                        and all(s["status"] != "UNMEASURED" for s in samples if s["time_s"] <= first))
            report[relation["id"]].update(
                first_contact_s=first, passed=bool(covered and observed and first >= relation["start"]))
    return report
