"""Measure registered teaching events in decoded Manim frames."""
import cv2
import numpy as np


def audit_flow(video, registry):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    def sample(fraction):
        cap.set(cv2.CAP_PROP_POS_FRAMES,min(frames-1,max(0,round(fraction*fps*registry["duration"]))))
        ok, image = cap.read()
        if not ok or image.shape[:2] != (720,1280):
            raise ValueError("Cannot sample registered flow frame")
        return image.astype(float)
    def ink(image, color):
        return np.max(np.abs(image-np.array(color)),axis=2)<52
    rows = []
    try:
        for event in registry["events"]:
            start = event["start"]
            kind = event["kind"]
            if kind == "label":
                x,y,r,b = map(round,event["box"])
                def visible(t):
                    patch = sample(t)[y:b,x:r]
                    white = ink(patch,[245,245,245]).mean()
                    return .012 < white < .65
                passed = visible(min(.999,start+.25/registry["duration"])) and (start<.03 or not visible(start-.03))
                record = {}
            else:
                a,b = np.array(event["begin"]),np.array(event["end"])
                vec = b-a
                left,top = np.floor(np.minimum(a,b)-18).astype(int)
                right,bottom = np.ceil(np.maximum(a,b)+19).astype(int)
                ys,xs = np.mgrid[top:bottom,left:right]
                tmap = ((xs-a[0])*vec[0]+(ys-a[1])*vec[1])/np.dot(vec,vec)
                distance = np.abs((xs-a[0])*vec[1]-(ys-a[1])*vec[0])/np.linalg.norm(vec)
                stop = event["stop"]
                def patch(t):
                    return sample(t)[top:bottom,left:right]
                edge_bgr = dict(energy=[77,211,255],matter=[186,230,126],signal=[255,205,119],inhibition=[153,156,248])[kind]
                def edge_ink(t):
                    mask = ink(patch(t),edge_bgr) & (distance<5) & (tmap>.1) & (tmap<.85)
                    return len(np.unique(np.floor(tmap[mask]*10)))
                present = edge_ink(min(.999,stop))>=6
                early = start>.04 and edge_ink(start-.035)>=6
                positions = []
                for frac in (.2,.5,.8):
                    offset = (stop-start)*frac/(3 if kind=="matter" else 1)
                    mask = ink(patch(start+offset),[239,88,239]) & (distance<15)
                    positions.append(round(float(np.median(tmap[mask])),3) if mask.sum()>=9 else None)
                if kind=="inhibition":
                    direction = all(v is None for v in positions)
                    cap_mask = ink(patch(min(.999,stop)),edge_bgr) & (abs(tmap-1)*np.linalg.norm(vec)<4) & (distance>6)
                    direction = direction and cap_mask.sum()>=8
                else:
                    direction = all(v is not None and abs(v-f)<.15 for v,f in zip(positions,(.2,.5,.8)))
                opening_ok = edge_ink(0)>=6 if event.get("initial_state")=="visible" else not early
                passed = present and opening_ok and direction
                record = dict(marker_positions=positions,edge_visible=bool(present),early=bool(early))
            rows.append(dict(id=event["id"],kind=kind,passed=bool(passed),**record))
    finally:
        cap.release()
    return dict(passed=bool(rows) and all(r["passed"] for r in rows),events=rows)
