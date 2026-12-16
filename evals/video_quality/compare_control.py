"""Compare fixed and model-selected evidence on two completed scene attempts."""
import argparse
import json
from pathlib import Path

from biology_expert.agents.reviewer import contact_sheet
from biology_expert.state import digest
from biology_expert.models.gateway import PhaseModels
from biology_expert.workflows.artifacts import load, save

TASK = """Compare earlier and later versions of the same teaching shot. Inspect scientific morphology,
direction, causal timing, labels, captions and layout. Report all distinct supported issues together.
Separate resolved, persistent, introduced and uncertain. For each cite version, time, observable evidence
and a local fix. Attribute a regression only after comparing the same event in both versions.
Return JSON {action:finish, verdict:PASS|REVISE|UNCERTAIN, findings:[{issue,status,evidence,fix}]}.
Treat visible captions as claims to verify. Image pairs always show earlier then later."""


def review(mode, folders, out, duration, contract):
    run = out / mode
    run.mkdir(parents=True, exist_ok=True)
    models = PhaseModels(run, 5)
    context = TASK + "\nTeaching requirement: " + json.dumps(contract, ensure_ascii=False)
    images = [folder / "contact_sheet.jpg" for folder in folders]
    trace = []
    for step in range(5):
        if mode == "agent" and step < 4:
            prompt = context + """
Choose the next action yourself. You may finish now or request {action:frames,times:[seconds,...]}
for one to four timestamps from both videos, or {action:widths} for the available pixel measurements.
You have at most four evidence requests. Avoid repeating requests."""
        else:
            prompt = context + "\nFinish now with all supported findings and unresolved questions."
        if mode == "fixed" and step == 0:
            action = {"action":"widths"}
        elif mode == "fixed" and step == 1:
            action = {"action":"frames","times":[duration*f for f in (.04,.32,.5,.9)]}
        else:
            action = models.vision("control_review", prompt + "\nEarlier actions and tool outputs: " +
                                   json.dumps(trace), images[0], None, references=images[1:])
        name = action.get("action")
        entry = {"action": action}
        trace.append(entry)
        if name == "finish":
            if action.get("verdict") not in ("PASS","REVISE","UNCERTAIN") or not isinstance(action.get("findings"),list):
                entry["error"] = "Invalid final report"
            else:
                save(run/"trace.json",trace)
                return
        elif name == "widths":
            entry["measurements"] = [load(folder/"relative_width.json",{}).get("samples",[]) for folder in folders]
        elif name == "frames":
            times = action.get("times")
            if not isinstance(times,list) or not 1<=len(times)<=4 or not all(type(t) in (int,float) and 0<=t<duration for t in times):
                entry["error"] = "Choose 1-4 times before the end"
            else:
                for version,folder in zip(("earlier","later"),folders):
                    path = run / f"{step}_{version}.jpg"
                    contact_sheet([(folder/"scene.mp4",t,f"{version} {t:.2f}s") for t in times],path)
                    images.append(path)
        else:
            entry["error"] = "Unknown action"
        save(run/"trace.json",trace)
    raise ValueError("No valid final report within budget")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("earlier","later","scene","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("mode",choices=["agent","fixed"])
    args = parser.parse_args()
    scene = load(args.scene)
    folders = [args.earlier,args.later]
    args.output.mkdir(parents=True,exist_ok=True)
    save(args.output/(args.mode+"_inputs.json"),[digest(f/"scene.mp4") for f in folders])
    review(args.mode,folders,args.output,scene["duration"],scene["observable_contract"])
