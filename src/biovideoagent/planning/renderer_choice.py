"""Evidence required before substituting paid footage for a diagram."""
from ..planning.guidance import GENERATIVE, MIN_SCENE_DURATION

SUITABILITY = """Assess the frozen shot and actual failed Manim attempts. Return JSON
{decision:KEEP_MANIM|TRY_WAN,reason:string,physical_action:string,manim_fix:string,failed_attempt:string}.
Prefer Manim for paths, directional symbols, precise timings, measured relationships or graphs.
Choose TRY_WAN only for a recognizable physical structure or natural deformation that
the failed drawings could not show, when footage better communicates the physical teaching objective. State which frozen
requirements need separate object measurements. Assess suitability independently of execution
limits. Supply a concrete Manim fallback for the same defect if Wan cannot execute. Do not change the scientific scale, drop a mechanism or replace
a symbolic measurement by plausible-looking motion. Cite one supplied attempt path.
For KEEP_MANIM give one actionable manim_fix for the original failed time window, preserving
the same facts and neighboring structures. For TRY_WAN describe only the verifiable physical action.
Ordinary layout, code, caption, infrastructure or timing faults should stay on Manim."""


def generation_available(scene, board, task, ledger):
    sid = scene["scene_id"]
    used = sum(s["modality_route"] == GENERATIVE for s in board["scenes"])
    return (task.get("backend", "auto") == "auto" and task.get("render_strategy", "auto") == "auto"
            and scene["modality_route"] != GENERATIVE
            and scene.get("duration", 0) >= MIN_SCENE_DURATION[GENERATIVE]
            and used < board.get("max_generative_scenes", 0)
            and ledger.remaining("wan_t2i", sid) > 0 and ledger.remaining("wan_i2v", sid) > 0
            and ledger.remaining("deepseek") >= 3 and ledger.remaining("qwen") >= 2
            and ledger.remaining("qwen", sid, "keyframe_review") > 0
            and ledger.remaining("qwen", sid, "l1_review") > 0)


def proposed_scene(scene, choice, evidence):
    if (choice.get("decision") != "TRY_WAN" or not isinstance(choice.get("reason"), str)
            or not choice["reason"].strip() or not isinstance(choice.get("physical_action"), str)
            or not choice["physical_action"].strip()
            or choice.get("failed_attempt") not in {r["attempt"] for r in evidence}):
        return None
    return scene | {"modality_route": GENERATIVE, "route_reason": choice["reason"],
                    "design": scene["design"] + " Show " + choice["physical_action"].strip(),
                    "renderer_fallback": {"failed_attempt": choice["failed_attempt"], "reason": choice["reason"]},
                    "diagram_labels": [], "continuity_from_scene_id": None}
