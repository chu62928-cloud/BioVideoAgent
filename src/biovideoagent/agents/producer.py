"""The model selects tools. State and resource limits bound each wake-up."""
import json
from collections import deque

from ..models.gateway import BudgetExhausted
from ..harness.context import HANDOFF_RULES, SCHEMA_ANCHOR_RULE, TIME_ANCHOR_RULE, previous_scene_handoff, producer_scene_view, scene_timing_context

TERMINAL = {"APPROVED","PENDING_L1_REVIEW","CAPABILITY_GAP","STOPPED_BUDGET"}


class SceneProducerAgent:
    def __init__(self, models, max_steps=12):
        self.models = models
        self.max_steps = max_steps

    def run(self, runner, sid):
        observations = deque(maxlen=4)
        stalled = 0
        previous_stalled_call = None
        production_steps = 0
        correction_steps = 0
        while True:
            status = runner.ledger.scene(sid)["status"]
            if status in TERMINAL:
                return
            try:
                reconciliation = runner.tools.reconcile_if_needed(sid)
            except BudgetExhausted as error:
                runner.stop(sid,str(error))
                return
            if reconciliation:
                decision = reconciliation["decision"]
                if decision in {"CAPABILITY_GAP","STOP_AFTER_RECONCILIATION"}:
                    return
                if decision == "RECONCILE_WORDING":
                    production_steps = min(production_steps, max(0,self.max_steps-3))
                    stalled = 0
                    previous_stalled_call = None
                    observations.clear()
                observations.append({"tool":"reconcile_scene_contract","result":reconciliation})
            if production_steps >= self.max_steps and status != "RENDERED_L0_PASS":
                break
            before = runner.state_key(sid)
            state = runner.inspect(sid)
            manifest = runner.registry.capability_manifest()
            plugin = manifest.get(state["contract"].get("archetype"), {})
            compiled = runner.registry.compiled_plugins()
            context = {"ir_prompt":plugin.get("ir_prompt"),"example_specs":plugin.get("example_specs",{}),
                       "scene":producer_scene_view(state, compiled),"tools":runner.tools.available(state),
                       "visual_conventions":plugin.get("visual_conventions"),"observations":list(observations)}
            context.update(scene_timing_context(json.loads(runner.ledger.scene(sid)["contract"])))
            registered = runner.registry.plugins.get(state["contract"].get("archetype"))
            intent = state["contract"].get("observable_contract", {}).get("render_intent")
            if intent and plugin.get("planning_intent"):
                context["render_intent"] = intent
                context["render_constraints"] = plugin["planning_intent"]["rules"]
            anchor = registered.draft_schema() if registered else None
            if anchor is not None:
                context["spec_schema"] = anchor
            handoff = previous_scene_handoff(state, compiled)
            context.update(handoff)
            try:
                if state["status"]=="RENDERED_L0_PASS":
                    if not runner.can_review(sid):
                        return
                    choice={"tool":"request_l1_review","arguments":{"scene_id":sid}}
                else:
                    choice = self.models.ask("scene_producer",
                        (SCHEMA_ANCHOR_RULE if anchor is not None else "") + TIME_ANCHOR_RULE +
                        "If the selected primitive exposes a boolean opposite_direction, set it to true "
                        "when the storyboard or evidence explicitly requires opposite or antiparallel extension, "
                        "and to false otherwise. " +
                        "Make the labeled entity distinguishable at its anchored label onset. "
                        "Reach a required complete terminal pose early enough to show a brief hold before the cut, "
                        "within the declared states and label timings. " +
                        (HANDOFF_RULES if handoff else "") + "Keep mechanism_mode identical in adjacent hinge_valve_aperture shots. Preserve previous_scene_closing_state unless the contract declares a reset or new view: carry visible roles at start_frac 0, completed edges as visible, and shared auxiliary structures with timed activation. Prioritize cut_feedback; update the spec or escalate the contract or transition to the director, then render and review the revised candidate. Use the precomputed scene.contract.states start_frac/end_frac boundaries for transitions, edges, phases, node_events and label_events. Correct all numbered errors together in the next update_scene_spec; check hierarchy, coupled modes and conserved counts against example_specs. Successful renders are submitted for review automatically. When scene.draft is empty, first call update_scene_spec with the complete spec matching ir_prompt. Render only after saving, when the fingerprint is new or unrendered. update_scene_spec only saves a draft. render_and_check_l0 builds the video from that draft using the current compiler. Do not resubmit an already saved draft. Read all findings. Choose one available tool. Return JSON {tool,arguments}. "
                        "Compare current_build_fingerprint with the active candidate. A changed build can render the existing valid spec with updated compiler capabilities. Only edit semantics if needed. Combine orthogonal edits before rendering. Escalate incompatible contracts or report missing capabilities.",
                        context,sid)
                # Let the locked executor report precise state errors and journal rejected repeats.
                if state["status"] != "RENDERED_L0_PASS" and choice.get("tool") == "request_l1_review":
                    result = {"ok": False, "error": "Review is automatic after a successful render."}
                else:
                    result = runner.invoke(sid, choice.get("tool"), choice.get("arguments"))
                if (choice.get("tool") == "update_scene_spec" and result.get("draft_already_saved")
                        and result.get("next_tool") == "render_and_check_l0"):
                    observations.append({"tool":"update_scene_spec","result":result})
                    choice = {"tool":"render_and_check_l0","arguments":{"scene_id":sid}}
                    result = runner.invoke(sid,choice["tool"],choice["arguments"])
            except BudgetExhausted as error:
                runner.stop(sid,str(error))
                return
            name = choice.get("tool")
            if name=="update_scene_spec" and result.get("ok") is False and correction_steps<4:
                correction_steps += 1
            else:
                production_steps += 1
            if name == "update_scene_spec" and result.get("ok"):
                summary = result
            elif name == "inspect_scene_state" and "error" not in result:
                summary = {"inspected":True}
            elif len(json.dumps(result)) > 1500:
                keys = ("ok","error","format_repair","verdict","candidate_id","actionable_fix","findings","issues","passed")
                summary = {k:v for source in (result,result.get("report",{})) for k,v in source.items() if k in keys}
            else:
                summary = result
            observations.append({"tool":name,"result":summary})
            stalled = stalled+1 if runner.state_key(sid)==before else 0
            call = (choice.get("tool"),choice.get("arguments"))
            if stalled and (call == previous_stalled_call or stalled >= 4):
                runner.stop(sid,f"{stalled} steps without state progress")
                return
            previous_stalled_call = call if stalled else None
        if runner.ledger.scene(sid)["status"] not in TERMINAL:
            runner.stop(sid,"producer step budget exhausted")
