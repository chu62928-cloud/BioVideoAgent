"""Handlers for registered scene operations."""
import json
from pathlib import Path

from ..planning.style import locked_layer_palette
from ..rendering.plugins.flow_chain import LayoutConflict
from ..state import digest
from .context import previous_scene_handoff, producer_scene_view, state_time_anchors
from .draft_validation import _check_label_timing, validate_draft
from .tool_registry import ENVELOPE_KEYS, TOOL_SCHEMAS, scene_tool_blocks

DRAFT_TO_RENDER = (
    "Draft validated and saved (unrendered). Call render_and_check_l0 next to render and evaluate this draft; "
    "do not call update_scene_spec again before rendering."
)
DUPLICATE_UNRENDERED_DRAFT = (
    "This exact draft is already saved on disk and has NOT been rendered yet. "
    "Your next tool call MUST be render_and_check_l0."
)

REJECTED_CUT_VIDEO = {
    "ok":False,
    "error":"NO_OP_IDENTICAL_TO_CUT_REJECTED_VIDEO",
    "hint":"Change parameters that visibly correct the cut and render again. The previous draft changes produced identical video bytes.",
}


class SceneTools:
    schemas = TOOL_SCHEMAS

    def __init__(self,runner):
        self.runner = runner
        self.ledger = runner.ledger

    @property
    def requires_node(self):
        return getattr(self.runner.services, "sprite_requires_node", False)

    def available(self, state):
        blocked = scene_tool_blocks(state["draft"], state["candidate"], requires_node=self.requires_node)
        if state["current_build_fingerprint"] in state["rejected"]:
            blocked["render_and_check_l0"] = "NO_OP_IDENTICAL_TO_REJECTED_CANDIDATE"
        # The loop requests review automatically. A decided verdict is read-only on replay.
        return {name: spec for name, spec in self.schemas.items()
                if name not in blocked and name != "request_l1_review"}

    def execute(self,sid,name,args):
        if name not in self.schemas:
            raise ValueError(f"Unknown scene tool: {name}")
        return getattr(self,name)(sid,**{k:v for k,v in args.items() if k!="scene_id"})

    def inspect_scene_state(self,sid):
        state = self.runner.inspect(sid)
        compiled = self.runner.registry.compiled_plugins()
        return producer_scene_view(state, compiled) | previous_scene_handoff(state, compiled) | {"approved_archetype":state["contract"].get("archetype"), "has_saved_draft":bool(state["draft"])}

    def manage_sprite(self,sid,entity_id,mode,reject_reason=""):
        state = self.runner.inspect(sid,full=True)
        nodes = state.get("draft",{}).get("spec",{}).get("nodes",[])
        token = entity_id.strip().casefold()
        matches = [n for n in nodes if n["id"].strip().casefold()==token]
        if not matches:
            matches = [n for n in nodes if n["entity_name"].strip().casefold()==token]
        if nodes and len(matches)!=1:
            raise ValueError(f"Unknown or ambiguous draft entity {entity_id!r}; valid entities are {[n['id'] for n in nodes]}")
        if matches:
            entity_id = matches[0]["id"]
        asset = self.runner.services.sprite(state,entity_id,mode,reject_reason)
        path = Path(asset["path"])
        sha = digest(path)
        old = state["sprites"].get(entity_id,{})
        if mode=="regenerate_t2i" and sha==old.get("sha256"):
            return {"ok":False,"error":"UNCHANGED_SPRITE"}
        sprites = state["sprites"] | {entity_id:asset | {"sha256":sha}}
        self._draft_change(sid,"sprites",sprites)
        return {"ok":True,"sprite_sha256":sha}

    def _draft_change(self,sid,column,value):
        assert column in {"draft","sprites"}
        encoded = json.dumps(value,sort_keys=True)
        if json.loads(self.ledger.scene(sid)[column]) == value:
            return False
        self.ledger.db.execute(f"""UPDATE scenes SET {column}=?,status='NEEDS_PRODUCE',
            active_candidate_id=NULL,approved_candidate_id=NULL,updated_at=unixepoch() WHERE scene_id=?""",(encoded,sid))
        return True

    def update_scene_spec(self,sid,archetype,spec):
        plugin = self.runner.registry.plugins[archetype]
        state = self.runner.inspect(sid)
        contract = state["contract"]
        previous = state.get("previous_scene_closing_state") or {}
        if archetype == "hinge_valve_aperture" and previous.get("archetype") == archetype:
            expected_mode = previous["approved_spec"]["mechanism_mode"]
            if spec.get("mechanism_mode") != expected_mode:
                raise ValueError(f"Adjacent mechanism shots must preserve mechanism_mode={expected_mode}")
        declared = contract.get("archetype")
        if declared and declared != archetype:
            raise ValueError("Use the archetype approved in the storyboard")
        if declared:
            if spec.get("archetype", archetype) != archetype:
                raise ValueError("Conflicting archetypes in tool arguments and spec")
            spec = spec | {"archetype": archetype}
        stripped = sorted((spec.keys() & ENVELOPE_KEYS) - plugin.allowed_fields) if plugin.allowed_fields is not None else []
        full_contract = json.loads(self.ledger.scene(sid)["contract"])
        palette = full_contract.get("locked_layer_palette")
        if palette is None:
            guide = full_contract.get("entity_style_guide", [])
            palette = locked_layer_palette(full_contract, guide)
        adjusted, normalized = {}, {}
        valid = validate_draft(plugin, {k:v for k,v in spec.items() if k not in stripped},
                               locked_palette=palette, auto_adjusted_colors=adjusted,
                               auto_normalized_windows=normalized,
                               scene=full_contract if archetype in self.runner.registry.compiled_plugins() else None)
        draft = {"archetype":archetype,"spec":valid}
        changed = self._draft_change(sid,"draft",draft)
        fp = self.runner.fingerprint(sid)
        rejected = self.ledger.is_rejected_fingerprint(sid,fp)
        rendered = self.ledger.db.execute(
            "SELECT 1 FROM candidates WHERE scene_id=? AND candidate_fingerprint=? LIMIT 1", (sid,fp)).fetchone()
        render_hint = {}
        if not rejected and not rendered:
            render_hint = {"next_tool":"render_and_check_l0","draft_already_saved":not changed,
                           "message":DRAFT_TO_RENDER if changed else DUPLICATE_UNRENDERED_DRAFT}
        state_windows = [{k: state[k] for k in ("state_id","start_frac","end_frac")}
                         for state in state_time_anchors(full_contract)]
        event_windows = []
        for group in ("transitions","edges","phases","node_events","label_events","flow_cue"):
            rows = draft["spec"].get(group) or []
            if isinstance(rows,dict):
                rows = [rows]
            for index,row in enumerate(rows):
                event_windows.append({"event":f"{group}[{index}]"} | {
                    k:row[k] for k in ("id","from","to","node_id","target_id","start_frac","end_frac") if k in row})
        return {"ok":True,"candidate_fingerprint":fp,"previously_rejected":rejected,
                "state_windows":state_windows,"event_windows":event_windows,"stripped_envelope_keys":stripped} | {
                    key: value for key, value in (("auto_adjusted_colors", adjusted),
                                                  ("auto_normalized_windows", normalized)) if value
                } | render_hint

    def render_and_check_l0(self,sid):
        fp = self.runner.fingerprint(sid)
        if self.ledger.is_rejected_fingerprint(sid,fp):
            return {"ok":False,"error":"NO_OP_IDENTICAL_TO_REJECTED_CANDIDATE"}
        rejected_hashes = self.ledger.rejected_cut_video_sha256(sid)
        current = self.ledger.candidate(sid)
        if current.get("candidate_fingerprint")==fp and self.runner.intact(current):
            if current["video_sha256"] in rejected_hashes:
                return REJECTED_CUT_VIDEO.copy()
            return {"ok":bool(current["l0_passed"]),"candidate_id":current["candidate_id"],
                    "ready_for_l1":bool(current["l0_passed"]) and current["l1_verdict"] not in ("PASS","REVISE"),
                    "report":json.loads(current["l0_report_json"])}
        state = self.runner.inspect(sid,full=True)
        draft = state["draft"]
        plugin = self.runner.registry.plugins[draft["archetype"]]
        if draft["archetype"] in self.runner.registry.compiled_plugins():
            errors = _check_label_timing(draft["spec"], state["contract"])
            if errors:
                return {"ok":False,"error":"\n".join(errors)}
        folder = self.ledger.root/"harness_candidates"/digest([sid,fp])
        folder.mkdir(parents=True,exist_ok=True)
        try:
            code = plugin.compile(draft["spec"],state["contract"],folder,self.runner.services.context(state))
        except LayoutConflict as error:
            return {"ok":False,"error":f"LAYOUT_CONFLICT: {error.details}. Shorten the overflowing label text via update_scene_spec and retry."}
        video,report = self.runner.services.render(code,state,folder,plugin)
        video = Path(video)
        video_sha256 = digest(video)
        if video_sha256 in rejected_hashes:
            return REJECTED_CUT_VIDEO.copy()
        cid = self.ledger.bind(sid,fp,video,report,video_sha256=video_sha256)
        return {"ok":bool(report.get("passed")),"candidate_id":cid,"ready_for_l1":bool(report.get("passed")),"report":report}

    def request_l1_review(self,sid):
        candidate = self.ledger.candidate(sid)
        if not candidate.get("l0_passed") or not self.runner.intact(candidate):
            return {"ok":False,"error":"L0_OR_ARTIFACT_REQUIRED"}
        if candidate["video_sha256"] in self.ledger.rejected_cut_video_sha256(sid):
            return REJECTED_CUT_VIDEO.copy()
        if candidate.get("l1_verdict") in {"PASS","REVISE"}:
            return {"ok":True,"verdict":candidate["l1_verdict"]}
        prior=self.ledger.db.execute("""SELECT verdict,payload_json FROM reviews
            WHERE scene_id=? AND storyboard_scene_sha256=? AND video_sha256=?
            AND review_stage='l1' AND verdict IN ('PASS','REVISE')""",
            (sid,candidate["storyboard_scene_sha256"],candidate["video_sha256"])).fetchone()
        if prior:
            return self.runner.ingest_review_result(sid,candidate["video_sha256"],"l1",
                                                  prior["verdict"],json.loads(prior["payload_json"]))
        try:
            report = self.runner.services.review(self.runner.inspect(sid,full=True),candidate)
        except (ConnectionError,TimeoutError) as error:
            report = {"verdict":"SERVICE_INTERRUPTED","reason":str(error)}
        return self.runner.ingest_review_result(sid,candidate["video_sha256"],"l1",report["verdict"],report)

    def reconcile_if_needed(self, sid):
        reconcile = getattr(self.runner.services, "reconcile_scene_contract", None)
        if reconcile is None:
            return None
        row = self.ledger.scene(sid)
        scene = json.loads(row["contract"])
        archetype = scene.get("archetype")
        if archetype not in self.runner.registry.compiled_plugins():
            return None
        contract_sha = row["storyboard_scene_sha256"]
        past = self.ledger.reconciliation(sid)
        if past is not None:
            result = json.loads(past["result_json"] or "{}")
            if result.get("reconciled_sha256")==contract_sha and row["status"]=="REVISE":
                candidate = self.ledger.candidate(sid)
                if candidate.get("l1_verdict")=="REVISE":
                    self.runner.stop(sid, "Reconciled contract candidate was rejected at L1")
                    return {"decision":"STOP_AFTER_RECONCILIATION"}
            return None
        findings = self.ledger.recent_l1_blockers(sid, contract_sha)
        if len(findings)!=2 or not all(findings):
            return None
        with self.ledger.lock,self.ledger.db:
            reserved = self.ledger.db.execute(
                "INSERT OR IGNORE INTO contract_reconciliations VALUES(?,?,NULL)", (sid,contract_sha)).rowcount
        if not reserved:
            return None

        limits = self.runner.registry.plugins[archetype].visual_limits
        try:
            result = reconcile(scene, limits, findings)
            if result["decision"]=="RECONCILE_WORDING":
                updated = result.pop("scene")
                self.runner.replace_scene(updated)
                result["reconciled_sha256"] = self.ledger.scene(sid)["storyboard_scene_sha256"]
            elif result["decision"]=="CAPABILITY_GAP":
                self.runner.stop(sid, json.dumps(result), "CAPABILITY_GAP")
        except ValueError as error:
            result = {"decision":"KEEP_CONTRACT","reason":str(error)}
        with self.ledger.db:
            self.ledger.db.execute("UPDATE contract_reconciliations SET result_json=? WHERE scene_id=?",
                                   (json.dumps(result),sid))
        self.ledger.snapshot({"tool_name":"reconcile_scene_contract","scene_id":sid,"observation":result})
        return result

    def escalate_to_director(self,sid,reason,conflicting_requirements):
        scene = self.runner.services.revise(self.runner.inspect(sid,full=True),reason,conflicting_requirements,
                                            self.runner.registry.capability_manifest())
        if scene.get("scene_id")!=sid:
            raise ValueError("Director changed scene identity")
        self.runner.replace_scene(scene)
        return {"ok":True,"contract":scene}

    def declare_gap_and_stop(self,sid,missing_capability,evidence):
        self.runner.stop(sid,json.dumps({"missing_capability":missing_capability,"evidence":evidence}),"CAPABILITY_GAP")
        return {"ok":True}
