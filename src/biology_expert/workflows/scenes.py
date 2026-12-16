"""Persistent state transitions and publication gates."""
import json
from pathlib import Path

from jsonschema import ValidationError,validate

from ..state import digest
from .artifacts import load,save
from ..harness.archetypes import ArchetypeRegistry
from ..harness.ledger import Ledger
from ..agents.producer import SceneProducerAgent,TERMINAL
from ..harness.tools import SceneTools


class LessonHarnessRunner:
    def __init__(self,root,services,models,*,registry=None,compiler_version,max_steps=12,max_cut_repairs=2):
        self.ledger = Ledger(root)
        self.registry = registry or ArchetypeRegistry()
        self.max_cut_repairs = max_cut_repairs
        self.services = services
        self.compiler_version = compiler_version
        self.tools = SceneTools(self)
        self.producer = SceneProducerAgent(models,max_steps)

    def inspect(self,sid,*,full=False):
        state = self._execution_state(sid)
        state["previous_scene_closing_state"]=self.previous_closing_state(sid)
        state["cut_feedback"]=self.ledger.cut_feedback(sid)
        if full:
            return state
        contract = state["contract"]
        keys = ("scene_id","title","design","duration","archetype","observable_contract","states",
                "captions","diagram_labels","entity_style_guide")
        view = {k: contract[k] for k in keys if k in contract}
        if contract.get("duration") and "states" in view:
            view["states"] = [s | {f"{key}_frac":round(s[key]/contract["duration"],4)
                                   for key in ("start","end") if key in s} for s in view["states"]]
        state["contract"] = view
        state.pop("object_registry",None)
        state["candidate"] = {k:v for k,v in state["candidate"].items()
                              if k in ("candidate_id","candidate_fingerprint","l0_passed","l1_verdict")}
        fields = ("verdict","defect_category","actionable_fix","findings","passed","issues")
        state["last_rejected_reports"] = {k:{f:r[f] for f in fields if f in r}
                                          for k,r in state["last_rejected_reports"].items()}
        return state

    def previous_closing_state(self,sid):
        scenes=load(self.ledger.root/"storyboard.json",{}).get("scenes",[])
        for previous,current in zip(scenes,scenes[1:]):
            if current["scene_id"]!=sid:
                continue
            prev=previous["scene_id"]
            candidate=self.ledger.candidate(prev)
            if not candidate:
                return None
            row=self.ledger.scene(prev)
            if (row["status"]!="APPROVED" or candidate["candidate_id"]!=row["approved_candidate_id"]
                or row["storyboard_scene_sha256"]!=digest(previous) or not self.intact(candidate)):
                return None
            draft=json.loads(row["draft"])
            spec=draft["spec"]
            visible={k:spec[k] for k in ("nodes","edges","reference_structure","moving_structure",
                     "auxiliary_structures","regions","barrier","label_events") if k in spec}
            if "node_events" in spec:
                visible["role_labels"]={n["id"]:n["role_label"] for n in spec["nodes"] if n.get("role_label")}
            if "transitions" in spec:
                visible["closing_value"]=(spec["transitions"][-1]["to_value"] if spec["transitions"] else spec["initial_value"])
            if "species" in spec:
                visible["final_counts"]={v["id"]:v["final_counts"] for v in spec["species"]}
            return dict(scene_id=prev,approved_video=candidate["video_path"],video_sha256=candidate["video_sha256"],archetype=draft["archetype"],approved_spec=spec,visible=visible)
        return None

    def _execution_state(self,sid):
        row = self.ledger.scene(sid)
        candidate = self.ledger.candidate(sid)
        folder = Path(candidate["attempt_dir"]) if candidate else None
        last = self.ledger.db.execute("""SELECT l0_report_json,l1_report_json FROM candidates
            WHERE scene_id=? AND storyboard_scene_sha256=? AND (l0_passed=0 OR l1_verdict='REVISE')
            ORDER BY rowid DESC LIMIT 1""",(sid,row["storyboard_scene_sha256"])).fetchone()
        return {"current_build_fingerprint":self.fingerprint(sid),"last_rejected_reports":{k:json.loads(last[k]) for k in last.keys() if last[k]} if last else {},
                **row,**{k:json.loads(row[k]) for k in ("contract","draft","sprites")},
                "candidate":candidate,"object_registry":load(folder/"object_registry.json",{}) if folder else {},
                "rejected":self.ledger.rejected(sid),"budget":self.producer.models.ledger.remaining("deepseek")}

    @staticmethod
    def intact(candidate):
        path = Path(candidate["video_path"])
        return path.is_file() and digest(path)==candidate["video_sha256"]

    def fingerprint(self,sid):
        row = self.ledger.scene(sid)
        draft=json.loads(row["draft"])
        assets=json.loads(row["sprites"])
        binding=[row["storyboard_scene_sha256"],draft,
                 sorted((k,v["sha256"],v["anchor_box"]) if "anchor_box" in v else (k,v["sha256"])
                        for k,v in assets.items()),self.compiler_version]
        if draft.get("spec",{}).get("continuity_from_previous"):
            previous=self.previous_closing_state(sid) or {}
            binding.append(previous.get("video_sha256"))
        return digest(binding)

    def state_key(self,sid):
        row = self.ledger.scene(sid)
        return digest([self.fingerprint(sid),row["status"],row["active_candidate_id"]])

    def stop(self,sid,reason,status="STOPPED_BUDGET"):
        self.ledger.db.execute("UPDATE scenes SET status=?,reason=?,updated_at=unixepoch() WHERE scene_id=?",
                               (status,reason,sid))
        self.ledger.db.commit()

    def invoke(self,sid,name,args):
        with self.ledger.lock:
            try:
                validate(args,self.tools.schemas[name]["parameters"])
                if args.get("scene_id",sid)!=sid:
                    raise ValueError("Tool scoped to current scene")
            except (KeyError,TypeError,ValidationError,ValueError) as error:
                return {"ok":False,"error":str(error)}
            key = digest([sid,name,args,self.state_key(sid)])
            db = self.ledger.db
            prior = db.execute("SELECT * FROM tool_invocations WHERE idempotency_key=?",(key,)).fetchone()
            if prior:
                if prior["status"]=="PLANNED":
                    return {"ok":False,"error":"IN_FLIGHT_RECONCILIATION_REQUIRED"}
                if prior["result_json"]:
                    result = json.loads(prior["result_json"])
                    if name != "inspect_scene_state" and result.get("verdict")!="SERVICE_INTERRUPTED":
                        return result
            with db:
                db.execute("INSERT OR REPLACE INTO tool_invocations VALUES(?,'PLANNED',NULL,unixepoch())",(key,))
            try:
                with db:
                    result = self.tools.execute(sid,name,args)
                    db.execute("UPDATE tool_invocations SET status='COMPLETED',result_json=? WHERE idempotency_key=?",
                               (json.dumps(result),key))
            except (KeyError,ValueError) as error:
                result = {"ok":False,"error":str(error)}
                with db:
                    db.execute("UPDATE tool_invocations SET status='FAILED',result_json=? WHERE idempotency_key=?",
                               (json.dumps(result),key))
            self.ledger.snapshot({"tool":name,"scene_id":sid,"key":key,"status":self.ledger.scene(sid)["status"]})
            return result

    def ingest_review_result(self,scene_id,video_sha256,review_stage,verdict,payload):
        ledger = self.ledger
        if review_stage!="l1" or verdict not in {"PASS","REVISE","SERVICE_INTERRUPTED"}:
            raise ValueError("Invalid review stage or verdict")
        with ledger.lock,ledger.db:
            c = ledger.candidate(scene_id)
            if c.get("video_sha256")!=video_sha256 or not ledger.scene(scene_id)["active_candidate_id"]:
                return {"ok":False,"error":"STALE_CANDIDATE_IGNORED"}
            if not c["l0_passed"] or not self.intact(c):
                raise ValueError("Review requires current L0-passed bytes")
            prior = ledger.db.execute("SELECT * FROM reviews WHERE scene_id=? AND storyboard_scene_sha256=? AND video_sha256=? AND review_stage=?",
                                      (scene_id,c["storyboard_scene_sha256"],video_sha256,review_stage)).fetchone()
            if prior and prior["verdict"] not in {verdict,"SERVICE_INTERRUPTED"}:
                raise ValueError("Conflicting final verdict")
            if prior and prior["verdict"]==verdict and c["l1_verdict"]==verdict:
                return {"ok":True,"verdict":verdict,"report":json.loads(prior["payload_json"])}
            body = json.dumps(payload)
            ledger.db.execute("INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?,?,unixepoch())",
                              (scene_id,c["storyboard_scene_sha256"],video_sha256,review_stage,verdict,body))
            ledger.db.execute("UPDATE candidates SET l1_verdict=?,l1_report_json=? WHERE candidate_id=?",
                              (verdict,body,c["candidate_id"]))
            status = {"PASS":"APPROVED","REVISE":"REVISE","SERVICE_INTERRUPTED":"PENDING_L1_REVIEW"}[verdict]
            approved = c["candidate_id"] if verdict=="PASS" else None
            if approved:
                ledger.db.execute("UPDATE cut_repairs SET resolved=1 WHERE scene_id=? AND resolved=0",(scene_id,))
            ledger.db.execute("""UPDATE scenes SET status=?,approved_candidate_id=?,
                best_candidate_id=coalesce(?,best_candidate_id),updated_at=unixepoch() WHERE scene_id=?""",
                (status,approved,approved,scene_id))
        ledger.snapshot({"review":verdict,"scene_id":scene_id,"video_sha256":video_sha256})
        return {"ok":True,"verdict":verdict,"report":payload}

    def replace_scene(self,scene):
        path = self.ledger.root/"storyboard.json"
        board = load(path)
        board["scenes"] = [scene if s["scene_id"]==scene["scene_id"] else s for s in board["scenes"]]
        self.services.validate_board(board)
        save(path,board)
        self.ledger.sync(scene)

    def run(self):
        with self.ledger.lock:
            board = self.services.prepare(self.registry.capability_manifest())
            scenes = board["scenes"]
            if not scenes or len({s["scene_id"] for s in scenes})!=len(scenes):
                raise ValueError("Expected nonempty unique scene sequence")
            ids=[s["scene_id"] for s in scenes]
            while True:
                approved = []
                for scene in self.services.prepare(self.registry.capability_manifest())["scenes"]:
                    self.ledger.sync(scene)
                    sid = scene["scene_id"]
                    status = self.ledger.scene(sid)["status"]
                    if status in {"PENDING_L1_REVIEW","RENDERED_L0_PASS"}:
                        self.invoke(sid,"request_l1_review",{"scene_id":sid})
                    if self.ledger.scene(sid)["status"] not in TERMINAL:
                        self.producer.run(self,sid)
                    candidate = self.ledger.candidate(sid)
                    if self.ledger.scene(sid)["status"]=="APPROVED" and self.intact(candidate):
                        approved.append(candidate)
                if len(approved)!=len(scenes):
                    result = {"release_status":"RESUMABLE","release_approved":False}
                    pending={sid:self.ledger.cut_feedback(sid) for sid in ids if self.ledger.cut_feedback(sid)}
                    if pending:
                        result["cut_feedback"]=pending
                    break
                result=self.publish(approved)
                cuts=result.get("continuity",{})
                if result["release_status"]!="CUT_REVIEW_REQUIRED":
                    break
                feedback=next(iter(cuts.get("defects",[])),cuts)
                sid=feedback.get("target_scene_id")
                if sid not in ids or not self.ledger.reopen_cut(sid,feedback,self.max_cut_repairs):
                    break
            save(self.ledger.root/"result.json",result)
            return result

    def publish(self,approved):
        binding = digest([(c["scene_id"],c["storyboard_scene_sha256"],c["video_sha256"]) for c in approved])
        previous = load(self.ledger.root/"result.json",{})
        if previous.get("release_binding")==binding and previous.get("release_approved") and self.intact(previous):
            return previous
        cuts = self.services.continuity(approved)
        if cuts.get("passed") is not True:
            return {"release_status":"CUT_REVIEW_REQUIRED","release_approved":False,"continuity":cuts}
        video = Path(self.services.stitch(approved))
        self.services.verify_decode(video)
        return {"release_status":"VIDEO_APPROVED","release_approved":True,"release_binding":binding,
                "video_path":str(video),"video_sha256":digest(video),"continuity":cuts}
