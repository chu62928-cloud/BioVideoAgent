"""Generate diagram specifications and recover rejected candidates."""
import re
from copy import deepcopy

from ..models.gateway import decode_diagram_response
from ..planning.guidance import GENERATIVE
from ..planning.style import scene_context
from ..rendering.plugins.flow_chain import FLOW_PROMPT, LayoutConflict, compile_flow
from ..rendering.diagram_compiler import compile_diagram_ir_to_manim
from ..rendering.diagram_ir import (
    IR_PROMPT,
    SharedDiagramRegistry,
    diagram_presentation,
)
from ..rendering.diagram_renderer import (
    normalized_code_sha256,
    preflight_diagram_contract,
    unwrap_code_fence,
    validate_manim,
)
from ..rendering.overlay_composer import symbol_legend
from ..review.scene_relations import (
    align_contour_timing,
    check_compiled_states,
    compiled_relations,
    prior_leader_paths,
)
from ..rendering.shared_paths import GUIDANCE as SHARED_PATH_GUIDANCE
from ..rendering.shared_paths import compile_paths
from ..state import digest
from .artifacts import advance_working, load, save
from .cut_state import closing_state, inherit_opening, observed_positions
from .repair_policy import IdenticalDiagram


def recover_provider_code(lesson, scene, facts, scene_dir, working):
    if working.get("video") or scene["modality_route"] == GENERATIVE:
        return None
    folder = scene_dir / "transport_recovery"
    existing = load(folder / "evaluation.json")
    if existing:
        if advance_working(working, existing, "decode_and_duration"):
            lesson.state.commit(scene["scene_id"], existing)
            return existing
        return None
    sid = scene["scene_id"]
    for row in reversed(lesson.models.ledger.rows):
        if row.get("scene_id") != sid or row.get("purpose") not in {"diagram_code", "diagram_repair"}:
            continue
        raw = load(lesson.models.root / "deepseek_raw" / f"{row['call_id']}.response.json", {})
        try:
            reply = raw["choices"][0]["message"]["content"]
            code = decode_diagram_response(reply)["code"]
            validate_manim(unwrap_code_fence(code), scene.get("diagram_labels", ()), facts)
        except (KeyError, IndexError, ValueError, TypeError, SyntaxError):
            continue
        folder.mkdir(exist_ok=True)
        (folder / "lesson.py").write_text(code, encoding="utf-8")
        lesson.state.event("diagram_code", "RECOVERED_PROVIDER_TRANSPORT",
                         {"provider_call_id": row["call_id"], "code_sha256": digest(code)}, sid)
        candidate = lesson.evaluate(scene, facts, folder)
        if advance_working(working, candidate, "decode_and_duration"):
            lesson.state.commit(sid, candidate)
            return candidate
        return None
    return None


def recover_valid_diagram(lesson, scene, facts, scene_dir, working):
    if working.get("video") or scene["modality_route"] == GENERATIVE:
        return None
    for name in ("repair_1", "initial"):
        source = scene_dir / name / "lesson.py"
        if not source.exists():
            continue
        try:
            validate_manim(source.read_text(encoding="utf-8"), scene.get("diagram_labels", ()), facts)
        except (SyntaxError, ValueError):
            continue
        folder = scene_dir / "code_revalidation"
        sid = scene["scene_id"]
        lesson.state.event("code_revalidation", "RESUMED", {"source_sha256": digest(source)}, sid)
        candidate = lesson.evaluate(scene, facts, folder, {"attempt": lesson.relative(source.parent)},
                                  "revalidate_code")
        if advance_working(working, candidate, "decode_and_duration"):
            lesson.state.commit(sid, candidate)
            return candidate
        break
    return None


def prior_repair_errors(lesson, folder):
    errors = []
    for path in sorted(folder.parent.glob("*/evaluation.json"),
                       key=lambda path: (path.stat().st_mtime_ns, path.parent.name)):
        if path.parent == folder:
            continue
        candidate = load(path, {})
        decision = load(path.with_name("decision.json"), {})
        rolled_back = decision.get("status") == "ROLLED_BACK"
        if not rolled_back and candidate.get("defect_category") != "CODE":
            continue
        record = {"attempt": path.parent.name, "message": candidate.get("actionable_fix") or
                  candidate.get("review_error") or "", "defect_category": candidate.get("defect_category")}
        for level in ("l0", "l1", "final_review"):
            if candidate.get(level):
                report = candidate[level]
                record[level] = {key: report[key] for key in (
                    "passed", "category", "checks", "verdict", "actionable_fix", "visual_finding", "time_range"
                ) if key in report}
        issues = (candidate.get("l0", {}).get("in_canvas") or {}).get("issues", [])
        if issues:
            record["l0"]["in_canvas"] = {"issues": issues}
        if candidate.get("checks"):
            record["checks"] = candidate["checks"]
        if rolled_back:
            record["status"] = "ROLLED_BACK"
        for name in ("render.log", "probe.log"):
            log = path.with_name(name)
            if not log.is_file():
                continue
            clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", log.read_text(errors="replace"))
            lines = [line.strip(" │") for line in clean.splitlines()]
            hits = [line for line in lines if re.match(r"^\w*(?:Error|Exception):", line)]
            if hits:
                record["exception"] = hits[-1][:500]
                source = [match[1].strip(" │") for line in lines
                          if (match := re.match(r"^[>❱]\s*\d+\s+│(.*)$", line))]
                if source:
                    record["source_line"] = source[0][:300]
                break
        errors.append(record)
    return errors


def improves_diagram_l0(lesson, before, after):
    if after.get("diagram_pipeline") != "ir_compiler" or not after.get("video"):
        return False
    if after.get("relation_comparison"):
        if any(row["status"] == "REGRESSION" for row in after["relation_comparison"]):
            return False
        if after.get("repair_validation") == "IMPROVED":
            return all(after["checks"].get(key) is True for key, value in before["checks"].items() if value is True)
    previous, current = before.get("l0") or {}, after.get("l0") or {}
    if not previous or not current or previous.get("passed"):
        return False
    if any(current["checks"].get(key) is not True for key, passed in previous["checks"].items()
           if passed is True):
        return False
    return len((current.get("in_canvas") or {}).get("issues", [])) < len(
        (previous.get("in_canvas") or {}).get("issues", []))


def prior_cut_state(lesson, scene):
    board = load(lesson.root / "storyboard.json", {})
    order = [s["scene_id"] for s in board.get("scenes", [])]
    if scene["scene_id"] not in order or order[0] == scene["scene_id"]:
        return {}
    sid = order[order.index(scene["scene_id"])-1]
    candidate = lesson.state.data["scenes"].get(sid, {})
    if not candidate.get("passed") or not candidate.get("raw") or not lesson.valid_artifact(candidate, "video", "video_sha256"):
        return {}
    raw_dir = (lesson.root / candidate["raw"]).parent
    visual = load(raw_dir / "visual.json", {})
    if visual.get("raw") != candidate["raw"] or not lesson.valid_artifact(visual, "raw", "raw_sha256"):
        return {}
    settings = load(raw_dir / "canvas_audit_settings.json", {})
    declaration = settings.get("declaration") or {}
    end = closing_state(declaration)
    if end.get("archetype") in {"split_membrane", "nested_compartments"}:
        samples = load(raw_dir / "render_canvas_l0.json", {}).get("visual_samples", [])
        if samples:
            ellipses = [row["id"] for row in declaration["compartments"] if row.get("shape") == "ellipse"]
            end["positions"] = observed_positions(samples[-1], end["populations"], ellipses)
    return {"scene_id": sid, "video_sha256": candidate["video_sha256"],
            "raw_sha256": visual["raw_sha256"], "declaration_sha256": digest(declaration),
            "diagram_end": end}


def generate_diagram_ir(lesson, scene, facts, folder, before):
    sid = scene["scene_id"]
    registry_path = lesson.diagram_registry_path
    metadata = folder / "diagram_pipeline.json"
    if before and before.get("attempt") and before.get("defect_category") == "MORPHOLOGY":
        prior = lesson.root / before["attempt"]
        graph = load(prior / "diagram_ir.json", {})
        if graph and graph.get("archetype") == "flow_chain":
            registry = load(prior/"object_registry.json", {})
            defects = {f.get("entity_id") for f in (before.get("l1") or {}).get("findings", [])
                       if isinstance(f,dict) and f.get("blocking") is True}
            replacements = {obj["id"]:obj["asset"][7:-4] for obj in registry.get("objects", [])
                            if obj.get("asset") and obj["id"] in defects}
            if replacements:
                return compile_flow(graph,scene,folder,lesson,replacements)
    if load(metadata, {}).get("pipeline") == "fallback_freeform":
        return None
    presentation, problem = diagram_presentation(scene)
    if problem:
        raise ValueError(problem)
    prior_spec = load(lesson.root / before["attempt"] / "shared_paths.json") if before and before.get("attempt") else None
    if prior_spec and scene.get("observable_contract", {}).get("visible_relations") and lesson.models.ledger.remaining("deepseek"):
        response = lesson.ask("shared_path_revision",
            "Repair the specified defect in an existing polygonal animation. Return JSON {edits:{path_id:path}}. "
            "Return full opening and closing point lists for only the paths that must change. Preserve shared "
            "endpoints and array lengths between poses. A curved segment may add interior points in both poses. "
            "The same edge drives its attached regions. Use the original coordinate system (y increases up).",
            {"scene":scene,"paths":prior_spec,"feedback":before.get("actionable_fix")})
        edits = response.get("edits")
        if isinstance(edits, dict) and edits and edits.keys() <= prior_spec["paths"].keys():
            revised = prior_spec | {"paths": prior_spec["paths"] | edits}
            try:
                code = compile_paths(revised, scene)
                save(folder / "shared_paths.json", revised)
                save(metadata, {"pipeline": "shared_paths", "attempt": lesson.relative(folder)})
                return code
            except (KeyError, ValueError, TypeError, AttributeError) as error:
                lesson.state.event("shared_path_revision", "INVALID", {"reason":str(error)[:600]}, sid)
    if before and before.get("checks", {}).get("visible_relations") is False and not scene.get("diagram_labels"):
        context = scene_context(scene, facts) | {"repair": before.get("actionable_fix")}
        for _ in range(2):
            if not lesson.models.ledger.remaining("deepseek"):
                break
            spec = lesson.ask("shared_path_repair", SHARED_PATH_GUIDANCE, context)
            if spec.get("unsupported") is True:
                break
            try:
                code = compile_paths(spec, scene)
                save(folder / "shared_paths.json", spec)
                save(metadata, {"pipeline": "shared_paths", "attempt": lesson.relative(folder)})
                return code
            except (KeyError, ValueError, TypeError, AttributeError) as error:
                context = context | {"previous_spec": spec, "compiler_error": str(error)[:600]}
                lesson.state.event("shared_path_repair", "INVALID", {"reason": str(error)[:600]}, sid)
    if presentation.get("renderer") == "freeform" and presentation.get("simultaneous_panels") == 1 and not scene.get("observable_contract", {}).get("visible_relations"):
        flow = lesson.ask("diagram_topology", FLOW_PROMPT + " Return {archetype:'unsupported'} if this is not a flow diagram.", scene_context(scene, facts))
        if flow.get("archetype") == "flow_chain":
            return compile_flow(flow,scene,folder,lesson)
    if presentation.get("renderer") == "freeform" or scene.get("observable_contract", {}).get("visible_relations"):
        info = {"pipeline": "fallback_freeform", "attempt": lesson.relative(folder),
                "presentation": presentation, "reasons": ["Frozen presentation requires freeform"]}
        save(metadata, info)
        lesson.state.event("diagram_ir", "PRESENTATION_ROUTED", info, sid)
        return None
    # An explicit capability decision belongs to this scene contract.
    # Geometry and label repairs can continue directly on its rendered source.
    contract_key = digest(scene_context(scene, facts))
    if before and before.get("attempt") and before.get("raw"):
        prior_route = load(lesson.root / before["attempt"] / "diagram_pipeline.json", {})
        if prior_route.get("unsupported_contract") == contract_key:
            info = prior_route | {"attempt": lesson.relative(folder), "inherited_from": before["attempt"]}
            save(metadata, info)
            lesson.state.event("diagram_ir", "REUSED_CAPABILITY_DECISION", info, sid)
            return None
    registry = SharedDiagramRegistry(load(registry_path, {}))
    last = None
    if before and before.get("attempt"):
        last = load(lesson.root / before["attempt"] / "diagram_ir.json")
    if last is None:
        candidates = sorted(folder.parent.glob("*/diagram_ir.json"), key=lambda path: path.stat().st_mtime_ns)
        last = load(candidates[-1]) if candidates else None
    predecessor = lesson.prior_cut_state(scene)
    history = lesson.prior_repair_errors(folder) if before else []
    inputs = scene_context(scene, facts) | {
        "attempt": lesson.relative(folder), "expected_duration": scene["duration"],
        "relation_findings": [row for row in (before or {}).get("relation_observations", [])
                              if row["status"] == "FAIL"],
        "last_valid_ir": last, "repair_feedback": before.get("actionable_fix") if before else None,
        "prior_repair_errors": history, "prior_repair_errors_sha256": digest(history),
        "registered_diagrams": registry.entries, "previous_render": predecessor,
    }
    if history:
        save(folder / "prior_repair_errors.json", history)
    failed_paths = prior_leader_paths(before or {})
    baseline_folder = lesson.root / before["attempt"] if before and before.get("attempt") else None
    baseline_layout = load(baseline_folder / "compiled_layout.json") if baseline_folder else None

    def compile_candidate(ir, *, avoid=(), proposal=None):
        trial = SharedDiagramRegistry(registry.entries)
        if ir.get("archetype") == "split_membrane":
            states = scene.get("observable_contract", {}).get("entity_states", {})
            events = list(ir["events"])
            for channel in ir.get("channels", []):
                identifier = channel["id"].casefold()
                keys = [key for key in states if identifier.endswith("_" + key.casefold())]
                state_key = channel["id"] if channel["id"] in states else keys[0] if len(keys) == 1 else None
                changes = states.get(state_key, {}).get("events", [])
                transitions = [i for i, event in enumerate(events)
                               if event["type"] == "gate_change" and event["channel_id"] == channel["id"]]
                if len(changes) != len(transitions):
                    continue
                for index, change in zip(transitions, changes):
                    event = events[index]
                    aperture = {"inactivated": "closed"}.get(change["to_state"], change["to_state"])
                    if event["to_gate"] != aperture:
                        continue
                    end = change["at_frac"]
                    width = event["end_frac"] - event["start_frac"]
                    start = max(0., end-width)
                    events[index] = event | {"start_frac": start, "end_frac": end}
                    if aperture == "closed":
                        for j, transfer in enumerate(events):
                            if (transfer.get("through_channel") == channel["id"] and
                                    transfer["start_frac"] < start < transfer["end_frac"] <= event["end_frac"]):
                                events[j] = transfer | {"end_frac": start}
            ir = ir | {"events": events}
        outgoing = predecessor.get("diagram_end") or {}
        original_ir = ir
        contract = scene.get("observable_contract", {})
        ir = inherit_opening(ir, outgoing, contract)
        transition = contract.get("transition") or {}
        positions = {}
        if original_ir is not ir and transition.get("kind") in {None, "condition_change"}:
            positions = {k: v for k, v in outgoing.get("positions", {}).items()
                         if k not in transition.get("changed_population_ids", [])}
        check_compiled_states(scene, ir)
        relation_scene = scene
        if proposal and ir["archetype"] == "split_membrane":
            declared = proposal.get("compartments", [])
            actual = ir["compartments"]
            aliases = {a["id"]: b["id"] for a, b in zip(declared, actual)
                       if isinstance(a, dict) and a.get("id") and a.get("label") == b["label"]}
            # Repairs can use canonical side IDs after the initial declaration used
            # planning IDs. Recover only unambiguous bindings with the same side label.
            by_label = {row["label"]: row["id"] for row in actual}
            history_ids = {}
            for path in folder.parent.glob("*/diagram_ir_candidate_*.json"):
                prior = load(path, {})
                if not isinstance(prior, dict) or prior.get("archetype") != "split_membrane":
                    continue
                for row in prior.get("compartments", []):
                    if isinstance(row, dict) and row.get("label") in by_label and isinstance(row.get("id"), str):
                        history_ids.setdefault(row["id"], set()).add(by_label[row["label"]])
            for original, sides in history_ids.items():
                if len(sides) == 1 and original not in aliases:
                    aliases[original] = next(iter(sides))
            contract = scene["observable_contract"]
            rows = [row | {"entities": [aliases.get(key, key) for key in row["entities"]]}
                    for row in contract.get("relations", [])]
            relation_scene = scene | {"observable_contract": contract | {"relations": rows}}
        relations = compiled_relations(relation_scene, ir)
        # Measure the inherited opening contact until its first authored change.
        if ir is not original_ir and ir["archetype"] == "nested_compartments":
            for parent, child in zip(ir["compartments"], ir["compartments"][1:]):
                pair = [child["id"], parent["id"]]
                if child.get("initial_state") != "flush_to_parent" or any(
                        row["kind"] == "contact" and row["entities"] == pair for row in relations):
                    continue
                moves = [event["start_frac"] for event in ir["events"]
                         if event["type"] == "compartment_transform" and event["target_id"] in pair]
                stop = min(moves, default=1.)
                if stop > 0:
                    relations.append({"id": "opening_contact_" + child["id"], "kind": "contact",
                                      "entities": pair, "start_frac": 0., "end_frac": stop,
                                      "side": "all", "mode": "edge"})
        if baseline_layout and last and before.get("checks", {}).get("motion") is False:
            # Callout timing can change the source hash without changing subject motion.
            baseline_motion = {key: value for key, value in last.items() if key != "callouts"}
            proposed_motion = {key: value for key, value in ir.items() if key != "callouts"}
            if baseline_motion == proposed_motion and not positions:
                raise IdenticalDiagram("Only callouts changed after measured subject motion failed")
        code = compile_diagram_ir_to_manim(ir, trial, scene["duration"],
                                           style_guide=scene.get("entity_style_guide", []),
                                           relations=relations, avoid_leaders=avoid, use_symbol_legend=True,
                                           **({"opening_positions": positions} if positions else {}))
        code.resolved_relations = relations
        layout = {"source_sha256": normalized_code_sha256(code),
                  "declaration_sha256": digest(ir), "leaders": code.leader_bindings,
                  "symbol_legend": symbol_legend(code.declaration["particle_populations"])}
        equivalent = baseline_layout and baseline_layout["source_sha256"] == layout["source_sha256"]
        if before and any(load(path, {}).get("source_sha256") == layout["source_sha256"]
                          for path in folder.parent.glob("*/compiled_layout.json")
                          if path.parent != folder and (path.parent / "evaluation.json").exists()
                          and load(path.parent / "evaluation.json", {}).get("video")
                          and not load(path.parent / "evaluation.json", {}).get("review_error")):
            raise IdenticalDiagram("Previously evaluated animation and geometry")
        if equivalent:
            raise IdenticalDiagram("Same compiled animation and geometry")
        save(folder / "compiled_layout.json", layout)
        save(folder / "diagram_ir.json", ir)
        save(registry_path, trial.entries)
        info = {"pipeline": "ir_compiler", "archetype": ir["archetype"], "ir": lesson.relative(folder / "diagram_ir.json"),
                "targeted_leaders": list(avoid), "compiled_layout": lesson.relative(folder / "compiled_layout.json")}
        save(metadata, info)
        lesson.state.event("diagram_ir", "COMPILED", info, sid)
        return code

    width_rule = scene.get("observable_contract", {}).get("relative_width")
    review = (before or {}).get("l1") or {}
    if (width_rule and baseline_folder and review.get("verdict") == "REVISE"
            and before.get("defect_category") in {"MORPHOLOGY", "MOTION"}):
        baseline = load(baseline_folder / "diagram_ir.json", {})
        layers = baseline.get("compartments", [])
        for parent, child in zip(layers, layers[1:]):
            if (baseline.get("archetype") != "nested_compartments" or child["shape"] != "ellipse"
                    or child["label"].casefold() != width_rule["subject"].casefold()
                    or parent["label"].casefold() not in width_rule["reference"].casefold()):
                continue
            changes = [e for e in baseline["events"] if e["type"] == "compartment_transform"
                       and e["target_id"] == child["id"]]
            if len(changes) != 1:
                continue
            start, end = child["initial_state"], changes[0]["to_state"]
            if start == end or not {start,end} <= {"expanded","normal","shrunk"}:
                continue
            patch = lesson.ask("nested_width_patch", "Return JSON {applicable:bool,opening_ratio:number,"
                "closing_ratio:number}. Use only if the reviewer requests a size correction for this subject "
                "relative to its parent. Use the suggested illustrative width proportions; for other defects "
                "return applicable:false.", {"feedback":before["actionable_fix"], "measurement":width_rule})
            a,b = patch.get("opening_ratio"),patch.get("closing_ratio")
            if (patch.get("applicable") is True and all(type(v) in (int,float) and 0<v<1 for v in (a,b))
                    and (a>b if width_rule["direction"]=="decrease" else b>a)):
                revised = deepcopy(baseline)
                target = next(row for row in revised["compartments"] if row["id"] == child["id"])
                target["parent_width_ratios"] = target.get("parent_width_ratios", {}) | {start:a,end:b}
                try:
                    return compile_candidate(revised)
                except (ValueError, IdenticalDiagram) as error:
                    inputs["size_patch_error"] = str(error)
            break

    if before and before.get("cut_feedback") and last and predecessor.get("diagram_end"):
        try:
            return compile_candidate(last)
        except ValueError as error:
            inputs["opening_repair_diagnostic"] = str(error)
    if baseline_layout and before:
        for issue in ((before.get("l0") or {}).get("in_canvas") or {}).get("issues", []):
            for key in issue.get("object_ids", []):
                binding = baseline_layout["leaders"].get(key, {})
                if binding.get("path") and binding.get("target"):
                    failed_paths[binding["target"]] = binding["path"]
    if last and baseline_folder and before and before.get("video"):
        for evaluated in sorted(folder.parent.glob("*/evaluation.json"), reverse=True):
            candidate = load(evaluated, {})
            if candidate.get("review_status") not in {"SERVICE_UNAVAILABLE", "NOT_COMPLETED"}:
                continue
            pending = load(evaluated.parent / "diagram_ir.json")
            if not pending or not candidate.get("l0", {}).get("passed"):
                continue
            try:
                return compile_candidate(pending)
            except ValueError:
                continue
        # A passing picture may still have dropped an earlier verified annotation.
        for evaluated in sorted(folder.parent.glob("*/evaluation.json"), reverse=True):
            candidate = load(evaluated, {})
            if not candidate.get("passed") or candidate.get("repair_validation") != "REGRESSION":
                continue
            prior = load(evaluated.parent / "diagram_ir.json")
            if not prior or prior.get("archetype") != last.get("archetype"):
                continue
            combined = prior | {"callouts": deepcopy(last.get("callouts", []))}
            try:
                ir = preflight_diagram_contract(align_contour_timing(scene, combined), scene, complete_labels=True, facts=facts)
                return compile_candidate(ir)
            except ValueError as error:
                lesson.state.event("diagram_ir", "RESTORED_LABELS_REJECTED", {"reason": str(error)}, sid)
                break
    if before and before.get("video") and before.get("defect_category") in {"MOTION", "MORPHOLOGY"}:
        for prior_path in sorted(folder.parent.glob("*/diagram_ir.json"),
                                 key=lambda path: path.stat().st_mtime, reverse=True):
            reviewed = load(prior_path.with_name("evaluation.json"), {})
            if not reviewed.get("l1") or not reviewed.get("l0", {}).get("passed"):
                continue
            prior = load(prior_path)
            aligned_prior = align_contour_timing(scene, prior)
            # In continuous shots use an explicit prior ending pose for the same
            # structure when the repair baseline instead restarts it shrunken.
            if scene.get("observable_contract", {}).get("time_jump") is not True:
                previous_scene = next((item for item in load(lesson.root / "storyboard.json", {}).get("scenes", [])
                                       if abs(item["end"] - scene["start"]) < .001), None)
                prior_record = lesson.state.data["scenes"].get((previous_scene or {}).get("scene_id"), {})
                if prior_record.get("passed") and prior_record.get("attempt"):
                    previous_ir = load(lesson.root / prior_record["attempt"] / "diagram_ir.json", {})
                    poses = {row["id"]: row.get("initial_state") for row in previous_ir.get("compartments", [])}
                    poses.update({e["target_id"]: e["to_state"] for e in previous_ir.get("events", [])
                                  if e["type"] == "compartment_transform"})
                    opening = []
                    for row in aligned_prior.get("compartments", []):
                        if row.get("initial_state") == "shrunk" and poses.get(row["id"]) in {"expanded", "normal"}:
                            row = row | {"initial_state": "normal"}
                        opening.append(row)
                    aligned_prior = aligned_prior | {"compartments": opening}
            if aligned_prior != prior:
                try:
                    return compile_candidate(aligned_prior)
                except ValueError:
                    continue
    aligned = align_contour_timing(scene, last) if last is not None else None
    if last is not None and aligned != last:
        try:
            ir = preflight_diagram_contract(aligned, scene, complete_labels=True, facts=facts)
            if failed_paths:
                try:
                    return compile_candidate(ir, avoid=failed_paths)
                except ValueError as layout_error:
                    lesson.state.event("diagram_ir", "COMBINED_REPAIR_REJECTED", {"reason": str(layout_error)}, sid)
            return compile_candidate(ir)
        except ValueError as error:
            lesson.state.event("diagram_ir", "CONTOUR_TIMING_REJECTED", {"reason": str(error)}, sid)
    if failed_paths and last is not None:
        try:
            ir = preflight_diagram_contract(last, scene, complete_labels=True, facts=facts)
            return compile_candidate(ir, avoid=failed_paths)
        except ValueError as error:
            lesson.state.event("diagram_ir", "TARGETED_LAYOUT_REJECTED",
                             {"attempt": lesson.relative(folder), "objects": list(failed_paths),
                              "reason": str(error)}, sid)
    failures = []
    identical = 0
    valid = False
    previous_candidate, local_fields = None, []
    for attempt in (1, 2):
        proposal_path = folder / f"diagram_ir_candidate_{attempt}.json"
        proposal = load(proposal_path)
        if proposal is None:
            if before and folder.name.startswith("additional_repair_") and attempt == 1:
                eligible = sorted(folder.parent.glob("*/evaluation.json"), key=lambda path: path.stat().st_mtime,
                                  reverse=True)
                for evaluated in eligible:
                    candidate = load(evaluated, {})
                    candidate_ir = load(evaluated.parent / "diagram_ir.json")
                    if (candidate_ir and candidate.get("l0", {}).get("passed") and candidate.get("l1")
                            and candidate.get("actionable_fix") and candidate.get("video")):
                        inputs = inputs | {"last_valid_ir": candidate_ir,
                                           "repair_feedback": candidate["actionable_fix"],
                                           "repair_feedback_source": candidate["attempt"]}
                        break
            proposal = lesson.ask("bio_diagram_ir_repair" if before or attempt > 1 else "bio_diagram_ir",
                                FLOW_PROMPT + IR_PROMPT, inputs | {"generation": attempt, "validation_errors": failures,
                                                     "previous_candidate": previous_candidate,
                                                     "allowed_repair_fields": local_fields})
            save(proposal_path, proposal)
        try:
            if local_fields and isinstance(previous_candidate, dict) and isinstance(proposal, dict):
                kept = {k: v for k, v in previous_candidate.items() if k not in local_fields}
                if kept != {k: v for k, v in proposal.items() if k not in local_fields}:
                    lesson.state.event("diagram_ir", "LOCAL_REPAIR_SCOPED",
                                     {"attempt": lesson.relative(folder), "fields": local_fields,
                                      "candidate_sha256": digest(proposal)}, sid)
                proposal = deepcopy(kept) | {key: proposal[key] for key in local_fields if key in proposal}
            if isinstance(proposal, dict) and proposal.get("archetype") == "flow_chain":
                save(metadata, {"pipeline": "flow_chain", "attempt": lesson.relative(folder)})
                return compile_flow(proposal, scene, folder, lesson)
            ir = preflight_diagram_contract(proposal, scene, complete_labels=True, facts=facts)
        except LayoutConflict as error:
            save(folder / "layout_conflict.json", error.details)
            raise
        except ValueError as error:
            if load(metadata, {}).get("pipeline") == "flow_chain":
                raise
            reason = str(error)
            previous_candidate = proposal
            local_fields = ["callouts"] if (reason.startswith(("callout target", "callouts:",
                "Callout appear_frac", "Label a moving population"))
                or reason.startswith("IR contract preflight: missing structure callouts")) else []
            failures.append(reason)
            lesson.state.event("diagram_ir", "REJECTED", {"attempt": lesson.relative(folder), "reason": str(error)}, sid)
            continue
        if ir["archetype"] == "unsupported":
            failures.append("Model declared unsupported")
            break
        valid = True
        try:
            return compile_candidate(ir, avoid=failed_paths, proposal=proposal)
        except ValueError as error:
            if isinstance(error, IdenticalDiagram):
                identical += 1
                lesson.state.event("diagram_ir", "NO_VISUAL_CHANGE", {"attempt": lesson.relative(folder),
                                 "stage": "before_render", "reason": str(error)}, sid)
            previous_candidate = proposal
            reason = str(error)
            local_fields = ["callouts"] if "callout" in reason.casefold() else []
            failures.append(reason)
            lesson.state.event("diagram_ir", "LAYOUT_REJECTED",
                             {"attempt": lesson.relative(folder), "reason": reason}, sid)
    if identical and before and before.get("video"):
        required = scene.get("observable_contract", {}).get("relations", [])
        if any(row.get("kind") in {"contact", "separation"} for row in required):
            raise IdenticalDiagram("Compiled contours required; no candidate changes the animation")
        reason = "Compiled repairs repeated the rendered baseline; try a distinct Manim source edit"
        save(metadata, {"pipeline": "fallback_freeform", "attempt": lesson.relative(folder), "reasons": [reason]})
        lesson.state.event("diagram_ir", "FALLBACK", {"reason": reason}, sid)
        return None
    repair_without_video = (folder.name in {"repair_1", "diagram_followup"}
                            and (before or {}).get("video_sha256") is None
                            and len(failures) == 2)
    if valid and failures[-1] != "Model declared unsupported" and not repair_without_video:
        raise ValueError("Diagram IR could not be compiled: " + " | ".join(failures))
    info = {"pipeline": "fallback_freeform", "attempt": lesson.relative(folder), "reasons": failures}
    if failures and failures[-1] == "Model declared unsupported":
        info["unsupported_contract"] = contract_key
    save(metadata, info)
    lesson.state.event("diagram_ir", "FALLBACK", info, sid)
    return None
