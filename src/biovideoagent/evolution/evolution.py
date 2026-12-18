"""Offline authoring, verification and lifecycle governance for raster primitives."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import tempfile

from filelock import FileLock

from ..harness.archetypes import ArchetypeRegistry
from ..review.blind_fidelity import REPORT_NAME, bound_pass, read_report
from .conformance import conformance_passed
from .behavior_checks import DELAYED_PROBE, PROBE_NAMES, valid_local_window
from .evolution_gate import DEFAULT_BANNED_TOPIC_TOKENS, HOST_PRELUDE_CODE, HOST_PRELUDE_SYMBOLS, words
from .behavior_profiles import SEPARATION_SELECTORS
from .primitive_module import assemble_primitive_module, normalize_manifest, read_primitive_metadata
from .evolved_runtime import DEFAULT_PRIMITIVES, SandboxError, sandbox_call
from .sdk_exemplar import (CONTROLLED_EXEMPLAR_LOGIC, CONTROLLED_EXEMPLAR_MANIFEST,
                           EXEMPLAR_LOGIC_CODE, EXEMPLAR_MANIFEST,
                           SEPARATION_EXEMPLAR_LOGIC, SEPARATION_EXEMPLAR_MANIFEST)
from .sdk_reference import sdk_signatures
from ..harness.visual_limits import CHANNEL_SIDES, legacy_visual_limits

DEFAULT_MANIFEST = {"version":1,"max_core_plugins":8,"primitives":[]}
GAP_MODES = {"CAPABILITY_GAP","LAYOUT_CONFLICT","L1_UNEXPRESSIBLE"}
STAGE_REPAIR_LIMIT = 4
TOTAL_REPAIR_LIMIT = 2 * STAGE_REPAIR_LIMIT


@dataclass(frozen=True)
class GapTicket:
    trigger_topic: str
    failure_mode: str
    existing_plugin_attempted: str | None
    missing_topology: str
    required_invariants: tuple[str,...]
    banned_topic_tokens: tuple[str,...]
    required_capabilities: tuple[str,...] = ()


def _public_ticket(ticket):
    data = asdict(ticket)
    del data["banned_topic_tokens"]
    return data


def _read(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _manifest(directory):
    return _read(directory/"registry_manifest.json",DEFAULT_MANIFEST | {"primitives":[]})


def _atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        stream.write(content)
    Path(stream.name).replace(path)


def _save_manifest(directory, data):
    _atomic(directory/"registry_manifest.json",(json.dumps(data,ensure_ascii=False,indent=2)+"\n").encode())


def _run_artifacts(root):
    board = _read(root/"storyboard.json",{})
    task = _read(root/"task.json",{})
    errors, scenes = [], []
    database = root/"harness_state.sqlite"
    if database.is_file():
        with sqlite3.connect(database.resolve().as_uri()+"?mode=ro",uri=True) as db:
            db.row_factory = sqlite3.Row
            scenes = [dict(r) for r in db.execute("SELECT scene_id,status,reason FROM scenes")]
            errors = [row["error"] for (raw,) in db.execute("SELECT result_json FROM tool_invocations")
                      if (row:=json.loads(raw or "{}")).get("error")]
    return {"task":task,"storyboard":board,"scenes":scenes,"tool_errors":errors,
            "result":_read(root/"result.json",{})}


def extract_gap_ticket(path, *, topic=None):
    path = Path(path)
    data = _run_artifacts(path) if path.is_dir() else _read(path,{})
    if isinstance(data.get("topics"),dict):
        topics = data["topics"]
        if topic is None and len(topics) != 1:
            raise ValueError("Select one diagnostic entry with --topic")
        data = topics[topic or next(iter(topics))]
    board = data.get("storyboard") or {}
    shots = board.get("scenes",[])
    statuses = data.get("scenes",[])
    errors = data.get("tool_errors",[])
    release = data.get("result") or data
    if any(row.get("status")=="CAPABILITY_GAP" for row in statuses) or release.get("release_status")=="CAPABILITY_GAP":
        mode = "CAPABILITY_GAP"
    elif any("LAYOUT_CONFLICT" in row for row in errors):
        mode = "LAYOUT_CONFLICT"
    elif data.get("failure_mode") in GAP_MODES:
        mode = data["failure_mode"]
    elif any(c.get("l1_verdict") == "REVISE" for shot in statuses for c in shot.get("candidates",[])):
        mode = "L1_UNEXPRESSIBLE"
    else:
        raise ValueError("Diagnostics contain no supported failure evidence")
    invariants = tuple(dict.fromkeys(str(s.get("observable_contract",{}).get(k,"")) for s in shots
                                    for k in ("initial_state","visible_action","end_state")
                                    if s.get("observable_contract",{}).get(k)))
    trigger = data.get("task",{}).get("request") or data.get("trigger_topic") or topic or path.stem
    observed = [s.get("archetype") for s in shots] or [s.get("archetype",s.get("mode")) for s in statuses]
    text = " ".join([str(trigger),*invariants])
    # Preserve identifiers grounded in the diagnostic, and prohibit common molecular nouns across topics.
    symbols = {x.lower() for x in re.findall(r"\b[A-Z][A-Z0-9]{1,9}\b",text)}
    bans = tuple(sorted(DEFAULT_BANNED_TOPIC_TOKENS | symbols | set(data.get("banned_topic_tokens",[]))))
    failure = release.get("failure") or {}
    missing = data.get("missing_topology") or "\n".join(invariants) or failure.get("reason") or "\n".join(
        str(s.get("reason") or "") for s in statuses) or "\n".join(errors)
    needed = data.get("required_capabilities", [])
    if not isinstance(needed, list) or any(not isinstance(v, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", v) for v in needed):
        raise ValueError("required_capabilities must be a list of abstract identifiers")
    if not invariants:
        invariants = tuple(str(line) for line in data.get("required_invariants", []))
    return GapTicket(str(trigger),mode,next((x for x in observed if isinstance(x,str)),None),
                     str(missing)[:5000],invariants,bans,tuple(sorted(set(needed))))


def check_redundancy(ticket, registry, ask, *, max_core_plugins=8, replacing=None):
    core = registry.core_plugin_names()
    available = {name: row["summary"] for name,row in registry.capability_manifest().items()
                 if name in core and name != replacing}
    decision = ask("primitive_match",
                   "Assess topology only. Return JSON {decision:CREATE_NEW|EXTEND_EXISTING,closest,reason}. "
                   "Existing primitives must express all required visible relationships to qualify. "
                   "A chain of rigid labeled nodes does not itself depict changing pairwise alignment or local separation.",
                   {"ticket":_public_ticket(ticket),"installed":available})
    if (not isinstance(decision,dict) or decision.get("decision") not in ("CREATE_NEW","EXTEND_EXISTING")
            or decision.get("closest") not in available):
        raise ValueError("Primitive matching requires a valid decision and installed closest primitive")
    return decision | {"merge_review":len(available) >= max_core_plugins}


def build_sdk_reference() -> str:
    return "\n".join(f"{name}{signature}" for name, signature in sdk_signatures().items())


def _author_instruction(require_behavior=False, *, separation=False):
    manifest = CONTROLLED_EXEMPLAR_MANIFEST if require_behavior else EXEMPLAR_MANIFEST
    logic = CONTROLLED_EXEMPLAR_LOGIC if require_behavior else EXEMPLAR_LOGIC_CODE
    behavior = """
The manifest must declare capabilities and behavior_probes as in the live example. These probes are
part of the actual compiler schema. Preserve the names and host-owned meanings of opening_mode
and channels, including both opening modes with either one or two channels. Opening, the local
interval, growth, and channel count must be independently controllable. A hold shot starts in the
specified completed state. audit must check current input parameters, including disabled outputs.
Use exact optional normalized independent opening_window and growth_window keys, default [0,1].
Each window has strictly increasing endpoints. Before or at its start hold the initial endpoint exactly,
after or at its end hold the final endpoint exactly, and interpolate inside the window.
Provide delayed_onset_spec with opening=[0,1], growth=[0,1], one or two output channels, and two
delayed windows that start after .35 and end by .95. Audit the measured frames near the actual
window boundaries, including the initial hold and stable final pose.
Validate color conflicts with both colors.<field> names and offending hex values. Check RGB maximum
channel difference >= 60 between primary and connector colors so the host can distinguish them.
Use a common distinctive calibration palette on all probes. Keep reference tracks in the same positions at t=.95 when only channels change in the same opening mode.
In a different opening mode preserve visible reference area but show an actual change in geometry.
Settle before t=.95 so compression and pose interpolation do not shift the stable reference.
In local mode, each enabled output grows from the left edge of local_window toward its right edge
along the exposed inner side of its own reference. Keep all product pixels off the closed left and right
flanks and do not loop around the outside. In full mode allow growth over the entire separated track.
Check 13 measures both local channel variants at .25, .50, .75 and .95. It permits up to 15 output pixels
on each flank and requires at least 100 pixels inside the opening. At .95, single-channel local output
must occupy strictly fewer pixels than single-channel full output. Supply a valid local_window in both
the single local and dual full probes, because the host also trials the dual probe in local mode.
Give each reference and product track a continuous, visible
stroke thick enough to survive compression (at least 5 pixels). Use identical reference visual style
in all variants and let each enabled product trace be attached to its reference while outputs on
different tracks stay separate in every post-onset sample.
With one output channel, paint the entire output only on its assigned reference side. It must not cross
the reference midline or form an enclosing box. Declare connector_color separately from all primary colors.
Render visible connectors between paired references at the beginning of a full separation. Remove them
after separation. Keep connectors in both flanks outside a local opening through the end of the clip.
Use the exact top-level field opening_mode in every spec and in logic: full in the separate-only, dual
and hold probes, local in the single-channel probe. Do not rename it.
For all raster drawings, compute geometry first. Paint secondary connectors, rungs and dashes
in a background pass, then paint every continuous primary reference and product stroke on top.
Do not paint secondary lines over finished primary strokes, even when adding a label guide.
reference_colors and disjoint_color_counts measure continuous primary groups only. Never declare
any connector, rung, dash, or decoration color in either field. Every primary color must have a
declared group count. If both primary tracks share a color, count both as two groups for that color.
The host renders additional independent
edits to channels and opening_mode. Plan a full positive example with measurable endpoints. The
controlled example is a calibration fixture. Your candidate must cover the actual ticket's required
invariants, not just reproduce these fixtures. Avoid colors close to the canvas or label colors.
""" if require_behavior else ""
    if separation:
        manifest, logic = SEPARATION_EXEMPLAR_MANIFEST, SEPARATION_EXEMPLAR_LOGIC
        behavior = """
Use the detached-path behavior profile. Declare all five capabilities shown in the live example, and
the five named behavior probes. Keep one shared reference hue, one shared output hue, one hue for
the independent short marks, and one connector hue. Declare max_attachment_colors=1, exactly two
managed labels and supports_extra_sprites=true, restricted to one short docking mark on each track.
All four colors must differ by at least 60 in a maximum RGB channel. Keep the main strokes on top.
Use the same colors and geometry parameters across probes. All probes are actual compiler inputs.
In the first probe, paired tracks have visible connectors at .05. By .95 the tracks must be fully
separate at every x. Produce two continuous independent track components with a vertical gap of at
least 80 pixels. In the dual completion probe, preserve that gap and clear the middle 40 percent
between track centroids of all these colors, with at most 15 residual pixels. Each output is a separate
component beside its own track and the output groups must be at least 60 pixels apart.
The marks-off probe must show no marks at all five sampled times, while the outputs complete.
The marks-only probe starts detached and has zero early mark pixels, two short components after
the delay, and no output. Their components must remain near their own track and have a length
below a quarter of their track length and between 60 and 1800 pixels each.
Provide separation, attachment and growth plus independent normalized windows. Keep the three
full sequence windows ordered and separated, finishing each by .90. A repeat shot can carry the prior
endpoint as its initial value. Opposite direction, if provided, needs a true test probe. The host
measures origins and growth centroids on opposing halves. Prefer the proven example's coordinate
ranges and distinct visible figures. The audit must check the parameters of the actual probe using
pixel evidence and correctly reject frozen, reversed and erased footage.
"""
    return f"""Output one JSON object with manifest and logic_code.
Write ZERO import statements in logic_code. The host inserts this prelude verbatim:
```python
{HOST_PRELUDE_CODE}```
Pre-bound symbols: {", ".join(sorted(HOST_PRELUDE_SYMBOLS))}.
Start logic_code with validate_payload(payload). Write that function, compile_ir, draw_frame, and audit.
Keep topology, prose, labels and code domain-neutral. Use descriptive generic visual terms.

Live callable signatures (qualified class methods require an instance):
```text
{build_sdk_reference()}
```
Use standard Python expressions and ValidationCollector.add to validate custom values.
The collector's check_fields accepts space-separated strings or iterables of field names.
validate_payload checks only business fields and returns a list or set of labelable entity IDs.
The host removes archetype and label_events before calling it. ALLOWED_FIELDS lists only business
fields. Do not include either host field in validate_payload or call labels/window on label events.
The host wrapper validate(ir, *, labels_required=False) validates and returns the compiled payload
including verified label_events when supplied. The input example needs a label for every returned ID.
Each label event has only target_id, text and start_frac. It stays visible until the end of the shot.

In compile_ir, call validate(ir, labels_required=bool(scene.get("diagram_labels"))), construct geometry
objects, and call allocate_label_slots with one anchor per label event, reusing its target_id and text.
An anchor has id, text, target=(x,y) in pixels, side=left/right/top/bottom and optional color.
Merge the layout keyed by ID into the geometry objects. The allocator supplies slot and leader.
Never compute label slot coordinates in the plugin. Reserve x=324..956 and y=184..536 on the
1280x720 canvas for your mechanism. Filter leader objects out of drawing and audit loops.
Call compile_scene with the validated payload, scene, folder, ctx, and geometry.

manifest contains name, summary, visual_conventions, prompt, example_spec and visual_limits.
visual_limits contains integer max_reference_colors, max_output_colors and max_managed_labels, boolean
supports_extra_sprites, supports_direction_arrows and supports_independent_object_translation, and
grammar_constraints as a list of short generic strings. Optionally declare realized_geometry_semantics
as short statements of the actual rendered geometry and unsupported_kinematics as snake_case names
of movements or geometry the compiler cannot realize. Only declare controls the actual compiler accepts.
Do not promise separate colors when tracks or traces share a palette slot, additional shapes or arrows
when the renderer lacks them, or managed labels for objects the validation does not return. Use an abstract snake_case
name of 3–48 characters that is absent from reserved_names, including archived names. Describe every business field in prompt and include all top-level business
fields and label_events in the example. Use the same label target IDs in the example and geometry.
Use scene["duration"] for seconds and normalized fractions for drawing. Make a simple but
representative example with start and end poses that can be distinguished using pixel measurements.
Use data fields for the geometry and timing that can vary across lessons.

Return audit evidence with native Python bool and event records. Samples reads BGR decoded pixels.
Measure presence, direction and the relevant poses. The host tests the true clip, freezes frame 0,
reverses the clip, and erases the stage. The real clip must pass, all three altered clips must fail.

The following CI-tested example demonstrates the output structure and the entire lifecycle.
Replace its geometry and schema with the mechanism needed by the ticket.
Example manifest:
```json
{json.dumps(manifest, ensure_ascii=False, indent=2)}
```
Example logic_code (send as a string with no wrapping fences):
```python
{logic}```
{behavior}
"""


class PrimitiveArchitect:
    def __init__(self, ask, *, require_behavior=False, require_visual_limits=False):
        self.ask = ask
        self.require_behavior = require_behavior
        self.require_visual_limits = require_visual_limits or require_behavior

    def synthesize(self, ticket, match, previous, errors):
        separation = bool(SEPARATION_SELECTORS & set(ticket.required_capabilities))
        return self.ask("primitive_synthesis",_author_instruction(self.require_behavior, separation=separation),
                        {"ticket":_public_ticket(ticket),"match":match,"reserved_names":match.get("reserved_names", []),
                         "previous":previous,"feedback":errors})


def evolve_primitive(path, architect, *, directory=DEFAULT_PRIMITIVES, topic=None,
                     log=lambda *_: None, feedback=None, replaces=None, verification_dir=None):
    directory = Path(directory)
    ticket = extract_gap_ticket(path,topic=topic)
    saved = _manifest(directory)
    registered_names = {entry["name"] for entry in saved["primitives"]}
    if replaces and not any(entry["name"] == replaces and entry["status"] == "staging"
                            for entry in saved["primitives"]):
        raise ValueError("Only an existing staged primitive can be superseded")
    registry = ArchetypeRegistry(include_staging=False,primitive_dir=directory)
    match = check_redundancy(ticket,registry,architect.ask,max_core_plugins=saved["max_core_plugins"],
                             replacing=replaces)
    log("match",match | {"ticket":asdict(ticket)})
    if match["decision"] != "CREATE_NEW":
        return {"status":"extend_existing","match":match}
    require_behavior = getattr(architect, "require_behavior", False)
    match = match | {"reserved_names": sorted(registered_names | registry.plugin_names())}
    response = None
    feedback = {"stage":"cross_topic", "detail":feedback} if feedback else None
    repairs = {"stage_a": 0, "stage_b": 0}
    repair_for = None
    for attempt in range(TOTAL_REPAIR_LIMIT + 1):
        if repair_for in repairs:
            repairs[repair_for] += 1
        log("synthesis_attempt", {"attempt": attempt, "repair_for": repair_for, "stage_repairs": dict(repairs)})
        phase = "manifest"
        try:
            attempt_feedback = feedback | {"repair_round": attempt} if feedback and attempt else feedback
            raw = architect.synthesize(ticket,match,response,attempt_feedback)
            required = {"manifest", "logic_code"}
            if not isinstance(raw, dict) or not required <= raw.keys():
                raise ValueError("Expected an object containing manifest and logic_code")
            ignored = sorted(raw.keys() - required)
            if ignored:
                log("ignored_envelope_keys", {"attempt": attempt, "keys": ignored})
            response = {key:raw[key] for key in ("manifest", "logic_code")}
            manifest = normalize_manifest(response["manifest"],ticket.banned_topic_tokens,
                                          registered_names | registry.plugin_names())
            if getattr(architect, "require_visual_limits", False) and manifest.visual_limits is None:
                raise ValueError("Declare explicit visual_limits for the proposed primitive")
            needed = set(ticket.required_capabilities)
            if not needed <= set(manifest.capabilities):
                raise ValueError("Declare all the ticket's measured capabilities: " + ", ".join(sorted(needed)))
            if require_behavior and manifest.behavior_probes is None:
                raise ValueError("Controlled evolution requires the selected capability profile's behavior probes")
            local = "local_opening" in manifest.capabilities
            if require_behavior and local and DELAYED_PROBE not in manifest.behavior_probes:
                raise ValueError("Controlled evolution requires delayed_onset_spec for Check 12")
            if require_behavior and local and "connector_color" not in manifest.behavior_probes:
                raise ValueError("Controlled paired-path evolution requires a distinct connector_color for Check 11")
            if require_behavior and local and not all(valid_local_window(manifest.behavior_probes[key].get("local_window"))
                                            for key in PROBE_NAMES[1:3]):
                raise ValueError("Check 13 requires valid local_window fractions on the single-local and dual-full probes")
            name = manifest.name
            if (directory/(name+".py")).exists():
                raise ValueError("Choose a new abstract plugin name to retain the prior artifact")
            phase = "logic"
            source = assemble_primitive_module(
                manifest, response["logic_code"], banned_topic_tokens=ticket.banned_topic_tokens,
                record_stripped=lambda imports: log("stripped_redundant_imports",
                    {"attempt": attempt, "name": name, "imports": imports}),
            ).encode()
            if SEPARATION_SELECTORS & set(manifest.capabilities) and words(source.decode()) & set(ticket.banned_topic_tokens):
                raise ValueError("Generated source contains a restricted topic term; use only abstract visual terminology")
            log("ast_pass",{"attempt":attempt,"name":name,"sha256":hashlib.sha256(source).hexdigest()})
            phase = "conformance"
            options = {"primitive_name":name}
            if verification_dir is not None:
                options["destination"] = Path(verification_dir)/f"attempt-{attempt}"
            verification = sandbox_call(source,"verify",**options)
            log("conformance",{"attempt":attempt,"name":name,**verification})
            if conformance_passed(verification, require_behavior=bool(manifest.behavior_probes),
                                  capabilities=manifest.capabilities):
                break
            phase = verification.get("failed_stage") or phase
            feedback = {"stage":phase,"report":verification}
        except (ValueError, SyntaxError, TypeError) as exc:
            feedback = {"stage":phase,"error":str(exc)[-12000:]}
        log("rejected",{"attempt":attempt,**feedback})
        repair_for = feedback["stage"]
        if attempt == TOTAL_REPAIR_LIMIT or repairs.get(repair_for, 0) >= STAGE_REPAIR_LIMIT:
            log("repair_budget_exhausted", {"attempt": attempt, "stage": repair_for, "stage_repairs": repairs})
            raise ValueError(f"Synthesis repair budget exhausted for {repair_for}: "
                             f"{json.dumps(feedback,ensure_ascii=False)[-12000:]}")
    directory.mkdir(parents=True,exist_ok=True)
    limits = manifest.visual_limits or legacy_visual_limits()
    side = verification["checks"].get("single_side_exclusivity", {}).get("single_channel_side")
    if side in CHANNEL_SIDES:
        limits = limits | {"single_channel_side":side}
    entry = dict(name=name,module_file=name+".py",sha256=hashlib.sha256(source).hexdigest(),
                 status="staging",created_from_gap=asdict(ticket),banned_topic_tokens=list(ticket.banned_topic_tokens),
                 visual_limits=limits,
                 generalization_topics=[],telemetry={"uses":0,"l0_pass_rate":None,"l1_pass_rate":None})
    with FileLock(str(directory/"registry_manifest.lock")):
        manifest = _manifest(directory)
        if any(x["name"] == name for x in manifest["primitives"]) or (directory/entry["module_file"]).exists():
            raise ValueError("Primitive name was registered concurrently")
        if replaces:
            old = next((x for x in manifest["primitives"] if x["name"]==replaces and x["status"]=="staging"),None)
            if old is None:
                raise ValueError("Only an existing staged primitive can be superseded")
            old["status"] = "archived"
        _atomic(directory/entry["module_file"],source)
        manifest["primitives"].append(entry)
        _save_manifest(directory,manifest)
    log("staged",entry)
    return entry | {"repair_rounds":attempt,"stage_repairs":repairs,"conformance":verification}


def approved_evidence(run, name, sha, *, allow_legacy=False):
    run = Path(run)
    binding = _read(run/"evolved_primitive_binding.json",{})
    result = _read(run/"result.json",{})
    task = _read(run/"task.json",{})
    if result.get("release_status") != "VIDEO_APPROVED" or result.get("release_approved") is not True or binding.get(name) != sha:
        raise ValueError(f"Run did not publish using the unchanged primitive: {run}")
    video = run/"final_video.mp4"
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    if digest != result.get("video_sha256"):
        raise ValueError(f"Approved movie digest mismatch: {run}")
    if not bound_pass(read_report(run), digest, allow_legacy=allow_legacy):
        raise ValueError(f"{REPORT_NAME} must record a PASS for the approved movie SHA-256: {run}")
    topic = task.get("request")
    if not isinstance(topic,str) or not topic.strip():
        raise ValueError(f"Run lacks an authored teaching goal: {run}")
    with sqlite3.connect((run/"harness_state.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as db:
        measured = db.execute("""
            SELECT s.contract FROM scenes s JOIN candidates c ON c.candidate_id=s.approved_candidate_id
            WHERE s.status='APPROVED' AND c.l0_passed=1 AND c.l1_verdict='PASS'
        """).fetchall()
    if not any(json.loads(raw).get("archetype")==name for (raw,) in measured):
        raise ValueError(f"No approved shot actually uses {name}: {run}")
    return {"topic":topic,"run_directory":str(run.resolve()),"video_sha256":digest,"primitive_sha256":sha}


def _distinct_evidence(evidence):
    return (len({" ".join(row["topic"].casefold().split()) for row in evidence}) >= 2
            and len({row["video_sha256"] for row in evidence}) >= 2)


def audit_core_primitives(name=None, *, directory=DEFAULT_PRIMITIVES):
    """Revalidate actual release files without model calls, demoting unsupported entries atomically."""
    directory = Path(directory)
    with FileLock(str(directory/"registry_manifest.lock")):
        manifest = _manifest(directory)
        registry = ArchetypeRegistry(include_staging=False, primitive_dir=directory)
        targets = [row for row in manifest["primitives"]
                   if row["status"] == "core" and (name is None or row["name"] == name)]
        outcomes = []
        for entry in targets:
            accepted, reviews = [], []
            for old in entry.get("approval_evidence", []):
                path = old.get("run_directory")
                if not path:
                    reviews.append({"reason": "Missing run_directory"})
                    continue
                report = read_report(path)
                row = {"run_directory": path, "expected_video_sha256": old.get("video_sha256")}
                if isinstance(report, dict):
                    row.update({key: report.get(key) for key in ("video_sha256", "verdict", "failure_types", "summary")})
                try:
                    verified = approved_evidence(path, entry["name"], entry["sha256"], allow_legacy=True)
                    if any(verified[key] != old.get(key) for key in ("topic", "video_sha256", "primitive_sha256")):
                        raise ValueError("Recorded approval evidence differs from persisted release")
                    accepted.append(verified)
                except (OSError, ValueError, sqlite3.Error) as error:
                    row["reason"] = str(error)
                reviews.append(row)
            plugin = registry.plugins.get(entry["name"])
            intact = plugin is not None and plugin.source_sha256 == entry["sha256"]
            passed = intact and _distinct_evidence(accepted)
            reason = ("Two independent blind PASS releases verified" if passed else
                      "Fewer than two qualifying blind PASS releases" if intact else "Primitive integrity check failed")
            outcome = {"name": entry["name"], "status": "core" if passed else "staging", "reason": reason,
                       "accepted_evidence": accepted, "blind_reviews": reviews}
            entry.update(status=outcome["status"], core_audit=outcome)
            outcomes.append(outcome)
        if outcomes:
            _save_manifest(directory, manifest)
    return {"results": outcomes}


def promote_primitive(name, runs, *, directory=DEFAULT_PRIMITIVES):
    directory = Path(directory)
    with FileLock(str(directory/"registry_manifest.lock")):
        manifest = _manifest(directory)
        entry = next((x for x in manifest["primitives"] if x["name"]==name and x["status"]=="staging"),None)
        plugin = ArchetypeRegistry(include_staging=True,primitive_dir=directory).plugins.get(name)
        if not entry or not plugin or plugin.source_sha256 != entry["sha256"]:
            raise ValueError("Promotion requires the registered, intact staged primitive")
        evidence = [approved_evidence(run,name,entry["sha256"]) for run in runs]
        if not _distinct_evidence(evidence):
            raise ValueError("Promotion requires two distinct passing teaching topics and movies")
        if len(ArchetypeRegistry(include_staging=False,primitive_dir=directory).plugin_names()) >= manifest["max_core_plugins"]:
            raise ValueError("Core registry is full; consolidate before promotion")
        entry.update(status="core",generalization_topics=[e["topic"] for e in evidence],approval_evidence=evidence)
        _save_manifest(directory,manifest)
    return entry


def _benchmark_topics(path):
    if path.is_dir():
        summary = path/"benchmark_summary.json"
        if summary.is_file():
            return _benchmark_topics(summary)
        calls = _read(path/"calls/model_calls.json",[])
        with sqlite3.connect((path/"harness_state.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as db:
            rows = db.execute("""
                SELECT s.contract, MAX(COALESCE(c.l0_passed,0)),
                       MAX(CASE WHEN c.l1_verdict='PASS' THEN 1 ELSE 0 END)
                FROM scenes s LEFT JOIN candidates c ON c.scene_id=s.scene_id
                  AND c.storyboard_scene_sha256=s.storyboard_scene_sha256
                GROUP BY s.scene_id
            """).fetchall()
        route = [{"plugin":json.loads(contract).get("archetype"),"l0_passed":bool(l0),"l1_passed":bool(l1)}
                 for contract,l0,l1 in rows]
        return [{"route":route,"total_tokens":sum((row.get("usage") or {}).get("total_tokens") or 0 for row in calls)}]
    return list(_read(path,{}).get("topics",{}).values())


def audit_registry_governance(registry, benchmarks=(), *, directory=DEFAULT_PRIMITIVES, min_uses=3, min_l1=.5):
    manifest = _manifest(Path(directory))
    stats = {}
    for path in benchmarks:
        for topic in _benchmark_topics(Path(path)):
            groups = {}
            for shot in topic.get("route",[]):
                if shot.get("plugin"):
                    groups.setdefault(shot["plugin"],[]).append(shot)
            for name, shots in groups.items():
                row = stats.setdefault(name,dict(uses=0,l0=0,l1=0,shots=0,tokens=0))
                row["uses"] += 1
                row["shots"] += len(shots)
                row["l0"] += sum(s.get("l0_passed") is True for s in shots)
                row["l1"] += sum(s.get("l1_passed") is True for s in shots)
                row["tokens"] += topic.get("total_tokens",0)
    telemetry = {k:dict(uses=v["uses"],l0_pass_rate=v["l0"]/v["shots"],l1_pass_rate=v["l1"]/v["shots"],
                        average_topic_tokens=v["tokens"]/v["uses"]) for k,v in stats.items()}
    suggestions = []
    if len(registry.plugin_names()) > manifest["max_core_plugins"]:
        suggestions.append({"action":"MERGE_CANDIDATE","reason":"Core capacity exceeded"})
    plugins = sorted(registry.plugins.values(),key=lambda plugin:plugin.name)
    for i,left in enumerate(plugins):
        for right in plugins[i+1:]:
            a,b = left.allowed_fields or set(),right.allowed_fields or set()
            similarity = len(a & b) / len(a | b) if a or b else 0
            if similarity > .65:
                suggestions.append({"action":"MERGE_CANDIDATE","plugins":[left.name,right.name],"similarity":similarity})
    for entry in manifest["primitives"]:
        row = telemetry.get(entry["name"],entry["telemetry"])
        rate = row.get("l1_pass_rate")
        if entry["status"] in ("core","staging") and 0 < row["uses"] < min_uses and rate is not None and rate < min_l1:
            suggestions.append({"action":"ARCHIVE_CANDIDATE","plugins":[entry["name"]],"telemetry":row})
    return {"suggestions":suggestions,"telemetry":telemetry}


def validate_merge_regression(merged_plugin, legacy_test_suites):
    """Replay each historical IR fixture through the trusted verifier."""
    source = Path(merged_plugin).read_bytes()
    metadata = read_primitive_metadata(source.decode("utf-8"),DEFAULT_BANNED_TOPIC_TOKENS)
    suites = list(legacy_test_suites)
    if not suites:
        raise ValueError("Provide every historical IR fixture before replacing a primitive")
    for suite in suites:
        example = json.loads(Path(suite).read_text(encoding="utf-8"))
        if not isinstance(example, dict) or not example:
            raise ValueError(f"Expected a nonempty historical IR object: {suite}")
        report = sandbox_call(source,"verify",{"example_spec":example | {"archetype":metadata["NAME"]}})
        if not conformance_passed(report):
            raise SandboxError(f"Merge regression failed: {suite}")
    return True
