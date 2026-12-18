"""Textbook images are evidence for vision reviews, never generator inputs."""
import io
import json
import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from PIL import Image

from ..science.contract_builder import ScientificEvidenceRetriever
from .passage_media import cited_media
from .figure_gap import approved_sources, find_state_figures
from .scene_evidence import figure_fields
from ..planning.style import scope_entity_style_guide
from ..state import digest
from .textbook_discovery import retry_openstax, STOP_WORDS
from ..workflows.artifacts import load, save

ROLE_GUIDANCE = """Image 1 is the candidate to review. Subsequent images are source
references. Use each only for its assigned state, viewpoint, and observable features.
For a multi-panel figure identify the matching panel from the caption and depicted
landmarks; abstain if ambiguous. A still image cannot prove that a transition occurred.
Check relevant contours, structures and topology of state
change. Ignore the textbook layout, background, callouts, lettering and 2D style.
First identify the required structures by their outlines and relative positions in the actual
candidate. Check whether one painted structure cuts across or hides another structure that
should remain visible from this viewpoint. A label or a matching color alone cannot establish
identity. Distinguish ordinary contact in a section from implausible penetration. Reject misleading
geometry even when movement direction and captions are correct.
The candidate must still satisfy every existing review criterion and its scene contract."""


def extract_figures(html, page, evidence_id):
    figures = []
    for figure in BeautifulSoup(html, "html.parser").select("figure"):
        image = figure.find("img")
        caption = figure.find("figcaption") or figure.select_one("[data-type=caption]")
        caption = caption.get_text(" ", strip=True) if caption else ""
        alt = image.get("alt", "") if image else ""
        src = (image.get("src") or image.get("data-src")) if image else None
        if not src or re.search(r"\b(?:icon|logo|decorative)\b", alt, re.I):
            continue
        if len(caption) < 8 and not re.search(r"\bfig(?:ure)?[ .]+\d", caption+" "+alt, re.I):
            continue
        url = urljoin(page, src)
        if urlparse(url).scheme != "https":
            continue
        identifier = sha256(f"{evidence_id}|{url}".encode()).hexdigest()[:16]
        figures.append({"figure_id": identifier, "image_url": url, "caption": caption,
                        "alt_text": alt, "source_url": page, "evidence_id": evidence_id})
    return list({item["figure_id"]: item for item in figures}.values())


def source_figures(source):
    """Normalize page-extracted figure metadata from any accepted evidence source."""
    result = []
    for row in source.get("figures", []):
        src = row.get("url") or row.get("image_url")
        caption = str(row.get("caption") or "").strip()
        alt = str(row.get("alt") or row.get("alt_text") or "").strip()
        if not src or len(caption + alt) < 8:
            continue
        url = urljoin(source["url"], src)
        if urlparse(url).scheme != "https" or not urlparse(url).hostname:
            continue
        fid = sha256(f"{source['evidence_id']}|{url}".encode()).hexdigest()[:16]
        result.append({"figure_id": fid, "image_url": url, "source_url": source["url"],
                       "evidence_id": source["evidence_id"], "caption": caption, "alt_text": alt,
                       **{k: row[k] for k in ("credit", "license") if row.get(k)}})
    return result


MICRO_TERMS = {"cell", "cellular", "subcellular", "microscopic", "organelle", "molecule", "molecular"}
MACRO_TERMS = {"organ", "organism", "whole", "posture", "phenotype", "body", "tissue", "plant", "animal"}
APPARATUS_TERMS = {"apparatus", "beaker", "tube", "flask", "instrument"}
ANATOMY_TERMS = {"anatomy", "structure", "cross", "contour", "section", "shape", "outline"}


FIGURE_STOP_WORDS = STOP_WORDS | set("""
    it its is are be to of by and for the as an at or if on we our you your\n    out in into from over under called shown show using based which where when while
    such also only other more less than onto through about after before above below
    across between within without during would could should these those there their
    that this then them been being have having were does make makes made depicts depicted
""".split())


def terms(text):
    return {word.rstrip("s") if word not in APPARATUS_TERMS else word
            for word in re.findall(r"[a-z]{3,}", text.casefold()) if word not in FIGURE_STOP_WORDS and word.rstrip('s') not in FIGURE_STOP_WORDS}


def caption_tokens(figure):
    return terms(figure["caption"] + " " + figure["alt_text"])


def difference_hash(image):
    pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    result = 0
    for row in range(8):
        for column in range(8):
            offset = row * 9 + column
            result = (result << 1) | (pixels[offset] > pixels[offset + 1])
    return result


_OPTIONAL_BACKGROUND = re.compile(
    r"\b(?:optional|not required|omit(?:ted)?|exclud(?:e|ed)|out of scope|may be skipped)\b", re.I)
_FIGURE_GENERIC = MICRO_TERMS | MACRO_TERMS | ANATOMY_TERMS | {
    "optional", "background", "required", "omit", "omitted", "excluded", "exclude",
    "figure", "illustration", "schematic", "panel", "diagram", "visible", "depict",
}


def rank_figures(figures, request, facts, *, filtered=None):
    targets = terms(request)
    claims = [terms(c["statement"]) for c in facts["claims"]]
    scope = targets.union(*claims)
    background = [item for item in facts.get("forbidden_outcomes", []) if isinstance(item, str)]
    background += [item for item in facts.get("allowed_simplifications", [])
                   if isinstance(item, str) and _OPTIONAL_BACKGROUND.search(item)]
    excluded = terms(" ".join(background)) - scope - _FIGURE_GENERIC
    exclusive_core = scope - terms(" ".join(background)) - _FIGURE_GENERIC
    ranked = []
    for figure in figures:
        if not phase_compatible(request, figure["alt_text"] + " " + figure["caption"]):
            if filtered is not None:
                filtered.append({"figure_id": figure["figure_id"], "reason": "opposite_phase_only"})
            continue
        alt = terms(figure["alt_text"])
        words = terms(figure["caption"]) | alt
        relevance = len(words & targets) + max((len(words & claim) for claim in claims), default=0)
        if not relevance:
            continue
        core_hits = words & exclusive_core
        background_hits = words & excluded
        if len(background_hits) > len(core_hits):
            if filtered is not None:
                filtered.append({"figure_id": figure["figure_id"], "reason": "background_dominates",
                                 "background_hits": sorted(background_hits), "core_hits": sorted(core_hits)})
            continue
        # Prefer the depicted subject in alt text over contextual mentions in captions.
        subject = alt or words
        apparatus = bool(subject & APPARATUS_TERMS and not subject & ANATOMY_TERMS)
        score = relevance + 2 * len(core_hits) - 3 * len(background_hits) + 2 * bool(subject & ANATOMY_TERMS) - 4 * apparatus
        # This index is consumed by morphology reviews. Captions of plots and
        # tables often mention many target terms without depicting any structure.
        quantitative = re.search(r"\b(?:graph[s]?|chart[s]?|table[s]?|scatterplot[s]?|bar plot[s]?)\b",
                                 figure["alt_text"], re.I)
        ranked.append((score, figure, subject, apparatus, bool(quantitative)))
    ranked.sort(key=lambda item: (item[4], -item[0]))
    ordered = [item[1] for item in ranked]
    if scope & MICRO_TERMS and scope & MACRO_TERMS:
        micro = next((row[1] for row in ranked if not row[3] and not row[4] and row[2] & MICRO_TERMS), None)
        macro = next((row[1] for row in ranked if not row[3] and not row[4] and row[2] & MACRO_TERMS and not row[2] & MICRO_TERMS), None)
        if micro and macro:
            ordered = [micro, macro, *(figure for figure in ordered if figure not in (micro, macro))]
    return ordered


def _blueprint_rows(reply, downloaded):
    entities = reply.get("entities")
    if not isinstance(entities, list) or not 1 <= len(entities) <= 5:
        raise ValueError("Expected a compact list of visible entities")
    result = []
    for row in entities:
        if not isinstance(row, dict):
            continue
        index = row.get("figure_index")
        if type(index) is not int or not 1 <= index <= len(downloaded):
            continue
        values = {key: row.get(key) for key in ("entity", "geometry", "landmarks", "topology", "state_comparison")}
        fields = {key: value.strip() for key, value in values.items()
                  if isinstance(value, str) and 0 < len(value.split()) <= 25}
        if fields.get("entity") and fields.get("geometry"):
            result.append(fields | {"figure_id": downloaded[index-1]["figure_id"]})
    if not result:
        raise ValueError("No complete entity with visible geometry and source index")
    return result


def fetch_figure(root, figure, retriever):
    folder = root / "evidence" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    response = retry_openstax(lambda: retriever.get(figure["image_url"], kind="visual", timeout=12))
    with Image.open(io.BytesIO(response.content)) as image:
        alpha = image.mode in {"RGBA", "LA", "PA"} or "transparency" in image.info
        if alpha:
            rgba = image.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
        else:
            rgb = image.convert("RGB")
        fingerprint = difference_hash(rgb)
        rgb.thumbnail((1280, 1280))
        file = folder / (figure["figure_id"] + ".jpg")
        rgb.save(file, "JPEG", quality=88)
    return figure | {"path": file.relative_to(root).as_posix(), "sha256": digest(file),
                     "source_image_sha256": sha256(response.content).hexdigest(),
                     "alpha_composited_on_white": alpha, "dhash": f"{fingerprint:016x}"}


def build_morphology_reference(root, task, facts, models, event, retriever=None):
    manifest = root / "evidence" / "textbook_figures.json"
    if manifest.is_file():
        return load(manifest)
    retriever = retriever or ScientificEvidenceRetriever(root/"research", visual_limit=12)
    from .figure_gap import approved_sources
    figures = []
    for source in approved_sources(root):
        figures.extend(row for row in source.get("curated_reference_figures", [])
                       if urlparse(row["image_url"]).scheme == "https" and row["source_url"] == source["url"])
        figures.extend(source_figures(source))
        if not source.get("saved_text"):
            continue
        html = Path(source["saved_text"]).with_suffix(".html")
        if html.is_file():
            figures.extend(extract_figures(html.read_text(encoding="utf-8"), source["url"], source["evidence_id"]))
    figures = list({f["figure_id"]: f for f in figures}.values())
    downloaded, paths = [], []
    duplicates, filtered = [], []
    for figure in rank_figures(figures, task["request"], facts, filtered=filtered):
        if len(paths) == 2:
            break
        tokens = caption_tokens(figure)
        if any(len(tokens & caption_tokens(item)) >= .60 * len(tokens | caption_tokens(item))
               for item in downloaded):
            duplicates.append({"figure_id": figure["figure_id"], "reason": "caption_similarity"})
            continue
        try:
            row = fetch_figure(root, figure, retriever)
            if any(row["source_image_sha256"] == item["source_image_sha256"]
                   or (int(row["dhash"], 16) ^ int(item["dhash"], 16)).bit_count() <= 6 for item in downloaded):
                duplicates.append({"figure_id": figure["figure_id"], "reason": "image_similarity"})
                continue
            downloaded.append(row)
            paths.append(root / row["path"])
        except Exception as exc:
            event("textbook_figures", "DOWNLOAD_FAILED", {"figure_id": figure["figure_id"], "error": str(exc)[:400]})
    blueprint = []
    if paths:
        prompt = """Derive objective anatomy from the numbered textbook illustrations.
Return JSON {entities:[{entity,geometry,landmarks,topology,state_comparison,figure_index}]}.
Choose 3–5 core visible biological entities when available; include fewer if necessary.
Use short strings: at most 1–2 sentences and no more than 25 words per descriptive field.
Supply entity, geometry and the 1-based figure_index. Omit unsupported optional fields.
Extract visible contours, proportions, anatomical landmarks, nesting and state comparisons.
Choose entities that depict requested core mechanisms supported by the frozen claims.
Omit optional or forbidden subject matter, callouts, labels and decorative features.
Do not infer unseen anatomy.
Frozen claim statements: """ + json.dumps([row["statement"] for row in facts["claims"]], ensure_ascii=False)
        for attempt in (1, 2):
            try:
                instruction = prompt if attempt == 1 else prompt + (
                    "\nFormat retry: output only the JSON object, using brief phrases and omitting optional fields."
                )
                reply = models.vision("visual_morphology_reference", instruction, paths[0], None, references=paths[1:])
                blueprint = _blueprint_rows(reply, downloaded)
                break
            except (ValueError, TypeError) as exc:
                event("visual_morphology_reference", "FORMAT_RETRY" if attempt == 1 else "TEXT_ONLY",
                      {"attempt": attempt, "error": str(exc)[:400]})
            except Exception as exc:
                event("visual_morphology_reference", "TEXT_ONLY", {"attempt": attempt, "error": str(exc)[:400]})
                break
    if duplicates:
        event("textbook_figures", "DEDUPLICATED", {"duplicates": duplicates})
    if filtered:
        event("textbook_figures", "FILTERED", {"filtered_figures": filtered})
    report = {"textbook_figures": figures, "downloaded_figures": downloaded,
              "duplicates": duplicates, "filtered_figures": filtered,
              "visual_morphology_reference": blueprint}
    save(manifest, report)
    event("textbook_figures", "READY" if blueprint else "TEXT_ONLY",
          {"candidates": len(figures), "downloaded": len(downloaded), "entities": len(blueprint)})
    return report


@lru_cache(maxsize=1)
def phase_pairs():
    vocab = load(Path(__file__).parent / "resources" / "figure_phases.json")
    return [(re.compile(r"\b(?:" + a + r")\b", re.I), re.compile(r"\b(?:" + b + r")\b", re.I))
            for a, b in vocab]


def phase_compatible(query, description):
    for first, second in phase_pairs():
        for wanted, opposite in ((first, second), (second, first)):
            if (wanted.search(query) and not opposite.search(query)
                    and opposite.search(description) and not wanted.search(description)):
                return False
    return True


def scene_phases(scene):
    states = [(s.get("state_id", str(i)), s.get("condition_label", ""), s.get("visual_state", ""))
              for i, s in enumerate(scene.get("states", []), 1)]
    contract = scene.get("observable_contract", {})
    fallback = [(phase, "", contract[key]) for phase, key in
                (("opening", "initial_state"), ("end", "end_state")) if contract.get(key)]
    return states or fallback or [("scene", "", scene.get("title") or scene.get("design", ""))]


_VIEW = [r"frontal|coronal", r"lateral|sagittal", r"transverse|axial"]
_PLOT = re.compile(r"\b(graph|chart|table|plot|trace|curve)s?\b", re.I)
_GENERIC = _FIGURE_GENERIC | {"state", "stage", "opening", "end", "image", "frame", "change", "view",
                             "first", "next", "later", "reference", "compare", "visible", "whole", "shape"}


def matching_views(text):
    return {i for i, regex in enumerate(_VIEW) if re.search(r"\b(?:" + regex + r")\b", text, re.I)}


def state_terms(text):
    tokens = terms(text)
    # Stage numbers discriminate instars and numbered developmental stages.
    tokens.update(re.findall(r"\b\d+(?:st|nd|rd|th)\b", text.casefold()))
    for canonical, synonym, _ in stage_vocabulary():
        if synonym.search(text):
            tokens.add(canonical)
    return tokens


@lru_cache(maxsize=1)
def stage_vocabulary():
    rows = load(Path(__file__).parent / "resources" / "figure_stage_vocabulary.json", [])
    return [(row["term"], re.compile(row["aliases"], re.I), row.get("visual_cues", [])) for row in rows]


def depicted_terms(description, alt):
    result = state_terms(description)
    alt_terms = state_terms(alt)
    for canonical, _, rules in stage_vocabulary():
        for rule in rules:
            if alt_terms.isdisjoint(rule["exclude"]) and all(re.search(pattern, alt, re.I) for pattern in rule["all"]):
                result.add(canonical)
    return result


def rank_state_figures(phase, phases, scene, figures, linked_ids):
    _, label, depiction = phase
    target = label + " " + depiction
    words = state_terms(target) - _GENERIC
    other_words = set().union(*(state_terms(item[1] + " " + item[2]) for item in phases if item != phase))
    contrast = (state_terms(label) or words) - other_words - _GENERIC
    views = matching_views(scene.get("design", "") + " " + target)
    chart = bool(_PLOT.search(target))
    ranked = []
    for row in figures:
        caption = row.get("caption", "")
        alt = row.get("alt_text", "")
        description = caption + " " + alt
        if not phase_compatible(label or depiction, description):
            continue
        candidate_views = matching_views(description)
        if views and candidate_views and not views & candidate_views:
            continue
        if _PLOT.search(alt or caption) and not chart:
            continue
        if re.search(r"\b(?:banner|logo|image of pdf|map of|migration routes)\b", alt, re.I):
            continue
        depicted = depicted_terms(description, alt)
        overlap = depicted & words
        phase_hits = contrast & depicted
        if len(phases) > 1 and contrast and not phase_hits:
            continue
        linked = row["figure_id"] in linked_ids
        if not (overlap or linked):
            continue
        if not linked and not (overlap - MICRO_TERMS - MACRO_TERMS):
            continue
        score = len(overlap) + 3 * len(phase_hits) + len(views & candidate_views) + int(linked)
        ranked.append((score, row))
    return [row for _, row in sorted(ranked, key=lambda pair: -pair[0])]


def rank_evidence_figures(phase, phases, scene, pool, linked, need):
    if not need:
        return rank_state_figures(phase, phases, scene, pool, linked)
    # The old relevance order breaks ties between candidates that satisfy the
    # same structured question. Evidence fields also work across lesson languages.
    rows = list(pool)
    baseline = rank_state_figures(phase, phases, scene, rows, linked)
    positions = {r["figure_id"]: index for index, r in enumerate(baseline)}
    ranked = []
    required_stages = {name for name, pattern, _ in stage_vocabulary() if pattern.search(phase[1])}
    # Compare life stages by their canonical term (e.g. chrysalis / pupa).
    subject = need["slots"]["subject"]
    subject_terms = state_terms(subject)
    for canonical, pattern, _ in stage_vocabulary():
        if pattern.search(subject):
            subject_terms = state_terms(pattern.sub(" ", subject)) | {canonical}
            break
    view = need.get("view", "").strip().casefold()
    for row in rows:
        description = row.get("alt_text", "") + " " + row.get("caption", "")
        if not phase_compatible(phase[1] or phase[2], description):
            continue
        if view and view not in description.casefold() and not (
                matching_views(view) & matching_views(description)):
            continue
        if required_stages and required_stages.isdisjoint(depicted_terms(description, row.get("alt_text", ""))):
            continue
        if not figure_fields(need, row, subject_match=bool(subject_terms) and
                             subject_terms <= depicted_terms(description, row.get("alt_text", ""))):
            continue
        if re.search(r"\b(?:logo|banner|migration routes)\b", description, re.I):
            continue
        ranked.append(row)
    return sorted(ranked, key=lambda row: positions.get(row["figure_id"], len(rows)))


def select_scene_figures(root, scene, report, retriever=None):
    """Resolve source images by state, persisting selections and missing evidence."""
    phases = scene_phases(scene)
    linked = {r["figure_id"] for r in scope_entity_style_guide(scene, report.get("visual_morphology_reference", []))}
    downloaded = {r["figure_id"]: r for r in report.get("downloaded_figures", [])}
    pool = {r["figure_id"]: r for r in report.get("textbook_figures", [])}
    pool.update(downloaded)
    sources = approved_sources(root)
    checklist = scene.get("evidence_checklist", {}).get("items", [])
    questions = [(phase, need) for phase in phases for need in
                 ([n for n in checklist if n["state_id"] == phase[0]] or [None])]
    cache_key = digest(["state-selection-v5", checklist, scene.get("scene_id"), scene.get("title"), scene.get("design"), phases,
                        sorted(linked), list(pool.values()), [(s["url"], s.get("content_sha256")) for s in sources]])
    cache = root / "evidence" / "scene_reference_selections" / (cache_key + ".json")
    prior = load(cache)
    if prior and not prior.get("retry_gap_search") and not prior.get("download_failures") and all((root / row["path"]).is_file() and digest(root / row["path"]) == row["sha256"]
                     for row in prior["selections"] if row.get("path")):
        return prior
    selections, failed = [], {}
    searches = []
    for phase, need in questions:
        candidates = rank_evidence_figures(phase, phases, scene, pool.values(), linked, need)
        if not candidates and sources:
            if retriever is None:
                retriever = ScientificEvidenceRetriever(root / "research", visual_limit=12)
            extra, trace = find_state_figures(root, scene, phase, sources, retriever,
                                              (state_terms(phase[1]) or state_terms(phase[2])) |
                                              (state_terms(need["slots"]["subject"]) if need else set()), need=need)
            searches.append(trace)
            candidates = rank_evidence_figures(phase, phases, scene, extra, set(), need)
            # Outside the approved page pool require a match to the depicted subject
            # as well as the state. Taxon-filtered observations already carry both.
            subject = state_terms(phase[2] + " " + str(scene.get("title", ""))) - state_terms(phase[1]) - _GENERIC
            candidates = [r for r in candidates if need or r.get("evidence_scope") or subject.intersection(
                          state_terms(r.get("caption", "") + " " + r.get("alt_text", "")))]
            trace["candidate_count"] = len(extra)
            trace["ranked_ids"] = [row["figure_id"] for row in candidates]
        entry = {"state_id": phase[0], "state": (phase[1] + " " + phase[2]).strip(), "status": "missing"}
        if need:
            entry["question"] = need
            entry["ranked_ids"] = [r["figure_id"] for r in candidates]
        for row in candidates:
            fid = row["figure_id"]
            if fid in failed:
                continue
            known = downloaded.get(fid)
            if not known or not (root / known["path"]).is_file() or digest(root / known["path"]) != known["sha256"]:
                try:
                    if retriever is None:
                        retriever = ScientificEvidenceRetriever(root / "research", visual_limit=12)
                    known = fetch_figure(root, row, retriever)
                    downloaded[fid] = known
                except Exception as exc:
                    failed[fid] = str(exc)[:250]
                    continue
            entry.update(known, status="selected")
            if need:
                entry["matched_fields"] = figure_fields(need, known, subject_match=True)
            break
        if entry["status"] == "missing":
            entry["reason"] = "download_failed" if candidates else ("missing_figure_evidence" if need else "no_depicted_state")
        if entry["status"] == "missing" and need and need["role"] == "change":
            leads = cited_media(need, sources)
            if leads:
                entry["media_candidates"] = leads
        selections.append(entry)
    result = {"scene_id": scene.get("scene_id"), "selections": selections, "download_failures": failed}
    if searches:
        result["gap_searches"] = searches
        result["retry_gap_search"] = any(r["status"] == "missing" for r in selections) and any(
            t.get("errors") or any(x.get("error") for x in t.get("directory_search", [])) for t in searches)
    save(cache, result)
    return result


class ReferencePaths(list):
    """Image order and corresponding state assignments for one vision request."""
    def __init__(self, paths, assignments):
        super().__init__(paths)
        self.assignments = assignments


def reference_rules(paths):
    guidance = ROLE_GUIDANCE
    if any("source_playback_seconds" in row for row in getattr(paths, "assignments", [])):
        guidance += (" Compare the ordered source frames with the candidate for subject continuity, "
                     "direction and visible progression. Source playback seconds refer to the source clip.")
    return guidance


def reference_guidance(paths):
    return reference_rules(paths) + "\nSource captions and state assignments: " + json.dumps(
        getattr(paths, "assignments", []), ensure_ascii=False)


def scoped_references(scene, report, root):
    selection = select_scene_figures(root, scene, report)
    paths, assignments = [], []
    for row in selection["selections"]:
        assignment = {"state_id": row["state_id"], "status": row["status"]}
        if row.get("question"):
            assignment["question"] = row["question"]
            assignment["matched_fields"] = row.get("matched_fields", {})
        if row["status"] == "selected":
            path = root / row["path"]
            if path not in paths:
                paths.append(path)
            assignment.update(image=2 + paths.index(path), caption=row.get("caption", ""), alt=row.get("alt_text", ""))
        assignments.append(assignment)
    for event in scene.get("verified_events", []):
        for seconds, frame in zip(event["seconds"], event["frames"]):
            path = root / frame["file"]
            if digest(path) != frame["sha256"]:
                raise ValueError("Event frame changed before review")
            if path not in paths:
                paths.append(path)
            assignments.append({"image": 2 + paths.index(path), "claim_id": event["claim_id"],
                                "source": event["source"], "event": event["event"],
                                "source_playback_seconds": seconds})
    return ReferencePaths(paths, assignments)
