"""One bounded search for a missing state in a lesson's approved evidence context."""
import re
from urllib.parse import urlencode, urlsplit

from .institutional_search import discover
from ..workflows.artifacts import load


def approved_sources(root):
    history = load(root / "research_rounds.json", [])
    accepted = {row["evidence_id"] for rd in history for row in rd.get("filters", []) if row.get("accepted")}
    accepted.update(load(root / "research_agent.json", {}).get("accepted", []))
    return [s for s in load(root / "evidence.json", []) if s["evidence_id"] in accepted]


def grounded_taxa(sources, target):
    """Use a binomial only when its adjacent common name occurs in the shot."""
    found = {}
    generic = {"butterfly", "moth", "bird", "frog", "toad", "beetle", "duck", "fish", "fly", "bee"}
    for source in sources:
        for passage in source.get("passages", []):
            text = passage["text"]
            for m in re.finditer(r"\(\s*([A-Z][a-z]+ [a-z]{3,})\s*\)", text):
                preceding = re.findall(r"[a-zA-Z-]+", text[:m.start()].lower())
                if not preceding:
                    continue
                name = preceding[-1]
                if name in generic:
                    if len(preceding) < 2 or preceding[-2] in {"a", "the", "this", "that", "adult"}:
                        continue
                    name = " ".join(preceding[-2:])
                if re.search(r"\b" + re.escape(name) + r"\b", target, re.I):
                    found[m[1]] = source["url"]
    return found


def observation_photos(retriever, taxon, stage_words, trace):
    endpoint = "https://api.inaturalist.org/v1/"
    def query(path, params):
        url = endpoint + path + ("?" + urlencode(params) if params else "")
        trace.append({"url": url})
        return retriever.get(url, timeout=12).json()["results"]
    stages = [(term["id"], v) for term in query("controlled_terms", {}) if term["label"] == "Life Stage"
              for v in term["values"] if v["label"].casefold() in stage_words]
    if len(stages) != 1:
        return []
    term_id, stage = stages[0]
    rows = query("observations", {"taxon_name": taxon, "term_id": term_id,
                 "term_value_id": stage["id"], "quality_grade": "research", "photos": "true",
                 "photo_license": "cc0,cc-by,cc-by-sa", "per_page": 12})
    candidates = []
    for row in rows:
        photos = row.get("photos", [])
        if len(photos) != 1 or row.get("quality_grade") != "research" or row.get("taxon", {}).get("name") != taxon:
            continue
        annotations = {a.get("controlled_value_id") for a in row.get("annotations", [])
                       if a.get("controlled_attribute_id") == term_id and a.get("vote_score", 0) >= 0}
        if annotations != {stage["id"]}:
            continue
        photo = photos[0]
        if photo.get("license_code") not in {"cc0", "cc-by", "cc-by-sa"}:
            continue
        url = photo.get("url", "")
        if urlsplit(url).hostname not in {"static.inaturalist.org", "inaturalist-open-data.s3.amazonaws.com"}:
            continue
        candidates.append({"figure_id": f"inat-{photo['id']}", "image_url": url.replace("/square.", "/large."),
                           "source_url": f"https://www.inaturalist.org/observations/{row['id']}",
                           "caption": f"{taxon} ({row['taxon'].get('preferred_common_name', '')}), {stage['label']}.",
                           "alt_text": "", "evidence_id": f"inat-observation-{row['id']}", "credit": photo.get("attribution"),
                           "license": photo["license_code"], "evidence_scope": "taxon and annotated life stage"})
    return candidates


def find_state_figures(root, scene, phase, sources, retriever, stage_words, *, need=None):
    from .textbook_figures import source_figures

    target = " ".join(str(s or "") for s in (scene.get("title"), phase[1], phase[2])).strip()
    query = target
    if need:
        query = " ".join(dict.fromkeys([*need["slots"].values(), need["kind"], need.get("view", "")])).strip()
        target = target + " " + query
    trace = {"state_id": phase[0], "query": query, "requests": [], "errors": []}
    taxa = grounded_taxa(sources, target)
    trace["grounded_taxa"] = taxa
    if len(taxa) == 1 and (not need or need["kind"] == "appearance"):
        try:
            rows = observation_photos(retriever, next(iter(taxa)), stage_words, trace["requests"])
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            trace["errors"].append(str(exc)[:240])
        else:
            if rows:
                return rows, trace
    # Use the same live discovery service for topics without a taxonomic stage.
    if target:
        pages, log = discover(root / "research", target, [query],
                              excluded={s["url"] for s in sources}, literature=False)
        trace["directory_search"] = log
        return [fig for page in pages for fig in source_figures(page)], trace
    return [], trace
