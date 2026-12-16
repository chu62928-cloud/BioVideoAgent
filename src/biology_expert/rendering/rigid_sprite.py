"""Resolve reusable silhouettes outside the renderer and retain source provenance."""
import re
import io
import os
import fcntl
from pathlib import Path
import cv2
from urllib.parse import urljoin

import numpy as np
from PIL import Image
import requests

from ..state import digest
from ..workflows.artifacts import load, save
from ..renderers.wan_visual_engine import IMAGE_MODEL


def clean_alpha(alpha):
    mask = (np.asarray(alpha) >= 110).astype("uint8")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        raise ValueError("Empty silhouette")
    areas = stats[1:,cv2.CC_STAT_AREA]
    keep = np.flatnonzero(areas >= areas.max()*.01) + 1
    fragments = [i for i in keep if i != 1+areas.argmax()]
    slender = sum(max(stats[i,2:4]) > 9*min(stats[i,2:4]) for i in fragments)
    metrics = dict(main_ratio=float(areas.max()/areas.sum()),frag_count=len(fragments),slender_count=int(slender))
    if len(fragments)>4 or slender>=3:
        error = ValueError(f"Fragmented silhouette: {metrics}")
        error.cc_stats = metrics
        raise error
    return Image.fromarray(np.where(np.isin(labels,keep),np.asarray(alpha),0).astype("uint8")), metrics


def phylopic(query):
    query = query.casefold().strip()
    api = "https://api.phylopic.org"
    def get(path, params=None):
        r = requests.get(urljoin(api, path), params=params, timeout=12)
        r.raise_for_status()
        return r.json()
    build = get("/nodes", {"filter_name": query})["build"]
    page = get("/nodes", {"filter_name": query, "build": build, "page": 0, "embed_items": "true"})
    for node in page.get("_embedded", {}).get("items", [])[:3]:
        image = node["_links"].get("primaryImage")
        if not image:
            continue
        info = get(image["href"])["_links"]
        license_url = info["license"]["href"]
        if "creativecommons.org/publicdomain/" not in license_url:
            continue
        url = info["rasterFiles"][-1]["href"]
        r = requests.get(url, timeout=18)
        r.raise_for_status()
        with Image.open(io.BytesIO(r.content)) as bitmap:
            alpha = bitmap.convert("RGBA").getchannel("A")
        if alpha.getextrema() == (0,255):
            yield alpha, dict(source=url, author=info["contributor"]["title"],
                               taxon=image["title"], license=license_url)
    return None


def fetch_or_generate_sprite(name, style, root, run, scene_id, geometry="", *, replace_sha=None):
    cache = Path(os.environ.get("BIOVIDEO_SPRITE_CACHE", Path(__file__).resolve().parents[4]/"runs"/"sprite_cache_v2"))
    folder = cache / digest([name.casefold(),style])
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"asset.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _resolve(name,style,folder,run,scene_id,replace_sha)


def _resolve(name,style,folder,run,scene_id,replace_sha):
    manifest = folder / "asset.json"
    metadata = load(manifest, {})
    path = folder / metadata.get("file","sprite.png")
    if path.exists() and metadata.get("sha256") == digest(path) and metadata.get("approved") and not (replace_sha == metadata["sha256"] or replace_sha == "unapproved"):
        return path
    cache_root = folder
    if replace_sha:
        folder = folder / "replacement"
        folder.mkdir(exist_ok=True)
    search_name = " ".join(re.sub(r"\s*\([^()]+\)\s*$", "", name.replace("_"," ")).split())
    queries = [search_name]
    save(folder/"lookup.json", {"entity_name": name, "search_name": search_name})
    for index in ([2] if replace_sha else range(3)):
        asset = None
        if index == 1:
            query = run.ask("sprite_taxonomy", "Return JSON {taxon: a scientific name for a representative of the requested subject}.", {"entity":search_name})
            queries.append(str(query.get("taxon", "")).strip())
        if index < 2 and queries[index]:
            try:
                for candidate, provenance in phylopic(queries[index]):
                    try:
                        alpha, metrics = clean_alpha(candidate)
                    except ValueError as error:
                        save(folder/"asset.json", dict(approved=False,reason=str(error),cc_stats=getattr(error,"cc_stats",{}),source=provenance["source"]))
                        continue
                    asset = alpha, provenance | metrics
                    break
            except requests.RequestException:
                pass
            if not asset:
                continue
        if asset:
            alpha, meta = asset
        else:
            prompt = f"Single isolated solid black silhouette of {name}. Centered, solid filled outline on pure white background. No markings, shadows, lettering or detached strokes."
            payload = {"model": IMAGE_MODEL, "input":{"messages":[{"role":"user","content":[{"text":prompt}]}]},
                       "parameters":{"size":"1600*900","n":1,"watermark":False,"prompt_extend":False}}
            link, _ = run.wan._request("wan_t2i", scene_id, folder, payload, prompt, digest(payload))
            download = folder / "generated.png"
            if not download.exists():
                run.wan._download(link, download)
            with Image.open(download) as im:
                alpha = Image.fromarray(np.clip((245-np.asarray(im.convert("L"),dtype=float))*2,0,255).astype("uint8"))
            meta = dict(source=IMAGE_MODEL, author="generated", license="provider terms")
        try:
            alpha, metrics = clean_alpha(alpha)
        except ValueError as error:
            save(folder/"asset.json", dict(approved=False,reason=str(error),cc_stats=getattr(error,"cc_stats",{}),source=meta["source"]))
            continue
        meta.update(cc_stats=metrics)
        if not alpha.getbbox():
            continue
        alpha = alpha.crop(alpha.getbbox())
        alpha.thumbnail((360,300))
        sprite = Image.new("RGBA", alpha.size, style)
        sprite.putalpha(alpha)
        path = folder / "candidate.png"
        sprite.save(path)
        preview = Image.new("RGB", (400,340), "#101720")
        preview.paste(sprite, ((400-sprite.width)//2,(340-sprite.height)//2),sprite)
        preview_path = folder / "preview.png"
        preview.save(preview_path)
        diagnostic = dict(source=meta["source"],cc_stats=metrics,preview_sha256=digest(preview_path))
        try:
            review = run.models.vision("sprite_review",
                f"Without labels, is this a recognizable schematic silhouette of {search_name}? "
                "Is the silhouette clean, without unrelated background strokes or fragments? "
                "Natural gaps between attached parts are acceptable. Return JSON {approved:boolean,reason:string}.",
                preview_path, scene_id)
        except ValueError as error:
            save(folder/"asset.json", diagnostic | dict(approved=False,reason=str(error)))
            raise
        if review.get("approved") is not True:
            save(folder/"asset.json", diagnostic | review)
        if review.get("approved") is True:
            sha = digest(path)
            published = cache_root / (sha + ".png")
            path.replace(published)
            path = published
            save(manifest, meta | dict(entity=name,file=path.name,sha256=sha,review=review,approved=True,reason=review["reason"],preview_sha256=digest(preview_path)))
        if review.get("approved") is True:
            return path
    raise ValueError(f"No approved rigid sprite for {name}")


def vector_outline(source, target):
    """Trace approved alpha geometry for Manim's Cairo vector layer."""
    import cv2
    with Image.open(source) as image:
        alpha = np.asarray(image.getchannel("A"))
    contours, _ = cv2.findContours((alpha >= 110).astype("uint8"),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    paths = []
    for contour in contours:
        vertices = cv2.approxPolyDP(contour,.55,True).reshape(-1,2)
        if len(vertices)>=3:
            paths.append("M " + " L ".join(f"{x} {y}" for x,y in vertices) + " Z")
    if not paths:
        raise ValueError("Sprite has no visible outline")
    target.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {alpha.shape[1]} {alpha.shape[0]}"><path d="{" ".join(paths)}" fill-rule="evenodd"/></svg>')
