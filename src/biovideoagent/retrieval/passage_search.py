"""CPU passage retrieval. Optional quantized encoders are loaded from a local directory."""
import hashlib
import json
import math
import os
import re
from collections import Counter
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path


def tokens(text):
    return re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", text.casefold())


def bm25(query, documents):
    rows = [Counter(tokens(doc)) for doc in documents]
    lengths = [sum(row.values()) for row in rows]
    mean = sum(lengths) / max(1, len(rows)) or 1
    scores = [0.0] * len(rows)
    for word in set(tokens(query)):
        df = sum(word in row for row in rows)
        weight = math.log1p((len(rows) - df + 0.5) / (df + 0.5))
        for i, row in enumerate(rows):
            freq = row[word]
            scores[i] += weight * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * lengths[i] / mean))
    return scores


@lru_cache(maxsize=2)
def encoder(directory):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    folder = Path(directory)
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.enable_truncation(max_length=256)
    tok.enable_padding(pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(folder / "model_quantized.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    return tok, session


def infer(directory, items, *, pool):
    import numpy as np

    tok, session = encoder(directory)
    outputs = []
    for start in range(0, len(items), 16):
        rows = tok.encode_batch(items[start:start + 16])
        mask = np.array([row.attention_mask for row in rows], dtype=np.int64)
        inputs = {"attention_mask": mask, "input_ids": np.array([row.ids for row in rows], dtype=np.int64),
                  "token_type_ids": np.array([row.type_ids for row in rows], dtype=np.int64)}
        out = session.run(None, {key.name: inputs[key.name] for key in session.get_inputs()})[0]
        if pool:
            out = (out * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True).clip(1)
            out /= np.linalg.norm(out, axis=1, keepdims=True).clip(1e-12)
        outputs.extend(out)
    return np.asarray(outputs)


def configured_mode():
    return "rerank" if os.environ.get("BIOVIDEO_RAG_MODELS") else "bm25"


def rank(query, documents, limit, *, mode=None):
    model_root = os.environ.get("BIOVIDEO_RAG_MODELS")
    mode = mode or configured_mode()
    try:
        from opentelemetry import trace
    except ImportError:
        span = nullcontext()
    else:
        span = trace.get_tracer(__name__).start_as_current_span("rag.rank", attributes={
            "rag.mode": mode, "rag.candidates": len(documents), "rag.limit": limit})
    with span:
        return _rank(query, documents, limit, mode, model_root)


def _rank(query, documents, limit, mode, model_root):
    if not documents or limit <= 0:
        return []
    scores = bm25(query, documents)
    lexical = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    if mode == "bm25":
        return lexical[:limit]
    if not model_root or mode not in {"dense", "fusion", "rerank"}:
        raise ValueError("Dense retrieval requires BIOVIDEO_RAG_MODELS and a supported mode.")
    vectors = infer(Path(model_root) / "all-MiniLM-L6-v2", [query, *documents], pool=True)
    dense = (vectors[1:] @ vectors[0]).argsort(kind="stable")[::-1].tolist()
    if mode == "dense":
        return dense[:limit]
    fused = Counter()
    depth = max(24, limit)
    for ordering in ([i for i in lexical if scores[i] > 0], dense):
        for position, i in enumerate(ordering[:depth], 1):
            fused[i] += 1 / (60 + position)
    shortlist = sorted(fused, key=fused.__getitem__, reverse=True)[:depth]
    if mode == "rerank":
        logits = infer(Path(model_root) / "ms-marco-MiniLM-L-6-v2",
                       [(query, documents[i]) for i in shortlist], pool=False).reshape(-1)
        shortlist = [shortlist[i] for i in logits.argsort(kind="stable")[::-1]]
    return shortlist[:limit]


def teaching_sources():
    """The offline evaluator and live retrieval share the same packaged excerpts."""
    return json.loads((Path(__file__).parent / "resources" / "teaching_sources.json").read_text(encoding="utf-8"))


def curated_sources(query, limit=6):
    rows = teaching_sources()
    documents = [" ".join([r["title"], *r["keywords"], r["text"]]) for r in rows]
    # One matching scientific term is required before shortlisting a curated excerpt.
    def mentions(row):
        words = set(tokens(query))
        return any(set(tokens(term)) <= words or (
            re.search(r"[\u3400-\u9fff]", term) and term in query) for term in row["keywords"] if term)
    candidates = [i for i, row in enumerate(rows) if mentions(row)]
    ordering = rank(query, [documents[i] for i in candidates], limit)
    sources = []
    for local in ordering:
        row = rows[candidates[local]]
        sources.append({"evidence_id": row["id"], "title": row["title"], "url": row["url"],
                        "author_or_institution": row["publisher"], "evidence_level": "CURATED_EXCERPT",
                        "source_type": "institutional_teaching_source", "status": "RETRIEVED",
                        "content_sha256": hashlib.sha256(row["text"].encode()).hexdigest(),
                        "passages": [{"location": row.get("location", row["id"]), "text": row["text"]}],
                        "curated_reference_figures": row.get("reference_figures", []), "figures": []})
    return sources
