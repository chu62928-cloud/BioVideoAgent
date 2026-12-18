"""Replay archived first-round evidence selections with the production selector."""
from pathlib import Path
import hashlib
import json
import os
from collections import Counter
from biology_expert.retrieval.sources import _select_passages


def read(path):
    return json.loads(path.read_text())


def audit(paths):
    root = os.environ['BIOVIDEO_RAG_MODELS']
    counts, seen, rows = Counter(), set(), []
    for filename in sorted(paths):
        d = Path(filename).parent
        counts['scanned'] += 1
        if not (d / 'storyboard.json').exists():
            counts['no_storyboard'] += 1
            continue
        try:
            request = read(d/'task.json')['request']
            step = read(d/'research_agent.json')['steps'][0]
            query = step['args']['query']
            index = {s['evidence_id']: s for s in read(d/'evidence.json')}
            pool = [index[k] for k in sorted({r['evidence_id'] for r in step['sources'] if r['accepted']})]
            expected = [(v['evidence_id'], v['passage']['text']) for v in read(Path(filename))['passages'].values()]
            if not pool or not expected or step['round'] != 0 or step['args']['tool']=='search_within_evidence':
                raise ValueError()
        except (FileNotFoundError, KeyError, ValueError, IndexError, TypeError):
            counts['unavailable'] += 1
            continue
        key = hashlib.sha256(json.dumps([request,query,[(s['evidence_id'],s['passages']) for s in pool]],sort_keys=True).encode()).hexdigest()
        if key in seen:
            counts['duplicate'] += 1
            continue
        seen.add(key)
        match = []
        for mode in ['bm25','rerank']:
            os.environ['BIOVIDEO_RAG_MODELS'] = root if mode=='rerank' else ''
            actual = _select_passages(pool,request,{},queries=[query])
            if [(s['evidence_id'],p['text']) for s,p in actual.values()] == expected:
                match.append(mode)
        outcome = '+'.join(match) or 'neither'
        counts[outcome] += 1
        rows.append(dict(path=str(d), request=request, key=key, outcome=outcome, n=len(expected)))
        print(len(rows),outcome,flush=True)
    return dict(counts=counts,rows=rows)


if __name__ == '__main__':
    import sys
    result = audit(Path(sys.argv[1]).read_text().splitlines())
    Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,indent=2))
