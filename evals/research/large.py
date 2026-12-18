"""Stress-test known target retrieval with 96 additional archived distractors."""
import os, sys, hashlib,json,random
from pathlib import Path
from biology_expert.retrieval.passage_search import rank, infer
from biology_expert.retrieval.sources import _select_passages
base=Path(__file__).parent
pairs=[s.split('\t') for s in (base/'pairs.tsv').read_text().splitlines()]
texts=[s for row in pairs for s in row[2:]]
pool=set()
for f in sorted(Path(sys.argv[1]).read_text().splitlines()):
    d=Path(f).parent
    if (d/'storyboard.json').exists():
        for v in json.loads(Path(f).read_text())['passages'].values():
            text=v['passage']['text']
            if 150<=len(text)<=750:
                pool.add(text)
digest=lambda t: hashlib.sha256(t.encode()).hexdigest()
texts+=sorted(pool,key=digest)[:96]
assert len(texts)==120
idx=list(range(len(texts)))
random.Random(41).shuffle(idx)
docs=[texts[i] for i in idx]
output=[]
for n,(q,zh,*_) in enumerate(pairs):
    target=idx.index(n*2)
    row={}
    for mode in ('bm25','dense','fusion'):
        order=rank(q,docs,24,mode=mode)
        row[mode]=order.index(target)+1 if target in order else None
        scores=infer(Path(os.environ['BIOVIDEO_RAG_MODELS'])/'ms-marco-MiniLM-L-6-v2',
                     [(q,docs[i]) for i in order],pool=False).reshape(-1)
        reranked=[order[j] for j in scores.argsort(kind='stable')[::-1]]
        row[mode+'+rr']=reranked.index(target)+1 if target in reranked else None
        if mode=='fusion':
            assert reranked==rank(q,docs,24,mode='rerank')
    output.append(row)
print(json.dumps(dict(hashes=list(map(digest,docs)),rows=output)))
