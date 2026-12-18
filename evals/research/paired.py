"""12 authored concepts with contrastive negatives. Column 3 is the positive."""
from pathlib import Path
import random, json, time, re
from biology_expert.retrieval.passage_search import rank

pairs = [s.split('\t') for s in Path(__file__).with_name('pairs.tsv').read_text().splitlines()]
docs = [s for row in pairs for s in row[2:]]
def words(s):
    return set(re.findall('[a-z]{4,}', s.lower()))

results = []
for seed in [41, 42, 43]:
    idx = list(range(len(docs)))
    random.Random(seed).shuffle(idx)
    texts = [docs[i] for i in idx]
    for n, pair in enumerate(pairs):
        for lang, q in zip(['en','zh'],pair):
            for mode in ['overlap','bm25','dense','fusion','rerank']:
                start = time.perf_counter()
                if mode == 'overlap':
                    order = sorted(range(len(texts)), key=lambda i: -len(words(q)&words(texts[i])))
                else:
                    order = rank(q,texts,len(texts),mode=mode)
                elapsed = time.perf_counter()-start
                results.append(dict(seed=seed, topic=n,lang=lang,mode=mode,
                                    rank=order.index(idx.index(2*n))+1, ms=elapsed*1000))
print(json.dumps(results))
