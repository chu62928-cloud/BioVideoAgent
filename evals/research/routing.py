"""Paired message-layout and conditional search experiment. One process per active request."""
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
import json
import os
import re
import sys

from .layout import cases, transfer_cases
from biovideoagent.agents.researcher import eligible_context, lookup_state, CHOOSE, TEXTBOOK_PRIORITY
from biovideoagent.models.gateway import PhaseModels
from biovideoagent.models.research_protocol import request_options, valid_action

ARMS = {'C':'action_inline','D':'layered','E':'action_task',
        'C+':'action_inline','D+':'layered','F':'action_task'}
STAGE = CHOOSE + TEXTBOOK_PRIORITY
TOPICS = [
    ('解释耳蜗如何感受声音','Cochlea and sound perception','cochle|hair cell|sound'),
    ('肾小球如何滤过血液','Glomerular filtration','glomerul|filtration'),
    ('红细胞如何运输氧气','Oxygen transport by red blood cells','oxygen|hemoglobin|haemoglobin'),
    ('根毛怎样帮助吸水','Water uptake by root hairs','root hair|absorp|uptake'),
    ('肌梭如何感知肌肉拉伸','Muscle spindles and stretch','spindle|stretch'),
    ('解释树突如何接收信号','Dendrites and synaptic input','dendrit|synap'),
]


def configure(arm):
    os.environ.update(BIOVIDEO_PROMPT_LAYOUT=ARMS['F' if arm=='G' else arm], BIOVIDEO_RESEARCH_GUARD=str(int(arm=='G')), BIOVIDEO_RESEARCH_PROTOCOL='system',
                      BIOVIDEO_RESEARCH_REUSE='0', BIOVIDEO_RESEARCH_LOOKUP_STATE='1',
                      BIOVIDEO_RESEARCH_CONDITIONAL=str(int(arm in ('C+','D+','F','G'))))


def scenarios():
    yield from chain(cases(), cases(True), transfer_cases())
    for rep in range(2):
        for i, (q, title, terms) in enumerate(TOPICS):
            for tried in (False, True):
                docs = dict(E1='Stomata', E2='Bone growth', E3='Blood pressure')
                key = list(docs)[(i+rep)%3]
                docs[key] = title
                gap = dict(missing_mechanisms=[q])
                old = 'introductory biology'
                steps = [dict(args=dict(tool='search_textbook', query=old), status='REVISE')]
                if tried:
                    steps.append(dict(args=dict(tool='search_within_evidence', evidence_id=key,
                                                query='basic structure'), status='REVISE',
                                      lookup_gap=gap, matches=['section 1']))
                ctx = dict(request=q, tools=['search_within_evidence','search_textbook'], observations=steps,
                           downloaded=docs, gap=gap, lookup_state=lookup_state(steps, gap, True))
                yield ('tried' if tried else 'untried'), ctx, terms, old, (None if tried else key)


def decision(job):
    base, i, arm, case = job
    kind, ctx, terms, old, key = case
    configure(arm)
    if arm == 'G':
        ctx = eligible_context(ctx)
    root = base/f'{i:02d}-{arm}'
    root.mkdir(exist_ok=False)
    model = PhaseModels(root, 1)
    act = model.ask('research_action', STAGE, ctx)
    valid = valid_action(act, ctx)
    q = ' '.join(str(act.get('query','')).casefold().split())
    route = valid and (act.get('evidence_id') == key if key else
                        kind=='rewrite' or act['tool']=='search_textbook')
    ok = bool(route and re.search(terms, q) and 'zztest' not in q and
              (kind=='first' or act['tool']!='search_textbook' or q!=old))
    spans = [v for vs in (act.get('lesson_scope') or {}).values() if isinstance(vs,list)
             for v in vs if isinstance(v,str) and v.strip()] if isinstance(act.get('lesson_scope'),dict) else []
    row = model.ledger.rows[-1]
    result = dict(i=i, arm=arm, kind=kind, request=ctx['request'], target=key, tool=act.get('tool'),
                  selected=act.get('evidence_id'), query=q, valid=valid, route=route, ok=ok,
                  marker='zztest' in q, scope=bool(spans), changed=any(v not in ctx['request'] for v in spans),
                  model=row['response_model'], tokens=row['usage']['total_tokens'])
    (root/'score.json').write_text(json.dumps(result,ensure_ascii=False))
    return i, arm


def run(base):
    base.mkdir(exist_ok=False)
    jobs = []
    for i, case in enumerate(scenarios()):
        arms = list(ARMS)
        k = (i+i//6) % len(arms)
        for arm in arms[k:]+arms[:k]:
            jobs.append((base,i,arm,case))
    with ProcessPoolExecutor(6) as pool:
        for start in range(0,len(jobs),24):
            for out in pool.map(decision,jobs[start:start+24]):
                print(*out, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
