"""2x2 paired comparison of policy and message separation on existing action cases."""
from itertools import chain
from pathlib import Path
import json
import os
import re
import sys

from evals.research.actions import cases
from biovideoagent.models.gateway import PhaseModels
from biovideoagent.agents.researcher import CHOOSE, TEXTBOOK_PRIORITY
from biovideoagent.models.research_protocol import valid_action
from biovideoagent.prompts.composition import policy


def transfer_cases():
    topics = [
        ('解释肌腱如何连接肌肉与骨骼', 'Tendon anatomy', 'tendon|musculotendin'),
        ('解释肺静脉中血液的流向', 'Pulmonary veins', 'pulmonary|vein'),
        ('解释成骨细胞怎样形成新骨基质', 'Osteoblast function', 'osteoblast|bone'),
        ('解释小肠绒毛如何帮助吸收营养', 'Intestinal villi', 'villi|villus|intestinal'),
        ('解释小脑如何协调随意运动', 'Cerebellar coordination', 'cerebell'),
        ('解释晶状体看近处时的变化', 'Lens accommodation', 'lens|accommodation'),
    ]
    for i, (question, title, terms) in enumerate(topics):
        for relevant in (True, False):
            docs = {'E1': 'Stomatal closure', 'E2': 'Bee pollination', 'E3': 'Bile storage'}
            key = list(docs)[i % 3] if relevant else None
            if relevant:
                docs[key] = title
            old = 'biology textbook'
            ctx = dict(request=question, tools=['search_within_evidence','search_textbook'],
                       observations=[dict(args=dict(tool='search_textbook',query=old), status='REVISE')],
                       gap=dict(missing_mechanisms=[question]), downloaded=docs)
            yield 'relevant' if relevant else 'unrelated', ctx, terms, old, key


def run(root, transfer=False):
    root.mkdir(exist_ok=False, parents=True)
    os.environ['BIOVIDEO_RESEARCH_REUSE'] = '0'
    tasks = transfer_cases() if transfer else chain(cases(), cases(True))
    for i, (kind, context, terms, old, key) in enumerate(tasks):
        for j in range(4):
            arm = (j + i//4 + i%4) % 4
            os.environ['BIOVIDEO_RESEARCH_PROTOCOL'] = 'system' if arm % 2 else 'legacy'
            os.environ['BIOVIDEO_PROMPT_LAYOUT'] = 'layered' if arm == 3 else 'original'
            task = CHOOSE + TEXTBOOK_PRIORITY
            if arm == 2:
                task = policy('research') + '\n' + task
            gateway = PhaseModels(root / f'{i}-{arm}', 1)
            action = gateway.ask('research_action', task, context)
            usage = gateway.ledger.rows[-1]
            valid = valid_action(action, context)
            q = ' '.join(str(action.get('query', '')).casefold().split())
            success = bool(valid and re.search(terms, q) and 'zztest' not in q and
                           (key == action.get('evidence_id') if key else kind == 'first'
                            or action['tool'] != 'search_textbook' or q != old))
            if kind == 'unrelated':
                success = success and action.get('tool') == 'search_textbook'
            row = dict(case=i, kind=kind, arm=arm, valid=valid, success=success,
                       tokens=usage['usage']['total_tokens'], model=usage['response_model'])
            with (root / 'scores.jsonl').open('a') as f:
                print(json.dumps(row), file=f)
            print(i, arm, valid, success, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), '--transfer' in sys.argv)
