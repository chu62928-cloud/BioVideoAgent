"""Synthesize, verify, or promote a controlled Visual IR primitive."""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

from biology_expert.harness.archetypes import ArchetypeRegistry
from biology_expert.evolution.evolution import (TOTAL_REPAIR_LIMIT, PrimitiveArchitect, audit_core_primitives, audit_registry_governance,
                                               evolve_primitive, promote_primitive)
from biology_expert.evolution.evolution_gate import words
from biology_expert.models.gateway import PhaseModels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--gap",type=Path)
    action.add_argument("--promote")
    action.add_argument("--audit-core", nargs="?", const="*", help="Offline evidence audit, optionally for one core primitive")
    action.add_argument("--governance",action="store_true")
    parser.add_argument("--out",type=Path,help="New directory for synthesis ledger and logs")
    parser.add_argument("--topic",help="Topic entry in a multi-topic diagnostic")
    parser.add_argument("--runs",nargs="+",type=Path,default=[])
    parser.add_argument("--benchmarks",nargs="+",type=Path,default=[])
    parser.add_argument("--feedback",type=Path)
    parser.add_argument("--replaces")
    parser.add_argument("--sealed-terms-file", type=Path,
                        help="Keep listed holdout terms out of all model requests")
    parser.add_argument("--require-behavior", action="store_true",
                        help="Require all host checks for the declared visual capabilities")
    parser.add_argument("--architect-model", default=os.environ.get("DEEPSEEK_ARCHITECT_MODEL") or "deepseek-v4-pro",
                        help="DeepSeek model for offline synthesis and repair")
    args = parser.parse_args()
    if args.gap:
        if args.out is None:
            parser.error("--gap requires --out")
        args.out.mkdir(parents=True,exist_ok=False)
        models = PhaseModels(args.out,limit=TOTAL_REPAIR_LIMIT + 2)
        sealed = [term.strip() for term in args.sealed_terms_file.read_text().splitlines() if term.strip()] if args.sealed_terms_file else []
        seal = (re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(term) for term in sealed) + r")(?![A-Za-z0-9])", re.I)
                if sealed else None)

        def record(event, payload):
            with (args.out/"evolution.jsonl").open("a",encoding="utf-8") as stream:
                stream.write(json.dumps({"event":event,"payload":payload},ensure_ascii=False)+"\n")

        sealed_words = {value.lower() for value in sealed}

        def ask(purpose, instruction, context):
            if seal:
                instruction = seal.sub("[withheld]", instruction)
                context = json.loads(seal.sub("[withheld]", json.dumps(context, ensure_ascii=False)))
                if words(instruction + json.dumps(context, ensure_ascii=False)) & sealed_words:
                    raise ValueError("A restricted term survived prompt scrubbing")
            before = len(models.ledger.rows)
            try:
                override = {"architect_model": args.architect_model} if purpose == "primitive_synthesis" else {}
                return models.ask(purpose, instruction, context, **override)
            finally:
                for row in models.ledger.rows[before:]:
                    record("model_usage", {"call_id": row["call_id"], "purpose": purpose,
                                          "repair_for": (context.get("feedback") or {}).get("stage"),
                                          "usage": row.get("usage"),
                                          **{key: row[key] for key in ("architect_model", "requested_architect_model",
                                             "reasoning_tokens", "output_tokens", "answer_tokens") if key in row}})

        try:
            result = evolve_primitive(args.gap,PrimitiveArchitect(ask, require_behavior=args.require_behavior,
                                                                 require_visual_limits=True),
                                     topic=args.topic,log=record,
                                     feedback=args.feedback.read_text()[:12000] if args.feedback else None,
                                     replaces=args.replaces,verification_dir=args.out/"conformance")
        except ValueError as exc:
            record("failed",{"reason":str(exc)})
            raise
        (args.out/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    elif args.promote:
        result = promote_primitive(args.promote,args.runs)
    elif args.audit_core:
        result = audit_core_primitives(None if args.audit_core == "*" else args.audit_core)
    else:
        result = audit_registry_governance(ArchetypeRegistry(include_staging=False),args.benchmarks)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
