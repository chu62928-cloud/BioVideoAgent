"""Validate and journal operations before committing tool side effects."""

import json

from jsonschema import ValidationError

from ..state import digest
from ..models.structured import OutputError, repair_context
from .tool_registry import scene_tool_blocks, validate_call, validate_result


class ToolExecutor:
    """Serialize state-bound tool calls, replaying only completed, reusable results."""

    def __init__(self, runner, tools):
        self.runner = runner
        self.tools = tools
        self.ledger = runner.ledger

    def invoke(self, sid, name, args):
        with self.ledger.lock:
            try:
                validate_call(sid, name, args)
            except OutputError as error:
                return {"ok": False, "error": str(error),
                        "format_repair": repair_context({"tool": name, "arguments": args}, error.issues)}
            except (KeyError, TypeError, ValidationError, ValueError) as error:
                return {"ok": False, "error": str(error)}
            blocked = scene_tool_blocks(json.loads(self.ledger.scene(sid)["draft"]),
                                        self.ledger.candidate(sid),
                                        requires_node=getattr(self.tools, "requires_node", False))
            if name in blocked:
                return {"ok": False, "error": blocked[name]}
            key = digest([sid, name, args, self.runner.state_key(sid)])
            db = self.ledger.db
            prior = db.execute("SELECT * FROM tool_invocations WHERE idempotency_key=?", (key,)).fetchone()
            if prior:
                if prior["status"] == "PLANNED":
                    return {"ok": False, "error": "IN_FLIGHT_RECONCILIATION_REQUIRED"}
                if prior["result_json"]:
                    result = json.loads(prior["result_json"])
                    if name != "inspect_scene_state" and result.get("verdict") != "SERVICE_INTERRUPTED":
                        return result
            with db:
                db.execute(
                    "INSERT OR REPLACE INTO tool_invocations VALUES(?,'PLANNED',NULL,unixepoch())", (key,)
                )
            try:
                with db:
                    result = self.tools.execute(sid, name, args)
                    # A malformed reply cannot prove the side effect did not occur.
                    # Keep the pending record for reconciliation.
                    validate_result(name, result)
                    db.execute(
                        "UPDATE tool_invocations SET status='COMPLETED',result_json=? WHERE idempotency_key=?",
                        (json.dumps(result), key),
                    )
            except (KeyError, ValueError) as error:
                result = {"ok": False, "error": str(error)}
                with db:
                    db.execute(
                        "UPDATE tool_invocations SET status='FAILED',result_json=? WHERE idempotency_key=?",
                        (json.dumps(result), key),
                    )
            self.ledger.snapshot(
                {"tool": name, "scene_id": sid, "key": key, "status": self.ledger.scene(sid)["status"]}
            )
            return result
