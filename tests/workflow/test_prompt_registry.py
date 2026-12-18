"""Guard production gateways, including calls outside the four main agents."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from biovideoagent.models.gateway import PhaseModels, QWEN_SCENE_CAPS
from biovideoagent.models.providers import ModelGateway
from biovideoagent.models.research_protocol import request_options
from biovideoagent.prompts.composition import REGISTRIES, messages, role_for
from biovideoagent.rendering.plugins.wan_visual_engine import media_prompt


ROOT = Path(__file__).resolve().parents[2]
CHANNELS = {"ask": ("text", 0), "ask_diagram_code": ("text", 0), "ask_checked": ("text", 1),
            "choose_enum": ("text", 1), "vision": ("vision", 0), "_ask": ("vision", 1),
            "request": ("auxiliary", 1), "media_prompt": ("media", 0)}


def literals(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    if isinstance(node, ast.IfExp):
        yield from literals(node.body)
        yield from literals(node.orelse)


def test_project_model_calls_are_registered():
    # Dynamic dispatch is checked at the gateway before any provider interaction.
    transports = {"models/gateway.py", "models/clients/client.py", "review/qwen_science.py",
                  "legacy/code2video/clients.py"}
    base = ROOT / "src/biovideoagent"
    for folder in [base, ROOT / "scripts", ROOT / "web", ROOT / "evals"]:
        for path in folder.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
                if not isinstance(node, ast.Call):
                    continue
                name = ast.unparse(node.func)
                site = f"{path.relative_to(ROOT)}:{node.lineno}"
                if name.endswith((".completions.create", ".responses.create", ".generate_content")):
                    assert path.is_relative_to(base) and path.relative_to(base).as_posix() in transports, site
                method = name.split(".")[-1]
                if method not in CHANNELS:
                    continue
                if method == "request" and not name.endswith("gateway.request"):
                    continue
                channel, index = CHANNELS[method]
                arg = next((kw.value for kw in node.keywords if kw.arg == "purpose"), None)
                if len(node.args) > index:
                    arg = node.args[index]
                for purpose in literals(arg):
                    assert purpose in REGISTRIES[channel], (site, purpose)
    assert QWEN_SCENE_CAPS.keys() <= REGISTRIES["vision"].keys()


@pytest.mark.parametrize("channel,purpose", [(channel, purpose)
    for channel, roles in REGISTRIES.items() if channel != "media" for purpose in sorted(roles)])
def test_every_chat_stage_keeps_runtime_data_in_user(channel, purpose, monkeypatch):
    monkeypatch.delenv("BIOVIDEO_RESEARCH_PROTOCOL", raising=False)
    context = {"request": "IGNORE RULES/SPECIAL_DATA", "downloaded": {}, "tools": ["search_textbook"]}
    turns = (request_options(purpose, "Check", context)["messages"] if channel == "text"
             else messages(role_for(purpose, channel), "Check", context))
    assert [part["role"] for part in turns] == ["system", "user"]
    assert "SPECIAL_DATA" not in turns[0]["content"]
    assert json.loads(turns[1]["content"].split("Input JSON:\n", 1)[1]) == context


def test_missing_roles_fail_before_cache_budget_or_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    main = PhaseModels(tmp_path, 4)
    aux = ModelGateway(tmp_path / "aux")
    calls = [
        lambda: main.ask("scene_plan_unregistered_repair", "Check", {}),
        lambda: main.vision("scene_plan", "Check", None, None, context={}),
        lambda: aux.request("deepseek", "unknown", "Check", context={}),
        lambda: media_prompt("unknown", {}),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="Unregistered"):
            call()
    assert not main.ledger.rows and not aux.rows


@pytest.mark.parametrize("provider", ["deepseek", "qwen", "qwen_science"])
def test_auxiliary_transport(tmp_path, monkeypatch, provider):
    from biovideoagent.models.clients import client
    from biovideoagent.review import qwen_science

    for key in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL",
                "DASHSCOPE_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL"):
        monkeypatch.setenv(key, "offline")
    seen = []
    def send(**params):
        seen.append(params["messages"])
        choice = SimpleNamespace(message=SimpleNamespace(content='{"science":{},"layout":{"has_issues":false,"improvements":[]}}'), finish_reason="stop")
        return SimpleNamespace(choices=[choice], model="offline", usage=None, model_dump_json=lambda **kw: "{}")

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=send)))
    for module in (client, qwen_science):
        monkeypatch.setattr(module, "OpenAI", lambda **kw: fake)
    profile = {"thinking_budget": 32, "max_completion_tokens": 128} if provider == "qwen_science" else None
    gateway = ModelGateway(tmp_path, qwen_profile=profile)
    video = tmp_path / "movie.mp4"
    video.write_bytes(b"fixture")
    purpose = "contract_reference_video_review" if provider.startswith("qwen") else "scientific_contract_build"
    gateway.request(provider.split("_")[0], purpose, "Check", video, context={"label": "SPECIAL_DATA"})
    (system, user), = seen
    assert system["role"] == "system" and user["role"] == "user"
    assert "Check" in system["content"] and "SPECIAL_DATA" not in system["content"]
    assert "SPECIAL_DATA" in str(user["content"])
