# 研究员实验

默认采用[条件检索与执行约束](ROUTING.md)。研究智能体将角色规则与当前任务分开发送，使用 JSON Schema 校验工具参数。早期协议对照的[预设方案](PLAN.md)和[结果](RESULTS.md)保留用于复现。

从仓库根目录执行。配置项目依赖，另装 onnxruntime==1.32.0、tokenizers==0.21.4 和 numpy，模型目录布局与固定版本见 [段落评测](../retrieval/README.md)。历史文件列表为冻结的首轮记录绝对路径，每行一个。请在独立实验目录写入结果。

```bash
export X="${X:-$PWD/outputs/research-eval}"
mkdir -p "$X"
export PYTHONPATH="$PWD/src:$PWD"
export BIOVIDEO_RAG_MODELS="$X/models"
python evals/retrieval/evaluate.py > "$X/dev.json"
python evals/research/paired.py > "$X/paired.json"
# 下列两项需要自备历史记录，逐行将 fact_sheet_round_0.json 的绝对路径写入 "$X/paths"。
python evals/research/replay.py "$X/paths" "$X/audit.json"
python evals/research/large.py "$X/paths" > "$X/large.json"
```

以下命令调用付费文本模型，依赖已配置的环境变量，每次使用新目录。事实链的检索源使用冻结的项目资料。

```bash
unset BIOVIDEO_RAG_MODELS BIOVIDEO_RESEARCH_REUSE
export DEEPSEEK_THINKING=disabled
python evals/research/actions.py "$X/actions"
python evals/research/actions.py "$X/holdout" --holdout
python evals/research/chain.py "$X/chain"
```

[提示词分层与四组对照](PROMPTS.md)

研究智能体的消息布局、查阅状态和补充实验见[条件检索实验](ROUTING.md)。
