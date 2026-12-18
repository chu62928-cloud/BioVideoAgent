# BioVideoAgent 评测

从仓库根目录执行命令。先用离线示例了解指标，再按需要准备制片环境和模型凭据。

## 离线复现

```bash
python -m evals.agent.lessons --list
python -m evals.retrieval.evaluate --lexical-only
python -m evals.references.compare_types
```

前一条命令验证[十题制片题单](datasets/bio_10_suite.json)并打印题目。后两条命令分别使用内置教材段落和固定图注池，整个过程不提交模型任务。检索指标描述给定候选集上的排序能力，视频质量需另行审核。

## 选择评测

| 研究问题 | 入口 | 数据与结果 |
| --- | --- | --- |
| 从教学题目到成片，哪些镜头和影片通过各级审核？ | [制片基准](agent/lessons.py) | [题单](datasets/bio_10_suite.json) · [历史逐题结果](../docs/evaluation.md) |
| 研究员如何选择工具并核验事实？ | [研究员实验](research/) | [排序、工具决策与事实审核结果](research/RESULTS.md) |
| 检索能否找到目标教材段落？ | [段落排序](retrieval/README.md) | 命中数、目标段落排名、平均倒数排名 |
| 参考图能否证明指定的结构或动作？ | [图像与时序证据](references/README.md) | [固定样本比较](references/compare_types.py) · [事件验收](references/event_acceptance.md) |
| 两套流程在相同题目上的表现有何差异？ | [配对评测与教师盲标](video_quality/paired_review/README.md) | 计划、评审记录、配对报告。完整跑批依赖独立冻结题集。 |
| 自然动作镜头如何随输入条件变化？ | [同首帧对照](video_quality/teaching_motion/README.md) | 教学目标、动作表现和连续性 |
| 修改后是否解决了原片中的问题？ | [候选镜头比较](video_quality/compare_control.py) | 需要两次制片产物和视觉审核服务 |
| 增加工作进程能否提高吞吐量？ | [队列对照](performance/benchmark_web.py) | [历史逐轮数据](results/web_queue_results.json) · [测试方法](../docs/web.md#调度基准) |

## 运行方式

- **正式制片**需要[完整制片环境](../docs/usage.md#完整制片)，会产生模型调用费用。使用 `python scripts/run_benchmark.py --list --topics food-chain` 可先确认题目，指定 `--out` 并去掉 `--list` 后再启动正式运行。
- **队列对照**使用真实 Redis 和模拟制片任务。安装服务和测试依赖后，在本机运行 `python -m pytest -s evals/performance/benchmark_web.py`。设置 `BIOVIDEO_QUEUE_REPORT` 可以保留逐轮结果。
- **开发回放**放在 [references/exploratory/](references/exploratory/)，依赖在线来源或历史任务，不参与默认离线回归。

新增评测时，请同时提供题目来源、判定条件与运行命令。将可公开的固定输入放在 `datasets/`，汇总结果放在 `results/`，新任务的原始响应、视频、凭据和运行日志保留在仓库之外。评测程序的自动化测试放在 [tests/evals/](../tests/evals/)。
