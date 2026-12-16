# 配对评测与教师盲标

两套流程使用相同题干、模型、目标时长、调用上限和自动路由。12 道独立新题覆盖自然动作、关系结构、状态变化各 4 道，共 6 对条件题。每题每流程独立运行 3 次，共 72 次。每轮打乱题序，同题同次的两套流程相邻，先后顺序用固定种子决定。题目和教师判据保留在服务器冻结目录。历史样例及开发回归单列。

基线 c709a82 从独立源码目录运行。计划器逐文件与该 Git 对象核对，也记录新流程源码内容指纹。同一指纹覆盖内联和外置的提示词。每次试验使用独立目录和全新的本地缓存，保留配置、调用台账、模型响应、候选视频及故障。服务方缓存可通过已有调用记录检查。

## 生成与检查计划

在服务器仓库根目录执行。冻结题单个条目包含 `id`、`category`、`title`、`request`、`request_zh`、`pair`、`condition`、`reference` 和 `check`。英文题干走制片入口，中文题干和资料用于教师标注。

~~~bash
EVAL="${BIOVIDEO_EVAL_DIR:?请指定独立的评测目录}"
TOOL="$PWD/evals/video_quality/paired_review"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$EVAL/tmp" XDG_CACHE_HOME="$EVAL/tmp/cache"
mkdir -p "$XDG_CACHE_HOME"

python "$TOOL/plan.py" plan \
  --suite "$EVAL/frozen_suite.json" --baseline "$EVAL/../baseline" \
  --intervention "$PWD" --deepseek "$DEEPSEEK_MODEL" --qwen "$QWEN_MODEL" \
  --work "$EVAL/online" --out "$EVAL/paired_plan.json" --commands "$EVAL/paired_commands.sh"
bash -n "$EVAL/paired_commands.sh"
head -n 3 "$EVAL/paired_commands.sh"
~~~

选择计划中任一任务编号，运行离线预览。工具校验冻结题单、流程源代码和匹配选项。

~~~bash
python "$TOOL/plan.py" run --plan "$EVAL/paired_plan.json" --job 已选任务编号
~~~

上线先用历史片复核已知问题，已确认的关键反例达到零放行再核价确认在线预算。参照[运行指南](../../../docs/usage.md)准备服务环境与沙箱账户，确认沙箱账户具备输出父目录的逐级通行权限。题单、媒体映射和账单继续限制读取权限。命令清单执行后逐条启动计费任务。已创建的任务目录会阻止同编号重复启动。服务中断和启动状态不明时保留原目录和账单，依原始状态汇总。

~~~bash
bash "$EVAL/paired_commands.sh"
~~~

每片目标 15 秒。文本请求上限 75 次，视觉审核上限 16 次，生图 6 次，图生视频 4 次。实际用量以台账和账单为准，纳入失败任务。在相同服务配置和相近时间段运行，以减少接口自动升级和瞬时负载的影响。

## 双人盲标及仲裁

下列命令生成两份浏览器可直接打开的页面。分别给两位具备生物背景的评审。他们各自看完视频，对科学事实、画面支持、关键顺序和误导程度逐项打分，填写证据时间及理由，导出 JSON。组织者保管原片和匿名编号的映射。

~~~bash
python "$TOOL/report.py" collect --plan "$EVAL/paired_plan.json" --out "$EVAL/records.json"
python "$TOOL/teacher.py" bundle --records "$EVAL/records.json" --out "$EVAL/blind"
python "$TOOL/teacher.py" arbitrate --mapping "$EVAL/blind/private_map.json" \
  --a "$EVAL/reviewer-a.json" --b "$EVAL/reviewer-b.json" --out "$EVAL/blind/arbiter.html"
~~~

第三人复核有分歧的影片，能看到两条匿名原意见。无分歧即使用一致意见。核心科学错误或足以造成核心误解的呈现记为严重错误。事实和画面均符合，顺序符合或不适用时记为合格，轻度措辞问题可保留。缺失、部分符合和证据不足的其他情况记为灰区，待仲裁单列。

## 结果与分母

~~~bash
python "$TOOL/report.py" dashboard --records "$EVAL/records.json" \
  --mapping "$EVAL/blind/private_map.json" --a "$EVAL/reviewer-a.json" --b "$EVAL/reviewer-b.json" \
  --c "$EVAL/arbiter.json" --out "$EVAL/scored"
~~~

尚未收到两份标注时省略 `--a`、`--b`、`--c`，待仲裁时只省略 `--c`。报告输出网页和机器可读文件，两者带有输入摘要对应关系。

- 自动交付和独立合格交付以全部启动任务为分母。独立合格要求自动交付且经教师判为合格。存在待定任务时，列出已确认数、待定数与分母，暂不计算最终比例和合格片单价。
- 错片放行和好片误拒以所有已知严重错片、所有已知合格片为分母，同时报其中自动复核未测占比。自动复核结论以候选片哈希绑定，和自动交付分开报告。
- 交付片严重错误以已完成人审的交付片为分母，并给出对全部交付的观测下限、人审覆盖和灰区。服务中断与未测单列。
- 按题报告三次均过、至少一次过及待定。每道题列出两流程各三次结果，并用同题同次的四格表汇总所有题。
- 时延按有记录任务计算中位数和最近秩第 95 百分位。模型传输重试来自调用台账。服务中断、费用和排队时延可通过 `collect --observations` 导入，其 JSON 数组每项含任务 `id`、证据 `source` 和已核实的 `service_interrupted`、`queue_seconds` 或 `cost_cny`。费用记录不足时显示账单覆盖及已核小计。全批成本可用时，每部成本为全批费用除以合格交付数。零合格片时保留总费用和交付数。

教师盲标衡量学科准确性与画面表达。学习成效需单独用能区分常见误解的问题评价。离线回归入口如下。

~~~bash
python -m pytest -q -p no:cacheprovider tests/evals/test_paired_review.py
~~~
