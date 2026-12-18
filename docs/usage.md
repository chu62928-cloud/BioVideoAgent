# 运行 BioVideoAgent

[首页](../README.md) · [离线示例](#离线示例) · [完整制片](#完整制片) · [恢复任务](#恢复任务) · [教师复核](#教师复核) · [批量评测](#批量评测) · [离线测试](#离线测试)

所有命令都在仓库根目录执行。制片入口仍为 `generate_biology_video.py`。教材契约审计和教师复核入口分别移至 [scripts/audit_contract.py](../scripts/audit_contract.py) 和 [scripts/review_lesson.py](../scripts/review_lesson.py)。运行 `python3.11 -m web` 即可在[浏览器中播放样例](http://127.0.0.1:8765/)。[工作台说明](web.md)介绍如何回放已有任务、使用只读容器和启用实时队列。第一节演示在本机重新绘制动画。

## 安装与入口

在 Linux 和 Python 3.11 环境中，从源码根目录选择安装方式。

| 命令 | 可用功能 |
| --- | --- |
| `python -m pip install -e .` | 安装基础依赖和 `biovideo` 命令，支持离线预览与示例。 |
| `python -m pip install -e ".[web,review,test]"` | 额外安装网页服务、教师复核和测试依赖。 |

`biovideo`、`python -m biovideoagent` 与 `python generate_biology_video.py` 使用同一入口。旧的分组依赖文件仍可使用。工作台、评测与示例在源码目录中运行。完整制片还需安装下文所列的渲染环境、配置沙箱和模型凭据。

## 研究员默认行为

新制片任务与单独取证共用[研究智能体](../src/biovideoagent/agents/researcher.py)。默认启用条件检索、按证据缺口记录查阅状态、限制连续重查以及必要时的英文查询改写。已核验的事实表可在恢复时直接复用。其他三个智能体的默认消息布局保持原样。

检查运行轨迹中的 research_configuration。默认应显示 prompt_layout 为 action_task，protocol 为 system，conditional_action 和 guard 均为 true。旧实验若指定过 BIOVIDEO_PROMPT_LAYOUT 或 BIOVIDEO_RESEARCH_PROTOCOL，会沿用显式配置。切回默认时一并移除旧的研究员实验开关，重启工作进程。段落排序器单独配置，详见[研究员实验](../evals/research/ROUTING.md)。

## 离线示例

已验证的环境为 Linux、Python 3.11 和 CPU。系统需要安装 FFmpeg（带 libx264）、ffprobe 和 DejaVu Sans 字体。先确认可执行文件在当前环境中。

```bash
python3.11 --version
ffmpeg -hide_banner -encoders | grep libx264
ffprobe -version
fc-match 'DejaVu Sans'
```

创建独立环境，安装[示例依赖](../examples/requirements.txt)。安装后，渲染过程可以断网运行。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/requirements.txt
python examples/diffusion.py
```

打开 `outputs/diffusion/scene.mp4`。这个 5 秒示例将连续介质的左右两半作为计数区域。粒子可以向两个方向运动，箭头表示净移动方向。

[示例代码](../examples/diffusion.py)把内置参数交给生产绘图、字幕合成和程序检查模块。成功时终端显示 `L0 PASS`。在 `outputs/diffusion/l0.json` 中查找 `left_counts` 和 `total_counts`，可看到从成片采样帧识别出的粒子数。左半区从 12 个变为 8 个，总数为 16 个。复跑时换一个空目录。

```bash
python examples/diffusion.py --output outputs/diffusion-02
```

### 预览自选主题

下方命令只解析请求，打印的 JSON 应含 `"external_video_submission": false`。此步骤不访问模型，也不验证服务权限或渲染环境。

```bash
python generate_biology_video.py \
  --request "Show how energy transfers from grass to a rabbit and then to a hawk in a food chain." \
  --duration 15 --budget 75 --output outputs/food-chain --dry-run
```

## 完整制片

### 1. 准备 Linux 渲染环境

完整运行会访问教材站点和计费模型服务。部署在专用 Linux 环境上，除离线依赖外，还需要 Manim、Cairo、Pango、pkg-config，以及支持 Landlock、seccomp 和文件访问控制列表的系统。渲染器需要 `libacl.so.1` 和 `libseccomp.so.2`。

[沙箱启动器](../scripts/sandbox_exec.py)和[扩展绘图模块](../src/biovideoagent/evolution/evolved_runtime.py)当前使用固定根目录 `/root/autodl-tmp/code2biovideo`。默认部署将仓库、运行环境和任务目录放在该根目录下。启动器会调整渲染目录的属主和 `/root` 的访问控制列表，再以用户编号 62001 执行渲染。主机需要授予启动器相应权限，并允许这个用户逐级穿过任务的父目录。迁移主机时需同时核对上述两处路径。

在已配置好目录和权限的专用主机上，将下列依赖装入沙箱使用的 Python 3.11 环境。若该环境已经存在，跳过第一条创建命令。

```bash
python3.11 -m venv /root/autodl-tmp/code2biovideo/env
source /root/autodl-tmp/code2biovideo/env/bin/activate
python -m pip install -r examples/requirements.txt -r requirements-review.txt 'manim==0.19.0'
python -m pip check
export BIOVIDEO_SANDBOX="$PWD/scripts/sandbox_exec.py"
```

### 2. 配置模型

在启动进程的环境中设置下列变量。密钥由主机的环境管理工具注入。可对照[启动检查](../src/biovideoagent/workflows/preflight.py)、[模型调用](../src/biovideoagent/models/gateway.py)和[万相接口](../src/biovideoagent/rendering/plugins/wan_visual_engine.py)核验。

| 用途 | 环境变量 | 填写内容 |
| --- | --- | --- |
| 检索、事实整理、分镜与返修 | `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL` | DeepSeek 密钥、兼容接口地址、模型名 |
| 视觉审核 | `DASHSCOPE_API_KEY`、`QWEN_BASE_URL`、`QWEN_MODEL` | 百炼密钥、兼容接口地址、支持图像输入的千问模型 |
| 自然动作 | `WAN_WORKSPACE_ID` | 百炼北京地域业务空间 ID，使用上表同一百炼密钥 |

当前入口预检全部七个变量。独立整片复核指定 `qwen3.8-max`。万相适配器使用 `wan2.6-t2i` 和 `wan3.0-video`。请核对业务空间的可用模型。

### 3. 提交任务并检查结果

```bash
python generate_biology_video.py \
  --request "Show how energy transfers from grass to a rabbit and then to a hawk in a food chain." \
  --duration 15 --budget 75 --output outputs/food-chain
```

| 参数 | 作用 |
| --- | --- |
| `--duration` | 目标时长 15–40 秒，默认 30 秒 |
| `--budget` | 文本请求上限 1–150 次，默认 40 次。视觉审核和图像、视频生成另计 |
| `--render-strategy` | 默认 `auto`。另有 `grounded_schematic` 与 `natural_motion` |
| `--freeze-only` | 完成事实核验后停止，仍会调用模型。只检查参数用 `--dry-run` |
| `--output` | 新任务使用独立目录。续跑指定原目录 |

先查看任务目录的 `result.json`。当 `release_approved` 为 `true` 且 `release_status` 为 `VIDEO_APPROVED` 时，按 `video_path` 打开成片，通常为 `final_video.mp4`。

| 想了解什么 | 查看哪些文件 |
| --- | --- |
| 原始请求、核实的事实、分镜 | `task.json`、`fact_sheet.json`、`storyboard.json` |
| 哪个镜头被退修，做了哪些调整 | `trajectory.jsonl`、`harness_state.sqlite` 和逐镜目录 |
| 模型调用次数与用量 | `calls/model_calls.json` |
| 科学表述是否有教材依据 | `science_review/` 中按输入摘要保存的逐条记录，及 `result.json` 的失败说明 |
| 成片复核是否通过，哪个时间点有问题 | `blind_fidelity_report.json`，进入此阶段后生成 |

## 恢复任务

当状态为 `RESUMABLE` 时，查看最后的审核或调用记录，解决中断原因后再继续。程序从原任务的 `task.json` 继承请求和参数。

```bash
python generate_biology_video.py --output outputs/food-chain --resume
```

- `EVIDENCE_REVIEW_REQUIRED` 表示教材摘录未支持当前事件或分镜。按报告中的事件编号查找超出来源的范围、因果或顺序，修改教学要求或补充材料后新建任务。
- `EVIDENCE_FORMAT_REQUIRED` 表示检查表或核验回包缺项、引用错位。检查原始回包和状态编号。
- `EVIDENCE_UNMEASURED` 表示服务或预算中断了核验。检查调用记录和额度，恢复服务后续跑。
- 如果显示 `AMBIGUOUS_SUBMISSION`，先核对服务端任务记录，确认原请求是否已提交成功，避免重复计费。
- `CUT_REVIEW_REQUIRED` 表示需要检查相邻镜头的衔接。对照前一镜末帧和下一镜首帧，检查对象、位置与状态。
- `CAPABILITY_GAP` 表示当前绘图能力无法覆盖所要求的事件。查看缺失项，调整教学范围或补充绘图能力后再建新任务。

## 教师复核

[复核工具](../scripts/review_lesson.py)使用 [LangGraph 与 SQLite](../requirements-review.txt) 保存教师对具体视频的决定。先打开已自动获批的任务，读取视频路径和 SHA-256。

```bash
python scripts/review_lesson.py outputs/food-chain
```

首次打开会显示 `pending`。观看视频后，将输出中的 64 位摘要填入变量，选择下面的一种决定。

```bash
VIDEO_SHA='替换为上一步返回的摘要'
python scripts/review_lesson.py outputs/food-chain --sha256 "$VIDEO_SHA" --decision accept
```

如需退修，请说明需修改的镜头和原因。

```bash
python scripts/review_lesson.py outputs/food-chain --sha256 "$VIDEO_SHA" \
  --decision revise --note "请复核第二镜箭头的方向是否与能量流向一致。"
```

再次打开任务即可读取决定。记录保存在 `teacher_review.sqlite`。工作台校验相同摘要上的退修决定，退修后停止提供该片。

### 科学争议与修订

[两轮成片复核](blind_review.md)转交科学争议时，使用 `--dispute` 打开待审片。先核对输出中的视频，再填写其摘要。下面以一条时序问题为例。已有正式发布片的退修记录时，准备修订的命令省略 `--dispute`。

```bash
python scripts/review_lesson.py outputs/lesson --dispute
VIDEO_SHA='替换为待审片摘要'
python scripts/review_lesson.py outputs/lesson --dispute --sha256 "$VIDEO_SHA" \
  --decision revise --note "请区分初始状态与整个镜头内持续成立的条件。"
python scripts/review_lesson.py outputs/lesson --dispute --prepare-revision outputs/corrected
python generate_biology_video.py --output outputs/corrected --resume --dry-run
```

新目录用 `revision_source.json` 记录原始要求、原片摘要和意见。教师意见作为待核实的修改要求。去掉 `--dry-run` 会重新调用计费服务，依次取证、制作和审核。教师决定保存在原任务中，不会直接改变自动发布结果。

## 批量评测

[评测目录](../evals/README.md) 按目标列出复现命令。先用 `python scripts/run_benchmark.py --list` 校验题单，也可用 `python -m evals.retrieval.evaluate --lexical-only` 在离线环境对比两种检索策略。

具备完整制片环境后，可以用[评测脚本](../scripts/run_benchmark.py)对[固定题单](../evals/datasets/bio_10_suite.json)中的两题进行计费测试。

```bash
python scripts/run_benchmark.py --out outputs/pilot \
  --topics food-chain,pupil-response --duration 15 --budget 75
```

去掉 `--topics` 即运行全部十题。输出目录中包含 `benchmark_summary.json` 和 `benchmark_report.md`。再次使用同一目录会跳过已登记的题目，包括未获批的题目。比较不同代码版本时分别指定新的输出目录，保留题单摘要、代码版本和预算。[历史逐题结果](evaluation.md)

## 离线测试

在完整 Python 环境下安装 pytest。以下五个文件覆盖制作循环、跨镜处理、批量评测、整片复核与教师决定，可在不调用模型的情况下运行。新增科学核验、盲标和网页服务测试见[质量检查](quality.md)。

```bash
python -m pip install pytest
python -m pytest -q tests/workflow/test_harness_loop.py \
  tests/workflow/test_cross_scene_loop_and_gradient.py \
  tests/workflow/test_arch_hardening_and_benchmark.py \
  tests/review/test_blind_fidelity_and_anti_gaming.py \
  tests/review/test_review_cli.py
```
