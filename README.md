# BioVideoAgent

**从教材证据到生物教学短片。** 输入一个教学问题，BioVideoAgent 检索教材、核对事实、规划分镜，再按镜头选择程序绘图或生成式视频。系统会检查实际画面，记录退修原因，并在通过逐镜审核、转场检查和整片复核后发布视频。

[浏览器演示](#浏览器演示) · [离线渲染](#离线示例) · [生成短课](#生成一节短课) · [批量制片](#批量制片与任务恢复) · [评测结果](#评测概览) · [复现评测](evals/README.md) · [系统架构](docs/ARCHITECTURE_HARNESS.md) · [运行指南](docs/usage.md)

## 一部短片怎样解释植物萎蔫

> 为什么植物周围的盐浓度升高后，叶片可能下垂？

![15 秒教学短片。叶片逐渐下垂，随后切换到水分跨膜净移动的粒子示意图。](docs/assets/osmosis.gif)

**0–5 秒看现象。** 万相根据审核过的首帧生成叶片逐渐下垂的画面。这里压缩了实际发生的时间。

**5–15 秒看机制。** 蓝点代表水，红菱形代表盐。留意第 10 秒左右，两颗蓝点沿相反方向穿过膜。整个镜头里，细胞内的蓝点从 24 个变为 20 个，箭头指向水的净流出方向。本例假定外侧水势更低，细胞失水后膨压下降。

这支 15 秒示例沿用[十题试测](docs/evaluation.md)中的植物素材，人工修订了文字、图例和两条粒子轨迹。两个镜头都通过了程序检查，修订片待独立复核。[修订记录](docs/quality.md) · [水势与膨压的教材背景](https://openstax.org/books/biology-ap-courses/pages/23-5-transport-of-water-and-solutes-in-plants)

## 浏览器演示

在 Linux 上克隆仓库后，用 Python 3.11 启动工作台。看示例无需模型密钥。

```bash
git clone https://github.com/chu62928-cloud/BioVideoAgent.git
cd BioVideoAgent
python3.11 -m web
```

打开 [本机工作台](http://127.0.0.1:8765/) 就能看到上方动画和教学解读。下图是接入六部历史成片后的工作台，可展开查看教材来源、制作过程和审核记录。[工作台说明](docs/web.md)介绍了历史任务回放和 Docker 部署。[批量制片](#批量制片与任务恢复)可用 FastAPI 和 Redis 并行处理多部短片。

![工作台中选择植物萎蔫的历史成片，右侧显示播放器、文件摘要和执行轨迹。](docs/assets/workbench.png)

## 智能体如何工作

![BioVideoAgent workflow. The researcher verifies textbook claims, the planner selects a renderer for each shot, and the producer combines generated footage with programmatic animation. The reviewer sends flagged shots back for revision and checks the full lesson with captions hidden and restored.](docs/assets/biovideo-pipeline.png)

| 角色 | 负责的决策 | 可检查的记录 |
| --- | --- | --- |
| [研究员](src/biovideoagent/agents/researcher.py) | 教材支持哪些事实？还需要补查什么？ | 引用原文、事实编号和核验结果 |
| [规划器](src/biovideoagent/agents/planner.py) | 学生必须看到哪些变化？每个镜头用程序绘制还是视频生成？ | 分镜、渲染方式和证据关联 |
| [制作智能体](src/biovideoagent/agents/producer.py) | 根据前镜末态、工具反馈和剩余预算，下一步是制作、送审还是返修？ | 工具调用、候选视频和返修记录 |
| [审核器](src/biovideoagent/agents/reviewer.py) | 实际画面中的主体、动作方向和时序是否符合分镜？ | 采样画面、运动测量和逐镜审核意见 |

[课程工作流](src/biovideoagent/workflows/lesson.py)组织查证、规划和整片交付。[镜头工作流](src/biovideoagent/workflows/scenes.py)按顺序推进分镜，校验制作智能体从 [7 个工具](src/biovideoagent/harness/tool_registry.py)中选出的操作，记录审核意见并安排局部返修。全部镜头通过后，系统检查跨镜衔接，再对[整片](src/biovideoagent/review/blind_fidelity.py)进行遮挡字幕和恢复字幕两轮复核。教师可通过 [LangGraph 复核入口](scripts/review_lesson.py)接受指定版本或提出退修。

从代码入手可先看[源码包导航](src/README.md)、[提示词分层实验](evals/research/PROMPTS.md)和[目录与调用关系](docs/ARCHITECTURE_HARNESS.md#从哪里开始读代码)。网页演示、制片接口和队列工作进程都在 [web/](web/)，[evals/](evals/) 集中存放评测方法、题单和可公开的结果。

### 智能体如何保留上下文与复用能力

- **工作记忆**保留当前镜头最近 4 条工具反馈。相邻镜头复用同一程序绘图插件时，后一个镜头可以继承前镜获批的配色和运动终值，并按自己的时长重新安排动作。
- **任务记忆**由 [SQLite 账本](src/biovideoagent/harness/ledger.py)持久化。它记录分镜、候选视频、工具调用和审核结论，供中断恢复和局部返修使用。
- **能力复用**依靠[渲染插件注册表](src/biovideoagent/harness/archetypes.py)。制作时只引入当前插件的输入规范、视觉约定和参数示例。遇到现有插件无法表达的动作，可从失败记录启动[离线插件生成与验证](src/biovideoagent/evolution/evolution.py)。

### 研究员怎样查证

研究员先查教材，随后根据缺失的证据选择已有资料或重新搜索。若刚查过的文档仍未补足同一缺口，且还有其他选择，系统会将该文档暂时移出下一轮候选。缺口改变后可以重新查阅。外部查询只有中文关键词时，系统会尝试改写为英文，额外请求计入原有文本预算。详见[条件检索与对照评测](evals/research/ROUTING.md)。

研究员默认用 BM25 对资料段落排序。为制片工作进程安装[检索依赖和模型](evals/retrieval/README.md)，并在启动前设置 `BIOVIDEO_RAG_MODELS`，即可启用关键词与向量混合召回、倒数排名融合和交叉编码器重排。可通过任务轨迹中的 `research_configuration` 核对实际配置。

[研究员评测](evals/research/RESULTS.md)在 120 个英文候选段落中比较了 6 种排序方案。12 道题中，BM25 有 5 道将目标段落排在首位，向量检索加重排有 10 道，混合检索加重排有 11 道。该指标衡量证据排序，成片审核结果见下表。[调用协议与复现方法](evals/research/)介绍了默认的分层提示词和参数校验，以及原生工具调用对照。

## 评测概览

[十题评测](docs/evaluation.md)覆盖 **10 个生物学主题、21 个计划镜头**。每题运行一次，目标时长 15 秒，文本模型调用上限为 75 次。

| 评测阶段 | 通过数 | 通过率 | 判定标准 |
| --- | ---: | ---: | --- |
| 程序检查 | 18 / 21 镜 | 85.7% | 至少一个候选通过解码、布局和运动等检查 |
| 视觉审核 | 13 / 21 镜 | 61.9% | 镜头通过程序检查并获视觉审核批准 |
| 整片发布 | 5 / 10 题 | 50.0% | 成片通过该版本的全部自动发布检查 |

**自动返修后，镜头获批率从 52.4% 提高到 61.9%。** 在同一批 21 个计划镜头中，首版有 11 个通过视觉审核。系统按审核意见局部重绘后，透析膜和眨眼两题各新增 1 个获批镜头。

<details>
<summary>回放与抽帧验证结果</summary>

- **回放验证**覆盖 6 部短片，均通过播放、跳转和文件校验。工作台可查阅 165 条执行记录。
- **抽帧验证**覆盖 7 部短片的 36 个时间窗和 8 个转场，189 组原帧与遮罩帧全部通过像素核验。

[查看验证方法与结果](docs/quality.md#验证范围)

</details>

[评测入口与复现方法](evals/README.md) · [逐题结果](docs/evaluation.md) · [评测题单](evals/datasets/bio_10_suite.json) · [运行评测](scripts/run_benchmark.py) · [学科准确性盲评方案](evals/video_quality/paired_review/)

## 离线示例

在 Linux 上用 Python 3.11、带 libx264 的 FFmpeg、ffprobe 和 DejaVu Sans 字体即可运行。示例使用 CPU，无需模型密钥。

```bash
# 在仓库根目录执行
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/diffusion.py
```

打开 `outputs/diffusion/scene.mp4` 查看 5 秒扩散动画。程序会从编码后的视频重新识别粒子，结果写入 `outputs/diffusion/l0.json`。预期输出为 `L0 PASS`，左半区粒子数从 12 降到 8，总数保持 16。重复运行时用 `--output` 指定新的空目录。

还可以用两个[离线示例](examples/)检查智能体的执行过程。

```bash
python examples/context_handoff.py     # 看下一镜继承了哪些视觉状态
python examples/tool_replay.py         # 重开账本，验证相同请求只执行一次
biovideo --request "Show a leaf moving." --duration 15 --output outputs/preview --dry-run
```

[示例源码](examples/diffusion.py)直接使用内置绘图模块，便于单独验证渲染和程序检查。完整短课还需要检索、规划和模型审核。

## 生成一节短课

在刚才的环境中先预览请求。以下命令只检查任务参数，不会提交模型请求。

```bash
python generate_biology_video.py \
  --request "Show how energy transfers from grass to a rabbit and then to a hawk in a food chain." \
  --duration 15 --budget 75 --output outputs/food-chain --dry-run
```

按[运行指南](docs/usage.md)配置 Linux 渲染沙箱、DeepSeek、千问和万相后，去掉 `--dry-run` 开始制片。支持 15–40 秒，默认使用英文标题、标签和字幕。正式运行会调用计费服务。

任务结束后查看 `result.json` 中的 `release_status` 和 `release_approved`。获批成片保存在任务目录的 `final_video.mp4`。中断恢复、教师复核、批量评测和测试命令都在[运行指南](docs/usage.md)中。

## 批量制片与任务恢复

同一台 Linux 主机可同时制作多部短片。[FastAPI](web/api.py) 接收任务并返回编号，[Redis 有序集合](web/worker.py)按提交时间分发编号，空闲工作进程从 [SQLite 任务表](web/jobs.py)读取参数。每个进程一次制作一部短片，片内仍按分镜顺序审核。

提交时可用 `Idempotency-Key` 防止重复创建任务。接口重启后，已启动的工作进程继续运行。Redis 重启后，工作进程从任务表重建队列。若模型调用缺少回执，系统暂停任务并提示核对，避免重复计费。

**先在本机体验只读接口**，无需启动 Redis 或配置模型密钥。

```bash
python -m pip install -r requirements-web.txt
python -m web.api --port 8765
```

打开[工作台](http://127.0.0.1:8765/)或查看 [OpenAPI 接口定义](http://127.0.0.1:8765/openapi.json)。要提交任务，按[多进程启动指南](docs/web.md#fastapi-与-redis-多进程模式)启动 Redis、接口和工作进程。[接口示例](docs/web.md#本机接口)覆盖提交、查询、取消和视频下载。

**调度基准**使用真实 Redis 和模拟制片命令。8 个客户端并发提交 16 个任务，每种配置运行 3 轮。两次测试中，Redis 双进程相对单进程的整批耗时中位数分别缩短 **52.4%**（7.00 → 3.33 秒）和 **46.3%**（12.55 → 6.74 秒）。这组数据衡量调度与进程开销，实际制片速度还取决于模型服务和渲染资源。

[三组对照与复现命令](docs/web.md#调度基准) · [逐轮数据](evals/results/web_queue_results.json) · [故障恢复测试](tests/web/test_web_api.py)

## 进一步阅读

- [分镜参考图的选择与核验](docs/参考图选用.md) · [视频审核设计依据](docs/视频审核设计依据.md)
- [段落检索实验](evals/retrieval/) · [时序证据实验](evals/references/) · [自然动作实验](evals/video_quality/teaching_motion/)
- [核心实现](src/biovideoagent/) · [测试用例](tests/)

## 上游项目与许可

本项目基于 Show Lab 的 [Code2Video](https://github.com/showlab/Code2Video/tree/637509294e936b231d220bb555cf74eeedcb9dfd) 扩展，沿用其教学规划、代码生成与渲染思路，增加生物教材取证、可测量的机制动画、逐镜返修与整片复核。感谢原作者的工作。

[Code2Video 论文](https://arxiv.org/abs/2510.01174) · [MIT 许可证](LICENSE)
