# BioVideoAgent

**从教材证据到生物教学短片。** 输入一个教学问题，BioVideoAgent 检索教材、核对事实、规划分镜，再按镜头选择程序绘图或生成式视频。系统会检查实际画面，记录退修原因，并在通过逐镜审核、转场检查和整片复核后发布视频。

[浏览器演示](#浏览器演示) · [离线渲染](#离线示例) · [生成短课](#生成一节短课) · [评测结果](#评测概览) · [系统架构](docs/ARCHITECTURE_HARNESS.md) · [运行指南](docs/usage.md)

## 一部短片怎样解释植物萎蔫

> 为什么植物周围的盐浓度升高后，叶片可能下垂？

![15 秒教学短片。叶片逐渐下垂，随后切换到水分跨膜净移动的粒子示意图。](docs/assets/osmosis.gif)

**0–5 秒看现象。** 万相根据审核过的首帧生成叶片逐渐下垂的画面。这里压缩了实际发生的时间。

**5–15 秒看机制。** 蓝点代表水，红菱形代表盐。留意第 10 秒左右，两颗蓝点沿相反方向穿过膜。整个镜头里，细胞内的蓝点从 24 个变为 20 个，箭头指向水的净流出方向。本例假定外侧水势更低，细胞失水后膨压下降。

这支 15 秒示例沿用[十题试测](docs/evaluation.md)中的植物素材，人工修订了文字、图例和两条粒子轨迹。两个镜头都通过了程序检查，修订片待独立复核。[修订记录](docs/quality.md) · [水势与膨压的教材背景](https://openstax.org/books/biology-ap-courses/pages/23-5-transport-of-water-and-solutes-in-plants)

## 浏览器演示

在 Linux 上克隆仓库后，用 Python 3.11 启动工作台。看示例无需模型密钥。

```bash
git clone https://github.com/chu62928-cloud/biovideo.git
cd biovideo
python3.11 web_demo.py
```

打开 [本机工作台](http://127.0.0.1:8765/) 就能看到上方动画和教学解读。下图是接入六部历史成片后的工作台，可展开查看教材来源、制作过程和审核记录。使用自己的任务目录或 Docker 时，见[工作台说明](docs/web.md)。

![工作台中选择植物萎蔫的历史成片，右侧显示播放器、文件摘要和执行轨迹。](docs/assets/workbench.png)

## 智能体如何工作

![BioVideoAgent workflow. The researcher verifies textbook claims, the planner selects a renderer for each shot, and the producer combines generated footage with programmatic animation. The reviewer sends flagged shots back for revision and checks the full lesson with captions hidden and restored.](docs/assets/biovideo-pipeline.png)

| 阶段 | 智能体要做的判断 | 可检查的记录 |
| --- | --- | --- |
| [查证](src/biology_expert/scene_evidence.py) | 教材原文支持哪些事实？证据不足时需要补查什么？ | 来源、原文摘录、事实编号 |
| [规划](src/biology_expert/visual_intent.py) | 学生必须看到哪些变化？哪些细节允许简化？ | 必须展示的事件、分镜和能力缺口 |
| [制作](src/biology_expert/harness/archetypes.py) | 关系图、孔径变化和粒子移动适合程序绘制，生物体的自然动作可交给视频模型 | 绘图参数、对象位置、视频候选 |
| [审核与返修](src/biology_expert/harness/runner.py) | 实际像素、标签和动作是否符合分镜？切换镜头时状态能否接上？ | 逐镜检查、返修记录、切点决定 |
| [整片复核](src/biology_expert/harness/blind_fidelity.py) | 遮去说明还能看到关键动作吗？带回字幕后，时间和方向与教材相符吗？ | 时间戳、判定理由、视频 SHA-256 |

主流程由 Python 编排，[SQLite 账本](src/biology_expert/harness/ledger.py)保存每个镜头的状态。退修时可以只重做有问题的镜头。发布后，教师可通过 [LangGraph 复核入口](review_lesson.py)对指定版本作出接受或退修决定。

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

[逐题结果](docs/evaluation.md) · [评测题单](benchmarks/bio_10_suite.json) · [运行评测](scripts/run_benchmark.py) · [学科准确性盲评方案](experiments/paired_review/)

## 离线示例

在 Linux 上用 Python 3.11、带 libx264 的 FFmpeg、ffprobe 和 DejaVu Sans 字体即可运行。示例使用 CPU，无需模型密钥。

```bash
# 在仓库根目录执行
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/requirements.txt
python examples/diffusion.py
```

打开 `outputs/diffusion/scene.mp4` 查看 5 秒扩散动画。程序会从编码后的视频重新识别粒子，结果写入 `outputs/diffusion/l0.json`。预期输出为 `L0 PASS`，左半区粒子数从 12 降到 8，总数保持 16。重复运行时用 `--output` 指定新的空目录。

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

## 进一步阅读

- [分镜参考图的选择与核验](docs/参考图选用.md) · [视频审核设计依据](docs/视频审核设计依据.md)
- [段落检索实验](experiments/evidence_retrieval/) · [时序证据实验](experiments/phase_references/) · [自然动作实验](experiments/teaching_motion/)
- [核心实现](src/biology_expert/) · [测试用例](tests/)

## 上游项目与许可

本项目基于 Show Lab 的 [Code2Video](https://github.com/showlab/Code2Video/tree/637509294e936b231d220bb555cf74eeedcb9dfd) 扩展，沿用其教学规划、代码生成与渲染思路，增加生物教材取证、可测量的机制动画、逐镜返修与整片复核。感谢原作者的工作。

[Code2Video 论文](https://arxiv.org/abs/2510.01174) · [MIT 许可证](LICENSE)
