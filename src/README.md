# BioVideoAgent 源码导航

[biovideoagent/](biovideoagent/) 是唯一的主包。第一次读代码，建议从[课程工作流](biovideoagent/workflows/lesson.py)的 LessonRun.run 开始，沿着一个教学问题看四个智能体如何交接。

| 要看什么 | 从哪里开始 | 接着看什么 |
|---|---|---|
| 教材取证 | [研究员](biovideoagent/agents/researcher.py) | [资料检索](biovideoagent/retrieval/)与[科学约束](biovideoagent/science/) |
| 分镜与渲染选型 | [规划器](biovideoagent/agents/planner.py) | [规划规则](biovideoagent/planning/)和[渲染插件](biovideoagent/rendering/plugins/) |
| 逐镜生产 | [制作智能体](biovideoagent/agents/producer.py) | [镜头工作流](biovideoagent/workflows/scenes.py)、[工具执行与状态](biovideoagent/harness/)和[绘制与合成](biovideoagent/rendering/) |
| 质量审核 | [审核器](biovideoagent/agents/reviewer.py) | [画面测量、科学审核与退修](biovideoagent/review/) |

## 代码与资源放在哪里

每个模块就近维护运行时所需的资源。安装包包含[教材摘录与插图词表](biovideoagent/retrieval/resources/)、[事实和审核数据规范](biovideoagent/science/schemas/)以及[模型参考图](biovideoagent/models/clients/data/)。下载的教材、模型缓存和每次任务的中间产物由运行环境管理。

[渲染插件](biovideoagent/rendering/plugins/)提供内置的绘制和视频生成方法，[插件注册表](biovideoagent/harness/archetypes.py)负责选择可用能力。[生成插件目录](biovideoagent/evolution/primitives/)保存独立登记、按摘要检查的插件及其清单。

## 按修改目标找代码

- **调整模型请求**。从[提示词](biovideoagent/prompts/)看消息如何组装，再看[调用网关](biovideoagent/models/gateway.py)如何记账、缓存与重试。[模型客户端](biovideoagent/models/clients/)负责文本、图像与视频模型的底层通信。
- **扩展绘图能力**。[工具自进化](biovideoagent/evolution/)负责生成、静态检查和沙箱验证。[已登记插件](biovideoagent/evolution/primitives/)保留原有源码，加载时检查摘要。
- **研究独立的场景编译**。[科学场景模块](biovideoagent/science/scene/)包含场景图、状态转移和动画适配器，主制片流程无需加载。
- **维护旧流程**。[历史兼容目录](biovideoagent/legacy/)包含上游框架与适配器。命令行从[统一入口](biovideoagent/cli.py)选择流程。

## 导入路径迁移

| 旧路径 | 当前路径 |
|---|---|
| biology_expert | biovideoagent |
| scientific_scene | biovideoagent.science.scene |
| video_generation | biovideoagent.models.clients |
| code2video | biovideoagent.legacy.code2video |

更新源码后按[安装说明](../docs/usage.md#安装与入口)重新安装。命令行仍使用 biovideo。历史任务的文件名与数据格式保持不变。
