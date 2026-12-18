# 研究智能体的条件检索实验

研究员默认使用 G，无需设置环境变量。首次先查教材，然后根据未解决的证据缺口选择资料。若同一文档刚完成查阅且仍有其他选择，系统将其从下一轮候选中暂时移除。结构化缺口变化后可重新查阅。外部查询仅含中文关键词时，系统会请求一次英文改写，计入原有模型预算。

工具选择时，系统消息包含角色和行为边界，用户消息包含阶段任务和动态输入。资料筛选、事实起草与审核沿用 G 实验的分离消息。检查 research_configuration 事件可确认实际参数。此处不改变 BM25 或混合检索的选择。

## 实验分组

C 单条用户消息，D 角色与任务同在系统消息，E 仅角色在系统消息。C+、D+ 和 F 分别加入有明确适用条件的检索规则。G 在 F 上再加执行约束和按需翻译。单步决策评测直接评价首次动作，翻译仅在执行阶段触发。

生产环境不需要实验开关。显式设置 BIOVIDEO_PROMPT_LAYOUT 或 BIOVIDEO_RESEARCH_PROTOCOL 可复现旧模式。移除这两项及 BIOVIDEO_RESEARCH_CONDITIONAL、BIOVIDEO_RESEARCH_GUARD、BIOVIDEO_RESEARCH_LOOKUP_STATE 和 BIOVIDEO_RESEARCH_REUSE 可恢复默认。历史实验的比较组由评测脚本配置。

## 复现

在仓库根目录配置文本服务与 PYTHONPATH=src，使用新目录。完整运行会调用在线文本模型。固定资料实验采用内置英文资料的 BM25 索引，应取消 BIOVIDEO_RAG_MODELS。后两步是探索性分析，重放脚本仅适用于原失败动作仍存在的存档。

~~~sh
export DEEPSEEK_THINKING=disabled
python -m evals.research.routing "$RUN/actions"
python -m evals.research.routing_chain "$RUN/chain"
python -m evals.research.routing_guard "$RUN/guard"
python -m evals.research.routing_replay "$RUN"
~~~

每个子目录独立保存调用账本及 score.json。主试验 36 个旧场景按既有标准评估。新题按同一主题在未查、已查两个状态下均合规选对工具计分，六个主题各两轮，第二轮调整编号。扩展试验增加新缺口场景。完整任务每题最多两个新动作、八次文本调用，保留选源、事实起草、引用绑定和复核，外部工具统一在本地资料池检索。分别报告首次策略、预算内获批且引用目标原文的任务数与调用量。外部工具共用索引，不能由此估计网络质量或视频发布率。

此次实测中 F 在旧题通过 34/36，D 为 28/36。G 在新题两种状态都选对 11/12，F 为 4/12。八个固定资料任务中 C、D、E、G 各通过 8 个，F 通过 7 个。六个额外主题上 G 三种状态都选对 5/6，F 为 3/6。选择 G 主要基于减少连续重查。完整任务的样本较少，G 与 C、D、E 均为 8/8。
