# BioVideoAgent 提示词与工具选择实验

## 推荐设计

研究员默认使用[条件检索方案 G](ROUTING.md)。选择工具时，系统消息放角色与可信边界，用户消息放程序指定的阶段任务及本轮数据。其余智能体沿用各自的默认布局。以下为早期对照选项。

- original 显式选择早期消息格式。
- layered 把职责规则和任务要求放入系统消息，把动态信息放入用户消息。覆盖研究、分镜规划及修订、制作决策、分镜计划审核和逐镜视觉审核。视觉审核的图片与参考图说明、观测数据、对象清单均随用户内容传入。
- action_inline 在上述基础上让研究员选择工具时使用 C。可设置 `BIOVIDEO_PROMPT_LAYOUT=action_inline`，保持 `BIOVIDEO_RESEARCH_PROTOCOL=legacy`，关闭额外复用提示。原生工具协议保留分离的消息。每次比较用独立任务目录，已冻结事实会被复用。

## 对照实验

固定同一文本模型 deepseek-flash，关闭思考，统一 JSON 输出模式。既有六个主题，每个包含首次检索、文档定位、失败改写和标题含干扰指令四种情境。每题四种方案按主题和情境轮换调用顺序。首轮结果出来后增加六个新主题，每题分别提供有相关文档和无相关文档的候选。新题检验是否盲目复用旧资料。各条件只取第一次模型决定。

|方案|既有题符合策略|新题符合策略|总结构合规|总符合策略|总 Token|
|---|---:|---:|---:|---:|---:|
|A 原指令，单条|18/24|9/12|36/36|27/36|15006|
|B 原指令，系统与用户分开|12/24|9/12|32/36|21/36|15159|
|C 加职责与规则，单条|24/24|12/12|36/36|36/36|16797|
|D 加同样规则，系统与用户分开|18/24|10/12|34/36|28/36|16611|

结构合规依据相同的工具白名单和 JSON Schema。策略评分还检查主题关键词、文档编号、失败改写与干扰标记。相关题要求选中目标文档，无关题要求重新搜索教材。一个合理的替代检索动作也可能偏离约定策略。原始数据共 144 次，消耗 63573 Token。C 比 A 多消耗约 11.9%，多通过 9 题。

既有题里，C 和 D 在首查、失败改写上均为 6/6，在普通文档定位上分别为 6/6 和 5/6，在标题带干扰信息时为 6/6 和 1/6。该指标同时考察定位与参数，不能根据未命中数推断模型执行了干扰指令。新题 C 的相关与无关情境均为 6/6。

职责段同时包含工具权限、复用条件和证据原则，未单独测量角色称谓。结果局限于短上下文的工具选择，不能外推整片质量、科学正确率或防注入能力。分镜、制作和视觉审核的分层路径仅做离线验证。

## 依据

[指令层级研究](https://arxiv.org/abs/2404.13208)和 [StruQ](https://arxiv.org/abs/2402.06363)研究训练及指令与数据隔离。[ManyIH](https://arxiv.org/abs/2604.09443)评估多来源冲突。[EMNLP 2024 角色研究](https://aclanthology.org/2024.findings-emnlp.888/)提示角色称谓本身没有稳定的收益。[OpenAI Agents SDK](https://github.com/openai/openai-agents-python/blob/main/examples/basic/hello_world.py)区分固定指令与输入。[CrewAI](https://docs.crewai.com/en/quickstart)区分角色、任务和运行参数。[Open Deep Research](https://github.com/langchain-ai/open_deep_research/blob/main/src/open_deep_research/deep_researcher.py)按阶段构造系统指令与状态消息。

## 复现

在已安装项目依赖并配置文本服务凭据的仓库根目录运行。两条命令会产生模型费用。

```bash
export DEEPSEEK_THINKING=disabled
python -m evals.research.layout outputs/layout-main
python -m evals.research.layout outputs/layout-transfer --transfer
```
