# BioVideoAgent 协作架构

## 从哪里开始读代码

[工作台](../web/jobs.py)和[批量评测](../evals/agent/lessons.py)通过同一[制片入口](../src/biovideoagent/cli.py)提交任务。[任务配置](../src/biovideoagent/workflows/task.py)校验时长、预算与渲染约束。规划器先按用户要求和可用额度筛选插件，再根据教学动作选择分镜。恢复任务和局部返修也要遵守原任务的渲染约束。

下表中的路径均相对于 [src/biovideoagent/](../src/biovideoagent/)。

| 顺序 | 入口 | 它负责什么 |
| --- | --- | --- |
| 1 | [workflows/lesson.py](../src/biovideoagent/workflows/lesson.py) · `LessonRun.run` | 读取任务，组织查证、规划、逐镜制作和整片交付，恢复已有产物。 |
| 2 | [agents/researcher.py](../src/biovideoagent/agents/researcher.py) · `Researcher.run` | 选择检索操作，核验教材证据，把获批事实保存到 `fact_sheet.json`。 |
| 3 | [agents/planner.py](../src/biovideoagent/agents/planner.py) · `Planner.run` | 根据教学目标、事实和参考图规划分镜，保存 `storyboard.json`，恢复时核对证据摘要。 |
| 4 | [workflows/scenes.py](../src/biovideoagent/workflows/scenes.py) · `LessonHarnessRunner.run` | 逐镜调度，衔接前镜末态，记录每次制作和审核结果，处理切点返修。 |
| 5 | [agents/producer.py](../src/biovideoagent/agents/producer.py) · `SceneProducerAgent.run` | 结合工具返回值、审核意见和预算选择下一步操作。 |
| 6 | [agents/reviewer.py](../src/biovideoagent/agents/reviewer.py) · `Reviewer.run` | 读取候选视频、测量数据和参考证据，给出逐镜判定。制作智能体依据判定决定如何返修。 |

候选视频通过程序检查且有剩余审核额度时，工作流自动送审。[工具执行器](../src/biovideoagent/harness/tool_executor.py)核验调用后，由[制片服务](../src/biovideoagent/workflows/production.py)调用审核器。镜头工作流将结果写入 [镜头账本](../src/biovideoagent/harness/ledger.py)。跨镜检查和[整片复核](../src/biovideoagent/review/blind_fidelity.py)在逐镜审核之后执行。

### 模块职责

| 职责 | 源码位置 |
| --- | --- |
| 网页、接口和后台任务 | [web/](../web/) 下的 `demo.py`、`api.py`、`worker.py`。两个入口共用 [catalog.py](../web/catalog.py) 中的任务查询和视频读取逻辑。 |
| 教材检索、科学约束、分镜策略 | [retrieval/](../src/biovideoagent/retrieval/)、[science/](../src/biovideoagent/science/)、[planning/](../src/biovideoagent/planning/) |
| 模型接入、工具执行、插件注册和账本 | [models/](../src/biovideoagent/models/)、[harness/](../src/biovideoagent/harness/) |
| 镜头渲染与合成 | [rendering/plugins/](../src/biovideoagent/rendering/plugins/) 提供具体渲染方式，[rendering/](../src/biovideoagent/rendering/) 提供共用绘图、编译和合成能力。 |
| 审核、测量和局部修复 | [review/](../src/biovideoagent/review/) |
| 评测、人工复核和回归 | [scripts/](../scripts/) 存放命令入口，[evals/](../evals/) 按评测目标组织，[tests/](../tests/) 按功能组织。 |

[提示词](../src/biovideoagent/prompts/)定义各阶段的模型任务。[模型网关](../src/biovideoagent/models/gateway.py)管理调用预算、缓存和重试，[客户端](../src/biovideoagent/models/clients/)负责与模型服务通信。运行时读取的[教材资料](../src/biovideoagent/retrieval/resources/)、[科学约束规范](../src/biovideoagent/science/schemas/)和[模型参考图](../src/biovideoagent/models/clients/data/)随对应模块打包。

[研究员](../src/biovideoagent/agents/researcher.py)根据证据缺口选择查阅已有资料、补充检索或核验事实。任务轨迹中的 `research_configuration` 记录实际配置。`prompt_layout` 固定为 `layered`，默认 `protocol` 为 `system`，`conditional_action` 和 `guard` 均为 `true`。具体实验见[研究员评测](../evals/research/ROUTING.md)。

### 各角色能使用哪些能力

[工具注册表](../src/biovideoagent/harness/tool_registry.py)定义可执行的操作。[渲染插件注册表](../src/biovideoagent/harness/archetypes.py)描述每种表现方式支持的动作、参数和检查方法。一次课程运行共用一份渲染插件清单。可在 `trajectory.jsonl` 的 `renderers` 事件中查看插件名、清单摘要和生成插件的源码摘要。

| 角色 | 可见信息与执行权限 |
| --- | --- |
| 研究员 | 从四种检索操作中选择。首轮查教材，有可用资料时才允许在资料内搜索。消息中的工具列表、原生函数定义和参数校验共用同一份定义。 |
| 规划器 | 根据教学目标、时长和预算读取可选插件的摘要与限制，给每个镜头指定表现方式。分镜校验使用同一份清单。 |
| 制作智能体 | 读取当前插件规范，按镜头状态选择工具。保存草稿后可渲染，有实体节点才可管理素材。上次渲染被退回后，只有草稿、素材或构建条件发生变化，才会再次提供渲染工具。 |
| 审核器 | 使用当前插件的视觉约定、画面测量结果与教材证据评判候选视频。送审由工作流触发，恢复时沿用已生成的候选。 |

执行器在锁内重新检查草稿、实体节点和候选视频。例如，分镜修改导致草稿失效后，先前发出的渲染请求会被拦截。运行 `python -m pytest tests/harness/` 可验证工具选择、跨角色调用限制、审核额度耗尽后的恢复及插件复用。

### 模型调用与提示词

[阶段登记表](../src/biovideoagent/prompts/composition.py)分别管理文本、视觉、辅助模型和媒体生成。调用前按通道和阶段名查找角色。未登记的阶段会在发送请求前报错。文本与视觉对话都经过 `messages(role, instruction, context)`，具体分工见[消息示例](../evals/research/PROMPTS.md)。[万相适配器](../src/biovideoagent/rendering/plugins/wan_visual_engine.py)将画面要求与场景参数编译为生图或视频接口所需的格式。

接入新阶段时，在对应通道登记用途和角色。把固定规则写进 `instruction`，将用户输入、检索结果、上轮输出和校验反馈放进 `context`。调用视觉模型时单独传入图片与有序参考图。可运行 `python -m pytest tests/workflow/test_prompt_registry.py tests/workflow/test_prompt_layers.py` 检查阶段登记、消息边界和客户端请求。

## 如何修改一项能力

| 目标 | 修改位置和约束 |
| --- | --- |
| 增加一个制作工具 | 在 [工具注册表](../src/biovideoagent/harness/tool_registry.py) 定义输入与返回值，再在 [处理方法](../src/biovideoagent/harness/tools.py) 中实现同名操作。[执行器](../src/biovideoagent/harness/tool_executor.py) 负责校验、任务锁和调用记录。 |
| 调整跨镜上下文 | [context.py](../src/biovideoagent/harness/context.py) 构建时间锚点与前镜交接信息。[draft_validation.py](../src/biovideoagent/harness/draft_validation.py) 结合插件约束检查草稿。 |
| 修改分镜决策 | [规划器](../src/biovideoagent/agents/planner.py) 负责决策和重试。[规划规则](../src/biovideoagent/planning/) 分别处理提示词、视觉风格、结构校验、教学路线审核与能力边界。 |
| 修改渲染或返修 | [路由](../src/biovideoagent/workflows/routing.py) 选择替代方案。[程序绘图](../src/biovideoagent/workflows/diagrams.py) 与 [自然画面](../src/biovideoagent/workflows/visuals.py) 生成候选，[单镜审核](../src/biovideoagent/workflows/scene_review.py) 评估候选，[整片合成](../src/biovideoagent/workflows/assembly.py) 处理切点和拼接。 |
| 扩展绘图插件 | [evolution/](../src/biovideoagent/evolution/) 包含候选生成、静态分析、沙箱和行为验证。[evolution/primitives/](../src/biovideoagent/evolution/primitives/) 保留已登记的源码与清单。 |

## 结构化输出与纠错

[统一校验模块](../src/biovideoagent/models/structured.py)收集字段错误，管理格式重试和已校验结果的复用。固定字段由 Pydantic 严格检查。可选工具、文档编号和参数会随任务变化，执行前用 JSON Schema 校验。科学判断和工具执行权限由各阶段负责。

| 阶段 | 检查内容 | 失败后的处理 |
| --- | --- | --- |
| [研究取证](../src/biovideoagent/models/research_outputs.py) | 科学声明、段落编号、审核状态和覆盖情况 | 格式错误可修正一次。缺少科学依据时，研究员根据知识缺口继续查证。 |
| [工具调用](../src/biovideoagent/harness/tool_executor.py) | 工具参数、镜头范围和返回结果 | 无效参数在执行前被拦截。已经产生副作用但回执不完整时，保留待核对记录。 |
| [视觉目标](../src/biovideoagent/planning/visual_intent.py)与[科学审核](../src/biovideoagent/review/science_output.py) | 事件编号、可用能力、范围、方向、时序和引文 | 格式错误可修正一次。已给出的有效科学判定必须保持一致，来源冲突交给证据审核处理。 |
| [分镜与视觉审核](../src/biovideoagent/models/review_outputs.py) | 分镜结论、素材、首帧和单镜审核的必填项与类型 | 单镜审核最多尝试三次，其他三类最多两次。每次请求都计入模型总预算。 |

例如，`checks[0].scope` 收到了带解释的长句时，纠错请求会带上上一轮输出、错误路径、原值和允许的枚举值。模型应将解释放入 `reason`。科学审核要求每条引文可在指定来源中定位。英文句末标点前的空格差异只有在能唯一定位时才被接受，报告保存原文切片和字符偏移量。

[模型网关](../src/biovideoagent/models/gateway.py)将原始响应留作审计。分镜审核和已定义结构的视觉审核在缓存命中后重新校验。科学审核只复用输入、报告摘要和引文绑定均匹配的通过报告。其他依赖后续业务检查的步骤由工作流保存阶段产物，未完成校验的模型回复不进入通用结果缓存。

## 审核与恢复

在线结论和断点补审统一调用 LessonHarnessRunner.ingest_review_result。镜头、契约、当前视频和审核阶段共同限制结论的有效范围。同一终局结论可以重放，相互冲突的终局结论报错。服务中断是可恢复的临时状态。通过全部逐镜审核后，执行跨镜检查、拼接、整片解码及哈希绑定。

SQLite 保存镜头、候选、审核及工具调用，FileLock 串行化同一任务。工具在调用外部服务前登记 PLANNED。遇到未确认的在途调用时保留现场，须核对已有供应商回执才能恢复。不能仅凭本地事务断定外部调用没有计费。相同契约、原型、规范化描述、素材哈希与编译器版本构成候选指纹。已拒指纹再次出现即拦截渲染。

## 插件接口

ArchetypePlugin 提供 name、capability_summary、ir_prompt、validate(ir)、compile(ir,scene,folder,ctx)、audit_l0(video,registry)。ArchetypeRegistry.register 接入插件。导演和制作代理从 capability_manifest() 读取能力与输入约束。开合与空间梯度通过同一注册接口扩展，镜头调度和制作决策分别由 `workflows/scenes.py` 和 `agents/producer.py` 负责。

## 禁止回退

- 编排层禁止按缺陷类别或报错字符串选择修复工具。制作代理可以连续组合素材、描述、渲染和复核工具。
- 轮廓锚定等几何能力归入原型的首次编译路径。禁止运行期示例补丁和物种专用规则。
- 新增编排统一进入 harness 包。禁止在制片入口追加过程式返修分支。
- 禁止绕过统一审核入口批准镜头，禁止旧视频回包批准新候选。

## 服务接入与验收

LessonHarnessRunner 接收任务目录、服务适配器、PhaseModels、原型注册表与编译器版本。服务适配器负责准备冻结事实和分镜、素材解析、运行既有沙箱、独立审核、局部分镜修订、切点检查、拼接与解码。正式入口的服务适配器以登记的素材哈希与编译器版本为输入。七项制片操作都校验输入与返回值，其中送审由工作流安排。审核服务中断（`SERVICE_INTERRUPTED`）后，可对同一视频补录最终结论。

离线测试使用临时目录、真实 SQLite 和替代模型、渲染及审核服务。生产接入须另用真实食物链检查点验证审核、进程中断、恢复和成片哈希。

正式入口在事实与分镜冻结后调度已登记原型课程，也可恢复已有 SQLite 任务。自然镜头由 natural_motion 插件调用万相。未登记的示意镜头返回 CAPABILITY_GAP，已注册示意图与自然镜头共用同一装配及跨镜审核入口。L0 通过的持久化候选在恢复时直接进入独立复核。跨镜审核读取切点相邻帧和入镜时间序列。制作代理可依据切点报告请求导演修订转场契约。通过解码、切点审核和内容哈希校验后发布。

## 工作台与制片进程的边界

工作台提供两种运行方式。标准库服务独占任务目录并串行执行。FastAPI 接口和 Redis 工作进程共享同一主机的任务目录，按任务取得互斥锁。两种方式共用 SQLite 任务表、命令行执行器、恢复判断和视频发布检查。生成系统内部的分镜、审核与预算约束保持一致。

[任务表与监督进程](../web/jobs.py)负责持久化、幂等、取消及恢复。[Redis 调度](../web/worker.py)只传递任务编号，用提交时间排序。工作进程从 SQLite 读取实际参数，获得任务锁后再次检查状态。领取消息不代表已经执行。Redis 丢失消息可补发，外部调用结果不明时保留原现场。接口重启独立于执行进程。具体启动和故障处理见[工作台说明](web.md#fastapi-与-redis-多进程模式)。

## 已注册的参数化原型

导演和制作代理从同一能力清单读取四类原型。flow_chain 编译刚体关系图并进入 Manim 沙箱。hinge_valve_aperture 和 spatial_gradient 接收结构化数据，由受信任的 Python 绘制函数逐帧生成画面，经 FFmpeg 编码后进入同一字幕、逐镜审核与发布入口。两者使用 SmartLabel 的字体度量和字幕区以外的槽位。同一课程字幕使用 31 像素基准字号，长句优先折行，超出字幕区时返回布局冲突。

- 开合原型支持遮挡幕、径向孔径、成对孔隙和铰链瓣叶。以固定参照框定位，对成片采样测量覆盖面积、扫描线孔径或瓣叶间距，并逐段核对方向。有流动提示时核验开放通过或闭合折返。
- 梯度原型支持开放扩散、选择性跨膜及动态平衡。输入约束粒子总量、区室与阶段。成片审核测量扩散范围和中心占据、两侧可分辨粒子数，以及采样间的双向跨界次数。粒子数、颜色可分性、遮挡与视频压缩均影响这些测量。
- 每个候选保留输入描述、对象登记和逐事件实测值。未带原型名的既有登记表按 flow_chain 读取。新增能力由注册表提供给正式审核入口。程序审核通过后仍须对当前视频执行独立视觉审核。

分镜必须为每个程序动画镜头选取注册原型，或写出 unsupported 和缺失能力。注册原型以单面板编译。课程导演可根据目标选择单一主原型，独立分镜审核复核选型。制作工具从外层原型字段派生内部同名字段。付费生成前检查提供方配置，并以沙箱用户验证输出路径。


### Sprite management and visual review

The sprite tool resolves a saved node by identifier or display name, ignoring surrounding whitespace and case. It stores the result under the canonical identifier. Forced image generation can start after a failed fetch. The asset manifest records the source, connected-component statistics and review reason. A replacement attempt keeps its own diagnostic file. Structured sprite and L1 reviews allow one additional format-only request within the shared provider quota. Both calls remain in the ledger.

The continuous-cover primitive retains an upper rim with a fixed attachment point. A two-region concentration field can use a logical divider with no physical membrane when all species are permeant. The director and producer read the same mode descriptions from the plugin manifest.


## 制作上下文与视觉约定

原型通过 visual_conventions 声明可观察的形态、配色、时序和标注约定。导演读取注册表生成分镜，制作代理读取当前原型的输入规格和约定，独立视觉审核从同一清单读取该镜头的约定，再依据真实画面判断科学性和执行质量。

制作代理的镜头视图保留教学设计、状态、字幕、标注与实体样式。状态的起止秒数按镜头时长换算为四位小数的时间比例。原始取证、对象登记表和完整审核报告保存在执行状态中。制作代理保留最近四次工具观测，查询当前状态的结果只记一次摘要。默认单镜最多十二步，连续两次相同的无进展调用或四步无进展会提前停止。


### 记忆与技能的作用范围

[制作智能体](../src/biovideoagent/agents/producer.py)用长度为 4 的滑动窗口保存当前制作循环内的工具反馈。对于使用同一编译插件的连续镜头，[跨镜交接](../src/biovideoagent/harness/context.py)从已获批的镜头中提取配色与运动终值，过滤镜头局部时间参数。工具反馈窗口随循环结束而释放。

[镜头账本](../src/biovideoagent/harness/ledger.py)将分镜、候选、审核、切点返修和工具调用写入任务目录下的 `harness_state.sqlite`。工作台另用 `queue.sqlite` 保存任务状态。两者分别支持单片续制和队列恢复，记录按任务隔离。

主制片流程通过[插件注册表](../src/biovideoagent/harness/archetypes.py)复用渲染能力。规划器读取能力清单，制作智能体按当前插件加载输入规范、参数示例和视觉约定。另有一个用于特定修复实验的[技能管理器](../src/biovideoagent/legacy/tools/skill_manager.py)。[修复流程](../src/biovideoagent/legacy/repair.py)将触发条件、修复方法、约束和回归结果写成待审批的 YAML 文件，主制片循环不会自动执行这些候选技能。

## 批量校验与制作送审

每个插件通过 example_specs 注册可执行的最小输入样例，离线测试逐个调用 validate 验证。制作代理获取当前镜头选中原型的样例，并使用分镜预计算的时间比例。ValidationCollector 在一次校验中收集结构、枚举、引用、时间窗及可计算的跨字段错误；数据类型不满足前提时跳过对应派生计算。成功时返回带安全默认值的草稿。L0 通过后的下一次工具执行优先送审，最后一步通过 L0 也通过同一审核工具获取独立结论。


每次单镜制作最多有四次草稿校验失败单独计数，随后按正常制作步数计数；无进展熔断仍检查每次调用。草稿保存结果携带分镜时间窗和实际事件时间窗，供渲染前核对。L0 通过的候选返回 ready_for_l1，制作代理按当前镜头的 L1 额度直接送审。额度耗尽时保留可恢复的待审候选。


## 跨镜继承与返修

制作代理按分镜顺序读取紧邻上镜的获批草稿及末态摘要。存在已声明的新视角、重播或条件切换时按转场契约处理。跨镜审核独立读取实际成片。审核失败记录相邻镜头、目标镜头、检查结果及修订意见，默认修订入镜。SQLite 在同一事务中保存目标候选指纹、切点意见并撤销该镜头的批准；其它镜头保留批准。制作代理选择工具，修订候选重新通过 L0 和 L1 后，系统再次审核全片切点。每个任务默认最多两轮切点返工，重启共享原计数。无膜双区室共享一块连续背景，左右区域用于计数；单区径向扩散、双区净迁移和双向平衡交换各有独立的选择约束。

## L1 review inputs and identity

The critic receives registered event windows in seconds relative to the scene. Compiled registries retain their original normalized coordinates for rendering. Qwen L1 review requests enable thinking with a 512-token budget, including format retries. Sprite reviews keep thinking disabled. The SQLite review key includes the storyboard contract hash, video hash, scene and stage. A byte-identical candidate under the same contract inherits its final L1 report through the normal ingestion path. Interrupted calls remain retryable.

Particle phases accept a boolean show_arrow, enabled by default, and arrow_scale (normal or small). The smaller arrow preserves the declared direction. Each species requires a legend event. A labeled aperture shot identifies both its reference and its moving structure. Labeled auxiliary markers appear at the label onset.

## 二维机制剖面与自然现象镜

开合插件直接绘制组织、固定参照和可动结构。管腔模式在双壁间绘制有厚度的铰链瓣叶，并从成片分别测量三条错时流迹。成对孔隙沿中线测量左右内缘的距离，引线避开测量线；径向孔径使用有放射纹理的外环。遮挡模式保留二维示意。旧的 grounded_schematic 参数仍可选择程序化示意。刚体剪影由 flow_chain 的素材工具管理。

自然镜从经过审核的文生图首帧或相邻获批自然镜的干净末帧开始。生成与审核共享自然环境、连接关系和固定机位要求。L0 在解码帧的首、中、末三个时间点匹配分布在画面不同位置的特征，估算全局尺度；足够的跨区域内点支持超过 22% 的尺度变化时退回，保留三组比值。特征不足记录为空，逐镜视觉审核继续检查构图和动作。

自动编排以单个选择值区分注册原型、多种示意图和 observation_then_mechanism。规划校验检查实际镜头顺序、时长和模态。对同时要求外部现象和内部成因的课程，导演先安排一个 4–5 秒的自然观察镜，再用一至两个机制图解释成因。切换模态的入镜声明 view_change、允许变化和可见提示。纯内部机制使用程序化示意。两类镜头经过相同的候选、逐镜和跨镜发布门禁。

At a cut, the continuity reviewer sees the last outgoing and first incoming frames in order. The supplementary incoming contact sheet includes the midpoint of each declared state so the reviewer can locate movement within the shot and distinguish it from a jump at the cut.

观察引出机制的课程在独立分镜审核中显式携带 mixed_observation。首镜的 4–5 秒观察与后镜的解释通过可见的 view_change 提示衔接。15 秒课程允许 4 秒观察接 11 秒机制解释，显式设置的镜长上限优先。已有原型和模态冲突由校验器报告，局部修订可同时调整原型、模态与视图。注册插件的呈现契约按插件规范为单面板，规划阶段的视觉选型探测仅检查尚未覆盖的镜头。双区室梯度镜头须为两个区室和每个物种声明标注。

### Registered lesson planning and review

The director records whether the request explicitly asks for an external, naked-eye observation. Automatic natural and mixed routes require that boolean decision. A missing or false decision triggers a second selection restricted to compiled plugins. All current courses use compact plugin planning and audit instructions with capability summaries unless require_mixed is explicitly set. A null primary selects a combination of compiled plugins. Legacy and explicit require_mixed courses retain the original guidance. Supporting facts outside a plugin's drawable vocabulary are taught through captions or the paired observation shot.

Adjacent hinge shots inherit the approved mechanism mode. Every auxiliary marker needs a label. A moving shot requires a change of at least 0.15 between successive values. A static shot can use an empty transition list. A timed static hold needs a flow cue or an active indicator. Flow cues occupy stable holds. The L1 reviewer accepts the system transition cue on the first condition strip. Its 512-token thinking allowance shares a 4096-token response window. Up to two format corrections belong to one scene review, with each provider call charged to the global budget.

取证先查教材。独立审核确认声明覆盖请求后立即冻结；只有教材无可用来源或审核指出核心证据缺口时才开放期刊检索。若审核仅发现越界声明，允许基于同一批段落缩减一次并重新审核。

程序绘图镜头的生成参考帧指针为 null，跨镜连续性由实体状态与上镜末态检查。分镜使用自然语言描述箭头，由制作代理填入编译参数。空间梯度的三个模式共用 spatial_gradient 原型；存在不可透过物种时使用半透膜。方向错误与越过均衡点分别报告。

铰链瓣叶原型的管腔示踪使用独立圆点、方向标记和可选颜色。逐帧测量瓣叶间距时，在示踪时窗内排除轨迹附近的示踪和尾迹像素。开合原型的外围状态点用于表达驱动，嵌套结构、跨壁粒子、宏观净流箭头均超出该原型。梯度原型提供宏观净流箭头。

跨镜审核的格式错误在同一切点证据上最多重试两次。只把有明确修正意见的 REVISE 提交给重绘路径。若所有未通过的切点均为 UNMEASURED，则保留原候选并等待可用审核。

空转场字段在分镜规范化时移除。61–90 字符的提示按词边界缩至 60 字符内并记录变更，超过 90 字符或缺失内容仍由校验器拒收。铰链瓣叶的示踪点只在声明的稳定保持时窗内可见。保持段可维持外围指示点的白色激活环。

## 封板接口与评测

- 结构化选型先将空值别名归一为 JSON null，并按注册名称做去空白、不区分大小写的匹配。非法值或模态冲突最多原位重试两次，每次列出合法选项。请求未明确外部观察时，重试只开放编译路线。
- 编译插件在 L1 输入中标识固定排版目标。只有 L0 排版通过、形态与机制通过、全部阻塞意见均明确指向已登记引线或槽位的外观时，才降级为提示。缺标、裁切、重叠和指向错误继续由审核拦截。
- 草稿保存前根据已注册的顶层字段集合剥离已知分镜壳键，工具结果以 stripped_envelope_keys 报告。插件声明的同名字段照常保留，未知字段继续严格校验。
- `scripts/run_benchmark.py --suite evals/datasets/bio_10_suite.json --out <dir>` 使用正式自动路线。可用 `--topics id1,id2` 分批执行。同一输出目录只运行尚未记录的题目。报告中的 L0、L1 通过率以冻结分镜的总镜头数为分母，无分镜记录为未测量。发布视频在汇总前核验 SHA-256。

## 离线原语自进化、安全门禁与生命周期治理

原语作者先根据失败记录比较现有拓扑能力，随后只产出结构化清单（manifest）及四个绘制接口的逻辑代码。宿主机验证唯一抽象名称，将说明归一为文本，补齐示例原型名，再生成固定导入、字面量导出和允许字段。AST 门禁核对作者逻辑的导入、标识、插件接口和像素测量。分析阶段不执行插件代码，装配后的源码字节同时用于沙箱和哈希登记。 宿主机从同一份固定前导代码派生全局符号表，原样提供给作者。作者逻辑中的导入只在导入名与本地别名均已预绑定、模块未被禁用时消除，并记录语句。装配模块执行固定前导代码，忽略模型猜测的导入路径。响应外层的额外字段只记键名，清单与逻辑仍分别校验。

宿主机为新原语装配公有 `validate`，校验 `archetype` 和 `label_events`。业务校验器 `validate_payload(payload)` 返回可标注的实体 ID，宿主机核对起点式标签事件及必需覆盖后将标签交给编译器。旧入口和带 `labels_required` 的历史载荷入口继续兼容。字段检查接受空格分隔的字符串或字符串可迭代集合。

新原语向 `allocate_label_slots` 提交声明式锚点。确定性排槽优先使用期望方位并将溢出标签分配至空闲的最近槽。槽位避开顶栏、字幕和中央绘制区域，长词按字宽换行，引线避开可见文字框。L0 对托管标签的实测字框与其他文字同表检查。当前画布预留 12 个槽位。

作者提示中的函数和公开方法签名由运行时内省生成。提示只提供一个通用双轨范例，CI 用范例原文装配并执行完整沙箱验证。

Linux 沙箱以 Landlock、seccomp 和独立低权限账户运行，整体验证超时为 90 秒。阶段 A 校验带标注的示例、拒绝空输入、编译对象登记表，并在内存绘制首末帧。缺少符号或调用参数错误时，报告附上匹配的 SDK 签名。阶段 A 通过才进入阶段 B，渲染 6 秒镜头并执行 L0、像素审计、冻结、倒放和舞台擦除检查。报告记录各项耗时、错误与实测值。两个阶段各最多四轮自修复，共用八轮总上限。验证产物与失败记录保存在合成目录。阶段 B 的通过表明示例通过正片与扰动检查。不同课题的分镜时序、实体数量与形态由制片审核和跨题晋升门禁核验。

登记文件记录暂存、核心与归档状态。默认只启用核心，评测可显式使用 `--include-staging`。注册表校验模块哈希并读取字面量元数据，兼容现有登记模块。每份发布记录绑定原语哈希。两份不同教学目标的发布结果必须实际包含该原语获批的镜头，并通过成片哈希核验，才可晋升。治理命令接受评测汇总或运行目录，计算复用与通过率并提出合并和归档建议。合并回归逐个重放历史 IR 样例。

### 宿主机行为测量与能力核查

宿主机从解码帧与对象登记表构造主舞台测量区，排除标题、字幕、标签、图例与引线。行为检查分别记录禁用色像素、配对变体的颜色面积与连通组数、多时刻的组间间距以及完成态的连续持有。异色配对接触允许通过，同角色组接触和多余连通组分别报告。测量证据保留归一化时刻、期望和实测计数。

规划选型从有限视觉能力词表识别核心的同镜要求。宿主机先按可用插件的机器可读登记求匹配。无匹配时返回结构化 CAPABILITY_GAP，保留缺失的视觉能力和推荐接口。

### 可控多切片原语

使用 `scripts/evolve_primitive.py --require-behavior` 时，作者提供四份共用配色的声明式探针和可独立改变的开口模式、阶段进度及通道数。装配器只把宿主机已核验的能力写入可路由清单。宿主从静态模块元数据读取探针，在隔离进程中渲染并解码，复用五项基础检查，并针对子态缺席、反事实变体、独立组间距及完成态保持逐项测量。反事实阶段分别只修改通道数和开口模式再渲染一次。旧模块沿用其原来的基础验证格式，未经探针验证的能力不会自动加入路由清单。

研究与制作输入按批次隔离。封存迁移题始终单独保存，合成命令可配置仅宿主可见的封存词文件。晋升时继续核对不同目标的获批成片、实际原语镜头与 SHA-256。开发验收、封存迁移和能力不足反例分别报告。

### 开口模式比较与光栅绘制层级

Check 7 对同一开口模式校验主参照的像素位置和面积。只改变通道数的对照继续要求相同参照且产物通道数正确。跨开口模式保留主参照可见面积并要求几何变化，允许低重叠。两个模式分别使用它们的声明探针和独立切换的探针。

光栅原语先绘制连接件、横档和辅助虚线，再绘制连续主路径及产物，保持各主线颜色连贯。主组计数清单只登记产物色与主参照色。宿主对沿同一轴分布的超额片段附加绘制顺序提示，原有计数和距离判定照常执行。

### 视觉边界、单侧产物与解码恢复

原语注册表发布 `visual_limits`，分别约束主参照和产物的独立用色、托管标签数量、附加形状和箭头、自由位移及几何规则。新合成显式声明字段。宿主校验后将视觉边界装配进哈希覆盖的模块，并在登记项中保留同样内容。旧快照使用保守的既有能力和样例展示的标签容量。导演和独立分镜审核读取同一份已登记边界。标签超限退回结构化修复，图形和动作承诺按各原语的具体规则审核。选型以必需机制拓扑为硬门禁，视觉样式偏好只影响拓扑匹配候选的优先顺序。

受控原语增加两项宿主检查。单通道探针以参照主轨外缘中点划分半区，检查活跃侧产物和非活跃侧残留。配对连接件使用与主轨互异的颜色，测量初态、全段分离末态及局部开口的侧翼保留。连接件始终先于主结构着色。解码初始化及首帧读取最多短退避三次，失败的句柄立即释放，耗尽后仍以解码错误处理。


### 镜内独立时间窗与文字承诺门禁

开口和产物生长各自采用归一化起止时间窗，在启动前维持初态，在窗口内插值，结束后保持终态。新受控原语提供延迟启动探针。Check 12 在两次开场采样检查产物缺席、主轨稳定和配对连接完整，并在完成采样检查产物连通组数及主轨几何变化。插件自审读取实际窗口。颜色冲突报告具体字段与色值。

分镜的可选视觉特征用于给拓扑匹配的候选排序。分镜审核检查已登记图层和视觉边界。宿主额外拦截受限分镜中明确承诺的独立包络、附加精灵或游离图形，输出阻塞问题并要求修订，避免由审核回包的误通过冻结不支持的画面。进化查重只看核心原语及内置原语。全部已登记名称，包括归档名，均用于保留名校验并提供给合成模型。


### 同原语相邻镜头与草稿校验

相邻编译镜头使用同一原语时，制作代理和切点返修导演从账本已批准的上镜草稿读取终态、合法配色和标量设置。续接镜头从终态开始，静态保持使用相同端点和全长时间窗。分镜可显式要求重置或重播。候选仍须通过逐镜与切点审核。

宿主在插件草稿校验前拦截静态区间与显式延迟窗的冲突。配色区分错误可附带与已有颜色最大通道差至少为 80 的替代色。拓扑选型将离散有向图、分阶段时间控制和真实接触传递作为独立能力。Check 10 报告单通道实测活跃侧。登记表可以给冻结模块补录经核验的单通道侧，分镜和审核据此绑定模板与标签。宿主在自由位移受限时拦截明确的窗口平移承诺。

文字门禁按动作分句识别肯定绘制承诺，保留逗号并列否定的作用范围。单通道侧约定只约束单通道；双通道的数量、时序与标注按对应的能力声明复核。


### 辅助色修正与进化原型草稿字段

草稿校验识别插件明确报告的颜色冲突。宿主保留分镜锁定的用色及主色，按确定性顺序尝试调整辅助色，最多两次，候选色须同时满足与已用颜色和画布底色的最小通道差。只有原插件复验成功才保存更新后的草稿，工具结果及账本记录每个实际调整的色值。失败保留原始诊断和可用建议。

制作代理从经过哈希校验的注册信息获取进化原型的允许字段和紧凑示例。结构校验失败附同一份字段速查。宿主绑定原型名，分镜和工具输出报告字段用于上下文。制片工具及制作指令的版本也进入构建指纹。


### 局部开口限域与草稿推进

Check 13 在单、双产物局部开口探针的四个时刻测量解码帧。主舞台掩码排除标注和引线。宿主用参照主轨水平范围和 local_window 找到开口边界，边缘容差不超过轨道宽度的 3%，并受可见配对连接件约束。闭合侧翼单侧至多 15 个产物像素，开口内至少 100 个。单产物末帧须比全开对照占用更少像素。局部模式沿暴露模板内侧生长，全开模式允许覆盖整条轨道。

制作上下文列出分镜各状态的秒数与归一化窗口。声明在后续状态启动的动作采用该状态的起始比例。新草稿保存后返回渲染指引。重复提交同一份尚未渲染且未被拒绝的有效草稿时，宿主在制作步数预算内调用原有渲染工具，结果仍进入 L0 和 L1。


### 编译图标签时序

分镜继续用 diagram_labels 字符串声明标签。需要控制出场时，可在 events 中以 kind=label 和相同文本绑定 state_id 或镜内秒数 start_s。制作和导演返修共享宿主换算后的标签分数。标签在有两个以上状态锚点的镜头按当前状态和动作起点校验，显式合同时间另按 0.35 秒容差核验。校验在插件及渲染前运行。跨镜制作保留已获批配色与终态，标签和时间窗分数由当前镜的时长计算。


### 跨镜接续与视频去重

跨镜审核分开读切点和入镜时间序列。无缝接续沿用上一镜末态，随后按现镜初态、状态时窗与可见动作判断演进。显式跳变应有与分镜一致的可见依据，违背已建立状态的回退仍须退回。切点报告附现镜初态、可见动作和时序。

账本保存被退回的切点候选视频哈希，历史记录可由候选指纹回查。返修生成相同视频时，工具在登记候选及 L1 前拦截，同一视频不消耗第二轮切点名额。受控原语通过全部一致性检查后，登记文件写入 Check 10 实测得出的单通道侧。


### 几何能力边界与镜头合同重协商

注册表可附实画几何语义与不支持的运动学集合。规划和独立审核共享它们。宿主按声明检查明确冲突，允许科学上诚实的字幕简化。冻结原语可由宿主补录原模块未声明的能力元数据，模块哈希和原有声明均继续核验。

同一镜头合同连续两份不同视频 L0 通过且 L1 有阻塞意见时，账本先预留一次重协商。重协商仅可编辑白名单中的文字，保留身份、证据、时长、状态锚点及实体用色。修订通过分镜校验后，给现镜一次重渲染送审机会。核心能力确实缺失时提前停止该镜。参数错误或证据不明时继续原合同。账本保留决定和用量，跨检查点共用同一额度。

本轮历史回放在冻结前拦截两条运动学矛盾。真实制片中，两份不同候选连续退回后，宿主对两个镜头各记录了一次保留合同。可调绘制参数与分镜的文字约束继续由逐镜审核验证。镜内状态时刻与跨镜提示的起始时刻也分别影响审核结果。

### 条件提示与绘制参数的合同对齐

首镜有多个状态时，条件变化提示从第二状态开始显示，最长两秒。后续镜头的跨镜提示从本镜第一状态开始显示。首镜只有一个状态时保留开场提示。条件条继续使用各状态原有时窗。

声明单通道活跃侧的编译原语在分镜冻结前校验单产物模板的方位和标注。对只支持一种参照色、一种产物色且无额外图层的原语，分镜只能把开口表述为参照结构围成的空心区域。宿主在插件草稿校验前核对样例占位灰与合同锁定的参照主色，退回错配并给出合同色值。

视觉承诺提取保留并列名词共有的后置否定。省略多个图层的说明可通过门禁，各图层的明确绘制承诺继续逐项校验。

跨题证据经发布账本、视频哈希和原语哈希核验后完成核心登记。默认注册表已加载该模块，源码哈希与暂存阶段一致。


### 教学事件与独立成片终审

宿主在查阅原语注册表前，用用户原始题干与教材摘录冻结必画事件及可省略细节。事件可绑定抽象能力。选型和规划所用原语须覆盖这些能力，宿主对当前分镜的纯文字替代再做确定性校验。编辑和续跑复用同一份冻结需求。

[逐条证据核验](../src/biovideoagent/review/evidence_review.py)在视觉意图与分镜两个阶段运行。宿主检查每条事件的允许来源、引文与原文的一致性，并要求核验对象、条件、范围、方向、先后、可观察变化和允许的简化。没有依据的强断言会阻止制作。状态、引文或核验指令变化会改变输入摘要。分镜编辑后重新核验。镜头检查表必须完整，题目引用须与对应状态一致。已登记的粒子镜头还会根据编码后画面的实测值核对带有时间范围的数量描述。

逐镜与切点审核通过后，[成片独立复核](blind_review.md)合并全局八个位置、事件时间窗、标签变化和相邻切点帧。第一轮观察遮去说明栏的动作，第二轮拿到完整画面、原题、教材摘录和第一轮记录。两轮与相同的视频、复核输入和各自的采样图绑定。科学争议交由教师处理，服务中断和缺失结论均阻止新发布。跨主题晋升要求与成片匹配的复核报告。旧报告只能用于显式开启的历史核验。教师退修新建独立任务，原有批准和计数不转入新任务。

旧获批成片可直接补做盲测并验证原文件哈希。治理按成片报告、发布账本及原语哈希复核证据，历史发布记录可保留供前后比较。


### 按原语能力分派像素一致性检查

声明局部开口的原语沿用 13 项一致性检查。声明整段分离和独立附着的原语使用 11 项检查。清单解析、作者范例、沙箱和登记门禁使用同一能力分派。登记只写入宿主机实际验证的能力。

整段分离量测参考轨的垂直间距、中央隔离带与每一套完整产物的贴轨关系。停靠检查用关闭、单独停靠和全阶段三份探针验证短块形态、阶段顺序和颜色缺席。声明支持反向时，必须实测两个停靠起点及生长质心在相反半区。录像由真实编译器编码，依据解码像素测量。

能力锁定遵循原始题干的结束点。短块贴轨、颗粒黏附、跨主体接触转移和模板延伸采用不同能力标签。选型只能依据已冻结的硬要求，无法追加教学阶段。

新家族的登记前检查按可见动作的抽象能力派发。回放历史冻结原语时，测试使用隔离注册表保留原有校验目标。

### 关闭通道、条件条与托管引线

宿主在草稿校验前把完全关闭通道的合法延迟窗归一至全镜时窗，并通过工具回执记录。静态非零值仍要求从首帧保持。产物生长和附着通道关闭时，其未锁定的占位色可以按原有高对比安全色池自愈。当前镜合同锁定色保持原样。

条件条按中点分段去除相邻重复文本。已包含转场提示的状态标签直接显示，首次附加的独立转场提示沿用两秒的显示窗。逐镜审核按同一规则判读。

托管侧边引线在主几何绘制之后、文字绘制之前处理。空白锚点在其所在半区查找近侧前景。引线从标签框边缘向前景边缘延伸并保留四像素间隙。对象登记表记录逐帧调整后的引线，像素审计排除引线和编码边缘，保留相邻主结构。

明确命名的托管标签使用分镜登记的唯一实体色对齐。该色在锚点周围尚未出现时暂停绘制引线。制片使用原有标签起点，并在镜尾留出展示规定终态的时间。

该原语的发布与晋升继续核对逐镜通过、发布状态、视频哈希和独立成片盲测。本次验收后的登记状态为 staging。
