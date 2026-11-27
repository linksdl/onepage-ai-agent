# 素材记录：AI Agent 综述（2026-11-25 投喂）

- **素材**：《AI Agent 综述》——围绕"Agent 如何决策、如何行动、如何可靠完成任务"：
  核心架构（Agent 定义/与 LLM 区别/四大模块/分类体系/挑战/时间线/
  Harness·Loop·Graph Engineering 三视角）→ 推理范式（ReAct/Reflexion/ReWOO/
  ToT/Code as Action/Voyager）→ 多 Agent（五种拓扑/Agent Team/Subagent/
  A2A/Bridge/何时不该用）→ 记忆（CoALA 四类/生命周期/框架/混合引擎/
  失效治理/基准）→ 技能系统（SKILL.md/渐进式披露/自由度/生命周期/生态/
  SkillsBench）→ 上下文工程（四操作/三类失效）→ 工具调用与协议
  （§8.1.3 处截断，后续 8.2-14 章：Function Calling/MCP/WebMCP/MHS/
  评测基准/应用场景/Agent 案例/Agent 安全/总结）。
- **作者**：Tingde Liu；更新日期 2026-11-07；预计阅读 217 分钟
- **投喂时间**：2026-11-25（skill-extractor 流程提取，免确认直执）
- ⚠ 投喂消息超 50k 字符在 §8.1.3 截断（同 LLM 训练综述先例）；
  §8.2 后内容按 TOC 与前文交叉引用判定映射，未虚构细节

## 提取决策

### 入库（2 个新点 + 15 项 note 扩展）

| 新 id | 名称 | 等级 | 子领域 | 来源内容 |
|---|---|---|---|---|
| `harness` | Agent Harness 工程 | 进阶 | 工程与部署 | 上下文准备/工具调度/进度保存/结果验证/中断恢复、Loop 反馈闭环（可验证完成条件/重试预算/人工接管）、插件化（DeepSeek Harness）与极简核心（Pi Agent）两路线（§2.7/2.8） |
| `code-as-action` | 代码即行动 | 进阶 | 模型与推理 | Code as Policies（生成可执行代码、报错反馈重生成）、Voyager 终身学习（技能库/自动课程/迭代提示）（§3.5） |

### note 扩展（并入已有技能点，15 项）

| 技能点 | 追加要点 | 素材章节 |
|---|---|---|
| `react` | CoT-only 幻觉/Act-only 规划缺失对照、扩展推理与工具调用原生统一 | §3.1 |
| `reflexion` | Actor/Evaluator/Self-Reflection 三角分工、无梯度语言强化学习 | §3.2 |
| `tot` | IO/CoT/ToT 推理结构对比、RAP（MCTS 引入 LLM 推理） | §3.4 |
| `planning` | ReWOO 计划先行（Planner/Worker/Solver 分离、证据占位符；外层粗规划+内层 ReAct） | §3.3 |
| `multi-agent` | 五种协作拓扑（中心化/层级/流水线/群聊/状态图，前四种是状态图特例）、拆分判据（紧耦合→单 Agent+上下文工程，可并行→扇出隔离）、四失效模式（错误放大/上下文分裂/成本爆炸/责任扩散） | §4.1/4.2/4.6 |
| `subagent-dispatch` | 静态 Worker 池 vs 运行时按需派生、worktree 文件隔离并行 | §4.3 |
| `a2a` | Task 八态生命周期（INPUT_REQUIRED/AUTH_REQUIRED/REJECTED 承认对端自主性）、Message/Artifact 分离、与 MCP 分工（结伴完成任务 vs 使用能力） | §4.4 |
| `model-routing` | Bridge 跨厂商适配层（协议转换/上下文序列化/故障切换） | §4.5 |
| `memory` | CoALA 四类记忆（工作=窗口/情节=轨迹/语义=事实图谱/程序=SOP）、失效治理（被取代/陈旧/幻觉污染、级联溯源清理） | §5.1/5.5 |
| `lt-memory` | 生命周期四阶段（编码/组织/检索/遗忘）、三路混合检索（稠密向量+BM25+图遍历）、时近度×重要度×相关度加权、时态知识图谱/卡片盒网络/海马体 PPR 索引 | §5.2/5.4 |
| `agent-skills` | Prompt/Tool/Skill/Subagent 四层边界、高/中/低自由度设计（启发式/参数化脚本/确定性脚本）、三级发现优先级（工作区>用户>平台） | §6.1/6.5/6.7 |
| `ctx-window` | 上下文工程四操作（写入/选择/压缩/隔离）、三类失效（污染/干扰/混淆） | §7.3/7.4 |
| `mcp` | WebMCP（浏览器端原生语义交互）、MHS（物理硬件接口规范） | §2.6/8（TOC） |
| `agent-framework` | 显式状态图（节点模型调用/边条件路由/共享 State，前四种协作拓扑为特例） | §2.9 |
| `agent-safety` | Agent 劫持（编排者默认信任 Worker 返回值、Agent Card 签名验证） | §4.4.1/12.2 |

### 已存在映射（不新建）

AI Agent 域 56 点已大量覆盖综述主干：Agent 定义/分类/挑战（§2.1-2.5 概念
框架+agent-product/agent-safety/ctx-window）；CoT（cot）、结构化输出
（struct-out）、工具调用（func-call/tool-routing/parallel-call）、
Function Calling/OpenAPI（func-call/openapi）；编排三件套
（orchestrator/pipeline-orch/blackboard/state-machine/consensus）；
对话（dialog-mgmt）；记忆基建（vecdb/kg/rag 体系）；观测运维
（tracing/observability/agentops/hitl/perm-tiers/guardrails/
hallucination/injection-defense/sandbox/agent-eval）；技能生态
（skill-eco）；产品架构（agent-product）。

### 不提取（有据可查）

- **产品/公司/框架名**：Devin、SWE-agent、Manus、OpenClaw、Hermes、
  Claude Code、OpenAI Codex、Antigravity、Letta/MemGPT、Mem0、Zep/Graphiti、
  A-MEM、HippoRAG、LangChain/AutoGPT/AutoGen/CrewAI/MetaGPT/ChatDev、
  Swarm、CCB、DeepSeek Harness、Pi Agent（两路线概念已进 harness note）——
  模型名/公司名/框架名不建点
- **基准名**：SWE-bench、LongMemEval、LoCoMo、MemoryAgentBench、BEAM、
  SkillsBench——基准名不建点（结论性要点进 note）
- **概念框架**：Agent 与 LLM/工作流三层级区分（§2.2）、四大核心模块
  （§2.3）、Agent 分类体系（§2.4）、研究时间线（§2.6）——组织性框架
  非技能点，各模块均有独立点
- **论文级实验数字**（+90.2%/3.3×/+16.6pp 等）——留档本文供后续写
  技能文档引用，不进 note
- **§7.5 记忆/技能/工具/状态/上下文概念区分表**——教学性对比
- **截断未读章节细节**（§8.2-14）：不按 TOC 标题虚构提取内容

## 原文要点留档（§1-8.1.3）

### 核心架构（§2）
- Agent = 模型+Harness+执行环境；长记忆/显式计划/多 Agent 均为可选组件
- 单次 LLM/预定义工作流/Agent 循环三级区分（谁决定下一步）
- 分类：简单反射→模型反射→目标→效用→学习→层级（IBM 分类+层级补充）
- 三工程视角：Harness（运行支撑：上下文/调度/验证/恢复）、Loop
  （执行→检查→修正反馈循环）、Graph（显式状态图：节点/边/共享 State）；
  三者非替代世代
- 时间线四阶段：2022 萌芽（ReAct/CaP）→2023 框架爆发（AutoGPT/Reflexion/
  ToT/Voyager）→2024 架构跃升（Devin/Swarm/MCP）→2025-26 产业落地
  （Agent OS/A2A/WebMCP/MHS 具身治理）

### 推理范式（§3）
- ReAct：Thought-Action-Observation 交织；纯推理幻觉/纯行动失规划
- Reflexion：反思记忆跨尝试复用，无梯度"语言强化学习"
- ReWOO：Planner 先行+证据占位符（#E1），省 token；与 ReAct 常嵌套使用
- ToT：多候选生成+评估+回溯剪枝；RAP 引入 MCTS
- Code as Action：代码支持条件/循环/变量；Voyager=技能库+自动课程+
  迭代提示三件套，开放世界终身学习

### 多 Agent（§4）
- 五拓扑：中心化/层级/流水线/群聊/状态图（前四种是状态图特例）
- Agent Team 四组织哲学：CrewAI 小队/MetaGPT SOP/ChatDev 瀑布/AutoGen
  群聊/LangGraph 状态机；结构化产出 vs 自由对话是关键分野
- Subagent：运行时派生、独立上下文、worktree 隔离、理论无限并行
- A2A：Agent Card（可 Ed25519 签名）发现、Task 八态、Message/Artifact
  分离、三种传输绑定；与 MCP 分工="结伴完成任务 vs 使用能力"
- Bridge：跨厂商协议转换/上下文序列化/故障切换（A2A 未覆盖期补位）
- 何时不该用：Cognition 反对（局部视图隐式决策冲突）vs Anthropic
  证据（隔离子 Agent +90.2%）；判据=隐式决策调和成本/可测收益/验收
  独立性；四失效=错误放大/上下文分裂/成本爆炸/责任扩散

### 记忆（§5）
- 范式迁移：静态存储→反思→经验自演化（ACL 2026 综述）
- CoALA 四类：工作（窗口）/情节（轨迹+时序库）/语义（KG/RAG）/
  程序（Prompt/固化脚本）
- 生命周期：编码（重要度过滤）→组织（实体关系+睡眠巩固）→检索
  （三路混合+四因子加权）→遗忘（容量治理+冲突消解）
- 混合引擎=稠密向量+时态 KG+KV 缓存三位一体；多跳推理与时态演进
  推理是纯向量 RAG 硬伤
- 失效三态：被取代（截断时间戳）/陈旧（绑定版本）/幻觉污染
  （级联溯源清理幽灵偏好）
- 长窗口≠长期记忆：Lost-in-the-Middle、成本、无法跨会话沉淀

### 技能系统（§6）
- Skill=过程性知识+确定性资源的模块化封装（SOP+scripts+references+assets）
- 四层概念：Prompt（单次措辞）/Tool（原子接口）/Skill（业务规程）/
  Subagent（独立执行体）
- 三层渐进式披露：元数据常驻 ~50-100 tok→正文激活 1-3k→资源零载入
- 自由度设计：高（启发式）/中（参数化脚本）/低（确定性断言）
- 生命周期：习得（人工/轨迹蒸馏/自动合成/Skill-RL）→演化（执行反馈
  /压缩/RL 对齐）→评测（SkillsBench 成对评估：+16.6pp、小技能优于
  大捆绑、技能可弥补模型规模差距）
- 安全：恶意注入/未沙箱脚本/依赖污染→worktree+Docker 隔离+哈希校验

### 上下文工程（§7）
- Karpathy 定义："为下一步推理装入恰好合适的信息"
- 窗口七构成：系统提示/指令/RAG/记忆/工具描述/历史/任务状态
- 四操作：Write（外部存储）/Select（检索注入，工具>20 时语义检索
  选 3-5 个，准确率 +3×）/Compress（auto-compact 95% 阈值）/Isolate
  （子 Agent 窄焦点窗口）
- 三失效：污染（幻觉被反复引用）/干扰（无关信息稀释）/混淆（矛盾并存）
- 多 Agent=一种上下文工程手段（隔离窗口换聚焦注意力）

### 工具调用（§8.1，§8.1.3 处截断）
- 工具五分类：信息检索/执行/数据/通信/Agent-to-Agent
- LLM 内生局限 vs 工具方案对照（实时信息/精确计算/私有数据/文件
  与 GUI/第三方服务）
- 协议三层（§8 框架表+§2.6）：MCP（软件与数据）、WebMCP（Web 前端）、
  MHS（物理设备）；A2A 管 Agent 间（§4.4）
