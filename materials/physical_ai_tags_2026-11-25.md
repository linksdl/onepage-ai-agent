# 物理 AI（Physical AI）技能标签体系 —— 素材留档

- 日期：2026-11-25
- 来源：用户投喂（打标用业界通用名体系）
- 用途：物理 AI 第 8 领域的建域素材；skill-extractor 流程处理

## 素材原文摘要

物理 AI = 装有传感器与执行器、能观察并改变物理世界的 AI 系统（NVIDIA Cosmos
论文官方界定），技术栈核心 = 「世界基座模型 + 数字孪生仿真 + 机器人/车辆策略 +
真实闭环部署」。按七个子域组织（原文全量标签见用户消息）：

一、世界基座模型（WFM/视频世界模型/统一生成预测架构/原生预训练范式/长时程
状态/混合线性注意力/误差累积界/视频词元化/物理评测/交互式仿真/实时 rollout 等 14 条）
二、数字孪生与仿真基建（数字孪生/Omniverse/Isaac/PBR/神经渲染仿真/生成式仿真/
传感器仿真/WSM/场景多样性/闭环评测/域随机化/Real2Sim/Sim2Real 等 13 条）
三、数据工厂（视频策展/VLM 打标/物理丰富度过滤/交错组织/跨本体混训/人类行为
数据/机器人交互数据/合成数据/数据飞轮 9 条）
四、策略与学习（⭐WFM 下游定制 + VLA/DP/GRPO/DPO/IL/Model-based RL/统一动作
空间/动作词元化 9 条，与具身智能树共享）
五、部署与系统共设计（部署感知共设计/硬件感知算子/推理量化/KV 路由/投机解码/
NIM 微服务/观测-动作-反馈闭环/端云协同/实时预算 9 条）
六、载体应用域（人形/自驾/手术机器人/工业自动化/家庭服务 5 条）
七、平台与工具链（Cosmos Framework/GR00T/Omniverse/LeRobot/vLLM-Omni/HF 6 条）

用户批判视角（处理原则）：物理 AI 一半技术概念一半 NVIDIA 市场叙事；
只采纳一、三、五域增量标签，四、六、七域复用具身智能树，避免重复统计。

## 提取决策

### 新增 14 点（纯增量）

| id | 名称 | 等级 | 子领域 |
|---|---|---|---|
| wfm | 世界基座模型（WFM） | 高阶 | 世界基座模型 |
| cosmos | NVIDIA Cosmos | 高阶 | 世界基座模型 |
| unified-ugp | 理解-生成-预测统一架构 | 高阶 | 世界基座模型 |
| wfm-native-pretrain | 世界模型原生预训练 | 高阶 | 世界基座模型 |
| long-horizon-state | 长时程世界状态保持 | 高阶 | 世界基座模型 |
| wm-rollout-drift | 世界模型 rollout 漂移 | 高阶 | 世界基座模型 |
| interactive-sim | 交互式世界仿真 | 高阶 | 世界基座模型;数字孪生与仿真 |
| wfm-posttrain | WFM 下游定制 | 高阶 | 世界基座模型 |
| video-tokenizer | 视频词元化器 | 进阶 | 世界基座模型 |
| physics-eval | 物理理解评测 | 进阶 | 世界基座模型 |
| pbr | 基于物理的渲染 | 进阶 | 数字孪生与仿真 |
| sensor-sim | 传感器仿真 | 进阶 | 数字孪生与仿真 |
| video-curation | 视频数据策展管线 | 进阶 | 物理AI 数据工厂 |
| deploy-codesign | 部署感知系统共设计 | 资深 | 部署与共设计 |

### 双挂复用 25 点（「所属子领域」列追加物理 AI 子领域）

- 世界基座模型：world-model / wam / mamba
- 数字孪生与仿真：digital-twin / sim2real / domain-rand / closed-loop-eval /
  genesis / scenario-gen / nerf / gs
- 物理AI 数据工厂：auto-labeling / cross-embod / human-video-pretrain /
  data-loop / synthetic-data / embodied-data
- 部署与共设计：rt-loop / rt-pipeline / quant / spec-decode / infer-kv /
  cloud-edge / vllm / triton

### note 扩展 20 项（学习要点并入关键词）

world-model（扩散/自回归两路线）、wam（Video DiT+Action DiT）、cross-embod
（渐进课程）、mamba（SWA+DSWA+GLA）、digital-twin（本体/世界双轨）、genesis
（生成式仿真）、scenario-gen（WSM+条件化重生成）、closed-loop-eval（生成环境
×策略交互）、auto-labeling（VLM 打标）、human-video-pretrain（HumanCOIN）、
data-loop（自进化飞轮）、quant（FP8 显存梯度）、infer-kv（KV 路由）、
spec-decode（NIM 2-3×）、rt-loop（低延迟入环）、cloud-edge（云端 rollout）、
triton（硬件感知算子）、vllm（vLLM-Omni）、humanoid（GR00T）、lerobot
（交错格式/Cosmos 适配）

### 不提取清单及原因

- NIM Microservices、Isaac GR00T、Omniverse（七域）：产品/平台名，已有
  digital-twin（Omniverse 体系）、isaac、humanoid（note 并入 GR00T）覆盖
- 手术机器人/工业自动化/家庭服务（六域）：应用载体非技能点，按用户指示复用
  现有树（humanoid / 自动驾驶域 / mobile-robots 等）
- Physics-rich Data Filtering、Multimodal Interleaving：下位词，分别并入
  video-curation、lerobot note
- Real-time World Model Rollout：并入 interactive-sim note
- Hybrid Linear Temporal Attention：并入 mamba note（SSM/线性注意力已覆盖）
- Sim2Real/域随机化/Real2Sim/合成数据/遥操作/跨本体等：已有点完全覆盖
- HF 生态（七域）：已有 hf-stack

### 子领域 4 个（新建，均挂物理 AI）

世界基座模型 / 数字孪生与仿真（;工具平台）/ 物理AI 数据工厂 / 部署与共设计

## 结果

- 361 → **375** 点（进阶 146→151 / 高阶 122→130 / 资深 11→12；
  待攻克 307→321）
- 子领域 47 → 51；领域 7 → 8（物理 AI 域 = 14 新点 + 25 双挂 = 39 点呈现）
- `python3 scripts/sync.py && hugo -s site` 通过，快照已归档
