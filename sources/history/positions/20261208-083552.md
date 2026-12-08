# 岗位清单（领域 → 岗位）—— 唯一数据源，VSCode 直接编辑

> **本表是岗位清单的唯一数据源**：手动增删岗位直接改本表（markdown 表格），
> 然后运行 `python3 scripts/sync.py && hugo`。
> 生成物：`site/data/positions.toml`（勿手改）。
> 渲染：首页「学习路线 · A 岗位领域路线」领域卡（每卡前 3 + 溢出计数）+
> 首页「薪资 · 技能 · 水平」散点图（岗位技能栈 × 参考年薪）。
>
> - 「领域」必须是八大领域名（与 sources/skills.md 领域表一致，同步脚本会校验）
> - 「技能点」列填 skills.md 里的技能点 id（分号 `;` 分隔可多个），
>   后续关联岗位技能栈用；未关联填 —
> - 「参考年薪（万）」取招聘平台 / JD 真实区间，**勿凭空编造**：
>   月薪 × 薪数换算（如 50-80K·16薪 → 80-128）；JD 未标薪数按 12 薪
>   保守折算并在「说明」列注明月薪；未录填 —
> - 版本追溯：每次 `sync.py` 后改动会自动快照到 `sources/history/positions/`

| 领域 | 岗位 | 说明 | 技能点 | 参考年薪（万） |
| --- | --- | --- | --- | --- |
| 人工智能 | 机器学习算法工程师 | 经典 ML 建模与特征工程 | — | — |
| 人工智能 | 计算机视觉算法工程师 | 检测/分割/3D 视觉 | — | — |
| 人工智能 | 多模态算法工程师 | 视觉-语言模型与融合 | — | — |
| 人工智能 | NLP 算法工程师 | 文本理解、检索与对话 | — | — |
| 人工智能 | AI 工程化工程师 | 训练/部署流水线与 MLOps | — | — |
| 大小模型 | 大模型预训练工程师 | 数据管线、分布式训练与 Scaling | — | — |
| 大小模型 | 大模型后训练工程师 | SFT/RLHF/DPO/推理模型训练 | — | — |
| 大小模型 | 推理优化工程师 | KV Cache/量化/服务框架 | — | — |
| 大小模型 | 大模型应用工程师 | RAG/Agent 应用与工程落地 | — | — |
| 大小模型 | 边缘模型部署工程师 | 压缩、端侧推理与云边协同 | — | — |
| 自动驾驶 | 感知算法工程师 | 检测/跟踪/占用网络 | — | — |
| 自动驾驶 | 预测决策算法工程师 | 轨迹预测与行为决策 | — | — |
| 自动驾驶 | 规划控制算法工程师 | 横纵向规划与控制 | — | — |
| 自动驾驶 | 端到端自动驾驶算法工程师 | 世界模型与端到端范式 | — | — |
| 自动驾驶 | 自动驾驶大模型/端到端算法工程师 | LLM/VLM 多模态感知 · 端到端预测决策规划 · 车端准实时部署（25-50K/月 ×15薪） | pytorch;tensorflow;llm;vlm;vla;world-model;e2e-ad;dl-gen;bev;det-3d;occupancy;quant;prune;distill;lora;onnx-trt;edge-infer;data-loop;auto-labeling | 37.5-75 |
| 自动驾驶 | 一段式端到端算法工程师 | One Model 统一多任务端到端 · 数据驱动迭代 · 车端嵌入式部署（40-70K/月 ×15薪） | cpp;python;pytorch;tensorflow;cv-det;sensors;path-planning;ad-control;e2e-ad;unified-ugp;data-aug;data-loop;auto-labeling;dist-train;edge-infer;rt-pipeline;closed-loop-eval | 60-105 |
| 自动驾驶 | 数据闭环工程师 | 标注/场景生成/回灌 | — | — |
| 自动驾驶 | 仿真测试工程师 | 闭环仿真与评测 | — | — |
| 具身智能 | 具身智能算法工程师 | Embodied VLM/VLA/VLN/世界模型 · 训练微调部署 | python;cpp;pytorch;vla;vlm;vln;world-model;lora;quant;prune;distill;slam;manipulation;ad-safety;ad-trajopt;agent-safety;anomaly-det;asr;closed-loop-eval;contrastive;cpt;cv-det;cv-feature;cv-seg;decision;digital-twin;dist-train;dqn;edge-infer;fault-recovery;fault-tolerance;grasp-6dof;hier-policy;hri-safety;humanoid;il;kinematics;latency-tuning;lt-memory;marl;memory;meta-learn;mm-fusion;mobile-robots;model-rl;motion-control;mpc;path-planning;planning;pointcloud;proprio-fusion;rl-ppo;rl-robot;ro-control;ro-dyn;ro-kin;robust-ctrl;rt-loop;sac;sensor-sim;sensors;sentiment;sim2real;synthetic-data;tts;vla-efficient;vla-rl | 80-128 |
| 具身智能 | 具身智能大模型算法专家 | VLA/世界模型体系设计 · Sim2Real/具身 RL · 从 0 到 1 搭建 | vla;vlm;world-model;long-horizon-state;ro-control;manipulation;dexterous;rl-robot;vla-rl;sim2real;offline-rl;semi-sup;distill;embodied-data;humanoid;marl;sft;rlhf;tf-attention;pytorch;isaac;gazebo | 75-120 |
| 具身智能 | 具身算法工程师（VLA） | 端到端 VLA 训练/推理框架 · 机械臂压缩部署 | python;cpp;pytorch;vla;vlm;tf-attention;dp;flow-match;il;rl-robot;manipulation;vla-efficient;quant;prune;distill;onnx-trt;dist-train;agent-safety;anomaly-det;asr;closed-loop-eval;cloud-edge;contrastive;cpt;cv-feature;decision;dexterous;dqn;edge-infer;fault-recovery;fault-tolerance;generalist-policy;hier-policy;humanoid;latency-tuning;memory;meta-learn;mm-fusion;model-merge;model-rl;motion-control;path-planning;planning;pointcloud;rl-ppo;ro-control;robust-ctrl;rt-loop;sac;sensors;synthetic-data;transformer;vla-rl | 52-91 |
| 具身智能 | VLA 算法工程师 | 视触觉融合 VLA 基座 · 柔性操作/长时序任务 · Sim2Real 真机落地（40-65K/月 ×15薪） | vla;vlm;dp;flow-match;il;sft;offline-rl;tactile;mm-fusion;manipulation;dexterous;contact-mech;ro-control;sim2real;isaac;teleop;embodied-data;data-aug;vla-efficient;agent-safety;anomaly-det;asr;closed-loop-eval;cloud-edge;contrastive;cpt;cv-feature;decision;dist-train;distill;dqn;edge-infer;fault-recovery;fault-tolerance;generalist-policy;hier-policy;humanoid;latency-tuning;memory;meta-learn;model-merge;model-rl;motion-control;path-planning;planning;pointcloud;prune;quant;rl-ppo;robust-ctrl;rt-loop;sac;sensors;synthetic-data;transformer;vla-rl | 60-97.5 |
| 具身智能 | 机器人操作算法工程师 | 抓取/长程操作/灵巧手 | — | — |
| 具身智能 | 机器人运动控制算法工程师 | RL 策略 × MPC · 动力学仿真/Sim2Real 校准（50-80K/月，薪数未标按 12 薪折算） | python;cpp;kinematics;ro-dyn;ro-control;mpc;rl-robot;rl-ppo;sac;mujoco;isaac;cuda;sim2real;domain-rand;manipulation;mobile-robots;humanoid;ros2;rt-loop | 60-96 |
| 具身智能 | 运动控制算法工程师（灵巧手） | 灵巧手正逆运动学 · 力位混合控制 · 传感状态估计 | dexterous;kinematics;ro-kin;ro-dyn;ro-control;contact-mech;tactile;sensors;ad-filter;manipulation | 75 |
| 具身智能 | 运动控制算法研发工程师 | 人形步态 RL 训练平台 · 仿真真机（25-50K/月，薪数未标按 12 薪折算） | humanoid;zmp;mobile-robots;rl-robot;rl-ppo;dqn;sim2real;mujoco;isaac | 30-60 |
| 具身智能 | 运动控制算法工程师（规控） | 机械臂/四足整机规控 · 轨迹规划与伺服控制全链路 | cpp;python;kinematics;ro-kin;ro-dyn;sysid;path-planning;motion-control;contact-mech;zmp;mobile-robots;manipulation;gazebo;isaac;ros2;ethercat;rt-loop;dyn-lib;ad-filter;mpc;il;rl-robot | 28-56 |
| 具身智能 | 机器人感知算法工程师 | 6D 位姿/场景理解 | — | — |
| 具身智能 | 机器人数据工程师 | 遥操作采集/仿真合成数据 | — | — |
| 具身智能 | 机器人系统工程师 | ROS2/实时部署与集成 | — | — |
| AI Agent | Agent 应用开发工程师 | Agent 框架与工作流编排 | — | — |
| AI Agent | Agent 平台工程师 | 多智能体平台与基建 | — | — |
| AI Agent | 工具协议工程师 | MCP/A2A/接口集成 | — | — |
| AI Agent | Agent 评测工程师 | 评测集/可观测/安全护栏 | — | — |
| AI Agent | AI Agent 研发工程师 | 业务问题定义与归因 · Agent 架构设计与核心闭环工程 · 评测与观测体系 · 性能成本与稳定性治理（45-60K/月 ×16薪） | python;prompt-eng;ctx-window;func-call;react;planning;reflection;memory;rag;embedding;vecdb;rerank;agent-framework;multi-agent;mcp;agent-skills;hallucination;agent-safety;observability;agent-eval;llm-eval;agentops;cost-ctrl;vllm;infer-kv;ai-coding;sft;dpo;rlhf;distill | 72-96 |
| 工具平台 | 工具链开发工程师 | 训练/推理工具链与框架库 | — | — |
| 工具平台 | 仿真平台开发工程师 | 物理仿真器与数字孪生 | — | — |
| 工具平台 | 高性能计算工程师 | CUDA/Triton/编译优化 | — | — |
| 工具平台 | 平台基建工程师 | K8s/存储/CI 与研发效能 | — | — |
