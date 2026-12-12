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
| 人工智能 | 机器学习算法工程师 | 经典 ML 建模与特征工程 · NLP/扩散/GNN 与系统化实验复现（猎聘 JD 30-50K·14薪） | python;pytorch;tensorflow;transformer;tf-attention;gnn;diffusion;ml-linear;ml-tree;ml-svm;ml-cluster;automl;eval-ml;data-pipeline | 42-70 |
| 人工智能 | 计算机视觉算法工程师 | 图像增强/分类/检测/OCR · 训练调优与压缩量化（猎聘 JD 20-40K·14薪） | python;pytorch;tensorflow;cv-det;cv-seg;cv-feature;data-aug;quant;prune;distill;onnx-trt;edge-infer;eval-ml | 28-56 |
| 人工智能 | 多模态算法工程师 | CV+LLM 融合 · 多模态大模型/Agent · 数据闭环与场景泛化（猎聘 JD 35-65K·15薪） | python;cpp;pytorch;llm;vlm;mm-fusion;tf-attention;diffusion;gan-vae;world-model;data-loop;eval-protocol;onnx-trt | 52.5-97.5 |
| 人工智能 | NLP 算法工程师 | 自然语言理解/语义检索 · 大模型微调与 Function Calling · 端侧部署（猎聘 JD 25-40K·14薪） | python;cpp;pytorch;tensorflow;llm;nlp-cls;sentiment;sft;dpo;rlhf;prompt-eng;rag;embedding;vecdb;rerank;func-call;quant;vllm;edge-infer;eval-ml | 35-56 |
| 人工智能 | AI 工程化工程师 | 推理框架选型与调优 · MCP 网关/沙箱 · CI/CD 与可观测（猎聘 JD 10-25K·14薪） | python;cpp;docker;k8s;mlops;vllm;infer-kv;quant;onnx-trt;observability;model-monitor;pipeline-orch;mcp;cost-ctrl;dist-train | 14-35 |
| 大小模型 | 大模型预训练工程师 | 数据/训练/post-training 工程链路 · 多机多卡稳定训练与训推一致性（猎聘 JD 50-70K·15薪） | python;pytorch;transformer;tf-attention;dist-train;data-pipeline;train-stability;model-monitor;observability;cost-ctrl;vllm;infer-kv;eval-ml | 75-105 |
| 大小模型 | 大模型后训练工程师 | SFT/RLHF/DPO/GRPO · 推理与偏好迁移到中小模型（猎聘 JD 35-55K·16薪） | python;pytorch;sft;rlhf;dpo;rlvr;reasoning-train;dist-train;ft-tools;eval-ml;distill;func-call;memory;llm-eval;rl-ppo | 56-88 |
| 大小模型 | 推理优化工程师 | KV Cache/量化/稀疏化 · 算子与分布式推理 · 软硬协同调优（猎聘 JD 50-70K·16薪） | python;cpp;cuda;triton;vllm;infer-kv;quant;onnx-trt;model-routing;cost-ctrl;observability;dist-train;llm;vlm | 80-112 |
| 大小模型 | 大模型应用工程师 | RAG/Agent 应用与工具调用 · Prompt/记忆/评测 · Token 成本治理（猎聘 JD 20-30K·15薪） | python;llm;agent-framework;prompt-eng;rag;embedding;vecdb;rerank;multi-agent;func-call;mcp;agent-eval;llm-eval;hallucination;cost-ctrl;sft;model-routing | 30-45 |
| 大小模型 | 边缘模型部署工程师 | 端侧 LLM/VLM 部署 · 转换/量化/裁剪/推理加速 · 云边协同（猎聘 JD 30-50K·14薪） | python;cpp;llm;vlm;infer-kv;quant;prune;distill;onnx-trt;edge-infer;cloud-edge;rag;asr;tts;cuda | 42-70 |
| 自动驾驶 | 感知算法工程师 | 多传感器融合感知 · 2D/3D检测+分割+跟踪 · Occupancy 占用网络 · BEV 真值生成与长尾障碍检出（Momenta/理想 50-90K·14薪） | pytorch;cpp;python;cv-det;cv-seg;cv-track;det-3d;bev;occupancy;pointcloud;mm-fusion;sensors;vit;tf-attention;mot;auto-labeling;data-loop;onnx-trt;edge-infer;open-vocab | 70-126 |
| 自动驾驶 | 预测决策算法工程师 | 轨迹/行为预测与决策规划 · 占用流预测 · 预测-规划联合建模 · 长尾场景与安全护栏（JD 60-90K·14薪档） | traj-pred;behavior-pred;pred-plan-joint;decision;occupancy;occ-flow;corner-case;ad-safety;ad-trajopt;rl-ppo;dqn;closed-loop-eval | 60-105 |
| 自动驾驶 | 规划控制算法工程师 | 横纵向规划与控制 · 凸优化轨迹规划 · MPC/控制理论 · 端到端规控与安全兜底（JD 50-80K·15薪档） | path-planning;ad-control;ad-trajopt;mpc;decision;pred-plan-joint;ilqr;ad-safety;e2e-ad;rt-pipeline;ad-guardrail | 60-100 |
| 自动驾驶 | 端到端自动驾驶算法工程师 | One-Model 端到端 · 世界模型/驾驶基础模型 · 多模态感知-预测-规划一体化 · 车端准实时部署（理想/行业 JD 40-70K·14薪） | e2e-ad;world-model;driving-fm;unified-ugp;vlm;llm;bev;occupancy;traj-pred;decision;data-loop;closed-loop-eval;scenario-gen;rt-pipeline;ad-guardrail;edge-infer;wfm | 56-98 |
| 自动驾驶 | 自动驾驶大模型/端到端算法工程师 | LLM/VLM 多模态感知 · 端到端预测决策规划 · 车端准实时部署（25-50K/月 ×15薪） | pytorch;tensorflow;llm;vlm;vla;world-model;e2e-ad;dl-gen;bev;det-3d;occupancy;quant;prune;distill;lora;onnx-trt;edge-infer;data-loop;auto-labeling | 37.5-75 |
| 自动驾驶 | 一段式端到端算法工程师 | One Model 统一多任务端到端 · 数据驱动迭代 · 车端嵌入式部署（40-70K/月 ×15薪） | cpp;python;pytorch;tensorflow;cv-det;sensors;path-planning;ad-control;e2e-ad;unified-ugp;data-aug;data-loop;auto-labeling;dist-train;edge-infer;rt-pipeline;closed-loop-eval | 60-105 |
| 自动驾驶 | 数据闭环工程师 | 数据采集/标注/场景生成/回灌闭环 · 影子数据归因 · 自动标注与数据质量评估（理想 JD 数据团队协同） | data-loop;auto-labeling;scenario-gen;data-pipeline;data-quality;ego-data;demo-aug;synthetic-data;closed-loop-eval | 40-70 |
| 自动驾驶 | 仿真测试工程师 | 闭环仿真与评测 · 传感器仿真/场景生成 · 世界模型在环 · 实车-仿真差异定位（JD 40-70K·14薪档） | closed-loop-eval;scenario-gen;sensor-sim;carla;sim2real;corner-case;ad-interpret;rt-pipeline;simd | 40-70 |
| 具身智能 | 具身智能算法工程师 | Embodied VLM/VLA/VLN/世界模型 · 训练微调部署 | python;cpp;pytorch;vla;vlm;vln;world-model;lora;quant;prune;distill;slam;manipulation;ad-safety;ad-trajopt;agent-safety;anomaly-det;asr;closed-loop-eval;contrastive;cpt;cv-det;cv-feature;cv-seg;decision;digital-twin;dist-train;dqn;edge-infer;fault-recovery;fault-tolerance;grasp-6dof;hier-policy;hri-safety;humanoid;il;kinematics;latency-tuning;lt-memory;marl;memory;meta-learn;mm-fusion;mobile-robots;model-rl;motion-control;mpc;path-planning;planning;pointcloud;proprio-fusion;rl-ppo;rl-robot;ro-control;ro-dyn;ro-kin;robust-ctrl;rt-loop;sac;sensor-sim;sensors;sentiment;sim2real;synthetic-data;tts;vla-efficient;vla-rl | 80-128 |
| 具身智能 | 具身智能大模型算法专家 | VLA/世界模型体系设计 · Sim2Real/具身 RL · 从 0 到 1 搭建 | vla;vlm;world-model;long-horizon-state;ro-control;manipulation;dexterous;rl-robot;vla-rl;sim2real;offline-rl;semi-sup;distill;embodied-data;humanoid;marl;sft;rlhf;tf-attention;pytorch;isaac;gazebo | 75-120 |
| 具身智能 | 具身算法工程师（VLA） | 端到端 VLA 训练/推理框架 · 机械臂压缩部署 | python;cpp;pytorch;vla;vlm;tf-attention;dp;flow-match;il;rl-robot;manipulation;vla-efficient;quant;prune;distill;onnx-trt;dist-train;agent-safety;anomaly-det;asr;closed-loop-eval;cloud-edge;contrastive;cpt;cv-feature;decision;dexterous;dqn;edge-infer;fault-recovery;fault-tolerance;generalist-policy;hier-policy;humanoid;latency-tuning;memory;meta-learn;mm-fusion;model-merge;model-rl;motion-control;path-planning;planning;pointcloud;rl-ppo;ro-control;robust-ctrl;rt-loop;sac;sensors;synthetic-data;transformer;vla-rl | 52-91 |
| 具身智能 | VLA 算法工程师 | 视触觉融合 VLA 基座 · 柔性操作/长时序任务 · Sim2Real 真机落地（40-65K/月 ×15薪） | vla;vlm;dp;flow-match;il;sft;offline-rl;tactile;mm-fusion;manipulation;dexterous;contact-mech;ro-control;sim2real;isaac;teleop;embodied-data;data-aug;vla-efficient;agent-safety;anomaly-det;asr;closed-loop-eval;cloud-edge;contrastive;cpt;cv-feature;decision;dist-train;distill;dqn;edge-infer;fault-recovery;fault-tolerance;generalist-policy;hier-policy;humanoid;latency-tuning;memory;meta-learn;model-merge;model-rl;motion-control;path-planning;planning;pointcloud;prune;quant;rl-ppo;robust-ctrl;rt-loop;sac;sensors;synthetic-data;transformer;vla-rl | 60-97.5 |
| 具身智能 | 机器人操作算法工程师 | 机械臂+灵巧手灵巧操作 · 模仿/强化学习 skill 训练 · 仿真强化学习与蒸馏压缩 · sim2real 真机部署（具身操作 JD 50-80K·15薪） | manipulation;grasp-6dof;dexterous;il;rl-robot;dp;diffusion-rl;isaac;mujoco;sapien;sim2real;domain-rand;tactile;contact-mech;sysid;teleop;distill;artic-obj;deformable | 75-120 |
| 具身智能 | 机器人运动控制算法工程师 | RL 策略 × MPC · 动力学仿真/Sim2Real 校准（50-80K/月，薪数未标按 12 薪折算） | python;cpp;kinematics;ro-dyn;ro-control;mpc;rl-robot;rl-ppo;sac;mujoco;isaac;cuda;sim2real;domain-rand;manipulation;mobile-robots;humanoid;ros2;rt-loop | 60-96 |
| 具身智能 | 运动控制算法工程师（灵巧手） | 灵巧手正逆运动学 · 力位混合控制 · 传感状态估计 | dexterous;kinematics;ro-kin;ro-dyn;ro-control;contact-mech;tactile;sensors;ad-filter;manipulation | 75 |
| 具身智能 | 运动控制算法研发工程师 | 人形步态 RL 训练平台 · 仿真真机（25-50K/月，薪数未标按 12 薪折算） | humanoid;zmp;mobile-robots;rl-robot;rl-ppo;dqn;sim2real;mujoco;isaac | 30-60 |
| 具身智能 | 运动控制算法工程师（规控） | 机械臂/四足整机规控 · 轨迹规划与伺服控制全链路 | cpp;python;kinematics;ro-kin;ro-dyn;sysid;path-planning;motion-control;contact-mech;zmp;mobile-robots;manipulation;gazebo;isaac;ros2;ethercat;rt-loop;dyn-lib;ad-filter;mpc;il;rl-robot | 28-56 |
| 具身智能 | 机器人感知算法工程师 | 6D 位姿估计与场景理解 · 点云处理 · 本体感知融合 · 深度估计与视觉伺服（具身感知 JD） | pose-6d;depth-est;pointcloud;proprio-fusion;mm-fusion;cv-seg;cv-det;visual-servo;slam;nerf;gs;3d-gen;active-percep;spatial-reason | 50-85 |
| 具身智能 | 机器人数据工程师 | 遥操作采集与数据管线 · 演示数据增广 · 仿真合成数据 · 具身数据质量评估与跨本体混训（具身数据 JD） | teleop;embodied-data;ego-data;demo-aug;synthetic-data;data-quality;cross-embod;human-video-pretrain;lerobot;data-pipeline;sim2real | 40-70 |
| 具身智能 | 机器人系统工程师 | ROS2 实时部署与系统集成 · 策略-控制接口 · 实时控制回路 ·  EtherCAT 总线与端侧推理（具身系统 JD） | ros2;ipc;ethercat;rt-loop;policy-iface;jetson;edge-infer;docker;cpp;python;robot-sdk;fault-tolerance;observability;safety-layer | 45-80 |
| AI Agent | Agent 应用开发工程师 | 基于大模型的 Agent/Skill 架构与开发 · 任务规划/Function Calling/记忆机制 · Prompt/Context 工程 · RAG 与向量库（奥乐齐/电商 JD 20-70K） | python;js-ts;llm;vlm;agent-framework;prompt-eng;ctx-window;func-call;mcp;agent-skills;planning;reflection;memory;rag;embedding;vecdb;rerank;multi-agent;agent-lowcode;ai-coding;agent-eval | 30-105 |
| AI Agent | Agent 平台工程师 | 多智能体平台与基建 · 主从编排/共享黑板/子Agent派发 · 工具路由与并行调用 · Agent Harness 与可观测（平台 JD） | llm;agent-framework;multi-agent;orchestrator;blackboard;subagent-dispatch;agent-handoff;state-machine;consensus;tool-routing;parallel-call;idempotency;harness;observability;tracing;k8s;docker;cost-ctrl | 50-90 |
| AI Agent | 工具协议工程师 | MCP/A2A/Function Calling 接口集成 · MCP Server 开发 · OpenAPI/JSON-RPC · 权限分级与沙箱执行（JD 重点技能） | mcp;a2a;func-call;openapi;agent-skills;tool-routing;sandbox;perm-tiers;idempotency;js-ts;python;openapi | 40-75 |
| AI Agent | Agent 评测工程师 | 评测集/可观测/安全护栏 · Bad Case 分析与 Agent 效果评估 · LLM 全链路追踪 · 提示注入防御与幻觉抑制（JD 重点技能） | agent-eval;llm-eval;observability;tracing;hallucination;injection-defense;guardrails;agent-safety;bench-embodied;hitl;metrics;eval-ml | 40-75 |
| AI Agent | AI Agent 研发工程师 | 业务问题定义与归因 · Agent 架构设计与核心闭环工程 · 评测与观测体系 · 性能成本与稳定性治理（45-60K/月 ×16薪） | python;prompt-eng;ctx-window;func-call;react;planning;reflection;memory;rag;embedding;vecdb;rerank;agent-framework;multi-agent;mcp;agent-skills;hallucination;agent-safety;observability;agent-eval;llm-eval;agentops;cost-ctrl;vllm;infer-kv;ai-coding;sft;dpo;rlhf;distill | 72-96 |
| 工具平台 | 工具链开发工程师 | 大模型工具链设计/调试/监控 · 分布式训练与显存优化（猎聘 JD 25-35K·15薪） | cpp;python;pytorch;dist-train;vllm;infer-kv;quant;triton;observability;pipeline-orch;train-framework | 37.5-52.5 |
| 工具平台 | 仿真平台开发工程师 | 多物理引擎仿真内核 · 传感器仿真/GPU 并行训练 · USD 资产（猎聘 JD 35-65K·15薪） | cpp;python;isaac;mujoco;gazebo;ros2;sensor-sim;synthetic-data;scenario-gen;kinematics;ro-dyn;digital-twin;rl-lib | 52.5-97.5 |
| 工具平台 | 高性能计算工程师 | LLM 推理引擎优化 · CUDA/Triton 算子 · 分布式与量化加速（猎聘 JD 35-65K·15薪） | cpp;python;pytorch;cuda;triton;vllm;infer-kv;quant;dist-train;onnx-trt;cost-ctrl;transformer;tf-attention | 52.5-97.5 |
| 工具平台 | 平台基建工程师 | CI/CD 与 PaaS · K8s 集群 · Metrics/Trace/Log/Profile 可观测（猎聘 JD 35-55K·16薪） | k8s;docker;pipeline-orch;observability;cost-ctrl;data-system;agentops | 56-88 |
