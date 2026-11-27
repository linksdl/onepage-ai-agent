# 素材留档：领域技能标签体系六份 + 工具层（2026-11-24）

用户提供 6 份标签体系（打标用，业界通用名）：四大领域 + 人工智能 L0 总表 +
工具层（用户明确"这个属于 工具平台 领域"→ 新增第 6 领域）。
本文件记录提取与归类决策。原素材全文见对话记录；
脚本留档 `/tmp/apply_{agent,embodied,ad,llm,ai_l0,tools}_taxonomy.py`。

## 一、领域子领域结构决策

| 领域 | 用户分类数 | 落库子领域 |
| --- | --- | --- |
| 工具平台（第 6 领域，2026-11-24 晚定） | 〇+四 | 编程语言 / 工具使用 / 工程优化 / 仿真平台（均自 人工智能 迁入；仿真平台三领域跨挂）+ 大模型工具链 / Agent 工具链 / 机器人工具链 / 智驾工具链（新） |

| 领域 | 用户分类数 | 落库子领域（用户分类 + 补充保留） |
| --- | --- | --- |
| AI Agent | 6 | 模型与推理 / 工具与协议 / 记忆与知识 / 多智能体编排 / 质量与安全 / 工程与部署（旧 6 类全替换） |
| 具身智能 | 6 | 模型与学习范式 / 动作空间与控制 / 感知与表征 / 数据与训练基建 / 系统与部署 / 评测与安全（旧 10 类删）；补充保留 机器人数学 / 仿真平台 |
| 自动驾驶 | 7 | 感知 / 预测与决策 / 规划与控制 / 端到端与学习范式 / 数据与仿真 / 系统与工程 / 评测与安全；补充保留 概述与体系 / 定位 / 数学与控制 |
| 大小模型 | 6 | 预训练 / 后训练与对齐 / 轻量化与压缩 / 推理与部署 / 大小模型协同 / 大模型应用与工程（LLM/VLM/检索增强 并入，系统与落地→大模型应用与工程） |
| 人工智能 | 9（L0） | 机器学习 / 深度学习 / 计算机视觉 / 自然语言处理（填实）/ 多模态（新）/ AI 工程化（新）；三/七/八类为 大小模型/AI Agent/具身智能 L1 子树引用，不重复建点 |

## 二、跨领域同一技能合并（用户指令：不同领域下同名技能 = 同一技能点，双挂）

- 工具层判例：SGLang/Ollama→vllm/edge-infer note；LlamaIndex→rag；Neo4j→kg；
  LangSmith/Langfuse→tracing；Postman→openapi；ALOHA/UMI→teleop；cuRobo→moveit；
  gsplat/Nerfstudio→gs/nerf；Omniverse→digital-twin；autoware/DRIVE Sim→ad-datasets；
  MMDetection3D/OpenPCDet 建新点 ad-percep-lib（含 BEVFusion）
- 每个技能点至多挂 1 条 工具平台 子领域（4 条工具链同属工具平台，多挂会域内重复出牌）；
  train-framework/onnx-trt 因此从 工程优化 改挂 大模型工具链

- **评测与安全**：具身/自驾两份体系同名 → 合并为一个跨领域子领域（具身智能+自动驾驶）
- **tf-kv 并入 infer-kv**（KV Cache 原理+优化同一技能）
- **VLA for Driving 并入 vla**（双挂 模型与学习范式+端到端与学习范式）
- **Risk Assessment（自驾）并入 risk-pred**（双挂 评测与安全+预测与决策）
- pt-amp / dist-train / quant / prune / distill / onnx-trt（原 工程优化）→ 双挂 预训练/轻量化与压缩/推理与部署
- model-routing（Agent 工程与部署）→ 双挂 大小模型协同；prompt-eng / func-call / agentops → 双挂 大模型应用与工程
- rag 族（检索增强）→ 大模型应用与工程 + 记忆与知识；embedding → +自然语言处理；dialog-mgmt → +自然语言处理
- data-loop → +AI 工程化（数据飞轮=数据闭环）；safety-align → +AI 工程化；moe → +深度学习
- il → +端到端与学习范式；world-model / mpc / ilqr / path-planning / ros2 / mm-fusion / depth-est / pose-6d / nerf / gs / sim2real / domain-rand / synthetic-data → 按体系双挂
- **工程优化 取消 大小模型 领域归属**（避免与 轻量化与压缩/推理与部署 域内重复出牌），保留 人工智能/自动驾驶/具身智能

## 三、新增技能点（5 体系共 109 个，来源标注于表格「来源」列）

- Agent 体系 35：reflection、reflexion、tot、planning、think-budget、dialog-mgmt、agent-skills、a2a、tool-routing、parallel-call、sandbox、idempotency、openapi、rag（组合 embedding+vecdb+rerank）、ctx-compress、ctx-window、lt-memory、kg、orchestrator、pipeline-orch、blackboard、subagent-dispatch、agent-handoff、state-machine、consensus、tracing、guardrails、hitl、hallucination、injection-defense、perm-tiers、spec-decode、model-routing、observability、agentops
- 具身体系 32：rlhf-robot、lam、jepa、embodied-scaling、generalist-policy、hier-policy、ttc-action、unified-action、fast-token、pose-6d、depth-est、vis-token、spatial-reason、proprio-fusion、mm-fusion、active-percep、ego-data、cross-embod、data-quality、synthetic-data、human-video-pretrain、demo-aug、rt-loop、policy-iface、safety-layer、fault-recovery、bench-embodied、eval-protocol、s2r-gap、risk-pred、anomaly-det、hri-safety
- 自驾体系 16：radar、lane-det、traffic-elem、corner-case、occ-flow、behavior-pred、pred-plan-joint、closed-loop-eval、driving-fm、auto-labeling、scenario-gen、rt-pipeline、ota-fleet、ad-guardrail、ad-interpret、hmi
- 大小模型体系 16：data-pipeline、scaling-law、train-framework、train-stability、cpt、rlvr、reasoning-train、safety-align、model-merge、slm、edge-infer、latency-tuning、cascade、cloud-edge、semantic-cache、cost-ctrl
- 人工智能 L0 27：feat-eng、imbalanced、automl、meta-learn、fed-learn、norm、gan-vae、diffusion、gnn、t2i、t2v、asr、tts、audio-lm、omni、ocr、img-edit、open-vocab、nlp-cls、ner、mt、summ、ie、sentiment、mlops、model-monitor、eval-ml
- 工具平台 16：go-lang、rust、java、js-ts、k8s、pytorch（复合：pt-autograd/pt-data/pt-amp/pt-ckpt）、hf-stack、ft-tools、agent-lowcode、lerobot、rl-lib、robot-sdk、dyn-lib、jetson、ad-percep-lib、can-tools

## 四、折叠映射（素材条目 → 既有技能点，不新建）

- Motion Forecasting→traj-pred；Occupancy→occupancy；Sensor Fusion→ad-filter/mm-fusion；Camera-based→bev/det-3d；E2E Perception→e2e-ad
- Planner Design（lattice/EM）→ad-trajopt/path-planning；Longitudinal & Lateral→ad-control；Redundancy & Fallback→production；Regulatory→ad-safety；Open-loop Benchmarks→ad-datasets
- IL/RL for Driving→il/e2e-ad；Data Mining→data-loop；Edge-Cloud→v2x；Onboard Inference→onnx-trt；Middleware（CyberRT/DDS）→ros2；Time Sync→sensors
- L0 三（大语言模型）全部→大小模型域既有；七/八→Agent/具身域既有
- Batching & Scheduling→vllm；Speculative Collaboration→spec-decode；Agent with Model Tiering→model-routing；偏好数据工程→rlhf；Multimodal Pre-training→vlm
- Normalizing Flows→flow-match；Sparsity（2:4）→prune；Low-rank→lora；Video Generation（CV）→t2v；Semantic Search→embedding
- FlashAttention/MLA（Agent 工程与部署）→tf-attention（深度学习+推理与部署）

## 五、暂定项（用户后续可调整）

- **Go/Rust/Java/JS/K8s 由"不入库"解禁**（用户工具层体系明确列为 JD 技能；
  原通用工程跳过规则仅剩纯物理学科等）
- ALOHA/UMI 未单独建点（并入 teleop note）；TensorRT-LLM 并入 onnx-trt note

- driving-fm（驾驶基础模型）与 generalist-policy（通用策略基座）暂分立，均为"领域基础模型"思路，可考虑合并
- rt-pipeline（自驾实时流水线）与 rt-loop（具身实时控制回路）暂分立；ad-guardrail 与 safety-layer 暂分立
- 知识图谱 / 推荐系统 子领域仍空置（L0 未覆盖，待素材）
- 多模态子领域归 人工智能（L0 结构）；VLM 类技能主挂在 大小模型 预训练，VLM 条目经"多模态"双挂
