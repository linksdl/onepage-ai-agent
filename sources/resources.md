# 外部资源导航（Resources）—— 唯一数据源，VSCode 直接编辑

> **本表是资源导航页 `/resources` 的唯一数据源**：参考的博客 / 专栏 / 学术 /
> 公号 / 视频 / 开源项目 / 文档 / 社区 / 课程 等外部资源统一在此登记，
> **一律指向最原始的一手链接**（官方文档、项目主页、arXiv 原文、作者博客…），
> **没有就填 —，不编造**。每条资源用「关联技能点」挂到技能库 id
> （分号分隔，sync 校验存在性），页面渲染技能 chip 直达 `/skills` 技能墙锚点。
> 改完运行 `python3 scripts/sync.py && hugo -s site` 自动刷新；
> 改动版本自动快照到 `sources/history/`。
>
> **用户铁律（2026-11-25）：任何被引用的外部资源都要记录到本表**——
> 新引用了什么（研究系列 / 博客文章 / 工具文档…）就补一行。
> 论文类走 `sources/papers.md` 专属台账（资源页「论文」组聚合渲染，
> 不在此表逐篇登记）；研究系列已在 `sources/research.md` 系列清单维护，
> **同时作为「专栏」类登记本表**（sync 交叉校验两表链接一致，改链接两处同改）。

## 字段说明（6 列）

| 列 | 说明 |
| --- | --- |
| id | 小写英文连字符，唯一键 |
| 名称 | 资源通行名称（英文资源保留原名） |
| 类型 | 博客 / 专栏 / 学术 / 公号 / 视频 / 开源项目 / 文档 / 社区 / 课程 |
| 链接 | 最原始的一手 URL，http(s) 开头；没有就填 —，不编造 |
| 说明 | 一句话：这是什么 + 为什么值得长期跟踪 |
| 关联技能点 | 技能点 id（分号分隔）；留 — = 暂无贴切技能（sync 提示补充） |

当前共 **46** 条（15 条种子开源项目/文档/学术源 + 26 条研究系列专栏 +
5 条课程平台；博客 / 公号 / 视频 / 社区 类**待用户投喂实际参考清单**后扩充）。

## 资源清单

| id | 名称 | 类型 | 链接 | 说明 | 关联技能点 |
| --- | --- | --- | --- | --- | --- |
| raschka-positional-embeddings | Understanding Positional Embeddings in Modern LLMs（Ahead of AI） | 博客 | https://magazine.sebastianraschka.com/p/understanding-positional-embeddings | Sebastian Raschka 系统梳理 LLM 位置编码：从 GPT-2 可学习绝对位置嵌入、原始 Transformer 正弦编码，到 RoPE 的二维旋转推导与「平移不变」性质，再对比 Partial RoPE、NoPE、可学习相对偏置等现代变体及其参数开销 | tf-pos;transformer;lm-objective |
| nvidia-wam-manipulation | Beyond VLAs: How World Action Models Reshape Robot Manipulation（NVIDIA 技术博客） | 博客 | https://developer.nvidia.com/blog/beyond-vlas-how-world-action-models-reshape-robot-manipulation/ | 解释世界动作模型（WAM）为何用视频世界模型替代 VLM 骨干：骨干自带物理先验，后训练只需做特化；介绍 Cosmos 3 的 MoT 全模态架构、Policy-DROID 策略的后训练结果与工作站/机载两档部署方案 | wam;vla;cosmos;world-model;vla-efficient |
| nvidia-alpamayo2-edge-av | Running AV Reasoning Models Within Onboard Compute and Latency Limits（NVIDIA 技术博客） | 博客 | https://developer.nvidia.com/blog/running-av-reasoning-models-within-onboard-compute-and-latency-limits/ | Alpamayo 2 Edge（2B 自适应推理 VLA）在 DRIVE AGX Thor 上把像素到轨迹时延压到 160–190 ms：按需生成推理内容、蒸馏 + 闭环强化学习后训练、TensorRT 与投机解码加速，以及 AlpaJudge 推理质量评估模型 | e2e-ad;driving-fm;latency-tuning;spec-decode;jetson |
| nvidia-halos-safe-av-eval | How to Evaluate Autonomous Vehicle Behavior and Safety Performance with NVIDIA Halos SAFE（NVIDIA 技术博客） | 博客 | https://developer.nvidia.com/blog/how-to-evaluate-autonomous-vehicle-behavior-and-safety-performance-with-nvidia-halos-safe/ | Halos SAFE 用仿真做自动驾驶安全评估的三个组件：Scenario Transfer 把行车记录里的危险交互迁入重建场景做压力测试，Safety Reasoner 用视觉语言模型给仿真事件分诊，Data Science 用控制变量法（Sim2Val / X4Val）收紧策略性能估计 | e2e-ad;ad-safety;closed-loop-eval;cosmos;vlm |
| nvidia-nccl-runtime-diagnostics | Solve NCCL Communication Issues Faster with Runtime Diagnostics（NVIDIA 技术博客） | 博客 | https://developer.nvidia.com/blog/solve-nccl-communication-issues-faster-with-runtime-diagnostics/ | NCCL 2.32 的运行时诊断：初始化阶段同步运行的主动诊断（含 ib_write_bw 带宽验证）与异步的 RAS 诊断（PCIe / 驱动 / NVLink 一致性、传输路径检测），附网卡被占用与单节点配置漂移两个排查实例 | dist-train;rl-lib;llm-system |
| nvidia-dynamo-rl-rollout | Reducing Rollout Bottlenecks in Reinforcement Learning with NVIDIA Dynamo（NVIDIA 技术博客） | 博客 | https://developer.nvidia.com/blog/reducing-rollout-bottlenecks-in-reinforcement-learning-with-nvidia-dynamo/ | 强化学习后训练中 rollout 生成的三个约束（最慢样本、重复前缀、权重新鲜度），以及 Dynamo 用 KV 感知路由、ModelExpress 增量权重分发和故障恢复分别应对的方式，含与 verl / NeMo RL / Slime / prime-rl 的集成 | rl-lib;rlhf;grpo;infer-kv;dist-train |
| pytorch-docs | PyTorch 官方文档 | 文档 | https://pytorch.org/docs/stable/ | 深度学习框架一手文档：API、教程、性能调优 | pytorch |
| hf-hub | Hugging Face | 文档 | https://huggingface.co/ | 模型 / 数据集 / Space 生态门户，多模态与具身模型集散地 | hf-stack |
| transformers | Transformers 库 | 开源项目 | https://github.com/huggingface/transformers | HF 神经网络库官方仓：预训练模型事实标准 | hf-stack |
| ros2-docs | ROS 2 文档 | 文档 | https://docs.ros.org/ | 机器人操作系统一手文档：节点 / 话题 / 导航栈 | ros2 |
| mujoco | MuJoCo | 开源项目 | https://github.com/google-deepmind/mujoco | DeepMind 物理仿真引擎，具身智能标准训练环境 | mujoco |
| isaac-lab | Isaac Lab | 开源项目 | https://github.com/isaac-sim/IsaacLab | NVIDIA 基于 Isaac Sim 的机器人学习框架（RL / IL / 多传感器） | isaac |
| groot | NVIDIA Isaac GR00T | 开源项目 | https://github.com/NVIDIA/Isaac-GR00T | NVIDIA 人形机器人基础模型（GR00T N 系列）开源仓 | humanoid |
| cosmos | NVIDIA Cosmos | 开源项目 | https://github.com/nvidia-cosmos | 物理 AI 世界基座模型官方组织仓（Tokenizer / Predict 等） | cosmos |
| lerobot | LeRobot | 开源项目 | https://github.com/huggingface/lerobot | HF 具身智能库：VLA 训练 / 数据集 / 真机示例 | lerobot |
| openx | Open X-Embodiment | 开源项目 | https://github.com/google-deepmind/open_x_embodiment | 21 机构 22 种本体的机器人数据集体开源项目 | cross-embod |
| vllm | vLLM | 开源项目 | https://github.com/vllm-project/vllm | PagedAttention 高吞吐 LLM 推理引擎 | vllm |
| mamba | Mamba (S6) | 开源项目 | https://github.com/state-spaces/mamba | 选择性状态空间模型官方实现（线性注意力家族） | mamba |
| genesis | Genesis | 开源项目 | https://github.com/Genesis-Embodied-AI/Genesis | 生成式物理仿真平台：可微仿真 + 生成式场景 | genesis |
| alphaxiv | alphaXiv | 学术 | https://www.alphaxiv.org/ | arXiv 论文聚合与讨论（本站论文采集信息源之一） | — |
| jiqizhixin | 机器之心 | 社区 | https://www.jiqizhixin.com/ | AI 技术媒体：论文快讯与产业动态（中文） | — |
| autodriving-heart | 自动驾驶之心 | 课程 | https://www.zdjszx.com/ | 自动驾驶 / 具身智能技术社区与课程平台（公众号生态），技能库部分技术点来源 | — |
| shenlan-academy | 深蓝学院 | 课程 | https://www.shenlanxueyuan.com/ | 机器人 / 自动驾驶在线课程学院，技能库部分技术点来源 | — |
| ml-survey | 机器学习综述 | 专栏 | https://tingdeliu.github.io/Machine-Learning-Survey/ | 研究系列 · 人工智能：机器学习基础体系综述 | knn;naive-bayes;hmm |
| dl-survey | 深度学习综述 | 专栏 | https://tingdeliu.github.io/Deep-Learning-Survey/ | 研究系列 · 人工智能：深度学习体系综述 | activation;loss-func;dl-opt |
| rl-survey | 强化学习综述 | 专栏 | https://tingdeliu.github.io/Reinforcement-Learning-Survey/ | 研究系列 · 人工智能：强化学习综述 | sparse-reward;diffusion-rl;vla-rl |
| hrl | 动手学强化学习 | 课程 | https://github.com/boyu-ai/Hands-on-RL | 伯禹《动手学强化学习》官方教程：从多臂老虎机到多智能体的完整中文强化学习教材 | rl-mdp;mc-td;dqn;rl-pg;a2c;rl-ppo;sac;il;mpc;model-rl;offline-rl;sparse-reward;marl;gail;bandit;dp-rl;ddpg |
| hcv | 动手学计算机视觉 | 课程 | https://github.com/boyu-ai/Hands-on-CV | 伯禹《动手学计算机视觉》官方教程：卷积与经典特征到拼接/分割/检测/标定/光流/双目/三维重建的完整中文教材 | dl-cnn;cv-feature;image-stitch;cv-seg;bovw;cv-det;human-pose;video-underst;camera-calib;optical-flow;depth-est;sfm-recon;image-filter;template-matching;edge-detection;corner-detection;feature-detect;semantic-seg;instance-seg |
| hnlp | 动手学自然语言处理 | 课程 | https://github.com/boyu-ai/Hands-on-NLP | 伯禹《动手学自然语言处理》官方教程：文本规范化/表示/分类/聚类/语言模型/序列到序列/预训练语言模型/序列标注/句法与语义篇章分析的完整中文教材 | tokenization;embedding;nlp-cls;ml-cluster;lm-objective;dl-rnn;mt;transformer;hf-stack;ner;syn-parse;coref |
| happy-llm | Happy-LLM：从零开始构建大语言模型 | 课程 | https://github.com/datawhalechina/happy-llm | Datawhale 开源教程：NLP 基础 → Transformer → 预训练语言模型 → 动手实现 LLaMA2 并预训练 → 训练流程实践 → 评测 / RAG / Agent → GRPO / On-Policy Distillation / Search-R1 / ReTool | embedding;transformer;lm-objective;llm;dist-train;sft;lora;rlhf;llm-eval;rag;agent-framework;grpo;distill;rlvr;rl-agent |

| llm-survey | LLM综述 | 专栏 | https://tingdeliu.github.io/LLM-Training-Survey/ | 研究系列 · 大小模型：LLM 训练综述 | llm |
| vlm-survey | VLM综述 | 专栏 | https://tingdeliu.github.io/VLM-Survey/ | 研究系列 · 大小模型：VLM 综述 | vlm |
| vla-survey | VLA综述 | 专栏 | https://tingdeliu.github.io/VLA-Survey/ | 研究系列 · 具身大脑：VLA 综述 | vla |
| vla-papers | VLA论文精读 | 专栏 | https://tingdeliu.github.io/VLA-Papers/ | 研究系列 · 具身大脑：VLA 论文精读 | vla |
| vln-survey | VLN综述 | 专栏 | https://tingdeliu.github.io/VLN-Survey/ | 研究系列 · 具身导航：VLN 综述 | vln |
| vln-papers | VLN论文精读：指令跟随篇 | 专栏 | https://tingdeliu.github.io/VLN-Papers/ | 研究系列 · 具身导航：指令跟随论文精读 | vln |
| vln-papers-extended | VLN论文精读：目标导航 | 专栏 | https://tingdeliu.github.io/VLN-Papers-Extended/ | 研究系列 · 具身导航：目标导航论文精读 | vln |
| vln-papers-outdoor | VLN论文精读：户外导航 | 专栏 | https://tingdeliu.github.io/VLN-Papers-Outdoor/ | 研究系列 · 具身导航：户外导航论文精读 | vln |
| agentic-nav-papers | VLN论文精读：Agent导航 | 专栏 | https://tingdeliu.github.io/Agentic-Navigation-Papers/ | 研究系列 · 具身导航：Agentic 导航论文精读 | vln |
| robot-nav-survey | 传统导航综述 | 专栏 | https://tingdeliu.github.io/Robot-Navigation-Survey/ | 研究系列 · 具身导航：经典机器人导航综述 | slam;path-planning |
| embodied-agent-survey | Embodied Agent综述 | 专栏 | https://tingdeliu.github.io/Embodied-Agent-Harness-Survey/ | 研究系列 · 具身Agent：Embodied Agent 综述 | harness;ipc;fault-tolerance |
| embodied-agent-papers | Embodied Agent论文精读 | 专栏 | https://tingdeliu.github.io/Embodied-Agent-Papers/ | 研究系列 · 具身Agent：论文精读 | harness |
| spatial-survey | 空间智能综述 | 专栏 | https://tingdeliu.github.io/Spatial-Intelligence-Survey/ | 研究系列 · 物理AI：空间智能综述 | spatial-reason;ff-3d;3d-gen;3d-llm |
| spatial-papers | 空间智能论文精读 | 专栏 | https://tingdeliu.github.io/Spatial-Intelligence-Papers/ | 研究系列 · 物理AI：空间智能论文精读 | ff-3d;3d-gen;3d-llm |
| world-models-survey | 世界模型 | 专栏 | https://tingdeliu.github.io/World-Models-Survey/ | 研究系列 · 物理AI：世界模型综述 | world-model |
| ai-agent-survey | AI Agent综述 | 专栏 | https://tingdeliu.github.io/AI-Agent-Survey/ | 研究系列 · AI Agent：AI Agent 综述 | react;code-as-action;agent-framework |
| harness-engineering | Harness Engineering | 专栏 | https://tingdeliu.github.io/Harness-Engineering/ | 研究系列 · AI Agent：Harness 工程指南 | harness |
| ad-datasets | 自动驾驶数据集 | 专栏 | — | 研究系列 · 数据基石：自动驾驶数据集（占位，待补一手链接） | — |
| embodied-datasets | 具身智能数据集 | 专栏 | — | 研究系列 · 数据基石：具身智能数据集（占位，待补一手链接） | embodied-data |
| embodied-benchmark | 具身Benchmark | 专栏 | — | 研究系列 · 工程实践：具身 Benchmark（占位，待补一手链接） | — |
| ad-benchmark | 自动驾驶Benchmark | 专栏 | — | 研究系列 · 工程实践：自动驾驶 Benchmark（占位，待补一手链接） | — |
| ros2-survey | ROS/ROS2核心架构指南 | 专栏 | https://tingdeliu.github.io/ROS2-Survey/ | 研究系列 · 工程实践：ROS2 架构指南 | ros2 |
| python-eng-survey | Python工程实践指南 | 专栏 | https://tingdeliu.github.io/Python-Engineering-Survey/ | 研究系列 · 工程实践：Python 工程指南 | python |
| d2l | 动手学深度学习 | 课程 | https://d2l.ai | 李沐等编著免费开源教材，Transformer 完整章节与 PyTorch 实现（中文版 zh.d2l.ai） | transformer;dl-cnn;dl-rnn;dl-train;numpy;pandas;math-calc;pt-autograd;math-prob;pytorch;pt-data;norm;residual |
| cs224n | Stanford CS224N | 课程 | https://web.stanford.edu/class/cs224n/ | NLP 深度学习课程，涵盖 Transformer 原理与应用 | transformer;tokenization |
| cs25 | Stanford CS25 | 课程 | https://web.stanford.edu/class/cs25/ | Transformers United：Transformer 各领域应用专题课 | transformer |
| karpathy-z2h | Neural Networks: Zero to Hero | 视频 | https://karpathy.ai/zero-to-hero.html | Karpathy YouTube 系列，从零实现 GPT/nanoGPT | transformer;pytorch |
| b3-gpt | 3Blue1Brown | 视频 | https://www.3blue1brown.com | 神经网络 / GPT 可视化视频系列（But what is a GPT?） | transformer |
| illustrated-transformer | The Illustrated Transformer | 博客 | https://jalammar.github.io/illustrated-transformer/ | Jay Alammar 图文可视化讲解，入门必读 | transformer |
| illustrated-gpt2 | The Illustrated GPT-2 | 博客 | https://jalammar.github.io/illustrated-gpt2/ | 自回归 Transformer 可视化解读 | transformer;lm-objective |
| lilian-attention | Attention? Attention! | 博客 | https://lilianweng.github.io/posts/2018-06-24-attention/ | Lilian Weng 系统梳理 Attention 机制发展历史 | tf-attention |
| annotated-transformer | The Annotated Transformer | 博客 | http://nlp.seas.harvard.edu/annotated-transformer/ | Harvard NLP 逐行注释的 Transformer PyTorch 实现 | transformer;pytorch |
| deeplearningbook | Deep Learning | 学术 | https://www.deeplearningbook.org | Goodfellow 深度学习经典教材官方页 | dl-cnn;dl-rnn |
| arxiv | arXiv | 学术 | https://arxiv.org | 预印本库（cs.CL / cs.LG / cs.CV 论文一手来源） | — |
| semanticscholar | Semantic Scholar | 学术 | https://www.semanticscholar.org | AI 驱动学术搜索与引用网络分析 | — |
| pwc | Papers with Code | 社区 | https://paperswithcode.com | 论文 + 代码 + 基准排行榜 | — |
| hf-daily-papers | HF Daily Papers | 社区 | https://huggingface.co/papers | 社区投票每日热门论文精选 | — |
| nanogpt | nanoGPT | 开源项目 | https://github.com/karpathy/nanoGPT | ~300 行完整 GPT 训练与推理，最佳入门实现 | transformer;pytorch |
| minbpe | minbpe | 开源项目 | https://github.com/karpathy/minbpe | BPE tokenizer 最小实现 | tokenization |
| bertviz | BertViz | 开源项目 | https://github.com/jessevig/bertviz | Attention 交互可视化（Head / Model / Neuron View） | tf-attention |
| transformerlens | TransformerLens | 开源项目 | https://github.com/TransformerLensOrg/TransformerLens | Transformer 机械化可解释性分析框架 | tf-attention |
| xformers | xformers | 开源项目 | https://github.com/facebookresearch/xformers | Meta 高效注意力组件库（FlashAttention 集成） | tf-attention;triton |
| llama-cpp | llama.cpp | 开源项目 | https://github.com/ggerganov/llama.cpp | CPU/边缘友好 LLM 推理，GGUF 多精度量化 | quant;edge-infer |
| apollo | Apollo | 文档 | https://apollo.baidu.com | 百度全栈自动驾驶开源平台官方教程（安装到模块开发） | e2e-ad;path-planning;ro-control |
| autoware | Autoware | 文档 | https://autoware.org | Tier IV 主导开源自动驾驶框架，ROS2 生态学术友好 | ad-overview;ros2 |
| openpilot | openpilot | 开源项目 | https://github.com/commaai/openpilot | Comma.ai 开源 L2 驾驶辅助，端到端工程实现参考 | e2e-ad |
| carla-res | CARLA | 开源项目 | https://carla.org | 开源自动驾驶仿真平台（Unreal Engine，CARLA Leaderboard 评估） | carla;e2e-ad |
| mit-sdcs | MIT 6.S094 | 课程 | https://selfdrivingcars.mit.edu | Lex Fridman 深度学习与自动驾驶公开课 | ad-overview |

| feai-course | 具身智能基础（Foundation of Embodied AI） | 课程 | https://github.com/zengxiong111/Foundation_of_Embodied_AI | 南科大 zengxiong 具身智能系统课程：24主题/理论-工程-Agent三部分，本站技能库按教材视图的骨架来源 | vla;rl-ppo;sac;model-rl;agent-framework |
| hf-trl | TRL | 开源项目 | https://github.com/huggingface/trl | HF 强化学习库：SFT/GRPO/DPO 等后训练算法官方实现 | sft;grpo;rlhf-robot |
| hf-peft | PEFT | 开源项目 | https://github.com/huggingface/peft | HF 参数高效微调库：LoRA/QLoRA 等官方实现 | lora;sft |
| hf-smolagents | smolagents | 开源项目 | https://github.com/huggingface/smolagents | HF 轻量 Agent 框架：代码智能体官方实现 | agent-framework;harness |
| hf-agents-course | HF Agents Course | 课程 | https://huggingface.co/learn/agents-course | Hugging Face 官方智能体课程：从入门到 LangGraph/LlamaIndex | agent-framework;func-call;react |
| build-coding-agent | Build a Coding Agent from Scratch | 课程 | https://building-a-coding-agent-from-scratch-course.decodingai.com/ | 从零构建编码智能体的系统课程：Harness/工具/上下文工程 | harness;agent-skills |
| vercel-agent-harness | AI Agent Harness (Vercel) | 文档 | https://vercel.com/academy/build-ai-agent-harness | Vercel Academy 智能体运行时框架教程 | harness;agent-framework |
| hexashell | HexaShell | 开源项目 | https://github.com/HexaFuture/HexaShell | 具身智能体统一机器人运行时框架（会话/运动/仿真/真机） | robot-overview;rt-loop;planning |
| fast-rua | Fast-RUA | 开源项目 | https://github.com/roboterax/Fast-RUA | 机器人通用智能体框架：SFT/RL/真机部署全链路 | agent-framework;rlhf-robot;teleop |
| rlinf | RLinf | 开源项目 | https://github.com/RLinf/RLinf | 具身强化学习框架：π0/SAC/扩散RL训练与RTC实时推理 | vla-rl;sac;rt-loop |
| rlinf-docs | RLinf 文档 | 文档 | https://rlinf.readthedocs.io/ | RLinf 官方文档：RTC/真机/新机器人接入指南 | vla-rl;rt-loop |
| mujoco-playground | MuJoCo Playground | 开源项目 | https://github.com/google-deepmind/mujoco_playground | DeepMind JAX 版机器人强化学习环境套件 | mujoco;rl-robot;quadruped-rl |
| mujoco-menagerie | MuJoCo Menagerie | 开源项目 | https://github.com/google-deepmind/mujoco_menagerie | DeepMind 高质量机器人模型资产库 | mujoco;ro-dyn |
| newton-physics | Newton Physics | 开源项目 | https://github.com/Newton-Physics/newton | NVIDIA 开源可微物理仿真引擎 | sim2real;ro-dyn;genesis |
| isaac-lab-docs | Isaac Lab 文档 | 文档 | https://docs.nvidia.com/isaaclab/ | NVIDIA Isaac Lab 官方文档：物理后端/执行器/资产 | isaac;rl-robot |
| rsl-rl | RSL RL | 开源项目 | https://github.com/leggedrobotics/rsl_rl | -legged robotics 足式机器人强化学习库 | quadruped-rl;rl-robot |
| spinningup | OpenAI Spinning Up | 课程 | https://spinningup.openai.com/ | OpenAI 强化学习教学项目：PPO/SAC 从推导到实现 | rl-ppo;sac;rl-pg |
| berkeley-deeprl | Berkeley Deep RL Course | 课程 | https://rail.eecs.berkeley.edu/deeprlcourse/ | Berkeley 深度强化学习公开课：价值学习/策略梯度讲义 | rl-ppo;sac;dqn |
| cs224r | Stanford CS224R | 课程 | https://cs224r.stanford.edu/ | Stanford 深度强化学习课程：off-policy/actor-critic/q-learning | a2c;dqn;rl-ppo |
| modern-robotics | Modern Robotics | 课程 | https://modernrobotics.northwestern.edu/ | Northwestern 现代机器人学公开课：运动学与动力学 | ro-dyn;kinematics;ro-control |
| underactuated | Underactuated Robotics | 课程 | https://underactuated.mit.edu/ | MIT 欠驱动机器人公开课：多体动力学与最优控制 | ro-dyn;robot-numopt;motion-control |
| featherstone-spatial | Spatial Vectrics (Featherstone) | 文档 | https://royfeatherstone.org/spatial/index.html | Featherstone 空间矢量经典教材官网：机器人动力学权威参考 | ro-dyn;kinematics |
| realtime-chunking | Real-Time Chunking | 开源项目 | https://www.pi.website/research/real_time_chunking | Physical Intelligence 实时动作分块项目主页 | rt-loop;vla-efficient |
| moveit2 | MoveIt 2 | 开源项目 | https://moveit.picknik.ai/ | ROS 2 运动规划框架官方文档 | planning;ros2;moveit |
| easy-handeye | easy_handeye2 | 开源项目 | https://github.com/marcoesposito1988/easy_handeye2 | ROS 2 手眼标定开源工具 | hand-eye-calib |
| kalibr | Kalibr | 开源项目 | https://github.com/ethz-asl/kalibr | ETH 多传感器标定工具箱（相机-IMU/多相机） | multisensor-calib;hand-eye-calib |
| ethercat | EtherCAT | 文档 | https://www.ethercat.org/en/technology.html | EtherCAT 工业实时总线官方技术介绍 | ethercat;rt-loop |
| git-pro | Pro Git 中文版 | 文档 | https://git-scm.com/book/zh/v2 | Pro Git 官方中文书：版本控制权威指南 | git |
| opencv-calib | OpenCV Calib3d | 文档 | https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html | OpenCV 相机标定与三维重建官方文档 | hand-eye-calib;cv-feature |
| sam2 | SAM 2 | 开源项目 | https://github.com/facebookresearch/sam2 | Meta Segment Anything 2 官方实现：视频/图像分割 | cv-seg;vit |
| foundationpose | FoundationPose | 开源项目 | https://github.com/NVlabs/FoundationPose | NVIDIA 6D 位姿估计基础模型官方实现 | pose-6d;3d-gen |
| groundingdino | Grounding DINO | 开源项目 | https://github.com/IDEA-Research/GroundingDINO | IDEA 开放词汇目标检测（文本驱动）官方实现 | open-vocab;cv-det |
| gr00t-wbc | GR00T WholeBodyControl | 开源项目 | https://github.com/NVlabs/GR00T-WholeBodyControl | NVIDIA GR00T 人形机器人全身控制官方实现 | humanoid-wholebody;vla |
| pi-openpi | OpenPI (π0/π0.5) | 开源项目 | https://github.com/Physical-Intelligence/openpi | Physical Intelligence 流匹配 VLA 官方实现（pi0/pi0.5） | vla;flow-match |
| sklearn-cv | scikit-learn 交叉验证文档 | 文档 | https://scikit-learn.org/stable/modules/cross_validation.html | 官方文档：k 折交叉验证与多种划分策略的用法 | ml-basics |
| pytorch-transfer | PyTorch 迁移学习教程 | 文档 | https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html | 官方教程：预训练网络的特征提取与微调 | transfer-learning |
| insightface | InsightFace | 开源项目 | https://github.com/deepinsight/insightface | 开源人脸分析库：检测、对齐、特征嵌入 | face-recog |
| vllm-docs | vLLM 官方文档 | 文档 | https://docs.vllm.ai/ | 大模型推理服务引擎文档：安装、批量推理、量化与参数 | llm-deploy |
| cjig-avatar | 音频驱动的数字人技术进展 | 学术 | https://www.cjig.cn/zh/article/doi/10.11834/jig.260103 | 中国图象图形学报综述：二维、三维数字人与音频驱动说话人 | avatar-gen |
| flame | FLAME 参数化头部模型 | 开源项目 | https://flame.is.tue.mpg.de/ | FLAME 官方主页：解耦形状、表情、姿态的头部模型 | avatar-gen |
| ostep | Operating Systems: Three Easy Pieces | 文档 | https://pages.cs.wisc.edu/~remzi/OSTEP/ | 免费的操作系统教材，覆盖虚拟化、并发、持久化 | os |
| py-multiprocessing | Python multiprocessing 文档 | 文档 | https://docs.python.org/3/library/multiprocessing.html | 官方文档：基于进程的并行 | os |
| py-socket | Python socket 文档 | 文档 | https://docs.python.org/3/library/socket.html | 官方文档：底层网络套接字接口 | network |

| dwa-paper | 动态窗口法 | 学术 | https://ieeexplore.ieee.org/document/609927 | Fox、Burgard、Thrun 的动态窗口法原始论文（IROS 1997） | mobile-robots |
| orb-slam-paper | ORB-SLAM：通用精确的开源 SLAM 系统 | 学术 | https://doi.org/10.1109/TRO.2015.2463671 | ORB-SLAM 原始论文（IEEE T-RO 2015）：特征点法视觉 SLAM 的三线程结构 | slam;feature-detect |
| kubernetes-docs | Kubernetes 官方文档 | 文档 | https://kubernetes.io/zh-cn/docs/home/ | 容器编排官方文档：Pod、调度、扩缩容与故障恢复 | k8s |
| affective-computing | Affective Computing（MIT Press） | 文档 | https://mitpress.mit.edu/9780262661157/affective-computing/ | Picard《情感计算》专著，情感识别与情感交互的基础 | sentiment |
| iso-ts-15066 | ISO/TS 15066 协作机器人安全规范 | 文档 | https://www.iso.org/standard/62996.html | 协作机器人安全准则：功率与力限制、速度与间距监测等 | hri-safety |
| maxq-paper | MAXQ：分层强化学习的值函数分解 | 学术 | https://doi.org/10.1613/jair.639 | Dietterich 提出的 MAXQ 分解原始论文（JAIR 2000） | hier-policy |
| ros2-concepts | ROS 2 概念文档 | 文档 | https://docs.ros.org/en/humble/Concepts.html | ROS 2 官方概念说明：节点、话题、服务、DDS 通信与执行器 | ros2 |
| cbf-paper | 基于控制屏障函数二次规划的安全关键系统控制 | 学术 | https://doi.org/10.1109/TAC.2016.2638961 | Ames 等的控制屏障函数安全滤波器论文（IEEE TAC 2016） | safety-layer |
| trolley-science | 自动驾驶汽车的社会困境 | 学术 | https://doi.org/10.1126/science.aaf2654 | Bonnefon 等关于自动驾驶电车难题的 Science 论文（2016） | responsible-ai |
| tensorrt-docs | NVIDIA TensorRT 文档 | 文档 | https://docs.nvidia.com/tensorrt/ | TensorRT 推理引擎官方文档：量化、算子融合与内核自动调优 | onnx-trt |
| apf-paper | 实时避障的操作臂实时控制 | 学术 | https://doi.org/10.1177/027836498600500106 | Khatib 的人工势场法原始论文（IJRR 1986） | path-planning |
| astar-paper | 启发式搜索的 A* 算法 | 学术 | https://doi.org/10.1109/TSSC.1968.300136 | Hart、Nilsson、Raphael 的 A* 原始论文（1968） | algo-graph |
| iec-61882 | IEC 61882:2016 危险与可操作性研究（HAZOP）应用指南 | 文档 | https://webstore.iec.ch/en/publication/24321 | HAZOP 分析的国际标准：引导词、偏差分析与风险识别流程 | hri-safety |
| pcl-docs | Point Cloud Library 文档 | 文档 | https://pointclouds.org/documentation/ | 点云库 PCL 官方文档：滤波、配准、分割与关键点提取 | pointcloud |
| feedback-systems | Feedback Systems（第二版） | 文档 | https://fbswiki.org/wiki/index.php/Feedback_Systems:_An_Introduction_for_Scientists_and_Engineers | Åström 与 Murray 反馈控制系统教材，官方免费全文，PID 与稳定性分析 | ro-control |
| modern-robotics-book | Modern Robotics（教材官网） | 文档 | https://modernrobotics.northwestern.edu/nu-gm-book-resource/ | Lynch 与 Park《Modern Robotics》教材与公开课，覆盖运动学、动力学、控制与规划 | kinematics;ro-dyn;ro-control |
| zhang-calibration | 一种灵活的相机标定新技术 | 学术 | https://doi.org/10.1109/34.888718 | 张正友标定法原始论文（TPAMI 2000） | camera-calib |
| genai-measures | 《生成式人工智能服务管理暂行办法》 | 文档 | https://www.cac.gov.cn/2023-07/13/c_1690898327029107.htm | 国家网信办等七部门 2023 年发布的生成式人工智能服务管理办法 | responsible-ai |
| cuda-docs | NVIDIA CUDA 工具包文档 | 文档 | https://docs.nvidia.com/cuda/ | CUDA 编程模型与 GPU 加速的官方文档 | cuda |
| gazebo-docs | Gazebo 官方文档 | 文档 | https://gazebosim.org/docs | Gazebo 仿真器文档：物理引擎、传感器插件与 ROS 集成 | gazebo |
| planning-algorithms | Planning Algorithms | 文档 | http://planning.cs.uiuc.edu/ | LaValle 运动规划教材，官方免费全文，覆盖图搜索、采样规划与动力学约束规划 | path-planning |
| sutton-barto | Reinforcement Learning: An Introduction（第二版） | 文档 | http://incompleteideas.net/book/the-book-2nd.html | Sutton 与 Barto 强化学习教材，官方免费全文 | rl-mdp;mc-td;dp-rl |
| mujoco-docs | MuJoCo 官方文档 | 文档 | https://mujoco.readthedocs.io/ | MuJoCo 物理引擎文档：接触与摩擦模型、传感器、并行仿真 | mujoco |
| isolation-forest-paper | Isolation Forest | 学术 | https://doi.org/10.1109/ICDM.2008.17 | Liu 等的孤立森林原始论文（ICDM 2008） | anomaly-det |
| isaac-sim-docs | NVIDIA Isaac Sim 文档 | 文档 | https://docs.isaacsim.omniverse.nvidia.com/ | Isaac Sim 仿真平台文档：物理、渲染、多机器人与大规模仿真 | isaac |
| hand-eye-paper | 机器人手眼标定 | 学术 | https://doi.org/10.1109/70.326576 | Park 与 Martin 的手眼标定论文（IEEE T-RA 1994） | hand-eye-calib |
| options-paper | 在时间扩展动作间进行规划的 MDP 与半 MDP | 学术 | https://doi.org/10.1016/S0004-3702(99)00052-1 | Sutton 等提出 Options 框架的原始论文（Artificial Intelligence 1999） | hier-policy |
| rrt-paper | RRT：快速探索随机树 | 学术 | https://doi.org/10.1177/02783640122067453 | LaValle 与 Kuffner 的 RRT 原始论文（IJRR 2001） | path-planning |
| sift-paper | SIFT：独特的图像尺度不变特征 | 学术 | https://doi.org/10.1023/B:VISI.0000029664.99615.94 | Lowe 的 SIFT 原始论文（IJCV 2004） | feature-detect |
| ukf-paper | 无迹卡尔曼滤波 | 学术 | https://doi.org/10.1109/JPROC.2003.823141 | Julier 与 Uhlmann 关于无迹卡尔曼滤波的综述性论文（Proceedings of the IEEE 2004） | ad-filter |
| iso-13482 | ISO 13482 个人护理机器人安全要求 | 文档 | https://www.iso.org/standard/53820.html | 个人护理机器人的安全标准：物理安全、风险评估与用户保护 | hri-safety |
| probabilistic-robotics | Probabilistic Robotics（MIT Press） | 文档 | https://mitpress.mit.edu/9780262201629/probabilistic-robotics/ | Thrun 等《概率机器人》，覆盖递归状态估计（KF/EKF/PF）、定位与建图 | ad-filter;slam |
| iso-10218 | ISO 10218-1:2025 工业机器人安全要求 | 文档 | https://www.iso.org/standard/73933.html | 工业机器人安全标准：设计、集成、保护距离与验证 | hri-safety |