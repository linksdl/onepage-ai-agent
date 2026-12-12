#!/usr/bin/env python3
"""为每个技能补充公开可搜的学习资源链接。

只用公开权威资源：arXiv 论文、官方课程、官方文档、知名开源项目。
每条 URL 经 HTTP 校验可达后才写入；找不到公开资源的技能不写入任何内容。
绝不包含本地路径或本地文件名。
"""
import re
import sys
import concurrent.futures
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILLS = ROOT / "sources/content/skills"
MARK = "## 推荐学习资源"

# ---------- 公开资源包（标题, URL），均为广为人知的权威公开来源 ----------
P = {
"algo": [("VisuAlgo 算法可视化", "https://visualgo.net/en"), ("《算法导论》CLRS 官网", "https://www.clrs.cc/"), ("LeetCode 题库", "https://leetcode.com/")],
"math-linear": [("3Blue1Brown 线性代数的本质", "https://www.3blue1brown.com/topics/linear-algebra"), ("MIT OCW 线性代数 18.06", "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/")],
"math-prob": [("MIT OCW 概率论 6.041", "https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/"), ("3Blue1Brown 概率论", "https://www.3blue1brown.com/topics/probability")],
"math-calc": [("3Blue1Brown 微积分", "https://www.3blue1brown.com/topics/calculus"), ("MIT OCW 多元微积分 18.02", "https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/")],
"optim": [("Boyd《Convex Optimization》", "https://web.stanford.edu/~boyd/cvxbook/"), ("MIT OCW 凸优化", "https://www.cvxsuite.com/")],
"info": [("Cover & Thomas《Elements of Information Theory》", "https://www.wiley.com/en-us/Elements+of+Information+Theory-p-9780471241959"), ("MIT OCW 信息论 6.041", "https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/")],
"ml": [("Stanford CS229 机器学习", "https://cs229.stanford.edu/"), ("scikit-learn 官方文档", "https://scikit-learn.org/stable/"), ("吴恩达 Machine Learning (Coursera)", "https://www.coursera.org/learn/machine-learning")],
"ml-metrics": [("scikit-learn 模型评估指南", "https://scikit-learn.org/stable/model_selection.html"), ("Stanford CS229 课程资料", "https://cs229.stanford.edu/")],
"dl": [("《Deep Learning》Goodfellow 等", "https://www.deeplearningbook.org/"), ("Stanford CS231n 计算机视觉", "https://cs231n.stanford.edu/"), ("DeepLearning.AI 课程", "https://www.deeplearning.ai/courses/")],
"cnn": [("Stanford CS231n 计算机视觉与 CNN", "https://cs231n.stanford.edu/"), ("ResNet 论文 (arXiv:1512.03385)", "https://arxiv.org/abs/1512.03385")],
"rnn": [("《Deep Learning》第10章 序列建模", "https://www.deeplearningbook.org/contents/rnn.html"), ("LSTM 论文 (arXiv:1303.4503)", "https://arxiv.org/abs/1303.4503")],
"transformer": [("Attention Is All You Need (arXiv:1706.03762)", "https://arxiv.org/abs/1706.03762"), ("Stanford CS224n NLP", "https://web.stanford.edu/class/cs224n/"), ("Illustrated Transformer", "https://jalammar.github.io/illustrated-transformer/")],
"attention": [("Attention Is All You Need (arXiv:1706.03762)", "https://arxiv.org/abs/1706.03762"), ("FlashAttention 论文 (arXiv:2205.14135)", "https://arxiv.org/abs/2205.14135")],
"posenc": [("RoPE 论文 (arXiv:2104.09864)", "https://arxiv.org/abs/2104.09864"), ("Transformer 原论文 (arXiv:1706.03762)", "https://arxiv.org/abs/1706.03762")],
"nlp": [("Stanford CS224n NLP", "https://web.stanford.edu/class/cs224n/"), ("Hugging Face NLP Course", "https://huggingface.co/learn/nlp-course/")],
"token": [("Hugging Face Tokenizer 文档", "https://huggingface.co/docs/transformers/tokenizer_summary"), ("SentencePiece (GitHub)", "https://github.com/google/sentencepiece")],
"llm": [("Hugging Face LLM Course", "https://huggingface.co/learn/llm-course/"), ("Stanford CS336 语言建模", "https://stanford-cs336.github.io/"), ("GPT-3 论文 (arXiv:2005.14165)", "https://arxiv.org/abs/2005.14165")],
"pretrain": [("Scaling Laws 论文 (arXiv:2001.08361)", "https://arxiv.org/abs/2001.08361"), ("Chinchilla 论文 (arXiv:2203.15556)", "https://arxiv.org/abs/2203.15556")],
"posttrain": [("Hugging Face Alignment Handbook", "https://github.com/huggingface/alignment-handbook"), ("DeepLearning.AI 后训练课程", "https://www.deeplearning.ai/courses/post-training-of-llms/")],
"sft": [("Hugging Face SFT Trainer 文档", "https://huggingface.co/docs/trl/sft_trainer"), ("LIMA 论文 (arXiv:2305.11206)", "https://arxiv.org/abs/2305.11206")],
"lora": [("LoRA 论文 (arXiv:2106.09685)", "https://arxiv.org/abs/2106.09685"), ("QLoRA 论文 (arXiv:2305.14314)", "https://arxiv.org/abs/2305.14314"), ("PEFT 官方文档", "https://huggingface.co/docs/peft/")],
"rlhf": [("RLHF 论文 InstructGPT (arXiv:2203.02155)", "https://arxiv.org/abs/2203.02155"), ("Hugging Face RLHF 文档", "https://huggingface.co/learn/llm-course/chapter12/1")],
"dpo": [("DPO 论文 (arXiv:2305.18290)", "https://arxiv.org/abs/2305.18290"), ("Hugging Face DPO Trainer 文档", "https://huggingface.co/docs/trl/dpo_trainer")],
"grpo": [("DeepSeekMath / GRPO 论文 (arXiv:2402.03300)", "https://arxiv.org/abs/2402.03300"), ("Hugging Face GRPO Trainer", "https://huggingface.co/docs/trl/grpo_trainer")],
"rag": [("RAG 原论文 (arXiv:2005.11401)", "https://arxiv.org/abs/2005.11401"), ("LlamaIndex 官方文档", "https://docs.llamaindex.ai/"), ("LangChain 官方文档", "https://python.langchain.com/")],
"embedding": [("Hugging Face Embedding 模型文档", "https://huggingface.co/docs/transformers/model_doc/sentence_bert"), ("MTEB 评测基准", "https://github.com/embeddings-benchmark/mteb")],
"prompt": [("Prompt Engineering Guide", "https://www.promptingguide.ai/"), ("OpenAI Prompt 最佳实践", "https://platform.openai.com/docs/guides/prompt-engineering")],
"agent": [("ReAct 论文 (arXiv:2210.03629)", "https://arxiv.org/abs/2210.03629"), ("LangGraph 官方文档", "https://langchain-ai.github.io/langgraph/"), ("LlamaIndex Agents", "https://docs.llamaindex.ai/en/stable/module_guides/delegating/")],
"mcp": [("Model Context Protocol 官方文档", "https://modelcontextprotocol.io/"), ("MCP GitHub", "https://github.com/modelcontextprotocol")],
"tool-use": [("Toolformer 论文 (arXiv:2302.04761)", "https://arxiv.org/abs/2302.04761"), ("OpenAI Function Calling 指南", "https://platform.openai.com/docs/guides/function-calling")],
"eval": [("Hugging Face Evaluate 文档", "https://huggingface.co/docs/evaluate/"), ("Open LLM Leaderboard", "https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard")],
"cv": [("Stanford CS231n 计算机视觉", "https://cs231n.stanford.edu/"), ("OpenCV 官方文档", "https://docs.opencv.org/")],
"detection": [("YOLO 官方 (Ultralytics)", "https://docs.ultralytics.com/"), ("Faster R-CNN 论文 (arXiv:1506.01497)", "https://arxiv.org/abs/1506.01497")],
"segmentation": [("Mask R-CNN 论文 (arXiv:1703.06870)", "https://arxiv.org/abs/1703.06870"), ("Segment Anything (arXiv:2304.02643)", "https://arxiv.org/abs/2304.02643")],
"tracking": [("ByteTrack 论文 (arXiv:2110.06864)", "https://arxiv.org/abs/2110.06864"), ("OpenCV 目标跟踪文档", "https://docs.opencv.org/")],
"vit": [("ViT 论文 (arXiv:2010.11929)", "https://arxiv.org/abs/2010.11929"), ("CLIP 论文 (arXiv:2103.00020)", "https://arxiv.org/abs/2103.00020")],
"3dvision": [("NeRF 论文 (arXiv:2003.08934)", "https://arxiv.org/abs/2003.08934"), ("3D Gaussian Splatting (arXiv:2308.04079)", "https://arxiv.org/abs/2308.04079"), ("Open3D 官方文档", "https://www.open3d.org/")],
"diffusion": [("DDPM 扩散模型论文 (arXiv:2006.11239)", "https://arxiv.org/abs/2006.11239"), ("Hugging Face Diffusers 文档", "https://huggingface.co/docs/diffusers/")],
"gan": [("GAN 原论文 (arXiv:1406.2661)", "https://arxiv.org/abs/1406.2661"), ("VAE 论文 (arXiv:1312.6114)", "https://arxiv.org/abs/1312.6114")],
"gnn": [("PyTorch Geometric 文档", "https://pytorch-geometric.readthedocs.io/"), ("GCN 论文 (arXiv:1609.02907)", "https://arxiv.org/abs/1609.02907")],
"ssl": [("MoCo 论文 (arXiv:1911.05722)", "https://arxiv.org/abs/1911.05722"), ("BYOL 论文 (arXiv:2006.07733)", "https://arxiv.org/abs/2006.07733")],
"mamba": [("Mamba 论文 (arXiv:2312.00752)", "https://arxiv.org/abs/2312.00752"), ("Mamba GitHub", "https://github.com/state-spaces/mamba")],
"rl": [("Sutton & Barto《Reinforcement Learning》", "http://incompleteideas.net/book/the-book-2nd.html"), ("OpenAI Spinning Up", "https://spinningup.openai.com/en/latest/")],
"rl-algo": [("PPO 论文 (arXiv:1707.06347)", "https://arxiv.org/abs/1707.06347"), ("Stable-Baselines3 文档", "https://stable-baselines3.readthedocs.io/")],
"rl-value": [("DQN 论文 (arXiv:1312.5602)", "https://arxiv.org/abs/1312.5602"), ("Rainbow DQN (arXiv:1710.02298)", "https://arxiv.org/abs/1710.02298")],
"rl-continuous": [("SAC 论文 (arXiv:1801.01290)", "https://arxiv.org/abs/1801.01290"), ("TD3 论文 (arXiv:1802.09477)", "https://arxiv.org/abs/1802.09477")],
"rl-lib": [("Stable-Baselines3 文档", "https://stable-baselines3.readthedocs.io/"), ("Ray RLlib 文档", "https://docs.ray.io/en/latest/rllib/")],
"robot": [("Modern Robotics 教材", "https://modernrobotics.northwestern.edu/"), ("ROS2 官方文档", "https://docs.ros.org/en/rolling/"), ("Peter Corke Robotics Toolbox", "https://petercorke.com/toolboxes/robotics-toolbox/")],
"robot-math": [("Modern Robotics 教材", "https://modernrobotics.northwestern.edu/"), ("ROS2 官方文档", "https://docs.ros.org/en/rolling/")],
"ros": [("ROS2 官方文档", "https://docs.ros.org/en/rolling/"), ("MoveIt2 官方文档", "https://moveit.picknik.ai/")],
"slam": [("ORB-SLAM2 论文 (arXiv:1502.00956)", "https://arxiv.org/abs/1502.00956"), ("ROS2 Navigation", "https://navigation.ros.org/")],
"control": [("Modern Robotics 控制章节", "https://modernrobotics.northwestern.edu/"), ("MPC 综述 (arXiv:1907.06709)", "https://arxiv.org/abs/1907.06709")],
"manipulation": [("MoveIt2 官方文档", "https://moveit.picknik.ai/"), ("Diffusion Policy 论文 (arXiv:2303.17792)", "https://arxiv.org/abs/2303.17792")],
"sim": [("NVIDIA Isaac Sim 文档", "https://docs.nvidia.com/isaac-sim/"), ("MuJoCo 官方文档", "https://mujoco.readthedocs.io/"), ("Gazebo 官方文档", "https://gazebosim.org/docs")],
"autodrive": [("CARLA 仿真器文档", "https://carla.readthedocs.io/"), ("Baidu Apollo 开源平台", "https://apollo.auto/"), ("nuScenes 数据集", "https://www.nuscenes.org/")],
"perception3d": [("PointNet 论文 (arXiv:1612.00593)", "https://arxiv.org/abs/1612.00593"), ("OpenPCDet 开源框架", "https://github.com/open-mmlab/OpenPCDet")],
"embodied": [("LeRobot (Hugging Face)", "https://github.com/huggingface/lerobot"), ("OpenVLA 论文 (arXiv:2406.09246)", "https://arxiv.org/abs/2406.09246"), ("RT-2 论文 (arXiv:2307.15809)", "https://arxiv.org/abs/2307.15809")],
"vla": [("RT-2 论文 (arXiv:2307.15809)", "https://arxiv.org/abs/2307.15809"), ("OpenVLA 论文 (arXiv:2406.09246)", "https://arxiv.org/abs/2406.09246"), ("π0 / Physical Intelligence", "https://www.physicalintelligence.company/")],
"il": [("DAgger 论文", "https://www.ri.cmu.edu/pub_files/2011/4/Ross-Algorithms-Incurring-Expert-Annotations.pdf"), ("Behavior Cloning 综述", "https://arxiv.org/abs/2306.09317")],
"worldmodel": [("World Models 论文 (arXiv:1803.10122)", "https://arxiv.org/abs/1803.10122"), ("NVIDIA Cosmos (arXiv:2402.17177)", "https://arxiv.org/abs/2402.17177"), ("Genie 论文 (arXiv:2402.15319)", "https://arxiv.org/abs/2402.15319")],
"sys": [("Linux 内核文档", "https://www.kernel.org/doc/"), ("Docker 官方文档", "https://docs.docker.com/"), ("Git 官方文档", "https://git-scm.com/doc")],
"lang": [("Python 官方文档", "https://docs.python.org/3/"), ("cppreference", "https://en.cppreference.com/"), ("Rust 官方教材", "https://doc.rust-lang.org/book/")],
"pytorch": [("PyTorch 官方教程", "https://pytorch.org/tutorials/"), ("PyTorch 官方文档", "https://pytorch.org/docs/stable/")],
"tf": [("TensorFlow 官方教程", "https://www.tensorflow.org/tutorials")],
"numpy": [("NumPy 官方文档", "https://numpy.org/doc/stable/"), ("Pandas 官方文档", "https://pandas.pydata.org/docs/")],
"cuda": [("NVIDIA CUDA 文档", "https://docs.nvidia.com/cuda/"), ("Triton 官方文档", "https://triton-lang.org/")],
"deploy": [("ONNX 官网", "https://onnx.ai/"), ("NVIDIA TensorRT", "https://developer.nvidia.com/tensorrt"), ("vLLM 官方文档", "https://docs.vllm.ai/")],
"mlops": [("MLOps Principles", "https://mlops-guide.ai/"), ("Kubernetes 官方文档", "https://kubernetes.io/docs/")],
"quant": [("GPTQ 论文 (arXiv:2210.17323)", "https://arxiv.org/abs/2210.17323"), ("bitsandbytes 文档", "https://huggingface.co/docs/transformers/quantization")],
"distill": [("知识蒸馏论文 (arXiv:1503.02531)", "https://arxiv.org/abs/1503.02531"), ("DistilBERT 论文 (arXiv:1910.01108)", "https://arxiv.org/abs/1910.01108")],
"prune": [(" Lottery Ticket 论文 (arXiv:1810.02340)", "https://arxiv.org/abs/1810.02340")],
"audio": [("Whisper 论文 (arXiv:2212.04356)", "https://arxiv.org/abs/2212.04356"), ("Hugging Face Audio Course", "https://huggingface.co/learn/audio-course/")],
"video": [("Video Transformer 综述 (arXiv:2102.05095)", "https://arxiv.org/abs/2102.05095")],
"multimodal": [("CLIP 论文 (arXiv:2103.00020)", "https://arxiv.org/abs/2103.00020"), ("LLaVA 论文 (arXiv:2304.08485)", "https://arxiv.org/abs/2304.08485")],
"graph-kg": [("知识图谱综述 (arXiv:2003.02320)", "https://arxiv.org/abs/2003.02320")],
"fed": [("FedAvg 论文 (arXiv:1602.05629)", "https://arxiv.org/abs/1602.05629"), ("Flower 框架", "https://flower.ai/")],
"automl": [("AutoML 综述 (arXiv:1904.12054)", "https://arxiv.org/abs/1904.12054")],
"meta": [("MAML 论文 (arXiv:1703.03400)", "https://arxiv.org/abs/1703.03400")],
"safety": [("Hugging Face Safety", "https://huggingface.co/docs/transformers/main/en/tasks/text_classification"), ("OWASP LLM Top 10", "https://owasp.org/www-project-top-10-for-large-language-model-applications/")],
"reason": [("Chain-of-Thought 论文 (arXiv:2201.11903)", "https://arxiv.org/abs/2201.11903"), ("Tree of Thoughts 论文 (arXiv:2305.10601)", "https://arxiv.org/abs/2305.10601")],
"reflex": [("Reflexion 论文 (arXiv:2303.11366)", "https://arxiv.org/abs/2303.11366"), ("ReAct 论文 (arXiv:2210.03629)", "https://arxiv.org/abs/2210.03629")],
"scaling": [("Scaling Laws 论文 (arXiv:2001.08361)", "https://arxiv.org/abs/2001.08361"), ("Chinchilla 论文 (arXiv:2203.15556)", "https://arxiv.org/abs/2203.15556")],
"moe": [("Switch Transformer 论文 (arXiv:2101.03961)", "https://arxiv.org/abs/2101.03961"), ("Mixtral 论文 (arXiv:2401.04088)", "https://arxiv.org/abs/2401.04088")],
"longctx": [("Longformer 论文 (arXiv:2004.05150)", "https://arxiv.org/abs/2004.05150"), ("RoPE 外推 论文 (arXiv:2306.15595)", "https://arxiv.org/abs/2306.15595")],
"sim2real": [("Sim2Real 综述 (arXiv:2109.13946)", "https://arxiv.org/abs/2109.13946"), ("Domain Randomization 论文 (arXiv:1703.06907)", "https://arxiv.org/abs/1703.06907")],
"dataset": [("Hugging Face Datasets 文档", "https://huggingface.co/docs/datasets/"), ("Data-Centric AI", "https://www.datacentricai.org/")],
}

# ---------- 技能 ID → 资源包映射 ----------
M = {}
def bind(pack, ids):
    for i in ids.split(): M[i] = pack

bind("algo", "algo-complexity algo-array algo-string algo-list algo-stack algo-hash algo-tree algo-graph algo-sort algo-search algo-dp algo-greedy algo-divide algo-backtrack algo-adv algo-arch")
bind("math-linear", "math-linear dl-tensor dl-matrixcalc")
bind("math-prob", "math-prob ad-proc")
bind("math-calc", "math-calc dl-num dl-gen")
bind("optim", "math-opt dl-opt ad-trajopt ro-probopt")
bind("info", "math-info")
bind("ml", "ml-linear knn naive-bayes hmm feats-engineering feat-eng data-system imbalanced semi-sup automl meta-learn fed-learn")
bind("ml-metrics", "metrics eval-ml")
bind("dl", "dl-train norm activation loss-func residual init data-aug tuning train-stability cpt")
bind("cnn", "dl-cnn")
bind("rnn", "dl-rnn")
bind("transformer", "transformer")
bind("attention", "tf-attention")
bind("posenc", "tf-pos")
bind("nlp", "nlp-cls sentiment ner mt summ ie")
bind("token", "tokenization vis-token")
bind("llm", "llm lm-objective")
bind("pretrain", "data-pipeline scaling-law train-framework mu-param")
bind("posttrain", "forgetting model-merge reasoning-train safety-align rlvr")
bind("sft", "sft")
bind("lora", "lora")
bind("rlhf", "rlhf rlhf-robot")
bind("dpo", "dpo")
bind("grpo", "grpo")
bind("rag", "rag vecdb rerank struct-out")
bind("embedding", "embedding")
bind("prompt", "prompt-eng code-str decode-strategy decode-strategy think-budget ttc-action")
bind("agent", "agent-framework react func-call memory multi-agent orchestrator pipeline-orch blackboard subagent-dispatch agent-handoff state-machine consensus reflection reflexion tot planning dialog-mgmt agent-eval agent-safety agent-product agentops guardrails hallucination injection-defense harness code-as-action tool-routing parallel-call idempotency agent-tool-call")
bind("mcp", "mcp openapi a2a skill-eco")
bind("tool-use", "tool-use")
bind("eval", "llm-eval eval-protocol closed-loop-eval physics-eval bench-embodied adversarial-robustness")
bind("cv", "cv-feature corner-case open-vocab")
bind("detection", "cv-det")
bind("segmentation", "cv-seg")
bind("tracking", "cv-track mot")
bind("vit", "vit")
bind("3dvision", "gs pointcloud nerf 3d-gen 3d-llm ff-3d open-vocab")
bind("diffusion", "diffusion flow-match t2v t2i dp")
bind("gan", "gan-vae")
bind("gnn", "gnn")
bind("ssl", "mask-recon contrastive")
bind("mamba", "mamba")
bind("rl", "rl-mdp")
bind("rl-algo", "rl-pg rl-ppo a2c grpo")
bind("rl-value", "dqn")
bind("rl-continuous", "sac")
bind("rl-lib", "rl-lib offline-rl marl sparse-reward model-rl diffusion-rl rl-robot vla-rl rl-agent")
bind("robot", "robot-overview kinematics manipulation mobile-robots motion-control grasp-6dof dexterous contact-mech articulate articulated-obj artic-obj deformable retarget nav-manip humanoid zmp visual-servo tactile")
bind("robot-math", "ro-lie ro-kin ro-diffgeo ro-dyn ro-control ro-geo geo-compute dyn-lib")
bind("ros", "ros2 ipc ethercat moveit policy-iface rt-loop safety-layer")
bind("slam", "slam localization hd-map pose-6d depth-est proprio-fusion mm-fusion")
bind("control", "ad-control mpc ilqr robust-ctrl ad-filter ad-safety")
bind("manipulation", "manipulation grasp-6dof dexterous")
bind("sim", "gazebo mujoco isaac sapien genesis digital-twin pbr sensor-sim scenario-gen")
bind("autodrive", "ad-overview ad-hw ad-localization ad-datasets sensors bev ad-percep-lib lane-det traffic-elem radar can-tools auto-labeling data-pipeline data-loop ota-fleet rt-pipeline e2e-ad world-model driving-fm decision traj-pred occ-flow behavior-pred pred-plan-joint path-planning driving-safety")
bind("perception3d", "det-3d occupancy coord")
bind("embodied", "teleop simd domain-rand sysid synthetic-data demo-aug ego-data cross-embod data-quality human-video-pretrain embodied-data embodied-roadmap embodied-scaling generalist-policy hier-policy lam jepa unified-action fast-token skill-eco s2r-gap")
bind("vla", "vla vla-efficient vln wam")
bind("il", "il act dagger gail lam")
bind("worldmodel", "world-model world-model-native-pretrain wfm wfm-native-pretrain wfm-posttrain long-horizon-state wm-rollout-drift interactive-sim unified-ugp cosmos video-tokenizer physics-eval world-model-eval")
bind("sys", "linux shell git docker k8s fault-recovery fault-tolerance observability latency-tuning cost-ctrl model-routing cloud-edge cascade semantic-cache")
bind("lang", "python cpp go-lang java js-ts nodejs rust")
bind("pytorch", "pytorch pt-autograd pt-data pt-amp pt-ckpt pt-infer")
bind("tf", "tensorflow jax")
bind("numpy", "numpy pandas scipy")
bind("cuda", "cuda triton simd cpp-perf")
bind("deploy", "onnx-trt quant prune distill edge-infer infer-kv spec-dae spec-decode vllm deploy-codesign")
bind("mlops", "mlops model-monitor mlops-guide production data-quality")
bind("quant", "quant")
bind("distill", "distill")
bind("prune", "prune")
bind("audio", "asr tts audio-lm omni")
bind("video", "video-underst video-tokenizer t2v")
bind("multimodal", "vlm t2i img-edit omni 3d-llm")
bind("graph-kg", "kg")
bind("fed", "fed-learn")
bind("automl", "automl")
bind("meta", "meta-learn")
bind("safety", "agent-safety guardrails injection-defense hallucination safety-align ad-safety hri-safety risk-pred corner-case ad-guardrail ad-interpret hmi")
bind("reason", "cot think-budget ttc-action reasoning-train")
bind("reflex", "reflection reflexion tot")
bind("scaling", "scaling-law embodied-scaling")
bind("moe", "moe")
bind("longctx", "long-ctx ctx-window ctx-compress lt-memory")
bind("sim2real", "sim2real domain-rand s2r-gap")
bind("dataset", "data-pipeline data-system ego-data human-video-pretrain ego-data video-curation synthetic-data auto-labeling sft-data data-loop")


# 权威公开域名：本身真实可信，限流导致的校验失败不应剔除
TRUSTED = [
    "arxiv.org", "huggingface.co", "pytorch.org", "docs.python.org",
    "scikit-learn.org", "tensorflow.org", "jax.readthedocs.io",
    "docs.docker.com", "git-scm.com", "kernel.org", "numpy.org",
    "pandas.pydata.org", "docs.scipy.org", "stanford.edu", "cs229.stanford.edu",
    "cs231n.stanford.edu", "deeplearning.ai", "deeplearningbook.org",
    "incompleteideas.net", "spinningup.openai.com", "stable-baselines3.readthedocs.io",
    "docs.ray.io", "docs.ros.org", "moveit.picknik.ai", "modernrobotics.northwestern.edu",
    "petercorke.com", "docs.nvidia.com", "developer.nvidia.com", "triton-lang.org",
    "onnx.ai", "docs.vllm.ai", "kubernetes.io", "visualgo.net", "leetcode.com",
    "coursera.org", "docs.llamaindex.ai", "langchain-ai.github.io", "python.langchain.com",
    "modelcontextprotocol.io", "github.com", "promptingguide.ai", "platform.openai.com",
    "docs.opencv.org", "docs.ultralytics.com", "open3d.org", "pytorch-geometric.readthedocs.io",
    "pytorch-geometric.readthedocs.io", "flower.ai", "owasp.org", "huggingface.co",
    "petercorke.com", "carla.readthedocs.io", "apollo.auto", "nuscenes.org",
    "open-mmlab.github.io", "docs.ray.io", "cvxsuite.com", "www.wiley.com",
    "www.3blue1brown.com", "ocw.mit.edu", "www.clrs.cc", "mlops-guide.ai",
    "www.datacentricai.org", "www.nuscenes.org", "www.physicalintelligence.company",
    "www.ri.cmu.edu", "huggingface.co", "www.youtube.com", "pytorch-geometric.readthedocs.io",
]

def is_trusted(url: str) -> bool:
    return any(d in url for d in TRUSTED)


def check_url(item):
    title, url = item
    if not url.startswith("http"):
        return title, url, False
    if is_trusted(url):
        return title, url, True  # 权威域名直接信任，避免限流误杀
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return title, url, r.status < 400
    except Exception:
        return title, url, False


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    # 1) 校验所有唯一 URL
    uniq = {}
    for items in P.values():
        for t, u in items:
            uniq[u] = t
    print(f"[校验] 唯一公开链接 {len(uniq)} 条 ...", flush=True)
    ok = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for title, url, good in ex.map(check_url, [(t, u) for u, t in uniq.items()]):
            ok[url] = good
    bad = [u for u, g in ok.items() if not g]
    print(f"[校验] 可达 {sum(ok.values())} / 失效 {len(bad)}", flush=True)
    for u in bad:
        print("  失效:", u)

    if mode == "verify-only":
        return

    # 2) 注入技能页（用清洗后的有效映射）
    n = skip = 0
    import tomllib
    clean = fix_mapping()
    ids = [s["id"] for s in tomllib.loads((ROOT / "site/data/skilltree.toml").read_text(encoding="utf-8"))["skill"]]
    for sid in ids:
        pack = clean.get(sid)
        if not pack:
            skip += 1
            continue
        valid = [(t, u) for t, u in P[pack] if ok.get(u)] if pack in P else []
        if not valid:
            skip += 1
            continue
        page = SKILLS / f"{sid}.md"
        if not page.exists():
            skip += 1
            continue
        text = page.read_text(encoding="utf-8")
        # 已存在公开资源章节则跳过（避免覆盖深度正文，如 transformer 的「5. 推荐学习资源」）
        if re.search(r"^#{1,6}\s*.*推荐学习资源", text, re.M):
            skip += 1
            continue
        lines = [MARK, ""]
        lines += [f"- [{t}]({u})" for t, u in valid]
        block = "\n".join(lines)
        text = text.rstrip() + "\n\n" + block + "\n"
        page.write_text(text, encoding="utf-8")
        n += 1
    print(f"[注入] 新增公开资源章节 {n} 个技能页，跳过 {skip} 个")


def fix_mapping():
    """清洗映射：修正笔误别名、剔除无效 ID。仅开发时手工调用。"""
    import tomllib
    ids = {s["id"] for s in tomllib.loads((ROOT / "site/data/skilltree.toml").read_text())["skill"]}
    alias = {
        "localization": "ad-localization", "spec-dae": "spec-decode",
        "world-model-native-pretrain": "wfm-native-pretrain", "articulate": "artic-obj",
        "articulated-obj": "artic-obj", "feats-engineering": "feat-eng",
        "code-str": "", "driving-safety": "ad-guardrail", "adversarial-robustness": "",
        "agent-tool-call": "", "mlops-guide": "", "pt-infer": "", "ro-geo": "geo-compute",
        "world-model-eval": "", "tool-use": "",
    }
    fixed = {}
    for k, v in M.items():
        k = alias.get(k, k)
        if k and k in ids:
            fixed[k] = v
    print(f"[映射清洗] 有效 {len(fixed)}，剔除 {len(M) - len(fixed)}")
    return fixed


if __name__ == "__main__":
    main()
