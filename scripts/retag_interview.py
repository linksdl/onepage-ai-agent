#!/usr/bin/env python3
"""面试题 → 技能点 映射（按题目内容逐题判定）。

背景：面试题栏目原先按「整套题库」批量套默认标签（如 500 问全部挂 pytorch/dl-tensor），
导致题目与技能点大量错配。本脚本用「题目 + 正文前 400 字」做有序规则匹配，首个命中即落点，
并同步改写 front matter 的 tags 与正文首行的「关联技能点」。

- 规则顺序：先具体、后一般（RLHF 先于 PPO，LoRA 先于微调）。
- 未命中任何规则时退回该题库分节的默认落点；默认也为空则清空标签（宁缺勿错）。
- 幂等：可重复运行。用法：python3 scripts/retag_interview.py [--dry-run]
"""
import glob
import json
import os
import re
import sys
import collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "sources/content/interview")
REPORT = os.path.join(ROOT, "materials/面试题技能映射报告.md")
MIN_BODY = 400

# 新建技能（本地题库里有独立专题、技能库原先没有）
NEW_SKILLS = [
    ("ml-basics", "机器学习基础概念", "基础", "机器学习",
     "算法工程师面试题库/机器学习基础/机器学习基础概念知识点；深度学习500问 第二章 机器学习基础"),
    ("transfer-learning", "迁移学习", "基础", "机器学习",
     "深度学习500问 第十一章 迁移学习"),
    ("image-cls", "图像分类与经典网络", "基础", "计算机视觉",
     "算法工程师面试题库/经典模型/图像分类高频知识点；深度学习500问 第四章 经典网络"),
    ("face-recog", "人脸识别与分析", "进阶", "计算机视觉",
     "算法工程师面试题库/AI多模态基础/人脸分析基础；人脸模型高频知识点"),
    ("controlnet", "可控图像生成（ControlNet 类）", "进阶", "生成式模型",
     "算法工程师面试题库/AI绘画基础/类ControlNet技术基础"),
    ("video-edit", "视频编辑", "进阶", "生成式模型",
     "算法工程师面试题库/AI视频基础/视频编辑基础知识；视频编辑典型模型与架构"),
    ("avatar-gen", "数字人生成", "进阶", "生成式模型",
     "算法工程师面试题库/数字人基础/2D数字人生成基础；3D数字人生成基础"),
    ("llm-deploy", "大模型推理框架与部署", "进阶", "大模型",
     "算法工程师面试题库/模型部署基础/推理框架知识点；大模型部署方案；大模型面试题库 13-推理框架与部署"),
    ("os", "操作系统", "基础", "计算机基础",
     "算法工程师面试题库/计算机基础/操作系统高频知识点；深度学习面试宝典 进程线程题"),
    ("network", "计算机网络", "基础", "计算机基础",
     "算法工程师面试题库/计算机基础/计算机网络高频知识点；深度学习面试宝典 TCP/UDP 题"),
]

# 有序规则：命中题目 + 正文前 400 字
RULES = [
    # ---- LLM 训练 / 对齐（先于通用 RL、微调）----
    (r"RLHF|DPO|偏好对齐|奖励模型|\bRM\b|拒绝采样.*偏好|PPO.*(?:微调|SFT|RM)|Instag|对齐税", ["rlhf"]),
    (r"ORPO|KTO|SimPO|IPO\b|DPO", ["dpo"]),
    (r"GRPO|DAPO|组相对策略|组内归一化", ["grpo"]),
    (r"RLAIF|Constitutional AI|宪法AI", ["rlhf"]),
    (r"RLVR|可验证奖励", ["rlvr"]),
    # ---- 强化学习（在通用优化 / 损失规则之前）----
    (r"DQN|DDQN|Double DQN|Dueling|DQN.*改进|优先级.*回放|经验回放", ["dqn"]),
    (r"DDPG", ["ddpg"]),
    (r"SAC|Soft Actor|最大熵", ["sac"]),
    (r"A3C|A2C|Actor-?Critic|优势函数", ["a2c"]),
    (r"PPO|TRPO|信赖域|近端策略", ["rl-ppo"]),
    (r"策略梯度|Policy Gradient|REINFORCE", ["rl-pg"]),
    (r"Q-?Learning|Sarsa|时间差分|时序差分|TD\b|蒙特卡罗|Dyna", ["mc-td"]),
    (r"动态规划.*MDP|策略迭代|值迭代", ["dp-rl"]),
    (r"多臂老虎机|Bandit|探索.*利用", ["bandit"]),
    (r"强化学习|马尔可夫决策|贝尔曼|\bMDP\b|奖励最大化|value-?based|状态奖励|多智能体", ["rl-mdp"]),
    (r"LoRA|QLoRA|LORA|AdaLoRA|DoRA", ["lora"]),
    (r"Adapter-?tuning|Prefix-?Tuning|P-?tuning|Prompt Tuning|BitFit|MAM Adapter|IA3|Ladder Side Tuning", ["peft-adapter"]),
    (r"SFT|有监督微调|指令微调|Instruction Tuning|微调|继续预训练|领域模型.*训练|领域数据.*训练", ["sft"]),
    (r"指令数据|指令.*合成|Self-?Instruct|Evol-?Instruct|数据合成", ["sft-data"]),
    (r"继续预训练|CPT|领域适应.*预训练|灾难性遗忘", ["cpt"]),
    (r"预训练.*数据|数据配比|数据清洗|去重|数据质量|数据工程|数据预处理.*预训练|语料", ["data-pipeline"]),
    (r"Scaling Law|缩放定律|尺度定律|Chinchilla|Emergent|涌现能力", ["scaling-law"]),
    (r"ZeRO|Zero Redundancy|DeepSpeed|FSDP|FullySharded|Megatron|张量并行|流水线并行|数据并行|DataParallel|3D并行|分布式训练|并行策略|Sequence Parallel|Context Parallel", ["dist-train"]),
    (r"混合精度|半精度|bf16|bfloat16|FP16|float16|loss scaling|损失缩放", ["pt-amp"]),
    (r"显存|Checkpointing|梯度检查点|激活值|Offload|卸载|QSDLora|QA-?LoRA", ["pt-ckpt"]),
    (r"Muon|Lion|AdamW|\bAdam\b|优化器|学习率.*调度|Warmup|cosine.*学习率|loss spike|梯度裁剪|梯度消失|梯度爆炸", ["dl-opt"]),
    (r"模型融合|Model Merge|MergeKit|SLERP|TIES|DARE|模型平均|weight.*average", ["model-merge"]),
    (r"蒸馏", ["distill"]),
    (r"量化|INT8|INT4|AWQ|GPTQ|bitsandbytes|SmoothQuant|LLM\.int8", ["quant"]),
    (r"剪枝|Pruning|稀疏化", ["prune"]),
    # ---- 推理 ----
    (r"PagedAttention|vLLM|Continuous Batching|continuous batching|批处理.*推理|动态批|LightLLM|TensorRT-?LLM|TGI\b|Text Generation Inference|llama\.cpp|推理框架|推理服务|部署方案|Qwen.*部署|OpenVino|NCNN|MNN\b|TFLite|Tengine|onnxruntime", ["llm-deploy"]),
    (r"Flash Attention|FlashAttention|Flash-?Decoding|PagedFlash|xformers|Xformers|Sparse Attention|稀疏注意力|MQA|GQA|Multi-Query|Grouped-?query|MLA\b|Multi-head Latent", ["infer-kv"]),
    (r"KV[ -]?Cache|kv-cache|Cache.*显存|Prefix Cache|前缀缓存", ["infer-kv"]),
    (r"投机解码|Speculative|Medusa|EAGLE|Lookahead|Assist.*解码|Draft", ["spec-decode"]),
    (r"LongLoRA|长上下文|长度外推|Context.*长度|上下文窗口|NTK|位置插值|PI\b.*位置|YaRN|StreamingLLM", ["long-ctx"]),
    (r"MoE|Mixture of Experts|混合专家|Switch Transformer", ["moe"]),
    (r"量化感知|QAT", ["quant"]),
    (r"投机|解码策略|Greedy|贪心解码|Top-?[pk]|Beam|温度系数|Temperature|采样策略|repetition penalty|重复惩罚", ["decode-strategy"]),
    (r"Turbo|Torch Dynamo|torch\.compile|Triton|算子融合|自定义算子|CUDA.*算子|算子.*开发", ["triton"]),
    (r"端侧|移动端.*部署|Jetson|边缘设备|Edge.*部署", ["edge-infer"]),
    (r"级联|Cascade|模型路由|小模型.*大模型.*切换", ["cascade"]),
    (r"吞吐|时延|Latency|Throughput|性能.*优化.*推理|推理速度|首字延迟|TTFT|吞吐量", ["latency-tuning"]),
    (r"成本|token.*成本|费用|价格|降本", ["cost-ctrl"]),
    (r"TensorRT|ONNX|onnx", ["onnx-trt"]),
    (r"CUDA|GPU.*架构|异构|算力|FLOPS|cuDNN|NCCL", ["cuda"]),
    (r"PyTorch|pytorch|TensorFlow|tensorflow|深度学习框架|JAX|Paddle", ["pytorch"]),
    (r"Docker|docker|Jenkins|Kubernetes|k8s", ["docker"]),
    (r"Jenkins", ["mlops"]),
    # ---- 位置 / 注意力 / 结构 ----
    (r"RoPE|旋转位置|ALiBi|位置编码|Sinusoidal|相对位置|位置插值|长度外推", ["tf-pos"]),
    (r"Attention|注意力|self-attention|Q.*K.*V|多头|Multi-?Head|Cross-?Attention|Encoder-?Decoder|Prefix Decoder|Causal Decoder|FFN|GLU|线性门控|SwiGLU", ["tf-attention"]),
    (r"LayerNorm|BatchNorm|归一化|RMSNorm|Pre-?Norm|Post-?Norm|Layer Normalization", ["norm"]),
    (r"激活函数|ReLU|GELU|SiLU|Swish|GLU|激活", ["activation"]),
    (r"ResNet|residual|残差", ["residual"]),
    (r"Mamba|状态空间模型|SSM\b|S4\b|RWKV|线性注意力", ["mamba"]),
    (r"Transformer|BERT|GPT|LLaMA|Llama|Qwen|Baichuan|ChatGLM|T5\b|XLNet|ALBERT|Albert|ELECTRA|预训练语言模型|语言模型|LLM|大模型", ["transformer"]),
    # ---- Prompt / Agent ----
    (r"ReAct|ReAct|工具调用|Function Call|函数调用|Tool|工具.*路由|Toolformer|Agent.*工具", ["tool-routing"]),
    (r"并行.*调用|Parallel Function", ["func-call"]),
    (r"结构化输出|JSON.*输出|输出解析|Output Parser|Pydantic", ["struct-out"]),
    (r"CoT|思维链|Chain-?of-?Thought|Tree-?of-?Thought|ToT\b|思维树|自我一致性|Self-?Consistency|Least-?to-?Most|GoT\b|思维图|Program-?aided|程序辅助|PAL\b|Self-?Ask", ["cot"]),
    (r"ReAct|Reason.*Act|推理.*行动|协同推理", ["react"]),
    (r"Reflection|Reflexion|自我反思|Self-?Refine|反思", ["reflection"]),
    (r"Tree-?of-?Thought|思维树|ToT\b|树搜索.*推理|MCTS", ["tot"]),
    (r"Prompt|提示词|提示工程|Zero-?Shot|Few-?Shot|零样本|少样本|In-?Context|上下文学习|模板", ["prompt-eng"]),
    (r"Prompt Chaining|链式.*Prompt|任务分解|规划.*Plann|Planning", ["planning"]),
    (r"Re-?Ranking|重排序|Cross-?encoder|交叉编码器", ["rerank"]),
    (r"HyDE|查询扩展|Query Expansion|查询重写|Query Rewrit|Step-?back|后退式", ["rag"]),
    (r"RAG|检索增强|向量数据库|Vectorstore|向量库|Embedding Adaptor|文档分割|Document Loading|文档加载|Chunk|分块|句子滑窗|Sentence Window|Auto-?merging|召回率.*上下文|Context Recall|Context Precision|混合检索|Hybrid Search|BM25|关键词检索", ["rag"]),
    (r"Embedding|词向量|嵌入|稠密搜索|Dense Retrieval", ["embedding"]),
    (r"幻觉|Hallucination|忠实度|Faithfulness", ["hallucination"]),
    (r"评测|评估|Benchmark|基准|BLEU|ROUGE|Accuracy|人工评估|LLM-?as-?a-?Judge", ["llm-eval"]),
    (r"LangChain|LCEL|Langchain|LangGraph", ["langchain"]),
    (r"Memory|记忆|长期记忆|跨会话", ["memory"]),
    (r"多.?Agent|Multi-?Agent|多智能体|CAMEL|AutoGen|Agent.*协作", ["multi-agent"]),
    (r"Agent|代理|智能体|ReAct|Plan-?and-?Execute|Harness|子.*Agent", ["agent-framework"]),
    (r"Moderation|护栏|Guardrail|注入|Injection|越狱|Jailbreak|安全性|安全对齐|有害|毒性", ["agent-safety"]),
    (r"MCP|Model Context Protocol|A2A|协议", ["mcp"]),
    (r"上下文.*压缩|Context.*Compress|压缩.*上下文|摘要.*上下文", ["ctx-compress"]),
    (r"上下文窗口|Context Window|长文本", ["memory"]),
    (r"W&B|Weights and Biases|追踪|Tracing|可观测", ["observability"]),
    # ---- 生成模型 ----
    (r"Stable Diffusion|扩散模型|Diffusion|DDPM|DDIM|去噪|Score.*匹配|Flow Matching|Rectified Flow", ["diffusion"]),
    (r"ControlNet|可控.*生成|条件控制|Control", ["controlnet"]),
    (r"文生图|Text-?to-?Image|T2I|DALL|Midjourney|文生图|提示词.*图像|AI绘画|图像生成", ["t2i"]),
    (r"视频生成|Text-?to-?Video|Sora|视频模型|文生视频", ["t2v"]),
    (r"视频编辑|Video Editing|视频.*编辑", ["video-edit"]),
    (r"图像编辑|Image Editing|Inpainting|图像修复|图生图", ["img-edit"]),
    (r"数字人|Avatar|Digital Human|说话人|口型", ["avatar-gen"]),
    (r"GAN|生成对抗|判别器|生成器|WGAN|StyleGAN", ["gan-vae"]),
    (r"VAE|变分自编码器|自编码器|Autoencoder|ELBO|证据下界", ["gan-vae"]),
    (r"NeRF|神经辐射场|3DGS|Gaussian Splatting|渲染|体渲染", ["nerf"]),
    (r"3D.*表示|点云|Mesh|体素|Voxel|3D.*数据", ["pointcloud"]),
    (r"CLIP|图文对比|视觉语言|VLM|多模态.*大模型|模态编码器|模态生成器|输入映射器|输出映射器|Flamingo|BLIP|LLaVA|Qwen-?VL", ["vlm"]),
    (r"多模态|Multimodal|跨模态|模态对齐", ["vlm"]),
    (r"音频|语音|ASR|TTS|Whisper|Audio", ["asr"]),
    (r"OCR|文字识别|文本检测|EAST", ["ocr"]),
    # ---- 经典 ML ----
    (r"逻辑回归|Logistic|LR\b|sigmoid.*回归|逻辑斯谛", ["ml-linear"]),
    (r"线性回归|岭回归|Lasso|L1.*正则|L2.*正则|正则化", ["ml-linear"]),
    (r"SVM|支持向量机|SMO|核函数|核方法|硬间隔|软间隔", ["ml-svm"]),
    (r"XGBoost|LightGBM|GBDT|梯度提升|Boosting|AdaBoost|Adaboost|Bagging|决策树|随机森林|CART|C4\.5|ID3|信息增益", ["ml-tree"]),
    (r"K-?Means|K-?means|聚类|DBSCAN|GMM|高斯混合|层次聚类|距离度量", ["ml-cluster"]),
    (r"PCA|主成分分析|SVD|奇异值|降维|LDA\b|线性判别|t-?SNE|特征值", ["ml-cluster"]),
    (r"KNN|K 近邻|K-?Nearest|近邻", ["knn"]),
    (r"朴素贝叶斯|Naive Bayes", ["naive-bayes"]),
    (r"EM 算法|EM算法|期望最大化|概率图模型|马尔科夫随机场|MRF|贝叶斯网络", ["pgm-em"]),
    (r"HMM|隐马尔可夫|隐马尔科夫", ["hmm"]),
    (r"CRF|条件随机场|MEMM|序列标注|命名实体|\bNER\b|分词|词法", ["ner"]),
    (r"过拟合|欠拟合|正则化|偏差.*方差|方差.*偏差|交叉验证|奥卡姆|没有免费午餐|No Free Lunch|VC 维|泛化|奥卡姆剃刀|归纳偏置|机器学习.*概念|监督学习|无监督学习|分类.*回归.*聚类|先验|似然|最大似然|MLE|MAP\b", ["ml-basics"]),
    (r"迁移学习|Transfer Learning|域适应|Domain Adaptation|Domain-?Adapt|分布偏移|零样本学习|Zero-?Shot Learning|少样本学习|Few-?Shot Learning", ["transfer-learning"]),
    (r"AutoML|自动机器学习|NAS\b|神经架构搜索", ["automl"]),
    (r"元学习|Meta-?Learning|MAML", ["meta-learn"]),
    (r"联邦学习|Federated", ["fed-learn"]),
    (r"半监督|自训练|Self-?Training|伪标签", ["semi-sup"]),
    (r"不平衡|类别.*不均衡|样本不均衡|Focal Loss|重采样", ["imbalanced"]),
    (r"特征工程|特征选择|特征提取.*方法|分箱|WOE|特征.*重要性", ["feat-eng"]),
    (r"因果|Causal|DID\b|双重差分|倾向得分", ["causal-infer"]),
    (r"推荐算法|推荐系统|协同过滤|CTR|FM\b|DeepFM|负采样|召回|DIN\b|序列建模", ["rec-system"]),
    # ---- 评估 ----
    (r"IoU|mIoU|mAP|AP\b|ROC|AUC|混淆矩阵|精确率|召回率|F1|Precision|Recall|NDCG|评估指标|度量标准|模型评估|评测指标", ["metrics"]),
    (r"A/B|AB ?测试|离线评估.*在线|线上评估", ["eval-ml"]),
    # ---- 损失 / 优化 / 基础 ----
    (r"损失函数|交叉熵|Cross-?Entropy|Loss|MSE|Focal|对比损失|InfoNCE|Triplet|合页|Hinge|CTC", ["loss-func"]),
    (r"对比学习|Contrastive|SimCLR|MoCo|BYOL|InfoNCE", ["contrastive"]),
    (r"掩码.*重建|Masked|MAE\b|BERT.*预训练|自监督", ["mask-recon"]),
    (r"反向传播|BP\b|链式法则|前向传播|梯度下降|SGD|Momentum|动量|Adagrad|RMSprop|Adam|牛顿法|共轭梯度|优化器|优化方法|优化算法", ["dl-opt"]),
    (r"参数初始化|权重初始化|Xavier|He 初始化|Kaiming|初始化方法", ["init"]),
    (r"Dropout|丢弃法|早停|Early Stop|数据增强|标签平滑|Weight Decay|权重衰减", ["dl-train"]),
    (r"BatchNorm|BN\b|LayerNorm|LN\b|GroupNorm|GN\b|InstanceNorm|IN\b|WeightNorm|WN\b|归一化|Normalization", ["norm"]),
    (r"激活函数|ReLU|Sigmoid|tanh|GELU|SiLU|Swish|Leaky", ["activation"]),
    (r"超参数|调参|学习率.*设置|网格搜索|贝叶斯优化|随机搜索|Hyperparameter", ["tuning"]),
    (r"Epoch|Batch Size|batch size|批大小|迭代.*轮|数据预处理| shuffle|打乱", ["dl-train"]),
    # ---- DL 结构 ----
    (r"ResNet|残差|residual", ["residual"]),
    (r"感受野|卷积|Convolution|池化|Pooling|空洞卷积|转置卷积|反卷积|深度可分离|Deparable|Separeble|MobileNet|ShuffleNet|EfficientNet|GhostNet|CNN|FLOPs|参数量计算", ["dl-cnn"]),
    (r"RNN|LSTM|GRU|循环神经网络|Seq2Seq|SeqSeq|序列到序列|编码器.*解码器|Encoder-?Decoder|CTC", ["dl-rnn"]),
    (r"LeNet|AlexNet|VGG|GoogLeNet|Inception|ResNet|图像分类|分类网络|经典网络|骨干网络|backbone|Backbone", ["image-cls"]),
    (r"全连接层|多层感知机|MLP|感知机|前馈网络|神经网络.*基础|Epoch|神经元|前向.*网络", ["nn-basic"]),
    (r"张量|矩阵.*分解|矩阵微积分|雅可比|Hessian|海森", ["dl-tensor"]),
    (r"线性代数|特征值|特征向量|矩阵运算|秩|正定", ["math-linear"]),
    (r"概率|期望|方差|贝叶斯|条件概率|概率分布|随机变量|熵|KL|交叉熵.*信息", ["math-prob"]),
    (r"信息论|信息增益|互信息|KL 散度|熵", ["math-info"]),
    (r"梯度|导数|偏导|链式法则|泰勒|微积分", ["math-calc"]),
    (r"凸优化|拉格朗日|对偶|KKT|梯度下降.*收敛|优化理论", ["math-opt"]),
    # ---- CV ----
    (r"目标检测|YOLO|Faster R-?CNN|SSD|RetinaNet|Anchor|RPN\b|RoI|NMS|非极大值|FPN\b|DETR|Cascade R-?CNN|CornerNet|CornerPooling|多尺度训练|正负样本|漏检|Bounding|bbox|mAP.*检测", ["cv-det"]),
    (r"实例分割|Mask R-?CNN|YOLACT|SOLO|实例", ["instance-seg"]),
    (r"语义分割|U-?Net|FCN|DeepLab|编码.*解码|分割", ["semantic-seg"]),
    (r"跟踪|KCF|SORT\b|DeepSORT|Tracking", ["cv-track"]),
    (r"人脸|Face|关键点.*人脸|人脸关键点", ["face-recog"]),
    (r"ReID|重识别|行人", ["face-recog"]),
    (r"光流|Optical Flow|FlowNet", ["optical-flow"]),
    (r"SLAM|回环检测|回环|Bundle Adjustment|BA\b|卡尔曼滤波|粒子滤波|紧耦合|松耦合|RANSAC|Gauss-?Newton|LM 算法|Ceres|三维重建|地图点", ["slam"]),
    (r"高斯滤波|均值滤波|中值滤波|双边滤波|引导滤波|滤波|去噪|腐蚀|膨胀|开运算|闭运算|形态学", ["image-filter"]),
    (r"边缘检测|Sobel|Canny|LoG|算子.*边缘", ["edge-detection"]),
    (r"角点|Harris|Shi-?Tomasi|FAST", ["corner-detection"]),
    (r"SIFT|SURF|ORB|特征点|特征提取|特征匹配|描述子", ["feature-detect"]),
    (r"颜色空间|HSV|RGB|仿射变换|透视变换|单应性|Homography|插值|HOG|轮廓|图像处理|模板匹配|Hough", ["cv-feature"]),
    (r"相机标定|内参|外参|畸变", ["camera-calib"]),
    (r"深度估计|双目|立体匹配|MonoDepth|视差", ["depth-est"]),
    (r"视频理解|Video Understanding|动作识别|TSN|视频.*表征", ["video-underst"]),
    (r"ViT|Vision Transformer|DeiT|Swin", ["vit"]),
    # ---- NLP ----
    (r"word2vec|Word2Vec|词嵌入|Embedding|GloVe|fastText|Sentence Embedding|文本表示|语义相似度", ["embedding"]),
    (r"Tokenizer|分词|Tokenization|BPE|WordPiece|SentencePiece|词表|词库", ["tokenization"]),
    (r"文本分类|情感分析|TextCNN|文本分类", ["nlp-cls"]),
    (r"机器翻译|Machine Translation|翻译", ["mt"]),
    (r"文本摘要|摘要|Summar", ["summ"]),
    (r"句法分析|依存|成分句法|Parser", ["syn-parse"]),
    (r"共指|篇章|语义分析|指代", ["coref"]),
    (r"信息抽取|关系抽取|事件抽取|实体抽取|Information Extraction", ["ie"]),
    (r"对话|聊天|Chatbot|多轮", ["dialog-mgmt"]),
    (r"NLP|自然语言处理|文本", ["embedding"]),
    # ---- 算法 / 语言 / 基础 ----
    (r"排序|快排|快速排序|归并排序|堆排序", ["algo-sort"]),
    (r"动态规划|背包|DP\b|递推|状态转移", ["algo-dp"]),
    (r"回溯|全排列|组合.*枚举|子集", ["algo-backtrack"]),
    (r"贪心|贪婪", ["algo-greedy"]),
    (r"分治|递归", ["algo-divide"]),
    (r"二叉树|二叉搜索树|遍历|树的|节点.*树|红黑树|AVL|堆|sorted_set|B 树|B\+ 树", ["algo-tree"]),
    (r"链表", ["algo-list"]),
    (r"栈|队列|单调栈|优先队列", ["algo-stack"]),
    (r"字符串匹配|KMP|回文|Manacher|Rabin", ["algo-string"]),
    (r"BFS|DFS|最短路径|Dijkstra|迪杰斯特拉|图论|拓扑排序|并查集", ["algo-graph"]),
    (r"二分查找|二分答案|二分", ["algo-search"]),
    (r"双指针|滑动窗口|数组|前缀和|差分", ["algo-array"]),
    (r"哈希表|哈希|Hash|字典", ["algo-hash"]),
    (r"时间复杂度|空间复杂度|复杂度", ["algo-complexity"]),
    (r"进程|线程|操作系统|内存管理|虚拟内存|死锁|调度|文件系统", ["os"]),
    (r"TCP|UDP|三次握手|四次挥手|HTTP|OSI|网络", ["network"]),
    (r"Go\b|Golang", ["go-lang"]),
    (r"Java\b", ["java"]),
    (r"Rust", ["rust"]),
    (r"Node\.?js|NodeJs|JavaScript|TypeScript", ["nodejs"]),
    (r"C\+\+|C语言|结构体|指针|虚函数|析构|static|联合体|模板|STL|编译", ["cpp"]),
    (r"Python|python|GIL|装饰器|列表推导|字典|虚拟环境|venv|pip", ["python"]),
    (r"SQL|数据库|索引|事务|MySQL", ["sql"]),
    (r"Spark|Hadoop|Flink|离线.*实时|流式计算|批处理|后端架构|Kafka", ["spark"]),
    (r"Linux|Shell|命令行", ["linux"]),
]

# 分节默认落点（未命中规则时使用）：series -> 分节关键词 -> tags
DEFAULTS = {
    "大模型面试题库": {"L1": ["llm"], "L2": ["transformer"], "L3": ["sft"], "L4": ["rlhf"], "L5": ["llm-deploy"], "L6": ["rag"], "综合": [], "未收录": []},
    "深度学习500问": {"ch01": ["dl-tensor"], "ch02": ["ml-basics"], "ch03": ["nn-basic"], "ch04": ["image-cls"], "ch05": ["dl-cnn"],
                  "ch06": ["dl-rnn"], "ch07": ["gan-vae"], "ch08": ["cv-det"], "ch09": ["semantic-seg"], "ch10": ["rl-mdp"],
                  "ch11": ["transfer-learning"], "ch12": ["dl-train"], "ch13": ["dl-opt"], "ch14": ["tuning"], "ch15": ["cuda"],
                  "ch16": ["embedding"], "ch17": ["quant"], "ch18": ["spark"], "ch19": []},
    "算法工程师面试题库": {"AI绘画基础": ["t2i"], "大厂高频算法题": [], "大模型基础": ["llm"], "机器学习基础": ["ml-basics"],
                   "模型部署基础": ["llm-deploy"], "深度学习基础": ["nn-basic"], "编程基础：Python": ["python"], "计算机基础": ["python"]},
    "深度学习面试宝典": {"docs": []},
}
COMPILED = [(re.compile(p, re.I), t) for p, t in RULES]


def decide(series, title, body, section):
    body = re.sub(r"关联技能点\*\* → [^\n]*", "", body)[:MIN_BODY]  # 剔除旧的关联技能行，避免自证
    text = title + "\n" + body
    for rx, tags in COMPILED:          # 先看标题：题目问什么就归什么
        if rx.search(title):
            return tags, "rule-title"
    for rx, tags in COMPILED:          # 标题判不出，再看正文
        if rx.search(text):
            return tags, "rule-body"
    d = DEFAULTS.get(series, {})
    for k, tags in d.items():
        if section.startswith(k):
            return tags, f"default:{k}"
    return [], "none"


def main():
    dry = "--dry-run" in sys.argv
    stats = collections.Counter()
    per_series = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    changed = 0
    for f in sorted(glob.glob(os.path.join(DIR, "*.md"))):
        t = open(f, encoding="utf-8").read()
        m = re.match(r"\A\+\+\+\n(.*?)\n\+\+\+\n", t, re.S)
        if not m:
            continue
        fm, body = m.group(1), t[m.end():]
        g = lambda k: (re.search(rf'(?m)^{k} = (.*)$', fm) or [None, None])[1]
        series = (g("series") or '[""]').strip('[]"')
        title = (g("title") or "").strip('"')
        desc = (g("description") or "").strip('"')
        if series in ("具身智能算法工程师面试题库", "VLA算法工程师面试题库"):
            # 两套具身题库已人工逐题挂标签（apply_embodied_answers.py / retag_vla.py），这里只统计进报告
            tags = [x.strip().strip('"') for x in (g("tags") or "").strip("[]").split(",") if x.strip()]
            stats[(series, "人工逐题")] += 1
            for tg in tags:
                per_series[series][tg] += 1
            continue
        note = re.search(r"（([^）]*)）\s*\"?$", desc)
        section = note.group(1) if note else ""
        tags, how = decide(series, title.split("·", 1)[-1], body, section)
        stats[(series, how.split(":")[0])] += 1
        for tg in tags:
            per_series[series][tg] += 1
        if not tags:
            examples[series].append(title[:60])
        old = (g("tags") or "").strip("[]").replace('"', "")
        if ",".join(tags) == old.replace(" ", ""):
            continue
        changed += 1
        if dry:
            continue
        fm2 = re.sub(r'(?m)^tags = .*$', "tags = [" + ", ".join(f'"{x}"' for x in tags) + "]", fm)
        fm2 = re.sub(r'(?m)^version = (\d+)$', lambda mm: f"version = {int(mm.group(1)) + 1}", fm2)
        body2 = re.sub(r"关联技能点\*\* → [^\n]*", "关联技能点** → " + ("、".join(f"`{x}`" for x in tags) or "（待归类）"), body, count=1)
        open(f, "w", encoding="utf-8").write("+++\n" + fm2 + "\n+++\n" + body2)
    print("DRY-RUN" if dry else "APPLIED", "changed:", changed)
    for (s, how), n in sorted(stats.items()):
        print(f"  {s:<12} {how:<8} {n}")
    for s, c in per_series.items():
        print(f"\n{s} top tags: " + ", ".join(f"{k}={v}" for k, v in c.most_common(25)))
    for s, v in examples.items():
        print(f"\n{s} 未归类样例: " + " | ".join(v[:12]))
    if not dry:
        lines = ["# 面试题 → 技能点 映射报告", "", "> 由 `scripts/retag_interview.py` 生成。按题目内容逐题判定，首个命中的规则即落点。", "",
                 "## 统计", "", "| 题库 | 规则命中 | 分节默认 | 未归类 | 人工逐题 |", "|---|---|---|---|---|"]
        for s in sorted({k[0] for k in stats}):
            lines.append(f"| {s} | {stats[(s, 'rule')]} | {stats[(s, 'default')]} | {stats[(s, 'none')]} | {stats[(s, '人工逐题')]} |")
        for s, c in per_series.items():
            lines += ["", f"## {s}", "", "| 技能点 | 题数 |", "|---|---|"] + [f"| `{k}` | {v} |" for k, v in c.most_common()]
        for s, v in examples.items():
            if v:
                lines += ["", f"## {s} · 未归类题目（{len(v)}）", ""] + [f"- {x}" for x in v]
        open(REPORT, "w", encoding="utf-8").write("\n".join(lines))


if __name__ == "__main__":
    main()
