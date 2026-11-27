# 素材记录：大语言模型训练综述（2026-11-25 投喂）

- **素材**：《大语言模型训练综述》——LLM 训练完整流程（预训练 / SFT / 偏好对齐 /
  Post-Training 与灾难性遗忘 / 分布式训练 / 训练优化 / 量化 / 数据工程 / 评估 /
  实践指南 / FAQ / 多模态与 Agent 训练 / 参考资源）
- **作者**：Tingde Liu；更新日期 2026-11-19；预计阅读 204 分钟
- **投喂时间**：2026-11-25（skill-extractor 流程提取）
- ⚠ **投喂内容截断说明**：消息超长被截断（约第 6 章张量并行 6.1 处），
  第 6.2–14 章原文未见。从目录与已见交叉引用判断，剩余章节（优化器/量化/
  数据工程/评估/实践指南/多模态与 Agent 训练）内容已被现有技能点覆盖
  （dl-opt/quant/data-pipeline/lm-eval/tuning/VLM/function-call 等）。

## 提取决策

### 入库（3 个新点 + 14 项 note 扩展）

| 新 id | 名称 | 等级 | 子领域 | 来源内容 |
|---|---|---|---|---|
| `forgetting` | 灾难性遗忘与防遗忘 | 进阶 | 后训练与对齐;预训练 | 第 5 章：遗忘机理（目标任务 loss 与遗忘线性正相关/LoRA 未解决/与模型大小无关）、经验回放 ~5%、伪经验回放（Magpie 自问自答）、Self-Output/Paraphrase/Token-level Filtering、RL 天然抗遗忘 |
| `sft-data` | 指令数据合成 | 进阶 | 后训练与对齐 | 第 3 章：Self-Instruct、Magpie 无 prompt 合成、多智能体协同（生成/反思/改写/评判）、PPL 过滤+嵌入多样性+难度分级、Evol-Instruct、课程学习 |
| `mu-param` | μP 参数化 | 高阶 | 预训练 | 2.6.2.2：Maximal Update Parameterization（Tensor Programs V）、宽度相关的初始化方差与学习率缩放、μTransfer 小模型调参迁移大模型 |

### note 扩展（并入已有技能点）

| 技能点 | 追加要点 | 素材章节 |
|---|---|---|
| `lm-objective` | FIM/MTP 多 Token 预测（DeepSeek-V3 串行模块、投机解码复用、λ 调度 0.3→0.1） | 2.3.3/2.6.3 |
| `tf-attention` | 稀疏注意力 NSA/DSA（闪电索引器 top-k）、混合线性注意力（MiniMax-01 7:1/Qwen3-Next GDN 3:1/Kimi Linear KDA 3:1；MiniMax M2 回归全注意力的争议） | 2.6.4 |
| `pt-amp` | FP8 训练（E4M3/E5M2 取舍、1×128 tile / 128×128 block 细粒度缩放、每 128 元素 FP32 累加、DeepSeek-V3 loss 误差 <0.25%） | 2.5.4.5 |
| `long-ctx` | PI/YaRN/NTK、RoPE 基频缩放（10k→500k）、Ring Attention 环形通信、LongLoRA 移位稀疏注意力 | 2.5.3 |
| `train-stability` | QK-Norm（OLMo2/Qwen3）、QK-Clip（Kimi K2 逐头 logit 阈值 100 缩放）、Adam β2 0.95、自动回滚 | 2.6.2 |
| `grpo` | DAPO（解耦裁剪+动态采样）/GSPO（序列级比率）/VAPO（轻量价值函数）/Dr.GRPO（去长度归一化）/CISPO（裁剪 IS 权重） | 4.6.4 |
| `rlhf` | RLAIF（AI 标注替代人类）、Constitutional AI（自我批评修正两阶段）、对齐税 | 4.3/4.4/4.5.5 |
| `dpo` | IPO（平方损失）/KTO（前景理论单标签）/ORPO（SFT 合并单阶段）/SimPO（长度归一化免参考） | 4.2.4 |
| `reasoning-train` | R1 四阶段（冷启动 SFT→推理 RL→拒绝采样 SFT→通用偏好 RL）、PRM vs ORM（R1 弃 PRM 的原因）、安全与推理解耦 | 4.5.2/4.5.3/4.5.5 |
| `distill` | 推理轨迹蒸馏（R1 80 万条轨迹 SFT、蒸馏 > 小模型自 RL）、在线策略蒸馏（逐 token 反向 KL、GKD/Qwen3 十分之一 GPU 时间） | 4.8 |
| `rlvr` | STaR（rationalization 倒推）、ReST（Grow/Improve 离线循环）、验证器数据飞轮 | 4.7 |
| `ft-tools` | Rollout 引擎（vLLM PagedAttention/SGLang RadixAttention 前缀复用）、训练→推理权重同步、Reward 服务化（沙箱/SymPy）、同步 vs 异步 off-policy | 4.6 |
| `lora` | Prefix Tuning/Adapter、目标层覆盖全部线性层、LoRA learns less and forgets less（rank 大→趋同全参） | 3.4.2 |
| `data-pipeline` | 中期训练（预训练末段高质量数据退火：Llama3 代码数学退火/OLMo2 Dolmino model souping/Qwen3 三阶段 30T→5T→32K） | 2.6.5 |

### 已存在映射（不新建）

素材主题 → 现有技能点：三阶段范式（预训练/SFT/对齐）→ sft/rlhf/dl-train；
分词器 BPE/词表 → tokenize；NTP/MLM 主体 → lm-objective；RoPE/ALiBi → tf-pos；
学习率调度/优化器 AdamW/Muon/WSD → dl-opt；梯度累积/线性缩放 → dl-train/dl-opt；
Flash Attention → tf-attention；MoE 路由/负载均衡/专家并行 → moe；
混合精度 FP16/BF16 master weights → pt-amp；DP/TP/PP/ZeRO/3D 并行 → dist-train；
量化 GPTQ/AWQ/QLoRA NF4/双重量化 → quant/lora；LoRA 数学/秩选择主体 → lora；
SFT loss mask/模板/超参 → sft；RLHF 三阶段/PPO/Reward Model 主体 → rlhf；
DPO 主体 → dpo；GRPO 主体/组相对优势 → grpo；RLVR/规则奖励 → rlvr；
缩放定律 Chinchilla → scaling-law；数据清洗/去重/配比 → data-pipeline；
评估基准 → lm-eval；OOM/断点恢复/监控 → tuning/ckpt-vram；
Unsloth → ft-tools（note 已含）；灾难性遗忘概念名 → cpt（note 已含，深内容入 forgetting 新点）；
VLM 融合训练/两阶段 → vlm；Agent 工具调用训练/Agentic RL → function-call/rl-agent；
Test-Time Compute Scaling → reasoning-train（note 已含）。

### 不提取（有据可查）

- **模型名**：GPT-1/2/3/4/5、BERT、T5、ChatGPT、InstructGPT、LLaMA 2/3、Mistral、
  Mixtral、DeepSeek-V3/V3.2/V4/R1、Qwen3/Qwen3.5、Kimi K2/K2.5/Linear、GLM-5、
  Phi-1/3、PaLM、Gemini、Claude、MiniMax-01/M2、gpt-oss、OLMo 2、Cerebras-GPT、
  MiniCPM、Vicuna、Alpaca、WizardLM、StarCoder、CodeLlama、DeBERTa、RoBERTa
- **数据集/基准名**：MMLU、GSM8K、HumanEval、AIME、ToxiGen、HarmBench、
  ShareGPT、OpenOrca、UltraChat、FLAN、Dolly-15k、Tulu 3、Dolmino、PRM800K、
  FineWeb-Edu、Common Crawl、Math-Shepherd
- **论文名/品牌方法论**：STaR、ReST、GKD、Magpie、Self-Instruct、Evol-Instruct、
  Constitutional AI（均作为关键词并入对应技能点 note）
- **公司名**：OpenAI、Anthropic、Meta、Google、AllenAI、Databricks
- **截断未见的第 6.2–14 章细节**：分布式细节/优化器对比表/量化格式表/
  数据配比表/评估清单/实践清单/FAQ/多模态 Agent 训练——判定均被
  dist-train/dl-opt/quant/data-pipeline/lm-eval/tuning/vlm/function-call 覆盖

## 原文要点留档（已见部分 §1–6.1）

### §1 基础概述
- 演进：2018-19 预训练范式 → 2020-21 规模化（GPT-3 175B、涌现）→ 2022-23
  对齐（InstructGPT/ChatGPT/RLHF/DPO）→ 2024 开源民主化（Llama3/MLA/FP8）→
  2025 推理模型与 Agent（R1 GRPO/思考模式切换/万亿 MoE）→ 2026 技术汇合
  （K2.5 原生多模态/GLM-5 MLA+DSA/Qwen3.5 GDN/V4 mHC 1.6T 总参 49B 激活
  100 万上下文 32T token + 在线策略蒸馏收尾）
- 三阶段成本占比：预训练 80-90%（数万亿 token/数千 GPU/数月）、SFT 5-10%
  （10k-100k 样本）、对齐 5-10%（数万偏好对）；学习率 1e-4~3e-4 /
  1e-5~5e-5 / 5e-7~5e-6
- 关键洞察：预训练=能力来源，SFT=能力激活（质量>数量），对齐=体验保证

### §2 预训练
- 分词器：字节级 BPE（256 字节初始字母表无 OOV）；词表大小取舍
  （大词表信息密度高 vs Embedding 参数大；MiniMind 500M 以下用 6.4k）
- 目标函数：NTP（Teacher Forcing+因果掩码）/ MLM（80-10-10 策略，BERT 双向）/
  Span Corruption（T5）/PrefixLM（UL2）/FIM（代码模型）；
  **MTP**：并行头（Gloeckle 2024）vs 串行模块（V3，深度 i-1 隐藏态与 token
  嵌入拼接），λ=0.3 前 10T→0.1，推理时可做投机解码草稿（接受率 85-90%，吞吐 1.8×）
- 数据：采集（CC/书籍/代码/arXiv/百科）→过滤→去重（精确+MinHash/LSH，
  防评测泄露）→分词→配比；Chinchilla ~20 tokens/参数
- 关键技术：Warmup+Cosine（1-2% 步数）/WSD 持续训练；batch 按 token 计
  逐步增大（GPT-3 32K→3.2M、PaLM 1M→4M）；线性缩放规则（SGD 经验，
  Adam 更接近平方根，超临界 batch 收益递减）
- 上下文：短→长渐进（Llama3 8K 15T→6 阶段 128K 用 800B）；PI/YaRN/ALiBi/
  RoPE 基频/Ring Attention（KV 显存线性分摊）/LongLoRA
- 混合精度：BF16 首选（指数位同 FP32）；FP8 见决策表 pt-amp
- MoE：Switch/Mixtral/V3(256+1 共享, top-8, 671B/37B)/Qwen3-235B/K2(384+1,
  top-8, 1.04T/32B 约 3%)/gpt-oss(128, top-4)；辅助损失均衡 α≈0.01 vs
  V3 无辅助损失偏置项；细粒度专家趋势（All-to-All 通信与均衡更难）
- 稳定性：WSD/μP/loss spike（梯度裁剪/BF16/回滚/β2=0.95/QK-Norm/QK-Clip——
  K2 配合 Muon 15.5T 无 spike）
- 高效注意力：NSA 三分支（压缩块/细粒度块/滑窗+门控）；DSA 闪电索引器
  （轻量头 FP8 打分取 top-n，KL 对齐稠密再稀疏训练，O(n²)→O(n·top)）；
  线性+全注意力混合比例（7:1/3:1/3:1）；MiniMax M2 回归全注意力（多跳推理
  与 Agent 短板当时评测看不出）
- 中期训练：Llama3 退火评数据价值/OLMo2 退火 souping/Qwen3 30T→5T→32K

### §3 SFT
- 目标：只对 Assistant 部分算 loss（label=-100 loss mask，不改 attention mask）
- 数据：人工标注（$5-20/样本，InstructGPT 13k/LLaMA-2 27.5k）vs 蒸馏
  （Self-Instruct 10k 约 $300-600）；质量>数量（Phi-1 1.3B+7B 教科书数据
  HumanEval 50.6% 超 StarCoder-15B 33.6%）；指令类型配比（问答 30-40%/
  创意 15-20%/抽取/代码/数学/多轮各 10-15%）
- 合成与过滤：Magpie（chat template 预设前缀诱导生成用户指令）、多智能体
  （生成/反思/改写/LLM-as-Judge 1-10 分）、PPL 过滤（过高语无伦次/过低模板化）、
  嵌入聚类去相似、困难度分级
- PEFT：LoRA（r 8-64、alpha=r~2r、目标层全线性层更优、A 随机 B 零初始化、
  0.78% 参数）、QLoRA（4-bit NF4 基座）、Prefix Tuning（0.1%）、Adapter（2-4%）；
  LoRA learns less and forgets less（rank 大→趋同全参）
- Unsloth：CUDA kernel 重写 2× 速度/70% 显存省；指令模板 ChatML 等

### §4 偏好对齐
- RLHF：偏好排序→RM→PPO+KL 约束，4 模型同跑；Reward Hacking 风险
- DPO：隐式 RM 免显式训练，2 模型监督学习，省 50%+；PPO 调优充分时仍可更强
- RLAIF/Constitutional AI：AI 标注省 90% 成本；宪法准则自我批评修正两阶段
- GRPO：组内相对优势去 Critic（2 模型 vs 4，省 50-70% 显存）；组内归一化消
  梯度不稳；R1 四阶段；规则奖励（正则 \boxed{} 提取+沙箱编译、格式奖励）；
  PRM（密集但贵且易 hacking，R1 列为失败尝试）vs ORM（稀疏但可靠）
- Test-Time Compute Scaling：第二条 Scaling Law——推理 token 数与训练 FLOPs
  两条对数线性曲线可互相替代；o1 隐藏 CoT vs R1 全开源；思考模式切换/思考预算
- RL 基建：Rollout 推理密集（G=8-64，数千 token/条）、vLLM/SGLang、权重同步
  延迟是异步关键瓶颈、Reward 服务化（代码沙箱/SymPy）
- GRPO 改进：DAPO 动态采样过滤零梯度组/GSPO 序列级比率（MoE 稳定性）/
  VAPO 轻量价值函数/Dr.GRPO 去长度归一化/CISPO 保反思 token 梯度
- Self-Play：STaR（答案倒推 rationalization）/ReST（Grow+Improve 离线）/
  验证器飞轮（限客观任务，开放写作仍需人工）
- 蒸馏：R1 80 万条轨迹蒸馏（Qwen-32B 蒸馏 > 同基座直接 RL）；蒸馏+二次 RL
  （DeepScaleR）；在线策略蒸馏（学生采样+教师逐 token 反向 KL，Qwen3 1/10
  GPU 时间、GKD 起源）

### §5 Post-Training 与灾难性遗忘
- 四个案例：LLaMA-2 教中文→安全崩溃（干净语料也崩）；Alpaca 无害数据也降
  安全（10 条身份切换样本即崩）；LLaMA-3 教工具→数学 19.6%→3.6%；多模态
  Post-Training→JSON 输出能力消失
- 规律：目标任务 loss 与遗忘线性正相关（训得越好忘得越多）；LoRA 未解决
  （学的少忘的少）；1B-7B 与模型大小无关
- 方法：经验回放 ~5%（旧知识藏起来而非删除）；伪经验回放（Magpie 自问自答
  造疑似历史数据，Meta/Google 不发训练数据的现实约束）；Self-Output（模型
  自己的答案替代人类标注，风格一致遗忘少）/Paraphrase（8/9 场景更优）/
  Token-level Filtering（跳过最难 20% token，双域均提升）；RL 训练天然
  Self-Output 相似→抗遗忘（解释 RL 放最后）
- 黄金法则：不只看目标任务，全面评估 Safety+通用能力

### §6 分布式训练（截断前仅 6.1）
- DP/DDP 原理；后文（TP/PP/ZeRO/3D 并行）已由 dist-train 覆盖，原文未及见
