#!/usr/bin/env python3
"""按《技能库诊断报告》落地：补 8 + 拆 1 / 合并 5 / 补强 4 / transformer 去 MoE。
幂等：重复运行不会叠加。原文正文 1:1 保留，合并时整篇附入主技能。
用法：python3 scripts/apply_skill_audit.py [--preview]
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SK = ROOT / "sources/skills.md"
CONTENT = ROOT / "sources/content/skills"
TODAY = "2026-12-13"
MARK = "audit-2026-12-13"

# ---------- 1. 新增技能点（8 补充 + 1 拆分）----------
NEW = [
    dict(id="sql", name="SQL", level="入门", sub="工具使用", status="待攻克",
         note="SELECT/JOIN/GROUP BY、窗口函数、索引与执行计划、事务与隔离级别",
         src="JD 补充 2026-12-13",
         doc="# SQL\n\n> **等级**：入门 ｜ **子领域**：工具使用 ｜ **技能 ID**：`sql`\n\n"
             "## 技能概述\n\nSQL 是与数据打交道的基本功，几乎所有算法/数据岗 JD 都会点名。"
             "核心是聚合与多表关联：GROUP BY 做分组统计，JOIN 做表连接，窗口函数做组内排名与累计。\n\n"
             "## 核心要点\n\n"
             "- **聚合与分组**：WHERE 先过滤、GROUP BY 再分组、HAVING 过滤分组结果、SELECT 最后投影。\n"
             "- **JOIN 语义**：INNER/LEFT/RIGHT/FULL 的区别，一对多连接导致的行数膨胀要用去重或预聚合规避。\n"
             "- **窗口函数**：ROW_NUMBER/RANK/DENSE_RANK 与 PARTITION BY，用于取每组 Top-N、去重。\n"
             "- **索引与执行计划**：B+ 树索引、最左前缀、覆盖索引；用 EXPLAIN 看是否走索引、是否有全表扫描。\n"
             "- **事务**：ACID 与四种隔离级别，脏读/不可重复读/幻读的差别。\n\n"
             "## 推荐学习资源\n\n"
             "- 《SQL 必知必会》\n"
             "- [SQL Tutorial - W3Schools](https://www.w3schools.com/sql/)\n\n"
             "## 关联技能点\n\n→ `pandas`、`spark`、`data-system`、`feature-store`\n"),
    dict(id="sklearn", name="scikit-learn", level="基础", sub="工具使用", status="待攻克",
         note="Pipeline 与列变换、交叉验证与网格搜索、特征工程、常用 estimator 选型",
         src="JD 补充 2026-12-13",
         doc="# scikit-learn\n\n> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`sklearn`\n\n"
             "## 技能概述\n\nscikit-learn 是传统机器学习的默认工具库，JD 常与 NumPy/Pandas 一起点名。"
             "它的价值在于统一的 fit/transform/predict 接口，以及把预处理与模型串成 Pipeline 避免数据泄漏。\n\n"
             "## 核心要点\n\n"
             "- **Pipeline 与 ColumnTransformer**：把缺失值填充、编码、标准化与 estimator 串起来，"
             "交叉验证时变换只在训练折拟合，杜绝泄漏。\n"
             "- **交叉验证与调参**：KFold/StratifiedKFold、GridSearchCV/RandomizedSearchCV。\n"
             "- **特征工程**：OneHot/Ordinal 编码、TF-IDF、标准化与归一化、多项式特征。\n"
             "- **选型速查**：线性/逻辑回归、SVM、决策树与集成、KMeans、PCA，各有适用数据规模与假设。\n\n"
             "## 推荐学习资源\n\n"
             "- [scikit-learn 官方文档](https://scikit-learn.org/stable/)\n\n"
             "## 关联技能点\n\n→ `numpy`、`pandas`、`ml-linear`、`feat-eng`、`metrics`\n"),
    dict(id="spark", name="Spark / Hadoop 大数据处理", level="基础", sub="工具使用", status="待攻克",
         note="Spark SQL/DataFrame、宽窄依赖与 shuffle、Spark 调优、Hadoop/Hive 生态",
         src="JD 补充 2026-12-13",
         doc="# Spark / Hadoop 大数据处理\n\n> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`spark`\n\n"
             "## 技能概述\n\n大数据处理框架（Spark/Hadoop/Hive）是数据岗与算法工程岗 JD 的常见标签。"
             "Spark 用内存计算与 DAG 调度把批处理做得比 MapReduce 快一个量级。\n\n"
             "## 核心要点\n\n"
             "- **核心抽象**：RDD 与 DataFrame/Dataset、惰性求值、transformation 与 action。\n"
             "- **宽窄依赖与 shuffle**：窄依赖可流水线执行，宽依赖触发 shuffle；减少 shuffle 是调优主线。\n"
             "- **调优**：分区数、广播join 替代 shuffle join、数据倾斜处理、序列化与内存管理。\n"
             "- **生态**：Spark SQL、Structured Streaming、Hive  metastore、HDFS。\n\n"
             "## 推荐学习资源\n\n"
             "- [Spark 官方文档](https://spark.apache.org/docs/latest/)\n\n"
             "## 关联技能点\n\n→ `sql`、`data-system`、`feature-store`、`dist-train`\n"),
    dict(id="causal-infer", name="因果推断", level="进阶", sub="机器学习", status="待攻克",
         note="潜在结果框架、DID/合成控制/PSM/IV、uplift modeling、混淆与选择偏差",
         src="JD 补充 2026-12-13",
         doc="# 因果推断\n\n> **等级**：进阶 ｜ **子领域**：机器学习 ｜ **技能 ID**：`causal-infer`\n\n"
             "## 技能概述\n\n因果推断回答\"干预会带来什么变化\"，而不只是相关。数据科学岗 JD 明确要求 "
             "causal inference（DID、synthetic control、PSM、IV、uplift modeling），用于无法做 A/B 时的效果评估。\n\n"
             "## 核心要点\n\n"
             "- **潜在结果框架**： Treatment/Control 的潜在结果之差即个体因果效应，"
             "根本难题是反事实不可观测。\n"
             "- **识别假设**：可忽略性、重叠性、SUTVA；混淆变量与对撞变量的处理。\n"
             "- **常用方法**：双重差分（DID）与平行趋势、合成控制、倾向得分匹配（PSM）、工具变量（IV）、断点回归。\n"
             "- **增益建模**：uplift modeling 估计个体处理增益，用于精准营销而非平均效应。\n\n"
             "## 推荐学习资源\n\n"
             "- [Causal Inference for The Brave and True](https://matheusfacure.github.io/python-causality-handbook/)\n\n"
             "## 关联技能点\n\n→ `stats-infer`、`eval-ml`、`ab-test`、`decision-tree`\n"),
    dict(id="langchain", name="LangChain", level="进阶", sub="大模型工具链", status="待攻克",
         note="模型链 Chains、基于文档问答 RAG、Agent、记忆与工具调用、LCEL 组合",
         src="JD 补充 2026-12-13",
         doc="# LangChain\n\n> **等级**：进阶 ｜ **子领域**：大模型工具链 ｜ **技能 ID**：`langchain`\n\n"
             "## 技能概述\n\nLangChain 是把大模型能力编排成应用的主流框架，JD 中增速极快。"
             "它把模型、提示、记忆、工具、检索统一成可组合的链（Chain），是 LLM 应用开发的 glue code。\n\n"
             "## 核心要点\n\n"
             "- **模型链 Chains**：把 prompt → model → output parser 串成链，LCEL 用 `|` 组合。\n"
             "- **基于文档的问答**：加载 → 切分 → 向量化 → 检索 → 生成，即 RAG 的标准流水线。\n"
             "- **Agent 与工具**：让模型决定何时调用工具、多步推理（ReAct 范式）。\n"
             "- **记忆**：对话历史的存取与摘要，短期/长期记忆分离。\n\n"
             "## 推荐学习资源\n\n"
             "- [LangChain 官方文档](https://python.langchain.com/docs/)\n"
             "- 本地课程：LLMs-Interview《LangChain for LLM Application Development》\n\n"
             "## 关联技能点\n\n→ `rag`、`langgraph`、`agent-framework`、`tool-calling`、`prompt-eng`\n"),
    dict(id="feature-store", name="特征存储与数据版本", level="进阶", sub="AI 工程化", status="待攻克",
         note="Feature Store（Feast）、数据版本（DVC/Delta）、实验追踪（MLflow/W&B）、训练服务一致性",
         src="JD 补充 2026-12-13",
         doc="# 特征存储与数据版本\n\n> **等级**：进阶 ｜ **子领域**：AI 工程化 ｜ **技能 ID**：`feature-store`\n\n"
             "## 技能概述\n\nML Engineer JD 常要求 feature stores、data versioning、experiment tracking"
             "（MLflow/W&B/Feast）。这套基建解决的是训练-服务特征一致性与实验可复现。\n\n"
             "## 核心要点\n\n"
             "- **Feature Store**：在线/离线特征统一定义与供给，point-in-time join 避免时间泄漏（Feast 等）。\n"
             "- **数据版本**：对数据集做版本管理（DVC/Delta Lake），让每次训练可追溯到确切数据快照。\n"
             "- **实验追踪**：记录参数、指标、产物与代码版本（MLflow/W&B），支持对比与回滚。\n"
             "- **一致性**：训练用批处理特征、推理用实时特征，同一定义避免 training-serving skew。\n\n"
             "## 推荐学习资源\n\n"
             "- [Feast 官方文档](https://docs.feast.dev/)\n\n"
             "## 关联技能点\n\n→ `mlops`、`data-loop`、`data-quality`、`eval-ml`\n"),
    dict(id="time-series", name="时间序列分析", level="进阶", sub="机器学习", status="待攻克",
         note="趋势/季节/平稳性、ARIMA/Prophet、时序交叉验证、Marketing Mix Modeling",
         src="JD 补充 2026-12-13",
         doc="# 时间序列分析\n\n> **等级**：进阶 ｜ **子领域**：机器学习 ｜ **技能 ID**：`time-series`\n\n"
             "## 技能概述\n\n时间序列是数据科学岗的高频题型，JD 常写 time-series models 与 "
             "Marketing Mix Modeling（MMM）。它与普通回归的关键差别是数据按时间依赖、不能随机打乱。\n\n"
             "## 核心要点\n\n"
             "- **分解与平稳性**：趋势/季节/周期/噪声分解；ADF 检验与差分使其平稳。\n"
             "- **经典模型**：ARIMA（p,d,q）、SARIMA、指数平滑（Holt-Winters）、Prophet。\n"
             "- **验证方式**：按时间切分做滚动/扩展窗口交叉验证，禁止随机打乱造成未来信息泄漏。\n"
             "- **MMM**：用回归分解各营销渠道对销售的贡献，处理广告滞后与饱和效应。\n\n"
             "## 推荐学习资源\n\n"
             "- [Forecasting: Principles and Practice](https://otexts.com/fpp3/)\n\n"
             "## 关联技能点\n\n→ `stats-infer`、`pandas`、`eval-ml`、`causal-infer`\n"),
    dict(id="responsible-ai", name="负责任 AI 与治理", level="高阶", sub="质量与安全", status="待攻克",
         note="公平性与偏见、可解释性、隐私与合规、AI 治理框架、模型卡与审计",
         src="JD 补充 2026-12-13",
         doc="# 负责任 AI 与治理\n\n> **等级**：高阶 ｜ **子领域**：质量与安全 ｜ **技能 ID**：`responsible-ai`\n\n"
             "## 技能概述\n\n负责任 AI（Responsible AI）是 LinkedIn 增速第一的技能（+517%），"
             "Lightcast 也把 AI Strategy/Governance/Ethics 列为独立子类。它关注模型公平、可解释、隐私与合规。\n\n"
             "## 核心要点\n\n"
             "- **公平性**：群体公平与个体公平指标（demographic parity、equalized odds）、偏见来源与缓解。\n"
             "- **可解释性**：SHAP/LIME 等事后解释、可解释模型与特征归因。\n"
             "- **隐私**：差分隐私、联邦学习、成员推断攻击与数据脱敏。\n"
             "- **治理**：模型卡与数据表、审计日志、风险分级与人工兜底，对齐监管要求。\n\n"
             "## 推荐学习资源\n\n"
             "- [Google PAIR - Responsible AI](https://pair.withgoogle.com/)\n\n"
             "## 关联技能点\n\n→ `safety-align`、`eval-ml`、`model-fairness`、`ai-eval`\n"),
    dict(id="peft-adapter", name="Adapter / Prefix / Prompt 微调", level="进阶", sub="后训练与对齐", status="待攻克",
         note="Adapter、Prefix/Prompt Tuning、P-Tuning v2、(IA)³ 等非低秩 PEFT 谱系及其与 LoRA 的取舍",
         src="拆分自 lora 2026-12-13",
         doc="# Adapter / Prefix / Prompt 微调\n\n> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`peft-adapter`\n\n"
             "## 技能概述\n\n这是一类**不改动底座权重结构**的参数高效微调（PEFT）方法："
             "在层间插入小模块（Adapter）或在输入侧拼可训练的软提示（Prefix/Prompt Tuning），"
             "只训练这些新增参数。它与 LoRA 的低秩重参数化路线并列，是 PEFT 的另一大谱系。\n\n"
             "## 核心机制\n\n"
             "- **Adapter**：在每个 Transformer 层的 FFN 后插入 down-up 小瓶颈，只训练瓶颈参数，"
             "推理仍要走额外路径（有少量延迟）。\n"
             "- **Prefix Tuning**：在每层注意力 Key/Value 前拼可训练的前缀向量。\n"
             "- **Prompt Tuning / P-Tuning v2**：只在输入层拼软提示（前者）或每层都加（后者），"
             "参数量最小，但对底座规模更敏感。\n"
             "- **(IA)³**：只缩放注意力和 FFN 的激活，训练参数极少。\n\n"
             "## 与 LoRA 的取舍\n\n"
             "LoRA 走低秩重参数化，能把增量合并回底座、推理零延迟；Adapter/Prefix 系在推理时要保留"
             "额外结构或占用序列长度，通常更慢，但在某些生成场景表达力更强。JD 会分别点名"
             "LoRA / QLoRA / Adapter，需能说清各自机制与适用。\n\n"
             "## 推荐学习资源\n\n"
             "- [LoRA 原论文（含 PEFT 谱系对比）](https://arxiv.org/abs/2106.09685)\n"
             "- [Hugging Face PEFT 文档](https://huggingface.co/docs/peft/)\n\n"
             "## 关联技能点\n\n→ `lora`、`qlora`、`sft`、`dpo`、`quant`\n"),
]

# ---------- 2. 合并：drop 正文整篇附入 keep ----------
MERGES = [
    dict(keep="reflection", drop="reflexion",
         keep_name="Reflection / Reflexion",
         keep_note="生成-评审-修正循环、批评信号设计；Reflexion 的语言化经验、Actor/Evaluator/Self-Reflection 三角、无梯度语言强化学习"),
    dict(keep="ad-geo", drop="ro-lie",
         keep_name="三维几何与李群李代数",
         keep_note="SO(3)/SE(3)、欧拉角/四元数、hat/vee、指数对数映射（Rodrigues）、伴随表示与扰动模型、变换链",
         keep_sub="数学与控制;机器人数学"),
    dict(keep="dist-train", drop="train-framework",
         keep_name="分布式训练与框架",
         keep_note="数据/模型/流水线并行（DDP/FSDP/DeepSpeed/Megatron）、ZeRO、显存账本与通信优化、流水线气泡调度"),
    dict(keep="tuning", drop="train-stability",
         keep_name="训练调参与稳定性诊断",
         keep_note="loss 看诊：过拟合/梯度爆炸/学习率策略；loss spike、梯度裁剪、QK-Norm/QK-Clip、Adam β2=0.95、自动回滚"),
    dict(keep="data-loop", drop="ota-fleet",
         keep_name="数据闭环体系",
         keep_note="挖掘-标注-训练-回归自动化流水线、CVAT/Scale；影子模式、数据回流与持续迭代（OTA）、自进化飞轮",
         keep_sub="数据与仿真;AI 工程化;物理AI 数据工厂;系统与工程"),
]

# ---------- 3. 现有行要点改写（key=id -> 新 note；None 表示只删某片段）----------
REWRITE_NOTE = {
    "transformer": "三谱系架构（Encoder-only/Decoder-only/Enc-Dec）、残差+Pre-Norm 骨架、FFN/SwiGLU 知识存储、Teacher Forcing、BERT/GPT/ViT 谱系、nanoGPT 最小实现（注意力见 tf-attention、位置编码见 tf-pos）",
    "rec-system": "MF(user/item偏置)、FM(二阶交叉线性复杂度)、AutoRec、CTR预估；Wide&Deep/DeepFM 特征交叉、MMOE/ESMM/PLE 多目标建模",
    "mlops": "MLflow/W&B、训练-注册-部署管线、实验追踪与数据版本（详见 feature-store）",
    "lora": "低秩分解、秩选择、QLoRA 量化基座、AdaLoRA SVD 动态分配秩、DoRA 幅值+方向分解、PiSSA/S-LoRA（非低秩 PEFT 见 peft-adapter）、全线性层覆盖、learns less/forgets less",
}
# 合并主行的名称/要点/子领域覆盖
for m in MERGES:
    REWRITE_NOTE[m["keep"]] = m["keep_note"]

LEVELS = ["入门", "基础", "进阶", "高阶", "资深"]
DROP_IDS = {m["drop"] for m in MERGES}


def front_matter_and_body(text):
    """返回 (front_matter_plus_prefix, body_after_level_line)。正文保留从 '## 技能概述' 起。"""
    lines = text.splitlines()
    # 找 '## 技能概述' 作为正文锚点
    for i, ln in enumerate(lines):
        if ln.strip() == "## 技能概述":
            return lines, i
    return lines, min(6, len(lines))


def new_skill_row(s):
    return (f"| `{s['id']}` | {s['name']} | {s['note']} | {s['status']} | — | — | "
            f"{s['sub']} | {s['src']} |")


def write_front_matter(name, desc, version=1):
    return (f"+++\ndescription = \"{desc}\"\nversion = {version}\n"
            f"updated = \"{TODAY}\"\nmath = false\n+++\n\n")


def process_skills_md(preview=False):
    text = SK.read_text(encoding="utf-8")
    lines = text.splitlines()
    out = []
    # 段级计数
    level_count = {lv: 0 for lv in LEVELS}
    cur_level = None
    level_insert = {lv: None for lv in LEVELS}  # 该段最后一个数据行索引(out 内)
    # 先解析一遍确定各段数据行在 out 中的结束位置：边遍历边记录
    new_by_level = {lv: [] for lv in LEVELS}
    for s in NEW:
        new_by_level[s["level"]].append(s)

    replaced = set()
    for ln in lines:
        mh = re.match(r"^## (入门|基础|进阶|高阶|资深)（(\d+)）", ln)
        if mh:
            cur_level = mh.group(1)
            out.append(ln)  # 计数稍后统一改
            continue
        # 其它 ## 标题：结束当前段
        if ln.startswith("## "):
            cur_level = None
            out.append(ln)
            continue
        mm = re.match(r"^\| `([a-z0-9-]+)` \|", ln)
        if mm and cur_level:
            sid = mm.group(1)
            if sid in DROP_IDS:
                continue  # 删除被合并行
            if sid in REWRITE_NOTE:
                parts = ln.split(" | ")
                # parts: ['| `id`', '名称', '要点', '状态', '父', '子', '子领域', '来源 |']
                parts[1] = next((m["keep_name"] for m in MERGES if m["keep"] == sid), parts[1])
                parts[2] = REWRITE_NOTE[sid]
                for m in MERGES:
                    if m["keep"] == sid and m.get("keep_sub"):
                        parts[6] = m["keep_sub"]
                ln = " | ".join(parts)
                replaced.add(sid)
            out.append(ln)
            level_insert[cur_level] = len(out) - 1
            continue
        out.append(ln)

    # 插入新行到各段末（倒序插入，避免索引错位）
    for lv in LEVELS:
        rows = [new_skill_row(s) for s in new_by_level[lv]]
        if not rows:
            continue
        pos = level_insert[lv]
        if pos is None:
            raise SystemExit(f"未找到 {lv} 段数据行，终止")
        out[pos + 1:pos + 1] = rows

    new_text = "\n".join(out) + "\n"
    # 更新计数标题（按各段实际数据行数）
    for lv in LEVELS:
        seg = re.search(rf"(^## {lv}（)(\d+)(）.?$)", new_text, re.M)
        block = re.search(rf"^## {lv}（\d+）.*?(?=^## |\Z)", new_text, re.M | re.S).group(0)
        cnt = len(re.findall(r"^\| `[a-z0-9-]+` \|", block, re.M))
        new_text = new_text.replace(seg.group(0), f"{seg.group(1)}{cnt}{seg.group(3)}", 1)
    # 更新总数
    total = sum(len(re.findall(r"^\| `[a-z0-9-]+` \|",
                               re.search(rf"^## {lv}（\d+）.*?(?=^## |\Z)", new_text, re.M | re.S).group(0), re.M))
                for lv in LEVELS)
    new_text = re.sub(r"当前共 \*\*\d+\*\* 个技能点（已点亮 (\d+) / 学习中 (\d+) / 待攻克 (\d+)）",
                      lambda m: (f"当前共 **{total}** 个技能点（已点亮 {m.group(1)} / 学习中 "
                                 f"{int(m.group(2)) - 1} / 待攻克 {int(m.group(3)) + 9 - 4}）"),
                      new_text, count=1)
    if preview:
        print(f"[preview] skills.md 技能 {394} -> {total}")
        for lv in LEVELS:
            block = re.search(rf"^## {lv}（\d+）.*?(?=^## |\Z)", new_text, re.M | re.S).group(0)
            print(f"  {lv}: {len(re.findall(r'^\| `[a-z0-9-]+` \|', block, re.M))}")
        print(f"  改写行: {sorted(replaced)}")
        print(f"  删除行: {sorted(DROP_IDS)}")
        print(f"  新增行: {[s['id'] for s in NEW]}")
        return
    SK.write_text(new_text, encoding="utf-8")
    print(f"[ok] skills.md 技能 394 -> {total}，新增 {len(NEW)} / 删除 {len(DROP_IDS)} / 改写 {len(replaced)}")


def bump_version(text):
    m = re.search(r'^version = (\d+)', text, re.M)
    if m:
        return text.replace(f"version = {m.group(1)}", f"version = {int(m.group(1)) + 1}", 1)
    return text


def merge_bodies(preview=False):
    for m in MERGES:
        kp = CONTENT / f"{m['keep']}.md"
        dp = CONTENT / f"{m['drop']}.md"
        if not kp.exists() or not dp.exists():
            print(f"[skip] merge {m['drop']}->{m['keep']}: 文件缺失")
            continue
        ktext = kp.read_text(encoding="utf-8")
        if f"audit-merge:{m['drop']}" in ktext:
            print(f"[skip] merge {m['drop']}->{m['keep']}: 已合入")
            continue
        dtext = dp.read_text(encoding="utf-8")
        dlines, anchor = front_matter_and_body(dtext)
        # 取被合并方 H1 标题作为附节名
        h1 = next((l for l in dlines if l.startswith("# ")), f"# {m['drop']}")
        h2 = "## " + h1[2:].strip()
        body = "\n".join(dlines[anchor:]).strip()
        appendix = f"\n\n<!-- audit-merge:{m['drop']} -->\n\n{h2}\n\n{body}\n"
        if preview:
            print(f"[preview] merge {m['drop']} -> {m['keep']} (附节 {len(body)} 字符)")
            continue
        kp.write_text(bump_version(ktext.rstrip()) + appendix, encoding="utf-8")
        dp.unlink()
        print(f"[ok] merge {m['drop']} -> {m['keep']}: 正文整篇附入，删除 {m['drop']}.md")


def write_new_docs(preview=False):
    for s in NEW:
        p = CONTENT / f"{s['id']}.md"
        if preview:
            print(f"[preview] new doc {s['id']}.md ({len(s['doc'])} 字符)")
            continue
        if p.exists():
            print(f"[skip] {s['id']}.md 已存在")
            continue
        fm = write_front_matter(s["name"], s["note"])
        p.write_text(fm + s["doc"], encoding="utf-8")
        print(f"[ok] new doc {s['id']}.md")


def fix_refs(preview=False):
    """把全库正文与 skills.md 里指向被删 id 的引用改为主 id（只改反引号 id 与表格 id 列）。"""
    mapping = {m["drop"]: m["keep"] for m in MERGES}
    changed = 0
    for p in [SK] + list(CONTENT.glob("*.md")):
        t = p.read_text(encoding="utf-8")
        nt = t
        for drop, keep in mapping.items():
            nt = nt.replace(f"`{drop}`", f"`{keep}`")
            nt = re.sub(rf"(?<=→ `){drop}(?=`)", keep, nt)
        if nt != t:
            changed += 1
            if not preview:
                p.write_text(nt, encoding="utf-8")
    print(f"{'[preview]' if preview else '[ok]'} 引用修正涉及 {changed} 个文件")


if __name__ == "__main__":
    preview = "--preview" in sys.argv
    print("=== skills.md ===")
    process_skills_md(preview)
    print("\n=== 正文合并 ===")
    merge_bodies(preview)
    print("\n=== 新增正文 ===")
    write_new_docs(preview)
    print("\n=== 引用修正 ===")
    fix_refs(preview)
    print("\n预览完成，未写盘" if preview else "\n全部写盘完成")
