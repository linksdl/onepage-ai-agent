#!/usr/bin/env python3
"""按统一正文模板生成 9 篇新增技能文档（合/拆/补判断后的"构造正文模板"环节）。
模板元素：技能概述 + mermaid 流程图 + LaTeX 公式 + 代码块 + 对比表格 + 面试追问链 +
推荐学习资源（公开一手链接）+ 关联技能点。幂等，重复运行内容一致。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTENT = ROOT / "sources/content/skills"
TODAY = "2026-12-13"


def doc(id, name, level, sub, note, desc, body, math=False, version=1):
    fm = (f'+++\ndescription = "{desc}"\nversion = {version}\n'
          f'updated = "{TODAY}"\nmath = {"true" if math else "false"}\n+++\n\n')
    head = (f"# {name}\n\n> **等级**：{level} ｜ **子领域**：{sub} ｜ **技能 ID**：`{id}`\n\n")
    return fm + head + body.strip() + "\n"


DOCS = {}

DOCS["sql"] = doc(
    "sql", "SQL", "入门", "工具使用",
    "SELECT/JOIN/GROUP BY、窗口函数、索引与执行计划、事务与隔离级别",
    "结构化查询语言：聚合分组、多表连接、窗口函数、索引与执行计划、事务隔离，数据岗与算法岗的通用硬技能。",
    """## 技能概述

SQL 是与数据打交道的基本功，几乎所有算法/数据岗 JD 都会点名（"熟练掌握 Python/SQL"）。核心是**描述"要什么"而非"怎么做"**，由优化器决定执行路径。

## 一条查询的逻辑执行顺序

```mermaid
flowchart TD
  A[FROM / JOIN<br/>确定数据源] --> B[WHERE<br/>行级过滤]
  B --> C[GROUP BY<br/>分组]
  C --> D[HAVING<br/>组级过滤]
  D --> E[SELECT<br/>投影 / 聚合]
  E --> F[ORDER BY<br/>排序]
  F --> G[LIMIT<br/>截断]
```

理解这个顺序是写出正确 SQL 的关键：`WHERE` 在分组前过滤行，`HAVING` 在分组后过滤组，所以聚合函数的条件必须写在 `HAVING`。

## 多表连接

| JOIN 类型 | 结果 | 典型用途 |
| --- | --- | --- |
| INNER | 两表都匹配的行 | 取交集 |
| LEFT | 左表全保留，右表补 NULL | 统计"左表有、右表无" |
| RIGHT / FULL | 右表全保留 / 并集 | 对称场景较少用 |

一对多 JOIN 会让行数膨胀，做汇总前要先去重或预聚合，否则金额、计数会被重复计算。

```sql
-- 每个用户的订单总额（先聚合再连接，避免明细重复）
SELECT u.user_id, u.name, COALESCE(o.total, 0) AS total
FROM users u
LEFT JOIN (
  SELECT user_id, SUM(amount) AS total
  FROM orders GROUP BY user_id
) o ON u.user_id = o.user_id;
```

## 窗口函数

窗口函数在不折叠行的前提下做组内计算，是取 Top-N、去重的利器：

```sql
SELECT user_id, order_date, amount,
  ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY order_date DESC) AS rn,
  SUM(amount)   OVER (PARTITION BY user_id) AS user_total
FROM orders;
-- rn = 1 即每个用户最近一单；ROW_NUMBER / RANK / DENSE_RANK 处理并列的方式不同
```

## 索引与执行计划

- **B+ 树索引**：默认结构；**最左前缀**决定联合索引能否命中；**覆盖索引**避免回表。
- 用 `EXPLAIN` 看是否走索引、扫描行数、是否出现 `Using filesort` / 全表扫描。
- 索引不是越多越好：拖慢写入、占用空间。

## 事务与隔离级别

ACID 中隔离性分四级：读未提交 / 读已提交 / 可重复读 / 串行化，分别防脏读、不可重复读、幻读。MySQL InnoDB 默认可重复读，靠 MVCC + Next-Key Lock 抑制幻读。

## 面试追问链

窗口函数 vs GROUP BY（是否折叠行）→ 一对多 JOIN 行数膨胀怎么防 → 索引失效的常见场景（函数包裹列、隐式转换、前导通配 LIKE）→ 隔离级别与对应并发问题。

## 推荐学习资源

- [SQL Tutorial — W3Schools](https://www.w3schools.com/sql/)
- 《SQL 必知必会》

## 关联技能点

→ `pandas`、`spark`、`data-system`、`feature-store`""",
)

DOCS["sklearn"] = doc(
    "sklearn", "scikit-learn", "基础", "工具使用",
    "Pipeline 与列变换、交叉验证与网格搜索、特征工程、常用 estimator 选型",
    "传统机器学习默认工具库：统一的 fit/transform/predict 接口、Pipeline 避免数据泄漏、交叉验证与网格搜索调参。",
    """## 技能概述

scikit-learn 是传统机器学习的默认工具库，JD 常与 NumPy/Pandas 一起点名（"熟悉 NumPy、Pandas、Scikit-learn"）。它的价值在于**统一接口**与**把预处理和模型串成 Pipeline**，从而避免数据泄漏。

## Pipeline 与数据泄漏

```mermaid
flowchart LR
  A[原始数据] --> B[缺失值填充<br/>SimpleImputer]
  B --> C[类别编码 / 标准化<br/>ColumnTransformer]
  C --> D[estimator<br/>模型拟合]
  D --> E[预测]
  CV[交叉验证划分] -.按折拟合变换.-> B
```

关键：变换器必须**只在训练折上 fit**。若先对全量数据标准化再划分，测试折的信息会泄漏进训练，指标虚高。Pipeline 自动保证这一点。

## 标准用法

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

pipe = Pipeline([
    ("prep", ColumnTransformer([
        ("num", StandardScaler(), ["age", "income"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"]),
    ])),
    ("clf", LogisticRegression(max_iter=1000)),
])

grid = GridSearchCV(pipe, {"clf__C": [0.1, 1, 10]},
                    cv=StratifiedKFold(5), scoring="roc_auc")
grid.fit(X_train, y_train)
```

## 常用 estimator 选型

| 任务 | 首选 | 备注 |
| --- | --- | --- |
| 线性分类/回归 | LogisticRegression / Ridge | 可解释、快、做 baseline |
| 非线性树模型 | RandomForest / GradientBoosting | 不需缩放，特征重要性直观 |
|  clustering | KMeans / DBSCAN | 前者球形簇，后者任意形状 |
| 降维 | PCA / TruncatedSVD | 稀疏数据用后者 |

## 面试追问链

为什么用 Pipeline（防泄漏）→ `fit` 与 `transform` 区别 → 交叉验证为何用 StratifiedKFold（类别不平衡）→ 网格搜索与随机搜索取舍。

## 推荐学习资源

- [scikit-learn 官方文档](https://scikit-learn.org/stable/)

## 关联技能点

→ `numpy`、`pandas`、`ml-linear`、`feat-eng`、`metrics`""",
)

DOCS["spark"] = doc(
    "spark", "Spark / Hadoop 大数据处理", "基础", "工具使用",
    "Spark SQL/DataFrame、宽窄依赖与 shuffle、Spark 调优、Hadoop/Hive 生态",
    "大数据处理框架（Spark/Hadoop/Hive）：内存计算、DAG 调度、宽窄依赖与 shuffle、数据倾斜与调优。",
    """## 技能概述

大数据处理框架（Spark/Hadoop/Hive）是数据岗与算法工程岗 JD 的常见标签。Spark 用**内存计算 + DAG 调度**把批处理做得比 MapReduce 快一个量级，是离线特征与海量数据预处理的主力。

## 从 DAG 到物理执行

```mermaid
flowchart TD
  A[DataFrame 变换<br/>惰性记录] --> B{依赖类型?}
  B -->|窄依赖| C[流水线执行<br/>map / filter]
  B -->|宽依赖| D[触发 shuffle<br/>join / groupBy]
  D --> E[按 key 重分区]
  E --> F[reduce / 聚合]
  C --> G[action 触发作业]
  F --> G
```

**减少 shuffle 是调优主线**：宽依赖要跨节点按 key 重分区，是网络与磁盘 IO 的主要开销来源。

## 核心概念

| 概念 | 含义 | 要点 |
| --- | --- | --- |
| RDD / DataFrame | 弹性分布式数据集 / 带 schema 的表 | DataFrame 有 Catalyst 优化，优先用 |
| 惰性求值 | transformation 只记录血缘，action 才执行 | count/collect/save 是 action |
| 宽窄依赖 | 是否按 key 重分区 | 宽依赖 = shuffle 边界 |
| 分区数 | 并行度基本单位 | 太少并发不足，太多调度开销大 |

## 常见调优

```python
from pyspark.sql import SparkSession
from pyspark.sql.functions import broadcast

spark = SparkSession.builder.config("spark.sql.shuffle.partitions", "400").getOrCreate()

# 小表广播，把 shuffle join 变成 broadcast join
result = big_df.join(broadcast(small_df), "user_id")
```

- **数据倾斜**：少数 key 数据量极大 → 加盐打散、两阶段聚合、或广播小表。
- **序列化**：用 Kryo 替代默认 Java 序列化，减少体积。
- **谓词下推 / 列剪枝**：只读取需要的列和分区（Parquet 尤其有效）。

## 面试追问链

宽窄依赖区别 → 什么操作触发 shuffle → 数据倾斜怎么定位与解决 → broadcast join 适用条件 → Spark SQL 相比 RDD 为什么更快（Catalyst + Tungsten）。

## 推荐学习资源

- [Spark 官方文档](https://spark.apache.org/docs/latest/)

## 关联技能点

→ `sql`、`data-system`、`feature-store`、`dist-train`""",
)

DOCS["causal-infer"] = doc(
    "causal-infer", "因果推断", "进阶", "机器学习",
    "潜在结果框架、DID/合成控制/PSM/IV、uplift modeling、混淆与选择偏差",
    "因果推断：潜在结果框架与识别假设，DID/合成控制/PSM/IV/uplift modeling，回答「干预带来什么变化」而非相关。",
    """## 技能概述

因果推断回答"**干预会带来什么变化**"，而不只是预测相关。数据科学岗 JD 明确要求 causal inference（DiD、synthetic control、PSM、IV、uplift modeling），用于无法做 A/B 实验时的效果评估。

## 潜在结果框架

对个体 $i$，定义接受干预与不接受干预的潜在结果 $Y_i(1)$、$Y_i(0)$，个体因果效应为：

$$\\tau_i = Y_i(1) - Y_i(0)$$

根本难题是**反事实不可观测**：同一个体不能既接受又不接受干预。平均因果效应（ATE）需用可观测数据识别：

$$\\mathrm{ATE} = \\mathbb{E}[Y(1) - Y(0)]$$

## 混淆与因果图

```mermaid
flowchart LR
  C[混淆变量<br/>如 城市] --> T[干预 T<br/>如 投放广告]
  C --> Y[结果 Y<br/>如 销量]
  T --> Y
  T -.待估计.-> Y
```

若混淆变量同时影响干预和结果，直接比较 $T=1$ 与 $T=0$ 的均值会得到**有偏估计**，必须控制或设计识别策略。

## 常用识别方法

| 方法 | 核心思想 | 关键假设 |
| --- | --- | --- |
| DID 双重差分 | 比较处理组/对照组前后变化的差 | 平行趋势 |
| 合成控制 | 用多个对照加权"合成"一个反事实 | 预处理期拟合好 |
| PSM 倾向得分匹配 | 按接受干预的概率配对 | 可忽略性、重叠性 |
| IV 工具变量 | 借只通过 T 影响 Y 的变量 | 相关性 + 外生性 |
| 断点回归 | 阈值附近个体近似随机 | 阈值处连续 |

DID 的估计量可写为：

$$\\hat{\\tau}_{DID} = (\\bar Y_{T,post} - \\bar Y_{T,pre}) - (\\bar Y_{C,post} - \\bar Y_{C,pre})$$

其中 $T$ 为处理组、$C$ 为对照组，$pre/post$ 为干预前/后；先分别取两组的前后变化，再求两次变化之差。

## 增益建模（uplift modeling）

不估计平均效应，而估计**每个个体的处理增益**，用于精准营销——只对"投放才会买"的人投放，避免打扰"本来就会买"和"投了也不买"的人。

## 面试追问链

相关不等于因果（混淆/对撞）→ DID 的平行趋势怎么验证（事件研究图）→ PSM 匹配后还要做平衡性检验 → IV 的排除限制为何难满足 → uplift 与响应模型的区别。

## 推荐学习资源

- [Causal Inference for The Brave and True](https://matheusfacure.github.io/python-causality-handbook/)

## 关联技能点

→ `eval-ml`、`ab-test`、`stats-infer`、`time-series`""",
    math=True,
)

DOCS["langchain"] = doc(
    "langchain", "LangChain", "进阶", "大模型工具链",
    "模型链 Chains、基于文档问答 RAG、Agent、记忆与工具调用、LCEL 组合",
    "LangChain：把模型、提示、记忆、工具、检索编排成可组合链（LCEL），实现 RAG、Agent 等 LLM 应用的 glue code。",
    """## 技能概述

LangChain 是把大模型能力编排成应用的主流框架，JD 中增速极快（LinkedIn 2024 +379%）。它把模型、提示、记忆、工具、检索统一成**可组合的链（Chain）**，是 LLM 应用开发的 glue code。

## 核心组件与数据流

```mermaid
flowchart TD
  Q[用户问题] --> R[Retriever 检索]
  D[(向量库)] --> R
  R --> P[Prompt 模板<br/>问题+上下文]
  P --> M[LLM]
  M --> O[Output Parser]
  O --> A[回答]
  M <--> T[Tool 工具调用]
  M <--> MEM[Memory 记忆]
```

## LCEL 组合链

LCEL（LangChain Expression Language）用 `|` 把组件串成链，天然支持流式与并行：

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_template("用一句话解释 {topic}")
chain = prompt | ChatOpenAI() | StrOutputParser()

chain.invoke({"topic": "梯度下降"})
```

## 四大应用范式

| 范式 | 组成 | 要点 |
| --- | --- | --- |
| 模型链 Chain | prompt → model → parser | LCEL 组合，可流式 |
| 文档问答 RAG | 加载→切分→向量化→检索→生成 | 最经典流水线 |
| Agent | LLM + Tools + 循环 | ReAct：思考→行动→观察 |
| 记忆 Memory | 对话历史存取与摘要 | 短期/长期分离 |

## Agent 循环

```mermaid
flowchart LR
  A[思考 Thought] --> B[行动 Action<br/>调用工具]
  B --> C[观察 Observation]
  C --> A
  A --> D[最终答案]
```

## 面试追问链

LCEL 相比旧 Chain 的优势（组合性/流式）→ RAG 切分策略与检索召回 → Agent 如何避免死循环（最大步数/停机条件）→ Memory 摘要 vs 全量历史 → 工具调用的格式约束。

## 推荐学习资源

- [LangChain 官方文档](https://python.langchain.com/docs/)
- 本地课程：LLMs-Interview《LangChain for LLM Application Development》

## 关联技能点

→ `rag`、`langgraph`、`agent-framework`、`tool-calling`、`prompt-eng`""",
)

DOCS["feature-store"] = doc(
    "feature-store", "特征存储与数据版本", "进阶", "AI 工程化",
    "Feature Store（Feast）、数据版本（DVC/Delta）、实验追踪（MLflow/W&B）、训练服务一致性",
    "特征存储与数据版本基建：Feast 在线/离线特征一致性、DVC/Delta 数据版本、MLflow/W&B 实验追踪。",
    """## 技能概述

ML Engineer JD 常要求 feature stores、data versioning、experiment tracking（MLflow/W&B/Feast）。这套基建解决两个核心问题：**训练-服务特征一致性**与**实验可复现**。

## 训练-服务一致性架构

```mermaid
flowchart TD
  subgraph 离线
    A[批处理计算] --> B[(离线 Feature Store)]
    B --> C[训练数据集<br/>point-in-time join]
  end
  subgraph 在线
    D[实时事件] --> E[(在线 Feature Store)]
    E --> F[在线推理取特征]
  end
  B -.同一特征定义同步.-> E
  C --> G[模型训练]
  G --> F
```

同一个特征在训练和推理时必须用**同一份定义**，否则出现 training-serving skew（训练 Serving 偏差），线上效果远不如离线。

## 三大组件

| 组件 | 代表工具 | 解决什么 |
| --- | --- | --- |
| Feature Store | Feast、Tecton | 在线/离线特征统一供给、point-in-time 正确性 |
| 数据版本 | DVC、Delta Lake | 数据集快照与回滚，训练可追溯到确切数据 |
| 实验追踪 | MLflow、W&B | 记录参数/指标/产物，实验可对比复现 |

## Point-in-Time 正确性

训练样本要用"**当时可见**"的特征值，不能用未来信息。Feast 通过 entity + timestamp 做 point-in-time join：

```python
from feast import FeatureStore
store = FeatureStore(repo_path=".")

# 按 (用户, 时间点) 取当时的特征，杜绝时间泄漏
features = store.get_historical_features(
    entity_df=entity_df,  # 含 user_id 与 event_timestamp
    features=["user_stats:click_count_7d"],
).to_df()
```

## 面试追问链

什么是 training-serving skew → point-in-time join 为何必要（时间泄漏）→ 在线/离线存储为何分离（延迟 vs 吞吐）→ 数据版本与代码版本如何对齐 → 实验追踪记录哪些字段。

## 推荐学习资源

- [Feast 官方文档](https://docs.feast.dev/)

## 关联技能点

→ `mlops`、`data-loop`、`data-quality`、`eval-ml`""",
)

DOCS["time-series"] = doc(
    "time-series", "时间序列分析", "进阶", "机器学习",
    "趋势/季节/平稳性、ARIMA/Prophet、时序交叉验证、Marketing Mix Modeling",
    "时间序列分析：趋势季节分解、平稳性与 ARIMA/Prophet、按时间交叉验证、营销组合建模 MMM。",
    """## 技能概述

时间序列是数据科学岗的高频题型，JD 常写 time-series models 与 Marketing Mix Modeling（MMM）。它与普通回归的关键差别是**数据按时间依赖、不能随机打乱**。

## 时序分解

```mermaid
flowchart LR
  A[原始序列 Y_t] --> B[趋势 Trend]
  A --> C[季节 Seasonality]
  A --> D[周期 Cycle]
  A --> E[残差 Noise]
  B --> F[建模与预测]
  C --> F
  D --> F
```

## 平稳性与 ARIMA

ARIMA(p, d, q) 把序列建模为自身过去值（AR）、差分阶数（I）、过去误差（MA）的组合：

$$(1 - \\sum_{i=1}^{p}\\phi_i L^i)(1-L)^d Y_t = (1 + \\sum_{j=1}^{q}\\theta_j L^j)\\,\\varepsilon_t$$

其中 $L$ 是滞后算子，$d$ 是差分阶数。建模前用 ADF 检验判断是否平稳，不平稳就差分到平稳。

## 方法对照

| 方法 | 适用 | 要点 |
| --- | --- | --- |
| 移动平均 / 指数平滑 | 无明显季节 | 简单基线 |
| Holt-Winters | 有趋势+季节 | 三参数平滑 |
| ARIMA / SARIMA | 平稳 / 含季节 | 需定阶、看 ACF/PACF |
| Prophet | 业务时序、节假日 | 自动分解、鲁棒缺失值 |

## 时序交叉验证（关键陷阱）

**禁止随机打乱**——那会让模型"看到未来"。必须按时间做滚动或扩展窗口：

```python
from sklearn.model_selection import TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(X):
    model.fit(X[train_idx], y[train_idx])
    score = model.score(X[test_idx], y[test_idx])
```

## Marketing Mix Modeling

用回归把销量分解为各渠道贡献，处理广告的**滞后效应**（adstock）与**饱和效应**（递减回报），用于预算分配——这是无法做渠道级 A/B 时的主流方案。

## 面试追问链

时间序列为何不能随机划分 → 如何检验平稳性 → ARIMA 定阶看什么 → 季节性与周期的区别 → MMM 如何处理广告滞后与饱和。

## 推荐学习资源

- [Forecasting: Principles and Practice](https://otexts.com/fpp3/)

## 关联技能点

→ `stats-infer`、`pandas`、`eval-ml`、`causal-infer`""",
    math=True,
)

DOCS["responsible-ai"] = doc(
    "responsible-ai", "负责任 AI 与治理", "高阶", "质量与安全",
    "公平性与偏见、可解释性、隐私与合规、AI 治理框架、模型卡与审计",
    "负责任 AI：公平性指标与偏见缓解、可解释性（SHAP/LIME）、隐私保护、治理框架与模型卡审计。",
    """## 技能概述

负责任 AI（Responsible AI）是 LinkedIn 增速第一的技能（+517%），Lightcast 把 "AI Strategy, Governance and Ethics" 列为独立子类。它关注模型**公平、可解释、隐私与合规**，是模型从 demo 走向生产不可缺的一环。

## 治理框架

```mermaid
flowchart TD
  A[数据层<br/>偏见审查/脱敏] --> B[模型层<br/>公平约束/可解释]
  B --> C[评估层<br/>分组指标/红队测试]
  C --> D[部署层<br/>护栏/监控/人工兜底]
  D --> E[治理层<br/>模型卡/审计/合规]
  E -.反馈.-> A
```

## 公平性指标

设 $\\hat{Y}$ 为模型预测，$S$ 为受保护属性（如性别）。**统计均等**（demographic parity）要求预测与属性独立：

$$P(\\hat{Y}=1 \\mid S=a) = P(\\hat{Y}=1 \\mid S=b)$$

**机会均等**（equalized odds）进一步要求在真实正例 $Y=1$ 中各组的真正例率相等：

$$P(\\hat{Y}=1 \\mid Y=1, S=a) = P(\\hat{Y}=1 \\mid Y=1, S=b)$$

| 指标 | 定义 | 取舍 |
| --- | --- | --- |
| 统计均等 | 各组正例率相同 | 可能牺牲准确率 |
| 机会均等 | 各组 TPR/FPR 相同 | 允许基线率不同 |
| 预测均等 | 各组精确率相同 | 校准场景常用 |

这些指标常互相冲突（Chouldechova / Kleinberg 不可能三角），需按业务选主指标。

## 可解释性与隐私

- **事后解释**：SHAP（基于 Shapley 值，有一致性保证）、LIME（局部线性近似）。
- **隐私**：差分隐私（加噪，$(\\varepsilon,\\delta)$-DP）、联邦学习、数据脱敏；防成员推断攻击。
- **治理产物**：模型卡（Model Card）、数据表（Datasheet）、审计日志、风险分级与人工兜底。

## 面试追问链

统计均等与机会均等的区别与冲突 → SHAP 相比 LIME 的优势 → 差分隐私的隐私预算 ε 怎么理解 → 公平约束如何落地到训练（重加权/正则/后处理）→ 模型卡记录什么。

## 推荐学习资源

- [Google PAIR — Responsible AI](https://pair.withgoogle.com/)

## 关联技能点

→ `safety-align`、`eval-ml`、`ai-eval`、`model-fairness`""",
    math=True,
)

DOCS["peft-adapter"] = doc(
    "peft-adapter", "Adapter / Prefix / Prompt 微调", "进阶", "后训练与对齐",
    "Adapter、Prefix/Prompt Tuning、P-Tuning v2、(IA)³ 等非低秩 PEFT 谱系及其与 LoRA 的取舍",
    "非低秩 PEFT 谱系：Adapter、Prefix/Prompt Tuning、P-Tuning v2、(IA)³，与 LoRA 低秩路线的机制差异与取舍。",
    """## 技能概述

这是一类**不靠低秩重参数化**的参数高效微调（PEFT）方法：在层间插入小模块（Adapter）或在输入侧拼可训练的软提示（Prefix/Prompt Tuning），只训练新增参数。它与 LoRA 的低秩路线并列，是 PEFT 的另一大谱系。

> 本地课程《09 · PEFT 与 LoRA》内部把 PEFT 分为 1.1 总览 / 1.2 Adapter / 1.3 Prompt 系 / 1.4 LoRA 系四个平级部分——本技能对应 1.2–1.3，`lora` 对应 1.4。

## PEFT 方法谱系

```mermaid
flowchart TD
  A[PEFT 参数高效微调] --> B[增加额外参数]
  A --> C[选取部分参数]
  A --> D[重参数化]
  B --> B1[Adapter 系列<br/>AdapterFusion/Drop/MAM]
  B --> B2[Prompt 系列<br/>Prefix/Prompt/P-Tuning v2]
  B --> B3[(IA)³]
  C --> C1[BitFit 只训 bias]
  D --> D1[LoRA/QLoRA/AdaLoRA/DoRA<br/>见 lora 技能]
```

## 核心机制

**Adapter** 在每个 Transformer 层的 FFN 后插入一个 down-up 小瓶颈，先降维到 $r$ 再升回原维度，只训练瓶颈参数：

$$h \\leftarrow h + W_{up}\\,\\mathrm{GeLU}(W_{down}\\,h)$$

**Prefix Tuning** 在每层注意力的 Key/Value 前拼接可训练的前缀向量；**Prompt Tuning** 只在输入层拼软提示；**P-Tuning v2** 在每层都加，兼顾深层任务；**(IA)³** 只学习对注意力与 FFN 激活的缩放向量，参数极少。

## 方法对比

| 方法 | 训练参数 | 推理延迟 | 特点 |
| --- | --- | --- | --- |
| Adapter | 中（瓶颈层） | 略增（额外路径） | 模块化强，可组合多任务 |
| Prefix Tuning | 少 | 略增（占序列长度） | 不改底座结构 |
| Prompt Tuning | 极少 | 几乎无 | 对底座规模敏感，大模型上更稳 |
| (IA)³ | 极少 | 几乎无 | 只缩放激活 |
| LoRA（见 `lora`） | 少 | 零（可合并） | 低秩重参数化，热切换方便 |

## 与 LoRA 的取舍

LoRA 能把增量合并回底座、推理零延迟；Adapter/Prefix 系在推理时要保留额外结构或占用上下文长度，通常更慢，但在某些生成与多任务场景表达力更强。JD 会分别点名 LoRA / QLoRA / Adapter，需能说清各自机制与适用。

```python
from peft import PromptTuningConfig, get_peft_model, TaskType
config = PromptTuningConfig(
    task_type=TaskType.CAUSAL_LM,
    num_virtual_tokens=20,   # 软提示长度
    prompt_tuning_init="TEXT",
    prompt_tuning_init_text="请用中文回答：",
)
model = get_peft_model(model, config)
```

## 面试追问链

PEFT 四大类怎么分 → Adapter 为什么推理变慢 → Prefix/Prompt/P-Tuning v2 的区别（加在哪一层）→ AdapterFusion 如何组合多任务适配器 → 什么场景选 LoRA 而非 Adapter。

## 推荐学习资源

- [LoRA 原论文（含 PEFT 谱系对比）](https://arxiv.org/abs/2106.09685)
- [Hugging Face PEFT 文档](https://huggingface.co/docs/peft/)

## 关联技能点

→ `lora`、`sft`、`dpo`、`quant`、`peft`""",
    math=True,
)


if __name__ == "__main__":
    for sid, text in DOCS.items():
        p = CONTENT / f"{sid}.md"
        p.write_text(text, encoding="utf-8")
        fm = "mermaid" if "```mermaid" in text else "-"
        formula = "有" if "$$" in text else "-"
        code = "有" if "```python" in text or "```sql" in text else "-"
        print(f"[ok] {sid:<16} mermaid={fm:<7} 公式={formula:<2} 代码={code:<2} {len(text)}字符")
