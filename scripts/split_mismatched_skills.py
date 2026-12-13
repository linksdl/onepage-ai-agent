#!/usr/bin/env python3
"""全库技能点拆分修正：按「课程独立章节 + 招聘 JD 单独点名」把硬塞进同一技能的
不同主题拆成独立技能点，每个新技能配齐知识点正文（概述/流程图/公式/对比表）。

修正清单（均经招聘 JD 对照）：
- rl-mdp ← 多臂老虎机 / 动态规划        → bandit、dp-rl
- sac    ← DDPG                         → ddpg
- cv-seg ← 语义分割 / 实例分割          → semantic-seg、instance-seg
- dl-tensor（张量运算技能）← 5 块神经网络课程正文 → nn-basic
同步更新 skills.md / course_chapters.md / resources.md。幂等。
"""
import os
import re
import sys

SKILLS = "sources/content/skills"
META = "sources/skills.md"
COURSE = "sources/course_chapters.md"
RESOURCES = "sources/resources.md"
TODAY = "2026-12-13"
M = "course-full-migration"

SPLITS = [
    dict(id="bandit", name="多臂老虎机与探索利用", level="入门", sub="强化学习",
         note="K 臂老虎机、探索与利用权衡、ε-贪心、UCB、Thompson 采样、遗憾界",
         desc="多臂老虎机：单步决策下的探索与利用权衡，ε-贪心、UCB 置信上界与 Thompson 采样三大策略，以及遗憾（Regret）分析。",
         src="动手学强化学习 2026-12-13",
         moves=[("rl-mdp", f"{M}:hrl:lesson2"), ("rl-mdp", f"{M}:hrl-code:lesson2")],
         body="""## 技能概述

多臂老虎机（Multi-armed Bandit）是强化学习的单步特例：有 $K$ 台老虎机，每拉一次某台臂会按未知分布吐出奖励，目标是在 $T$ 次内让累计奖励最大。没有状态转移，核心矛盾只剩一个——**探索**（试试没拉过的臂）与**利用**（拉目前看起来最好的臂）如何权衡。它是推荐系统、在线广告、A/B 测试与超参搜索的直接模型。

```mermaid
flowchart LR
  A[K 台臂, 奖励分布未知] --> B{选臂策略}
  B -->|ε-贪心| C[以 ε 随机探索<br/>否则选当前最优]
  B -->|UCB| D[均值 + 置信上界<br/>乐观面对不确定性]
  B -->|Thompson| E[按后验采样<br/>选采样值最大的臂]
  C --> F[拉臂 → 观测奖励 → 更新估计]
  D --> F
  E --> F
  F --> B
```

## 关键公式

- **动作价值**：$Q_t(a)=\\frac{1}{N_t(a)}\\sum_{i=1}^{t} r_i\\cdot \\mathbb{1}[a_i=a]$，即臂 $a$ 的样本均值。
- **ε-贪心**：以概率 $\\epsilon$ 随机选臂，否则选 $a=\\arg\\max_a Q_t(a)$；$\\epsilon$ 可随时间衰减。
- **UCB1**：$a_t=\\arg\\max_a\\left[Q_t(a)+c\\sqrt{\\frac{\\ln t}{N_t(a)}}\\right]$，第二项随拉取次数减少，自动由探索转向利用。
- **遗憾**：$\\mathcal{R}_T=T\\cdot\\mu^*-\\mathbb{E}\\left[\\sum_{t=1}^{T}\\mu(a_t)\\right]$，$\\mu^*$ 为最优臂期望；UCB 的遗憾为 $O(\\ln T)$，ε-贪心为 $O(T)$ 次线性。

## 策略对比

| 策略 | 机制 | 遗憾阶 | 特点 |
|---|---|---|---|
| ε-贪心 | 随机探索 | 线性 | 简单，探索不随置信度调整 |
| UCB | 置信上界 | $O(\\ln T)$ | 无需随机性，参数 $c$ 难调 |
| Thompson 采样 | 后验采样 | $O(\\ln T)$ | 实践表现好，需共轭先验 |
| Softmax (Boltzmann) | 按价值 Gibbs 采样 | 线性 | 以温度调节探索 |

## 关联技能点

→ `rl-mdp`、`dp-rl`、`mc-td`、`rl-pg`"""),
    dict(id="dp-rl", name="动态规划求解 MDP", level="入门", sub="强化学习",
         note="贝尔曼期望/最优方程、策略评估、策略迭代、值迭代、收缩映射收敛、截断值迭代",
         desc="动态规划求解 MDP：贝尔曼期望方程与最优方程做策略评估，策略迭代与值迭代求最优策略，基于压缩映射的收敛性。",
         src="动手学强化学习 2026-12-13",
         moves=[("rl-mdp", f"{M}:hrl:lesson4"), ("rl-mdp", f"{M}:hrl-code:lesson4")],
         body="""## 技能概述

动态规划（Dynamic Programming）在**已知环境模型**（转移概率 $P$ 与奖励 $R$）的前提下精确求解有限 MDP 的最优策略。两个要素是**策略评估**（算出给定策略的价值函数）与**策略改进**（对价值贪心得到更好的策略）；交替执行即**策略迭代**，把评估压到一步并直接对最优贝尔曼算子迭代即**值迭代**。它给无方法（蒙特卡洛、TD）提供了理论参照。

```mermaid
flowchart TD
  A[已知模型的 MDP] --> B{求解算法}
  B -->|策略迭代| C[策略评估: 迭代贝尔曼期望方程到收敛]
  C --> D[策略改进: 对 V 贪心]
  D --> E{策略是否变化}
  E -->|是| C
  E -->|否| F[最优策略]
  B -->|值迭代| G[直接迭代贝尔曼最优方程]
  G --> H{‖V_k+1 − V_k‖ < ε}
  H -->|否| G
  H -->|是| F
```

## 关键公式

- **贝尔曼期望方程**：$v_\\pi(s)=\\sum_a \\pi(a|s)\\sum_{s'}P(s'|s,a)\\left[R(s,a,s')+\\gamma v_\\pi(s')\\right]$。
- **贝尔曼最优方程**：$v_*(s)=\\max_a\\sum_{s'}P(s'|s,a)\\left[R(s,a,s')+\\gamma v_*(s')\\right]$。
- **值迭代**：$V_{k+1}(s)=\\max_a\\sum_{s'}P(s'|s,a)\\left[R+\\gamma V_k(s')\\right]$，贝尔曼最优算子 $\\mathcal{T}^*$ 是模 $\\gamma$ 的压缩映射，故必收敛且误差 $\\|V_k-v_*\\|\\le \\gamma^k\\|V_0-v_*\\|$。
- **截断值迭代误差界**：若 $\\|V_k-V_{k+1}\\|<\\epsilon$ 则 $\\|V_k-v_*\\|\\le \\frac{\\epsilon\\gamma}{1-\\gamma}$。

## 算法对比

| 算法 | 每轮做什么 | 收敛 | 适用 |
|---|---|---|---|
| 策略评估 | 迭代期望方程 | 线性收敛 | 评估给定策略 |
| 策略迭代 | 完整评估 + 贪心改进 | 有限步收敛 | 状态较少 |
| 值迭代 | 单步最优算子 | 渐近收敛 | 最常用 |
| 广义策略迭代 | 评估与改进任意交错 | 收敛 | 统一视角 |

## 关联技能点

→ `rl-mdp`、`mc-td`、`dqn`、`bandit`"""),
    dict(id="ddpg", name="DDPG", level="进阶", sub="强化学习",
         note="确定性策略梯度、Actor-Critic 连续控制、经验回放、目标网络软更新、OU/高斯噪声探索",
         desc="DDPG：确定性策略梯度定理与 Actor-Critic 连续控制，复用 DQN 的经验回放与目标网络并做软更新，用动作噪声实现探索。",
         src="动手学强化学习 2026-12-13",
         moves=[("sac", f"{M}:hrl:lesson13"), ("sac", f"{M}:hrl-code:lesson13")],
         body="""## 技能概述

DDPG（Deep Deterministic Policy Gradient）把 DQN 的稳定化手段搬到**连续动作空间**：策略是确定性函数 $\\mu(s)$，另训一个 Critic $Q(s,a)$ 给出梯度方向。由于确定性策略自身不做探索，训练时在动作上加噪声（OU 噪声或高斯噪声）。它常与 TD3、SAC 并列为连续控制的三大基线。

```mermaid
flowchart LR
  A[状态 s] --> B[Actor μ s + 动作噪声]
  B --> C[环境交互得到 s,a,r,s']
  C --> D[经验回放池<br/>随机采样]
  D --> E[Critic: 最小化 TD 误差]
  D --> F[Actor: 沿 ∇Q 方向更新策略]
  E --> G[目标网络软更新<br/>τ«1]
  F --> G
  G --> B
```

## 关键公式

- **Critic 损失**：$L(\\theta^Q)=\\mathbb{E}\\left[\\left(Q(s,a|\\theta^Q)-\\left(r+\\gamma Q'(s',\\mu'(s'|\\theta^{\\mu'})|\\theta^{Q'})\\right)\\right)^2\\right]$。
- **确定性策略梯度**：$\\nabla_{\\theta^\\mu}J=\\mathbb{E}_{s}\\left[\\nabla_a Q(s,a|\\theta^Q)\\big|_{a=\\mu(s)}\\nabla_{\\theta^\\mu}\\mu(s|\\theta^\\mu)\\right]$，对动作求导而非对分布求期望。
- **软更新**：$\\theta'\\leftarrow\\tau\\theta+(1-\\tau)\\theta'$，$\\tau\\approx10^{-3}$。

## 连续控制算法对比

| 算法 | 策略 | 探索 | 已知问题 |
|---|---|---|---|
| DDPG | 确定性 | 动作噪声 | Q 值高估、对超参敏感 |
| TD3 | 确定性 | 动作噪声 | 双 Critic、延迟更新、目标平滑缓解高估 |
| SAC | 随机（最大熵） | 策略熵 | 样本效率高、更稳定 |

## 关联技能点

→ `sac`、`a2c`、`dqn`、`rl-pg`"""),
    dict(id="semantic-seg", name="语义分割", level="进阶", sub="计算机视觉",
         note="逐像素分类、FCN、编码器-解码器 U-Net、空洞卷积与 ASPP、DeepLab 系列、Dice 损失、mIoU",
         desc="语义分割：对每个像素做分类，FCN 全卷积化、U-Net 编码器-解码器跳跃连接、DeepLab 空洞卷积与 ASPP，含交叉熵/Dice 损失与 mIoU 评价。",
         src="动手学计算机视觉 2026-12-13",
         moves=[("cv-seg", f"{M}:hcv:lesson11")],
         body="""## 技能概述

语义分割（Semantic Segmentation）给图像的**每个像素**分配一个类别标签，不区分同类个体。骨干网络先下采样提取语义、再上采样恢复分辨率，难点在于兼顾感受野与细节：FCN 用转置卷积上采样，U-Net 用跳跃连接补回细节，DeepLab 用空洞卷积扩大感受野并用 ASPP 融合多尺度。它是自动驾驶可行驶区域、医学影像、遥感解译的核心任务。

```mermaid
flowchart LR
  A[输入图像] --> B[骨干编码器<br/>逐级下采样]
  B --> C[多尺度语义增强<br/>ASPP / 金字塔池化]
  C --> D[解码器上采样<br/>转置卷积 / 双线性]
  D --> E[跳跃连接融合浅层细节<br/>U-Net]
  E --> F[逐像素 softmax<br/>H×W×C 类别图]
  F --> G[argmax → 分割掩码]
```

## 关键公式

- **逐像素分类损失**：$\\mathcal{L}_{CE}=-\\frac{1}{HW}\\sum_{i=1}^{HW}\\sum_{c=1}^{C}y_{i,c}\\log p_{i,c}$。
- **Dice 损失**：$\\mathcal{L}_{Dice}=1-\\frac{2\\sum_i p_i g_i+\\epsilon}{\\sum_i p_i+\\sum_i g_i+\\epsilon}$，缓解前景像素稀少的不平衡。
- **空洞卷积感受野**：$RF=(k-1)\\cdot r+1$ 起步，$l$ 层后 $RF_{l}=RF_{l-1}+((k-1)\\cdot r)\\cdot\\prod_{i<l}s_i$，在不增参数、不降分辨率的前提下扩大感受野。
- **mIoU**：$\\mathrm{IoU}_c=\\frac{TP_c}{TP_c+FP_c+FN_c}$，$\\mathrm{mIoU}=\\frac{1}{C}\\sum_c\\mathrm{IoU}_c$。

## 主流结构对比

| 结构 | 关键设计 | 特点 |
|---|---|---|
| FCN | 全卷积 + 转置卷积上采样 | 开创性，细节较粗 |
| U-Net | 对称编码器-解码器 + 跳跃连接 | 小数据医学影像友好 |
| DeepLabv3+ | 空洞卷积 + ASPP + 解码器 | 多尺度强 |
| PSPNet | 金字塔池化 | 全局上下文 |
| SegFormer | Transformer 编码器 + 轻量 MLP 解码 | 精度与效率兼顾 |

## 关联技能点

→ `cv-seg`、`instance-seg`、`dl-cnn`、`cv-det`"""),
    dict(id="instance-seg", name="实例分割", level="进阶", sub="计算机视觉",
         note="检测+分割联合任务、Mask R-CNN 两阶段、RoI Align、Mask 分支、YOLACT/SOLO 单阶段、Mask AP",
         desc="实例分割：同时检测物体并分割每个实例的像素掩码，Mask R-CNN 在 Faster R-CNN 上加 mask 分支与 RoI Align，单阶段有 YOLACT/SOLO，评价用 Mask AP。",
         src="动手学计算机视觉 2026-12-13",
         moves=[("cv-seg", f"{M}:hcv:lesson13")],
         body="""## 技能概述

实例分割（Instance Segmentation）要求不仅分出每个像素属于什么类别，还要**区分同类的不同个体**，相当于“目标检测 + 逐实例的语义分割”。Mask R-CNN 是代表性两阶段方案：在 Faster R-CNN 的每个候选框上加一个并行预测掩码的分支，并用 RoI Align 取代量化取整以保留空间精度。对速度敏感时可用 YOLACT、SOLO 等单阶段方法。

```mermaid
flowchart TD
  A[输入图像] --> B[骨干 + FPN 多尺度特征]
  B --> C[RPN 生成候选框 RoI]
  C --> D[RoI Align 双线性插值<br/>无量化提取特征]
  D --> E[分类头] 
  D --> F[框回归头]
  D --> G[掩码头: 每类一个 K×K 二值掩码]
  E --> H[实例掩码 + 类别 + 框]
  F --> H
  G --> H
```

## 关键公式

- **Mask RRCNN 多任务损失**：$\\mathcal{L}=\\mathcal{L}_{cls}+\\mathcal{L}_{box}+\\mathcal{L}_{mask}$，其中 $\\mathcal{L}_{mask}=-\\frac{1}{K^2}\\sum_{ij}\\left[y_{ij}\\log\\hat y_{ij}+(1-y_{ij})\\log(1-\\hat y_{ij})\\right]$，只对真值类别对应的掩码通道计算。
- **RoI Align**：把大小 $wh$ 的 RoI 均分为 $K\\times K$ 个格子，每格取 4 个采样点，每个点由相邻 4 个特征值双线性插值得到，避免 RoI Pooling 的两次取整误差。
- **Mask AP**：以 $\\mathrm{IoU}_{mask}=\\frac{|M_p\\cap M_g|}{|M_p\\cup M_g|}$ 阈值分档，按 PR 曲线下面积求得。

## 方法对比

| 方法 | 阶段 | 思路 | 特点 |
|---|---|---|---|
| Mask R-CNN | 两阶段 | 框内预测掩码 | 精度高，基线 |
| YOLACT / YOLACT++ | 单阶段 | 原型掩码 + 线性组合 | 实时 |
| SOLO / SOLOv2 | 单阶段 | 按位置直接出实例掩码 | 无需 NMS 的变体 |
| SAM | 提示式 | 大规模预训练可提示分割 | 零样本泛化 |

## 关联技能点

→ `cv-seg`、`semantic-seg`、`cv-det`、`human-pose`"""),
    dict(id="nn-basic", name="神经网络基础", level="基础", sub="深度学习",
         note="感知机与多层感知机、前向传播、反向传播链式法则、损失函数、梯度下降、参数初始化、深浅层网络训练要点",
         desc="神经网络基础：从感知机到多层感知机（MLP），前向传播、反向传播的链式求导、交叉熵损失与梯度下降，以及 Xavier/He 初始化和深层网络的训练要点。",
         src="西瓜书 / 吴恩达机器学习 / 吴恩达深度学习 2026-12-13",
         moves=[("dl-tensor", f"{M}:ml-books"), ("dl-tensor", f"{M}:hands-on-ml"),
                ("dl-tensor", f"{M}:wu-dl:lesson1"), ("dl-tensor", f"{M}:wu-dl:lesson3"),
                ("dl-tensor", f"{M}:wu-dl:lesson4")],
         body="""## 技能概述

神经网络把多个简单的**神经元**（加权求和 + 非线性激活）按层堆叠，就能逼近任意连续函数。单个神经元只能画一条直线，多层感知机（MLP）靠隐藏层和非线性激活才能表达异或这类非线性边界。训练只做两件事：**前向传播**算出预测与损失，**反向传播**用链式法则逐层算出梯度，再沿负梯度更新参数。这是所有深度模型（CNN、RNN、Transformer）的共同底座。

```mermaid
flowchart LR
  A[输入 x] --> B[线性变换 z = Wx + b]
  B --> C[非线性激活 a = σ z]
  C --> D{还有下一层}
  D -->|是| B
  D -->|否| E[输出 + 损失函数 L]
  E --> F[反向传播: 链式法则逐层求梯度]
  F --> G[梯度下降更新参数]
  G --> B
```

## 关键公式

- **神经元与逐层传播**：$z^{[l]}=W^{[l]}a^{[l-1]}+b^{[l]}$，$a^{[l]}=\\sigma\\left(z^{[l]}\\right)$，其中 $a^{[0]}=x$。
- **反向传播（第 $l$ 层）**：$\\delta^{[l]}=\\left(W^{[l+1]\\top}\\delta^{[l+1]}\\right)\\odot\\sigma'\\left(z^{[l]}\\right)$，$\\frac{\\partial\\mathcal{L}}{\\partial W^{[l]}}=\\delta^{[l]}a^{[l-1]\\top}$。
- **二分类交叉熵**：$\\mathcal{L}=-\\frac{1}{m}\\sum_{i=1}^{m}\\left[y_i\\log\\hat y_i+(1-y_i)\\log(1-\\hat y_i)\\right]$。
- **初始化**：Xavier $W_{ij}\\sim\\mathcal{N}\\left(0,\\frac{1}{n_{in}}\\right)$ 配 Tanh；He $W_{ij}\\sim\\mathcal{N}\\left(0,\\frac{2}{n_{in}}\\right)$ 配 ReLU。全零初始化会让同层神经元对称、学不到不同特征。

## 要点对照

| 主题 | 浅层网络（单隐层） | 深层网络（多隐层） |
|---|---|---|
| 表达能力 | 低维非线性边界 | 层级化特征、指数级表达效率 |
| 常见问题 | 欠拟合 | 梯度消失/爆炸、过拟合 |
| 应对 | 增加神经元 | 合理初始化、正则化、归一化、残差 |

## 关联技能点

→ `dl-tensor`、`activation`、`dl-train`、`dl-cnn`、`dl-rnn`"""),
]

SKILL_TMPL = ("+++\ndescription = \"{desc}\"\nversion = 1\n"
              "updated = \"{TODAY}\"\nmath = true\n+++\n\n"
              "# {name}\n\n"
              "> **等级**：{level} ｜ **子领域**：{sub} ｜ **技能 ID**：`{id}`\n\n"
              "{body}\n")

# 课程映射修正：(课程名, 章号, 新标签列表)
COURSE_FIX = [
    ("动手学强化学习", 2, ["bandit"]),
    ("动手学强化学习", 4, ["dp-rl"]),
    ("动手学强化学习", 13, ["ddpg"]),
    ("动手学计算机视觉", 11, ["semantic-seg"]),
    ("动手学计算机视觉", 13, ["instance-seg", "cv-det"]),
    ("机器学习（西瓜书）", 5, ["nn-basic"]),
    ("吴恩达机器学习", 4, ["nn-basic"]),
    ("吴恩达深度学习", 1, ["nn-basic"]),
    ("吴恩达深度学习", 3, ["nn-basic", "activation"]),
    ("吴恩达深度学习", 4, ["nn-basic"]),
    ("动手学机器学习", 8, ["nn-basic", "activation", "init", "dl-train"]),
    ("动手学深度学习", 3, ["nn-basic", "activation", "init"]),
]


def extract_block(text, tag):
    pat = re.compile(rf"\n*<!-- {re.escape(tag)}:start -->.*?<!-- {re.escape(tag)}:end -->\n*", re.S)
    m = pat.search(text)
    return m.group(0) if m else None


def bump_fm(text):
    parts = text.split("+++", 2)
    if len(parts) < 3:
        return text
    fm, body = parts[1], parts[2]
    m = re.search(r"(?m)^version[ \t]*=[ \t]*(\d+)[ \t]*$", fm)
    if m:
        fm = fm[:m.start()] + f"version = {int(m.group(1)) + 1}" + fm[m.end():]
    fm = re.sub(r'(?m)^updated[ \t]*=[ \t]*"\d{4}-\d{2}-\d{2}"[ \t]*$',
                f'updated = "{TODAY}"', fm, count=1)
    return "+++" + fm + "+++" + body


def main():
    preview = "--preview" in sys.argv
    print(f"{'[预览] ' if preview else ''}全库拆分修正 - {len(SPLITS)} 个新技能")
    src_text = {}
    ok = True
    for s in SPLITS:
        total = 0
        for sid, tag in s["moves"]:
            if sid not in src_text:
                src_text[sid] = open(f"{SKILLS}/{sid}.md", encoding="utf-8").read()
            b = extract_block(src_text[sid], tag)
            if not b:
                print(f"  [缺失] `{s['id']}` 找不到 {sid} 中的 {tag}")
                ok = False
            else:
                total += len(b)
        print(f"  `{s['id']:<14}` {s['name']:<12} 迁入 {len(s['moves'])} 块 / {total:>6} 字")
    if preview or not ok:
        print("\n未改动文件" if not ok else "\n预览完成，未改动任何文件")
        return

    # 1. 新建技能文档
    created = 0
    for s in SPLITS:
        path = f"{SKILLS}/{s['id']}.md"
        if os.path.exists(path):
            print(f"  [跳过] 已存在 {s['id']}")
            continue
        doc = SKILL_TMPL.format(desc=s["desc"], TODAY=TODAY, name=s["name"],
                                level=s["level"], sub=s["sub"], id=s["id"], body=s["body"])
        chunks = [extract_block(src_text[src], tag).strip() for src, tag in s["moves"]]
        doc = doc.rstrip() + "\n\n" + "\n\n".join(chunks) + "\n"
        open(path, "w", encoding="utf-8").write(doc)
        created += 1

    # 2. 从源技能移除已迁走的块
    removed = 0
    for sid, text in src_text.items():
        new = text
        for s in SPLITS:
            for src, tag in s["moves"]:
                if src == sid:
                    b = extract_block(new, tag)
                    if b:
                        new = new.replace(b, "\n\n")
                        removed += 1
        new = re.sub(r"\n{3,}", "\n\n", new)
        if new != text:
            open(f"{SKILLS}/{sid}.md", "w", encoding="utf-8").write(bump_fm(new))

    # 3. skills.md：按等级插入对应段末并更新计数
    meta = open(META, encoding="utf-8").read()
    lines = meta.splitlines()
    added = 0
    for level in ["入门", "基础", "进阶", "高阶", "资深"]:
        todo = [s for s in SPLITS if s["level"] == level
                and not re.search(r"^\| `" + s["id"] + r"` \|", meta, re.M)]
        if not todo:
            continue
        idx = None
        for i, ln in enumerate(lines):
            if ln.startswith(f"## {level}"):
                cur = i + 1
                while cur < len(lines) and not lines[cur].startswith("## "):
                    cur += 1
                idx = cur - 1
                break
        if idx is None:
            print(f"  [警告] 未找到「{level}」段")
            continue
        rows = [f"| `{s['id']}` | {s['name']} | {s['note']} | 待攻克 | — | — | "
                f"{s['sub']} | {s['src']} |" for s in reversed(todo)]
        lines[idx + 1:idx + 1] = rows
        added += len(todo)
        m = re.search(rf"(?m)^## {level}（(\d+)）\s*$", meta)
        if m:
            meta = meta[:m.start()] + f"## {level}（{int(m.group(1)) + len(todo)}）" + meta[m.end():]
    if added:
        meta = "\n".join(lines) + "\n"
        m = re.search(r"当前共 \*\*(\d+)\*\* 个技能点", meta)
        if m:
            meta = meta[:m.start()] + f"当前共 **{int(m.group(1)) + added}** 个技能点" + meta[m.end():]
        m = re.search(r"待攻克 (\d+)）", meta)
        if m:
            meta = meta[:m.start()] + f"待攻克 {int(m.group(1)) + added}）" + meta[m.end():]
        open(META, "w", encoding="utf-8").write(meta)

    # 4. 课程映射修正
    course = open(COURSE, encoding="utf-8").read()
    fix = {(c, ch): ids for c, ch, ids in COURSE_FIX}
    out = []
    fixed = 0
    for line in course.splitlines():
        m = re.match(r"^\| ([^|]+) \| (\d+) \| ([^|]+) \| .*? \|$", line)
        if m and (m.group(1).strip(), int(m.group(2))) in fix:
            ids = "; ".join(f"`{i}`" for i in fix[(m.group(1).strip(), int(m.group(2)))])
            out.append(f"| {m.group(1)} | {m.group(2)} | {m.group(3)} | {ids} |")
            fixed += 1
        else:
            out.append(line)
    open(COURSE, "w", encoding="utf-8").write("\n".join(out) + "\n")

    # 5. 资源导航：修复写坏的 hcv 行，并补全新技能
    res = open(RESOURCES, encoding="utf-8").read()
    res = res.replace("sfm-recon |;image-filter;",
                      "sfm-recon;image-filter;")
    add = {"hrl": ["bandit", "dp-rl", "ddpg"],
           "hcv": ["semantic-seg", "instance-seg"]}
    out = []
    for line in res.splitlines():
        m = re.match(r"^\| (hrl|hcv) \|((?:[^|]*\|){4})\s*([^|]*?)\s*\|\s*$", line)
        if m and m.group(1) in add:
            ids = [x for x in m.group(3).split(";") if x]
            for i in add[m.group(1)]:
                if i not in ids:
                    ids.append(i)
            line = f"| {m.group(1)} |{m.group(2)} " + ";".join(ids) + " |"
        out.append(line)
    open(RESOURCES, "w", encoding="utf-8").write("\n".join(out) + "\n")

    print(f"\n完成：新建技能 {created}，迁出原块 {removed}，台账新增 {added} 行，"
          f"课程映射修正 {fixed} 章")


if __name__ == "__main__":
    main()
