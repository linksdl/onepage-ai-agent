# 文献学习记录（研究方向 × 系列源头 × 综述/精读留痕）—— 唯一数据源，VSCode 直接编辑

> **本表是研究板块的唯一数据源**：读完一篇综述/论文精读就在「学习记录」表
> 追加一行，然后运行 `python3 scripts/sync.py && hugo`。
> 生成物：`site/data/research.toml`（勿手改）。渲染：/research 研究页 +
> 首页「研究 · 论文 · 博客」teaser 统计。
>
> - 研究领域九方向（2026-11-25 用户定）：人工智能 / 大小模型 / 具身大脑 /
>   具身导航 / 具身Agent / 物理AI / AI Agent / 数据基石 / 工程实践
> - 「系列清单」= 各方向跟踪的综述/精读**原始出处**（tingdeliu 系列，
>   一手链接；没有就填 —，不编造），页面渲染为方向内外链胶囊。
>   **用户铁律（2026-11-25）：任何被引用的外部资源都要登记到
>   sources/resources.md**——系列已作为「专栏」类资源入册（关联技能点
>   维护在 resources.md），sync 交叉校验两表链接一致，防漂移
> - 类型徽章（综述/精读/指南）由标题关键词自动识别，无需填写
> - 「分钟」留 — 表示未计时；条目在方向内按日期倒序自动排列
> - 版本追溯：每次 `sync.py` 后改动会自动快照到 `sources/history/research/`

## 学习记录

| 日期 | 方向 | 标题 | 分钟 |
| --- | --- | --- | --- |
| 2026-11-14 | 人工智能 | 强化学习综述 | 78 |
| 2026-10-28 | 人工智能 | 深度学习综述 | 88 |
| 2026-10-26 | 人工智能 | 机器学习综述 | 64 |
| 2026-11-19 | 大小模型 | 大语言模型训练综述 | 201 |
| 2026-11-14 | 大小模型 | VLM 综述 | 156 |
| 2026-11-20 | 具身大脑 | VLA 论文精读 | 173 |
| 2026-10-24 | 具身大脑 | VLA 综述 | 49 |
| 2026-11-21 | 具身导航 | VLN 论文精读：指令跟随篇 | 450 |
| 2026-11-14 | 具身导航 | VLN 论文精读：Agentic 导航 | 223 |
| 2026-11-14 | 具身导航 | VLN 论文精读：目标导航 | 212 |
| 2026-11-12 | 具身导航 | VLN 论文精读：户外导航 | 66 |
| 2026-11-20 | 具身导航 | 传统导航综述 | 107 |
| 2026-11-11 | 具身导航 | VLN 综述 | 111 |
| 2026-11-07 | 具身Agent | Embodied Agent 论文精读 | 245 |
| 2026-10-24 | 具身Agent | Embodied Agent 综述 | 34 |
| 2026-11-18 | 物理AI | 世界模型综述 | 162 |
| 2026-11-14 | 物理AI | 空间智能综述 | 54 |
| 2026-11-14 | 物理AI | 空间智能论文精读 | 173 |
| 2026-11-07 | AI Agent | AI Agent 综述 | 204 |
| 2026-10-24 | 工程实践 | ROS 2 核心架构指南 | 36 |
| 2026-10-24 | 工程实践 | Python 工程实践指南 | — |

## 系列清单

（系列 = 各方向跟踪的综述/精读原始出处；链接一律一手页面，没有就填 —；
系列已同步登记到 sources/resources.md「专栏」类，sync 交叉校验链接一致）

| 方向 | 系列 | 链接 |
| --- | --- | --- |
| 人工智能 | 机器学习综述 | https://tingdeliu.github.io/Machine-Learning-Survey/ |
| 人工智能 | 深度学习综述 | https://tingdeliu.github.io/Deep-Learning-Survey/ |
| 人工智能 | 强化学习综述 | https://tingdeliu.github.io/Reinforcement-Learning-Survey/ |
| 大小模型 | LLM综述 | https://tingdeliu.github.io/LLM-Training-Survey/ |
| 大小模型 | VLM综述 | https://tingdeliu.github.io/VLM-Survey/ |
| 具身大脑 | VLA综述 | https://tingdeliu.github.io/VLA-Survey/ |
| 具身大脑 | VLA论文精读 | https://tingdeliu.github.io/VLA-Papers/ |
| 具身导航 | VLN综述 | https://tingdeliu.github.io/VLN-Survey/ |
| 具身导航 | VLN论文精读：指令跟随篇 | https://tingdeliu.github.io/VLN-Papers/ |
| 具身导航 | VLN论文精读：目标导航 | https://tingdeliu.github.io/VLN-Papers-Extended/ |
| 具身导航 | VLN论文精读：户外导航 | https://tingdeliu.github.io/VLN-Papers-Outdoor/ |
| 具身导航 | VLN论文精读：Agent导航 | https://tingdeliu.github.io/Agentic-Navigation-Papers/ |
| 具身导航 | 传统导航综述 | https://tingdeliu.github.io/Robot-Navigation-Survey/ |
| 具身Agent | Embodied Agent综述 | https://tingdeliu.github.io/Embodied-Agent-Harness-Survey/ |
| 具身Agent | Embodied Agent论文精读 | https://tingdeliu.github.io/Embodied-Agent-Papers/ |
| 物理AI | 空间智能综述 | https://tingdeliu.github.io/Spatial-Intelligence-Survey/ |
| 物理AI | 空间智能论文精读 | https://tingdeliu.github.io/Spatial-Intelligence-Papers/ |
| 物理AI | 世界模型 | https://tingdeliu.github.io/World-Models-Survey/ |
| AI Agent | AI Agent综述 | https://tingdeliu.github.io/AI-Agent-Survey/ |
| AI Agent | Harness Engineering | https://tingdeliu.github.io/Harness-Engineering/ |
| 数据基石 | 自动驾驶数据集 | — |
| 数据基石 | 具身智能数据集 | — |
| 工程实践 | 具身Benchmark | — |
| 工程实践 | 自动驾驶Benchmark | — |
| 工程实践 | ROS/ROS2核心架构指南 | https://tingdeliu.github.io/ROS2-Survey/ |
| 工程实践 | Python工程实践指南 | https://tingdeliu.github.io/Python-Engineering-Survey/ |

## 方向说明

| 方向 | 说明 |
| --- | --- |
| 人工智能 | 机器学习 / 深度学习 / 强化学习 三大基础综述 |
| 大小模型 | LLM / VLM 综述 |
| 具身大脑 | VLA 综述与论文精读（具身智能的大脑 / 策略层） |
| 具身导航 | VLN 综述 + 四路精读（指令跟随 / 目标导航 / 户外 / Agent导航）+ 传统导航综述 |
| 具身Agent | Embodied Agent 综述与论文精读 |
| 物理AI | 空间智能综述/精读与世界模型综述 |
| AI Agent | AI Agent 综述与 Harness Engineering |
| 数据基石 | 自动驾驶 / 具身智能数据集（待补充） |
| 工程实践 | 具身与自驾 Benchmark、ROS 2 架构指南、Python 工程实践指南 |
