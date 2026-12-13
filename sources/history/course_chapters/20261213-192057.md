# 课程章节 ↔ 技能点映射（唯一数据源）

> 把课程知识库（动手学系列 6 门 + 具身智能基础 1 门，共 7 门）的**真实章节顺序**
> 与本站原子技能点建立映射，让"按教材"视图忠实呈现课程系统化的学习顺序
> （章号 + 章名 + 对应技能点）。
> 由 `scripts/gen_course_chapters.py` 解析本表 → 生成 `site/data/course_chapters.toml`。
>
> **数据来源**：动手学系列的章节号/章名来自课程目录名与 d2l index.md（只读扫描）；
> 「具身智能基础」的 24 主题（Part I 理论与算法 1–12 / Part II 工程与系统 13–19 /
> Part III 具身智能体 20–24）来自其课程地图与 README 权威编号（原始仓库
> zengxiong111/Foundation_of_Embodied_AI，完整离线素材归档于 materials/techs/）。
> 技能点按各主题中文正文实际内容映射。本表只登记映射关系，不含任何本地路径、
> 文件名或原文——公开站不会出现本地痕迹。
> **章名**用规范中文标题；**技能点**填已存在的技能 id（分号分隔，须在 skills.md 中存在）。
> 一章可对应多个技能，一个技能可被多章复用（如 `pgm-em` ← 概率图 + EM 两章）。

## 映射表

| 课程 | 章 | 章名 | 技能点 |
| --- | --- | --- | --- |
| 动手学机器学习 | 3 | k 近邻算法 | `knn` |
| 动手学机器学习 | 4 | 线性回归 | `ml-linear`; `loss-func` |
| 动手学机器学习 | 6 | 逻辑斯谛回归 | `ml-linear` |
| 动手学机器学习 | 7 | 双线性模型 | `rec-system` |
| 动手学机器学习 | 8 | 神经网络与多层感知机 | `dl-tensor`; `activation`; `init`; `dl-train` |
| 动手学机器学习 | 9 | 卷积神经网络 | `dl-cnn` |
| 动手学机器学习 | 10 | 循环神经网络 | `dl-rnn` |
| 动手学机器学习 | 11 | 支持向量机 | `ml-svm` |
| 动手学机器学习 | 12 | 决策树 | `ml-tree` |
| 动手学机器学习 | 13 | 集成学习与梯度提升决策树 | `ml-tree` |
| 动手学机器学习 | 14 | k 均值聚类 | `ml-cluster` |
| 动手学机器学习 | 15 | 主成分分析 | `ml-cluster` |
| 动手学机器学习 | 16 | 概率图模型 | `pgm-em` |
| 动手学机器学习 | 17 | EM 算法 | `pgm-em` |
| 动手学机器学习 | 18 | 自动编码器 | `gan-vae` |
| 动手学自然语言处理 | 2 | 文本规范化 | `tokenization` |
| 动手学自然语言处理 | 3 | 文本表示 | `embedding` |
| 动手学自然语言处理 | 4 | 文本分类 | `nlp-cls` |
| 动手学自然语言处理 | 5 | 文本聚类 | `ml-cluster` |
| 动手学自然语言处理 | 6 | 语言模型 | `lm-objective` |
| 动手学自然语言处理 | 7 | 序列到序列模型 | `dl-rnn`; `mt` |
| 动手学自然语言处理 | 8 | 预训练语言模型 | `transformer`; `hf-stack` |
| 动手学自然语言处理 | 9 | 序列标注 | `ner` |
| 动手学自然语言处理 | 10 | 成分句法分析 | `syn-parse` |
| 动手学自然语言处理 | 11 | 依存句法分析 | `syn-parse` |
| 动手学自然语言处理 | 12 | 语义分析 | `coref` |
| 动手学自然语言处理 | 13 | 篇章分析 | `coref` |
| 动手学计算机视觉 | 2 | 卷积 | `dl-cnn` |
| 动手学计算机视觉 | 3 | 滤波 | `cv-feature` |
| 动手学计算机视觉 | 4 | 模版匹配 | `cv-feature` |
| 动手学计算机视觉 | 5 | 边缘检测 | `cv-feature` |
| 动手学计算机视觉 | 6 | 角点检测 | `cv-feature` |
| 动手学计算机视觉 | 7 | 特征检测 | `cv-feature` |
| 动手学计算机视觉 | 8 | 图像拼接 | `cv-seg` |
| 动手学计算机视觉 | 9 | 图像分割 | `cv-seg` |
| 动手学计算机视觉 | 10 | 图像分类 | `bovw`; `vit` |
| 动手学计算机视觉 | 11 | 语义分割 | `cv-seg` |
| 动手学计算机视觉 | 12 | 目标检测 | `cv-det` |
| 动手学计算机视觉 | 13 | 实例分割 | `cv-det` |
| 动手学计算机视觉 | 14 | 人体姿态估计 | `pose-6d` |
| 动手学计算机视觉 | 15 | 动作识别 | `video-underst` |
| 动手学计算机视觉 | 16 | 照相机标定 | `multisensor-calib` |
| 动手学计算机视觉 | 17 | 光流和运动场 | `depth-est`; `occ-flow` |
| 动手学计算机视觉 | 18 | 双目视觉 | `depth-est` |
| 动手学计算机视觉 | 19 | 三维重建 | `3d-gen` |
| 动手学强化学习 | 2 | 多臂老虎机问题 | `rl-mdp` |
| 动手学强化学习 | 3 | 马尔可夫决策过程 | `rl-mdp` |
| 动手学强化学习 | 4 | 动态规划算法 | `rl-mdp` |
| 动手学强化学习 | 5 | 时序差分算法 | `mc-td` |
| 动手学强化学习 | 6 | Dyna-Q 算法 | `mc-td` |
| 动手学强化学习 | 7 | DQN 算法 | `dqn` |
| 动手学强化学习 | 8 | DQN 改进算法 | `dqn` |
| 动手学强化学习 | 9 | 策略梯度算法 | `rl-pg` |
| 动手学强化学习 | 10 | Actor-Critic 算法 | `a2c` |
| 动手学强化学习 | 11 | TRPO 算法 | `rl-ppo` |
| 动手学强化学习 | 12 | PPO 算法 | `rl-ppo` |
| 动手学强化学习 | 13 | DDPG 算法 | `sac` |
| 动手学强化学习 | 14 | SAC 算法 | `sac` |
| 动手学强化学习 | 15 | 模仿学习 | `il` |
| 动手学强化学习 | 16 | 模型预测控制 | `mpc` |
| 动手学强化学习 | 17 | 基于模型的策略优化 | `model-rl` |
| 动手学强化学习 | 18 | 离线强化学习 | `offline-rl` |
| 动手学强化学习 | 19 | 目标导向的强化学习 | `sparse-reward` |
| 动手学强化学习 | 20 | 多智能体强化学习入门 | `marl` |
| 动手学强化学习 | 21 | 多智能体强化学习进阶 | `marl` |
| 动手学深度学习 | 1 | 预备知识 | `numpy`; `pandas`; `math-linear` |
| 动手学深度学习 | 2 | 线性神经网络 | `ml-linear`; `loss-func` |
| 动手学深度学习 | 3 | 多层感知机 | `dl-tensor`; `activation`; `init` |
| 动手学深度学习 | 4 | 深度学习计算 | `pt-autograd`; `pt-data`; `dl-train` |
| 动手学深度学习 | 5 | 卷积神经网络 | `dl-cnn` |
| 动手学深度学习 | 6 | 现代卷积神经网络 | `residual`; `vit` |
| 动手学深度学习 | 7 | 循环神经网络 | `dl-rnn` |
| 动手学深度学习 | 8 | 现代循环神经网络 | `dl-rnn`; `mt` |
| 动手学深度学习 | 9 | 注意力机制 | `tf-attention`; `transformer` |
| 动手学深度学习 | 10 | 优化算法 | `dl-opt` |
| 动手学深度学习 | 11 | 计算性能 | `dist-train`; `pt-amp` |
| 动手学深度学习 | 12 | 计算机视觉 | `cv-det`; `bovw` |
| 动手学深度学习 | 13 | 自然语言处理：预训练 | `embedding`; `lm-objective` |
| 动手学深度学习 | 14 | 自然语言处理：应用 | `sentiment`; `nlp-cls` |
| 动手学数据结构与算法 | 1 | 最大子序列和与算法分析 | `algo-complexity` |
| 动手学数据结构与算法 | 2 | 线性表 | `algo-array`; `algo-list` |
| 动手学数据结构与算法 | 3 | 栈与队列 | `algo-stack`; `algo-hash` |
| 动手学数据结构与算法 | 4 | 树与二叉树 | `algo-tree` |
| 动手学数据结构与算法 | 5 | 查找 | `algo-search`; `algo-adv` |
| 动手学数据结构与算法 | 6 | 高级查找树与散列 | `algo-tree`; `algo-hash` |
| 动手学数据结构与算法 | 7 | 排序 | `algo-sort` |
| 动手学数据结构与算法 | 8 | B 树与索引 | `algo-tree` |
| 动手学数据结构与算法 | 9 | 图 | `algo-graph` |
| 动手学数据结构与算法 | 10 | 图算法 | `algo-graph`; `algo-dp` |
| 动手学数据结构与算法 | 11 | 递归与回溯 | `algo-backtrack`; `algo-dp` |
| 具身智能基础（Foundation of Embodied AI） | 1 | 深度学习基础 | `dl-tensor`; `activation`; `pt-autograd`; `dl-train`; `vit`; `tf-attention`; `transformer`; `vla` |
| 具身智能基础（Foundation of Embodied AI） | 2 | 视觉基础模型 | `vit`; `cv-feature`; `cv-seg`; `depth-est`; `3d-gen`; `pose-6d` |
| 具身智能基础（Foundation of Embodied AI） | 3 | 机器人动力学 | `ro-dyn`; `kinematics`; `ro-kin`; `mujoco`; `isaac` |
| 具身智能基础（Foundation of Embodied AI） | 4 | 底层控制 | `ro-control`; `motion-control`; `robot-numopt`; `policy-iface` |
| 具身智能基础（Foundation of Embodied AI） | 5 | PPO / 行动者–评论家 | `rl-ppo`; `rl-pg`; `a2c`; `rl-mdp`; `sparse-reward` |
| 具身智能基础（Foundation of Embodied AI） | 6 | Q 学习 / SAC | `dqn`; `sac`; `mc-td`; `rlhf-robot`; `vla-rl` |
| 具身智能基础（Foundation of Embodied AI） | 7 | 基于模型的强化学习 | `model-rl`; `world-model`; `embodied-world-model`; `diffusion-rl` |
| 具身智能基础（Foundation of Embodied AI） | 8 | 模仿学习和 VLA | `il`; `vla`; `teleop`; `rt-loop`; `vla-frontier` |
| 具身智能基础（Foundation of Embodied AI） | 9 | 流匹配 | `flow-match`; `diffusion-rl` |
| 具身智能基础（Foundation of Embodied AI） | 10 | GR00T 与 SONIC | `humanoid-wholebody`; `vla`; `motion-control`; `humanoid` |
| 具身智能基础（Foundation of Embodied AI） | 11 | 世界动作模型 | `embodied-world-model`; `world-model`; `cross-embod`; `vla` |
| 具身智能基础（Foundation of Embodied AI） | 12 | VLA 和 WAM 的后训练 | `vla-rl`; `wfm-posttrain`; `rlhf-robot`; `sft`; `grpo` |
| 具身智能基础（Foundation of Embodied AI） | 13 | Git 基础 | `git` |
| 具身智能基础（Foundation of Embodied AI） | 14 | ROS 2 基础 | `ros2`; `ipc`; `moveit`; `robot-sdk` |
| 具身智能基础（Foundation of Embodied AI） | 15 | 相机标定 | `hand-eye-calib`; `multisensor-calib`; `sensors`; `coord` |
| 具身智能基础（Foundation of Embodied AI） | 16 | 仿真与强化学习 | `isaac`; `mujoco`; `genesis`; `sim2real`; `domain-rand`; `rl-lib` |
| 具身智能基础（Foundation of Embodied AI） | 17 | 运动控制强化学习 | `quadruped-rl`; `rl-robot`; `humanoid-wholebody`; `sim2real`; `motion-control` |
| 具身智能基础（Foundation of Embodied AI） | 18 | 高效训练与实时推理 | `vla-efficient`; `vllm`; `infer-kv`; `spec-decode`; `edge-infer`; `latency-tuning` |
| 具身智能基础（Foundation of Embodied AI） | 19 | 通信与实时系统 | `ethercat`; `ros2`; `rt-loop`; `ipc`; `rt-pipeline`; `fault-recovery` |
| 具身智能基础（Foundation of Embodied AI） | 20 | 通用 Agent：原理与实现 | `agent-framework`; `harness`; `func-call`; `cot`; `react`; `agent-skills` |
| 具身智能基础（Foundation of Embodied AI） | 21 | 通用 Agent：训练原理与系统 | `sft`; `lora`; `distill`; `grpo`; `agent-framework`; `multi-agent` |
| 具身智能基础（Foundation of Embodied AI） | 22 | 具身 Agent：统一机器人架构 | `robot-overview`; `agent-framework`; `planning`; `multi-agent`; `cross-embod` |
| 具身智能基础（Foundation of Embodied AI） | 23 | 具身 Agent：后训练 | `rlhf-robot`; `sft-data`; `vla-rl`; `grpo`; `data-loop` |
| 具身智能基础（Foundation of Embodied AI） | 24 | 推理与部署 | `spec-decode`; `infer-kv`; `edge-infer`; `sim2real`; `closed-loop-eval`; `bench-embodied` |

| 机器学习（西瓜书） | 1 | 绪论 | `metrics` |
| 机器学习（西瓜书） | 2 | 模型评估与选择 | `eval-ml` |
| 机器学习（西瓜书） | 3 | 线性模型 | `ml-linear` |
| 机器学习（西瓜书） | 4 | 决策树 | `ml-tree` |
| 机器学习（西瓜书） | 5 | 神经网络 | `dl-tensor` |
| 机器学习（西瓜书） | 6 | 支持向量机 | `ml-svm` |
| 机器学习（西瓜书） | 7 | 贝叶斯分类器 | `naive-bayes` |
| 机器学习（西瓜书） | 8 | 集成学习 | `ml-tree` |
| 机器学习（西瓜书） | 9 | 聚类 | `ml-cluster` |
| 机器学习（西瓜书） | 10 | 降维与度量学习 | `ml-cluster` |
| 机器学习（西瓜书） | 11 | 特征选择与稀疏学习 | `feat-eng` |
| 机器学习（西瓜书） | 12 | 计算学习理论 | `math-prob` |
| 机器学习（西瓜书） | 13 | 半监督学习 | `semi-sup` |
| 机器学习（西瓜书） | 14 | 概率图模型 | `pgm-em` |
| 机器学习（西瓜书） | 15 | 规则学习 | `ml-tree` |
| 机器学习（西瓜书） | 16 | 强化学习 | `rl-robot` |
| 吴恩达机器学习 | 1 | 第1周 单变量线性回归 | `wu-1-01`; `wu-1-02`; `wu-1-03`; `wu-1-04`; `wu-1-05`; `wu-1-06`; `wu-1-07`; `wu-1-08`; `wu-1-09`; `wu-1-10`; `wu-1-11`; `wu-1-12`; `wu-1-13`; `wu-1-14`; `wu-1-15`; `wu-1-16`; `wu-ex1` |
| 吴恩达机器学习 | 2 | 第2周 多变量线性回归与 Octave | `wu-2-01`; `wu-2-02`; `wu-2-03`; `wu-2-04`; `wu-2-05`; `wu-2-06`; `wu-2-07`; `wu-2-08`; `wu-2-09`; `wu-2-10`; `wu-2-11`; `wu-2-12`; `wu-2-13` |
| 吴恩达机器学习 | 3 | 第3周 逻辑回归与正则化 | `wu-3-01`; `wu-3-02`; `wu-3-03`; `wu-3-04`; `wu-3-05`; `wu-3-06`; `wu-3-07`; `wu-3-08`; `wu-3-09`; `wu-3-10`; `wu-3-11`; `wu-ex2` |
| 吴恩达机器学习 | 4 | 第4周 神经网络：表述 | `wu-4-01`; `wu-4-02`; `wu-4-03`; `wu-4-04`; `wu-4-05`; `wu-4-06`; `wu-4-07`; `wu-ex3` |
| 吴恩达机器学习 | 5 | 第5周 神经网络的学习 | `wu-5-01`; `wu-5-02`; `wu-5-03`; `wu-5-04`; `wu-5-05`; `wu-5-06`; `wu-5-07`; `wu-5-08`; `wu-ex4` |
| 吴恩达机器学习 | 6 | 第6周 应用机器学习的建议 | `wu-6-01`; `wu-6-02`; `wu-6-03`; `wu-6-04`; `wu-6-05`; `wu-6-06`; `wu-6-07`; `wu-6-08`; `wu-6-09`; `wu-6-10`; `wu-6-11`; `wu-6-12`; `wu-ex5` |
| 吴恩达机器学习 | 7 | 第7周 支持向量机 | `wu-7-01`; `wu-7-02`; `wu-7-03`; `wu-7-04`; `wu-7-05`; `wu-7-06`; `wu-ex6` |
| 吴恩达机器学习 | 8 | 第8周 聚类与降维 | `wu-8-01`; `wu-8-02`; `wu-8-03`; `wu-8-04`; `wu-8-05`; `wu-8-06`; `wu-8-07`; `wu-8-08`; `wu-8-09`; `wu-8-10`; `wu-8-11`; `wu-8-12`; `wu-ex7` |
| 吴恩达机器学习 | 9 | 第9周 异常检测与推荐系统 | `wu-9-01`; `wu-9-02`; `wu-9-03`; `wu-9-04`; `wu-9-05`; `wu-9-06`; `wu-9-07`; `wu-9-08`; `wu-9-09`; `wu-9-10`; `wu-9-11`; `wu-9-12`; `wu-9-13`; `wu-9-14`; `wu-ex8` |
| 吴恩达机器学习 | 10 | 第10周 大规模机器学习 | `wu-10-01`; `wu-10-02`; `wu-10-03`; `wu-10-04`; `wu-10-05`; `wu-10-06`; `wu-10-07`; `wu-10-08`; `wu-10-09`; `wu-10-10` |
| 吴恩达机器学习 | 11 | 第11周 CS229 线性代数复习 | `wu-11-01`; `wu-11-02`; `wu-11-03`; `wu-11-04`; `wu-11-05`; `wu-11-06`; `wu-11-07`; `wu-11-08`; `wu-11-09`; `wu-11-10`; `wu-11-11`; `wu-11-12`; `wu-11-13`; `wu-11-14`; `wu-11-15`; `wu-11-16`; `wu-11-17`; `wu-11-18`; `wu-11-19`; `wu-11-20`; `wu-11-21`; `wu-11-22`; `wu-11-23`; `wu-11-24`; `wu-11-25` |
| 吴恩达机器学习 | 12 | 第12周 CS229 概率论复习 | `wu-12-01`; `wu-12-02`; `wu-12-03`; `wu-12-04`; `wu-12-05`; `wu-12-06`; `wu-12-07`; `wu-12-08`; `wu-12-09`; `wu-12-10`; `wu-12-11`; `wu-12-12`; `wu-12-13`; `wu-12-14`; `wu-12-15`; `wu-12-16`; `wu-12-17`; `wu-12-18`; `wu-12-19`; `wu-12-20`; `wu-12-21` |
| 吴恩达机器学习 | 13 | 第13周 机器学习数学基础 | `wu-13-01`; `wu-13-02`; `wu-13-03`; `wu-13-04`; `wu-13-05`; `wu-13-06`; `wu-13-07`; `wu-13-08`; `wu-13-09`; `wu-13-10`; `wu-13-11`; `wu-13-12`; `wu-13-13`; `wu-13-14`; `wu-13-15`; `wu-13-16`; `wu-13-17`; `wu-13-18`; `wu-13-19`; `wu-13-20`; `wu-13-21`; `wu-13-22`; `wu-13-23`; `wu-13-24`; `wu-13-25`; `wu-13-26`; `wu-13-27`; `wu-13-28` |
