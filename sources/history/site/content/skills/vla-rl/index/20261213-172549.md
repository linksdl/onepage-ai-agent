+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLA 在线 RL 后训练"
skill_id = "vla-rl"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:25"
version = 4
description = "VLA 在线 RL 后训练：成功信号组内优势、Flow-Noise/SDE、专家干预与数字孪生抗过拟合。"
math = true
+++

# VLA 在线 RL 后训练

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`vla-rl`

## 技能概述

VLA 模仿学习受限于示范覆盖，遇到新物体、姿态和扰动容易失败。在线强化学习用任务成功信号继续优化策略，但真实机器人采样昂贵且安全约束强。SimpleVLA-RL 用 0/1 成功信号做组内相对优势，πRL 通过 Flow-Noise/Flow-SDE 处理流匹配动作生成，HIL-SERL 引入专家干预，数字孪生和生成式场景用于扩大覆盖并抑制过拟合。

主线：**示范预训练 → 在线采样 → 成功/干预信号 → 组内优势或流匹配 RL → 真机安全验证**。

```mermaid
flowchart TD
    A[VLA 模仿预训练] --> B[真机/仿真在线采样]
    B --> C{结果}
    C -->|成功| D[0/1 reward = 1]
    C -->|失败| E[reward = 0 或专家干预]
    D --> F[组内相对优势估计]
    E --> F
    F --> G[策略梯度/GRPO 更新]
    H[Flow-Noise / Flow-SDE] --> G
    I[数字孪生/生成式场景] --> B
    G --> J[真机评测与安全过滤]
```

## 核心机制

### 1. 0/1 成功信号与组内优势

对同一任务采样一组轨迹 $\{y_1,\dots,y_G\}$，成功率奖励 $r_i\in\{0,1\}$：
$$
\hat A_i=\frac{r_i-\mathrm{mean}(r)}{\mathrm{std}(r)+\epsilon}
$$

这与 GRPO/RLVR 思路相似：无需价值网络，用组内相对成功衡量哪条动作更好。局限是组内全成功或全失败时没有有效梯度。

### 2. Flow-Noise / Flow-SDE

流匹配 VLA 动作头不是简单高斯策略，动作通过 ODE/SDE 生成。在线 RL 可通过：
- Flow-Noise：在流过程中注入结构化噪声，增加探索。
- Flow-SDE：把确定性流扩展为随机微分过程，使似然与策略梯度可计算。

关键是在保持动作平滑的同时获得足够探索。

### 3. 专家干预与 HIL-SERL

人类可在失败前接管：
- 干预片段成为高价值正样本。
- 干预前后状态标记危险边界。
- 策略学习"何时停止/求助"而不只是模仿动作。

HIL-SERL 类方案强调 human-in-the-loop 与离线/在线样本结合，提高样本效率。

### 4. 数字孪生与生成式场景

真实采样昂贵，需补充：
- 真机场景重建的数字孪生。
- 生成式场景扩展物体、光照和初始状态。
- 随机化 dynamics 避免仿真过拟合。
- 只在仿真中验证的动作仍需真机小步确认。

## 代码骨架

```python
def vla_rl_group_update(policy, tasks, group_size=6):
    for task in tasks:
        rollouts = [policy.rollout(task) for _ in range(group_size)]
        rewards = [float(r.success) for r in rollouts]
        advantages = group_normalize(rewards)
        loss = policy.grpo_action_loss(rollouts, advantages)
        policy.update(loss)
```

工程要点：
- 真机 RL 必须有安全层与人工急停。
- 成功判定器要可靠，错误 verifier 会直接教坏策略。
- 记录每组成功率，过滤全 0/全 1 无梯度组。
- 仿真增益必须通过真机 heldout 任务验证。

## 对比表

| 方法 | 信号 | 优点 | 风险 |
|---|---|---|---|
| 成功信号 GRPO | 0/1 完成 | 简单客观 | 稀疏、无梯度组 |
| Flow-Noise/SDE | 流模型探索 | 适配连续动作 | 数学与实现复杂 |
| 专家干预 | 人类接管 | 高效纠错 | 人力成本 |
| 数字孪生 RL | 仿真扩展 | 可大规模 | 迁移偏差 |

## 面试追问链

- **Q：VLA 在线 RL 为什么难？** → 采样昂贵、奖励稀疏、安全约束强、动作分布复杂。
- **Q：0/1 组内优势的来源？** → 类似 GRPO，用同任务多条轨迹的相对成功替代 critic。
- **Q：全成功或全失败怎么办？** → 过滤该组、调整任务难度或增加探索噪声。
- **Q：Flow-SDE 为什么适合流匹配动作头？** → 它在保持流生成结构的同时引入可控随机性，便于探索与似然计算。
- **Q：专家干预如何避免只学人类动作？** → 用干预点标记风险状态，并结合自主成功轨迹更新。
- **Q：数字孪生会不会导致过拟合？** → 会，需要动力学随机化和真机 heldout 验证。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程精讲整合：VLA 和 WAM 的后训练（整合自《具身智能基础》主题 12，与上文基础讲解互补）

> 本节把公开课程《具身智能基础》主题 12「VLA 和 WAM 的后训练」的讲义实质内容消化整理后整合进来，与上文的知识体系互补（保留原文全部内容）。完整推导与案例见文末课程链接。

### VLA和WAM的后训练
- **Post-training for VLA and WAM**
- **VLA 与 World Action Model（WAM）的训练目标、算法接口和部署边界 · 2026 年 10 月**

### 1. 后训练究竟训练什么？
- **预训练（pretraining）**赋予模型跨任务的视觉、语言和动作先验；**后训练（post-training）**是在已有模型 $\theta_0$ 上，针对目标任务、机器人、数据分布或反馈信号进行进一步适配。SFT 和 RL 是按**优化信号**划分；VLA 和 WAM 是按**策略结构**划分，两个维度正交。
- 统一记号：$o_t$ 为当前观测，$g_t$ 为语言指令或任务目标，$A_t=(a_t,\ldots,a_{t+H-1})$ 为长度 $H$ 的候选动作块。实际执行的控制步数记为 $K$；通常 **$K\neq H$**。后训练需要分别回答：**监督目标是什么、可更新哪些权重、RL 奖励从哪里来、哪些数据能够重用、怎样保持预训练能力与安全性**。

### 2.1 监督微调：最大化示教或成功轨迹的可解释性
- 如果动作头是 Flow Matching 或 Diffusion，通常不直接最小化上式，而使用**速度场匹配**或**去噪损失**。例如在 $x_\tau=(1-\tau)x_0+\tau x_1$ 上，条件 Flow Matching 可以写成
- 其中 $c=(o,g)$，$x_1$ 表示真实动作块或未来视频样本。这个公式给出了一个常用的线性插值训练目标；并非所有 Flow 模型都采用完全相同的路径。SFT 既可用于预训练后的任务专门化，也可在 RL 过程中利用**新产生的高质量轨迹**进行在线微调。

### 2.2 强化学习：用奖励决定“哪个动作更好”
- SFT 拟合“数据中的动作或未来”；RL 提升“环境中得到的长期回报”。RL 可以超出示教分布，但依赖探索、奖励、价值估计和实际交互。实践中往往要在 RL 目标中加入模仿约束、参考策略约束或定期 SFT，以防遗忘和不稳定。
- **关键区别**：Online/Offline 说明是否在训练期间新增环境数据；On-policy/Off-policy 说明学习器是否复用旧策略数据。因此 **Online 不等于 On-policy**。RL 中嵌入 Online Video SFT 也不意味着“世界模型正在做策略梯度优化”。

### 3.1 模型和可训练层
- VLA 的典型路径为 $\text{image} + \text{language} + \text{robot state}\rightarrow \text{visual-language features}\rightarrow \text{action chunk}$。采用离散动作 token 时，SFT 通常是 token 交叉熵；采用连续的 Diffusion / Flow Action Expert 时，SFT 通常是去噪或 Flow Matching。两种输出形式不能混用同一个 log-prob 实现。

### 3.2 怎样组织 SFT 数据
- 示教样本除了 $(o_t,g_t,A_t)$，还应包含机器人构型、动作表达（关节/末端）、归一化统计、采集频率、相机标定与时间戳。多任务 SFT 要合理平衡机器人、任务和成功/恢复轨迹；对真正需要闭环恢复的任务，**只看理想成功演示往往不够**。
- SFT 的常见训练路径是：**原始多模态数据 → 坐标与时间对齐 → 动作块监督 → 选定可训练层 → 独立闭环评估**。要将它与后续的 RL 相接，必须使 observation、action、reward、done、版本号等语义一致。SFT 的损失降低并不能替代真实成功率或接触安全的评估。

### 4. VLA 的 RL 后训练：保留原课程的六类路线
- VLA 的关键困难是：Diffusion / Flow 的**动作块概率密度及其 KL 未必易于精确计算**，所以直接套用 Gaussian PPO / SAC 可能不成立。对预训练生成器，最清晰的组织方式是按**更新哪一部分**分类。

### 4.1 直接更新生成器 / Action Expert
- **DPPO：逐步去噪的策略梯度。** [DPPO](https://arxiv.org/abs/2409.00588) 将 Diffusion Policy 的去噪链转化为可优化的策略过程。PPO 的裁剪目标提供直观背景：
- 上式**不是 DPPO 的完整损失**；真实成本来自 On-policy Rollout、去噪采样与梯度计算，且更新过大时可能损害原技能。
- **OGPO：借助 Off-policy Replay 优化生成过程。** [OGPO](https://arxiv.org/abs/2605.03065) 复用历史与新交互数据训练 Critic，再将价值信号传给生成器：**Replay → Critic / Advantage → Generator**。即便目标含有 PPO 风格项，也不能据此把 OGPO 归为 On-policy PPO；需要控制行为策略漂移、价值偏差与反向传播开销。
- **Q-VGM：价值引导的 Flow Matching。** [Q-VGM](https://arxiv.org/abs/2606.08015) 用 Q 梯度构造局部速度场更新目标，作用于 Flow Action Expert，而不是通过完整 Flow 采样轨迹传播策略梯度。其价值学习结合离线 IQL 和在线 TD。**Q-VGM 更新生成器**，不能被归到冻结策略类。

### 4.2 冻结生成器，训练轻量模块
- **DSRL：学习采样噪声 / 潜变量 Actor。** [DSRL](https://arxiv.org/abs/2506.15799) 通过
- 优化一个比生成器小得多的 Actor。优点是减少可训练权重、保留预训练主体；限制是改善范围受**冻结生成器可到达的动作分布**约束。特定 Diffusion Policy 的噪声接口不能不经验证推广到任意 Flow/VLA。
- **Residual RL：执行前对动作做受限修正。** 冻结生成器产生 $A_0$，残差 Actor 给出 $\Delta A_\phi$：
- Residual RL 是一种**策略组合架构**，并非指定唯一 PPO 或 SAC 优化器。部署时需要处理新旧动作块拼接、尺度、坐标系、接触稳定性与独立的限幅安全层。

### 4.3 VLA 方法对照
- **选型顺序**：先检查原模型能否提供可训练的采样/动作接口，再检查数据能否复用、Critic 是否可信，最后比较计算与真实采样成本。不要将“全参/LoRA”“On/Off-policy”“Velocity Matching/Policy Gradient”三个独立维度混成一棵分类树。

### 5.1 WAM 为什么不是“另一种 VLA Action Head”？
- 这里 $X$ 表示图像/视频观测序列。**并非所有叫作 WAM 的模型都严格采用相同的两模块接口**；上式是理解 WAM-RL 的工作假设。与只以动作输出为主要训练目标的 VLA 相比，WA 结构把“预测接下来会看到什么”和“怎样让它发生”显式耦合。

### 5.2 预训练后的 WAM SFT 有两个监督接口
- 第一种是**视频/世界模型监督**：给定过去的视觉观测，拟合未来视频或隐变量。第二种是**动作映射监督**：以真实机器人动作监督从 World Model latent 到 Action Model 的映射。在不同 WAM 架构中，视频与动作还可能采用联合生成损失。由此不能认为“WAM 的 SFT 只训视频，不训动作”。
- 针对 WAM-RL，本文重点解释它**后训练阶段**的 World Model 更新，即从新近在线成功轨迹中继续学习视频预测；作者在该阶段对 World Model 执行 SFT，对 Actor 执行 RL。其基本视频损失为
- 其中 $\ell$ 可以是 Flow Matching 或重建损失，$\mathcal D_{\mathrm{success}}$ 是在线采集并筛选成功的视觉轨迹。成功轨迹内部仍可能包含**失败后调整并最终成功**的片段，因此能够提供恢复动作对应的视频动态；但仅凭成功数据不代表覆盖全部失败模式。

### 5.3 为什么需要潜空间 KL 正则化？
- WAM 中 Actor 使用 World Model 的 latent。假如只用新视频更新 $f_\theta$，潜变量分布可能变化，旧 Actor 将看到不熟悉的表示。WAM-RL 为确定性中间特征构造**对角高斯近似**：
- 对角高斯可以解析计算 KL，约束世界模型逐步改善，而不使动作模型的输入表示突然漂移。**代价**是强约束可能限制世界模型摆脱原分布的能力；论文也将稳定性与适应性的张力列为局限。

### 6.1 奖励针对“想象是否被执行出来”
- 在 WAM-RL 中，World Model 预测未来视频 $\hat X_{t+1:t+H}$，Actor 给出动作并在环境中执行，得到真实 $X_{t+1:t+H}$。用于 Actor 的密集重建奖励是
- 例如可用负的像素均方误差来实现 $\operatorname{sim}$。论文也对比 Optical Flow、DINOv2 和 V-JEPA2 特征的一致性。**这不是直接的任务成功奖励**：重建一致性衡量实际执行与想象未来的匹配，而非自动证明机器人已经完成用户任务。World Model 的任务相关性尤其重要；如果它预测了错误目标，忠实执行错误预测也可能获得高相似度。

### 6.2 怎样把 Flow Action Model 接到策略梯度？
- 此处刻意写作**路径似然**：多步采样路径的联合密度并不自动等于最终动作边缘分布的精确 log-prob；实际实现需沿论文指定的随机采样过程正确构建优化量。这也说明不能对任意确定性 Flow Head 直接照搬普通 PPO。

### 6.3 两部分怎样共同进步？
- 4. **World Model Online Video SFT**：筛选成功轨迹，对世界模型做视频监督更新；参考特征 KL 用于保持 Actor–World Model 兼容性。
- 这两种更新信号**不相同**：Actor 接收 RL 回报，World Model 接收监督视频损失与 KL。用“联合后训练（co-adaptation）”比“整个 WAM 都采用 RL 策略梯度”更准确。

### 6.4 论文证据、对照和局限
- 从表中能支持的结论是：在论文所报告的任务和设置中，**只优化 Actor 在较长时程任务上收益有限，联合改进世界预测和动作映射更有帮助**。论文没有给出足以确立跨所有 WAM、VLA 或机器人平台普适排名的证据。其实现以 Genie Envisioner-ACT 为基础，报告的训练配置是 **8 张 NVIDIA A800、约 8 小时**；这只是论文配方，不能当作“训练任何 WAM 的最低需求”。
- 在论文的**重建奖励消融（另一个比较设置）**中，RLBench Water Plants 的 Pixel MSE、Optical Flow MSE、DINO MSE、V-JEPA2 分别报告 **21%、19%、16%、17%**，而相同消融表中的 Base 为 19%、Actor-only 为 18%。这些数值应保留在消融上下文中，**不可擅自将 Pixel MSE 的 21% 与主表 WAM-RL 的 22% 当作同一行的对照**。
- 论文给出的局限包括：世界模型的 KL 约束限制快速适应；手工构造或预训练视觉特征的重建奖励不一定充分区分成功和失败；高维视频更新可能影响吞吐与协同稳定性。独立的真实任务奖励、鲁棒的失败恢复和跨机器人持续学习仍然是开放问题。

### 7. VLA 与 WAM 后训练：系统比较
- **关于算力的准确表述**：不能笼统说 WAM 一定比 VLA 更省算力或一定更贵。必须报告模型参数规模、视频/动作生成步数、分辨率、预测 horizon、GPU、批大小、真实交互小时数及成功率提升；上述 WAM-RL 的 8×A800 数字不构成跨模型的公平对比。**关于性能的准确表述**：单项 benchmark 上成功率较高，不代表零后训练的 WAM 在所有任务上都优于需要后训练的 VLA。

### 9. RLinf：保留原有 VLA 基础设施讨论，补充 WAM 边界
- [RLinf](https://github.com/RLinf/RLinf) 可组织模型、环境采样、Actor–Learner、SFT/RL 训练、评测以及部分真机接入流程。它是理解**基础设施和算法分别负责什么**的代表，而不是所有“模型 × 算法 × 机器人”组合的即插即用证明。

### 9.1 目前能从公开材料确认的 VLA 侧接口
- RLinf 已包含 SFT 与多类 RL 工作流，不能声称“它只支持 RL”或“不支持 Off-policy/真机”。然而，要接入一个新 WAM，仍需核验**World Model 视频训练、latent 提取、参考模型 KL、基于预测–执行一致性的奖励、Actor 梯度路径、时间对齐和资源调度**；原有 VLA 配方不等于 WAM-RL 已经在 RLinf 上完成端到端集成。

### 9.2 从“VLA RL”扩展到“WAM SFT + RL”新增的系统接口
- 这里的“增量需求”是**依据 WAM-RL 方法推导的系统集成清单**，不是对 RLinf 当前仓库缺失功能逐项做出的代码审计结论。

### 9.3 原课程中的 RLinf 训练侧缺口仍须保留
- 这些既包括**已验证配方覆盖不足**，也包括**方法和系统可靠性的研究问题**；不能全部简化为“RLinf 尚未实现”。对 WAM 而言，前述挑战仍存在，另需解决世界模型与动作模型的双 Learner 调度、潜表示漂移和重建奖励可信度。

### 10. 真机部署与研究难题
- 需要避免五个错误等式：**Online = On-policy**、**冻结基础生成器 = 不需要训练**、**Velocity Matching = 全参微调**、**PPO/GRPO 案例 = Online Off-policy 案例**、**仿真成功 = 真机安全**。上述等式均不成立。
- 值得区分的开放问题包括：**低成本真机 Online Off-policy VLA**、**冻结大生成器时突破其动作支持集**、**接触任务可信 Critic**、**WAM World Model 与 Actor 的稳定共同适应**、**不牺牲实时性的长时程视频预测**、以及**跨机器人长期持续学习**。这些仍是研究问题，不应描述为某一框架“修改几个配置即可实现”。

### 11. 总结：一张选择路线图
- **核心判断**：SFT 解决“如何从高质量轨迹学习”，RL 解决“如何用反馈超越示教”；VLA 主要面向**动作生成器及其接口**，而 WAM-RL 面向**未来预测和动作落地的双组件协同**。是否需要 RL、哪部分可以冻结、以及训练成本如何，均取决于目标任务与模型架构，不能凭 VLA/WAM 名称一概而论。

完整推导、公式与配套实验见课程原文：[VLA 和 WAM 的后训练 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [OpenVLA 论文 (arXiv:2406.09246)](https://arxiv.org/abs/2406.09246)
- [HIL-SERL 相关工作](https://arxiv.org/abs/2405.14777)
- [GRPO / DeepSeekMath (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300)
- [Diffusion Policy (arXiv:2303.04137)](https://arxiv.org/abs/2303.04137)

## 关联技能点

→ `vla`、`rlvr`、`grpo`、`rl-robot`、`teleop`、`safety-layer`
