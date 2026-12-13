+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "LeRobot"
skill_id = "lerobot"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "LeRobot：HF 机器人开源库、LeRobotDataset 数据格式、ACT/Diffusion Policy 训练管线、真机与仿真接入，含代码与面试追问链。"
math = false
+++

# LeRobot

> **等级**：进阶 ｜ **子领域**：机器人工具链 ｜ **技能 ID**：`lerobot`

## 技能概述

LeRobot 是 HuggingFace 开源的机器人学习库，目标是让机器人学习"像 NLP 一样可复现"——用统一的数据格式托管示范数据，用标准化管线训练策略（ACT、Diffusion Policy 等），并打通真机/仿真。它正在成为机器人模仿学习数据格式的事实标准（类似 NLP 的 HF Datasets）。

主线：**统一数据格式 → 采集/加载 → 策略模型（ACT/DP）→ 训练 → 部署到真机/仿真**。

```mermaid
flowchart TD
    A[机器人示范<br/>遥操作/仿真] --> B[LeRobotDataset<br/>统一数据格式<br/>episode/frame/observation/action]
    B --> C[DataLoader<br/>时序采样/归一化]
    C --> D[策略模型]
    D --> D1[ACT<br/>Action Chunking Transformer]
    D --> D2[Diffusion Policy<br/>扩散生成动作序列]
    D --> D3[TDMPC/PI0 等]
    D --> E[训练<br/>监督模仿]
    E --> F[部署<br/>真机 / 仿真 gym]
    F --> G[闭环评估 成功率]
```

## 数据格式：LeRobotDataset

核心是把机器人数据组织成标准结构：数据由多个 **episode**（一次完整任务演示）组成，每帧记录 `observation`（关节状态、相机图像、力矩等）、`action`（控制指令）、`reward`、`next.done` 以及时间戳/索引。元数据记录机器人形态、相机配置、特征 schema。好处：**不同机器人/不同来源的数据能统一加载与混合训练**，数据集可上传到 HF Hub 共享。

采集通常用遥操作设备（如 leader-follower 双臂、VR 手柄）记录"观测-动作"对；仿真里用脚本专家策略生成。

## 策略模型

- **ACT（Action Chunking Transformer）**：把"预测单步动作"改成"预测一段动作块（chunk）"，用 Transformer + CVAE 建模，减少累积误差、提升平滑度与频率（见 `il`）。
- **Diffusion Policy**：用扩散模型生成动作序列，能表达多峰动作分布、训练稳定、在灵巧操作上表现强（见 `diffusion`/`il`）。
- 还有 TDMPC、PI0（VLA 路线）等。

策略统一接口：输入 observation（含图像），输出 action。图像用预训练视觉骨干（ResNet/DINOv2）提特征，动作做归一化（min-max/mean-std）后监督训练。

## 训练与部署

用 `lerobot` 命令行或 Python API：加载数据集 → 配策略与超参 → 训练（基于 PyTorch）→ 保存 checkpoint → 部署。部署时策略包装成 `gym` 风格环境接口，接真机（见 `robot-sdk`/`jetson`）或仿真（见 `carla`/`isaac`），循环"观测→推理动作→执行"。评估看任务成功率、泛化（新物体/新位置）、鲁棒性。

```python
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.policies.act.modeling_act import ACTPolicy

dataset = LeRobotDataset("lerobot/aloha_static_coffee")
sample = dataset[0]
print(sample.keys())   # observation.* / action / next.done ...

policy = ACTPolicy(...)   # 或 DiffusionPolicy
# 训练循环监督：pred_action = policy(observation); loss = mse(pred_action, action)
```

## 面试追问链

- **Q：LeRobot 解决什么问题？** → 统一机器人数据格式与训练管线，让模仿学习可复现、数据可共享、模型可迁移。
- **Q：为什么机器人数据格式重要？** → 不同本体/传感器数据异构，统一 schema 才能混合训练与公平对比。
- **Q：ACT 的 action chunking 好在哪？** → 一次预测多步动作，降低频率要求、减少累积误差、动作更平滑。
- **Q：Diffusion Policy 为什么适合机器人？** → 能表达多峰动作分布（同一状态多种合理动作）、训练稳定、生成平滑序列。
- **Q：为什么动作要归一化？** → 不同维度量纲不同（关节角/速度/夹爪），归一化稳定训练、统一尺度。
- **Q：仿真数据如何配合真机？** → 仿真大规模采示范预训练，真机数据微调，域随机化缩小 sim2real gap（见 `il`）。
- **Q：机器人模仿学习的核心难点？** → 数据贵、分布窄、复合误差、泛化差、实时性要求高。
- **Q：LeRobot 和 HF 生态关系？** → 复用 HF Hub 托管数据/模型、datasets 式加载，延续 NLP 的开源协作范式。

## 推荐学习资源

- [LeRobot GitHub](https://github.com/huggingface/lerobot)
- [LeRobot 官方文档](https://huggingface.co/docs/lerobot)
- [ACT 论文](https://arxiv.org/abs/2304.13705)
- [Diffusion Policy 论文](https://arxiv.org/abs/2303.04137)

## 关联技能点

→ `il`（模仿学习）、`diffusion`（扩散模型）、`robot-sdk`（本体控制）、`carla`/`isaac`（仿真）、`jetson`（端侧部署）、`vla`（视觉语言动作模型）
