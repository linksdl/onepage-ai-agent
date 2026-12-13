+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "遥操作与数据采集"
skill_id = "teleop"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "遥操作与真机数据产线：ALOHA/UMI 采集方案、质量与多样性控制。"
math = false
+++

# 遥操作与数据采集

> **等级**：进阶 ｜ **子领域**：数据与训练基建 ｜ **技能 ID**：`teleop`

## 技能概述

遥操作让人类的手眼协调直接驱动机器人，是获取高质量真机示范的核心手段。ALOHA 使用主从机械臂成对配置，UMI 用便携式夹爪采集人类自然操作轨迹。采集不是"录视频"这么简单：必须保证时间同步、动作可执行、状态完整、场景多样，并及时剔除失败和污染样本。

主线：**本体与接口 → 采集执行 → 多模态同步 → 质量筛选 → 多样性扩充 → 训练回流**。

```mermaid
flowchart TD
    A[操作员] --> B[主从遥操作 / UMI 手持夹爪]
    B --> C[机器人/夹爪执行]
    C --> D[相机/触觉/关节状态采集]
    D --> E[时间同步与坐标系对齐]
    E --> F[轨迹切片与质量评分]
    F --> G{通过?}
    G -->|是| H[加入示范数据集]
    G -->|否| I[重采或降权]
    H --> J[训练策略]
    J --> K[真机评测与失败回流]
```

## 采集方案

| 方案 | 特点 | 优势 | 局限 |
|---|---|---|---|
| ALOHA 主从 | 人操作主臂，从臂跟随 | 动作自然、精度高 | 设备成本高 |
| UMI 手持夹爪 | 人手持夹爪完成任务 | 便携、多样场景 | 本体差异需对齐 |
| VR 遥操作 | 手柄/头显映射 | 适合人形/全身 | 映射误差明显 |
| 键盘/界面 | 离散命令 | 简单 | 难采精细操作 |

## 核心机制

### 1. 同步与状态

每个 episode 应记录：
- 多相机 RGB/RGBD 帧及采集时间戳。
- 关节角、末端位姿、夹爪状态。
- 触觉/力信号（若有）。
- 操作员事件、失败标记和任务阶段。
- 控制频率与丢帧情况。

时间不同步会导致"看到的画面"和"执行的动作"错位，是最隐蔽的数据污染来源。

### 2. 质量控制

筛选维度：
- 任务是否成功完成。
- 动作是否平滑、无异常跳变。
- 传感器是否丢帧/过曝/遮挡。
- 初始状态和目标是否在任务分布内。
- 是否存在人类纠正过多或策略不可复现的动作。

### 3. 多样性

避免"同一操作员、同一光线、同一物体摆位"重复上千次。应系统变化：
- 物体位置、姿态、数量和材质。
- 光照、背景、遮挡。
- 初始抓手位姿。
- 操作员风格与速度。
- 失败与恢复片段。

### 4. 数据回流

真机评测失败要回到数据层：
- 保留失败轨迹与上下文。
- 判断是数据覆盖不足、策略问题还是硬件问题。
- 对失败场景补采示范或增加安全约束。

## 代码骨架：Episode 校验

```python
def validate_episode(ep):
    checks = {
        "success": ep.success,
        "no_time_gap": max(ep.dt) < DT_LIMIT,
        "smooth_action": max_action_jump(ep.actions) < JUMP_LIMIT,
        "camera_ok": not ep.camera_drop and not ep.overexposed,
        "within_workspace": all(in_limits(a) for a in ep.actions),
    }
    return all(checks.values()), checks
```

工程要点：
- 原始数据不可覆盖，筛选结果用 manifest 管理。
- 每帧要带 episode id、时间戳和 sensor id。
- 敏感场景需脱敏，公开数据需权限审查。
- 采集过程要设置安全限速与急停。

## 对比表

| 环节 | 常见问题 | 对策 |
|---|---|---|
| 采集 | 时间漂移 | 硬件触发/统一时钟 |
| 动作 | 抖动/跳变 | 滤波、限速、重采 |
| 视觉 | 过曝/模糊 | 光照控制与质检 |
| 标注 | 成功判定模糊 | 明确状态机 verifier |
| 多样性 | 分布过窄 | 场景与操作员随机化 |

## 面试追问链

- **Q：为什么遥操作数据比仿真数据更宝贵？** → 它包含真实接触、延迟和物理细节，但规模 smaller，需要严格质检。
- **Q：ALOHA 和 UMI 的区别？** → ALOHA 是主从机器人配置，UMI 是便携夹爪采集人类自然动作。
- **Q：为什么时间同步这么关键？** → 状态-动作错配会让模型学到错误因果。
- **Q：失败轨迹有用吗？** → 有，但应作为恢复/负例数据，不能直接当成功示范。
- **Q：如何提高数据多样性？** → 系统变化物体、光照、初始状态、操作员和任务阶段。
- **Q：采集数据如何进入训练闭环？** → 通过 manifest、验证、切片和版本化数据集进入训练，再由评测失败驱动补采。

## 推荐学习资源

- [LeRobot 项目](https://github.com/huggingface/lerobot)
- [ALOHA: A Low-Cost Open-Source System for Bimanual Teleoperation](https://aloha-teleop.github.io/)
- [UMI: Universal Manipulation Interface](https://umi-acquisition.github.io/)
- [RT-2 论文 (arXiv:2307.15809)](https://arxiv.org/abs/2307.15809)

## 关联技能点

→ `lerobot`、`embodied-data`、`data-pipeline`、`data-quality`、`retarget`、`tactile`、`grasp-6dof`、`safety-layer`、`il`
