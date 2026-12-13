+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "本体感知融合"
skill_id = "proprio-fusion"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "本体感知融合：关节编码器/IMU/力矩/视觉的时空对齐、卡尔曼与 complementary filter、状态估计与漂移抑制，含公式与面试追问链。"
math = true
+++

# 本体感知融合

> **等级**：进阶 ｜ **子领域**：感知与表征 ｜ **技能 ID**：`proprio-fusion`

## 技能概述

机器人要"知道自己处于什么状态"——关节角、角速度、线加速度、姿态、外力，靠单一传感器都不靠谱（IMU 会漂移、编码器测不到滑移、视觉受光照影响）。**本体感知融合**把关节编码器、IMU、力矩/力传感、视觉等多源信息在时间与空间上对齐、融合，得到稳定精确的状态估计，是控制与 SLAM 的地基。

主线：**传感器特性 → 时空对齐 → 融合算法（互补滤波/卡尔曼）→ 漂移与外部力估计 → 控制闭环**。

```mermaid
flowchart TD
    A[多源传感器] --> A1[关节编码器<br/>位置/速度 精确无漂移]
    A --> A2[IMU<br/>加速度/角速度 高频有漂移]
    A --> A3[力矩/六维力<br/>接触/外力]
    A --> A4[视觉/深度<br/>位姿/里程 低频无漂]
    A1 & A2 & A3 & A4 --> B[时空对齐<br/>时间同步/坐标标定]
    B --> C[融合算法]
    C --> C1[互补滤波<br/>高频IMU+低频视觉]
    C --> C2[卡尔曼/EKF<br/>最优状态估计]
    C1 & C2 --> D[状态估计<br/>姿态/速度/位置/外力]
    D --> E[控制/规划/SLAM]
```

## 传感器特性与互补

- **关节编码器**：测关节角/角速度，高精度无漂移，但测不到末端在世界的绝对位姿、测不到打滑；
- **IMU**（加速度计+陀螺仪）：高频（几百 Hz）、自主，但陀螺积分漂、加速度受重力与噪声干扰；
- **力矩/六维力传感**：测接触力，用于力控、碰撞检测、外力估计；
- **视觉/深度/激光**：绝对位姿约束、无漂移，但低频、受光照/遮挡影响。

**互补性**：IMU 短期准长期漂，视觉长期准短期慢——融合取长补短。

## 时空对齐

融合前必须先对齐：
- **时间同步**：各传感器不同频率、有延迟，用硬件触发或软件时间戳 + 插值对齐（IMU 高频常作为基准），估计并补偿固定延迟；
- **空间标定**：确定各传感器相对机体坐标系的外参 $T$（见 `ad-geo`），把手腕力/相机的量转到统一坐标系；
- **坐标系约定**：明确世界系/机体系/传感器系，变换链写对。

## 融合算法

**互补滤波**：简单高效，用高通滤 IMU 短期变化、低通滤视觉长期稳定：
$$\hat\theta = \alpha(\hat\theta+\omega\Delta t)+(1-\alpha)\theta_{\text{acc/vis}},\quad \alpha\approx 0.98$$

**卡尔曼滤波 / EKF**：系统状态 $\mathbf{x}$（位姿/速度/偏置）满足运动模型 $\mathbf{x}_k=f(\mathbf{x}_{k-1},\mathbf{u}_k)+\mathbf{w}$，观测 $\mathbf{z}_k=h(\mathbf{x}_k)+\mathbf{v}$。EKF 对非线性 f/h 一阶线性化（雅可比），按预测-更新两步递推，是 VIO/组合导航标配（见 `slam`/`kalman`）。

**外部力/力矩估计**：比较"期望运动"与"实际运动"的残差，经动量观测器（momentum observer）估计关节外力，用于碰撞检测与柔顺控制。

| 方法 | 复杂度 | 适用 |
| --- | --- | --- |
| 互补滤波 | 低 | 姿态估计、资源受限 |
| EKF | 中 | 多源状态估计、VIO |
| 因子图优化 | 高 | 高精度 SLAM（见 `slam`） |

## 代码：互补滤波融合姿态

```python
import numpy as np
# 用加速度计估计的roll/pitch 修正陀螺积分姿态（互补滤波）
def complementary(gyro, acc, dt, alpha=0.98, prev=None):
    # 加速度计推算的姿态角（静止时准）
    pitch_acc = np.arctan2(-acc[0], np.sqrt(acc[1]**2 + acc[2]**2))
    roll_acc  = np.arctan2( acc[1], acc[2])
    if prev is None: return np.array([roll_acc, pitch_acc])
    # 陀螺积分（短期准）+ 加速度计（长期准）
    roll  = alpha*(prev[0] + gyro[0]*dt) + (1-alpha)*roll_acc
    pitch = alpha*(prev[1] + gyro[1]*dt) + (1-alpha)*pitch_acc
    return np.array([roll, pitch])
```

## 面试追问链

- **Q：为什么要融合 IMU 和视觉？** → IMU 高频短期准但漂移，视觉长期稳定但低频，互补。
- **Q：互补滤波的 alpha 怎么理解？** → 越接近 1 越信任陀螺（短期），越小越信任加速度/视觉（长期），按噪声特性调。
- **Q：EKF 为什么要用雅可比？** → 系统非线性，一阶线性化后用标准卡尔曼公式递推。
- **Q：时间不同步会怎样？** → 融合的信息时刻错配，高速运动下产生明显误差甚至发散，需时间戳对齐与延迟补偿。
- **Q：外参标定不准的影响？** → 坐标系错配，融合结果系统性偏差，SLAM/抓取精度下降。
- **Q：怎么看 IMU 漂移？** → 静置时姿态缓慢变化、积分位置发散，靠视觉/绝对观测校正。
- **Q：力矩反馈在控制里怎么用？** → 力控/阻抗控制、碰撞检测、外力估计，实现柔顺交互（见 `robot-sdk`）。
- **Q：状态估计和控制的关系？** → 控制需要准确状态反馈，估计误差直接变成控制误差（见 `ad-control`/`kalman`）。

## 推荐学习资源

- [Quaternion Kinematics for the Error-State Kalman Filter](https://arxiv.org/abs/1711.02508)
- [IMU 预积分论文](https://arxiv.org/abs/1512.00814)
- [机器人状态估计（Bloesch 讲义）](https://www.researchgate.net/)

## 关联技能点

→ `kalman`（滤波原理）、`ad-geo`（坐标变换）、`slam`（定位建图）、`robot-sdk`（本体控制）、`sensors`（传感器）、`ad-localization`（组合导航）
