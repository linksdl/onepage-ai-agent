+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "视觉伺服"
skill_id = "visual-servo"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "视觉伺服：IBVS/PBVS、手眼标定与视觉闭环操作。"
math = true
+++

# 视觉伺服

> **等级**：进阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`visual-servo`

## 技能概述

视觉伺服用视觉反馈闭环控制机器人末端位姿或相对目标的位置。IBVS（基于图像的视觉伺服）直接在图像特征空间设计误差，PBVS（基于位置的视觉伺服）先从图像估计三维位姿再控制。视觉伺服能补偿标定误差和目标移动，但受视野、遮挡、光照和特征提取稳定性影响。

主线：**图像特征/三维位姿 → 误差定义 → 交互矩阵/Jacobian → 控制律 → 视野与约束保护**。

```mermaid
flowchart TD
    A[相机图像] --> B{方法}
    B -->|IBVS| C[图像特征 f]
    B -->|PBVS| D[目标位姿 T]
    C --> E[特征误差 e=f-f*]
    D --> F[位姿误差 log(T^-1 T*)]
    E --> G[交互矩阵 L 或图像 Jacobian]
    F --> H[空间雅可比 J]
    G --> I[速度/关节指令]
    H --> I
    I --> J[机器人运动]
    J --> A
```

## 核心机制

### 1. IBVS

定义图像特征误差：
$$
e=f-f^*
$$

控制律：
$$
\dot q=-k L^{+}e
$$

其中 $L$ 是交互矩阵，把相机速度映射到图像特征速度。IBVS 对目标三维位置误差不敏感，但可能出现奇异或特征离开视野。

### 2. PBVS

先从图像估计目标相对位姿 $T$，再用位姿误差：
$$
e=\log(T^{-1}T^*)
$$

通过雅可比映射为关节速度。PBVS 路径更直观，但依赖三维重建与标定精度。

### 3. 手眼标定

手眼标定求解相机与机器人基座/末端之间的固定变换：
$$
AX=XB
$$

Eye-in-Hand：相机随末端运动；Eye-to-Hand：相机固定在外部。标定误差会直接变成伺服误差。

### 4. 实践问题

- 特征点丢失：切换特征或跟踪失败检测。
- 目标出视野：保守步长和视野约束。
- 光照变化：用鲁棒特征或主动光源。
- 深度缺失：IBVS 更稳，PBVS 需额外深度。
- 动态目标：加入预测与速度前馈。

## 代码骨架

```python
def ibvs_step(current_features, target_features, interaction_matrix, k=0.3):
    e = current_features - target_features
    L_pinv = np.linalg.pinv(interaction_matrix)
    camera_velocity = -k * L_pinv @ e
    return camera_velocity
```

工程要点：
- 控制频率要高于目标运动变化速度。
- 图像特征要归一化，避免尺度漂移。
- 视野约束应进入控制律，而不是事后剪切。
- 视觉伺服输出仍需经过安全层。

## 对比表

| 方法 | 依赖 | 优点 | 缺点 |
|---|---|---|---|
| IBVS | 图像特征 | 对深度/标定误差鲁棒 | 路径不直观、可能出视野 |
| PBVS | 三维位姿 | 路径直观 | 依赖三维估计 |
| 2.5D 伺服 | 特征 + 深度 | 折中 | 系统复杂 |
| 学习式伺服 | 数据驱动 | 可处理复杂特征 | 泛化与安全需验证 |

## 面试追问链

- **Q：IBVS 和 PBVS 最大区别？** → IBVS 在图像空间闭环，PBVS 在三维位姿空间闭环。
- **Q：为什么 IBVS 对深度误差更鲁棒？** → 误差直接在图像特征上定义，不显式依赖目标三维坐标。
- **Q：手眼标定错误会怎样？** → 图像误差到机器人运动的映射错误，闭环可能无法收敛。
- **Q：特征离开视野怎么办？** → 限制步长、选择稳定特征、加入视野约束或切换控制策略。
- **Q：什么时候用 2.5D 伺服？** → 有深度但希望兼顾图像特征鲁棒性和三维路径可控性时。
- **Q：视觉伺服为什么还要安全层？** → 视觉误匹配或目标突变可能产生危险速度指令。

## 推荐学习资源

- [Robotic Vision: Visual Servoing 教程](https://www.robots.ox.ac.uk/~vgg/)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)
- [Modern Robotics 教材](http://modernrobotics.us/)
- [Visual Servoing 综述](https://ieeexplore.ieee.org/document/844005)

## 关联技能点

→ `cv-feature`、`coord`、`kinematics`、`ro-control`、`motion-control`、`grasp-6dof`

