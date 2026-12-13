+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "6D 位姿估计"
skill_id = "pose-6d"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "6D 位姿估计：PoseCNN/DenseFusion 等模型法与 PnP 等几何法、旋转表示与损失函数、遮挡与对称物体处理，含对比表与面试追问链。"
math = true
+++

# 6D 位姿估计

> **等级**：进阶 ｜ **子领域**：感知与表征 ｜ **技能 ID**：`pose-6d`

## 技能概述

6D 位姿估计要回答：已知一个物体的 3D 模型，从单张 RGB(D) 图里判断它相对相机的**3D 旋转 + 3D 平移**（R, t），共 6 个自由度。它是机器人抓取、AR、工业检测的核心——"东西在哪、怎么摆的"决定了机械臂怎么抓。方法分两派：**几何/模型法**（PnP + 模板匹配）与**深度学习法**（PoseCNN/DenseFusion 直接回归）。

主线：**问题定义 → 几何法（PnP/ICP）→ 深度学习法 → 旋转表示与损失 → 难点（遮挡/对称/无纹理）**。

```mermaid
flowchart TD
    A[输入 RGB-D / RGB] --> B{方法}
    B --> C[几何/模型法]
    C --> C1[特征点对应 2D-3D]
    C --> C2[PnP 求解 R,t]
    C --> C3[ICP 点云配准 精修]
    B --> D[深度学习法]
    D --> D1[PoseCNN<br/>分割+回归 直接预测]
    D --> D2[DenseFusion<br/>像素级稠密融合 RGB+Depth]
    C2 & C3 & D1 & D2 --> E[6D 位姿 R∈SO3, t∈R³]
    E --> F[应用 抓取/AR/检测]
```

## 问题与几何法

给定物体 3D 模型点 $\{\mathbf{X}_i\}$ 与图中对应 2D 点 $\{\mathbf{x}_i\}$，**PnP（Perspective-n-Point）**求解使投影误差最小的 $R,t$：$\mathbf{x}_i\sim K[R|t]\mathbf{X}_i$。已知 3D-3D 对应可用 **ICP**（迭代最近点）配准。几何法精确、无需训练，但依赖准确的点对应与纹理/深度，无纹理或遮挡时失效。

## 深度学习法

- **PoseCNN**：用 CNN 做语义分割 + 预测物体中心在图像的 2D 位置 + 回归旋转（用四元数表示），再用 PnP 由 2D-3D 对应恢复 t。端到端可训练，对纹理要求低。
- **DenseFusion**：分别提 RGB 与 Depth 特征，逐像素融合后预测每个像素的 3D 坐标与置信度，再用可微 PnP/RANSAC 聚合出位姿。稠密融合对遮挡更鲁棒。
- 后续有 PVNet（投票定位中心）、CosyPose（多视角+ refinement）等。

## 旋转表示与损失

位姿里旋转的训练是关键难点：**欧拉角不连续、四元数有 q/-q 二义性、旋转矩阵有正交约束**。常见做法：
- 用四元数/轴角回归后归一化，损失用 $1-|\hat q\cdot q|$（处理二义性）；
- 或用 **Geodesic 损失** $\angle(\hat R, R)=\arccos\frac{\mathrm{tr}(\hat R R^\top)-1}{2}$ 直接度量 SO(3) 上的角度差；
- ADD(-S) 指标：把模型点用预测/真值位姿变换后比较平均距离（对称物体用最近点距离 -S）。

## 难点

- **遮挡/截断**：目标被挡住部分，稠密方法与注意力/分割结合缓解；
- **对称物体**：多个位姿等价（如杯子绕轴转），损失与评估要处理对称性（ADD-S）；
- **无纹理/反光**：几何法难找对应，深度法更稳；
- **实时性**：抓取要几十 Hz，需模型轻量化（见 `slm`/`jetson`）。

| 方法 | 输入 | 优势 | 局限 |
| --- | --- | --- | --- |
| PnP / ICP | 3D 对应/点云 | 精确、无需训练 | 需纹理/深度、对应要准 |
| PoseCNN | RGB | 端到端、无纹理可行 | 精度受分割影响 |
| DenseFusion | RGB-D | 遮挡鲁棒、精度高 | 需深度、算力大 |

## 代码：PnP 求解位姿

```python
import cv2, numpy as np
K = np.array([[500,0,320],[0,500,240],[0,0,1]], float)
obj_pts = np.random.randn(6,3) * 0.1        # 物体3D模型点
img_pts = np.random.rand(6,2) * 640         # 对应2D观测点（示例）

ok, rvec, tvec = cv2.solvePnP(obj_pts.astype(np.float32),
                              img_pts.astype(np.float32), K, None)
if ok:
    R, _ = cv2.Rodrigues(rvec)              # 旋转向量→矩阵
    print("R=", R, "t=", tvec.ravel())
# 评估常用 ADD：变换模型点后比较距离（对称物体取最近点）
```

## 面试追问链

- **Q：6D 位姿和 2D 检测区别？** → 2D 检测只给图像框，6D 位姿给物体在 3D 空间的旋转+平移，信息更完整。
- **Q：PnP 解决什么问题？** → 已知 3D 点和对应 2D 投影，求相机位姿（R,t），是几何法核心。
- **Q：PoseCNN 为什么用四元数表示旋转？** → 四元数无万向锁、紧凑、便于回归；用 |q·q̂| 处理 q/-q 二义性。
- **Q：DenseFusion 为什么对遮挡更鲁棒？** → 逐像素稠密预测 + RGB/深度融合，可见部分也能贡献位姿估计。
- **Q：ADD 和 ADD-S 指标区别？** → ADD 比较对应模型点距离；ADD-S 对对称物体取最近点距离。
- **Q：对称物体位姿估计的坑？** → 多个真值位姿等价，损失/评估需对称感知，否则监督信号矛盾。
- **Q：位姿估计在抓取里怎么用？** → 得到物体位姿后转换到机器人坐标系，规划抓取点与夹爪姿态（见 `pose-6d`/`robot-sdk`）。
- **Q：几何法 vs 学习法怎么选？** → 有纹理深度、要精度用几何法；无纹理/遮挡、要端到端用学习法，常结合（学习给初值、ICP 精修）。

## 推荐学习资源

- [PoseCNN 论文](https://arxiv.org/abs/1711.00199)
- [DenseFusion 论文](https://arxiv.org/abs/1901.08043)
- [BOP Benchmark（6D 位姿基准）](https://bop.felk.cvut.cz/)

## 关联技能点

→ `ad-geo`、`cv-det`、`slam`、`robot-sdk`、`grasp-6dof`、`cv-track`

