+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "6DoF 抓取"
skill_id = "grasp-6dof"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "6DoF 抓取：抓取位姿估计（GraspNet/AnyGrasp）、碰撞检测、夹爪与灵巧手映射，含对比表与面试追问链。"
math = false
+++

# 6DoF 抓取

> **等级**：进阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`grasp-6dof`

## 技能概述

机器人抓取的核心是回答"**在哪里、以什么姿态、用多大的力去抓**"。6DoF 抓取要同时预测三维位置 $(x,y,z)$ 和三维旋转（roll/pitch/yaw），比 2D 抓取复杂得多。主流路线是**数据驱动的抓取位姿估计**：从 RGB-D 点云直接回归候选抓取位姿与置信度（GraspNet、AnyGrasp），再经过碰撞检测、可达性检查和夹爪几何约束筛选出可执行的一个。之后要做**抓取位姿 → 末端执行器目标位姿 → 关节角（逆解）**的映射和运动规划。

主线：**感知点云 → 抓取位姿估计 → 候选打分筛选 → 碰撞/可达性检查 → 运动执行**。

```mermaid
flowchart TD
    A[RGB-D 图像] --> B[点云分割<br/>目标物体]
    B --> C[抓取位姿估计<br/>GraspNet/AnyGrasp]
    C --> D[候选抓取<br/>位姿+宽度+置信度]
    D --> E[筛选: 置信度/夹爪开口]
    E --> F[碰撞检测 + 可达性 IK]
    F --> G[运动规划执行]
    G --> H[抓取成功检测<br/>力/视觉反馈]
```

## 抓取位姿表示

一个 6DoF 抓取通常表示为：抓取点 $\mathbf{p}\in\mathbb{R}^3$、旋转矩阵 $R\in SO(3)$（或四元数）、夹爪开口宽度 $w$、以及质量分数 $s$。

- **坐标系约定**：抓取姿态一般定义在相机系或物体系，转到机器人基坐标系后才能执行；
- **离散化表示**：GraspNet 把旋转离散为若干视角（view）× 平面内旋转（in-plane rotation）× 深度，形成密集候选网格，再逐点回归质量；
- **夹爪坐标系**：通常以两指中心为原点、指尖接近方向为 z 轴，需与模型输出定义对齐。

## 主流方法对比

| 方法 | 输入 | 输出 | 特点 |
| --- | --- | --- | --- |
| GraspNet | RGB-D 点云 | 6DoF 抓取位姿 + 置信度 | 大规模数据集，密集候选，通用物体 |
| AnyGrasp | RGB-D | 6DoF 抓取 + 跨场景泛化 |  sim2real 强、对未见物体泛化好 |
| PointNetGDF | 点云 | 抓取质量 | 判别式打分 |
| 几何基线 | 点云法向/曲率 | 对跖点夹持 | 无需学习，简单物体有效 |

**仿射/对跖抓取**（antipodal grasp）：两指接触点法向相反且连线过物体质心，是几何抓取的经典判据。学习方法的训练集也常从这个先验构造正样本。

## 碰撞检测与可执行性

生成的抓取位姿必须满足物理与运动学约束：

- **碰撞检测**：检查夹爪手指与物体/环境是否穿透。常用包围盒/凸包近似（FCL、MoveIt 的 collision scene），精细场景用 signed distance field；
- **可达性**：末端位姿是否在机械臂工作空间内、逆运动学（IK）是否有解且关节不超限（见 `pose-6dof`、`coord`）；
- **接近方向**：抓取前的 pre-grasp 位姿到抓取位姿的直线路径不能撞到其它物体；
- **稳定性**：抓取中心相对物体质心的力矩、摩擦锥约束，避免抓起来打滑或翻转。

## 执行与反馈

```python
# 伪代码：从抓取候选到执行
grasp = model.predict(point_cloud)          # 位姿 + 宽度 + 分数
if grasp.score < threshold or collision(grasp):
    grasp = next_candidate(grasp_list)
pre_grasp = grasp.translate(-approach_dir * 0.05)  # 抬高 5cm
arm.move_to(pre_grasp)                       # 运动规划
arm.move_to(grasp)                           # 接近
gripper.close(width=grasp.width, force=F)    # 闭合
success = check_lift_and_force()             # 抬起 + 力反馈确认
```

闭环用视觉（抓取后物体是否跟随）或力/触觉反馈判断是否成功，失败则重试或换候选（见 `dexterous`、`proprio-fusion`）。

## 面试追问链

1. **Q**：6DoF 抓取相比 2D 抓取难在哪？
   **A**：2D 只需图像平面位置+角度，6DoF 还要预测深度和完整三维朝向，且要保证三维空间无碰撞、机械臂可达，误差在三维中累积。
2. **Q**：为什么抓取要再做碰撞检测和可达性检查，直接用网络输出的最高分不行吗？
   **A**：网络分数只衡量"这个位姿抓得稳不稳"，不保证机械臂能到达、路径上不撞环境、夹爪不穿透物体，这些物理/运动学约束必须显式检查。
3. **Q**：什么是对跖抓取？
   **A**：两指从物体相对两侧接触、接触法向相反且夹持力线通过质心，能形成力闭合、稳定抗扭，是几何抓取的重要先验。
4. **Q**：AnyGrasp 泛化好通常靠什么？
   **A**：大规模合成+真实数据、域随机化（见 `domain-rand`）、对物体形状/纹理变化的鲁棒表征，以及 sim2real 迁移。

## 推荐学习资源

- [GraspNet 论文与代码](https://github.com/graspnet/graspnet-baseline)
- [AnyGrasp 项目主页](https://github.com/graspnet/anygrasp)
- [MoveIt2 官方文档](https://moveit.picknik.ai/)
- [FCL 碰撞检测库](https://github.com/flexible-collision-library/fcl)

## 关联技能点

`pose-6dof`（位姿估计）、`dexterous`（灵巧手）、`coord`（坐标变换）、`domain-rand`（域随机化）、`il`（模仿学习）、`rl-robot`（机器人 RL）、`proprio-fusion`（本体感受融合）。
