+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "手眼标定"
skill_id = "hand-eye-calib"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "手眼标定：eye-in-hand/eye-to-hand 两种构型、AX=XB 方程、Tsai/Rodriguez 等解法、标定精度评估，以及与 6D 抓取定位的衔接，含推导、对比表、代码与面试追问链。"
math = true
+++

# 手眼标定

> **等级**：进阶 ｜ **子领域**：感知与表征 ｜ **技能 ID**：`hand-eye-calib`

## 技能概述

手眼标定解决的是"相机看到的坐标"和"机器人执行的坐标"之间差一个固定变换的问题。机器人抓取时，视觉给出物体在相机系的位姿，但机械臂要的是基座系位姿——中间那层未知变换就是手眼关系。标定的本质是解一个形如 $AX=XB$ 的方程：让机器人带着相机做若干组已知运动，用运动前后的相对位姿约束把未知的 $X$ 解出来。

主线：**确定构型 → 采集多组运动对 → 解 AX=XB → 精度验证 → 接入抓取定位**。

```mermaid
flowchart TD
    A[确定构型] --> B1[eye-in-hand<br/>相机装末端]
    A --> B2[eye-to-hand<br/>相机固定外部]
    B1 --> C[采集 N 组机械臂运动<br/>记录末端相对位姿 A 与相机相对位姿 B]
    B2 --> C
    C --> D[解 AX = XB<br/>Tsai 两步法 / Rodriguez 单步 / 非线性优化]
    D --> E[标定板精度验证<br/>重投影误差 / 抓取误差]
    E --> F[物体位姿从相机系变换到基座系<br/>驱动抓取]
```

## 两种构型与 AX=XB

设 $X$ 为待求的手眼变换：
- **eye-in-hand**：相机固定在末端，$X$ 是"相机系 → 末端系"的变换 ${}^/{}^{camera}_{tool}T$。机器人运动 $A$ 是末端相对基座的前后位姿变化，$B$ 是相机拍标定板得到的相机相对标定板位姿变化，满足 $AX = XB$。
- **eye-to-hand**：相机固定在外部，$X$ 是"相机系 → 基座系"的变换。此时方程写成 $AX = XB$ 但 $A$、$B$ 含义互换（$A$ 为相机看标定板的相对运动，$B$ 为末端/基座相对运动），或等价写成 $XA = BX$。

两种构型共用同一套求解器，只是把运动对代入的位置不同。工程上最容易错的就是构型搞反——结果会得到一个数值合理但完全不能用的 $X$。

$$
A_i X = X B_i,\quad i=1,\dots,N
$$

其中 $A_i = T_{tool,i+1}^{-1} T_{tool,i}$（或对应定义），$B_i = T_{cam,i+1}^{-1} T_{cam,i}$。旋转部分满足 $R_{A_i} R_X = R_X R_{B_i}$，平移部分满足 $(R_{A_i}-I)t_X = R_X t_{B_i} - t_{A_i}$。

## 求解方法对比

| 方法 | 思路 | 优点 | 缺点 |
|---|---|---|---|
| Tsai 两步法 | 先单独解旋转轴，再解平移 | 闭式、快、无需初值 | 对噪声敏感，需运动有足够旋转 |
| Rodriguez 单步法 | 四元数线性最小二乘 | 闭式、统一处理旋转平移 | 对退化运动敏感 |
| Park-Martin 法 | 李代数上的线性化 | 精度较好 | 需要较好的旋转激励 |
| 非线性优化 | 以闭式解为初值，最小化 $\sum\lVert AX-XB\rVert$ | 精度最高，可加权 | 需初值、计算量大 |

工程实践：先用 Tsai 或 Rodriguez 给初值，再用非线性优化在李群上精修；同时做数据筛选，剔除旋转角过小（< 10°–15°）的运动对，否则旋转轴解不可靠。

## 代码：用 OpenCV 求解手眼矩阵

```python
import cv2
import numpy as np

# R_gripper2base, t_gripper2base: 每组末端在基座系的位姿
# R_target2cam, t_target2cam: 每组相机拍标定板得到的位姿（target=cam 的 eye-in-hand 变体）
R_g2b = [...]  # list of 3x3
t_g2b = [...]  # list of 3x1
R_t2c = [...]
t_t2c = [...]

R_c2g, t_c2g = cv2.calibrateHandEye(
    R_gripper2base=R_g2b, t_gripper2base=t_g2b,
    R_target2cam=R_t2c, t_target2cam=t_t2c,
    method=cv2.CALIB_HAND_EYE_TSAI,
)

X = np.eye(4)
X[:3, :3] = R_c2g
X[:3, 3] = t_c2g.reshape(3)
print("相机系 → 末端系变换:\n", X)
# 抓取时：P_base = T_gripper2base @ X @ P_camera
```

## 精度评估要点

- **重投影误差**：把标定板角点投影回图像，看残差；这是相机内参和 target2cam 位姿的质量指标。
- **抓取/触碰误差**：机械臂按视觉位姿去触碰标定点，实测末端偏差——这是手眼 $X$ 的终极指标。
- **覆盖位姿数**：一般 15–30 组、旋转轴方向多样、包含足够平移，避免退化。

## 面试追问链

- **Q：为什么要让机械臂变换多个姿态？** → 单个姿态只有一个约束方程，无法确定 $X$ 的 6 个自由度；多组不同运动才能解唯一解。
- **Q：eye-in-hand 和 eye-to-hand 的 AX=XB 有什么不同？** → 方程形式相同，但 $A$、$B$ 对应的物理运动互换，求解时代入位置要按构型确定，搞反会得到错误变换。
- **Q：为什么旋转激励很重要？** → 平移只约束平移分量的部分自由度，旋转轴方向决定了旋转解的可观测性；纯平移运动无法解出旋转。
- **Q：Tsai 两步法和非线性优化怎么选？** → 闭式法快、给初值；优化法精度高但依赖初值与良好激励，工程上两者结合。
- **Q：手眼标定和相机标定的区别？** → 相机标定求内参/畸变与 target2cam 位姿；手眼标定在此之上求相机与外部坐标系的固定变换。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：相机标定（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 15「相机标定」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`机器人学习中的相机标定教程`、`一、相机标定的分类与用途`、`二、最重要的数学概念与坐标系`、`2.1 坐标系约定`、`2.2 机器人坐标系与相机 Optical Frame`、`三、相机内参标定（Intrinsic Calibration）`、`3.1 相机矩阵和畸变`、`3.2 内参有什么用？`、`3.3 标定板选择`、`3.4 内参标定实际流程`、`四、相机外参标定（Extrinsic Calibration）`、`4.1 外参到底是什么？`、`4.2 已知标定板位姿时：PnP + 坐标变换`、`N×3 的标定板三维角点，单位：m`、`对应的 N×2 图像角点，单位：pixel`、`必须来自独立测量，而不是凭空假设`、`五、手眼标定（Hand-Eye Calibration）`、`5.1 两种常见布局`、`5.2 Eye-in-Hand：腕部相机`、`5.3 Eye-to-Hand：固定相机、末端标定板`、`六、Tron2 头部与腕部相机的特殊情况`、`6.1 可转动头部相机`、`yaw/pitch 旋转轴不相交时`、`6.2 腕部相机`

完整推导、公式与案例见课程原文：[相机标定 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [OpenCV 手眼标定文档](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html#gaebfc1c9f94383802aefe08d25f6ad6b)
- [Tsai & Lenz, A New Technique for Fully Autonomous and Efficient 3D Robotics Hand/Eye Calibration](https://ieeexplore.ieee.org/document/671462)
- [《Robotics, Vision and Control》第 11 章 手眼标定](https://link.springer.com/book/10.1007/978-3-642-201799-5)

## 关联技能点

→ `pose-6d`、`ad-projgeo`、`coord`、`grasp-6dof`、`manipulation`
