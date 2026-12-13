+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "射影几何"
skill_id = "ad-projgeo"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 16:05"
version = 2
description = "射影几何：针孔模型/畸变、对极几何、单应、PnP/三角化、Bundle Adjustment、BEV 变换、Zhang 标定、SGM 与 Census 代价，含对比表与面试追问链。"
math = false
+++

# 射影几何

> **等级**：进阶 ｜ **子领域**：数学与控制 ｜ **技能 ID**：`ad-projgeo`

## 技能概述

射影几何是**从图像恢复三维结构**的数学语言：相机如何把 3D 投影成 2D（针孔模型/畸变）、两张图之间点如何对应（对极几何/单应）、如何从 2D 对应反推 3D 与相机位姿（三角化/PnP）、如何联合优化精度（Bundle Adjustment）、如何把图像变换到鸟瞰图（BEV 变换）。此外Zhang 平面标定求内参/畸变，SGM+Census 做立体匹配求深度。这些是三维重建、视觉定位、感知（见 `ad-localization`、`ad-percep-lib`、`cv-feature`）的底层基础。

主线：**相机成像模型 → 标定/畸变 → 两视图几何（对极/单应）→ 三维恢复（三角化/PnP）→ BA 优化 → BEV/立体匹配**。

```mermaid
flowchart TD
    A[3D 世界点] -->|针孔投影 K[R|t]| B[2D 图像点]
    B --> C[Zhang 标定: 求K/畸变]
    B --> D[对极几何: 匹配约束]
    B --> E[单应 H: 平面/纯旋转]
    D & E --> F[三角化 → 3D点]
    B --> G[PnP: 已知3D求位姿]
    F & G --> H[Bundle Adjustment 联合优化]
    H --> I[BEV 变换 / SGM 深度]
```

## 相机成像与畸变

针孔模型：$\lambda\begin{bmatrix}u\\v\\1\end{bmatrix}=K\begin{bmatrix}R|t\end{bmatrix}\begin{bmatrix}X\\Y\\Z\\1\end{bmatrix}$，$K$ 为内参（焦距 $f_x,f_y$、主点 $c_x,c_y$），$[R|t]$ 为外参。

- **畸变**：径向畸变（桶形/枕形，$k_1,k_2,k_3$）+ 切向畸变（$p_1,p_2$），标定后要去畸变；
- **Zhang 标定**：用平面棋盘格在多个视角拍摄，利用单应约束线性求内参再非线性优化，是实用标定标准（见 `coord`）。

## 两视图几何

| 概念 | 约束 | 用途 |
| --- | --- | --- |
| 对极几何 | $x_2^T F x_1=0$，基础矩阵 F（7 DoF） | 未标定相机的匹配约束、本质矩阵 E 求位姿 |
| 本质矩阵 E | $E=[t]_\times R$，5 DoF | 已知内参时 decomposing 得 R,t |
| 单应 H | $x_2\sim Hx_1$（8 DoF） | 平面场景或纯旋转的视图变换 |
| 三角化 | 两视图射线交点 | 由匹配点恢复 3D |
| PnP | n 个 3D-2D 对应求位姿 | 定位、AR（P3P/EPnP） |

- **八点法求基础矩阵 F**：$x_2^TFx_1=0$ 展开为线性方程 $A f=0$（8 对对应点、每点一行），对 $A$ 做 SVD 取最小奇异向量为 $F$，再强制 $\det(F)=0$；实际用**归一化八点法**（先对坐标归一化改善条件数）配合 RANSAC 抗外点。
- **三角测量**：已知 $F$（或 $E$）与匹配点，两条反投影射线在三维空间求交点（SVD 最小二乘）恢复 3D 点；对极约束保证匹配点必在对应极线上。
- 本质矩阵 E 的 5 自由度带来尺度歧义——**单目无法恢复绝对尺度**（见 VIO 中 IMU 提供尺度，见 `ad-localization`）；
- 单应 H 在场景近似平面或相机纯旋转时替代对极约束，更稳定。

## Bundle Adjustment（BA）

联合优化所有相机位姿与三维点，最小化重投影误差：

$$\min_{\{R_i,t_i\},\{X_j\}}\sum_{i,j}\rho\left(\left\|u_{ij}-\pi(R_i,t_i,X_j)\right\|^2\right)$$

- 是 SfM/SLAM 后端的精度黄金标准（见 `slam`）；
- 用稀疏性（BA 的雅可比稀疏，Schur complement 消元）和鲁棒核函数 $\rho$（抗外点）高效求解（Ceres/g2o）。

## BEV 变换

把透视图像变换到鸟瞰图（Bird's Eye View）：利用**地面平面假设**与相机标定，通过单应矩阵把图像像素映射到地面网格。是车道线检测、BEV 感知（见 `bev`、`ad-percep-lib`）的关键前处理。局限：地面假设在坡道/起伏路面失效，运动物体不在地面上会错位。

## 立体匹配：SGM 与 Census

- **立体匹配**：双目按对极约束搜索同名点，视差 $d$ → 深度 $Z=fb/d$；
- **SGM（半全局匹配）**：用多方向一维动态规划近似全局能量最小化，兼顾精度与效率；
- **Census 变换**：把局部像素灰度按大小关系编码成二进制描述子，对光照变化鲁棒，常用作匹配代价（配合汉明距离）；
- 代价聚合 + 视差优化（左右一致性检查、亚像素拟合）得到稠密深度图。

## 面试追问链

1. **Q**：本质矩阵 E 为什么有尺度歧义？
   **A**：E 由 $[t]_\times R$ 构成，平移 t 的模长与点的深度成比例、无法从 2D 对应中分离，故 $E$ 只确定到尺度。单目重建的绝对尺度需外部信息（IMU/已知尺寸）恢复。
2. **Q**：什么时候用单应 H，什么时候用基础矩阵 F？
   **A**：场景近似平面或相机纯旋转时用 H（约束更强、更稳）；一般非平面场景用 F/E。误用 H 会导致大误差。
3. **Q**：Bundle Adjustment 优化的是什么，为什么用鲁棒核？
   **A**：联合优化所有相机位姿和三维点使重投影误差最小。匹配中难免有误匹配（外点），鲁棒核（如 Huber/Cauchy）降低外点权重，防止拉偏优化。
4. **Q**：Census 变换为什么对光照鲁棒？
   **A**：它编码邻域像素间的相对大小关系而非绝对灰度值，光照整体变化（单调变换）不改变相对关系，因此匹配代价对亮度变化不敏感。

## 推荐学习资源

- [Hartley & Zisserman《Multiple View Geometry》](https://www.robots.ox.ac.uk/~vgg/hzbook/)
- [Zhang 平面标定论文](https://ieeexplore.ieee.org/document/888787)
- [SGM 论文 (IEEE TPAMI)](https://ieeexplore.ieee.org/document/1656211)
- [OpenCV 相机标定文档](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)

## 关联技能点

→ `ad-localization`、`ad-filter`、`slam`、`cv-feature`、`bev`、`ad-percep-lib`

