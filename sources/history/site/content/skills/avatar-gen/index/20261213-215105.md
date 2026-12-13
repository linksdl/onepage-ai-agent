+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "数字人生成"
skill_id = "avatar-gen"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:51"
version = 1
description = "数字人生成：二维与三维数字人、音频驱动说话人的编码—映射—渲染流程、FLAME 参数化模型与口型同步评价。"
math = true
+++

# 数字人生成

> **等级**：进阶 ｜ **子领域**：多模态 ｜ **技能 ID**：`avatar-gen`

## 概念

数字人是用计算机生成的虚拟人物形象。按维度分为二维数字人和三维数字人，三维最为常用。最核心的技术是**音频驱动的说话人生成**：输入一段语音和一张人物图像或一个三维人物模型，生成口型、表情和头部运动与语音同步的视频。

```mermaid
flowchart LR
    A[语音] --> B[音频特征提取<br/>如梅尔频谱或预训练语音表征]
    S[人物图像或三维模型] --> C[视觉几何表征<br/>关键点、FLAME 参数、隐编码]
    B --> M[跨模态映射网络<br/>把音频映射到表情与头部运动系数]
    C --> M
    M --> R[渲染<br/>二维生成网络、NeRF、3D 高斯]
    R --> V[口型同步的说话人视频]
```

这一流程通常概括为**编码、映射、渲染**三步。

## 三维参数化模型 FLAME

三维数字人常用参数化头部模型作为几何先验。FLAME 把头部形状、表情和姿态分开建模：

$$
M(\beta,\psi,\theta)=W\left(T_P(\beta,\psi,\theta),\,J(\beta),\,\theta,\,\mathcal{W}\right)
$$

其中 $\beta$ 是形状参数，$\psi$ 是表情参数，$\theta$ 是姿态参数，$T_P$ 是模板网格的线性混合变形，$W$ 是蒙皮函数，$J(\beta)$ 是由形状决定的关节位置，$\mathcal{W}$ 是蒙皮权重。

表情最简单的表示是**混合变形**（blendshape），即在基础形状上线性叠加若干表情基：

$$
\mathbf{v}=\bar{\mathbf{v}}+\sum_{k=1}^{K}\psi_k\,\mathbf{B}_k
$$

其中 $\bar{\mathbf{v}}$ 是基础网格，$\mathbf{B}_k$ 是第 $k$ 个表情基，$\psi_k$ 是对应的权重。

## 技术演进

| 阶段 | 视觉表征 | 生成模型 | 特点 |
|---|---|---|---|
| 早期二维方法 | 二维人脸关键点 | 图像变形、生成网络 | 速度快，姿态和身份保持有限 |
| 三维参数化方法 | 3DMM、FLAME 参数 | 预测参数后由渲染器成像 | 形状、表情、姿态可解耦 |
| 神经辐射场方法 | 隐式辐射场 | NeRF 及其变体 | 逼真度高，渲染开销大 |
| 新近方法 | 3D 高斯、隐编码 | 3D 高斯溅射、扩散模型 | 兼顾实时性与逼真度 |

常见挑战有跨模态对齐与恐怖谷效应、高保真与实时性的权衡、向未见过的人物泛化。

## 评价

| 维度 | 关注点 | 常用做法 |
|---|---|---|
| 口型同步 | 嘴部动作与语音是否对应 | 用唇形同步判别器计算置信度与距离 |
| 视觉质量 | 人脸是否清晰、有无伪影 | 图像质量指标、人工评价 |
| 身份保持 | 是否仍是原来的人 | 人脸特征相似度 |
| 实时性 | 能否交互 | 单帧或整段视频的推理时延 |

## 参考来源

- [音频驱动的数字人技术进展（中国图象图形学报）](https://www.cjig.cn/zh/article/doi/10.11834/jig.260103)
- [FLAME 参数化头部模型官方主页](https://flame.is.tue.mpg.de/)
- [SadTalker: Learning Realistic 3D Motion Coefficients for Stylized Audio-Driven Single Image Talking Face Animation（arXiv 2211.12194）](https://arxiv.org/abs/2211.12194)
