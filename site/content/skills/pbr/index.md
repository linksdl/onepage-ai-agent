+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "基于物理的渲染"
skill_id = "pbr"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "PBR 基于物理的渲染：材质与光照模型、BRDF、能量守恒、仿真保真度与实时渲染权衡，含公式、对比表与面试追问链。"
math = true
+++

# pbr

> **等级**：进阶 ｜ **子领域**：数字孪生与仿真 ｜ **技能 ID**：`pbr`

## 技能概述

PBR（Physically Based Rendering）用基于物理的材质与光照模型渲染，让合成图像更接近真实——这对仿真保真度、Sim2Real、合成数据生成至关重要。核心：用微面元理论 + 能量守恒的 BRDF 描述材质反射，用物理正确的光照与色调映射得到真实感图像。

```mermaid
flowchart TD
    A[材质参数<br/>albedo/roughness/metalness] --> B[BRDF<br/>D法线分布 · G几何 · F菲涅尔]
    B --> C[反射方程积分]
    D[光照: 直接+IBL] --> C
    C --> E[色调映射]
    E --> F[真实感图像]
    F --> G[仿真保真度/Sim2Real]
```

## 微面元 BRDF

Cook-Torrance 模型：
f_r = D(h)G(v,l)F(v,h) / [4(n·v)(n·l)]
- **D**：法线分布函数（GGX），roughness 控制。
- **G**：几何遮蔽项（Smith），微面元自遮挡。
- **F**：菲涅尔项（Schlick），掠射角反射增强。

金属-粗糙度工作流用 albedo/roughness/metalness 参数，满足能量守恒。

## 保真度与实时权衡

| 维度 | 高保真 | 实时 |
|---|---|---|
| 采样 | 路径追踪（多采样） | 光栅化 + 近似 IBL |
| BRDF | 完整积分 | 预烘焙 LUT |
| 阴影 | 软阴影/全局光照 | 阴影贴图近似 |
| 用途 | 离线数据生成、真值 | 交互式仿真、RL 训练 |

## 代码：GGX 法线分布骨架

```python
import numpy as np
def D_GGX(NoH, roughness):
    a = roughness ** 2
    a2 = a * a
    denom = NoH**2 * (a2 - 1) + 1
    return a2 / (np.pi * denom**2 + 1e-7)

def F_schlick(cos_theta, F0):
    return F0 + (1 - F0) * (1 - cos_theta)**5
```

## 面试追问链

- **Q：PBR 为什么比传统渲染真实？** → 用能量守恒的物理模型描述光与材质交互，参数有物理意义，跨光照条件一致。
- **Q：BRDF 三项各管什么？** → D 是微面元法线分布（粗糙度）、G 是几何遮蔽、F 是菲涅尔（角度相关反射率）。
- **Q：为什么仿真要 PBR？** → 高保真视觉让合成数据更接近真实，缩小 Sim2Real 视觉 gap。
- **Q：光栅化和路径追踪的取舍？** → 路径追踪真实但慢（离线真值），光栅化快但需近似（实时 RL 仿真）。
- **Q：色调映射的作用？** → 把高动态范围光照值压缩到可显示范围，避免过曝、保留细节。
- **Q：PBR 在合成数据里的价值？** → 物理正确的材质与光照让生成图像更接近真实分布，提升在其上训练的感知模型的泛化能力。

## 推荐学习资源

- [Real Shading in Unreal Engine 4](https://blog.selfshadow.com/publications/s2013-shading-course/)
- [Physically Based Rendering 教材](https://www.pbr-book.org/)
- [NVIDIA Isaac Sim 仿真文档](https://docs.nvidia.com/isaac/)

## 关联技能点

→ `sensor-sim`、`digital-twin`、`domain-rand`、`synthetic-data`、`nerf`、`gs`

