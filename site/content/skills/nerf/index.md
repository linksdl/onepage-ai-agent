+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "NeRF"
skill_id = "nerf"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "NeRF：体渲染方程、位置编码、Instant-NGP 加速、Mip-NeRF 无界场景、Block-NeRF 城市级重建，含公式、对比表、代码与面试追问链。"
math = true
+++

# nerf

> **等级**：进阶 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`nerf`

## 技能概述

NeRF（Neural Radiance Fields）用神经网络隐式表达 3D 场景：网络输入空间位置 $(x,y,z)$ 和视角方向 $(\theta,\phi)$，输出该点的颜色与体密度，沿相机光线积分得到像素颜色。它用少量图片就能重建高保真 3D 场景，开创了"隐式神经表示"的新范式。

主线：**体渲染方程 → 位置编码 → 神经网络 → 分层采样 → 加速与改进**。

```mermaid
flowchart TD
    A[相机光线 r(t)=o+td] --> B[沿光线采样点]
    B --> C[位置编码 γ]
    C --> D[MLP: 输出颜色 c 与密度 σ]
    D --> E[体渲染积分<br/>C=∫T(t)σc dt]
    E --> F[与真实像素监督]
    F --> G[优化网络]
    G --> H[加速: Instant-NGP / 改进: Mip-NeRF]
```

## 体渲染方程

沿光线 $t\in[t_n,t_f]$ 积分：
$$
C(\mathbf{r})=\int_{t_n}^{t_f} T(t)\,\sigma(t)\,\mathbf{c}(t,\mathbf{d})\,dt,\quad T(t)=\exp\left(-\int_{t_n}^{t}\sigma(s)\,ds\right)
$$
$T(t)$ 是透射率（光线到 t 未被吸收的概率）。离散化后就是合成算法：
$$
\hat C=\sum_i T_i(1-e^{-\sigma_i\delta_i})\mathbf{c}_i,\quad T_i=\exp\left(-\sum_{j<i}\sigma_j\delta_j\right)
$$

## 关键技术与演进

- **位置编码**：把低维坐标映射到高频（sin/cos），让 MLP 能拟合高频细节（类似 Transformer 位置编码）。
- **分层采样**：粗网络估密度分布，细网络在高密度区多采样，效率更高。
- **Instant-NGP**：用多分辨率哈希网格编码代替大 MLP，训练从小时级降到秒级。
- **Mip-NeRF**：用锥体（cone）代替光线，抗锯齿、处理多尺度、支持无界场景。
- **Block-NeRF**：分块建模大场景（城市级），按需加载。

| 方法 | 改进 | 效果 |
|---|---|---|
| NeRF | 原始 | 高保真但慢 |
| Instant-NGP | 哈希网格编码 | 训练加速千倍 |
| Mip-NeRF | 锥体渲染 | 抗锯齿、无界场景 |
| Block-NeRF | 分块 | 城市级大场景 |
| 3DGS | 显式高斯泼溅 | 实时渲染（见 `gs`） |

## 代码：体渲染离散合成骨架

```python
def volume_render(sigma, color, deltas):
    # sigma,color: (N,3/1) 采样点密度与颜色; deltas: 采样间距
    T = torch.cumprod(torch.cat([torch.ones(1),
        1 - torch.exp(-sigma[:-1] * deltas[:-1])]), dim=0)
    alpha = 1 - torch.exp(-sigma * deltas)
    weights = T * alpha
    rgb = (weights[:, None] * color).sum(dim=0)
    return rgb, weights
```

## 面试追问链

- **Q：NeRF 如何表达 3D 场景？** → 用 MLP 把 3D 位置+视角映射到颜色与密度（隐式表示），沿光线积分渲染像素。
- **Q：为什么需要位置编码？** → MLP 倾向于学低频函数，位置编码把坐标升到高频，才能表达细节纹理。
- **Q：什么是体渲染的透射率 T？** → 光线传播到某点仍未碰撞（未被吸收）的概率，随累积密度指数衰减。
- **Q：Instant-NGP 为什么快？** → 用多分辨率哈希网格做特征编码、小型 MLP，大幅减少计算量，训练提速千倍。
- **Q：NeRF 和 3D Gaussian Splatting 区别？** → NeRF 是隐式、光线步进渲染（慢）；3DGS 是显式高斯图元 + 光栅化（快、实时），各有优势。

## 推荐学习资源

- [NeRF: Representing Scenes as Neural Radiance Fields (arXiv:2003.08934)](https://arxiv.org/abs/2003.08934)
- [Instant-NGP (arXiv:2201.05989)](https://arxiv.org/abs/2201.05989)
- [Mip-NeRF 360](https://arxiv.org/abs/2111.12077)

## 关联技能点

→ `gs`、`pointcloud`、`depth-est`、`cv-feature`、`digital-twin`、`sensor-sim`

