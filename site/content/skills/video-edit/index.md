+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "视频编辑"
skill_id = "video-edit"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:51"
version = 1
description = "视频编辑：文本引导编辑、视频修复、风格迁移的任务定义、保持时间一致的技术路线和评价方式。"
math = true
+++

# 视频编辑

> **等级**：进阶 ｜ **子领域**：多模态 ｜ **技能 ID**：`video-edit`

## 概念

视频编辑是在保留原视频时序结构的前提下修改内容。与图像编辑相比，难点在于逐帧独立处理会产生闪烁，所以方法都要在帧之间传递信息，保持时间一致性。

| 子任务 | 输入 | 修改目标 |
|---|---|---|
| 文本引导编辑 | 视频、文本指令 | 按指令改变内容或风格 |
| 视频修复 | 视频、遮罩 | 去水印、移除物体并补全背景 |
| 视频风格迁移 | 视频、风格参考 | 全片统一的艺术风格 |
| 视频到视频翻译 | 视频、领域条件 | 跨域转换 |

## 技术路线

```mermaid
flowchart LR
    V[输入视频] --> I[扩散模型反演<br/>得到每帧的噪声与中间特征]
    I --> P{保持时间一致的手段}
    P -- 特征传播 --> A[用光流把参考帧特征<br/>对齐到当前帧]
    P -- 注意力共享 --> B[跨帧共享注意力键值<br/>让各帧关注同一组内容]
    P -- Token 合并 --> C[按相似度合并相邻帧的冗余 Token]
    A --> D[编辑后的视频]
    B --> D
    C --> D
```

多数方法以预训练的图像或视频扩散模型为骨干，在潜空间中工作。编辑时先做反演，把真实视频映射回扩散过程的噪声与中间特征，再在去噪过程中注入编辑文本并加入跨帧约束。

**Token 合并**：把相邻帧的特征 Token 分为目标集与源集，计算余弦相似度

$$
s_{ij}=\frac{\mathbf{h}_i\cdot\mathbf{h}_j}{\lVert\mathbf{h}_i\rVert\,\lVert\mathbf{h}_j\rVert}
$$

合并最相似的 Token 对，既减少计算量，也让未编辑的区域在帧间保持一致。

**视频修复**（以 ProPainter 为例）：先补全被遮挡区域的光流，再在图像层面和特征层面沿光流传播相邻帧的内容，最后用带遮罩引导的稀疏视频 Transformer 细化结果。

## 评价

| 维度 | 关注点 | 常用做法 |
|---|---|---|
| 编辑效果 | 是否符合指令 | 与文本的 CLIP 相似度、人工评价 |
| 背景保持 | 未编辑区域是否不变 | 与原视频逐帧比较 PSNR、SSIM |
| 时间一致性 | 播放时是否闪烁 | 用光流对齐相邻帧后计算误差 |
| 感知质量 | 清晰度与伪影 | FVD、人工评价 |

## 参考来源

- [Diffusion Model-Based Video Editing: A Survey（arXiv 2407.07111）](https://arxiv.org/abs/2407.07111)
- [ProPainter: Improving Propagation and Transformer for Video Inpainting（arXiv 2309.03897）](https://arxiv.org/abs/2309.03897)
