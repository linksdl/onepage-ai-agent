+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "3D Gaussian Splatting"
skill_id = "gs"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "高斯泼溅光栅化、重建与编辑、实时渲染、动态 4D（时间轨迹/变形场/非刚体形变）、语言嵌入可查询语义（LangSplat 系）"
math = false
source = "sources/content/skills/gs.md"
+++

# 3D Gaussian Splatting

> **等级**：进阶 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`gs`

## 技能概述

高斯泼溅光栅化、重建与编辑、实时渲染、动态 4D（时间轨迹/变形场/非刚体形变）、语言嵌入可查询语义（LangSplat 系）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive/08-3D场景重建 | 2D Gaussian Splatting.pdf | PDF |
| AutoDrive/08-3D场景重建 | Street Gaussians.pdf | PDF |
| LLMs/llm-cookbook | 4. 向量数据库与词向量 Vectorstores and Embeddings.md | MD |
| LLMs/llm-cookbook | 3.嵌入 Embeddings.ipynb | IPYNB |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 2.4-NeRF_3DGS.pdf | PDF |
| AI Basics/动手学深度学习 | Uijlings 等。 - 2013 - Selective Search for Object Recognition.pdf | PDF |
| AI Basics/动手学深度学习 | He 等。 - 2016 - Identity Mappings in Deep Residual Networks.pdf | PDF |
| AutoDrive/03-规划控制与预测 | CMakeLists.txt | TXT |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Our method, 2DGS, (a) optimizes a set of 2D oriented disks to represent and reconstruct a complex real-world scene from multi-view RGB images.
- Authors’ Contact Information: Binbin Huang, huangbb@shanghaitech.
- ShanghaiTech University, Shanghai, China.
- Copyrights for third-party components of this work must be honored.
- For all other uses, contact the owner/author(s).
- Binbin Huang, Zehao Yu, Anpei Chen, Andreas Geiger, and Shenghua Gao.
- On the other hand, earlier works [Pfister et al.
- They are widely used in SLAM [Whelan et al.
- Subsequent advancements [Yifan et al.
- Gaussians is ignored.
- Comparison of 3DGS and 2DGS.
- NeRF developments have further enhanced its capabilities.
- Fridovich-Keil et al.
- Recently, 3D Gaussian Splatting (3DGS) [Kerbl et al.
- In contrast, recent neural approaches [Niemeyer et al.
- Further advancements [Oechsle et al.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
