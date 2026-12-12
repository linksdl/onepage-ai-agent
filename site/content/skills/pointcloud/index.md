+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "点云处理与学习"
skill_id = "pointcloud"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "PointNet 系与层级化变体、EdgeConv 动态图、Point Transformer 注意力、三维对比预训练、配准（ICP/NDT）、下采样与几何特征"
math = false
source = "sources/content/skills/pointcloud.md"
+++

# 点云处理与学习

> **等级**：进阶 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`pointcloud`

## 技能概述

PointNet 系与层级化变体、EdgeConv 动态图、Point Transformer 注意力、三维对比预训练、配准（ICP/NDT）、下采样与几何特征

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学计算机视觉 | 7-feature-notebook-checkpoint.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 特征检测-checkpoint.ipynb | IPYNB |
| LLMs-Re/Transformer专题.pdf | Transformer专题.pdf | PDF |
| LLMs/LLMs | 14-CRAMMING TRAINING A LANGUAGE MODEL ON A.pdf | PDF |
| LLMs/LLMs | 18-Training Compute-Optimal Large Language Models.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 2.1-大语言模型-transformer.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 24 3.4_MiniCPM-V.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 注意力机制知识点.md | MD |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/03-规划控制与预测/20250519-自动驾驶轨迹预测小班课（第一&二期）/自动驾驶轨迹预测小班课第一期/资料/003、【第一章轨迹预测基础模块】第一章轨迹预测基础模块.pdf`（sha `ec8b3abe2f90`）· 第25页

Input representation1
Scene context encoding with
local transformer encoder
2
• Vectorized representation
• PointNet (MLP + MaxPooling)
• Multi-head attention layer
• Local self-attention
• K-nearest neighbor algorithm
• Find k closest polylines for each
query polyline.
2 Transformer
2.1 MTR Encoder

### 来源：`PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok/Diffusion Policy算法与实战教程/PPT汇总/第四章/4-1.pdf`（sha `fe0fec80a7dd`）· 第18页

消融实验
• 3D表示对比：Oracle State≈Point Cloud(78.3)>RGB-D(34.7)>Image(40.7)>Depth(32.0)>Voxel(32.3)
• 点云编码器对比：DP3 Encoder(78.3)远超PointNet/++/PointNeXt/Transformer(<17)

