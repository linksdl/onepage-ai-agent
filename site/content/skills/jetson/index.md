+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Jetson"
skill_id = "jetson"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "JetPack 工具链、功耗与传感器驱动"
math = false
source = "sources/content/skills/jetson.md"
+++

# Jetson

> **等级**：进阶 ｜ **子领域**：机器人工具链 ｜ **技能 ID**：`jetson`

## 技能概述

JetPack 工具链、功耗与传感器驱动

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20241101-具身智能算法与实战课程-ok | 机器人基础——硬件组成及电机驱动.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/01-感知与融合/20230715-CUDA与TensorRT部署实战课程/9.CUDA与TensorRT部署实战课程（视频 答疑）/第1章、并行处理与GPU体系架构/1_第一章课件 并行处理、GPU体系架构与课程简介.pdf`（sha `181974884d54`）· 第15页

课程框架
Chapter 8~: (计划中…)
• ch.9   开源项目学习之 - tensorRT_Pro
• ch.10 开源项目学习之 - tensorrtx
• ch.11 开源项目学习之 – lightNet-TRT
• ch.12 详解TensorRT plugin
• ch.13 针对Point cloud的CUDA加速
• ch.14 TVM介绍
• ch.15 Edge device: Jetson Orin上部署以及高效使用DLA

### 来源：`AutoDrive/01-感知与融合/20230715-CUDA与TensorRT部署实战课程/9.CUDA与TensorRT部署实战课程（视频 答疑）/第3章、TensorRT基础入门/26_第三章课件.pdf`（sha `8db1634f481b`）· 第5页

什么是TensorRT
现在的大多数DL framework都可以通过TensorRT生成推理引擎，部署在硬件上
• 比较常见的组合：Pytorch -> ONNX -> TensorRT
• 目前自动驾驶的部署硬件大多都会采用NVIDIA
• DRIVE series
• Jetson series

### 来源：`AutoDrive/01-感知与融合/20230715-CUDA与TensorRT部署实战课程/9.CUDA与TensorRT部署实战课程（视频 答疑）/第3章、TensorRT基础入门/26_第三章课件.pdf`（sha `8db1634f481b`）· 第17页

TensorRT的优化意义
Deploy environment:NVIDIA Jetson series
(又要性能高，又要不那么热，那么很多地方就会把
视线集中在Jetson系列上)
NVIDIA Jetson AGX Xavier[1]
[1]Jetson AGX Xavier
[2]Jetson AGX Orin at GTC 2022
NVIDIA Jetson AGX Orin[2]

