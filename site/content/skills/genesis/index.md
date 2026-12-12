+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Genesis 生成式物理仿真"
skill_id = "genesis"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "生成式物理仿真、并行速度与可微性"
math = false
source = "sources/content/skills/genesis.md"
+++

# Genesis 生成式物理仿真

> **等级**：进阶 ｜ **子领域**：仿真平台 ｜ **技能 ID**：`genesis`

## 技能概述

世界模型替代显式物理引擎（Cosmos3-H-Dreams 类）；并行速度与可微性

## 关键要点（联网核实）

Genesis（2024.12 由 CMU 等 20+ 机构开源，现名 Genesis World）是生成式通用物理引擎：统一多物理求解器（刚体/FEM/MPM/SPH/PBD/IPC 共享场景状态）、Nyx 照片级渲染 + Luisa 光线追踪、Quadrants 跨平台编译器（Python kernel→CUDA/ROCm/Metal/Vulkan）。仿真速度比 Isaac/MJX 快 10–80×，原生可微（MPM/Tool Solver），内置深度/IMU/LiDAR/触觉传感器。常与 RoboGen（自动任务/场景/监督生成）配合做大规模合成数据。

## 知识点拆解

- **世界模型替代显式物理引擎（Cosmos3-H-Dreams 类）**
- **并行速度与可微性**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「世界模型替代显式物理引擎（Cosmos3-H-Dreams 类）」的原理与适用场景？
- 能否说清「并行速度与可微性」的原理与适用场景？
