+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模型量化"
skill_id = "quant"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "PTQ/QAT、INT8/INT4、GPTQ/AWQ/SmoothQuant/bitsandbytes 工具链"
math = false
source = "sources/content/skills/quant.md"
+++

# 模型量化

> **等级**：高阶 ｜ **子领域**：轻量化与压缩 ｜ **技能 ID**：`quant`

## 技能概述

PTQ/QAT、INT8/INT4、GPTQ/AWQ/SmoothQuant/bitsandbytes；BF16→FP8 显存梯度（Cosmos3-Nano 58→44GiB）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 83-自定义 CUDA 函数的轻量级包装器 —— bitsandbytes篇.pdf | PDF |
| AutoDrive/01-感知与融合 | 5.2 BEVFusion int8 量化实战.pdf | PDF |
| Learning/LLMs | 83-自定义 CUDA 函数的轻量级包装器 —— bitsandbytes篇.pdf | PDF |
| PhyAI-shenlan/21-CUDA入门与深度神经网络加速 | 39：【课件】TensorRT INT8量化加速.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/01-感知与融合/20240610-BEV模型部署全栈教程（3D检测+车道线+Occ）/18.BEV模型部署全栈教程(3D检测+车道线+Occ)/0. 资料/pdf/第五章/5.1 量化概念介绍.pdf`（sha `f45ba45ed8af`）· 第7页

自动驾驶之心
www.zdjszx.com
模型量化
什么是量化: 从高精度-------> 低精度！
在处理 8 位整数数据时， NVIDIA GPU 使用更快更便宜的 8 位 张量核 来计算卷积和矩阵乘法运算。这会产生更多的计算吞吐量，
这在计算受限的层上尤其有效。
将数据从内存移动到计算元素（在 NVIDIA GPU s 中的流式多处理器）需要时间和精力，而且还会产生热量。将激活和参数数据的
精度从 32 位浮点值降低到 8 位整数可导致 4 倍的数据缩减，从而 省电 并减少产生的热量。
有些层有带宽限制（内存有限）。这意味着它们的实现将大部分时间用于读写数据，因此减少它们的计算时间并不会减少它们的
总体运行时间。带宽限制层从减少的带宽需求中获益最大。
减少内存占用意味着模型需要更少的存储空间，参数更新更小，缓存利用率更高，等等。
训练后量化(PTQ: Post-training quantization) 在网络经过训练后得出比例因子。 TensorRT 为 PTQ 提供了一个工作流程，称为
校准(calibration)，当网络在代表性输入数据上执行时，它测量每个激活张量内的激活分布，然后使用该分布来估计张量的
尺度值。
量化感知训练(QAT: Quantization-aware training) 在训练期间计算比例因子。这允许训练过程补偿量化和去量化操作的影响。

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第六章 模型部署理论/大模型部署+L6+v2.1.pdf`（sha `17212618a3f5`）· 第17页

TGI详解：支持模型量化推理
p 模型量化
将训练好的深度神经网络的权值，激活值等从高精度转化成低精度的操作过程，例如将32位浮点数转化成8位整型数
int8，同时期望转换后的模型准确率与转化前相近。
作用：减少内存和存储占用，降低功耗，提升计算速度，减少带宽需求
ü 动态量化模型：bits-and-bytes, EETQ、fp8、fp4 等
ü 基于校验数据的模型量化：AWQ (w4a16)、GPTQ (w4a16)、Marlin、EXL2等
Float 32-bit: 1bit符号位 8bits指数位 23bits尾数                                                                                                                                                                                                                                          1e-38  — 3e38
Float 16-bit: 1bit符号位 5bits指数位 10bits尾数                                                            6e-8  — 65504 Int 8-bit: 1bit符号位 7bits数值位              -128 — 127
BFloat 16-bit: 1bit符号位 8bits指数位 7bits尾数                                                             1e-38  — 3e38 Int 4-bit: 1bit符号位 3bits数值位   -8 — 7

### 来源：`AutoDrive/01-感知与融合/20240610-BEV模型部署全栈教程（3D检测+车道线+Occ）/18.BEV模型部署全栈教程(3D检测+车道线+Occ)/0. 资料/pdf/第五章/5.1 量化概念介绍.pdf`（sha `f45ba45ed8af`）· 第8页

自动驾驶之心
www.zdjszx.com
模型量化--PTQ(训练后量化)
INT8校准就是一种权衡，
为了找到合适的缩放参数，
使得量化后的INT8数值能
更准确的表示出量化前的
FP32数值，并且又不能舍
弃太多远离零点的非噪声
参数
需要准备500张（TensorRT官方推荐）校准用的数据集；
使用校准数据集在FP32精度的网络下推理，并收集激活值的直方图；
不断调整阈值，并计算相对熵，得到最优解。
将校准集下得到的直方图划分成2048个Bins(官方推荐)
在[128,2048]范围内循环执行以下3-5步骤
将第i个bin后的所有数值累加到第i-1个bin上，并对前i个bins归一化，
作为P分布（真实分布）
对P量化得到Q并归一化
计算P与Q的相对熵
得到最小相对熵的i，阈值T=（i+0.5）*bin的宽度

### 来源：`AutoDrive/01-感知与融合/20240610-BEV模型部署全栈教程（3D检测+车道线+Occ）/18.BEV模型部署全栈教程(3D检测+车道线+Occ)/0. 资料/pdf/第五章/5.1 量化概念介绍.pdf`（sha `f45ba45ed8af`）· 第9页

自动驾驶之心
www.zdjszx.com
模型量化--QAT(量化感知训练)
QAT 背后的思想很简单：如果在训练阶段包含量化误差，就
可以提高量化模型的精度。它使网络能够适应量化的权值和
激活。
QAT方法都通过在训练图中插入假量化运算来模拟数
据和参数的量化，从而更改训练方案，以将量化误差
包含在训练损失中。这些操作被称为“假”，因为它
们对数据进行量化，但随后立即对数据进行去量化，
以便操作的计算保持浮点精度

### 来源：`PhyAI-shenlan/34-深蓝-机器人抓取与操作/ppt汇总/L3-2神经网络，2D和3D图像处理.pdf`（sha `44655da7cfb1`）· 第13页

回顾：2D 图像
p 推理流程
p 训练流程
p 部署流程
• 平台选择
• 模型量化
• OpenVINO
• TensorRT
• Libtorch
• ONNX Runtime
• MediaPipe
• TensorFlow Lite

