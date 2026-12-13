+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ONNX/TensorRT"
skill_id = "onnx-trt"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 11
description = "ONNX 导出转换与 TensorRT/TensorRT-LLM 引擎、OpenVINO、INT8 量化与部署优化，含转换流程、对比表、代码与面试追问链。"
math = false
+++

# onnx-trt

> **等级**：进阶 ｜ **子领域**：推理与部署 ｜ **技能 ID**：`onnx-trt`

## 技能概述

训练好的模型要落地，必须跨过"框架 → 部署引擎"这道坎。ONNX 作为中间表示把 PyTorch 等训练框架的模型导出为标准格式，再由 TensorRT（NVIDIA GPU）、OpenVINO（Intel CPU/GPU）等推理引擎做图优化、算子融合、精度量化，生成高性能推理引擎。这是推理部署链路的核心。

主线：**导出 ONNX → 图优化/算子融合 → 精度转换（FP16/INT8）→ 引擎构建 → 推理与调优**。

```mermaid
flowchart TD
    A[PyTorch 模型] --> B[导出 ONNX<br/>固定 shape / dynamic axes]
    B --> C[ONNX Simplifier 简化]
    C --> D{目标硬件}
    D -->|NVIDIA GPU| E[TensorRT 引擎<br/>层融合 + 精度校准]
    D -->|Intel| F[OpenVINO IR]
    D -->|LLM| G[TensorRT-LLM]
    E & F & G --> H[推理服务 + 性能调优]
```

## ONNX 导出要点

- **追踪 vs 脚本**：`torch.onnx.export` 用 observability，控制流会被固定；动态结构用 scripting 或动态轴。
- **dynamic_axes**：batch/序列长度设动态轴，避免多份引擎。
- **算子支持**：自定义算子需注册 symbolic；导出后用 onnx.checker 校验、onnxsim 简化。

## 推理引擎对比

| 引擎 | 硬件 | 特点 |
|---|---|---|
| TensorRT | NVIDIA GPU | 层融合、kernel 自动调优、INT8/FP16 |
| TensorRT-LLM | NVIDIA GPU | LLM 专用：KV cache、in-flight batching、量化 |
| OpenVINO | Intel CPU/iGPU/VPU | 跨平台、CPU 推理优化 |
| ONNX Runtime | 多平台 | 通用、易集成 |

## 精度量化

- **FP16**：几乎无损、吞吐翻倍。
- **INT8**：需要校准（calibration）确定量化范围，用代表性数据集统计激活分布；精度损失可控、吞吐再提升。
- **TensorRT INT8 校准**：Entropy/MinMax 校准方法，校准集要覆盖真实分布。

## 代码：PyTorch 导出 ONNX + TensorRT 推理骨架

```python
import torch
# 1. 导出 ONNX
dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy, 'model.onnx',
                  input_names=['input'], output_names=['output'],
                  dynamic_axes={'input': {0: 'batch'}},
                  opset_version=17)

# 2. TensorRT 构建引擎（用 trtexec 或 Python API）
# trtexec --onnx=model.onnx --saveEngine=model.plan --fp16 --int8 --calib=calib.cache

# 3. 推理
import tensorrt as trt
# ... 加载 plan、创建 context、copy 输入输出、execute ...
```

## 面试追问链

- **Q：为什么要导出 ONNX 而不是直接部署 PyTorch？** → ONNX 是标准中间表示，解耦训练框架；推理引擎能针对硬件做图优化和量化，性能远超原生 PyTorch。
- **Q：ONNX 动态轴的作用？** → 让同一引擎支持不同 batch/序列长度，避免为每种 shape 生成单独引擎。
- **Q：TensorRT 如何加速？** → 层融合（减少 kernel launch）、精度校准（INT8/FP16）、kernel 自动选择、显存优化。
- **Q：INT8 量化为什么需要校准集？** → 要统计激活值的分布范围来确定量化缩放因子；校准集需代表真实数据分布，否则精度损失大。
- **Q：TensorRT-LLM 相比通用 TensorRT 的特别之处？** → 针对 LLM 优化 KV cache 管理、in-flight batching、分页注意力与权重/激活量化，支持大模型高效服务。

<!-- course-full-migration:autodrive:CUDA与TensorRT部署实战课程-bc8c8258 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230715-CUDA与TensorRT部署实战课程 · 第三章

CHAPTER3
TENSORRT基础入门
主  讲:韩君
单 位:早稻田大学
公众号:自动驾驶之心

主要内容
1 TENSORRT简介
2 TENSORRT的应用场景
3 TENSORRT的模块
4
5 初步使用TENSORRT
导出ONNX以及修改ONNX的方法

TensorRT简介01
Goal: 理解TensorRT的工作流程,TensorRT的极限,以及其他DNN编译器

什么是TensorRT
“NVIDIA® TensorRTTM, an SDK for high-performance deep learning inference, includes a deep
learning inference optimizer and runtime that delivers low latency and high throughput for
inference applications.”
可以把它理解为一种针对NVIDIA GPU的一种优化编译器,以及其他开发工具
• 自动优化模型
• 寻找模型中可以并行处理的地方
• 针对当前部署的GPU框架,寻找最优的调度和并行策略
• 支持多框架输入
• ONNX
• Python/C++ API接口
• 可以方便在自己的程序中调用TensorRT API来实现推理

什么是TensorRT
现在的大多数DL framework都可以通过TensorRT生成推理引擎,部署在硬件上
• 比较常见的组合:Pytorch -> ONNX -> TensorRT
• 目前自动驾驶的部署硬件大多都会采用NVIDIA
• DRIVE series
• Jetson series

什么是TensorRT
(扩展)
很多厂商除了NVIDIA,也会有很多其他选择
[1]Qualcomm Software Architecture
Qualcomm[1]
(比较典型的Heterogeneous Architecture,这
里以Robotics举例,自动驾驶也差不多)

什么是TensorRT
(扩展)
很多厂商除了NVIDIA,也会有很多其他选择
[1]Detail of Hailo AI Edge Accelerator  Emerge
[2]Hailo-15 quad-core AI Vision processor delivers up to 20 TOPS for Smart Cameras
Hailo[1, 2]
(比较典型的小型Edge Device for DNN,有很多量化和调度的
技巧,针对自己的硬件而设计的Dataflow(*) Compiler很精妙)
(*)Dataflow中文叫做“数据流”,是一个很传统的概念。最近针
对DNN的硬件设计有偏向Dataflow的趋势。该兴趣的同学可以自
学一下。建议参考Hailo, Google TPU, MIT Eyeriss的paper

什么是TensorRT
(扩展)
很多厂商除了NVIDIA,也会有很多其他选择
Google TPU(*)
左上CPU, 左下GPU, 右上右下TPU
(*)Google的TPU也是属于dataflow architecture的一个例子。
TPU内部有一个on-chip memory叫做HBM(high-bindwidth
memory),当读取数据的时候,HBM里的数据会以queue的形
式放到MXU(Matrix Multiplication Unit)进行数据的流动以及
计算
[1]Introduction to Cloud TPU

什么是TensorRT
回归正题,有很多部署硬件但为什么NVIDIA和TensorRT一直都很火
• 整体硬件设计和编译技术很成熟
• BUG算比较少的那种
• 对量化的支持比较全面以及完善
• SDK很充足
• 可以参考的文档比较多
• 官方给的资源还是相当丰富的
• 给的SAMPLE也很适合学习
• Community很大
• 出现问题的时候有的问的
[1]NVIDIA Deep Learning TensorRT Documentation
But ...?
• 价格偏贵,当面向量产的时候价格是很需要重视的
• 过大的TOPS(*)是否真的就很好?
(*)TOPS:全称是Tera Operations per second。是衡量一个硬件
的计算力的常用指标。这个会在之后仔细讲。现阶段有个认识就好

TensorRT的工作流介绍
[1]NVIDIA TensorRT
训练好的模型转为
TensorRT可识别的模型
TensorRT逐个Layer进行分析并尝试各种优化策略
(量化、层融合、调度等等)
生成推理引擎,可以从
C++/Python程序中调用

TensorRT的一些限制
针对不支持的算子
• 看看不同TensorRT版本中是否有做了支持
• PyTorch: Facebook
• ONNX: Microsoft
• TensorRT: NVIDIA
• 修改PyTorch的算子选择,让它使用一些TensorRT支持的算子
• 自己写插件,内部实现自定义算子以及自定义cuda加速核函数
• 不使用onnx,自己创建parser直接调用TensorRT API逐层创建网络
• 比如darknet模型
不同TensorRT版本的优化策略是不一样的
• 比如说,对Transformer的优化和TensorRT 7和8跑出来的性能是不一样的
有时你预期TensorRT的优化和实际的优化是不一样的
• 比如说,你期望它使用Tensor core,但kernel autotuning之后TensorRT觉得使用Tensor core反
而会效率降低,结果给你分配CUDA core使用。因为内部需要做一些额外的处理
天生并行性差的layer,TensorRT也没有办法
• 1x1 conv这种layer,再怎么优化也没有7x7 conv并行效果好

TensorRT的一些限制
重点!!
TensorRT虽然很方便,但不要过分的依赖TensorRT给你的结果。你需要结合部署的
硬件特性,做一些Benchmark和Profiling,学习使用一些Profile tools去分析模型
的计算瓶颈在哪里,以及与分析你的预测优化策略和实际优化策略产生分歧的原因
在哪里。

TensorRT的应用场景02
Goal: 理解TensorRT在自动驾驶中的意义,自动驾驶在模型部署所关注的内容

TensorRT的优化意义
模型训练 (Training)
• 精度越高越好
• 把模型做的深一点,宽一点
• 使用丰富的Data augmentation
• 使用各种Training trick
模型部署 (Deploy)
• 以精度不变,或者精度掉点很小的情况下尽量压缩模型
• 减少计算量
• 减少memory access
• 提高计算密度

TensorRT的优化意义
[1]NVIDIA DGX System
[2]GeForce RTX 4090
Training environment
(训练时的GPU资源可以很丰富,多个GPU分
布式训练也都是完全Okay的)
Depoly environment
(我们不可能在一个自动驾驶车上放那么大的
服务器,并且太贵。所以选择一个小一点的)

TensorRT的优化意义
[1]GeForce RTX 4090
[2]bizon z5000
[3]Under the Hood of a Self-Driving Taxi, a Look at Computation and
Other Core Self-Driving Car Systems
Depoly environment[1, 2]
(我们得考虑GPU的散热,因为经常一不小心
就到了80~90°,所以优先考虑水冷)
自动驾驶车中的硬件设备[3]
(硬件设备多,如果是水冷的话对整个汽车的
安全性影响很大)

TensorRT的优化意义
Deploy environment:NVIDIA Jetson series
(又要性能高,又要不那么热,那么很多地方就会把
视线集中在Jetson系列上)
NVIDIA Jetson AGX Xavier[1]
[1]Jetson AGX Xavier
[2]Jetson AGX Orin at GTC 2022
NVIDIA Jetson AGX Orin[2]

自动驾驶中需要关注的实时性
Realtime性(实时性)
• 我们在部署模型是需要关注的一个很重要的指标
• 一般来说15 fps是一个底线 (高速公路上需要至少30fps)
• 100km/h = 28m/s
• 对于单个小型DNN,在计算资源限制的情况下想达到这个指标难度系数不高
• 模型可以做的很simple
• 但我们又得需要看的很远
• 比如说150m远的红绿灯,以及红绿灯下面的箭头和时间
• 比如说100m远的路标
• 不光是Perception,后期的Planning等等也需要时间

自动驾驶中需要关注的实时性
[1]自動運転におけるAIコンピューティング

自动驾驶中需要关注的实时性
But...
• 多任务
• 2D/3D 检测
• 车道线检测
• 图像分割
• 深度估计
• 多目标追踪
• BEV检测
• 光流预测
• 多传感器
• LiDAR
• Camera
• Radar
• 高分辨率输入图像
• Multi-camera
如果把这些所有的事情能够在几短时
间内做完并达到>10fps,甚至30fps,
是一个非常具有挑战性的事情

自动驾驶中需要关注的实时性
我们怎么做呢?工业界中有很多种方法,比如说:
Multi-task DNN in autonomous driving[1]
[1]Visual Perception for Self-Driving Cars! Part 5: Multi-Task Learning
[2]Accelerating metagenomic read classification on CUDA-enabled GPUs
Asynchronous processing in GPU[2]
再比如局部提高分辨率
优先处理局部区域等等

自动驾驶中需要关注的电力消耗
Main ECU (CPU + GPU) ~150W
Perception ECU (Object detection * 6) = ~90w
Perception ECU (Traffic light* 2) = ~20w
合计下来把所有的这些东西全部搭上只做最基本的优化的话大概~255w
[1]自動運転におけるAIコンピューティング 自动驾驶ECU方案举例 (camera: yolox, LiDAR: centetpoint)

自动驾驶中需要关注的电力消耗
[1]AI and ML Accelerator Survey and Trends
基本上我们需要的算力越大,消耗的电力越大。自动驾驶所需
要控制的电力一般来说需要控制在小于100w。自动驾驶也属
于Edge computing的一种,所以对电力消耗需要严格控制

自动驾驶中需要关注的电力消耗
[1]NVIDIA Jetson AGX Xavier Delivers 32 TeraOps for New Era of AI in Robotics
Peak performance
GPU: 22TOPS (DENSE INT8)
DLA0: 5TOPS (DENSE INT8)
DLA1: 5 TOPS (DENSE INT8)
Power consumption ~30W
NVIDIA Jetson AGX Xavier

自动驾驶中需要关注的电力消耗
[1]Delivering Server-Class Performance at the Edge with NVIDIA Jetson Orin
Peak performance
GPU: 170 TOPS (Sparse INT8), 85TOPS (DENSE INT8)
DLA0: 52.5 TOPS (Sparse INT8), 26.25TOPS (DENSE INT8)
DLA1: 52.5 TOPS (Sparse INT8), 26.25TOPS (DENSE INT8)
Power consumption ~60W
NVIDIA Jetson AGX Orin

自动驾驶中模型部署所关注的东西
重点!!
RealTime(实时性)
Power Consumption(消耗电力)
Long range Accuracy(远距离)

TensorRT的模块03
Goal: 简单理解TensorRT中每个优化策略,为什么可以做层融合,以及理解量化的意义

TensorRT的优化策略
[1]NVIDIA TensorRT
回顾一下
TensorRT的各类优化策略[1]

TensorRT的优化策略
Layer fusion
• 层融合
• Vertical layer fusion (垂直层融合)
• Horizontal layer fusion (水平层融合)
kernel function 1 kernel function 2 kernel function 3
kernel function 1 + 2 + 3
层融合可以减少启动kernel的开销与memory操作,从而提高效率
同时,有些计算可以通过层融合优化后,跟其他计算合并

TensorRT的优化策略
Layer fusion
• 层融合
• Vertical layer fusion (垂直层融合)
• 用的比较常见,针对conv + BN + ReLU进行融合
Convlution
kernel fuction
Batch Normalization
kernel function
ReLU
kernel function
Conv + BN + ReLU
kernel fuction
思考:为什么conv + BN + ReLU的计算时间和conv的计算时间差不多?
[1]TensorRT 3: Faster TensorFlow Inference and Volta Support
TensorRT vertical layer fusion[1]

TensorRT的优化策略
Layer fusion
• 层融合
• Horizontal layer fusion (水平层融合)
• 当模型中有水平方向上比较多的同类layer,会直接进行融合
1x1 conv
kernel fuction
1x1 conv
kernel function
1x1 conv
kernel function
1 x 1 conv * 3
kernel fuction
TensorRT horizontal layer fusion[1]
[1]TensorRT 3: Faster TensorFlow Inference and Volta Support

TensorRT的优化策略
回顾一下Batch Normalization的公式
μμBB = 1 BB �
ii=1
BB
xxii
σσBB 2 = 1 BB �
ii=1
BB
(xxii−μμBB)2 +  εε
�xxii = xxii −  μμBB
σσBB 2 +  εε
yyii =  γγ ∗ �xxii + ββ
μμBB:代表均值
σσBB 2:代表方差
εε:一个大于0的浮点数,用于防止分母为0
γγ:scaling,缩放因子
ββ:shift,偏移因子
上面这些数值在推理的时候可以提前计算出来

TensorRT的优化策略
convolution + batch normalization融合
μμBB = 1 BB �
ii=1
BB
xxii
σσBB 2 = 1 BB �
ii=1
BB
(xxii−μμBB)2 +  εε
�xxii = xxii −  μμBB
σσBB 2 +  εε
yyii =  γγ ∗ �xxii + ββ
展开 yyii =  γγ ∗ xxii −  μμBB
σσBB 2 +  εε + ββ xxii = ww ∗ xxii + bb 代入 yy = γγ ∗ ww ∗ xx + bb −  μμBB σσBB 2 +  εε + ββ

TensorRT的优化策略
convolution + batch normalization融合
yy = γγ ∗ ww ∗ xx + bb −  μμBB
σσBB 2 +  εε + ββ
yy = γγ ∗ ww
σσBB 2 +  εε ∗ xx + γγ σσBB 2 +  εε bb − μμBB + ββ
yy = ( γγ ∗ ww
σσBB 2 +  εε ) ∗ xx + ( γγ σσBB 2 +  εε bb − μμBB + ββ)
�ww = γγ ∗ ww
σσBB 2 +  εε
�bb = γγ
σσBB 2 +  εε bb − μμBB + ββ
定义 yy = �ww ∗ xx + �bb
这两个参数值可以提前计算出来

TensorRT的优化策略
convolution + batch normalization + ReLU 融合
yy = �ww ∗ xx + �bb
ReLU function[1]
(ReLU只是做一个截取>0的值,内部没有计算)
[1]What is ReLU and Sigmoid activation function?
TIPS:
最近的很多模型经常会有很多
种类的activation function,比如
GELU, Swish, Mish等等,这些激
活函数往往由于计算复杂很难
加速,可以尝试改成ReLU看看
精度的改变和性能的提升

TensorRT的优化策略
Kernel auto-tuning
• TensorRT内部对于同一个层使用各种不同kernel函数进行性能测试
• 比如对于FC层中的矩阵乘法,根据tile size有很多中kernel function
• (e.g. 32x32, 32x64, 64x64, 64x128, 128x128,针对不同硬件有不同策略)
[1]Matrix Multiplication Background User's Guide
[2]Understanding GPU Architecture: Inside a Volta SM
GPU的GEMM计算[1]
Volta architecture block diagram[2]
TIPS:
有时你的模型架构由于
计算密度不够高的原因,
在kernel auto tuning时
TensorRT认为没必要选
择tensor core而给你分
配CUDA core使用

TensorRT的优化策略
Quantization
• 量化
• 压缩模型的一个很重要的策略
• 将单精度类型(FP32)训练权重转变为半精度(FP16)或者整型(INT8, INT4)
[1]Achieving FP32 Accuracy for INT8 Inference Using Quantization
Aware Training with NVIDIA TensorRT
FP32 -> INT8的量化[1]

TensorRT的优化策略
Quantization
• 如何表示浮点数?(e.g. -6.650490625...)
• 很显然,我们用8bit是无法表达这种小数的
• IEEE 745 standard(*) 规定了一种表示浮点数(floating point)的方法
• 一个浮点数可以分为三个部分:
• sign
• expond (range)
• significant (fraction, precision)
sign
range
Precision
sign
(1 bit)
expond
(5 bit)
significant
(10 bit)
FP16
(*)IEEE 745 standard是IEEE于1985年制定的表示浮点数的一种规格

TensorRT的优化策略
Quantization
• 如何表示浮点数?(e.g. -6.650490625...)
sign
range
Precision
1 1 0 1 0 1 1 0 1 0 1 0 1 0 0 1
sign
(1 bit)
expond
(5 bit)
significant
(10 bit)
FP16
1
1 0 0 0 1
0 0 1 0 1 0 1 0 0 1
sign = −11 = −1
expond = 24 + 20 = 17
bias = 2kk−1 = 24 = 16
biased expoond = eexxeeeeeeee − bbbbbbbb = 1
significant = 2−1 + 2−3 + 2−5 + 2−7 + 2−10 = 0.6650390625
−1 � 0.6650390625 � 21 = −1.33078124
24 23 22 21 20
2−1 2−2 2−3 2−4 2−5 2−6 2−7 2−8 2−9 2−10

TensorRT的优化策略
Quantization
• 如何表示浮点数?
• 表示浮点数的方式有很多。
• FP32, TF32, BF16, FP16
• 所占用的bits越多,表示的精度越高,但随之而来的就是占用的
内存空间越大,计算时间越长
8 BITS 23BITS
8 BITS 10BITS
5 BITS 10 BITS
8 BITS 7 BITS
sign
range
Precision
FP32
TF32
BF16
FP16

TensorRT的优化策略
Quantization
• 量化
• 训练的时候,因为需要优先考虑精度而不需要太重视速度(*),所以会使用
FP32来表示权重和激活值
• 但部署的时候,我们需要想办法把FP32的数据尽量压缩,能够用16bits,
8bits,甚至4 bits来表示它们
• 这个过程被称作量化(Quantization)
8 BITS 23BITSFP32
7 BITSINT8
• 由于太过于重要,技巧很多,并且也是目前模型部署最优先考虑的策略,所
以下一章单独拿出来详细介绍。目前只需要知道量化是干什么的就okay了
(*)其实在Training的时候为了加快速度,也在使用量化的技巧。这个方
法被称作Mixed precision training(混合精度学习)。感兴趣的同学可以
阅读一下Baidu和NVIDIA发表在ICLR2018的”Mixed precision
training[1]”,很有意思
[1]Mixed precision training

导出ONNX,分析ONNX04
Goal: 学习PyTorch导出ONNX的方法,以及onnxsimplify的使用

执行一下我们的python程序
3.1-generate-onnx, 3.2-export-onnx
这两个我们今天一起看一下,熟悉导出onnx的步骤 执行结果的一部分展示

剖析onnx架构,理解ProtoBuf04
Goal: 学习ONNX的Proto架构,使用onnx.helper创建onnx修改onnx

执行一下我们的python程序
3.3-read-and-parse-onnx
一起学习onnx中ProtoBuf的框架,学习onnx的细节 执行结果的一部分展示

ONNX是什么?
ONNX是一种神经网络的格式,采用Protobuf(*)二进制形式进行序列化模型。
Protobuf会根据用于定义的数据结构来进行序列化存储
同理,我们可以根据官方提供的数据结构信息,去修改或者创建onnx
(*)Protobuf: 全称叫做Protocal Buffer。是Google提出来的
一套表示和序列化数据的机制
[1]The Essential Protobuf Guide for Python
Protobuf的编译以及序列化流程

onnx中的各类Proto
onnx的各类proto的定义需要看官方文档 (https://github.com/onnx/onnx/tree/main)
这里面的onnx/onnx.in.proto定义了所有onnx的Proto
有关onnx的IR(intermediate representation)信息,看这里(https://github.com/onnx/onnx/blob/main/docs/IR.md)

理解onnx中的ValueInfoProto
一般用来定义网络的input/output
(会根据input/output的type来附加属性)

一般用来定义一个权重,比如conv的w和b
(dims是repeated类型,意味着是数组)
(raw_data是bytes类型)
理解onnx中的TensorProto

理解onnx中的NodeProto
一般用来定义一个计算节点,比如conv, linear
(input是repeated类型,意味着是数组)
(output是repeated类型,意味着是数组)
(attribute有一个自己的Proto)
(op_type需要严格根据onnx所提供的Operators写)
https://github.com/onnx/onnx/blob/main/docs/Operators.md

理解onnx中的AttributeProto
一般用来定义一个node的属性。比如说kernel size
(
比较常见的方式就是把(key, value)传入Proto,之后
name = key
i         = value
)

理解onnx中的GraphProto
一般用来定义一个网络。包括
• input/output
• initializer(*)
• node
(node是repeated,所以是数组)
(initializer是repeated,所以是数组)
(input/output是repeated,所以是数组)
(*)initializer: 在onnx中一般表示权重信息。我们可以在
netron看到

理解onnx中的ModelProto
一般用来定义模型的全局信息,比如opset
(graph并不是repeated,所以一个model对应一个graph)

根据onnx中的Proto信息,创建onnx
onnx提供了一些很方便的api来创建onnx
onnx.helper.make_tensor
onnx.helper.make_tensor_value_info
onnx.helper.make_attribute
onnx.helper.make_node
onnx.helper.make_graph
onnx.helper.make_model

根据onnx中的Proto信息,读取onnx
只要知道Proto的数据结构,我们就可以parse整
个onnx,或者获取特定点的信息

根据onnx中的Proto信息,修改onnx
虽然onnx官方提供了而一些pythonAPI来修改onnx,但是我这里推荐大家使用TensorRT下的onnxsurgeon
详细请看后面的小节

onnx注册算子的方法04
Goal: 学习pytorch导出onnx不成功的时候如何解决(without plugin篇)

执行一下我们的python程序
3.4-export-unsupported-node
一起学习onnx中ProtoBuf的框架,学习onnx的细节 执行结果的一部分展示

转换swin-tiny时候出现的不兼容op的例子
先使用opset9看看是否可以导出
使用opset12依然会出现问题
swin/models/swin_transformer.py

当出现导出onnx不成功的时候,我们需要考虑的事情
难易度从第到高:
• 修改opset的版本
• 查看不支持的算子在新的opset中是否被支持
• 如果不考虑自己搭建plugin的话,也需要看看onnx-trt中这个算子是否被支持(*)
• 替换pytorch中的算子组合
• 把某些计算替换成onnx可以识别的
• 在pytorch登记onnx中某些算子
• 有可能onnx中有支持,但没有被登记
• 直接修改onnx,创建plugin
• 使用onnx-surgeon
• 一般是用在加速某些算子上使用
(*)注意:因为onnx是一种图结构表示,并不包含各
个算子的实现。除非我们是要在onnx-runtime上测试,
否则我们更看重onnx-trt中这个算子的支持情况

unsupported asinh算子
src/sample_asinh.py
(出现导出问题,我们先去寻找官方文档)

unsupported asinh算子
https://github.com/onnx/onnx/blob/main/docs/Operators.md
这里我们可以看到asinh算子在opset9(*)这个版本已经开始支持了。
那我们换一下opset试一下
(*)opset: operator sets。可以理解为每个onnx版本所
支持的算子集合。一般来说越大越多

unsupported asinh算子
(*)opset: operator sets。可以理解为每个onnx版本所
支持的算子集合。一般来说越大越多
torch/onnx/symbolic_opset9.py
(很遗憾,虽然onnx支持asinh,但是pytorch2onnx没
有建立起桥梁)

unsupported asinh算子
torch/onnx/symbolic_opset9.py
但我们可以从这里面知道pytorch中的各个op是如
何登记的(register)
aten::xxx
• c++的一个namespace,pytorch的很多算子的底层都是在aten这个
命名空间下进行以c++进行实现的
onnx_symblic
• 负责绑定
• 绑定pytorch中的算子与aten命名空间下的算子的一一对应

unsupported asinh算子
那么我们就可以按照类似的方法去自己创建这个联系
• 创建symbolic符号函数,从而创建一个onnx operator
• 注册这个onnx operator,并让它与底层的aten中的asinh实现绑定
(注意:symbolic符号函数中的参数,需要严格遵循pytorch中的定义)

unsupported asinh算子
成功导出asinh,并可以使用onnxruntime进行验证
onnxruntime的验证。很简单

unsupported deformable conv算子

onnx-graph-surgeon04
Goal: 学习使用onnx-surgeon,比较与onnx.helper的区别,学习快速修改onnx以及替换算子
/创建算子的技巧

执行一下我们的python程序
3.5-onnxsurgeon
学习使用onnxsurgeon来创建/修改onnx
执行结果的一部分展示

onnx-graph-surgeon
创建/修改onnx的工具。在TensorRT/tools中可以安装
• 更加方便的添加/修改onnx节点
• 更加方便的修改子图
• 更加方便的替换算子
• (底层一般是用的onnx.helper,但是给做了一些封装)
将min-max替换成clip算子
(clip算子在onnx中有支持,所以直接替换)
将一系列复杂的LayerNorm计算替换成一个LN算子
(TensorRT 8.6以前的做法)

onnx-surgeon vs onnx.hepler
onnx ProtoBuf中的IR表示
onnx graph surgeon中的IR表示
• gs帮助我们隐藏了很多信息
• node的属性以前使用AttributeProto保存,
但是gs中统一用dict来保存

onnx-surgeon vs onnx.hepler
使用原生的onnx.hepler创建onnx 使用原生的gs创建onnx

onnx-surgeon vs onnx.hepler
gs可以自定义一些函数去创建onnx,使整个onnx的创建更加方便
类似于onnx中symbolic符号函数来注册算子一样
我们完全可以自己创建一些算子在这里使用

onnx-surgeon vs onnx.hepler
gs可以方便我们把整个网络中的一些子图给“挖”出来,以此来分析细节
(一般配合polygraphy(*)使用,去寻找量化掉精度严重的子图)
(*)polygraphy是TensorRT用来分析模型的一个
非常非常重要的一个软件,会在后面的章节
详细展开讲

onnx-surgeon vs onnx.hepler
gs中最重要的一个特点,在于我们可以使用gs来替换算子或者创建算子
(这个会直接跟后面的TensorRT plugin绑定,实现算子的加速或者不兼容算子的实现)
onnx修改前(左),onnx修改后(右)

快速分析开源代码
并导出onnx
04
Goal: 以Swin Transformer为例学习快速导出onnx并分析onnx的方法

执行一下我们的python程序
3.6-export-onnx-from-oss
(快速分析开源代码)
执行结果的一部分展示

转换swin-tiny时候出现的不兼容op的解决方案
先使用opset9看看是否可以导出
使用opset12依然会出现问题
swin/models/swin_transformer.py

转换swin-tiny时候出现的不兼容op的解决方案
https://github.com/onnx/onnx/blob/main/docs/Operators.md
https://pytorch.org/docs/stable/generated/torch.roll.html

转换swin-tiny时候出现的不兼容op的解决方案
https://github.com/pytorch/pytorch/blob/main/torch/onnx/symbolic_opset12.py

转换swin-tiny时候出现的不兼容op的解决方案
因为是opset的问题,所以我们在这里面找 添加pytorch2onnx的roll算子实现

swin-tiny的onnx分析
成功通过
opset9即便把Roll的问题解决还会出现其他算子不
兼容问题,所以直接在opset12上进行解决
swin的window shift部分 swin的attention部分 swin的LN部分

onnxsim对LN的简化
onnxsim对attention的简化
swin-tiny的onnx分析

根据onnx中的Proto信息,修改onnx
LN和BN的计算其实是差不多的
• 两者都是在做normalization,只不过是在不同的维度上
step1: mean和std的计算
step2: normalization
step3: 创建一个可以学习的mean和var,最后在接一个激
活函数
总结下来
Transformer的LN处理
LN所需要的计算时间
計算時間大概是165 us、主要卡在了reshape和pointwise上了
NHWC2NCHW
(一般会在conv自动后加一个)
CopyPackedKernel
(1x96x32x32 -> 1x96x1024)
LN的整体流程图
generatedNativePointwise
generatedNativePointwise

根据onnx中的Proto信息,修改onnx
https://github.com/onnx/onnx/blob/main/docs/Operators.md
https://github.com/onnx/onnx-tensorrt/blob/main/docs/Changelog.md

成功导出onnx
开头,中间,结尾部分的onnx展示

TensorRT导出
导出了onnx不是重点。我们需要将这些onnx导出为TensorRT模型,并查看性能。我们有几种方式导出
• trtexec命令行 (快速测试推理引擎)
• TensorRT python API (大量的单元测试)
• TensorRT C++ API (结合其他的前处理后处理进行底层部署)

使用trtexec05
Goal: 学习使用trtexec,以及通过trtexec的日志理解TensorRT内部所做的优化

执行一下我们的shell脚本
3.7-学习如何使用trtexec 执行结果的一部分展示

trtexec
是TensorRT中的一个非常好用的快速生成trt推理引擎的工具。便于我们不使用API快速查看推理引擎的加
速效果,以及TensorRT优化后的模型架构

trtexec
trtexec提供的参数非常的多。我这里做了一些几个脚本在tools/目录下,方便大家使用
tools/build.sh

trtexec
trtexec提供的参数非常的多。我这里做了一些几个脚本在tools/目录下,方便大家使用
tools/infer.sh

trtexec
trtexec提供的参数非常的多。我这里做了一些几个脚本在tools/目录下,方便大家使用
tools/profile.sh

trtexec
trtexec的参数一览,大家去阅读一下TensorRT官方文档。链接如下
https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#trtexec
trtexec可以配合nsys一起使用进行profile分析

<!-- course-full-migration:autodrive:CUDA与TensorRT部署实战课程-ad8a96c8 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230715-CUDA与TensorRT部署实战课程 · 第四章

CHAPTER4
TENSORRT模型部署优化
主  讲:韩君
单 位:早稻田大学
公众号:自动驾驶之心

主要内容
1 模型部署基础知识
2 模型部署的几大误区
3 模型量化
4 模型剪枝
5 层融合

模型部署的
基础知识01
Goal: 理解FLOPS和TOPS是什么,CPU/GPU中的计算FLOPS/TOPS的公式,
以及CUDA Core和Tensor Core的区别

FLOPS
FLOPS:
(Floating point number operations per second)(*)
• 指的是一秒钟可以处理的浮动小数点运算的次数
• 衡量计算机硬件性能、计算能力的一个单位
各种FLOPS 全称 量级
MFLOPS Mega FLOPS 106 FLOPS
GFLOPS Giga FLOPS 109 FLOPS
TFLOPS Tera FLOPS 1012 FLOPS
PFLOPS Peta FLOPS 1015 FLOPS
常见的FLOPS
(*)FLOPS也可以写作FLOP/s,是一个意思。但千万不能写成FLOPs

TOPS
TOPS:
(Tera operations per second)
• 指的是一秒钟可以处理的整型运算的次数
• 衡量计算机硬件性能、计算能力的一个单位
[1]AI Chips: A100 GPU with Nvidia Ampere architecture
NVIDIA Ampere架构的TESLA A100的性能[1]

[1]High performance computer TOP 10 in JUNE 2022
[2]A Massively Parallel Processor: the GPU
HPC历年的排名[1]
CPU与GPU在FLOPS上的性能比[2]
HPC的排行,CPU/GPU比较

FLOPs
FLOPs:
(Floating point number operations)
是衡量模型大小的一个指标,大家在CVPR的paper或者Github里经常能够看到
的就是这个信息
[1]Github: Swin Transformer
[2]EfficientNetV2: Smaller Models and Faster Training
Swin Transformer中的FLOPs[1]
EfficientNetV2中的FLOPs[2]

FLOPS是如何计算的
跟FLOPS有关的概念
• Core数量
• 时钟频率
• 每个时钟周期可以处理的FLOPS
FLOPS = 频率 * core数量 * 每个时钟周期可以处理的FLOPS
比如说:
Intel i7 Haswell架构 (8核,频率3.0GHz)。
那么它的FLOPS在双精度的时候就是:
3.0 * 10^9 Hz * 8 core * 16 FLOPS/clk = 0.38 TFLOPS
那么它的FLOPS在单精度的时候就是:
3.0 * 10^9 Hz * 8 core * 32 FLOPS/clk = 0.76 TFLOPS
思考一下: 这个16 FLOPS/clk是怎么算的?

Intel i7 Haswell架构
[1]Intel Processor Architecture
有两个FMA,以及支持AVX-256指令集
Intel Haswell计算单元架构图[1]

FMA计算
D = A * B + C
A B
C*
+
D
A B C
FMA
D
没有FMA,乘法加法分开算
计算D = A * B + C需要两个时钟周期
有FMA,乘法加法一起算
计算D = A * B + C需要一个时钟周期
Fused Multiply Accumulation

AVX-256指令集
[2]What is SSE and AVX?
AVX-256的数据类型[2]
AVX-256的SIMD操作[2]

FLOPS是如何计算的
Intel i7 Haswell架构 (8核,频率3.0GHz)。
那么它的FLOPS在双精度的时候就是:
3.0 * 10^9 Hz * 8 core * 16 FLOPS/clk = 0.38 TFLOPS
16 FLOPS/clk
2 FMA * 4个FP64的SIMD运算 * 2 乘加融合= 16 FLOPS/clk
Intel i7 Haswell架构 (8核,频率3.0GHz)。
那么它的FLOPS在单精度的时候就是:
3.0 * 10^9 Hz * 8 core * 32 FLOPS/clk = 0.76 TFLOPS
32 FLOPS/clk
2 FMA * 8个FP32的SIMD运算 * 2 乘加融合= 32 FLOPS/clk

FLOPS在GPU中是如何计算的?
跟CPU不同的地方
• 没有AVX这种东西
• 但是有大量的core来提高吞吐量
• 有Tensor Core来优化矩阵运算
[1]深度了解 NVIDIA Ampere 架构
NVIDIA TESLA A100, Ampere Architecture, 一共108个SM[1]

Ampere SM Architecture
一个SM里面有
• 64个处理INT32的CUDA Core
• 64个处理FP32的CUDA Core
• 32个处理FP64的CUDA Core
• 4个处理矩阵计算的的Tensor Core
[1]AI Chips: A100 GPU with Nvidia Ampere architecture
FP64 FP32 TF32 FP16 INT8 INT4 INT1
CUDA
Core 32 64 - 256 256 - -
Tensor
Core 64 512 1024 2048 4096 16484
每一种精度在一个SM中,一个clk可以完成
的计算数量
思考一下: 这些值是怎么算出来的?
Ampere SM Block diagram[1]

[1]深度了解 NVIDIA Ampere 架构
Ampere架构的各个精度的Throughput[1]
Ampere SM Architecture 思考一下: 这些值是怎么算出来的?

Ampere SM Architecture
[1]AI Chips: A100 GPU with Nvidia Ampere architecture
FP64 FP32 TF32 FP16 INT8 INT4 INT1
CUDA
Core 32 64 - 256 256 - -
Tensor
Core 64 512 1024 2048 4096 16484
使用CUDA Core的FP64最好理解
一共32个计算FP64的CUDA Core,每一个clk计算一个FP64
• 频率:1.41 GHz
• SM数量:108
• 一个SM中计算FP32的CUDA core的数量: 32
• 一个CUDA core一个时钟周期可以处理的FP64: 1
• 乘加 : 2
Throughput = 1.41 GHz * 108 * 32 * 1* 2 = 9.7 TFLOPS
Ampere SM Block diagram[1]

Ampere SM Architecture
[1]AI Chips: A100 GPU with Nvidia Ampere architecture
FP64 FP32 TF32 FP16 INT8 INT4 INT1
CUDA
Core 32 64 - 256 256 - -
Tensor
Core 64 512 1024 2048 4096 16484
使用CUDA Core的FP32跟FP64差不多
一共64个计算FP32的CUDA Core,每一个clk计算一个FP32
• 频率:1.41 GHz
• SM数量:108
• 一个SM中计算FP32的CUDA core的数量: 64
• 一个CUDA core一个时钟周期可以处理的FP32: 1
• 乘加 : 2
Throughput = 1.41 GHz * 108 * 64 * 1* 2 = 19.4 TFLOPS
Ampere SM Block diagram[1]

Ampere SM Architecture
[1]AI Chips: A100 GPU with Nvidia Ampere architecture
FP64 FP32 TF32 FP16 INT8 INT4 INT1
CUDA
Core 32 64 - 256 256 - -
Tensor
Core 64 512 1024 2048 4096 16484
Ampere中没有专门针对FP16的CUDA core,而是将FP32的CUDA
Core和FP64的CUDA Core一起使用来计算FP16。我们苟且说一个
SM中计算FP16的CUDA core的数量是: 256 ( = 32 * 2 + 16 * 4 )
• 频率:1.41 GHz
• SM数量:108
• 一个SM中计算FP16的CUDA core的数量: 256
• 一个CUDA core一个时钟周期可以处理的FP16: 1
• 乘加 : 2
Throughput = 1.41 GHz * 108 * 256 * 1 * 2 = 78 TFLOPS
Ampere SM Block diagram[1]

Ampere SM Architecture
[1]AI Chips: A100 GPU with Nvidia Ampere architecture
FP64 FP32 TF32 FP16 INT8 INT4 INT1
CUDA
Core 32 64 - 256 256 - -
Tensor
Core 64 512 1024 2048 4096 16484
Ampere中没有专门针对INT8的CUDA core,而是用INT32的CUDA
Core计算INT8。我们苟且说一个SM中计算INT8的CUDA core的数量
是: 256 ( = 64 * 4 )
• 频率:1.41 GHz
• SM数量:108
• 一个SM中计算INT8的CUDA core的数量: 256
• 一个CUDA core一个时钟周期可以处理的INT8: 1
• 乘加 : 2
Throughput = 1.41 GHz * 108 * 256 * 1 * 2 = 78 TOPS
Ampere SM Block diagram[1]

Ampere SM Architecture
[1]AI Chips: A100 GPU with Nvidia Ampere architecture
FP64 FP32 TF32 FP16 INT8 INT4 INT1
CUDA
Core 32 64 - 256 256 - -
Tensor
Core 64 512 1024 2048 4096 16484
我们来分析Tensor Core
Ampere架构使用的是第三代Tensor Core,可以一个clk完成一个
1024 ( = 256 * 4)个FP16运算。准确来说是4x8的矩阵与8x8的矩阵的
FMA
• 频率:1.41 GHz
• SM数量:108
• 一个SM中计算FP16的Tensor core的数量: 4
• 一个Tensor core一个时钟周期可以处理的FP16: 256
• 乘加 : 2
Throughput = 1.41 GHz * 108 * 4 * 256 * 2 = 312 TFLOPS
Ampere SM Block diagram[1]

CUDA Core vs Tensor Core
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用一个CUDA Core
计算 C = A * B

CUDA Core vs Tensor Core
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用一个CUDA Core
计算 C = A * B

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
b(0,0)
b(1,0)
b(2,0)
b(3,0)
b(4,0)
b(5,0)
b(6,0)
b(7,0)
c(0,0)
c(0, 0)
= a(0, 0) * b (0, 0)
+ a(0, 1) * b (1, 0)
+ a(0, 2) * b (2, 0)
+ a(0, 3) * b (3, 0)
+ a(0, 4) * b (4, 0)
+ a(0, 5) * b (5, 0)
+ a(0, 6) * b (6, 0)
+ a(0, 7) * b (7, 0)
CUDA Core vs Tensor Core
如果使用CUDA Core的话,
需要8次FMA,所以需要8
个clk才可以完成一个c(0,0)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用一个CUDA Core
计算 C = A * B

CUDA Core vs Tensor Core
要完成4 x 8与 8x 4 的计算,
需要 8 * 16 = 128个clk才
可以完成
当然,如果我们有16个
CUDA core的话,这些计
算并行,实际上是8个clk。
为了与Tensor Core比较,
这里只用一个CUDA Core
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用一个CUDA Core
计算 C = A * B

CUDA Core vs Tensor Core
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用1st Gen. Tensor Core
计算 C = A * B

CUDA Core vs Tensor Core
A(4 x 8)
B(8 x 4)
C(4 x 4)
[1]Programming Tensor Cores in CUDA 9
Tensor Core的矩阵运算处理[1]
Tensor Core不是1个1个的
对FP16进行处理,而是4x4
个FP16一起处理
第一个clk先做A和B的前半段,
结果先存着
使用1st Gen. Tensor Core
计算 C = A * B

CUDA Core vs Tensor Core
A(4 x 8)
B(8 x 4)
C(4 x 4)
Tensor Core的矩阵运算处理[1]
第二个clk再处理A和B的后半
段,最后和前半段结果做个累
加,完成计算。所以说Tensor
Core处理4x8*8x4的计算只需
要1 + 1 = 2个clk
[1]Programming Tensor Cores in CUDA 9
使用1st Gen. Tensor Core
计算 C = A * B

CUDA Core vs Tensor Core
A(4 x 8)
C(4 x 8)
B(8 x 8)
现在的Ampere架构中的Tensor Core
已经是3rd Gen.了,可以1clk处理4x8
* 8x8的操作,也就是说1clk可以处理
256个FP16

CUDA Core vs Tensor Core
CUDA Core vs Tensor Core[1]
[1]YouTube: About NVIDIA Tensor Core

Ampere SM Architecture
[1]AI Chips: A100 GPU with Nvidia Ampere architecture
FP64 FP32 TF32 FP16 INT8 INT4 INT1
CUDA
Core 32 64 - 256 256 - -
Tensor
Core 64 512 1024 2048 4096 16484
我们来分析Tensor Core
Ampere架构使用的是第三代Tensor Core,可以一个clk完成一个
1024 ( = 256 * 4)个FP16运算。准确来说是4x8的矩阵与8x8的矩阵的
FMA
• 频率:1.41 GHz
• SM数量:108
• 一个SM中计算FP16的Tensor core的数量: 4
• 一个Tensor core一个时钟周期可以处理的FP16: 256
• 乘加 : 2
Throughput = 1.41 GHz * 108 * 4 * 256 * 2 = 312 TFLOPS
Ampere SM Block diagram[1]

Ampere SM Architecture
[1]AI Chips: A100 GPU with Nvidia Ampere architecture
FP64 FP32 TF32 FP16 INT8 INT4 INT1
CUDA
Core 32 64 - 256 256 - -
Tensor
Core 64 512 1024 2048 4096 16484
我们来分析Tensor Core
Ampere架构使用的是第三代Tensor Core,可以一个clk完成一个
2048 ( = 256 * 2 * 4)个INT8运算。准确来说是4x8的矩阵与8x8的矩
阵的FMA
• 频率:1.41 GHz
• SM数量:108
• 一个SM中计算INT8的Tensor core的数量: 4
• 一个Tensor core一个时钟周期可以处理的INT8: 512
• 乘加 : 2
Throughput = 1.41 GHz * 108 * 4 * 512 * 2 = 624 TOPS
Ampere SM Block diagram[1]

3rd generation Tensor Core
[1]深度了解 NVIDIA Ampere 架构
Volta架构Tensor Core (1st  Gen.)
与Ampere架构的Tensor Core(3rd Gen.)[1]
Ampere架构的各个精度的Throughput[1]

Roofline model01
Goal: 理解什么叫做Roofline model, memory bound, compute bound,
以及各个layer的计算密度的分类

一个衡量计算机软件/硬件性能的一个分析模型。是David Patterson带领的UC
Berkerley的团队与2008年发表的paper中提出的概念。对今后大家使用
TensorRT部署模型分析性能是很有帮助
[1]Roofline: An Insightful Visual Performance Model
for Floating-Point Programs and Multicore Architectures
不同的AMD架构的计算峰值、计算密度、带宽分析(左Opteron X2, 右Opteron X4)[1]
Roofline model

Roofline model
为什么需要学习Roofline model?
• 分析3x3 conv, 5x5 conv, 7x7 conv, 9x9 conv, 11x11 conv的计算效率
• 1x1 conv的计算效率
• depthwise conv的计算效率
• 分析目前计算的瓶颈(bottleneck)
• 分析模型的可以优化的上限
• ....

回顾一下
• 计算量
• 计算峰值
• 参数量
• 访存量
• 带宽

回顾一下
• 计算量
• 计算峰值
• 参数量
• 访存量
• 带宽
[1]Github: Swin Transformer
Swin Transformer中的FLOPs[1]
单位是FLOPs,表示模型中有多
少个floating point operations。
是衡量模型大小的标准

回顾一下
• 计算量
• 计算峰值
• 参数量
• 访存量
• 带宽
[1]AI Chips: A100 GPU with Nvidia Ampere architecture
NVIDIA Ampere架构的TESLA A100的性能[1]
单位是FLOPS (也可以是FLOP/s),
表示计算机每秒可以执行的
floating point operations。是衡
量计算机性能的标准

回顾一下
• 计算量
• 计算峰值
• 参数量
• 访存量
• 带宽
Swin Transformer中的FLOPs[1]
单位是Byte,表示模型中所有
的weights(主要在conv和FC中)
的量。是衡量模型大小的标准

回顾一下
• 计算量
• 计算峰值
• 参数量
• 访存量
• 带宽
单位是Byte,表示模型中某一个
算子,或者某一层layer进行计算
时需要与memory产生read/write
的量。是分析模型中某些计算的
计算效率的标准之一
input tensor: 5x5x3 kernel : 3x3x3, 2 output tensor: 3x3x2
所需要的访存量:
(3x3x3x2 + 3x3x2) * 4 = 588 Byte = 0.12 KB
陷阱:参数量和访存量的单位都是
byte,但不一样。conv的参数量就是
weight的大小,跟input/ouput无关。
transformer的参数会根据输入tensor
大小改变而改变

回顾一下
• 计算量
• 计算峰值
• 参数量
• 访存量
• 带宽
单位是Byte/s,全称是memory bindwidth,
表示的是单位时间内可以传输的数据量的
多少。是衡量计算机硬件memor性能的一
个标准
非常重要,但最容易被忽略的点
大家经常听到的
DDR/DDR2/DDR3/DDR4/GDDR表示的是这个
[1]A Multi-GPU Parallel Algorithm in Hypersonic Flow Computations
CPU和GPU在带宽上的比较(2002~2018)
普遍上GPU的带宽要比CPU高[1]

回顾一下
• 计算量
• 计算峰值
• 参数量
• 访存量
• 带宽
带宽跟以下因素有关:
• memory clock (GHz)
• memory bus width (Byte)
• memory channel
memory clock
(表示的是单位时间内可以read/write的
频率(Hz),一般以GHz为基本单位)
memory bus width
(如同字面意思,表示的是可以同时读写
的数据多少。单位是Byte)
memory channel
(表示的是通道数量,越多越好)

回顾一下
• 计算量
• 计算峰值
• 参数量
• 访存量
• 带宽
举例
• Intel Xeon Gold 6000 (server)
• memory: DDR4-2666
• memory clock: 2666 MHz
• memory bus width: 8 Bytes
• memory channel: 6
• => memory bindwidth = 2666 MHz * 8 Bytes * 6 = 128GB/s
• Intel Core i7-8700 (desktop/laptop)
• memory: DDR4-2666
• memory clock: 2666 MHz
• memory bus width: 8 Bytes
• memory channel: 2
• => memory bindwidth = 2666 MHz * 8 Bytes * 2 = 42GB/s

回顾一下
• 计算量
• 计算峰值
• 参数量
• 访存量
• 带宽
举例
• NVIDIA Quadro RTX 6000
• memory: GDDR6
• memory clock: 1750 MHz
• memory clock effective: 1750 MHz * 8  = 14Gbps
• memory interface width: 48 Bytes (384 bits)
• => memory bindwidth = 14 Gbps * 48 Bytes * 1 = 672GB/s
• NVIDIA Tesla V100
• memory: HBM2
• memory clock: 877 MHz
• memory interface width: 512 Bytes (4096 bits)
• => memory bindwidth = 877 MHz * 512 Bytes * 2 = 898GB/s

Roofline model
单位是FLOPs/Byte,表示的是传送单位数
据可以进行的浮点运算数。
计算密度 = 计算量 访存量
Operational intensity (计算密度)
硬件峰值
(FLOPS)
计算密度
(FLOPs/Byte)
带宽
(Byte/s)
性能未饱和区间 性能饱和区间
这个图说明,我们可以通过提高计
算密度,让我们的硬件尽量处于饱
和状态,从而提高计算效率

3080 Ampere架构
• Core种类与数量
• 8704 CUDA cores
• 272 Tensor cores
• 68 SMs
• 计算峰值
• (FP32) 29.8 TFLOPS
• (FP16) 119 TFLOPS
• (INT8) 238 TOPS
• 带宽
• 760.32 GB/s
• 频率
• 1.7GHz
Roofline model (性能分析)
NVIDIA AMPERE GA102 GPU ARCHITECTURE

Throughput(FP32): 29.8 TFLOPS
Throughput(FP16): 119 TFLOPS
Throughput(INT8): 238 TOPS
Memory bandwidth: 760.32GB/s硬件峰值
(FLOPS, TOPS)
计算密度
(FLOPs/byte)
238.4TOPS
(INT8)
119TFLOPS
(FP16)
29.8TFLOPS
(FP32)
313 TOPs/byte
(INT8)
156 FLOPs/byte
(FP16)
39.2 FLOPs/byte
(FP32)
Roofline model (性能分析)

性能未饱和 性能已饱和
FP32 < 39.2 TFLOPs/byte >= 39.2 TFLOPs/byte
FP16 < 156 TFLOPs/byte >= 156 TFLOPs/byte
INT8 < 313 TOPs/byte >= 313 TOPs/byte
RTX 3080 Ampere架构的计算密度与性能饱和的关系表
Roofline model (性能分析)

M K Cin Cout GFLOPs Memory (Kernel) Memory (Output) Memory (All)(MB) Intensity (FLOPs/Byte)
56 1 256 256 0.205520896 65536 802816 3.473408 59.16981132
56 3 256 256 1.849688064 589824 802816 5.57056 332.0470588
56 5 256 256 5.1380224 1638400 802816 9.764864 526.1744966
56 7 256 256 10.0705239 3211264 802816 16.05632 627.2
56 9 256 256 16.64719258 5308416 802816 24.444928 681.0080429
56 11 256 256 24.86802842 7929856 802816 34.930688 711.9249531
Operational intensity (计算密度) – kernel size的影响(FP32)
单位是FLOPs/Byte,表示的是传送单位
数据可以进行的浮点运算数。
计算量:MM2 ∗ KK2 ∗ CCiiii ∗ CCoooooo
访存量: KK2 ∗ CCiiii ∗ CCoooooo + MM2 ∗ CCoooooo ∗ 4
M: 卷积核输出特征图的H和W。不同的时候可以用Mh, Mw表示
K: 卷积核大小
elementwise conv(1x1 conv)的虽然较少了计算量,但是计算密度也
很低。随着kernel size增大,计算密度增长率逐渐下降
计算密度 = 计算量 访存量
elementwise conv

M K Cin Cout GFLOPs Memory (Kernel) Memory (Output) Memory (All)(MB) Intensity (FLOPs/Byte)
7 3 256 256 0.028901376 589824 12544 2.409472 11.99490013
14 3 256 256 0.115605504 589824 50176 2.56 45.1584
28 3 256 256 0.462422016 589824 200704 3.162112 146.238342
56 3 256 256 1.849688064 589824 802816 5.57056 332.0470588
112 3 256 256 7.398752256 589824 3211264 15.204352 486.6206897
224 3 256 256 29.59500902 589824 12845056 53.73952 550.7121951
Operational intensity (计算密度) – output size的影响(FP32)
单位是FLOPs/Byte,表示的是传送单位
数据可以进行的浮点运算数。
计算量:MM2 ∗ KK2 ∗ CCiiii ∗ CCoooooo
访存量: KK2 ∗ CCiiii ∗ CCoooooo + MM2 ∗ CCoooooo ∗ 4
M: 卷积核输出特征图的H和W。不同的时候可以用Mh, Mw表示
K: 卷积核大小
计算密度 = 计算量 访存量
output size对计算密度的影响,随着output size变大,计算密度的增
长率逐渐下降

M K Cin Cout GFLOPs Memory (Kernel) Memory (Output) Memory (All)(MB) Intensity (FLOPs/Byte)
56 3 16 16 0.007225344 2304 50176 0.20992 34.4195122
56 3 32 32 0.028901376 9216 100352 0.438272 65.94392523
56 3 64 64 0.115605504 36864 200704 0.950272 121.6551724
56 3 128 128 0.462422016 147456 401408 2.195456 210.6268657
56 3 256 256 1.849688064 589824 802816 5.57056 332.0470588
56 3 512 512 7.398752256 2359296 1605632 15.859712 466.5123967
Operational intensity (计算密度) – channel size的影响(FP32)
单位是FLOPs/Byte,表示的是传送单位
数据可以进行的浮点运算数。
计算量:MM2 ∗ KK2 ∗ CCiiii ∗ CCoooooo
访存量: KK2 ∗ CCiiii ∗ CCoooooo + MM2 ∗ CCoooooo ∗ 4
M: 卷积核输出特征图的H和W。不同的时候可以用Mh, Mw表示
K: 卷积核大小
channel size对计算密度的影响,越大的channel size计算密度
越高。
计算密度 = 计算量 访存量

M K Cin Cout Group GFLOPs Memory (Kernel) Memory (Output) Memory (All)(MB) Intensity (FLOPs/Byte)
56 3 32 32 32 0.000903168 288 100352 0.40256 2.243561208
56 3 32 32 16 0.001806336 576 100352 0.403712 4.474318326
56 3 32 34 8 0.003612672 1152 100352 0.406016 8.897856242
56 3 32 38 4 0.007225344 2304 100352 0.410624 17.59600998
56 3 32 32 2 0.014450688 4608 100352 0.41984 34.4195122
56 3 32 32 1 0.028901376 9216 100352 0.438272 65.94392523
Operational intensity (计算密度) – group convolution的影响(FP32)
单位是FLOPs/Byte,表示的是传送单位
数据可以进行的浮点运算数。
计算量:MM2 ∗ KK2 ∗ CCiiii ∗ CCoooooo
访存量: KK2 ∗ CCiiii ∗ CCoooooo + MM2 ∗ CCoooooo ∗ 4
M: 卷积核输出特征图的H和W。不同的时候可以用Mh, Mw表示
K: 卷积核大小
group convolution对计算密度的影响。depthwise虽然降低了
计算量,但计算密度也下降的很多
计算密度 = 计算量 访存量
depthwise conv

M K Cin Cout GFLOPs Memory (Kernel) Memory (Output) Memory (All)(MB) Intensity (FLOPs/Byte)
112 3 32 32 0.115605504 9216 401408 1.642496 70.3840399
112 3 32 32 0.115605504 9216 401408 1.642496 70.3840399
112 3 32 32 0.115605504 9216 401408 1.642496 70.3840399
112 3 32 32 0.115605504 9216 401408 1.642496 70.3840399
112 3 32 32 0.115605504 9216 401408 1.642496 70.3840399
112 3 32 32 0.115605504 9216 401408 1.642496 70.3840399
Summary 0.693633024 9.854976 70.3840399
Operational intensity (计算密度) – tensor reshape的影响(FP32)
单位是FLOPs/Byte,表示的是传送单位
数据可以进行的浮点运算数。
计算量:MM2 ∗ KK2 ∗ CCiiii ∗ CCoooooo
访存量: KK2 ∗ CCiiii ∗ CCoooooo + MM2 ∗ CCoooooo ∗ 4
M: 卷积核输出特征图的H和W。不同的时候可以用Mh, Mw表示
K: 卷积核大小
不参与计算的tensor reshape对计算密度的影响
(模型中没有tensor reshape)
计算密度 = 计算量 访存量

M K Cin Cout GFLOPs Memory (Kernel) Memory (Output) Memory (All)(MB) Intensity (FLOPs/Byte)
112 3 32 32 0.115605504 9216 401408 1.642496 70.3840399
112 0 32 32 0 0 401408 1.605632 0
112 3 32 32 0.115605504 9216 401408 1.642496 70.3840399
112 0 32 32 0 0 401408 1.605632 0
112 3 32 32 0.115605504 9216 401408 1.642496 70.3840399
112 0 32 32 0 0 401408 1.605632 0
Summary 0.346816512 9.854976 35.59142497
Operational intensity (计算密度) – tensor reshape的影响(FP32)
单位是FLOPs/Byte,表示的是传送单位
数据可以进行的浮点运算数。
计算量:MM2 ∗ KK2 ∗ CCiiii ∗ CCoooooo
访存量: KK2 ∗ CCiiii ∗ CCoooooo + MM2 ∗ CCoooooo ∗ 4
M: 卷积核输出特征图的H和W。不同的时候可以用Mh, Mw表示
K: 卷积核大小
计算密度 = 计算量 访存量
不参与计算的tensor reshape对计算密度的影响
(模型中有3个tensor reshape)

M K Cin Cout GFLOPs Memory (Kernel) Memory (Output) Memory (All)(MB) Intensity (FLOPs/Byte)
112 3 32 32 0.115605504 9216 401408 1.642496 70.3840399
112 0 32 32 0 0 401408 1.605632 0
112 0 32 32 0 0 401408 1.605632 0
112 0 32 32 0 0 401408 1.605632 0
112 0 32 32 0 0 401408 1.605632 0
112 0 32 32 0 0 401408 1.605632 0
Summary 0.115605504 9.854976 11.95425667
Operational intensity (计算密度) – tensor reshape的影响(FP32)
单位是FLOPs/Byte,表示的是传送单位
数据可以进行的浮点运算数。
计算量:MM2 ∗ KK2 ∗ CCiiii ∗ CCoooooo
访存量: KK2 ∗ CCiiii ∗ CCoooooo + MM2 ∗ CCoooooo ∗ 4
M: 卷积核输出特征图的H和W。不同的时候可以用Mh, Mw表示
K: 卷积核大小
计算密度 = 计算量 访存量
不参与计算的tensor reshape对计算密度的影响
(模型中有5个tensor reshape)

Operational intensity (计算密度) – FC的影响(FP32)
单位是FLOPs/Byte,表示的是传送单位
数据可以进行的浮点运算数。
计算量:CCiiii ∗ CCoooooo
访存量: CCiiii ∗ CCoooooo ∗ 4
M: 卷积核输出特征图的H和W。不同的时候可以用Mh, Mw表示
K: 卷积核大小
计算密度 = 计算量 访存量
FC对计算密度的影响
(FC的计算密度非常低的原因在于它的大量的访存)
M K Cin Cout GFLOPs Memory (Kernel) Memory (Output) Memory (All)(MB) Intensity (FLOPs/Byte)
- - 25088 4096 0.102760448 102760448 4096 411.058176 0.249990035
- - 4096 4096 0.016777216 16777216 4096 67.125248 0.24993898
- - 4096 1000 0.004096 4096000 1000 16.388 0.24993898

模型分析
目前我们单独分析了几个layer对计算密度的影响。但DNN是一个多个layer的
组合,所以我们也需要对整个模型进行分析
Model Memory (kernel) Memory (output) Memory (all) GFLOPs Intensity (FLOPs/Byte)
vgg16 528 58 586 16 27.30375427
vgg19 548 63 611 20 32.73322422
resnet18 45 23 68 2 29.41176471
resnet34 83 35 118 4 33.89830508
resnet50 98 193 291 4 13.74570447
resnet101 170 155 325 8 24.61538462
googleNet 51 26 77 2 25.97402597
mobilenet 16 38 54 0.5 9.259259259
denseNet121 31 126 157 3 19.10828025
denseNet161 110 235 345 8 23.1884058

模型分析
目前我们单独分析了几个layer对计算密度的影响。但DNN是一个多个layer的
组合,所以我们也需要对整个模型进行分析
0
5
10
15
20
25
30
35
40
计算密度
RTX 3080 Ampere架构中FP32的计算在39.2FLOPs/byte才达到计算饱和。所以这些
模型其理论上都没有计算饱和

(*)这里有个陷阱。官网文档说峰值是32TOPS指的是TensorCore和DLA同时
在INT8的情况下使用时的峰值。然而实际上Tensor Core与DLA不能同时使
用。所以单独使用Tensor Core在INT8下的峰值是22TOPS。
Roofline model (性能分析)
Jetson Xavier AGX Volta架构
• Core种类与数量
• 512 CUDA cores
• 64 Tensor cores
• 8 SMs
• 计算峰值
• (FP32) 1.4 TFLOPS
• (FP16) 11 TFLOPS
• (INT8) 22 TOPS
• 带宽
• 137 GB/s
• 频率
• 900MHz Jetson AGX Xavier and the new era of autonomous machine

Throughput(FP32): 1.4 TFLOPS
Throughput(FP16): 11.2 TFLOPS
Throughput(INT8): 22.4 TOPS
Memory bandwidth: 137GB/s硬件峰值
(FLOPS, TOPS)
计算密度
(FLOPs/byte)
22.4TOPS
(INT8)
11.2TFLOPS
(FP16)
1.4TFLOPS
(FP32)
163 TOPs/byte
(INT8)
81.8 FLOPs/byte
(FP16)
10.2 FLOPs/byte
(FP32)
Roofline model (性能分析)

性能未饱和 性能已饱和
FP32 < 10.2 FLOPs/byte >= 10.2 FLOPs/byte
FP16 < 81.8 FLOPs/byte >= 81.8 FLOPs/byte
INT8 < 163 OPs/byte >= 163 OPs/byte
Jetson Xavier AGX Volta架构的计算密度与性能饱和的关系表
Roofline model (性能分析)

模型分析
目前我们单独分析了几个layer对计算密度的影响。但DNN是一个多个layer的
组合,所以我们也需要对整个模型进行分析
0
5
10
15
20
25
30
35
40
计算密度
Jetson AGX Xavier架构中FP32的计算在10.2FLOPs/byte就计算饱和。所以这些模型
其实都理论上已经计算饱和

(重点)到目前讲的是理论值。然而实际上我们会发现:
• 峰值可能会小于22.4TOPS
• bandwidth可能会小于137GB/s
需要根据一系列benchmark找到部署架构的真实值。(比如自己写几个计算密集的核函数)
Roofline model (性能分析)
理想值(理论值) 实际值

模型部署的几大误区02
Goal: 理解部署中模型优化的过程中容易踩的坑

注意点1
FLOPs不能衡量模型性能
• 因为FLOPs只是模型计算大小的单位
• 还需要考虑
• 访存量
• 跟计算无关的DNN部分
• (reshape, shortcut, nchw2nhwc等等)
• DNN以外的部分
• (前处理、后处理这些)

注意点2
不能够完全依靠TensorRT
• TensorRT可以对模型做适当的优化,但是有上限
• 比如
• 计算密度低的1x1 conv, depthwise conv不会重构
• GPU无法优化的地方会到CPU执行
• 可以手动修改代码实现部分,让部分cpu执行转到gpu执行
• 有些冗长的计算,TensorRT可能不能优化
• 直接修改代码实现部分
• 存在TensorRT尚未支持的算子
• 可以自己写plugin
• TensorRT不一定会分配Tensor Core
• 因为TensorRT kernel auto tuning会选择最合适的kernel

注意点3
CUDA Core和Tensor Core的使用
• 有的时候TensorRT并不会分配Tensor Core
• kernel auto tuning自动选择最优解
• 所以有时会出现类似于INT8的速度比FP16反而慢了
• 使用Tensor Core需要让tensor size为8或者16的倍数

注意点4
不能忽视 前处理/后处理 的overhead
• 对于一些轻量的模型,相比于DNN推理部分,前处理/后处理可能会更耗时间
• 因为有些前处理/后处理的复杂逻辑不适合GPU并行
• 然而有很多种解决办法
• 可以把前处理/后处理中可并行的地方拿出来让GPU并行话
• 比如RGB2BGR, Normalization, resize, crop, NCHW2NHWC
• 可以在cpu上使用一些针对图像处理的优化库
• 比如Halide
• 使用Halide进行blur, resize, crop, DBSCAN, sobel这些会比
CPU快

注意点5
对使用TensorRT得到的推理引擎做benchmark和profiling
• 使用TensorRT得到推理引擎并实现infer只是优化的第一步
• 需要使用NVIDIA提供的benchmark tools进行profiling
• 分析模型瓶颈在哪里
• 分析模型可进一步优化的地方在哪里
• 分析模型中多余的memory access在哪里
• 可以使用:
• nsys, nvprof, dlprof, Nsight这些工具

注意点6
其他...

Quantization
(mapping and shift)
03
Goal: 理解量化诞生的背景,量化的计算方法,以及对称量化和非对称量化的区别

近10年模型的变化与硬件的发展
[1]J. Sevilla, et al. Compute Trends Across Three Eras of Machine Learning, 2022
DNN模型的大小,几乎在以每年10倍的FLOPs在增长

近10年模型的变化与硬件的发展
[1]M. Hobbhahn, et al. Predicting GPU performance, 2022
相反,硬件的性能却以仅每年0.74倍FLOP/s的速度增长

More background...
相比于模型的发展,硬件的发展速度很慢。即便硬件有了,还需要有相对应的的编译器。有了基本的
编译器后,还需要有编译器的优化(TensorRT 3.x~8.x的演变),还需要有一套其他的SDK。。。
Vision Transformer虽然在2020年左右兴起了,但是真正在硬件上达到如同现在的CNN的优化效果,
可能需要8~10年时间。
所以,大家一般会考虑如果用现有的硬件基础上减少模型计算量、增大模型计算密度等等。所以针对
这些需求,就有了“量化(quantization)”,“剪枝(Prunning)”等这些优化方法。

模型量化回顾
8 BITS 23BITS
8 BITS 10BITS
5 BITS 10 BITS
8 BITS 7 BITS
FP32
TF32
BF16
FP16
7 BITSINT8
存储FP32需要4个字节,但存储INT8只需要一个字节。因为训练的时候,我们想训练到非常细节的部
分,所以我们使用FP32。但是如果我们在部署的时候只用8个bit就把FP32的数据给表现出来,那么
计算量以及能源消耗不就更好?模型量化就是做这个的

什么是量化
模型量化是通过减少模型中计算精度从而减少模型计算所需要的访存量,进而
进一步提高计算密度的一种方法。计算精度可以分为FP32, FP16, FP8, INT8,
INT32, TF32这些
量化针对的是
• activation value
• weight
所以一般来说我们会对conv或者linear这些计算密集型算子进行量化

量化会出现什么问题
Dynamic range
FP32 −3.4 ∗ 1038~3.4 ∗ 1038
FP16 −65504~65504
INT8 −128~127
[1]Achieving FP32 Accuracy for INT8 Inference Using Quantization Aware Training with NVIDIA TensorRT
仅仅用256种数据去表现FP32的所有可能出现的
数据,有可能会造成表现力下降。如果能够比较
完美的用这256个数据去最大限度的表现FP32的
原始数据分布,是量化的一个很大挑战。
换句话说,就是如何合理的设计这个dynamic
range是量化的重点

量化的基本原理: 映射和偏移
e.g.
R: {xx|xx ∈ [−100, 0] xx ∈ ZZ}
Q: {yy|yy ∈ [0, 20], yy ∈ ZZ}
倘若想把R中的数据用Q来表示,如何做?(思考一分钟)

量化的基本原理: 映射和偏移
e.g.
R: {xx|xx ∈ [−100, 0] xx ∈ ZZ}
Q: {yy|yy ∈ [0, 20], yy ∈ ZZ}
倘若想把R中的数据用Q来表示,如何做?
方法一:
根据R和Q中x和y可以取的最大值和最小值,计算得到一个缩放比(ratio);
rrrrrrrrrr = RRmmmmmm − RRmmiiii
(QQmmmmmm − QQmmiiii)
以及缩放后的A要在B的范围中显示,所需要的偏移量(distance)
ddrrddrrrrdddddd = QQmmiiii − RRmmiiii rrrrrrrrrr
最终,通过ratio和distance的到x和y的关系
yy = xx rrrrrrrrrr + ddrrddrrrrddcdd

量化的基本原理: 映射和偏移
e.g.
R: {xx|xx ∈ [−100, 0] xx ∈ ZZ}
Q: {yy|yy ∈ [0, 20], yy ∈ ZZ}
倘若想把R中的数据用Q来表示,如何做?
方法一:
rrrrrrrrrr = RRmmmmmm − RRmmiiii
(QQmmmmmm − QQmmiiii) = 100 20 = 5
ddrrddrrrrdddddd = 0 − −100 5 = 20
通过ratio和distance我们可以这么理解:
Q中每一个元素可以代表R中每5个元素,并且偏移量是20。

量化的基本原理: 映射和偏移
e.g.
R: {xx|xx ∈ [−100, 0] xx ∈ ZZ}
Q: {yy|yy ∈ [0, 20], yy ∈ ZZ}
倘若想把R中的数据用Q来表示,如何做?
方法一:(问题所在)
如果说可以通过下面的公式将R中的数据映射到Q中的话,
yy = xx rrrrrrrrrr + ddrrddrrrrddcdd
那么我们按照下面的公式反着计算的话,是不是就可以通过Q中的数据得到R呢?
xx = yy − ddrrddrrrrdddddd ∗ rrrrrrrrrr
y = 0, x = -100
y = 1, x = -95
y = 2, x = -90
y = 3, x = -85
y = 4, x = -80
...
相比于原本的101个R中的数据,如今我们只能够得到R中21个数据。
比如说-96, -93, -81是无法得到的
(思考五分钟)这种做法是否okay? 如果不可以,那么问题出现在哪里?以及如何解决?

量化的基本原理: 映射和偏移
example2:
R中的数据呈现高斯分布,
主要集中在-80~-20中
R: xx xx ∈ −100, 0 xx ∈ ZZ
example3:
R中的数据呈现高斯分布,
主要集中在-65~-45中
example4:
R中的数据呈现高斯分布,
主要集中在-30~--15中
example1:
R中的数据分布不均匀,
随机出现在-100到0中

量化的基本原理: 映射和偏移
很明显,虽然上述的4个example中数据都呈现-100~0中,但是由于数据的分布形式不同,如
果我们统一都用一种ratio和distance的话,会有很大的误差

量化的基本原理: 映射和偏移
R: xx xx ∈ −100, 0 xx ∈ ZZ
Q: {yy|yy ∈ [0, 20], yy ∈ ZZ}
example1:
R中的数据分布不均匀,随机出现在-
100到0中。
这个时候因为数据分布不均匀,所以
将-100~0均分20个部分映射到Q中是
可以接受的,误差也会比较小

量化的基本原理: 映射和偏移
R: xx xx ∈ −100, 0 xx ∈ ZZ
Q: {yy|yy ∈ [0, 20], yy ∈ ZZ}
example2:
R中的数据呈现高斯分布,主要集中
在-80~-20中
这个时候R中的数据分布是属于正态
分布,所以数据主要集中在靠拢中间
的部分,靠近边缘的数据出现的概率
比较低。如果依然等分为20个部分的
话,靠近中间的数据会出现较大的误
差

量化的基本原理: 映射和偏移
R: xx xx ∈ −100, 0 xx ∈ ZZ
Q: {yy|yy ∈ [0, 20], yy ∈ ZZ}
example3:
R中的数据呈现高斯分布,主要集中
在-65~-45中
这个时候R中的数据分布是属于正态
分布,所以数据主要集中在靠拢中间
的部分。但是由于方差比较大,所以
接近两侧的数据几乎没有。如果按照
左图分配的话,Q中0~5, 15~20所代
表的数字没有意义。

量化的基本原理: 映射和偏移
R: xx xx ∈ −100, 0 xx ∈ ZZ
Q: {yy|yy ∈ [0, 20], yy ∈ ZZ}
example4:
R中的数据呈现高斯分布,主要集中
在-30~-15中
这个时候R中的数据分布是属于正态
分布,所以数据主要集中在靠拢中间
的部分。但是由于方差比较大,以及
均值有所偏移,所以R中-100~-30这
段区域几乎没有。将这段区域映射到
Q是没有意义的

量化的基本原理: 映射和偏移
所以,为了能够让R到Q的映射合理,以及将Q中的数据还原为R时误差能够控制到最小,我们需
要根据R中的数据分布合理的设计这个ratio和distance。

量化的基本原理: 映射和偏移

量化的基本原理: 基本术语
目前为止我们所做的事情其实就是所谓的量化,我们稍微把一些概念和术语给整理一下
• R是一组FP32的数据,能够表现的数据种类有很多,大约是232种(4亿),
• 范围是: −1.2 ∗ 10−38 ~ 3.4 ∗ 1038
• Q是一组INT8的数据,只能够表现28种数据(256)。
• 范围是:-128 ~128 or 0 ~ 255
• R到Q的映射的缩放因子scale的计算公式为:
• scale =
RRmmmmmm−RRmmmmmm
(QQmmmmmm−QQmmmmmm)
• R缩放之后映射到Q时,所需要的偏移量z为:
• zz = QQmmiiii −
RRmmmmmm
rrmmooiioo
• 这样R中每一个元素转移到Q的过程称为量化(Quantization),公式是
• QQii =
RRmm
ssssmmssss + zz
• 将Q空间中一个元素转换回R的空间的过程为反量化(Dequantization),公式是
• RRii = QQii − zz ∗ ddddrrssdd

量化的基本原理: 基本术语(对称映射,非对称映射)
根据R和Q的dynamic range的选
择以及mapping的方式,我们可
以分为,对称映射(symmetric
quantization)以及,非对称映射
(asymmetric quantization)(*)。
对称量化中量化前后的0是对齐的,
所以不会有偏移量(z, shift)的存在,
这个可以让量化过程的计算简单。
NVIDIA默认的mapping就是对称
量化,因为快!
[1] A Case Study of Quantizing Convolutional
Neural Networks for Fast Disease Diagnosis on
(*)补充:非对称量化的另外一个叫法是Affine Quantization。
对称量化的另外一个叫法是Scale Quantization。这两个称呼
是比较早期的。大家在读论文时遇到可以注意一下

量化的基本原理: 基本术语(量化粒度)
量化中非常重要的概念: Quantization Granularity(量化粒度)
指的是对于一个Tensor,以多大的粒度去共享scale和z,或者dynamic range
具体选哪一个粒度好会很大程度影响性能和精度!(下一个小结讲)
per-tensor quantization
(一个tensor中所有的
element共享同一个
dynamic range)
per-channel quantization
(一个tensor中每一个layer都
有一个自己的dynamic
range)
per-element quantization
(一个tensor中每一个element都
有一个自己的dynamic range。
也可以叫做element-wise
quantization)

量化的基本原理: 基本术语(校准)
量化中另外一个非常重要的概念:Calibration(校准)
对于一个训练好的模型,权重是固定的,所以可以通过一次计算就可以得到每一层的量化参数。
但是activation value(激活值)是根据输入的改变而改变的。所以需要通过类似于统计的方式去
寻找对于不同类型的输入的不同的dynamic range。这个过程叫做校准
跟量化粒度一样,不同的校准算法的选择会很大程度影响精度!(下下一个小结讲)
Fig.对于某一个tensor的histogram,不同
的校准算法所截取的范围的不同[1]
[1]Integer-Only Inference for Deep Learning in Native C

量化的基本原理: 基本术语(PTQ, QAT)
根据量化的时机,一般我们会把量化分为
• PTQ(Post-Training Quantization),训练后量化
• QAT(Quantization-Aware Training),训练时量化
PTQ一般是指对于训练好的模型,通过calibration算法等来获取dynamic range来进行量化。
但量化普遍上会产生精度下降。所以QAT为了弥补精度下降,在学习过程中通过Fine-tuning权
重来适应这种误差,实现精度下降的最小化。所以一般来讲,QAT的精度会高于PTQ。但并不
绝对。详细在下下下一小节讲。
PTQ与QAT的workflow上的不同[1, 2]
[1]Accelerating Quantized Networks with the NVIDIA QAT Toolkit for TensorFlow and NVIDIA TensorRT
[2] Neural Network Quantization for Efficient Inference: A Survey

其他:有关量化学习的激活函数
量化学习是一个Fine-tuning的过程。那么选取什么样子的激活函数会更好呢?我们可以结合量
化的特性去思考。我们希望整个学习过程让权重或者激活值控制在某个区域范围内,所以我们
需要实现某种Clipping。推荐两个激活函数:
• PACT(Paramertized Clipping Activation Function)
• ReLU6
知道ReLU6的人应该比较多,不清楚的可以回顾一下MobileNet的文章。对于PACT的介绍,推
荐阅读一下IBM的论文[1],这里不展开讲了
[1]PACT: Parameterized Clipping Activation for Quantized Neural Networks

Quantization
(quantization granularity)03
Goal: 理解量化粒度是什么,如何正确的选择量化粒度,以及量化粒度与精度/计算
量/计算效率的关系

量化的基本原理: 基本术语(量化粒度)
量化中非常重要的概念: Quantization Granularity(量化粒度)
指的是对于一个Tensor,以多大的粒度去共享scale和z,或者dynamic range
per-tensor quantization
(一个tensor中所有的
element共享同一个
dynamic range)
per-channel quantization
(一个tensor中每一个layer
都有一个自己的dynamic
range)
per-element quantization
(一个tensor中每一个element都
有一个自己的dynamic range。
也可以叫做element-wise
quantization)

Per-tensor量化
• (优点)低延迟: 一个tensor共享同一个量化参数
• (缺点)高错误率: 一个scale很难覆盖所有FP32的
dynamic range
Per-channel (layer)量化
• (优点)低错误率: 每一个channel都有自己的scale
来体现这个channel中的数据的dynamic range
• (缺点)高延迟: 需要使用vector来存储每一个
channel的scale
(思考一下)什么情况该用Per-tensor, 什么情况该用Per-channel?
Per-tensor & Per-channel量化

量化粒度选择的推荐方法
(重点)从很多实验结果与测试中,对于weight和activation values的量化方法,一般会选取
• 对于activation values,选取per-tensor量化
• 对于weights,选取per-channel量化

为什么weight需要per-channel呢?主要是因为
• BN计算与线性计算的融合 (BN folding)
• depthwise convolution
μμBB = 1 BB �
ii=1
BB
xxii
σσBB 2 = 1 BB �
ii=1
BB
(xxii−μμBB)2 +  εε
�xxii = xxii −  μμBB
σσBB 2 +  εε
yyii =  γγ ∗ �xxii + ββ
yy =  γγ ∗ ww ∗ xx + bb −  μμBB
σσBB 2 +  εε + ββ
yy = γγ ∗ ww
σσBB 2 +  εε ∗ xx + γγ σσBB 2 +  εε bb − μμBB + ββ
yy = ( γγ ∗ ww
σσBB 2 +  εε ) ∗ xx + ( γγ σσBB 2 +  εε bb − μμBB + ββ)
线性变化yy = ww ∗ xx的BN folding可以把BN的参数融合在
线性计算中。但是BN的可参数是per-channel的。如果
weights用per-tensor的话,会掉精度。
量化粒度选择的推荐方法

为什么weight需要per-channel呢?主要是因为
• BN计算与线性计算的融合 (BN folding)
• depthwise convolution
depthwise convolution
depthwise convolution中kernel的channel size是1,每一个kernel针对输入的对应的channel做卷积。所以每一个
channel中的参数可能差别会比较大。如果用per-tensor的话容易掉精度比较严重
• e.g.
• MobileNet: (FP32) 71.88,
• MobileNet: (int8 Per-channel weight quantization)  71.56
• MobileNet: (int8 Per-tensor weight quantization)  66.88
• EfficientNet: (FP32) 76.85,
• EfficientNet: (int8 Per-channel weight quantization)  76.72
• EfficientNet: (int8 Per-tensor weight quantization)  12.93
量化粒度选择的推荐方法

重点!!
目前的TensorRT已经默认对于Activation values选用Per-tensor,Weights选用
Per-channel,这是他们做了多次实验所得出的结果。很多其他平台的SDK可能不会
提供一些默认的量化策略,这是我们需要谨慎选择,尽快找到掉点的原因
量化粒度选择的推荐方法

Quantization
(calibration)
03
Goal: 理解calibration的作用。不同calibration algorithm的算法不同点,以及什么时候
使用哪种算法。calibration与batch size的关系

量化的基本原理: 基本术语(校准)
量化中另外一个非常重要的概念:Calibration(校准)
对于一个训练好的模型,权重是固定的,所以可以通过一次计算就可以得到每一层的量化参数。
但是activation value(激活值)是根据输入的改变而改变的。所以需要通过类似于统计的方式去
寻找对于不同类型的输入的不同的dynamic range。这个过程叫做校准
Fig.对于某一个tensor的histogram,不同
的校准算法所截取的范围的不同[1]
[1]Integer-Only Inference for Deep Learning in Native C

Calibration dataset
针对不同的输入,各层layer的input activation value都
会有不同的分布和取值。大数据集的差别比较大。我们需
要通过训练数据集中的一部分数据来尝试表征整个数据集
的分布。
这个小数据集就是calibration dataset。一般往往很小,
但需要尽量有整体的表征
在使用TensorRT时,对于
calibration dataset的选择,以
及统计时所用的batch size这
里有个坑,后面讲

Calibration algorithm
calibration的过程一般是在模型训练以后进行的,所以一般与PTQ(*)搭配使用。整体的流程就是:
• 在calibration dataset中做一次FP32的推理
• 以histogram的形式去统计每一层的floating point的分布
• (注意,因为activation value是per-tensor quantization)
• 寻找能够表征当前层的floating point分布的scale
• 这里会有几种不同的算法,比较常见的有
• Minmax calibration
• Entropy calibration
• Percentile calibration
(以上这些过程TensorRT都已经帮我们封装好了,可以拿来直接用)
(*)PTQ: Post-Training Quantization。中文译为训练后量化。

Calibration algorithm
• 这三种calibration的区别是什么?
• Minmax calibration
• Entropy calibration
• Percentile calibration

• 这三种calibration的区别是什么?
• Minmax calibration
• Entropy calibration
• Percentile calibration
FP32->INT8的scale需要能够把FP32
中的最大最小值都给覆盖住。
如果floating point的分布比较离散,
各个区间下的分布都比较均匀,
minmax是个不错的选择
然而,如果只是极个别数据分布在这种
地方的话,会让dynamic range变得比较
稀疏,不适合用minmax
Calibration algorithm

• 这三种calibration的区别是什么?
• Minmax calibration
• Entropy calibration
• Percentile calibration
通过计算KL散度,寻找一种
threashold,能够最小化量化前的
FP32的浮点数分布于INT8的量化后整
形分布
目前TensorRT使用默认的是Entropy
calibration。一般来讲使用entropy
calibration精度可以比较好
Calibration algorithm

• 这三种calibration的区别是什么?
• Minmax calibration
• Entropy calibration
• Percentile calibration
如同字面意思,表示的是FP32中占据
99.99%的浮点数参与量化。这样可以
避免极个别特殊点(误差)参与量化,导
出量化出现问题
Percentile有99.9%, 99.99%,
99.999%等等
Calibration algorithm

Ref: https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#enable_int8_c
Calibration algorithm

如何选择calibration algorithm
(思考)如同quantization granularity对不同的情况会有不同的策略。calibration的算法
选择也会根据输入是activation value还是weights而改变。那么我们该如何选择呢?

calibration算法的选择,我们按照这个规律去选
• weight的calibration,选用minmax
• activation的calibration,选用entropy或者percentile
Ref: Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation
(左)固定activation values的精度,量化weights。(右)固定weights的精度,量化activation values
我们可以看出不同模型的量化选择上会有不同的策略。calibration的选择与模型架构相关
如何选择calibration algorithm

在使用calibration dateset中构建histogram是需要注意的一个点:calibration时的batch size会影响精度。
更准确来说会影响histogram的分布,这个跟TensorRT在构建浮点数的histogram的算法有关
上面的说法表明:在创建histogram直方图的时候,如果出现了大于当前histogram可以表示的最大值的时
候,TensorRT会直接平方当前histogram的最大值,来扩大存储空间
• (思考)如果batchsize=1,最后一个batch的浮点数很大,那么最终的histogram会呈现什么形状?
• (思考)如果batchsize=16,但每一个batch size的数据分布很均匀,histogram会呈现什么形状?
• (思考)如果模型的鲁棒性很强,batchsize=1和batchsize=16/32/64/128的区别会有吗
calibration dataset与batch size的关系

0
2000
4000
6000
8000
10000
12000
0.2 0.4 0.6 0.8 1 1.2 1.4 1.6 1.8 2 2.2 2.4 2.8 3 3.2 3.4 3.6 3.8 4 4.2
0
0.5
1
1.5
2
2.5
3
batch1 batch2 batch3
batch size = 8
img1 img2 img3 img4 img5 img6 img7 img8
这是histogram的后半段很稀疏,甚至没有
数据。在量化的时候会根据这个直方图来将
FP32转为INT8,很显然这块领域是多余的
calibration dataset与batch size的关系

0
2000
4000
6000
8000
10000
12000
0.2 0.4 0.6 0.8 1 1.2 1.4 1.6 1.8 2 2.2 2.4
0
0.5
1
1.5
2
2.5
3
batch1 batch2 batch3
batch size = 8
img1 img2 img3 img4 img5 img6 img7 img8
我们希望每一个batch里面的数据比较均匀,
让比较大的数据出现的时候,histogram的
范围已经能够表现它了。
e.g. 当2.4出现的时候,如果之前已经出现
过1.54,那么hisogram的range不需要改
变。否则range的最大值会变成5.76
(总的来讲,calibratio的batch size越大越
好,但不是绝对的)
calibration dataset与batch size的关系

Quantization
(PTQ-and-
quantization-analysis)
03
Goal: 理解PTQ和QAT的区别,以及PTQ的优缺点和layer-wise sensitive analysis

量化的基本原理: 基本术语(PTQ, QAT)
根据量化的时机,一般我们会把量化分为
• PTQ(Post-Training Quantization),训练后量化
• QAT(Quantization-Aware Training),训练时量化
PTQ一般是指对于训练好的模型,通过calibration算法等来获取dynamic range来进行量化。
但量化普遍上会产生精度下降。所以QAT为了弥补精度下降,在学习过程中通过Fine-tuning权
重来适应这种误差,实现精度下降的最小化。所以一般来讲,QAT的精度会高于PTQ。但并不
绝对。
PTQ与QAT的workflow上的不同[1, 2]
[1]Accelerating Quantized Networks with the NVIDIA QAT Toolkit for TensorFlow and NVIDIA TensorRT
[2] Neural Network Quantization for Efficient Inference: A Survey

PTQ是什么
PTQ(Post-training quantization)也被称作隐式量化(implicit quantization)。我们并不显式的
对算子添加量化节点(Q/DQ),calibration之后TensorRT根据情况进行量化
trtexec在选择参数进行fp16或者int8指定的时候,使用的就是PTQ。(int8的时候需要指定
calibration dataset)。很方便使用,但是我们需要先理解PTQ的利弊

PTQ(优缺点分析)
优点
• 方便使用,不需要训练。可以在部署设备上直接跑
缺点
1. 精度下降
• 量化过程会导致精度下降。但PTQ没有类似于QAT这种fine-tuning的过程。所以权重不会更
新来吸收这种误差
2. 量化不可控
• TensorRT会权衡量化后所产生的新添的计算或者访存, 是否用INT8还是FP16。
• TensorRT中的kernel autotuning会选择核函数来做FP16/INT8的计算。来查看是否在CUDA
core上跑还是在Tensor core上跑
• 有可能FP16是在Tensor core上,但转为INT8之后就在CUDA core上了
3. 层融合问题
• 量化后有可能出现之前可以融合的层,不能融合了
• 量化会添加reformatter这种更改tensor的格式的算子,如果本来融合的两个算子间添加了这
个就不能被融合了
• 比如有些算子支持int8,但某些不支持。之前可以融合的,但因为精度不同不能融合了
如果INT8量化后速度反而会比FP16/FP32要慢,我们可以从以上的2和3去分析并排查原因

量化中的sensitive analysis
从精度分析的角度去弥补PTQ的精度下降,我们可以进行layer-wise的量化分析。这种方法被称
作layer-wise sensitive analysis
[1]The structurte of efficientNetb0
[2] Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation
EfficientNetb0的模型框架[1] 对EfficientNetb0的各层进行量化分析,寻找
影响精度的层[2]

普遍来讲,模型框架中会有一些层的量化对精度的影响比较大。我们管它们叫做敏感层(sensitive
layer)。对于这些敏感层的量化我们需要非常小心。尽量用FP16。敏感层一般靠近模型的输入输出
EfficientNetb0的模型框架
靠近输入属于敏感层。
channel还比较小,每一个
位置所具有的特征量可能还
比较分散。建议FP16
靠近输出属于敏感层。后处
理的部分对这里的tensor的
数据要求比较高。建议FP16
模型中间部分,计算比较密
集,特征量也比较大。建议
INT8
最终模型的推理引擎是FP16+INT8精度的
量化中的sensitive analysis

学习使用Polygraphy
对于这种sensitive analysis,其实NVIDIA最近几年推出了一个叫做polygraphy的一个工具。可以用来
分析并查找模型精度下降并且影响比较大的地方。非常好的工具,做TensorRT量化必须要掌握。能做
的事情太多,比如
• onnxruntime与TensorRT engine的layer-wise的精度分析
• 输出每一层layer的权重histogram
• 截取影响整个网络中对精度影响最大的子网,并使用onnx-surgeon单独拿出来
Polygraphy是TensorRT官方内部的一个tool,可以在TensorRT的git repository(*)中找到。建议大家自
己跟着它给的README.md学习一下。以后有时间单独讲。
(*)Polygraphy: A Deep Learning Inference Prototyping and Debugging Toolkit

FP16/INT8对计算资源的利用
我们在做量化后,我们无法指定将量化后的conv或者gemm放在Tensor core还是在CUDA core上计算。
这些是TensorRT在帮我们选择核函数的时候自动完成的。那么我们如何查看我们是否在用Tensor core呢?
我们一般有这么几个办法
• 使用dlprof
• 使用nsight system
• 使用trtexec

DLProf
DLProf (Deep learning Profiler)工具可以把模型在GPU上的执行情况以TensorBoard的形式打印出来,
分析TensorCore的使用情况。感兴趣的可以查看一下。但需要注意的是,DLProf不支持Jetson系列的
Profile。对于Jetson,我们可以使用Nsight system或者trtexec
[1]Profiling and Optimizing Deep Neural Networks with DLProf and PyProf

Nsight System/trtexec
如果是利用Nsight system的话,我们可以查看到哪一个kernel的时间占用率最高,之后从kernel的名字
取推测这个kernel是否在用Tensor Core。(从kernel名字推测kernel的计算设备需要经验)
从kernel名字推测可以从kernel中的关键字去猜,比如
• h884 = HMMA = FP16 TensorCore
• i8816 = IMMA = INT8 TensorCore
• hcudnn = FP16 normal CUDA kernel (without TensorCore)
• icudnn = INT8 normal CUDA kernel (without TensorCore)
• scudnn = FP32 normal CUDA kernel (without TensorCore)
(*)HMMA: Half-precision matrix multiply and accumulate
IMMA: Int-precision matrix multiply and accumulate
这个使用的是CUDA Core
这个使用的是Tensor Core
这个使用的是CUDA Core

Quantization
(QAT-and-
kernel-fusion)
03
Goal: 理解什么是QAT,以及Q/DQ是什么,Q/DQ与算子的融合是如何做的

量化的基本原理: 基本术语(PTQ, QAT)
根据量化的时机,一般我们会把量化分为
• PTQ(Post-Training Quantization),训练后量化
• QAT(Quantization-Aware Training),训练时量化
PTQ一般是指对于训练好的模型,通过calibration算法等来获取dynamic range来进行量化。
但量化普遍上会产生精度下降。所以QAT为了弥补精度下降,在学习过程中通过Fine-tuning权
重来适应这种误差,实现精度下降的最小化。所以一般来讲,QAT的精度会高于PTQ。但并不
绝对。
PTQ与QAT的workflow上的不同[1, 2]
[1]Accelerating Quantized Networks with the NVIDIA QAT Toolkit for TensorFlow and NVIDIA TensorRT
[2] Neural Network Quantization for Efficient Inference: A Survey

QAT是什么
QAT(Quantization Aware Training)也被称作显式量化。我们明确的在模型中添加Q/DQ节点
(量化/反量化),来控制某一个算子的精度。并且通过fine-tuning来更新模型权重,让权重学习
并适应量化带来的精度误差
QAT的核心就是通过添加fake quantization,也就是Q/DQ节点,来模拟量化过程。在谈QAT
的优缺点前,我们先看一下Q/DQ是什么,以及QAT的流程

Q/DQ是什么
Q/DQ node也被称作fake quantization node,是用来模拟fp32->int8的量化的scale和
shift(zero-point),以及int8->fp32的反量化的scale和shift(zero-point)。QAT通过Q和DQ
node里面存储的信息对fp32或者int8进行线性变换
Q/DQ节点的插入。上图为没有QAT的默认onnx模型架构,下图为带有QAT的onnx模型架构[1]

我们回顾一下之前mapping range的小节讲的。不妨我们把Q/DQ按照公式的形式展现一下。这里面有几
个符号,说明一下:
• xx: 表示量化前的值,是ffffff精度
• xxqq: 表示量化后的值,是rrddrri精度
• �xx: 表示通过量化反量化计算后得到的ffffff精度的值,因为浮点计算会有误差,所以近似等于xx
• bb: 表示b-bit的integer可以表示范围从{−2bb−1, −2bb−1 + 1, ... , 2bb−1 − 1}。
• 比如int32的话,bb = 32, 可以表示 −2,147,483,648, 2,147,483,647 范围的数据
• 比如int8的话,bb = 8, 可以表示 −128, 127 范围的数据
• 比如int4的话,bb = 4, 可以表示 −8, 7 范围的数据
• ββ: 表示量化前ffffff的rrrrddrrdd的下限
• αα: 表示量化前ffffff的rrrrddrrdd的上限
• dd: 表示量化计算所需要的ddddrrssdd
• zz: 表示量化计算所需要的ddsrrffrr
那么Q的公式可以理解为:
DQ的公式可以理解为:
Q/DQ是什么

在理解了上面的公式的基础上,我们在进一步理解这个:对于一个线性计算的op(conv或者linear)。我们把
fp32精度的op的计算简化成
rrffFFFF32 (ww, xx) = ww ∗ xx
既然x和w是fp32的,那么我们也可以这么表示
rrffFFFF32 ww, xx = ddddddddrrddrrrrzzdd ddww, wwqq ∗ ddddddddrrddrrrrzzdd ddmm, xxqq
展开
rrffFFFF32 ww, xx = 1 ddww ∗ wwqq ∗ 1 ddmm ∗ xxqq
rrffFFFF32 ww, xx = 1 ddww ∗ ddmm ∗ wwqq ∗ xxqq
因为计算量的主要是wwqq ∗ xxqq,是int8计算,所以我们可以把这个公式写成:
rrffiiiioo8 wwqq, xxqq, ddww, ddmm = 1 ddww ∗ ddmm ∗ wwqq ∗ xxqq
所以我们知道DQ + fp32精度的op可以拼成一个int8精度的op
Q/DQ是什么 + 可量化层的计算
这里以NVIDIA采用的
对称量化量化与反量
化计算为例,计算过
程没有涉及zero-shift

Q/DQ是什么 + 可量化层的计算
将上一页的公式用图比较直观的表示出来就是
这个样子:
• 蓝色conv表示是fp32的op
• 绿色conv表示是int8的op
• 蓝色arrow表示的是fp32的tensor
• 绿色arrow表示的是int8的tensor

如果DQ + fp32精度op可以拼成一个int8精度的op, 那么DQ + fp32精度op +Q是不是也可以融合呢?
ddddrrddrrrrzzrrrrrrrrdd xx′ = ddmm′ ∗ xx′
由于xx′是来自于上一层计算,可以把xx′展开
ddddrrddrrrrzzrrrrrrrrdd xx′ = ddmm′ ∗ 1 ddww ∗ ddmm ∗ wwqq ∗ xxqq
我们称这个op或者layer为quantizable layer,翻译为可量化层。
• 这个可量化层的输入和输出都是int8
• 计算的主体也是int8,可以节省带宽的同时,提高计算效率
我们可以看到这个依然是一个线性变化。所以说DQ + fp32精度OP + Q可以融合在一起凑成一个int8的op,
所以我们可以把这个公式替换成:
rrffiiiioo8 xxqq, wwqq, ddww, ddmm, ddmm′ = ddmm′ ∗ 1 ddww ∗ ddmm ∗ wwqq ∗ xxqq
Q/DQ是什么 + 可量化层的计算
这里的xx′是来自于上一
层的输出,是fp32

Q/DQ是什么 + 可量化层的计算
将上一页的公式用图比较直观的表示出来就是
这个样子:
• 蓝色conv表示是fp32的op
• 绿色conv表示是int8的op
• 蓝色arrow表示的是fp32的tensor
• 绿色arrow表示的是int8的tensor

我们理解了Q/DQ之后,我们再回到这张图看一下,
我们知道conv和Relu是可以融合在一起成为ConvReLU算子,同时根据之前的公式和图,我们知道:
• DQ和fp32精度的conv组合在一起,可以融合成一个int8精度的conv
• fp32精度输出的conv和后面的Q也可以融合在一起,输出一个int8精度的activation value
Q/DQ是什么 + 可量化层的计算

将这些虚线包围起来的算子融合在一起,用一个int8的op来替换后,整个网络就会变成这个样子
新生成的QConvRelu以及Qconv是int8精度的计算,速度很快并且TensorRT会很大几率分配tensor core执行
这个计算。这个就是TensorRT中对量化节点的优化方法之一。还有一些其他优化方法在后面介绍
Q/DQ是什么 + 可量化层的计算

QAT的工作流
理解了Q/DQ再去看QAT就非常容易了。QAT是一种Fine-tuning方式,通常对一个pre-trained
model进行添加Q/DQ节点模拟量化,并通过训练来更新权重去吸收量化过程所带来的误差。添
加了Q/DQ节点后的算子会以int8精度执行
pytorch支持对已经训练好的模型自动添加Q/DQ节点。详细可以参考
https://github.com/NVIDIA/TensorRT/tree/main/tools/pytorch-quantization

TensorRT中QAT的层融合的技巧
TensorRT对包含Q/DQ节点的onnx模型使用很多图优化,从而提高计算效率。主要分为
• Q/DQ fusion
• 通过层融合,将Q/DQ中的线性计算与conv或者linear这种线性计算融合在一起,实现int8计算
• Q/DQ Propagation
• 将Q节点尽量往前挪,将DQ节点尽量往后挪,让网络中int8计算的部分变得更长

TensorRT中QAT的Q/DQ Fusion技巧
Fig.1 conv与DQ的融合 Fig.2 conv与Q/DQ的融合
Fig.3 conv + SiLU + DQ的融合 Fig.4 conv + BN + ReLU + DQ的融合 Fig.5 shortcut + DQ的融合
NVIDIA TensorRT: Explicit Quantization

TensorRT中QAT的Q/DQ Propagation技巧
Fig.6 Max Pooling与Q/DQ的propagation
(由于maxpooling的结果在量化前后是没有变化,所以我们可以
把fp32的maxpool节点转为int8的maxpool,从而达到加速)
NVIDIA TensorRT: Explicit Quantization
有的时候我们发现
TensorRT并没有帮我们做
到最好,这个时候我们
可以使用TensorRT API来
手动修改

QAT的学习过程
• 主要是训练weight来学习误差
• Q/DQ中的scale和zero-point也是可以训练的。通过训练来学习最好的scale来表示dynamic
range
• 没有PTQ中那样人为的指定calibration过程
• 不是因为没有calibration这个过程来做histogram的统计,而是因为QAT会利用fine-tuning的数
据集在训练的过程中同时进行calibration,这个过程是我们看不见的。这就是为什么我们在
pytorch创建QAT模型的时候需要选定calibration algorithm
使用不同的calibration algorithm进行QAT的精度比较。粗体表示使用
PTQ中可以达到最好的calibration algorithm
对于activation value的scale进行学习的过程(上为forward,下为
backward)

我们在部署过程中应该按照什么样子的流程进行QAT
没有必要盲目的使用QAT,在使用QAT之前先看看PTQ是否已经达到了最佳。可以按
照左边的图进行量化测试:
1. 先进行PTQ
1. 从多种calibration策略中选取最佳的算法
2. 查看是否精度满足,如果不行再下一步。
2. 进行partial-quantization
1. 通过layer-wise的sensitve analysis分析每一层的精度损失
2. 尝试fp16 + int8的组合
3. fp16用在敏感层(网络入口和出口),int8用在计算密集处(网络的中间)
4. 查看是否精度满足,如果不行再下一步。
5. (注意,这里同时也需要查看计算效率是否得到满足)
3. 进行QAT来通过学习权重来适应误差
1. 选取PTQ实验中得到的最佳的calibration算法
2. 通过fine-tuning来训练权重(大概是原本训练的10%个epoch)
3. 查看是否精度满足,如果不行查看模型设计是否有问题
4. (注意,这里同时也需要查看层融合是否被适用,以及Tensor core是否被用)
普遍来讲,量化后精度下降控制在相对精度损失<=2%是最好的。

Pruning
(overview-and-
pruning-granularity)
04
Goal: 理解什么是模型剪枝,模型剪枝的分类,以及各类剪枝的利弊都有哪些

模型剪枝(Pruning)
模型剪枝是不同于量化的另外一种模型压缩的方式。如果说“量化”是通过改变权重和激活值
的表现形式从而让内存占用变小和计算变快的话,“剪枝”则是直接“删除”掉模型中没有意
义的,或者意义较小的权重,来让推理计算量减少的过程。
更准确来说,是skip掉
一些没有必要的计算

模型剪枝(Pruning) – More background...
为什么我们需要剪枝?主要是因为学习的过程中会产生过参数化导致会产生一些意义并不是很大的
权重,或者值为0的权重(ReLU)。对于这些权重所参与的计算是占用计算资源且没有作用的。我们
需要想办法找到这些权重并让硬件去skip掉这些权重所参与的计算
[1] Exploiting NVIDIA Ampere Structured Sparsity with cuSPARSELt
[2] Differential Evolution Based Layer-Wise Weight Pruning for Compressing Deep Neural Networks

模型剪枝(Pruning) – More background...
模型剪枝的过程其实大体上分为这么几个流程:
1. 获取一个已经训练好的初始模型
2. 对这个模型进行剪枝
3. 对剪枝后的模型进行fine-tuning
4. 获取到一个压缩的模型

模型剪枝(Pruning) – More background...
模型剪枝的过程其实大体上分为这么几个流程:
1. 获取一个已经训练好的初始模型
2. 对这个模型进行剪枝
• 我们可以通过训练的方式让DNN去学习哪些权重是可以归零的
• (e.g. 使用L1 regularization和BN中的scaling factor让权重归零)
• 我们也可以通过自定义一些规则,手动的有规律的去让某些权重归零
• (e.g. 对一个1x4的vector进行2:4的weight prunning)
3. 对剪枝后的模型进行fine-tuning
4. 获取到一个压缩的模型
[1]Learning Efficient Convolutional Networks through Network Slimming
[2] Structured Sparsity in the NVIDIA Ampere Architecture and Applications in Search Engines

模型剪枝(Pruning) – More background...
模型剪枝的过程其实大体上分为这么几个流程:
1. 获取一个已经训练好的初始模型
2. 对这个模型进行剪枝
• 我们可以通过训练的方式让DNN去学习哪些权重是可以归零的
• (e.g. 使用L1 regularization和BN中的scaling factor让权重归零)
• 我们也可以通过自定义一些规则,手动的有规律的去让某些权重归零
• (e.g. 对一个1x4的vector进行2:4的weight prunning)
3. 对剪枝后的模型进行fine-tuning
• 有很大的可能性,在剪枝后初期的网络的精度掉点比较严重
• 需要fine-tuning这个过程来恢复精度
• Fine-tuning后的模型有可能会比之前的精度还要上涨
4. 获取到一个压缩的模型
[1]ACCELERATING SPARSITY IN THE NVIDIA AMPERE ARCHITECTURE

模型剪枝(Pruning) – More background...
模型剪枝的过程其实大体上分为这么几个流程:
1. 获取一个已经训练好的初始模型
2. 对这个模型进行剪枝
• 我们可以通过训练的方式让DNN去学习哪些权重是可以归零的
• (e.g. 使用L1 regularization和BN中的scaling factor让权重归零)
• 我们也可以通过自定义一些规则,手动的有规律的去让某些权重归零
• (e.g. 对一个1x4的vector进行2:4的weight prunning)
3. 对剪枝后的模型进行fine-tuning
• 有很大的可能性,在剪枝后初期的网络的精度掉点比较严重
• 需要fine-tuning这个过程来恢复精度
• Fine-tuning后的模型有可能会比之前的精度还要上涨
4. 获取到一个压缩的模型
• 其实如果到这个阶段对模型压缩还不够满足的话,可以回到step2循环
[1]Learning Efficient Convolutional Networks through Network Slimming

模型剪枝(Pruning) – More background...
模型剪枝是可以配合着量化一起进行的。

模型剪枝的分类
模型减枝可以按照减枝的方法按照一定规律与否可以分为结构化减枝,以及非结构化减枝。
同时,模型减枝也可以按照减枝的粒度与强度分为粗粒度减枝,以及细粒度减枝。

模型剪枝的分类
• Coarse Grain Pruning (粗粒度剪枝)
• 这里面包括Channel/Kernel Pruning
• Channel/Kernel Pruning是结构化减枝(Structured pruning)
• 这个是比较常见的,也就是直接把某些卷积核给去除掉。
• 比较常见的方法就是通过L1Norm寻找权重中影响度比较低的卷积核。
[1]YOLObile: Real-Time Object Detection on Mobile Devices via Compression-Compilation Co-Design

模型剪枝的分类
• 我们来看一下Coarse Grain Pruning的优势劣势
• 优势:
• 不依赖于硬件,可以在任何硬件上跑并且得到性能的提升
• 劣势:
• 由于减枝的粒度比较大(卷积核级别的),所以有潜在的掉精度的风险
• 不同DNN的层的影响程度是不一样的
• 减枝之后有可能反而不适合硬件加速(比如Tensor Core的使用条件是channel是8或者16的倍数)

模型剪枝的分类
• Fine Grain Pruning(细粒度剪枝)
• 主要是对权重的各个元素本身进行分析减枝
• 这里面可以分为结构化减枝(structed)与非结构化减枝(unstructed)
• 结构化减枝
• Vector-wise的减枝: 将权重按照4x1的vector进行分组,每四个中减枝两个的方式减枝权重
• Block-wise的减枝: 将权重按照2x2的block进行分区,block之间进行比较的方式来减枝block
• 非结构化减枝
• Element-wise的减枝:每一个每一个减枝进行分析,看是不是影响度比较高
非结构化剪枝 结构化剪枝

模型剪枝的分类
• 当然Fine Grain Pruning也有优势和劣势
• 优势:
• 相比于Coarse Grain Pruning,精度的影响并不是很大
• 劣势:
• 需要特殊的硬件的支持(Tensor Core可以支持sparse)
• 需要用额外的memory来存储哪些index是可以保留计算的
• memory的访问不是很效率(跳着访问)
• 支持sparse计算的硬件内部会做一些针对sparse的tensor的重编,这个会比较耗时

Pruning
(channel-level
pruning)
04
Goal: 理解channel-level pruning的算法,以及如何使用L1-Norm来让权重稀疏

channel-level pruning
结构化剪枝中比较常用以及使用起来比较简单的方式是channel-level pruning,不依赖于硬件的特
性可以简单的实现粗粒度的剪枝。这里围绕着一篇关注度比较高的文章进行讲解。
[1]Learning Efficient Convolutional Networks through Network Slimming
整篇文章的核心点是围绕着通过使用BN中的scaling factor,与使用L1-regularization的训练可以让
权重趋向零这一特点,找到conv中不是很重要的channel,实现channel-level的pruning。
(思考)L1 normalization为什么可以让权重趋向零?

(快速复习)L1 & L2 regularization
两者都是通过在loss损失函数中添加L1/L2范数(L1/L2-norm),实现对权重学习的惩罚(penalty)来限制权重
的更新方式。根据L1/L2范数的不同,两者的作用也是不同的
• L1 regularization: 可以用来稀疏参数,或者说让参数趋向零。Loss function的公式是:
• L2 regularization: 可以用来减少参数值的大小。Loss function的公式是:
训练的目的是让loss function逐渐变小,所以我们可以看看这两个L1/L2-norm在back-propagation中的梯
度变化:
L1和L2-norm的表现形式 权重空间与L1/L2 norm的最优解

(快速复习)BN中的scaling factor
μμBB = 1 BB �
ii=1
BB
xxii
σσBB 2 = 1 BB �
ii=1
BB
(xxii−μμBB)2 +  εε
�xxii = xxii −  μμBB
σσBB 2 +  εε
yyii =  γγ ∗ �xxii + ββ
μμBB:代表均值
σσBB 2:代表方差
εε:一个大于0的浮点数,用于防止分母为0
γγ:scaling,缩放因子
ββ:shift,偏移因子
[1]The Effect of Batch Normalization on Deep Convolutional Neural Networks
我们都知道Batch normalziation一般放在conv之后,对conv的输出进行normalization。整个计算是
channel-wise的,所以每一个channel都会有自己的BN参数(均值、方差、缩放因子、偏移因子)。那么我们
可以考虑,如果BN之后发现某一个channel的scaling非常小,或者为零,是不是可以认为这个channel做参
与的计算并没有非常大强度的改变/提取特征?是不是并不是那么重要?

使用BN和L1-norm对模型的权重进行计算以及重要度排序
在channel-wise pruning中,同样使用L1-norm作为惩罚项添加到loss中,但是L1-norm的参数不再是每一
个权重,而是BN中对于conv中每一个channel的scaling factor。从而在学习过程中让scaling factor趋向零,
并最终变为零。(负的scaling factor会变大,正的scaling factor会变小)
通过对scaling factor进行L1正则,这里面的CCii2和CCiii会逐渐趋向零,我们可以认为
这些channel不是很重要,可以称为pruning的候选

Pruning和fine-tuning
对于scaling factor不是很大的channel,在pruning的时候可以把这些channel直接剪枝掉,但同时也需要
把这些channel所对应的input/outputd的计算也skip掉。最终得到一个紧凑版的网络。这个方法比较方便去
选择剪枝的力度,通过不断的实验找到最好的剪枝百分比
• 0% pruning
• 25% pruning
• 50% pruning
• 75% pruning
但是需要注意:
1. 刚剪枝完的网络,由于权重信息很多信息都没了,所以需要fine-tuning来提高精度(需要使用mask)
2. 剪枝完的channel size可能会让计算密度变低(64ch通过75% pruning后变成16ch)

Pruning和fine-tuning
0.0123 0.2374 0.2987
0.9871 0.1291 0.5431
0.1354 0.2222 0.1567
0.0012 0.0074 0.2017
0.0371 0.0000 0.0123
0.0345 0.1874 0.1023
0.2764 0.0174 0.0000
0.0000 0.1001 0.5431
0.0012 0.0002 0.0007
02984 0.8751 0.9823
0.7412 0.1200 0.0131
0.4456 0.2987 0.7891
0.0123 0.2374 0.2987
0.9871 0.1291 0.5431
0.1354 0.2222 0.1567
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
0.000 0.0000 0.0000
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
02984 0.8751 0.9823
0.7412 0.1200 0.0131
0.4456 0.2987 0.7891
1 1 1
1 1 1
1 1 1
0 0 0
0 0 0
0 0 0
0 0 0
0 0 0
0 0 0
1 1 1
1 1 1
1 1 1
dence weight sparse weight
weight mask
channel-level
pruning

Pruning和fine-tuning
0.0221 0.3375 0.3989
0.1872 0.3491 0.7432
0.2354 0.2342 0.3569
0.0030 0.0012 0.0001
0.0123 0.0081 0.0003
0.0035 0.034 0.0040
0.0012 0.0043 0.0091
0.0045 0.0013 0.0091
0.0098 0.0001 0.0001
0.2424 0.9752 0.7824
0.7813 0.2391 0.0221
0.9126 0.0027 0.9111
0.0123 0.2374 0.2987
0.9871 0.1291 0.5431
0.1354 0.2222 0.1567
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
0.000 0.0000 0.0000
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
02984 0.8751 0.9823
0.7412 0.1200 0.0131
0.4456 0.2987 0.7891
1 1 1
1 1 1
1 1 1
0 0 0
0 0 0
0 0 0
0 0 0
0 0 0
0 0 0
1 1 1
1 1 1
1 1 1
sparse weight
weight mask
dence weight
fine-tuning
(update weight)

Pruning和fine-tuning
0.0221 0.3375 0.3989
0.1872 0.3491 0.7432
0.2354 0.2342 0.3569
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
0.2424 0.9752 0.7824
0.7813 0.2391 0.0221
0.9126 0.0027 0.9111
0.0123 0.2374 0.2987
0.9871 0.1291 0.5431
0.1354 0.2222 0.1567
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
0.000 0.0000 0.0000
0.0000 0.0000 0.0000
0.0000 0.0000 0.0000
02984 0.8751 0.9823
0.7412 0.1200 0.0131
0.4456 0.2987 0.7891
1 1 1
1 1 1
1 1 1
0 0 0
0 0 0
0 0 0
0 0 0
0 0 0
0 0 0
1 1 1
1 1 1
1 1 1
sparse weight
weight mask
0.0221 0.3375 0.3989
0.1872 0.3491 0.7432
0.2354 0.2342 0.3569
0.0030 0.0012 0.0001
0.0123 0.0081 0.0003
0.0035 0.034 0.0040
0.0012 0.0043 0.0091
0.0045 0.0013 0.0091
0.0098 0.0001 0.0001
0.2424 0.9752 0.7824
0.7813 0.2391 0.0221
0.9126 0.0027 0.9111
dence weight sparse weight
multiply weight with mask
fine-tuning
(update weight)
update update
fine-tuning
(update weight)
整个fine-tuning的过程是通过sparse计
算时得到的各个channel的mask来决定
weight的更新方式。最终得到的weight
依然是sparse,但已经通过调整过了

channel-level pruning中的超参和技巧
论文中提到,整个pruning的过程中λλ和ddsrrddddddss的剪枝力度是超参,需要不断的实验找到最优。λλ表示的是在
loss中L1-norm这个penalty所占的比重。λλ越大就整个模型就会越趋近稀疏
同时,不同力度的channel pruning也会伴随着精度损失的不同。
论文中虽然没有提及,但有一些pruning的经验:
• pruning后的channel尽量控制在64的倍数
• 要记住最大化tensor core的使用
• 对哪些层可以大力度的pruning需要进行sensitive analysis
• 要记住DNN中哪些层是敏感层

Pruning
(sparse-tensor-core)04
Goal: 理解NVIDIA是如果使用sparse tensor core来处理带有稀疏性的矩阵乘法

(快速回顾)自动驾驶中需要关注的电力消耗
[1]Delivering Server-Class Performance at the Edge with NVIDIA Jetson Orin
Peak performance
GPU: 170 TOPS (Sparse INT8), 85TOPS (DENSE INT8)
DLA0: 52.5 TOPS (Sparse INT8), 26.25TOPS (DENSE INT8)
DLA1: 52.5 TOPS (Sparse INT8), 26.25TOPS (DENSE INT8)
Power consumption ~60W
NVIDIA Jetson AGX Orin

Ampere架构中的3rd Generation Tensor core
在Ampere架构(e.g. A100, Jetson AGX Orin)中的第三代Tensor core支持带有sparsity的matrix计算。
更准确来说:
• 支持Fine-grained structured sparsity
• “strctured”表现在,sparsity的pattern是以1x4 vector的大小进行2:4的归零(vector-wise pruning)
• 50%粒度的sparse pruning,理论上可以实现2x的吞吐量的提升

Ampere架构中的3rd Generation Tensor core
一个dence的matrix会以2:4 sparsity的方式进
行剪枝(每4个连续的权重中最小的两个归零)

Ampere架构中的3rd Generation Tensor core
对于已经sparse pruning过的matrix,可以进
行压缩。在memory中只保存非零的weight,
至于哪些weight是零,哪些是非零用一个2-
bits indices来保存(可以把它理解为一种索引)

Ampere架构中的3rd Generation Tensor core
这样一来,weight的大小减半。同时对于activation values,可以通过2-bits indices来决定activation
values中哪些值是参与计算的,哪些是skip掉的(这个过程需要特殊的硬件unit来实现),从而实现2x的
计算吞吐量的提升。

Sparse tensor core做矩阵乘法
Dence Tensor core(FP16)的计算 A(M, K) * B (K, N) = C(M, N)的过程
可以用1 cycle完成一个16x16 * 16x8 = 16 * 8
的矩阵乘法

Dence Tensor core(FP16)的计算 A(M, K) * B (K, N) = C(M, N)的过程
可以用1 cycle完成一个16x16 * 16x8 = 16 * 8
的矩阵乘法
需要用2 cycle完成一个16x32 * 32x8 = 16 * 8
的矩阵乘法
Sparse tensor core做矩阵乘法

Sparse Tensor core(FP16)的计算 A(M, K) * B (K, N) = C(M, N)的过程
但如果说A中的matrix拥有sparsity,是按照
2:4的Patten进行pruning,我们可以重构A
Sparse tensor core做矩阵乘法

Sparse Tensor core(FP16)的计算 A(M, K) * B (K, N) = C(M, N)的过程
但如果说A中的matrix拥有sparsity,是按照
2:4的Patten进行pruning,我们可以重构A
重构后的A的memory占用空间直接减半达到
压缩的效果。我们可以把这里的A理解为
conv和FC中的weight
Sparse tensor core做矩阵乘法

Sparse Tensor core(FP16)的计算 A(M, K) * B (K, N) = C(M, N)的过程
重构后的A的memory占用空间直接减半达到
压缩的效果。我们可以把这里的A理解为
conv和FC中的weight
那么对于B,可以通过索引对B中参与计算的
值进行筛选(也可以理解为对B的重构)。我们
可以把这里的B理解为conv和FC中的
activation values
Sparse tensor core做矩阵乘法

Sparse Tensor core(FP16)的计算 A(M, K) * B (K, N) = C(M, N)的过程
使用dence tensor core需要用2 cycle完成一个
16x32 * 32x8 = 16 * 8的矩阵乘法
用sparse tensor core值需要用1 cycle就可以
完成一个16x32 * 32x8 = 16 * 8的矩阵乘法
Sparse tensor core做矩阵乘法

Ampere架构中的3rd Generation Tensor core
然而这里面很容易忽视的一点就是,为了实现sparse的计算而添加的额外操作的overhead
• compress weight的overhead
• reconstruct activation values的overhead
虽然这些是在硬件上可以完成,从而自动的将0参与的计算全部skip掉,然而这些多余的操作有时会比较
凸显,尤其是当模型并不是很大,参与sparse的计算的激活值不是很大是,使用sparsity的特性做计算
效果不是那么好。目前认为sparse tensor core在NLP领域的加速可能会比较可观。
[1]Accelerating Sparse Deep Neural Networks

<!-- course-full-migration:autodrive:CUDA与TensorRT部署实战课程-6ff550c8 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230715-CUDA与TensorRT部署实战课程 · 第八章

CHAPTER8
CUDA-BEVFUSION部署分析
主  讲:韩君
单 位:早稻田大学
公众号:自动驾驶之心

主要内容
1 分析CUDA-Fusion的优化策略 与环境搭建和测试
2 学习spconv的原理
3 学习导出带有spconv的SCN网络的onnx
4 学习spconv的优化方案 (Explicit GEMM conv)
5 学习spconv的优化方案 (Implicit GEMM conv)
6 学习BEVPool的优化方案
7 分析BEVFusion中各个onnx
8 学习CUDA-BEVFusion 推理框架设计模式
9 CUDA-BEVFusion 代码分析

分析CUDA-Fusion的优
化策略与环境搭建和测试01
Goal: CUDA-BEVFusion介绍,以及搭建部署推理环境以及跑通程序

CUDA-BEVFusion
https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion
CUDA-BEVFusion是NVIDIA的LiDAR_AI_Solution下的其中一个project。针对MIT的
BEVFusion进行CUDA和TensorRT加速,达到较高的推理速度。

BEVFusion
名为BEVFusion的模型有两个
• 北大&阿里推出的BEVFusion
• BEVFusion: A Simple and Robust LiDAR-Camera Fusion Framework
• NeulPS 2022 accepted
• MIT&上海交大推出的BEVFusion (CUDA-BEVFusion选用的是这个)
• Bevfusion: Multi-task multi-sensor fusion with unified bird's-eye view representation
• ICRA 2023 accepted
• 两个都是Camera + LiDAR的融合, 输出是3D检测
• camera部分有camera encoder来获取camera的特征 -> project到BEV feature
• LiDAR部分有LiDAR encoder来获取LiDAR的特征 -> project到BEV feature
• 将两个部分进行融合,在BEV feature空间下进行3D预测
北大版BEVFusion MiT版BEVFusion

BEVFusion(MIT版)
• Camera Encoder
• 可以选择Swin,也可以选择Resnet
• LiDAR Encoder
• 选用的是CenterPoint中的SCN(Sparse Convolution Network)
• Camera-to-BEV
• 预测每个像素的深度分布,之后使用BEVPool转换到BEV空间
• LiDAR-to-BEV
• 提取特征后在Z方向进行flatten,转换到BEV空间
• BEV Encoder
• 将BEV空间下的Camera feature和LiDAR feature融合在一起,通过几个conv来关联起来
• 输出
• 3D detection(x, y, z, w, h, vx, vy, sin, cos, score)
• Segmentation(CUDA-BEVFusion中暂时没有实现)
https://github.com/mit-han-lab/bevfusion
我们需要关注的(跟推理速度有关的几个)
• camera encoder的int8量化学习
• SCN的实现
• BEVPool的实现
(这几个后面有单独的小节讲)

CUDA-BEVFusion的优化方向
https://github.com/mit-han-lab/bevfusion
CUDA-BEVFusion作为BEVFusion的trt推理框架,我们需要先理解在哪些部分做了优化。(这个是我们在阅读代码前需要掌握的)
首先,在量化方面上CUDA-BEVFusion整体上是FP16精度推理的,对于某些部分,可以int8推理。
我们看每一个部分的优化方向
• Camera Encoder:
• 一系列前处理(Normalization, resize这些),使用CUDA加速
• 可支持int8量化(这里的推理时间比重最大)。使用TensorRT加速
• LiDAR Encoder:
• 设计voxelization的CUDA kernel,加速points到voxel的转换。使用CUDA加速
• 自定义spconv的实现,做SCN的前向推理(这里估计没有走TensorRT,而是使用CUDA加速)
• Camera-to-BEV
• 自定义BEVPool的CUDA kernel,加速camera feature->BEV feature的转换。使用CUDA加速
• BEVPool后的BEV feature在通过几个conv进行特征提取。使用TensorRT加速
• LiDAR-to-BEV
• SCN之后的feature就是BEV级别的feature了,所以这里属于LiDAR Encoder的一部分
• BEV Encoder
• 属于fusion的部分。这里可支持int8量化
• 通过几个conv进行融合后的特征提取。使用TensorRT加速
• Head
• 将BEVFeature转换到output能够用的feature。使用TensorRT加速
• 将拿到的output feature进行decode与绘图。使用CUDA加速

CUDA-BEVFusion环境搭建
环境搭建基本上没有什么困难的。按照官方给的README.md一步一步走就好了。如果把前面的课程都跑通了的话,搭建CUDA-
BEVFusion只需要安装一下libprotohub-dev就好了。注意版本要是3.6.1,不然会报错
• ubuntu20.04的话可以apt install libprotobuf-dev,这里面版本的话会是3.6.x。
• 但是如果是ubuntu22.04的话,apt安装的protobuf会版本比较高,这里建议源码安装。需要从github中clone下来,git branch到
3.6.x。也可以clone的时候直接指定版本:
https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion#prerequisites
git clone https://github.com/protocolbuffers/protobuf.git -b 3.6.x

Protobuf 3.6.1安装
• ubuntu20.04的话可以apt install libprotobuf-dev,这里面版本的话会是3.6.x。
• 但是如果是ubuntu22.04的话,apt安装的protobuf会版本比较高,这里建议源码安装。需要从github中clone下来,git branch到
3.6.x。也可以clone的时候直接指定版本:
git clone https://github.com/protocolbuffers/protobuf.git -b 3.6.x

准备工作
下载数据集和模型
感兴趣的可以先用netron看一下model里面的onnx,后面会将

配置环境
修改tools/environment.sh
执行tools/environment.sh
(有的时候SM的信息会不出来,这个时候查看一下nvidia-
smi能不能正常运行,如果不行就重启一下电脑)

创建引擎
注意观察,model里的lidar.backbone.xyz.onnx没有在这里导出成engine。
所以估计针对SCN的推理没有在TensorRT进行
bash/build_trt_engine.sh里调用trtexec来创建引擎,并指定精度

编译 + 推理
通过tools/run.sh来进行make。这里有可能会因为g++的版本会报错。出
现错误建议去github里的issues里找答案

推理结果(效果)

推理结果(overhead分析)
0.23837
2.2399
2.98598
0.02528
2.95117
0.35728
0.61645
1.73363
3.62102
0 0.5 1 1.5 2 2.5 3 3.5 4
[NoSt] CopyLidar
[NoSt] ImageNorm
Lidar Backbone
Camera Depth
Camera Backbone
Camera Bevpool
VTransform
Transfusion
Head BoundingBox
Inference time(ms, total = 12.291ms)
推理环境
• CPU
• Intel i7-6900K @ 3.20GHz
• 64 bit
• 16 core
• GPU
• NVIDIA RTX 3080
整体而言head的部分还是重量级。因为这里面会有一些cpu操作。其次
针对camera的ResNet的backbone也很重。然而camera的分辨率还只是
256*704。工业化需要的分辨率会远大于这个,所以实际落地使用的话
需要的推理时间会更长

学习spconv的原理02
Goal: 理解spconv与普通的conv的区别,计算原理与流程,以及导出onnx我们需
要考虑的事情

举例分析spconv的计算流程
input
(5x5x1)
kernel
(3x3x1x1)
output
(3x3x1)
为了分析spconv的流程,我们用一个最简单的例子来去分析它的流程
• input: 5x5x1
• kernel: 3x3x1x1
• output: 3x3x1
卷积的过程中,stride=1, padding=0

举例分析spconv的计算流程
in0
input
(5x5x1)
kernel
(3x3x1x1)
output
(3x3x1)
假设input中,只有in0中有数据,其余的全部都为0,那么我们可以通过kernel的各种参数,知
道ouput中被in0的值所影响的值只有out0和out1,其余的全部为0
out0 out1

举例分析spconv的计算流程
k0 k1
input
(5x5x1)
kernel
(3x3x1x1)
output
(3x3x1)
所以,我们可以知道in0与out0的计算,需要有k0的参与,in0与out1的计算需要有k1的参与
也就是说: (为了解释方便,省去了bias)
• out0 = in0 * k0
• out1 = in0 * k1
也就是说,我们为了得到3x3x1的output,其实只要计算这两个计算就okay了。我们把这两个
计算暂时称作为两个atomic fuction(原子操作)
out0 out1
in0

举例分析spconv的计算流程
k0 k1
input
(5x5x1)
kernel
(3x3x1x1)
output
(3x3x1)
为了能够在计算过程中,知道都有哪些atomic fuction(原子操作),我们需要以某种方式去存储
这些atomic function。
首先,我们先用table来存储input和output,给这两个table起名叫做“P_in”和”P_out”
out0 out1
v_in key_in
0 (0, 1)
v_out key_out
0 (0, 0)
1 (0, 1)
P_in
P_out
in0

举例分析spconv的计算流程
k0 k1
input
(5x5x1)
kernel
(3x3x1x1)
output
(3x3x1)
其次,我们需要以某种方式把P_in里的每一个元素与P_out里的每一个元素给绑定起来,同时需
要知道P_in与kernel中的哪一个元素计算得到P_out对应的元素。这里我们用一种叫做
Rulebook的方式去存储这种对应关系
out0 out1
v_in key_in
0 (0, 1)
v_out key_out
0 (0, 0)
1 (0, 1)
P_in
P_out
(i, j) count v_in v_out
(-1, -1) 0 0 0
(0, -1) 0 0 1
Rulebook
in0

举例分析spconv的计算流程
k0 k1
input
(5x5x1)
kernel
(3x3x1x1)
output
(3x3x1)
Rulebook中每一行表示一个atomic operation。每一行有四列,第一列(i, j)表示的是kernel中
以(0,0)为中心点的相对坐标,第二列count表示的是这个相对坐标所对应的计算的标号,第三列
和第四列分别表示atomic operation的输入和输出
out0 out1
v_in key_in
0 (0, 1)
v_out key_out
0 (0, 0)
1 (0, 1)
P_in
P_out
(i, j) count v_in v_out
(-1, -1) 0 0 0
(0, -1) 0 0 1
Rulebook
in0

举例分析spconv的计算流程
k0 k1
input
(5x5x1)
kernel
(3x3x1x1)
output
(3x3x1)
这里为了方便,给你in0和k0, k1赋值。那么我们可以通过
rulebook得到的计算变成右边的图。这个就是我们比较熟悉的计
算了
out0 out1
v_in key_in
0 (0, 1)
v_out key_out
0 (0, 0)
1 (0, 1)
P_in
P_out
(i, j) count v_in v_out
(-1, -1) 0 0 0
(0, -1) 0 0 1
Rulebook
0.3 0.4 0.12
0.4 0.9 0.36
x =
x =
in0

k0 k1
k0 k1
in0in0
举例分析spconv的计算流程
k0 k1
input
(5x5x3)
kernel
(3x3x3x1)
output
(3x3x1)
out0 out1
v_in key_in
0 (0, 1)
P_in (i, j) count v_in v_out
(-1, -1) 0 0 0
(0, -1) 0 0 1
Rulebook
v_out key_out
0 (0, 0)
1 (0, 1)
P_out
稍微复杂一点,我们假设input的大小是5x5x3, kernel的
大小是3x3x3x1,那么其实我们在rulebook和table上是
没有变化的,只是计算的过程中维度会变多(乘 -> 乘加)
in0

k0 k1
k0 k1
in0in0
举例分析spconv的计算流程
k0 k1
input
(5x5x3)
kernel
(3x3x3x1)
output
(3x3x1)
稍微复杂一点,我们假设input的大小是5x5x3, kernel的
大小是3x3x3x1,那么其实我们在rulebook和table上是
没有变化的,只是计算的过程中维度会变多(乘 -> 乘加)
out0 out1
v_in key_in
0 (0, 1)
v_out key_out
0 (0, 0)
1 (0, 1)
P_in
P_out
(i, j) count v_in v_out
(-1, -1) 0 0 0
(0, -1) 0 0 1
Rulebook
0.3 0.4 0.1
0.4
0.2
0.1
0.21
0.22
x =
x =0.3 0.4 0.1 0.3
0.2
0.5
in0

out0 out1
k0 k1
k0 k1
in0in0
举例分析spconv的计算流程
k0 k1
input
(5x5x3)
kernel
(3x3x3x2)
output
(3x3x2)
再复杂一点,假设kernel的大小是3x3x3x2,ouput大小
是3x3x2, 那么计算的matrix也会相应的改变,但因为计
算的对应关系没有改变,所以rulebook也不会变
out0 out1
v_in key_in
0 (0, 1)
v_out key_out
0 (0, 0)
1 (0, 1)
P_in
P_out
(i, j) count v_in v_out
(-1, -1) 0 0 0
(0, -1) 0 0 1
Rulebook
k0 k1
k0 k1
k0 k1
in0

out0 out1
k0 k1
k0 k1
in0in0
举例分析spconv的计算流程
k0 k1
input
(5x5x3)
kernel
(3x3x3x2)
output
(3x3x2)
再复杂一点,假设kernel的大小是3x3x3x2,ouput大小
是3x3x2, 那么计算的matrix也会相应的改变,但因为计
算的对应关系没有改变,所以rulebook也不会变
out0 out1
v_in key_in
0 (0, 1)
v_out key_out
0 (0, 0)
1 (0, 1)
P_in
P_out
(i, j) count v_in v_out
(-1, -1) 0 0 0
(0, -1) 0 0 1
Rulebook
k0 k1
k0 k1
k0 k1
0.3 0.4 0.1
0.4 0.3
0.2 0.2
0.1 0.5
0.21 0.22x =
x =0.3 0.4 0.1 0.3 0.4
0.2 0.2
0.5 0.1
0.22 0.21
in0

out0 out1
k0 k1k0 k1in0in0
举例分析spconv的计算流程
k0 k1
input
(5x5x3)
kernel
(3x3x3x2)
output
(3x3x2)
但是如果input中,有数据的点变了,那么对应的table和
rulebook都会改变
out0 out1
out2 out3
in0
in1
k0 k1k0 k1k0 k1

out0 out1
k0 k1k0 k1in0in0
举例分析spconv的计算流程
k0 k1
input
(5x5x3)
kernel
(3x3x3x2)
output
(3x3x2)
但是如果input中,有数据的点变了,那么对应的table和
rulebook都会改变
out0 out1
out2 out3
v_in key_in
0 (0, 1)
1 (4, 3)
v_out key_out
0 (0, 0)
1 (0, 1)
2 (2, 1)
3 (2, 2)
P_in
P_out
(i, j) count v_in v_out
(-1, -1) 0 0 0
(0, -1) 0 0 1
(0, 1) 0 1 2
(1, 1) 0 1 3
Rulebook
in0
in1
k0 k1k0 k1k0 k1

举例分析spconv的计算流程
rulebook变了,所对应的矩阵乘法也会改变
0.3 0.4 0.1
0.4 0.3
0.2 0.2
0.1 0.5
0.21 0.22x =
x =0.3 0.4 0.1 0.3 0.4
0.2 0.2
0.5 0.1
0.22 0.21
0.1 0.3 0.2
0.2 0.4
0.4 0.2
0.3 1.0
0.20 0.30x =
x =0.1 0.3 0.2 0.4 0.2
0.2 0.4
1.0 0.3
0.30 0.20
in0所参与的atomic operation
in1所参与的atomic operation
我们可以看到,通过rulebook或得到的atomic
operation的集合,可以将一个sparse的convolution计
算变成dense的matmul计算

举例分析spconv的计算流程
随着input tensor的size的增大,input的稀疏性就越大,那么通过rulebook转变后得到的dense的
matmul计算所获的的加速效应就越明显。

总结
About 3D sparse convolution
• input/output的tensor是具有稀疏性
• 将input和ouput中的所有点都进行计算的话,计算会很冗长
• 有很多点是无效点,可以skip掉计算
• 需要通过某种方式建立起input – weight – output的关系
• hash table: 保存input和ouput中有数据的点
• rulebook: 保存table中的点和点的对应关系,以及参与计算的权重位置信息
• 在计算的时候,可以通过rulebook来选择性的计算
• 可以将sparse的Conv转换为dense的matmul
• 从而得到加速

总结
BEVFusion中用的spconv的实现是节选自CenterPoint的实现。核心代码在这里:
https://github.com/tianweiy/CenterPoint/blob/master/det3d/models/backbones/scn.py
这个forward的输入和输出的size分别是
• input: 41x1600 x 1200
• output: 2 x 200 x 150
在CUDA-BEVFusion中,在最后又添加了一个
scatter和reshape操作,所以最终是
• input: 41x1440 x 1440
• output: 1x256x180x180

导出带有spconv的网络的onnx需要考虑的事情
在BEVFusion中部署中,SCN需要结合着其他网络部分(ResNet, BEVPool等等)导出成onnx,使用
CUDA, TensorRT进行加速部署,所以我们需要将SCN导出成onnx。然而我们不能按照以往的方式进
行onnx export:
• spconv的onnx节点没有,我们需要自己创建一个
• pytorch -> onnx的过程会对DNN的Forward处理进行trace, 从而得到onnx相对应的计算节点,但
是spconv内部处理复杂,以及layer间的tensor的形式比较特殊,所以没有办法正常导出
解决方案
• 对spconv.conv.SparseConvolution.forward的实现进行重定位,取出spconv推理需要的信息,通
过onnx_helper创建custom node和graph,实现导出

NVIDIA-AI-IOT中开源了SCN的
onnx导出方法,里面使用到了
onnx_helper中的make_node,
make_tensor, make_graph等内容,
建议回顾一下之前的课程。下节课
分析这块导出onnx的代码部分。该
兴趣的人可以先看一下下面的这块
代码
https://github.com/NVIDIA-AI-
IOT/Lidar_AI_Solution/blob/master/libraries/3
DSparseConvolution/tool/centerpoint-
export/exptool.py
导出带有spconv的网络的onnx需要考虑的事情

学习导出带有spconv的
SCN网络的onnx03
Goal:学习利用hook截取spconv的forward,从而自定义onnx算子导出onnx的方法

使用spconv进行SCN的推理测试
https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/libraries/3DSparseConvolution
我们先看看这个小项目中的内容。这个是针对LiDAR点云使用SCN进行特征提取的测试。可以
看看spconv是怎么使用的。

使用spconv进行SCN的推理测试
使用之前搭建好的环境可以在这里直接make fp16来进行SCN的fp16精度的推理。
• input: voxelization后的点云数据(41x1440x1440)
• output: 1x256x180x180的lidar feature map

使用spconv进行SCN的推理测试
精度比较。原本的pytorch的输出和使用spconv的C++推理的输出差异

代码分析
src/main.cpp
读取点云输出和indices,传入给SCN。之后做forward推理
libspconv-1.1.2/include/spconv/engine.hpp
我们能够追踪的只能够到这里,spconv指暴
露了接口,并没有开源内部是如何优化的

导出onnx
workspace中已经有导出好的onnx了,但是
我们可以学习一下他们开源提供的针对
CenterPoint中的SCN是如何导出的。

导出onnx
tool/centerpoint-export/exptool.py
对spconv.conv.SparseConvolution.forward的实现进行重定位,取出spconv推理需要的信息,通过onnx_helper
创建custom node和graph,实现导出。这里用到了hook的概念。为了能够查看导出onnx的过程,这里把
CenterPoint导出Onnx的环境配置起来

CenterPoint导出onnx最小限度环境配置
我们可以在CenterPoint的git repository中找到环境配置的信息。但建议不要按照他们给的配置来,一个是版本太低,
另外spconv的安装会出错,主要也是因为他们提供的spconv的源码安装的cuda对应版本太低,已经没有在被维护了
https://github.com/tianweiy/CenterPoint/blob/master/docs/INSTALL.md

CenterPoint导出onnx最小限度环境配置
我这里配置了一个最小限度的环境搭建,建议按照这个方式来进行安装。如果在CenterPoint下执行pip install –r
requirement.txt的话,会安装训练模型所需要的所有东西,有些是我们导出onnx不需要的,比如opencv-python

CenterPoint导出SCN部分的onnx
配置环境成功以后执行export-scn.py就可以得到scn的onnx了。(先按照3DSparseConvolution中的README.md
把epoch_20.pth和centerpoint-export给放到CenterPoint的目录下)

学习如何通过自定义trace来导出SCN的onnx
CenterPoint/centerpoint-export/exptool.py
导出onnx的核心部分是在register_node中的
make_hook这边。
这个函数的实现让pytorch在forward时候,如
果遇到指定的某一类forward,在执行完
forward以后跳转到自定义的函数里面,执行
onnx.helper.make_node,从而创建onnx

学习如何通过自定义trace来导出SCN的onnx
比如说当model在forward的时候到ReLU的Forward了,那么就将这个forward截取
下来,执行这个symbolic_relu。

学习如何通过自定义trace来导出SCN的onnx
同理,当捕捉到SparseConvolution.forward的时候,会
跳转到这个symbolic_sparse_convolution函数中,创建
node,同时给node添加推理需要的参数

学习spconv的优化方案
(Explicit GEMM conv)04
Goal: 理解im2col, Explicit GEMM conv是什么,以及理解spconv中使用Gather和
ScatterAdd做优化的用意是什么

什么是Explicit GEMM Conv
GEMM: General Matrix Multiplication
Explicit GEMM Conv就是把convolution
计算的输入输出通过im2col的方式转换成
matrix,来进行矩阵乘法,可以高效的实现
卷积(CUDA中常用的方法,因为CUDA非常
擅长M*N=P)
https://leonardoaraujosantos.gitbook.io/artificial-inteligence/machine_learning/deep_learning/convolution_layer/making_faster
im2col过程的可视化
(我们可以把它理解为将n维的input, weight以及ouput按照一定规律进行展开成2D,之后利用
cuDNN中的针对矩阵乘法的方法来进行加速)

im2col方法分析(ic=oc=1)
input
(1x5x5)
filter
(1x1x3x3)
output
(1x3x3)
stride=1, pad=0,我们看filter一共需要滑动多少次?

im2col方法分析(ic=oc=1)
input
(1x5x5)
filter
(1x1x3x3)
output
(1x3x3)

im2col方法分析(ic=oc=1)
input
(1x5x5)
filter
(1x1x3x3)
output
(1x3x3)

im2col方法分析(ic=oc=1)
input
(1x5x5)
filter
(1x1x3x3)
output
(1x3x3)

im2col方法分析(ic=oc=1)
input
(1x5x5)
filter
(1x1x3x3)
output
(1x3x3)

im2col方法分析(ic=oc=1)
一共需要滑动9次
每滑动一次input里的9个元素和filter里的9个元素做乘加。
那么这个计算其实等价于一个1x9和9x1的矩阵乘法
input
(1x5x5)
filter
(1x1x3x3)
output
(1x3x3)

im2col方法分析(ic=oc=1)
filter
(1x9)
input
(9x9)
ouput
(1x9)
input
(1x5x5)
filter
(1x1x3x3)
output
(1x3x3)

im2col方法分析(ic=oc=1)
filter
(1x9)
input
(9x9)
ouput
(1x9)
input
(1x5x5)
filter
(1x1x3x3)
output
(1x3x3)

im2col方法分析(ic=oc=1)
filter
(1x9)
input
(9x9)
ouput
(1x9)
input
(1x5x5)
filter
(1x1x3x3)
output
(1x3x3)

im2col方法分析(ic=n, oc=1)
input
(2x5x5)
output
(1x3x3)
filter
(1x2x3x3)
我们考虑一下input channel是n时,im2col是如何变化

filter
(1x18)
input
(18x9)
ouput
(1x9)
我们规定一下
• IC, IH, IW是input的c, h, w大小
• KH, KW是kernel的h, w大小
• OC, OH, OW是output的c, h, w大小
那么filter每滑动一次时,input中与filter参与计算的数量是
• IC * KH * KW = 18
filter滑动的次数是
• (IH – KH + stride) * (IW – KW + stride) = 9
im2col方法分析(ic=n, oc=1)

filter
(1x18)
input
(18x9)
ouput
(1x9)
我们规定一下
• IC, IH, IW是input的c, h, w大小
• KH, KW是kernel的h, w大小
• OC, OH, OW是output的c, h, w大小
那么filter每滑动一次时,input中与filter参与计算的数量是
• IC * KH * KW = 18
filter滑动的次数是
• (IH – KH + stride) * (IW – KW + stride) = 9
im2col方法分析(ic=n, oc=1)

im2col方法分析(ic=n, oc=m)
input
(2x5x5)
output
(2x3x3)
filter
(3x2x3x3)
我们考虑一下input channel是n, output channel是m时,im2col是如何变化

filter
(3x18)
input
(18x9)
ouput
(3x9)
我们规定一下
• IC, IH, IW是input的c, h, w大小
• KH, KW是kernel的h, w大小
• OC, OH, OW是output的c, h, w大小
那么filter每滑动一次时,input中与filter参与计算的数量是
• IC * KH * KW = 18
filter滑动的次数是
• (IH – KH + stride) * (IW – KW + stride) = 9
filter的个数是
• OC
im2col方法分析(ic=n, oc=1)

filter
(3x18)
input
(18x9)
ouput
(3x9)
我们规定一下
• IC, IH, IW是input的c, h, w大小
• KH, KW是kernel的h, w大小
• OC, OH, OW是output的c, h, w大小
那么filter每滑动一次时,input中与filter参与计算的数量是
• IC * KH * KW = 18
filter滑动的次数是
• (IH – KH + stride) * (IW – KW + stride) = 9
filter的个数是
• OC
im2col方法分析(ic=n, oc=1)

什么是Explicit GEMM Conv
由此可见,我们是可以把参与conv计算的激活值、权重以及输出给放
在一个矩阵里,用矩阵乘法的方式去计算conv(M * N = P)
M(激活值)的大小: (OC *(IC * KH * KW))
N(权重)的大小:     ((IC * KH * KW) * (OH * OW))
P(输出)的大小:     OC * (OH * OW)
我们规定一下
• IC, IH, IW是input的c, h, w大小
• KH, KW是kernel的h, w大小
• OC, OH, OW是output的c, h, w大小
那么filter每滑动一次时,input中与filter参与计算的数量是
• IC * KH * KW = 18
filter滑动的次数是
• (IH – KH + stride) * (IW – KW + stride) = 9
filter的个数是
• OC
OC
IC * KH * KW
IC * KH * KW
OH * OW
OH * OW
OCExplicit GEMM Conv就是显性的分配额外的空
间用来做im2col的处理,将N维的数据转为2维,
并用优化过的矩阵乘法算法来加速

spconv是如何使用Explicit GEMM Conv的
对于spconv的加速,推荐一个git repository:
https://github.com/traveller59/spconv
这里采用的方式是Explicit GEMM Conv,对稀疏矩阵乘法做了很大程度上的加速。最新的spconv2.3已经支持int8
CenterPoint中的spconv使
用的就是这个repository
traveller59的spconv实现
(有针对CPU和GPU的)

spconv是如何使用Explicit GEMM Conv的
https://github.com/traveller59/spconv/blob/master/docs/spconv2_algo.pdf
这里的spconv的实现方法和之前讲的
spconv的实现有点不一样,我们看到
filter在滑动的过程中,只要捕捉到
input中有数据,那么那片input的所有
数据都会参与GEMM计算。
比如说,左边的例子中有效点只有5个,
但是参与计算的点的总数有45个,其
中40个都是无效计算,因为input中这
些点是0

spconv是如何使用Explicit GEMM Conv的
https://github.com/traveller59/spconv/blob/master/docs/spconv2_algo.pdf
traveller提供的解决方案是使用
Gather和ScatterAdd。
通过Gather将input中参与计算但没有
意义的0点数据去除掉,只留下有用的
数据(e.g. 45个点->5个点)。这样
GEMM的计算会变的更加dence
GEMM计算完了以后,再通过
ScatterAdd将0点添加回去。(e.g. 6个
点变成9个点 )

使用Explicit GEMM Conv处理spconv的优缺点
使用Gather和ScatterAdd的方式来用Explicit GEMM Conv的方式解决spconv可以很大程度上加速稀疏卷积。但
是其实这里有一个地方需要考虑的是:为了做im2col的额外的空间开辟所产生的开销,导致会有一些不必要的
memory R/W,这个地方容易成为瓶颈。
可以用Implicit GEMM Conv来跳过im2col的步骤,进一步加速spconv。(下一节的内容)
swATOP: Automatically Optimizing Deep Learning Operators on SW26010 Many-Core Processor

学习spconv的优化方案
(Implicit GEMM conv)05
Goal: 理解Implicit GEMM Conv与Explicit GEMM Conv的区别,跳过im2col计算索引
的方法,以及与spconv的关联性

什么是Implicit GEMM Conv
swATOP: Automatically Optimizing Deep Learning Operators on SW26010 Many-Core Processor
Explicit GEMM Conv的过程会需要为im2col分配额外的空间。这一部分会造成一定的overhead
但是其实对于n维的tensor,以及im2col转换后的matrix,其实我们是可以计算得到对应关系的。也就是说
M(i, k) = input(cin, ih, iw)
N(k, j) = weight(cout, cin, kh, kw)
P(i, j) = output(cout, oh, ow)
换句话说,即便不用做im2col,只要知道这个对应关系,也就是索引,我们就可以把
input(cin, ih, iw) * weight(cout, cin, kh, kw) = output(cout, oh, ow)
转换成
M(i, k) * N(k, j) = P(i, j)
从而避免im2col的额外开销。预先把数据按照索引把数据global memory放到shared memory中做warp级别的
加速。结合cutlass可以在Tensor Core上高速实现GEMM计算

什么是Implicit GEMM Conv
Implicit GEMM Conv的关键点是如何找到这个n维tensor和2D matrix的对应关系
这里可以稍微思考一下。这个转换比较有意思

Explicit GEMM Conv
回顾一下Explicit GEMM Conv

Explicit GEMM Conv
我们可以手动实现一个ExplicitGEMMConv在im2col之后的计算

Implicit GEMM Conv
我们规定一下
• input, filter, output是n维的tensor
• N, M, P是2维的matrix
• N, M, P分别是input, filter, output通过im2col得到的matrix
• IC, IH, IW是input的c, h, w大小
• KH, KW是kernel的h, w大小
• OC, OH, OW是output的c, h, w大小
• ic, ih, iw分别是input在c, h, w上的索引
• kh, kw分别是kernel在h, w上的索引
• oc, oh, ow分别是output在c, h, w上索引
• i是P和M在y方向的索引,
• j是P和N在x方向的索引
• k是M在x方向,N在y方向的索引

Implicit GEMM Conv
我们规定一下
• 为了方便,不考虑batch维度
• input, filter, output是n维的tensor
• N, M, P是2维的matrix
• N, M, P分别是input, filter, output通过im2col得到的matrix
• IC, IH, IW是input的c, h, w大小
• KH, KW是kernel的h, w大小
• OC, OH, OW是output的c, h, w大小
• ic, ih, iw分别是input在c, h, w上的索引
• kh, kw分别是kernel在h, w上的索引
• oc, oh, ow分别是output在c, h, w上索引
• i是P和M在y方向的索引,
• j是P和N在x方向的索引
• k是M在x方向,N在y方向的索引
那么对于P和output,我们可以得到这个关系
• oc = i
• oh = j / OW
• ow = j % OW
可以得到 P(i, j) = output(oc, oh, ow)

Implicit GEMM Conv
我们规定一下
• 为了方便,不考虑batch维度
• input, filter, output是n维的tensor
• N, M, P是2维的matrix
• N, M, P分别是input, filter, output通过im2col得到的matrix
• IC, IH, IW是input的c, h, w大小
• KH, KW是kernel的h, w大小
• OC, OH, OW是output的c, h, w大小
• ic, ih, iw分别是input在c, h, w上的索引
• kh, kw分别是kernel在h, w上的索引
• oc, oh, ow分别是output在c, h, w上索引
• i是P和M在y方向的索引,
• j是P和N在x方向的索引
• k是M在x方向,N在y方向的索引
那么对于M和filter,我们可以得到这个关系
• ic = k / (KH * KW)
• kh = (k % (KH * KW)) / KW
• kw = (k % (KH * KW)) % KW
• oc = i
可以得到 M(i, k) = filter(oc, ic, kh, kw)

Implicit GEMM Conv
我们规定一下
• 为了方便,不考虑batch维度
• input, filter, output是n维的tensor
• N, M, P是2维的matrix
• N, M, P分别是input, filter, output通过im2col得到的matrix
• IC, IH, IW是input的c, h, w大小
• KH, KW是kernel的h, w大小
• OC, OH, OW是output的c, h, w大小
• ic, ih, iw分别是input在c, h, w上的索引
• kh, kw分别是kernel在h, w上的索引
• oc, oh, ow分别是output在c, h, w上索引
• i是P和M在y方向的索引,
• j是P和N在x方向的索引
• k是M在x方向,N在y方向的索引
那么对于N和input,我们可以得到这个关系
• ic = k / (KH * KW)
• ih = oh + kh
= j / OW + (k % (KH * KW)) / KW
• iw = ow + kw
= j % OW + (k % (KH * KW)) % KW
可以得到 N(k, j) = input(ic, ih, iw)

Implicit GEMM Conv
ih = j / OW + (k % (KH * KW)) / KW
iw = j % OW + (k % (KH * KW)) % KW
ic = k / (KH * KW)
kh = (k % (KH * KW)) / KW
kw = (k % (KH * KW)) % KW
oc = I
oh = j / OW
ow = j % OW
那么我们可以利用这个关系修改一下我们的程序
(注意, 相比于Explicit GEMM Conv, im2col的部分没了)

Implicit GEMM Conv VS. Explicit GEMM Conv
ExplicitGEMMConv(左)和ImplicitGEMMConv(右)的实现比较
由于ImplicitGEMMConv可以省去im2col,所以少了额外的开销

Implicit GEMM Conv优化
左边这个仅仅是CPU上的一个模拟ImplicitGemmConv的实现,
要在GPU上跑的话,需要把这个程序加速,比如说
• (回顾之前的内容这里思考一下)

Implicit GEMM Conv优化
左边这个仅仅是CPU上的一个模拟ImplicitGemmConv的实现,
要在GPU上跑的话,需要把这个程序加速,比如说
• 使用tilling
• 结合硬件合理调整grid size和block size
• warpGEMM加速
• 使用shared memory
• 更改shared memory上的data layout来避免bank conflict
• 更改global meory上的data layout来实现合并访存
• 预处理偏移量来删除除法和求余
• 通过wmma调用Tensor Core
• 使用CUTLASS(*)
• ...
这部分使用CUTLASS优化要展开将的话会有太多的内容,目前
我们只要知道ImplicitGEMMConv的基本思路就好。感兴趣的
可以读一下CUDA的官法文档
(*)CUTLASS是NVIDIA推出的针对矩阵乘法的模版库。里面有
很多针对矩阵乘法优化的C++模版类,可以自定义高效算子

ih = j / OW + (k % (KH * KW)) / KW
iw = j % OW + (k % (KH * KW)) % KW
ic = k / (KH * KW)
kh = (k % (KH * KW)) / KW
kw = (k % (KH * KW)) % KW
oc = I
oh = j / OW
ow = j % OW
spconv和Implicit GEMM Conv
回归正题,回顾一下稀疏点云的spconv处理的话,我们可以发现spconv的方案与Implicit GEMM Conv有一定的类
似度。两者都是通过索引来寻找需要计算的数据。那么是否可以将spconv中的rulebook里各类atomic operation
的数据通过类似于LUT(Look up table)的方式保存起来后传递给Implicit GEMM Conv来做计算呢?
spconv的设计思路 Implicit GEMM Conv
traveller59的spconv也有使用Implicit GEMM
conv的方法,感兴趣的可以调查一下
https://github.com/traveller59/spconv/blob/m
aster/example/libspconv/main.cu

spconv和Implicit GEMM Conv
CUTLASS提供了有关Implicit GEMM Conv的模版函数,方便我们自定义很多优化方案,自由度比较高。感兴趣的
同学可以读一下这里,里面有很多优化思路可以参考。上手难度比较高,需要有一定的优化背景
https://github.com/NVIDIA/cutlass/blob/main/media/docs/implicit_gemm_convolution.md

学习BEVPool的优化方案06
Goal: 学习BEVPool是什么,LSS的2D到BEV的投影方法,BEVFusion和CUDA-
BEVFusion中对BEVPool的加速方案

BEVPool
我们在谈BEVPool之前,我们先看一下Camera视角下提取完特征图之后干了什么
我们需要将Camera feature给project到BEV Grid下,从特征图的形状来说就是:
[6, 32, 88, 80] ->  [1, 80, 360, 360]
([cameraB,cameraH, cameraW, cameraC] ->  [bevB, cameraC, bevH, hevW])
然而这里出现几个问题
• Camera -> BEV的映射是一个2D->3D的映射,然而Camera没有深度方向的特征?
• 假设BEV Grid的大小是180 x 180, 那么每一个grid对应是哪个camera上的哪一个坐标?
BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird’s-Eye View Representation

要将Camera视角转换到BEV视角,也就是2D到3D的转换,很多BEV论文的方案都参考了LSS[*]的方案,也就是
对camera上的每一个像素,除了抽取特征图,还需要沿着camera ray的方向预测D个深度概率。这也就是为什
么camera backbone有两个output
[*]Lift, Splat, Shoot: Encoding Images From Arbitrary Camera Rigs by Implicitly Unprojecting to 3D
LSS(上)和BEVFusion(下)中对每一个点Camera ray预测深度分布的解释。
两者的思路是差不多的
Output:
camera feature: 80ch
depth feature: 118ch
depth的feature:
• [N, D, H, W]
• (这里D表示对每一个
特征像素D个deph的
概率分布)
camera的feature:
• [N, H, W, C]
BEVPool

将depth的feature[N, D, H, W]与camera的feature[N, H, W, C]进行内积,可以得到[N, D, H, W, C]维度的特征图。
由于这个特征图是具有3D信息的,所以论文中比较喜欢用“camera feature point cloud”来表示这个特征
Output:
camera feature: 80ch
depth feature: 118ch
depth的feature:
• [N, D, H, W]
• (这里D表示对每一个
特征像素D个deph的
概率分布)
camera的feature:
• [N, H, W, C]
内积之后得到的[N, D, H, W, C]
可以理解为:
在第n个camera上(x, y)坐标上
的第z个深度,有C和feature
这里需要注意的是:[N, D, H, W]
里的数据由于是经过softmax的,
所以除了某个坐标被准确估测到
的z坐标的概率很高以外,其余的
z坐标的概率会很低。这些z方向
的概率信息与camera feature内
积后,就会代表每一个z坐标上的
camera feature会有不同的比重
BEVPool

不考虑C方向的维度, [N, D, H, W, C]其实代表了三维空间上的N * D * H * W个点。我们可以假设这个是”伪点云”,那
么我们可以把他这些“点”给投影到BEV空间上[1, C, BH, BW]。不考虑C方向的维度,BEV的坐标的个是BH * BW个。
BH * BW是远小于N * D * H * W的,以BEVFusion为例, BW = BW = 360, N=6, D=118, H=32, W = 88。所以
BH * BW          =  129,600 (大约13万)
N * D * H * W  =  1,993,728(大约200万)
注意这里面的投影的方法其实是可以通过相机内外参算出来的
BW
BHx * C
BEVPool

将camera feature point cloud的点投影到BEV空间有,就意味着BEV中每一个grid可以有多个camera feature point
cloud的点,所以这也就形成了体素化。每一个点有C个feature,那么一个grid中会有 x * C个数据。
那么将映射到每一个grid里的所有的点进行相加,就可以只剩下一个点,也就是1 * C个数据,那么结合grid的数量,最
终形成的BEG feature的大小就是[1, C, BH, BW]
BW
BH
x * C
BW
BH
C
BEVPool
grid0 grid0 grid0 grid0 grid1 grid grid2 ... gridN
feat.0 feat.0 feat.0 feat.0 feat.0 feat.0 feat.0 ... feat.0
feat.1 feat.1 feat.1 feat.1 feat.1 feat.1 feat.1 ... feat.1
... ... ... ... ... ... ... ... ...
feat.C-1 feat.C-1 feat.C-1 feat.C-1 feat.C-1 feat.C-1 feat.C-1 ... feat.C-1
grid0 grid1 grid2 ... gridN
feat.0 feat.0 feat.0 ... feat.0
feat.1 feat.1 feat.1 ... feat.1
... ... ... ... ...
feat.C-1 feat.C-1 feat.C-1 ... feat.C-1

总结下来,BEVPool有这么几个流程
• 将camera feature和depth feather内积,得到camera feature point cloud
• 将camera feature point cloud里的所有点project到BEV grid里(对于越界的不投影)
• 将一个BEV grid里的所有点进行相加
• 最终得到[1, C, BH, BW]维度的BEV feature,可以用于后续处理
BEVPool

总结下来,BEVPool有这么几个流程
• 将camera feature和depth feather内积,得到camera feature point cloud
• 将camera feature point cloud里的所有点project到BEV grid里(对于越界的不投影)
• 将一个BEV grid里的所有点进行相加
• 最终得到[1, C, BH, BW]维度的BEV feature,可以用于后续处理
BEVPool
(思考)我们思考一下,这个过程的计算量是有多少

总结下来,BEVPool有这么几个流程
• 将camera feature和depth feather内积,得到camera feature point cloud
• 将camera feature point cloud里的所有点project到BEV grid里(对于越界的不投影)
• 将一个BEV grid里的所有点进行相加
• 最终得到[1, C, BH, BW]维度的BEV feature,可以用于后续处理
BEVPool
(思考)我们思考一下,这个过程的计算量是有多少
BH * BW          =  129,600 (大约13万)
N * D * H * W  =  1,993,728(大约200万)
也就是说有接近200万个点需要做这一系列计算,这个耗时是非常大的
BEVFusion的论文里说,整个推理过程中,BEVPool需要500ms,其
余的所有部分需要100ms

BEVFusion和CUDA-BEVFusion中的BEVPool
BEVFusion和CUDA-BEVFusion中对这一部分做了加速
• Precomputation
• Interval Reduction

BEVFusion和CUDA-BEVFusion中的BEVPool优化
BEVFusion和CUDA-BEVFusion中对这一部分做了加速
• Precomputation
• Interval Reduction
如果说相机内外参固定,camera在预测depth的时候的D的数量也是固定的,那么BEVGrid中每一个grid所对应的相机
中的坐标也是固定的,不同场景的推理都是一样的。那么camera中的特征坐标和BEV中的grid的索引是可以提前计算出
来的。比如说grid[20]中包含的点有camera中的
[n1, d1, h1, w1, C], [n1, d4, h7, w9, C], [n2, d10, h8, w90, C], ........ [n4, d81, h90, w30, C]
由于这个关系是不会变的,所以不需要在推理的时候计算这个对应关系,而是在初始化的时候把这个对应关系计算出来,
之后对每一个grid处理的时候,找相应的特征坐标的点就好了。可以省去大量计算

BEVFusion和CUDA-BEVFusion中的BEVPool优化
BEVFusion和CUDA-BEVFusion中对这一部分做了加速
• Precomputation
• Interval Reduction
对于求和的部分,每一个thread负责一个grid里的所有计算,包括求和,内积这些。可以用一个kernel完成
grid0 grid0 grid0 grid0 grid1 grid grid2 ... gridN
feat.0 feat.0 feat.0 feat.0 feat.0 feat.0 feat.0 ... feat.0
feat.1 feat.1 feat.1 feat.1 feat.1 feat.1 feat.1 ... feat.1
... ... ... ... ... ... ... ... ...
feat.C-1 feat.C-1 feat.C-1 feat.C-1 feat.C-1 feat.C-1 feat.C-1 ... feat.C-1
grid0 grid1 grid2 ... gridN
feat.0 feat.0 feat.0 ... feat.0
feat.1 feat.1 feat.1 ... feat.1
... ... ... ... ...
feat.C-1 feat.C-1 feat.C-1 ... feat.C-1
thread0 thread1 thread2 ... threadN
grid0 grid0 grid0 grid0 grid1 grid grid2 ... gridN
feat.0 feat.0 feat.0 feat.0 feat.0 feat.0 feat.0 ... feat.0
feat.1 feat.1 feat.1 feat.1 feat.1 feat.1 feat.1 ... feat.1
... ... ... ... ... ... ... ... ...
feat.C-1 feat.C-1 feat.C-1 feat.C-1 feat.C-1 feat.C-1 feat.C-1 ... feat.C-1
thread0 thread1 thread2 ... threadN
grid0 grid1 grid2 ... gridN
feat.0 feat.0 feat.0 ... feat.0
feat.1 feat.1 feat.1 ... feat.1
... ... ... ... ...
feat.C-1 feat.C-1 feat.C-1 ... feat.C-1

BEVFusion和CUDA-BEVFusion中的BEVPool优化
我们可以在CUDA-BEVFusion的代码中找到这些计算的存在
• Precomputation
• Interval Reduction
src/bevfusion/camera-geometry.cu
(在main函数中的初始化时,读取相机内外参后通过update可以调用到这个kernel做预处理)

BEVFusion和CUDA-BEVFusion中的BEVPool优化
我们可以在CUDA-BEVFusion的代码中找到这些计算的存在
• Precomputation
• Interval Reduction
src/bevfusion/camera-bevpool.cu
(在bevpool进行forward时,调用这个kernel做accumulate,可以看到这一部分的实现本身非常简单)

分析BEVFusion中各个
onnx
07
Goal: 分析CUDA-BEVFusion中各个onnx的输入输出,以及网络架构

camera.backbone.onnx(fp16)
input1: camera
image(RGB)
6 camera, 3*256 * 704
input2: camera depth image
(1ch)
6 camera, 1*256 * 704
Output:
camera feature: 80ch
depth feature: 118ch
整体而言针对这里的
overhead很高
Camera backbone部分fp16的情况下需要看的东西并不是很多。需要注意的是
input有两个,一个是camera,一个是LiDAR到camera的1ch depth map。ouput也
是有两个,一个是camera feature(32ch),一个是depth feature(118ch)

camera.backbone.onnx(int8)
input1: camera
image(RGB)
6 camera, 3*256 * 704
input2: camera depth image
(1ch)
6 camera, 1*256 * 704
Output:
camera feature: 80ch
depth feature: 118ch
Camera backbone部分如果是int8的话,我们可以看到在每一个conv
前面都添加了Q/DQ节点,每一个Q/DQ节点都有对应的scale和
zero_shift。我们可以知道这一部分是经过QAT学习的。(有关QAT学
习如何添加这些Q/DQ节点后面会介绍)。其余的没有变化

camera.vtransform.onnx(fp16)
output:
80 * 360 * 360 -> 80 *180 * 180
(将Camera的ResNet的backbone的输出特征图转换为
BEV Grid的特征图)
camera vtransform的部分只有fp16的onnx,需要看的东西并不是很多。需要注意
的是,这个vtransform是针对backbone中输出进行的。三个conv,将360x360大
小的input feature进行特征学习,downsample到180x180

fuser.onnx(fp16)
input:
投影在BEV空间的feature map
(camera是80ch, lidar是256ch)
估计因为点云是sparse的,所以需要更大的channel size
output:
通过多个Conv来将camera端的feature和lidar端的
feature进行融合,最终得到180x180 Grid size的
BEV特征。ch大小是512
fuser.onnx的fp16模型比较简单。相比于BEVFormer,BEVFusion的融合部分整体上只有convolution而没有
像BEVFormer的attention(spartial, temporal)。并且整体上相比于backbone而言,模型的深度也很浅。并且
只有一个BN。所有的kernel都是3x3

fuser.onnx(int8)
input:
投影在BEV空间的feature map
(camera是80ch, lidar是256ch)
估计因为点云是sparse的,所以需要更大的channel size
output:
通过多个Conv来将camera端的feature和lidar端的
feature进行融合,最终得到180x180 Grid size的
BEV特征。ch大小是512
fuser.onnx的int8模型会稍微复杂一点。跟camera.backbone(int8)一样,每一个conv前都有Q/DQ节点。所以这
里的fuser也是经过QAT进行学习的到的。这里的权重已经能够以某种程度上适应了fp32->int8的量化误差

lidar.backbone.xyz.onnx
output:
BEV-Grid: 256*180*180input:点云tensor
lidar.backbone.xyz的onnx比较特殊,这里使用的是自定义onnx节点。有两个自定义节点
• SparseConvolution
• ScatterDense
所以在推理的时候会根据自定义onnx节点里的信息,和输入tensor的信息进行推理

head.bbox.onnx(fp16)
input:
在BEV空间上生成的特征图
output:
输出在BEV空间上的3D Bbox的各种信息
(高度、深度、坐标、得分等等)
head.bbox部分是fp16推理的,以fuser后的到的512x180x180的feature map进行前向处理。这里的
forward过程的onnx详细部分没有必要看,我们只需要知道输出都有哪些
• height: [dim, 1, 200] (z方向上的大小)
• dim: [dim, 3, 200] (x,y,z)
• rot: [dim, 2, 200] (rotation)
• reg: [dim, 2, 200] (x, y方向上的大小)
• vel: [dim, 2, 200] (速度。vx, vy,用来表示在那个方向移动)
• score: [dim, 10, 200] (class confidence)

学习CUDA-BEVFusion
推理框架设计模式
08
Goal: 理解大项目C++推理框架阅读代码的技巧,以及CUDA-BEVFusion中的设计
模式,命名空间/接口类/实现类的设计用意

回顾一下RAII是什么
RAII in C++, RAII is one of the patterns in C++ to manage resources.

实现类,接口类与命名空间
class A
func1()
func2()
func3()
func4()
...
funcN()
main func1(), func2(), ... funcN()

class A
func1()
func2()
main func1(), func2()
class AImplement
func3()
func4()
func5()
...
funcN()
func3(), func4(), ... funcN()
实现类,接口类与命名空间

class A
initialization()
forward()
main initialization()
class AImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
init_step1(), ... init_stepn()
实现类,接口类与命名空间

class A
initialization()
forward()
main forward()
class AImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
forword_step1(), ...
forword_stepn()
实现类,接口类与命名空间

class A
initialization()
forward()
main
class AImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
class B
initialization()
forward()
class BImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
class C
initialization()
forward()
class CImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
class D
initialization()
forward()
class DImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
实现类,接口类与命名空间

class A
initialization()
forward()
class CoreImplement
init_A()
init_B()
init_C()
init_D()
forward_A()
forward_B()
forward_C()
forward_D()
class AImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
class B
initialization()
forward()
class BImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
class C
initialization()
forward()
class CImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
class D
initialization()
forward()
class DImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
class Core
initialization()
forward()
main
实现类,接口类与命名空间

class A
initialization()
forward()
class CoreImplement
init_A()
init_B()
init_C()
init_D()
forward_A()
forward_B()
forward_C()
forward_D()
class AImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
class B
initialization()
forward()
class BImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
class C
initialization()
forward()
class CImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
class D
initialization()
forward()
class DImplement
init_step1()  forward_step1()
init_step2()  forward_step2()
init_step3()  forward_step3()
...                   ...
init_stepn()  forward_step0()
class Core
initialization()
forward()
main
namespace alpha
namespace beta
namespace gamma
实现类,接口类与命名空间

transbbox
headfuserlidarcamera
bevfusion
TensorRT
CUDA-BEVFusion设计框架(namespace)
namespace

Backbone
BEVPool
Depth
Geometry
Normalization
VTransform
TransBBox
transbboxSCN
Voxelization
Transfusion
headfuserlidarcamera
bevfusion Core
TensorRT Engine
CUDA-BEVFusion设计框架(接口类)
namespace
接口类

Backbone
Backbone
Implement
BEVPool
BEVPool
Implement
Depth
Depth
Implement
Geometry
Geometry
Implement
Normalization
Normalization
Implement
VTransform
Vtransform
Implement
TransBBox
TransBBox
Implement
transbboxSCN
SCN
Implement
Voxelization
Voxelization
Implement
Transfusion
Transfusion
Implement
headfuserlidarcamera
bevfusion Core Core Implement
TensorRT Engine Engine Implement
CUDA-BEVFusion设计框架(实现类)
namespace
接口类
实现类

CUDA-BEVFusion设计框架(各个类负责的内容)
namespace class description
core Core, CoreImplement main的接口部分,通过core调用其他接口类
camera
Backbone, BackboneImplement Camera backbone的DNN推理
BEVPool, BEVPoolImplement Camera到BEVGrid上的投影,CUDA加速
Depth, DepthImplement LiDAR点云到Camera上的投影,CUDA加速
Geometry, GeometryImplement Camera到ego到BEV这个过程的投影计算,CUDA加速
Normalization, NormalizationImplement 图像预处理,CUDA加速
VTransform, VTransformImplement Camera Vtrans的DNN推理
lidar
SCN, SCNImplement 调用voxelization,LiDAR SCN推理,使用自定义的CUDA加速
Voxelization, VoxelizationImplement 点云预处理,使用CUDA对做体素化加速,CUDA加速
fuser Transfusion, TransfusionImplement Fuser DNN的推理
head TransBBox,TransBBoxImplement head DNN的推理,以及后处理(decode与绘图等等)
TensorRT Engine, EngineImplement 反序列化TensorRT推理引擎,创建context, runtime这些

CUDA-BEVFusion中的接口函数和实现类(RAII模式初始化)
Core
(class)
bevfusion
(namespace)
create_backbone
create_bevpool
create_vtransform
create_normalization
create_depth
create_geometry
create_scn
create_voxelization
create_transfusion
create_core
create_transbbox
Core
Implement
(class)
创建Impl类的instance
之后初始化Impl类
BackboneImplement
(class)
VTransformImplement
(class)
NormalizationImplement
(class)
DeptImplementh
(class)
GeometryImplement
(class)
SCNImplement
(class)
VoxelizationImplement
(class)
TransfusionImplement
(class)
TransBBoImplement
(class)
BevPoolImplement
(class)
创建Impl类的instance
之后初始化Impl类
创建Impl类的instance
之后初始化Impl类
创建Impl类的instance
之后初始化Impl类
创建Impl类的instance
之后初始化Impl类
创建Impl类的instance
之后初始化Impl类
创建Impl类的instance
之后初始化Impl类
创建Impl类的instance
之后初始化Impl类
创建Impl类的instance
之后初始化Impl类
创建Impl类的instance
之后初始化Impl类
创建Impl类的instance
之后初始化Impl类
Backbone
(class)
VTransform
(class)
Normalization
(class)
Depth
(class)
Geometry
(class)
SCN
(class)
Voxelization
(class)
Transfusion
(class)
TransBBox
(class)
BevPool
(class)
head
(namespace)
fuser
(namespace)
lidar
(namespace)
camera
(namespace)

src/bevfusion/bevfusion.cpp
CUDA-BEVFusion中的接口函数和实现类(RAII模式初始化)

CUDA-BEVFusion中的接口函数和实现类(forward)
Core
(class)
Core
Implement
(class)
forward()
Backbone
(class)
VTransform
(class)
Normalization
(class)
Depth
(class)
SCN
(class)
Voxelization
(class)
Transfusion
(class)
TransBBox
(class)
BevPool
(class)
forward()
forward()
forward()
forward()
forward()
forward()
forward()
forward()
forward()
forward()
(function)
forward()
(function)
forward()
(function)
forward()
(function)
forward()
(function)
forward()
(function)
forward()
(function)
forward()
(function)
forward()
(function)
forward()
forward()
forward()
forward()
forward()
forward()
forward()
forward()
forward()
BackboneImplement
(class)
VTransformImplement
(class)
NormalizationImplement
(class)
DeptImplementh
(class)
SCNImplement
(class)
VoxelizationImplement
(class)
TransfusionImplement
(class)
TransBBoImplement
(class)
BevPoolImplement
(class)
forward()

CUDA-BEVFusion中的接口函数和实现类(forward)
src/bevfusion/bevfusion.cpp

CUDA-BEVFusion
代码分析
09
Goal: 结合视频分析代码

这一部分主要看视频理解,结合着上节课的CUDA-BEVFusion的推理框架
设计,学习高效阅读大项目时的技巧

<!-- course-full-migration:autodrive:BEV模型部署全栈教程-3D检测+车道线+Occ-255f600e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240610-BEV模型部署全栈教程（3D检测+车道线+Occ） · 基于bev模型障碍物跟踪实战

七、基于BEV模型障碍物跟踪实战
主  讲:小庄
公众号:自动驾驶之心

主要内容
1 障碍物跟踪任务介绍
3 障碍物跟踪的评价指标
4 障碍物跟踪方法介绍
5 卡尔曼滤波算法介绍
6 运动模型详解
2 障碍物跟踪数据集介绍
7 BEV障碍物跟踪实战

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

1)障碍物跟踪任务介绍
自动驾驶之心
www.zdjszx.com
在自动驾驶领域中,障碍物跟踪是指对
在不同时刻观测到的多个目标(车辆、行人、
锥桶等),进行关联和跟踪,以便获得每个
目标准确的的位置、尺寸、速度、方向、类
别等状态信息,服务于下游的预测、决策、
规划等模块。

1)障碍物跟踪任务介绍
自动驾驶之心
www.zdjszx.com
多目标跟踪,一般简称为MOT(Multiple
Object Tracking),也有一些文献称作
MTT(Multiple Target Tracking)。在事先不
知道目标数量的情况下,对视频中的行
人、汽车、动物等多个目标进行检测并
赋予ID进行轨迹跟踪。不同的目标拥有
不同的ID,以便实现后续的轨迹预测、
精准查找等工作。
MOT是计算机视觉领域的一项关键技术
,在自动驾驶、智能监控、行为识别等
方向应用广泛。如左图所示,对于输入
视频,输出目标的跟踪结果,包括目标
包围框和对应的ID编号。理论上,同一
个目标的ID编号保持不变。

1)障碍物跟踪任务介绍
自动驾驶之心
www.zdjszx.com
✓ 目标模糊、遮挡造成目标外观特征不稳定。
✓ 由于相机运动或目标运动等造成的外观特征,
或运动特征变化。
✓ 目标尺寸小容易造成漏检。
✓ 实时性要求。
难点:
优化措施:
✓ 外观信息和图形信息用于查找全局属性以解决遮挡问题
✓ 分层特征图与传统的多尺度预测技术相结合
✓ 使用轻量化架构

2)自动驾驶跟踪任务数据集
自动驾驶之心
www.zdjszx.com
MOT是最受欢迎的数据集。
MOT16数据集据介绍:
https://zhuanlan.zhihu.com/p/337982608

3)跟踪任务评测指标
自动驾驶之心
www.zdjszx.com
⚫ FP:False Positive,跟踪器检测到了的bounding box但是在ground truth中却不存在bounding box的个数
⚫ FN:False Negative,跟踪器漏检了的bounding box但是在ground truth中存在bounding box的个数。
⚫ IDS/IDSW:也即 ID 发生 switch,常见于两个或多个目标的轨迹交错时,ID发生变化的情形
⚫ MOTA:多目标追踪的准确度(Accuracy)
⚫ MOTP:多目标追踪的精度(Precision)
⚫ AMOTA:MOTA在不同阈值上的均值
⚫ AMOTP:MOTP在不同阈值上的均值
⚫ HOTA:Higher Order Tracking Accuracy,更高阶的准确度度量,含有多个子度量,考虑了更多的评估要素
⚫ MT:mostly tracked,意指多数跟踪数,跟踪部分比例超过80%的轨迹的数量
⚫ ML:mostly lost,意指多数丢失数,丢失部分比例超过80%的轨迹的数量
参考资料:跟踪评测指标学习文档
https://blog.csdn.net/wentinghappyday/article/details/128919982

4)障碍物跟踪方法介绍
自动驾驶之心
www.zdjszx.com
✓ 基于Tracking-by-detection的MOT
✓ 基于检测和跟踪联合的MOT
✓ 基于注意力机制的MOT
✓ 基于图模型的MOT
✓ 基于Transformer的MOT
✓ 基于运动模型的MOT
✓ 基于Siamese Network的MOT

4)障碍物跟踪方法介绍
自动驾驶之心
www.zdjszx.com
基于Tracking-by-detection的MOT

4)障碍物跟踪方法介绍
自动驾驶之心
www.zdjszx.com

4)障碍物跟踪方法介绍
自动驾驶之心
www.zdjszx.com
1. 特征提取
速度
位置
尺寸
朝向
类别
马氏距离
余弦距离
iou序列
类别混淆矩阵
构建数据关联
矩阵
1. 局部最近邻匹配
2. 匈牙利匹配
3. 概率数据关联/多
假设跟踪
2. 相似性计算 3. 数据关联 4. 匹配

4)障碍物跟踪方法介绍
自动驾驶之心
www.zdjszx.com
最优匹配:如何构建N个Tracks和M个measuremen之间的最好匹配关系?
匹配方式分类:
✓ 一对一匹配
✓ 一对多匹配
✓ 多对多匹配
匹配方法分类:
✓ 局部最近邻匹配
✓ 全局最近邻匹配
✓ 多假设
s00 s01 s02 s03 s04
s10 s11 s12 s13 s14
s20 s21 s22 s23 s24
s30 s31 s32 s33 s34
s40 s41 s42 s43 s44
s00 s01 s02 s03 s04
s10 s11 s12 s13 s14
s20 s21 s22 s23 s24
s30 s31 s32 s33 s34
s40 s41 s42 s43 s44
track
measurement

4)障碍物跟踪方法介绍
自动驾驶之心
www.zdjszx.com

5)卡尔曼滤波算法介绍
自动驾驶之心
www.zdjszx.com
性质:
1 卡尔曼滤波是一个算法,它适用于线性、离散和有限维系统。每一个有外部变量的自回归移动平均系统(ARMAX)或可
用有理传递函数表示的系统都可以转换成用状态空间表示的系统,从而能用卡尔曼滤波进行计算。
2 任何一组观测数据都无助于消除x(t)的确定性。增益K(t)也同样地与观测数据无关。
3 当观测数据和状态联合服从高斯分布时用卡尔曼递归公式计算得到的是高斯随机变量的条件均值和条件方差,从而
卡尔曼滤波公式给出了计算状态的条件概率密度的更新过程线性最小方差估计,也就是最小方差估计。

5)卡尔曼滤波算法介绍
自动驾驶之心
www.zdjszx.com
卡尔曼滤波器的优点:
高效性:
卡尔曼滤波器是一种递归算法,可以在实时系统中高效地进行
状态估计。它只需要存储当前时刻的状态估计和误差协方差,而不
需要存储整个观测序列,从而节省了计算资源和存储空间。
鲁棒性:
卡尔曼滤波对系统模型和观测模型的不确定性具有一定的鲁棒
性。即使模型存在一定的误差,卡尔曼滤波仍然能够提供较为准确
的状态估计。此外,卡尔曼滤波还可以通过调整过程噪声和观测噪
声的协方差来适应不同的系统特性。
准确性:
在线性高斯系统下,卡尔曼滤波能够提供最优的状态估计。它
利用最小二乘法最小化估计误差的方差,从而实现对系统状态的准
确估计。
可扩展性:
卡尔曼滤波可以扩展到更复杂的系统,如非线性系统和多变量
系统。通过引入扩展卡尔曼滤波(EKF)和无迹卡尔曼滤波(UKF)
等变体,卡尔曼滤波可以应用于更广泛的领域。
易于实现:
卡尔曼滤波的算法相对简单,易于实现。许多编程语言和数学
软件包都提供了卡尔曼滤波的实现,使得用户可以快速地将其应用
于实际问题。
卡尔曼滤波器的缺点:
线性系统限制:
卡尔曼滤波的基本假设是系统和观测模型是线性的,且
噪声是高斯分布的。然而,在许多实际应用中,系统可能存在
非线性特性,这会导致卡尔曼滤波的估计精度下降。
模型误差敏感性:
卡尔曼滤波对系统模型和观测模型的误差非常敏感。如
果模型存在较大的误差,卡尔曼滤波的估计结果可能会受到很
大的影响。因此,在实际应用中,需要对模型进行精确的建模
和校准。
计算复杂性:
虽然卡尔曼滤波的算法相对简单,但在处理高维系统时,
其计算复杂性可能会变得很高。特别是在扩展卡尔曼滤波和无
迹卡尔曼滤波中,由于需要对非线性函数进行线性化和积分,
计算量可能会显著增加。
初始状态敏感性:
卡尔曼滤波对初始状态的估计非常敏感。如果初始状态
估计不准确,可能会导致滤波器的收敛速度变慢,甚至无法收
敛。因此,在实际应用中,需要对初始状态进行合理的估计和
调整。

5)卡尔曼滤波算法介绍
自动驾驶之心
www.zdjszx.com
无迹卡尔曼滤波(Unscented Kalman Filter, UKF)是一种用于
处理非线性系统状态估计的递归滤波器。相比于扩展卡尔曼
滤波(EKF),UKF在处理非线性问题时通常表现得更为精确
和稳健。它通过一种称为“无迹变换”(Unscented
Transform, UT)的技术来近似非线性函数,从而避免了对雅
可比矩阵的计算,这使得它对非线性系统有更好的适应性。
扩展卡尔曼滤波就是为了解决非线性问题,普通卡尔曼滤
波只能应用于线性空间的问题。当系统为线性高斯模型时,
滤波器能给出最优的估计,但是实际系统总是存在不同程
度的非线性,如平方、三角关系、开方等。对于非线性系
统,可以采用的一种方法是通过线性化方法将非线性系统
转换为近似的线性系统,即为EKF,核心思想是:围绕滤波
值将非线性函数展开成泰勒级数并略去二阶及以上项,得
到一个近似的线性化模型,然后应用卡尔曼滤波完成状态
估计。
卡尔曼滤波算法分类:
KF:在高斯噪声和线性系统假设下,卡尔曼
滤波器能够给出最优的状态估计。
EKF:解决非线性系统问题。
UKF:解决非线性系统问题。

6)运动模型详解
自动驾驶之心
www.zdjszx.com
⚫ 一次模型 (线性运动模型):
✓ CV(恒定速度模型)
✓ CA(恒定加速度模型)
⚫ 二次模型 (非线性运动模型):
✓ CTRV (恒定转率和速度模型)
✓ CTRA(恒定转率和加速度模型)
运动模型分类:
状态预测过程是根据
不同的运动模型来对车辆
目标的状态进行预测。不
同的运动模型是对实际车
辆的运动过程进行一定程
度的简化来构建的。

6)运动模型详解
自动驾驶之心
www.zdjszx.com
恒定速度模型(Constant Velocity, CV)
总结:模型的最大优点是形式简单,当目标机动幅
度很小或采样间隔很短时,目标的运动确实可以有效近似
为匀速运动。但是也正如其名,该模型不适合目标运动发
生频繁或大幅度变化的场合。且该模型假定目标是直线运
动的,并不考虑物体的转弯。

6)运动模型详解
自动驾驶之心
www.zdjszx.com
恒定加速度模型(Constant Acceleration, CA)
总结:CA模型是假定目标是匀加速
直线运动,并不考虑物体的转弯。

6)运动模型详解
自动驾驶之心
www.zdjszx.com
恒定转率和速度模型(CTRV)
总结:CTRV模型假设径向速度是不
变的,角速度是恒定的。在急速转弯
和加减速等场景下不适用。

6)运动模型详解
自动驾驶之心
www.zdjszx.com
恒定转率和加速度模型(CTRA)
总结:相比于CTRV模型,考虑
了径向速度上的速度变化场景。

7)BEV障碍物跟踪实战
自动驾驶之心
www.zdjszx.com
项目地址:https://github.com/ApolloAuto/apollo.git
跟踪模块:modules/perception/lidar_tracking/tracker/
motion滤波文件:
multi_lidar_fusion/mlf_motion_filter.cc
shape滤波文件:
multi_lidar_fusion/mlf_shape_filter.cc
type滤波文件:
multi_lidar_fusion/mlf_type_filter.cc
匹配模块:
multi_lidar_fusion/mlf_track_object_matcher.cc

7)BEV障碍物跟踪实战
自动驾驶之心
www.zdjszx.com
1. 启动脚本:roslaunch
modules/perception/lidar_tracking/launch/li
dar_tracking.launch

7)BEV障碍物跟踪实战
自动驾驶之心
www.zdjszx.com
1. 启动脚本:roslaunch
modules/perception/lidar_tracking/launch/li
dar_tracking.launch

7)BEV障碍物跟踪实战
自动驾驶之心
www.zdjszx.com

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

<!-- course-full-migration:autodrive:BEV模型部署全栈教程-3D检测+车道线+Occ-22b99759 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240610-BEV模型部署全栈教程（3D检测+车道线+Occ） · 4.3 BEVFusion部署实战

2.4.3 BEVFUSION 部署实战
主  讲:小庄
公众号:自动驾驶之心

主要内容 1 TORCH 转ONNX
2 ONNX 转TRT模型
3 C++ 调用TRT模型推理
4 后处理部分
5 实战可视化

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

1)Torch 转ONNX
自动驾驶之心
www.zdjszx.com
ONNX是一个开源的深度学习模型表示法,
旨在提供一个统一的格式,使得不同深
度学习框架之间的模型转换变得简单高
效。
ONNX定义了一个可扩展的计算图模型,
以及内置运算符和标准数据类型的定义。
这使得ONNX模型可以跨平台、跨框架地
进行部署和推理

1)Torch 转ONNX
自动驾驶之心
www.zdjszx.com
model:表示整个 onnx 模型,包括图结构和解
析器版本、opset 版本、导出程序类型
opset 版本即 operator 版本号即 pytorch 的
op(操作算子) 版本
model.graph:表示图结构,通常是 Netron 中
看到的结构
model.graph.node:表示图结构中所有节点如
conv、bn、relu 等
model.graph.initializer:权重数据大都存储在这
里
model.graph.input:模型的输入,它指定了输
入的名称、数据类型和形状
model.graph.output:模型的输出,它指定了输
出的名称、数据类型和形状
Onxx 组件

1)Torch 转ONNX
自动驾驶之心
www.zdjszx.com

1)Torch 转ONNX
自动驾驶之心
www.zdjszx.com

1)Torch 转ONNX
自动驾驶之心
www.zdjszx.com
Camera backbone
(Onnx)
C
Lidar backbone
(Onnx)
C
Camera Vtransformer
(Onnx)
C
Fuser
(Onnx)C
head.bbox (Onnx)C

1)Torch 转ONNX
自动驾驶之心
www.zdjszx.com
Camera Vtransformer
(Onnx)
C
Fuser
(Onnx)C
maker_node: 创建节点

1)Torch 转ONNX
自动驾驶之心
www.zdjszx.com
register_node("spconv.conv.SparseConvolution.forward")
返回了一个内部函数 make_hook,然后将
symbolic_sparse_convolution 作为参数传递给 make_hook
函数。
由于装饰器本质上是一个函数,它在定义被修饰函数之
后立即执行。因此,当定义装饰器
@register_node("spconv.conv.SparseConvolution.forward")
时,装饰器函数 hook_forward 会被调用,并且 setattr 语
句会在函数内部执行。此时,
make_hook(symbolic_sparse_convolution) 将创建一个新
的前向传播函数,并将其替换为
symbolic_sparse_convolution 的 forward 函数,从而实现
了将钩子函数绑定到前向传播函数上的目的。
Python 装饰器本质上是一个函数,它接受一个函数
对应作为参数,并返回一个修改后的函数对象。装饰器
通常使用 @decorator 的语法糖来使用,它可以将装饰器
应用于函数或类的定义之前,从而实现对其功能的增强
或修改
装饰器的语法结构如下:
@表达式
def 被修饰的函数

1)Torch 转ONNX
自动驾驶之心
www.zdjszx.com
如何定位 需要替换的模块C

2)ONNX转TRT模型
自动驾驶之心
www.zdjszx.com
TensorRT是NVIDIA推出的一款高性能深度学习推理(Inference)引擎,它可以将
训练好的深度学习模型进行优化,提高推理速度并降低计算资源消耗。而trtexec
是TensorRT提供的一个命令行工具,用于评估ONNX模型的性能,包括模型的加
载速度、推理速度等

2)ONNX转TRT模型
自动驾驶之心
www.zdjszx.com
转换脚本 转换脚本

14
encoder fuser decoder Task heads
3) C++调用TRT模型推理
自动驾驶之心

15
3) C++调用TRT模型推理
自动驾驶之心

4) 后处理部分
自动驾驶之心
www.zdjszx.com
初始化
执行
自动驾驶之心

17
camera_depth 模块:将Lidar点坐标映射到6V图像上,生成像素
深度信息。
4) 后处理部分
自动驾驶之心

18
Camera Geometry 模块:在BEVFusion中是连接二维图像数据与三
维空间表示的桥梁,它不仅解决了如何从多个视角的二维图像中
提取并整合信息的问题,还确保了信息在不同坐标系间的准确转
换
4) 后处理部分
自动驾驶之心

19
Camera BEVPool(Bird's-Eye-View Pooling)的作用主要是将从摄
像头提取的特征信息有效地映射并聚合到鸟瞰BEV空间中。
4) 后处理部分
自动驾驶之心

20
decoder:生成3d bbox
4) 后处理部分
自动驾驶之心

21
5) 实战可视化
自动驾驶之心

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

<!-- course-full-migration:autodrive:BEV模型部署全栈教程-3D检测+车道线+Occ-4bad9d50 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240610-BEV模型部署全栈教程（3D检测+车道线+Occ） · 1-Occupancy算法详解

4.1 OCCUPANCY算法详解
主  讲:小庄
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播+最新视频
知识星球
海量图文教程和Paper分享
视频号
技术视频一站式分享

Tri-Perspective View for Vision-Based 3D Semantic Occupancy Prediction
3
www.zdjszx.com
仅使用环绕摄像头的RGB图像作为输入,通过使用仅稀疏激光雷达的点监督进行
训练的模型能够预测三维空间中所有体积的语义占用率

Tri-Perspective View for Vision-Based 3D Semantic Occupancy Prediction
4
www.zdjszx.com
将相机图像作为输入,所提出TPVFormer仅使
用稀疏的LiDAR语义标签进行训练,但可以有
效地预测所有体素的语义占用情况
虽然BEV在效率上优于体素表示,但它放弃了高
度信息,无法全面描述三维场景。

Tri-Perspective View for Vision-Based 3D Semantic Occupancy Prediction
5
www.zdjszx.com

FB-OCC: 3D Occupancy Prediction based on Forward-Backward  View Transformation
6
www.zdjszx.com

FB-OCC: 3D Occupancy Prediction based on Forward-Backward  View Transformation
7
www.zdjszx.com

SurroundOcc: Multi-Camera 3D Occupancy Prediction for Autonomous Driving
8
www.zdjszx.com

SurroundOcc: Multi-Camera 3D Occupancy Prediction for Autonomous Driving
9
www.zdjszx.com

SurroundOcc: Multi-Camera 3D Occupancy Prediction for Autonomous Driving
10
www.zdjszx.com

FlashOcc: Fast and Memory-Efficient Occupancy Prediction via  Channel-to-Height Plugin
11
www.zdjszx.com

FlashOcc: Fast and Memory-Efficient Occupancy Prediction via  Channel-to-Height Plugin
12
www.zdjszx.com

FlashOcc: Fast and Memory-Efficient Occupancy Prediction via  Channel-to-Height Plugin
13
www.zdjszx.com

Panoptic-FlashOcc: An Efficient Baseline to Marry Semantic Occupancy with  Panoptic via Instance Center
14
www.zdjszx.com

Fully Sparse 3D Occupancy Prediction
15
www.zdjszx.com

Fully Sparse 3D Occupancy Prediction
16
www.zdjszx.com

Fully Sparse 3D Occupancy Prediction
17
www.zdjszx.com

SelfOcc: Self-Supervised Vision-Based 3D Occupancy Prediction
18
www.zdjszx.com

SelfOcc: Self-Supervised Vision-Based 3D Occupancy Prediction
19
www.zdjszx.com

RenderOcc: Vision-Centric 3D Occupancy Prediction  with 2D Rendering Supervision
20
www.zdjszx.com

RenderOcc: Vision-Centric 3D Occupancy Prediction  with 2D Rendering Supervision
21
www.zdjszx.com

What’s more?
22
www.zdjszx.com

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球
,获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 23

<!-- course-full-migration:phyai:21-CUDA入门与深度神经网络加速-72292ac4 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 21-CUDA入门与深度神经网络加速 · ：【】TensorRT介绍

TensorRT 介绍

课程目标
理论部分
TensorRT 基本概念
TensorRT 基础使用教程
TensorRT demo代码讲解
TensorRT 模型转换工具

课程大纲
基础
1. TensorRT是什么
2. TensorRT工作流程介绍
3. TensorRT优化策略介绍
4. TensorRT的组成
5. TensorRT基本使用流程
6.  TensorRT demo 代码-SampleMNIST
进阶
7. Dynamic Shape模式介绍
8. TensorRT模型转换
9. TensorRT版本选择

TensorRT是什么

1. 高性能深度学习推理 优化器和加速库;
2. 低延迟和高吞吐量;
3. 部署到超大规模数据中心、嵌入式或汽车产品。
TensorRT是什么

TRT执行引擎
TRT模型文件
32位模型
保存好的TRT模型文件可以从磁盘重新加载到TRT执行引擎中,不需要再次执行优化步骤。
TensorRT工作流程介绍
TRT转换优化引擎

TRT转换优化引擎
• 模型转换
• Kernel自动调优
• 算子融合
• 低精度
TRT执行引擎
• 多流运行
• 显存优化
TRT模型文件
• 不同NVIDIA显卡
架构间不兼容
32位模型
保存好的TRT模型文件可以从磁盘重新加载到TRT执行引擎中,不需要再次执行优化步骤。
TensorRT工作流程介绍

1. 低精度优化
2. Kernel 自动调优
3. 算子融合
4. 多流运行
5. 显存优化
TensorRT优化策略介绍

3. 算子融合
4. 多流运行
GoogleNet的初始结构
TensorRT使用的优化策略介绍

TensorRT使用的优化策略介绍
优化后的结构3. 算子融合
4. 多流运行
CBR:conv, bias and ReLU

官方提供的库
闭源,是TRT的核心部分
TensorRT的组成

官方提供的库
闭源,是TRT的核心部分
Github开源代码
• 模型解析器(caffe, onnx)
• 代码样例
• Plugin样例
TensorRT的组成

1. 创建Builder
2. 创建Network
3. 使用API  or Parser 构建network
4. 优化网络
5. 序列化和反序列化模型
6. 传输计算数据(host->device)
7. 执行计算
8. 传输计算结果(device->host)
TensorRT基本使用流程
TRT转换优化引擎
TRT执行引擎

TensorRT基本使用流程

TensorRT demo 代码-SampleMNIST
MNIST是一个手写数字识别模型,输入一张手写
数字的图像,然后识别图像中手写的是哪个数字。
网
络
结
构

TensorRT demo 代码-SampleMNIST

TensorRT demo 代码-SampleMNIST
Caffe Parser方式构建

TensorRT demo 代码-SampleMNIST
API方式构建

TensorRT demo 代码-SampleMNIST

TRT 6.0 版本之前,只支持固定大小输入。
implicit(隐式) batch
Build 阶段设置:
IBuilder:: createNetwork();
IBuilder:: setMaxBatchSize(maxBatchSize);
Infer阶段:
enqueue(batchSize, data, stream, nullptr);
进阶:Dynamic Shape模式介绍

TRT6.0 后,支持动态大小输入。
explicit(显式) batch
Build 阶段设置:
IBuilder::createNetworkV2(1U <<
static_cast<int>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH))
builder->setMaxBatchSize(maxBatchSize);
IOptimizationProfile* profile = builder.createOptimizationProfile();
profile->setDimensions(“foo”, OptProfileSelector::kMIN, Dims3(3,100,200);
profile->setDimensions(“foo”, OptProfileSelector::kOPT, Dims3(3,150,250);
profile->setDimensions(“foo”, OptProfileSelector::kMAX, Dims3(3,200,300);
config.addOptimizationProfile(profile)
context.setOptimizationProfile(0)
进阶:Dynamic Shape模式介绍

TRT6.0 后,支持动态大小输入。
Infer阶段:
context->setBindingDimensions(i, input_dim);
context->allInputDimensionsSpecified();
context->enqueueV2(data, stream, nullptr);
进阶:Dynamic Shape模式介绍

ONNX :https://github.com/NVIDIA/TensorRT/tree/main/parsers
Pytorch:https://github.com/NVIDIA-AI-IOT/torch2trt
TensorFlow:
https://github.com/tensorflow/tensorflow/tree/1cca70b80504474402215d2a4e55bc44621
b691d/tensorflow/compiler/tf2tensorrt
Tencent Forward:https://github.com/Tencent/Forward
进阶: TensorRT模型转换

进阶: TensorRT版本选择
• 5.1 不建议使用
• Tesla P4 6.0
• Tesla T4 7.2
• NVIDIA A10 8.2

感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:21-CUDA入门与深度神经网络加速-1400f7ae -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 21-CUDA入门与深度神经网络加速 · ：【】TensorRT plugin用法

TensorRT Plugin 介绍

课程目标
理论部分
TensorRT Plugin 基本概念
TensorRT Plugin工作流程
TensorRT Plugin API 介绍
TensorRT Plugin Demo 代码讲解

课程大纲
基础
1. TensorRT Plugin 介绍
2. TensorRT Plugin 的工作流程
3. Static Shape Plugin API
4. EmbLayerNormPlugin Static Shape Demo
5.  Dynamic Shape Plugin API
6.  EmbLayerNormPlugin Dynamic Shape Demo
7.  PluginCreator 注册
进阶 8.  TensorRT 如何 debug – Debug Plugin

Plugin 存在的意义:
1. TRT支持的算子有限,实现不支持的算子;
2. 进行深度优化-合并算子。
TensorRT Plugin介绍

TensorRT Plugin介绍
支持的算子
不支持的算子:groupnorm,gelu,split等

对于复杂的网络,合并算子是非常有意义的。比如,可以将下方的代码合并为一个plugin,也就是
一个kernel,可以有效提高性能。
DPRNN Segmentation模块流程图
TensorRT Plugin介绍

官方github给出了很多plugin demo,大都跟计算机视觉和BERT模型相关。
TensorRT version 8.2
TensorRT Plugin介绍
https://github.com/NVIDIA/TensorRT/tree/release/8.2/plugin

TensorRT Plugin的工作流程

注意:
• 编写plugin,需要继承TRT的base class(不同的base class特性如上表);
• Static Shape,用IPluginV2IOExt;Dynamic Shape,则使用IPluginV2DynamicExt。
IPluginV2IOExt / IPluginV2DynamicExt:插件类,用于写插件的具体实现;
IPluginCreator:插件工厂类,用于根据需求创建该插件。
Static Shape Plugin API
Dynamic Shape:输入维度是动态的;
Static Shape:输入维度是定死的。

MyCustomPlugin(int in_channel, nvinfer1::Weights const& weight, nvinfer1::Weights const& bias);
MyCustomPlugin(void const* serialData, size_t serialLength);
int getNbOutputs() const;
nvinfer1::Dims getOutputDimensions(int index, const nvinfer1::Dims* inputs, int nbInputDims);
nvinfer1::DataType getOutputDataType(int index, const nvinfer1::DataType* inputTypes, int nbInputs) const;
size_t getSerializationSize() const;
void serialize(void* buffer) const;
const char* getPluginType() const;
const char* getPluginVersion() const;
int initialize();
void terminate();
void destroy();
void configurePlugin(const nvinfer1::PluginTensorDesc* in, int nbInput, const
nvinfer1::PluginTensorDesc* out, int nbOutput);
bool supportsFormatCombination(int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int
nbOutputs) const;
size_t getWorkspaceSize(int maxBatchSize) const;
int enqueue(int batchSize, const void* const* inputs, void** outputs, void* workspace, cudaStream_t
stream);
Static Shape Plugin API

构造函数和析构函数
构造函数
1. 用于network definition阶段,PluginCreator创建该插件时调用的构造函数,需要传递权重信息以及参数。
也可用于clone阶段,或者再写一个clone构造函数。
MyCustomPlugin(int in_channel, nvinfer1::Weights const& weight, nvinfer1::Weights const&
bias);
2. 用于在deserialize阶段,用于将序列化好的权重和参数传入该plugin并创建。
MyCustomPlugin(void const* serialData, size_t serialLength);
3. 注意需要把默认构造函数删掉:
MyCustomPlugin() = delete;
析构函数
析构函数则需要执行terminate,terminate函数就是释放这个op之前开辟的一些显存空间:
MyCustomPlugin::~MyCustomPlugin() {
terminate();
}
Static Shape Plugin API

输出相关函数
1. 获得layer的输出个数
int getNbOutputs() const;
2. 根据输入个数和输入维度,获得第index个输出的维度
nvinfer1::Dims getOutputDimensions(int index, const nvinfer1::Dims* inputs, int
nbInputDims);
3. 根据输入个数和输入类型,获得第index个输出的类型
nvinfer1::DataType getOutputDataType(int index, const nvinfer1::DataType* inputTypes, int
nbInputs) const;
Static Shape Plugin API

序列化和反序列化相关函数
1. 返回序列化时需要写多少字节到buffer中
size_t getSerializationSize() const;
2. 序列化函数,将plugin的参数权值写入到buffer中
void serialize(void* buffer) const;
3. 获得plugin的type和version,用于反序列化使用
const char* getPluginType() const;
const char* getPluginVersion() const;
Static Shape Plugin API

初始化、配置、销毁函数
初始化函数,在这个插件准备开始run之前执行。一般申请权值显存空间并copy权值
int initialize();
terminate函数就是释放initialize开辟的一些显存空间
void terminate();
释放整个plugin占用的资源
void destroy();
配置这个插件op,判断输入和输出类型数量是否正确
void configurePlugin(const nvinfer1::PluginTensorDesc* in, int nbInput, const
nvinfer1::PluginTensorDesc* out, int nbOutput);
判断pos索引的输入/输出是否支持inOut[pos].format和inOut[pos].type指定的格式/数据类型
bool supportsFormatCombination(int pos, const nvinfer1::PluginTensorDesc* inOut, int
nbInputs, int nbOutputs) const;
Static Shape Plugin API

运行相关函数
1. 获得plugin所需要的显存大小。最好不要在plugin enqueue中使用cudaMalloc申请显存。
size_t getWorkspaceSize(int maxBatchSize) const;
2. inference函数
int enqueue(int batchSize, const void* const* inputs, void** outputs, void* workspace,
cudaStream_t stream);
Static Shape Plugin API

IPluginCreator 相关函数
获得pluginname和version,用于辨识creator
const char* getPluginName() const;
const char* getPluginVersion() const;
通过PluginFieldCollection去创建plugin
将op需要的权重和参数一个一个取出来,然后调用上文提到的第一个构造函数:
const nvinfer1::PluginFieldCollection* getFieldNames();
nvinfer1::IPluginV2* createPlugin(const char* name, const nvinfer1::PluginFieldCollection*
fc);
反序列化,调用反序列化那个构造函数,生成plugin
nvinfer1::IPluginV2* deserializePlugin(const char* name, const void* serialData, size_t
serialLength);
Static Shape Plugin API

BERT 的 EmbLayerNormPlugin 层,主要有以下5个参数:
1. 三个 Embedding 参数矩阵,分别是词语的 Embedding,
位置的 Embedding, token type 的 Embedding。
2. Embedding 操作除上面3个 embedding 做对应位置的
求和,同时还要过一个 LayerNorm 操作,即对
Embedding 方向的维度做一个归一化,所以还需要
LayerNorm 的 beta 和 gamma 参数。
EmbLayerNormPlugin Static Shape Demo
EmbLayerNormPlugin 是 BERT 模型Embedding + Layernorm的合并

https://github.com/NVIDIA/TensorRT/blob/release/5.1/demo/BERT/plugins/embLayerNormPlugin.h
https://github.com/NVIDIA/TensorRT/blob/release/5.1/demo/BERT/plugins/embLayerNormPlugin.cu
TensorRT 5.0 BERT 官方demo
EmbLayerNormPlugin Static Shape Demo

跟 static shape 相比有差异的函数
static implicit(隐式) batch  VS  dynamic explicit(显式) batch
1. 根据输入个数和动态输入维度,获得第index个输出的动态维度
static
nvinfer1::Dims getOutputDimensions(int index, const nvinfer1::Dims* inputs, int
nbInputDims);
dynamic
nvinfer1::DimsExprs getOutputDimensions(int outputIndex, const nvinfer1::DimsExprs* inputs,
int nbInputs, nvinfer1::IExprBuilder& exprBuilder);
2. enqueue和getWorkspaceSize多了输入输出的信息、维度类型等
static
int enqueue(int batchSize, const void* const* inputs, void** outputs, void* workspace,
cudaStream_t stream);
dynamic
int enqueue(const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc*
outputDesc,const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t
stream);
Dynamic Shape Plugin API

https://github.com/NVIDIA/TensorRT/blob/release/6.0/demo/BERT/plugins/embLayerNormPlugin.h
https://github.com/NVIDIA/TensorRT/blob/release/6.0/demo/BERT/plugins/embLayerNormPlugin.cu
TensorRT 6.0 BERT 官方demo
EmbLayerNormPlugin Dynamic Shape Demo

PluginCreator 注册

在加载NvInferRuntimeCommon.h头文件时,会得到一个getPluginRegistry,这里类中包含了所有已经
注册了的IPluginCreator,在使用的时候通过getPluginCreator函数得到相应的IPluginCreator。
两种注册方式,本质上一样
1. 调用API进行注册
extern "C" TENSORRTAPI nvinfer1::IPluginRegistry* getPluginRegistry();
getPluginRegistry()->registerCreator(*pluginCreator, libNamespace);
2. 直接通过REGISTER_TENSORRT_PLUGIN来注册:
class PluginRegistrar {
public:
PluginRegistrar() { getPluginRegistry()->registerCreator(instance, ""); }
private:
T instance{};
};
#define REGISTER_TENSORRT_PLUGIN(name) \
static nvinfer1::PluginRegistrar<name> pluginRegistrar##name {}
PluginCreator 注册

class IPluginRegistry {
public:
virtual bool registerCreator(IPluginCreator& creator, const char* pluginNamespace)
noexcept = 0;
//!
//! \brief Return all the registered plugin creators and the number of
//! registered plugin creators. Returns nullptr if none found.
//!
virtual IPluginCreator* const* getPluginCreatorList(int* numCreators) const
noexcept = 0;
virtual IPluginCreator* getPluginCreator(const char* pluginType, const char*
pluginVersion, const char* pluginNamespace = "") noexcept = 0;
如何使用注册好的PluginCreator
PluginCreator 注册

TRT是闭源软件,API相对比较复杂。
1. 无论是使用API还是parser构建网络,模型转换完后,结果误差很大,怎么办?
2. 增加了自定义plugin 实现算子合并,结果对不上,怎么办?
3. 使用FP16 or INT8优化策略后,算法精确度掉了很多,怎么办?
TensorRT 如何 debug – debug plugin

推荐几种debug方法
1. 使用parser转换网络,使用dump API接口,查看网络结构是否对的上;
2. 使用了plugin,要写单元测试;
3. 通用办法,打印输出
(1)官方建议:将可疑层的输出设置为network output(比较累);
(2)我的方法:增加一个debug plugin。
TensorRT_Tutorial:https://github.com/LitLeo/TensorRT_Tutorial
master/视频版资料/打造自己的plugin库示例-debug_plugin
TensorRT 如何 debug – debug plugin

感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:21-CUDA入门与深度神经网络加速-63c8a3c3 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 21-CUDA入门与深度神经网络加速 · ：【】TensorRT INT8量化加速

TensorRT INT8加速

课程目标
理论部分:
TensorRT FP16优化加速
INT8 量化原理
TensorRT INT8优化加速
TensorRT INT8 Demo 代码讲解

课程大纲
基础
1. TensorRT FP16优化
2. 什么是INT8量化?
3. 为什么INT8量化会快?
4.  为什么INT8量化不会大幅损失精度?
5. INT8量化算法介绍
6.  怎么用TensorRT INT8 量化?
进阶
7. INT8 一定快么?
8. 如何使用TensorRT进行大规模上线

TensorRT FP16优化-FP16是什么

TensorRT FP16优化
config->setFlag(BuilderFlag::kFP16);
builder->platformHasFastFp16()          builder->platformHasFastInt8()

什么是INT8量化?
(a)为正常神经网络的流程
将基于浮点的模型转换成低精度的int8数值进行运算,以加快推理速度
(b)为量化神经网络的流程

为什么INT8量化会快?
(1)对于计算能力大于等于SM_61的显卡,如Tesla P4/P40 GPU,NVIDIA提供了新的INT8点乘运算
的指令支持-DP4A。该计算过程可以获得理论上最大4倍的性能提升。
(2)Volta架构中引入了Tensor Core也能加速INT8运算。
资料: https://zhuanlan.zhihu.com/p/75753718
延伸
 X86 AVX AVX2 AVX512指令
资料:https://zhuanlan.zhihu.com/p/136099964
 ARM NEON指令
资料:https://aijishu.com/a/1060000000193827
FP16 和 INT8能加速的本质:
通过指令 或者 硬件技术,在单位时钟周期内,
FP16 和 INT8 类型的运算次数 大于 FP32 类型的运算次数。
DP4A指令

为什么INT8量化不会大幅损失精度?
神经网络的特性:具有一定的鲁棒性。
原因:训练数据一般都是有噪声的,神经网络的训练过程就是从噪声中识别出有效的信息。
思路:可以将低精度计算造成的损失理解为另一种噪声。
(1)为原图,使用8bits存储;(2) (3) (4)为将原图量化为4bits、2bits、1bit后进行反量化的结果

神经网络权值,大部分是正态分布,值域小且对称
为什么INT8量化不会大幅损失精度?

INT8量化算法
动态对称量化算法 使用于:
(1)PyTorch dynamic quantization
(2)ONNX quantization
动态非对称量化算法 使用于
(1)Google Gemmlowp
静态对称量化算法 使用于
(1)PyTorch static quantization
(2)TensorRT
(3)NCNN

INT8量化算法-动态对称量化算法
其中,
rrrrrrrr_vvrrrrvvrr为真实值,即float类型;
qqvvrrqqqqqqqqrrqq_vvrrrrvvrr为INT8量化的结果,即char类型;
mmrrmm 为输入的模最大值,由 mmrrmm 可求出ssssrrrrrr 。
优点:算法简单,量化步骤耗时时间短;
缺点:会造成位宽浪费,影响精度。
ssssrrrrrr = mmrrmm ∗ 2 256
rrrrrrrr_vvrrrrvvrr = ssssrrrrrr ∗ qqvvrrqqqqqqqqrrqq_vvrrrrvvrr
动态对称量化
-

动态不对称量化
优点:不会造成bit位宽浪费,精度有保证;
缺点:算法较复杂,量化步骤耗时时间长。
INT8量化算法-动态非对称量化算法
其中,
rrrrrrrr_vvrrrrvvrr为真实值,即float类型;
qqvvrrqqqqqqqqrrqq_vvrrrrvvrr为INT8量化的结果,即char类型;
mmrrmm为输入的模最大值,mmqqqq为最小值;
qqrrrrzz_ppzzqqqqqq为零点值;
由mmrrmm和mmqqqq可求出倍数 ssssrrrrrr 。
ssssrrrrrr = mmrrmm − mmqqqq 256
rrrrrrrr_vvrrrrvvrr = ssssrrrrrr ∗ (qqvvrrqqqqqqqqrrqq_vvrrrrvvrr − qqrrrrzz_ppzzqqqqqq)

INT8量化算法-静态对称量化算法
 动态量化,推理时实时统计数值|max|
动态对称量化 静态对称量化
 静态量化,推理时使用预先统计的缩放阈值,截断部分阈值外的数据
-

Nvidia: 8-bit Inference with TensorRT
怎样选择截断缩放
阈值?
优点:算法最简单,量化耗时时间最短,精度也有所保证;
缺点:构建量化网络比较麻烦。
INT8量化算法-静态对称量化算法

怎么用TensorRT INT8 量化?
if (dataType == DataType::kINT8)
config->setFlag(BuilderFlag::kINT8);
builder->setMaxBatchSize(mParams.batchSize);
if (dataType == DataType::kINT8) {
MNISTBatchStream calibrationStream(mParams.calBatchSize,
mParams.nbCalBatches,
"train-images-idx3-ubyte",
"train-labels-idx1-ubyte",
mParams.dataDirs);
calibrator.reset(new Int8EntropyCalibrator2<MNISTBatchStream>(
calibrationStream, 0,
mParams.networkName.c_str(),
mParams.inputTensorNames[0].c_str()));
config->setInt8Calibrator(calibrator.get());
// void IBuilderConfig::setInt8Calibrator(IInt8Calibrator* calibrator)
}
TensorRT-7.2.3.4\samples\sampleINT8\sampleINT8.cpp

TensorRT-7.2.3.4\include\NvInfer.h
class IInt8Calibrator {
public:
virtual int32_t getBatchSize() const = 0;
//! \brief Get a batch of input for calibration.
virtual bool getBatch(void* bindings[], const char* names[], int32_t nbBindings) = 0;
//! \brief Load a calibration cache.
virtual const void* readCalibrationCache(std::size_t& length) = 0;
//! \brief Save a calibration cache.
virtual void writeCalibrationCache(const void* ptr, std::size_t length) = 0;
//! \brief Get the algorithm used by this calibrator.
virtual CalibrationAlgoType getAlgorithm() TRTNOEXCEPT = 0;
};
怎么用TensorRT INT8 量化?

//!
//! \brief Get a batch of input for calibration.
//!
//! The batch size of the input must match the batch size returned by getBatchSize().
//!
//! \param bindings An array of pointers to device memory that must be updated to point
to device memory
//! containing each network input data.
//! \param names The names of the network input for each pointer in the binding array.
//! \param nbBindings The number of pointers in the bindings array.
//! \return False if there are no more batches for calibration.
//!
//! \see getBatchSize()
//!
virtual bool getBatch(void* bindings[], const char* names[], int32_t nbBindings)
TRTNOEXCEPT = 0;
怎么用TensorRT INT8 量化?
TensorRT-7.2.3.4\include\NvInfer.h

 TensorRT-7.2.3.4\samples\common\BatchStream.h
 TensorRT-7.2.3.4\samples\common\EntropyCalibrator.h
 TensorRT-7.2.3.4\samples\sampleINT8\sampleINT8.cpp
怎么用TensorRT INT8 量化?

进阶:INT8 一定快么?
 Float 运算时间 Tfloat
 低精度运算时间Tint8
 输入量化运算时间 Tquant
 输出反量化时间 Tdequant
INT8 性能收益 = Tfloat – Tint8 – Tquant – Tdequant
经验:
权值越大,输入越小,加速比越大。
输入越大,收益越小,甚至负收益。

线性调度算法流程
进阶:如何使用TensorRT进行大规模上线
批量调度算法流程

进阶:如何使用TensorRT进行大规模上线
多Engine定制
京东小哥哭诉 京东小哥哭诉
那个月入8万的京东小哥
京东小哥哭诉
那个月入8万的京东小哥
最近京东小哥都在干嘛
你适合什么样的古典音乐

(1)对于深度神经网络的推理,TRT可以充分发挥GPU计算潜力,以及节省GPU存储单元空间。
(2)对于初学者,建议先从Sample入手,尝试替换掉已有模型,再深入利用网络定义API尝试搭建
网络。
(3)如果需要使用自定义组件,建议至少先了解CUDA基本架构以及常用属性。
(4)推荐使用FP16/INT8计算模式
• FP16只需定义很少变量,明显能提高速度,精度影响不大;
• Int8有更多的潜力,但是可能会导致精度下降。
(5)如果不是非常了解TRT,也可以尝试使用集成了TRT的框架,但是如果不支持的网络层太多,
会导致速度下降明显。
(6)在不同架构的GPU或者不同的软件版本的设备上,引擎不能通用,要重新生成一个。
总结与建议

感谢聆听
Thanks for Listening

## 推荐学习资源

- [ONNX 官方文档](https://onnx.ai/onnx/intro/)
- [NVIDIA TensorRT 文档](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT-LLM 文档](https://nvidia.github.io/TensorRT-LLM/)

## 关联技能点

→ `quant`、`pt-amp`、`vllm`、`infer-kv`、`simd`、`edge-infer`

