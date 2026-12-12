+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "CUDA"
skill_id = "cuda"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "GPU 并行线程模型、显存优化、Nsight 调优（JD P0）"
math = false
source = "sources/content/skills/cuda.md"
+++

# CUDA

> **等级**：基础 ｜ **子领域**：工程优化 ｜ **技能 ID**：`cuda`

## 技能概述

GPU 并行线程模型、显存优化、Nsight 调优（JD P0）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive/01-感知与融合 | 1_第一章课件 并行处理、GPU体系架构与课程简介.pdf | PDF |
| AutoDrive/01-感知与融合 | 代码地址.txt | TXT |
| PhyAI-shenlan/21-CUDA入门与深度神经网络加速 | 3-CUDA C编程及GPU基本知识.pdf | PDF |
| LLMs/LLMs | 83-自定义 CUDA 函数的轻量级包装器 —— bitsandbytes篇.pdf | PDF |
| Learning/LLMs | 83-自定义 CUDA 函数的轻量级包装器 —— bitsandbytes篇.pdf | PDF |
| PhyAI-shenlan/21-CUDA入门与深度神经网络加速 | 1-CUDA入门与深度神经网络加速 第一期 开课仪式.pdf | PDF |
| LLMs/LLMs | PyTorch模型训练调优&GPU并行加速宝典.pdf | PDF |
| Learning/LLMs | PyTorch模型训练调优&GPU并行加速宝典.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- - 2022年在早稻田大学取得Ph.
- - 在日本某自动驾驶头部企业从事深度学习研发
- Chapter 1: 并行处理与GPU体系架构
- • 通过docker与Dockerfile进行环境搭建
- • vscode与neovim编辑器的环境搭建
- • 理解CUDA中的Grid和Block的概念
- cpp的相互引用以及如何构建Makefile
- • 使用Error handler进行快速的错误排查
- 3 共享内存以及Bank Conflict
- • 理解何时发生bank conflict以及其缓解策略
- • TensorRT的工作流、优化极限介绍
- 4 分析如何生成TensorRT推理引擎
- • 使用nsys以及trtexec的日志学习TensorRT的优化
- Chapter 4: TensorRT模型部署优化
- • 1x1 conv和 depthwise conv的部署缺点
- • concat和shortcut对memory的不友好

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/01-感知与融合/20230715-CUDA与TensorRT部署实战课程/CUDA与TensorRT部署实战课程.pdf`（sha `ac2ee4141f04`）· 第6页

课程特⾊
CV⽅向全覆盖
直击图像分类、Transformer、⽬标检测、BEV感知等模型部署问题，兼顾计算机视觉领域和⾃动驾驶领域！
理论结合实战
项⽬实战和理论结合，实战课程的课后配套实战代码，随学随练、快速掌握。
共5⼤实战项⽬
课程包括完善的【⽼师教学】+【助教答疑】服务，确保每⼀位⼩伙伴都能愉快的学习知识。
实战⼀：CUDA编程、矩阵计算的优化、前处理后处理的优化、踩坑分享；
实战⼆：TensorRT C++ API使⽤⽅法介绍与Nsight模型性能分析；
实战三：分类器的部署与优化：CNN部署、Transformer的部署及优化；
实战四：YOLO v8的部署与优化：检测/分割的部署、前/后处理优化、模型瓶颈分析与优化策略；
实战五：开源项⽬BEVFusion的部署与优化：BEVFusion框架详解、NVIDIA-AI-IOT部署BEVFusion及分析!
课件代码⼀应俱全

### 来源：`AutoDrive/01-感知与融合/20230715-CUDA与TensorRT部署实战课程/CUDA与TensorRT部署实战课程V1.1.pdf`（sha `2265ae654b8c`）· 第6页

课程特⾊
CV⽅向全覆盖
直击图像分类、Transformer、⽬标检测、BEV感知等模型部署问题，兼顾计算机视觉领域和⾃动驾驶领域！
理论结合实战
项⽬实战和理论结合，实战课程的课后配套实战代码，随学随练、快速掌握。
共5⼤实战项⽬
课程包括完善的【⽼师教学】+【助教答疑】服务，确保每⼀位⼩伙伴都能愉快的学习知识。
实战⼀：CUDA编程、矩阵计算的优化、前处理后处理的优化、踩坑分享；
实战⼆：TensorRT C++ API使⽤⽅法介绍与Nsight模型性能分析；
实战三：分类器的部署与优化：CNN部署、Transformer的部署及优化；
实战四：YOLO v8的部署与优化：检测/分割的部署、前/后处理优化、模型瓶颈分析与优化策略；
实战五：开源项⽬BEVFusion的部署与优化：BEVFusion框架详解、NVIDIA-AI-IOT部署BEVFusion及分析!
课件代码⼀应俱全
细致的讲解，不光要有理论，代码及实践也⼀定要讲透彻！通过全套的视频讲解，帮你在脑海中搭建模型的
基本框架，彻底搞懂每⼀个知识点，从⽽提⾼写代码的效率和速度。

### 来源：`AutoDrive/01-感知与融合/20230715-CUDA与TensorRT部署实战课程/9.CUDA与TensorRT部署实战课程（视频 答疑）/第2章、CUDA编程入门/10_第二章课件 CUDA编程入门.pdf`（sha `76f7e4e91df6`）· 第4页

执行一下我们的第一个CUDA程序
2.1-dim_and_index
(先不要管compile_commands.json，这
个是neovim下进行c++函数定义声明调
用跳转的东西。类似与.vscode)
先不要用make，直接手敲一下nvcc指令。
(nvcc是cuda的编译器，定位和gcc, g++是一样的)
执行结果的一部分
(这个是显示一个核函数的grid和block信息的一个程序)

### 来源：`AutoDrive/01-感知与融合/20230715-CUDA与TensorRT部署实战课程/9.CUDA与TensorRT部署实战课程（视频 答疑）/第2章、CUDA编程入门/10_第二章课件 CUDA编程入门.pdf`（sha `76f7e4e91df6`）· 第15页

执行一下我们的第二个CUDA程序
2.2-cpp_cuda_interactive
(先不要管compile_commands.json，这
个是neovim下进行c++函数定义声明调
用跳转的东西。类似与.vscode)
执行trt-cuda的一部分结果
(这个是显示一个核函数的grid和block信息的一个程序)

### 来源：`AutoDrive/01-感知与融合/20230715-CUDA与TensorRT部署实战课程/9.CUDA与TensorRT部署实战课程（视频 答疑）/第2章、CUDA编程入门/10_第二章课件 CUDA编程入门.pdf`（sha `76f7e4e91df6`）· 第17页

执行一下我们的第二个CUDA程序
main.cpp print_index.cu
(具体的核函数的实现部分)
我们不能够从main.cpp中直接调用cuda语法<<<>>>，<<<>>>是nvcc(cuda编译器)才可以识别的语法，g++不可以

