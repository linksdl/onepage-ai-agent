+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Docker"
skill_id = "docker"
level = "基础"
status = "mastered"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "镜像与容器、Dockerfile 多阶段构建、compose、GPU 容器"
math = false
source = "sources/content/skills/docker.md"
+++

# Docker

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`docker`

## 技能概述

镜像与容器、Dockerfile 多阶段构建、compose、GPU 容器

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | PyTorch模型训练调优&GPU并行加速宝典.pdf | PDF |
| AI Basics/动手学深度学习 | 第十五章_异构运算、GPU及框架选型.md | MD |
| AI Basics/动手学深度学习 | modify_log.txt | TXT |
| AI Basics/DeepLearning-500-questions | 第十五章_异构运算、GPU及框架选型.md | MD |
| AI Basics/DeepLearning-500-questions | modify_log.txt | TXT |
| AutoDrive/01-感知与融合 | 1_第一章课件 并行处理、GPU体系架构与课程简介.pdf | PDF |
| AutoDrive/01-感知与融合 | 代码地址.txt | TXT |
| Learning/LLMs | PyTorch模型训练调优&GPU并行加速宝典.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第一章 课程概述与模型应用/Project1-摘要生成Part1.pdf`（sha `c86b009511d6`）· 第3页

本次实验环境有三种搭建方式，下面依次由难到易分别是：源码安装，Docker安装 &
autodl镜像使用。大家可以根据自己的实际情况使用搭建环境的方式。
1. 源码安装
conda create -n myenv python==3.10
conda activate myenv
pip install -r requirements.txt
安装pytorch >= 2.0.0 以及Cuda驱动，详情可以参考网上教程很多
Deepspeed的话这里建议源码安装，直接pip后期会报错，如果不是A系列的卡，
可以按照下面方式安装，其中需要声明DS_BUILD_FUSED_ADAM=1 。
cd DeepSpeed
DS_BUILD_FUSED_ADAM=1 pip install .
pip install --no-cache-dir flash-attn==2.1.1 --no-build-isolation
2. Docker安装
Aliyun
docker 启动：service docker restart
cd docker/docker-cuda/
docker compose up -d
docker compose exec llamafactory bash
pip install -r requirements.txt
安装pytorch >= 2.0.0 ,GPU版本
源码安装deepspeed ， 参考源码安装里deepspeed安装步骤
pip install --no-cache-dir flash-attn==2.1.1 --no-build-isolation
3. 使用autodl镜像

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第一章 课程概述与模型应用/大模型微调 L1 v2.1-2实践.pdf`（sha `a77888f5f5b8`）· 第7页

2. 源码获取及微调环境配置
 环境配置
Factory/tree/main?tab=readme-ov-file#build-docker)
② For CUDA users:
③ Build without Docker Compose
cd docker/docker-cuda/
docker compose up -d
docker compose exec llamafactory bash

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第一章 课程概述与模型应用/大模型微调 L1 v2.1-2实践.pdf`（sha `a77888f5f5b8`）· 第9页

2. 源码获取及微调环境配置
 环境配置
Factory/tree/main?tab=readme-ov-file#build-docker)
② For CUDA users:
③ Build without Docker Compose
 基础环境构建完成后检查并升级torch版本
cd docker/docker-cuda/
docker compose up -d
docker compose exec llamafactory bash

### 来源：`AutoDrive/01-感知与融合/20230715-CUDA与TensorRT部署实战课程/9.CUDA与TensorRT部署实战课程（视频 答疑）/第1章、并行处理与GPU体系架构/1_第一章课件 并行处理、GPU体系架构与课程简介.pdf`（sha `181974884d54`）· 第4页

课程框架
Chapter 1: 并行处理与GPU体系架构
• 1.1 并行处理简介
• 串行处理与并行处理的区别
• 并行处理的概念
• 常见的并行处理
• 1.2 GPU并行处理
• GPU与CPU并行处理的一同
• CPU的优化方式
• GPU的特点
• 1.3 环境搭建
• CUDA, cuDNN, TensorRT的版本选择
• 通过docker与Dockerfile进行环境搭建
• vscode与neovim编辑器的环境搭建

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第一章 课程概述与模型应用/大模型微调 L1 v2.1-2实践.pdf`（sha `a77888f5f5b8`）· 第8页

2. 源码获取及微调环境配置
 环境配置
③ Build without Docker Compose
docker build -f ./docker/docker-cuda/Dockerfile \
    --build-arg INSTALL_BNB=false \
    --build-arg INSTALL_VLLM=false \
    --build-arg INSTALL_DEEPSPEED=false \
    --build-arg INSTALL_FLASHATTN=false \
    -t llamafactory:latest .
docker run -dit --gpus=all \
    -v ./hf_cache:/root/.cache/huggingface \
    -v ./ms_cache:/root/.cache/modelscope \
    -v ./data:/app/data \
    -v ./output:/app/output \
    -p 7860:7860 \
    -p 8000:8000 \
    --shm-size 16G \
    --name llamafactory \
    llamafactory:latest
docker exec -it llamafactory bash

