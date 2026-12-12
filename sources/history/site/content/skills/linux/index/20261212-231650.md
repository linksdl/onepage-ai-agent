+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Linux"
skill_id = "linux"
level = "基础"
status = "mastered"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "文件系统与权限、进程管理、系统服务、性能排查"
math = false
source = "sources/content/skills/linux.md"
+++

# Linux

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`linux`

## 技能概述

文件系统与权限、进程管理、系统服务、性能排查

## 知识点拆解

- **文件系统与权限**
- **进程管理**
- **系统服务**
- **性能排查**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「文件系统与权限」的原理与适用场景？
- 能否说清「进程管理」的原理与适用场景？
- 能否说清「系统服务」的原理与适用场景？
- 能否说清「性能排查」的原理与适用场景？

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第七章 模型部署实践/Project3-模型部署实践.pdf`（sha `eb0bbac185de`）· 第3页

1.1 安装Docker
如果是wins系统的话，可以参考下这篇：Win11 安装 Docker Desktop 和 WSL2 并进
行安装位置迁移_windows 11 wsl 修改安装位置-CSDN博客
如果是linux的话，可以参考下这篇： 在Ubuntu 20.04上下载并使用Docker的详细步骤
及示例_ubuntu20.04安装docker教程-CSDN博客
如果是centos的话，可以参考这篇： Linux安装最新版Docker完整教程（建议收藏）
_linux安装docker教程-CSDN博客
如果是mac的话，可以参考下这篇：MacOS系统安装Docker（非常详细）从零基础入
门到精通，看完这一篇就够了_mac安装docker-CSDN博客
1.2 Docker运行
1. 拉取TGI最新的镜像，（速度慢的话，需要用好用点的梯子或者换国内镜像）
docker pull ghcr.io/huggingface/text-generation-inference:latest
或者这里有老师跑过的镜像: 【超级会员V5】通过百度网盘分享的文件：TGI镜像链
2.利用docker的TGI镜像部署不同模型，关键参数在你本地需要变动的包括
CUDA_VISIBLE_DEVICES, v , model-id, port以及控制显存的一些参数以防OoM
docker run --gpus all --network host -it --ipc host --privileged -v
/mnt/wangquandong/qwen:/data ghcr.io/huggingface/textgeneration-
inference:latest --model-id /data/Qwen2-7B-Instruct --port 9001 --max-
input-length 125 --max-total-tokens 1200 --waiting-served-ratio 0.5 --
max-batch-prefill-tokens 512 --max-batch-total-tokens 1600 --max-
waiting-tokens 1200 --trust-remote-code
或者也可以建立一个新容器，在容器中执行部署命令,
CUDA_VISIBLE_DEVICES=0 text-generation-launcher --model-id
/mnt/wangquandong/qwen/Qwen2-0___5B-Instruct/ --num-shard 1 --port
9001 --maxinput- length 125 --max-total-tokens 1200 --waiting-served-

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Mastering Chess and Shogi by Self-Play with a
General Reinforcement Learning Algorithm.PDF`（sha `d09423548f22`）· 第15页

Chess Shogi Go
Mini-batches 700k 700k 700k
Training Time 9h 12h 34h
Training Games 44 million 24 million 21 million
Thinking Time 800 sims 800 sims 800 sims
40 ms 80 ms 200 ms
Table S3: Selected statistics of AlphaZero training in Chess, Shogi and Go.
During evaluation, AlphaZero selects moves greedily with respect to the root visit count.
Each MCTS was executed on a single machine with 4 TPUs.
Evaluation
To evaluate performance in chess, we used Stockﬁsh version 8 (ofﬁcial Linux release) as a
baseline program, using 64 CPU threads and a hash size of 1GB.
To evaluate performance in shogi, we used Elmo version WCSC27 in combination with
YaneuraOu 2017 Early KPPT 4.73 64AVX2 with 64 CPU threads and a hash size of 1GB with
the usi option of EnteringKingRule set to NoEnteringKing.
We evaluated the relative strength of AlphaZero (Figure 1) by measuring the Elo rating of
each player. We estimate the probability that player a will defeat player b by a logistic function
p(a defeats b) = 1 1+exp (celo(e(b)−e(a)) , and estimate the ratings e(·) by Bayesian logistic regres-
sion, computed by the BayesElo program (10) using the standard constant celo = 1/400. Elo
ratings were computed from the results of a 1 second per move tournament between iterations
of AlphaZero during training, and also a baseline player: either Stockﬁsh, Elmo or AlphaGo
Lee respectively. The Elo rating of the baseline players was anchored to publicly available
values (29).
We also measured the head-to-head performa

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/PyRoboLearn.pdf`（sha `ad8c85efc009`）· 第12页

Appendix A: Comparison with other Environment Frameworks
A table summarizing parts of the different characteristics of current robot learning frameworks that
provide environments is depicted in Table 3. Note that MuJoCo [21] is not open-source, requires a
license, and depending on that last one might not be free. Also note that while the support for Python
2.7 will end in 2020, some simulators such as Gazebo-ROS and some libraries are still dependent
on Python 2.7.
Name OS Python Simulator Paradigm Robot Problem
Open-AI Gym [2] OSX, Linux 2.7, 3.5 MuJoCo RL 3D chars Manip./Loco.
Gym-Gazebo [3] Ubuntu 18.04 3 Gazebo+ROS RL <5 robots Manip./Nav.
DeepMind Control Suite [5] Ubuntu 14.04/16.04 2.7, 3.5 MuJoCo RL 3D chars Loco./Control
Roboschool [4] OSX, Ubuntu/Debian 3 Bullet RL 3D chars Loco./Control
Pybullet Gym [6, 7] OSX, Linux, Windows 2.7, 3.5 PyBullet RL 3d chars/Atlas Manip./Loco./Control
GibsonEnv [24] Ubuntu 3.5 Bullet PL/RL 3D chars/5 robots Perception/Nav.
Airsim [22] Linux, Windows 3.5+ Unreal Engine/Unity IL/RL AV Nav.
Carla [10] Ubuntu 16.04+, Windows 2.7, 3.5 Unreal Engine IL/RL AV Nav.
Surreal Robotics Suite [23] OSX, Linux 3.5, 3.7 MuJoCo IL/RL Baxter/Sawyer Manip.
S-RL Toolbox [25] N/S 3.5+ PyBullet RL/SRL Kuka/OmniRobot Manip./Nav.
PyRoboLearn Ubuntu 16.04/18.04 2.7, 3.5, 3.6 Agnostic (PyBullet) IL/RL 60+ Manip./Loco./Control
Table 3: Comparisons between different robot learning frameworks that provide environments. PL
stands for perception learning, SRL for s

### 来源：`AI Basics/动手学数据结构与算法/Hands-on-DS/README.md`（sha `2b4548a74500`）· 本地环境搭建和仓库代码运行

火车票管理系统这一大型应用由许多文件构成，读者下载代码仓库后需要在本地搭建C++编译与测试环境后方可动手学习，具体环境搭建方法参见本书附录 B.3。

本书的所有代码在 GNU/Linux 环境下测试编译通过，因此推荐读者采用 g++ 9.4 或更新版本的 GNU C++ 编译器，并选用 ``-lm、-Wall、-Wextra、-O1、-std=c++14`` 等编译参数。例如，读者可以在命令行中执行 ``g++ max1max2Test.cpp -o max1max2Test -lm -Wall -Wextra -O1 -std=c++14`` ，将代码清单1-1 函数 max1 与 max2 的实现及其测试程序的源文件max1max2Test.cpp 编译为可执行文件 max1max2Test。

### 来源：`AI Basics/动手学机器学习/机器学习-吴恩达/Coursera-ML-AndrewNg-Notes-master/code/ex6-SVM/data/emailSample2.txt`（sha `0ee5440e1d74`）· emailSample2

Just got a new PC at home - Dell box with Windows XP. Added a second hard disk
for Linux. Partitioned the disk and have installed Suse 7.2 from CD, which went
fine except it didn't pick up my monitor.

