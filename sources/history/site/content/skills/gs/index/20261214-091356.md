+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "3D Gaussian Splatting"
skill_id = "gs"
level = "进阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 13
description = "3D Gaussian Splatting：各向异性高斯表示、可微光栅化、重建与编辑、动态 4DGS、语义嵌入查询与实时渲染工程。"
math = false
+++

# 3D Gaussian Splatting

> **等级**：进阶 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`gs`

## 技能概述

3D Gaussian Splatting（3DGS）用大量各向异性 3D 高斯椭球表示场景，每个高斯带位置、协方差、不透明度和球谐颜色系数。通过可微的 tile-based 光栅化，把高斯投影到图像平面并 alpha 混合，能从多视图图像中快速优化出可实时渲染的新视角模型。相比 NeRF 的隐式 MLP 查询，3DGS 是显式primitive 表示，训练和渲染速度通常更快，编辑与语义扩展也更直接。

主线是：**SfM 初始化 → 高斯属性优化 → 可微光栅化 → 密度控制 → 动态/语义扩展**。

```mermaid
flowchart TD
    A[多视图图像] --> B[SfM 稀疏点云/相机位姿]
    B --> C[初始化 3D Gaussians]
    C --> D[投影到屏幕空间]
    D --> E[Tile 光栅化 + Alpha 混合]
    E --> F[与真实图像计算损失]
    F --> G[优化位置/协方差/颜色/透明度]
    G --> H[分裂/克隆/剪枝]
    H --> C
```

## 关键要点（联网核实）

- 3DGS 原论文 2023 年提出，核心贡献是显式高斯场景表示与可微实时光栅化。
- 每个高斯的协方差常写成 `Σ = R S Sᵀ Rᵀ`，其中 R 是旋转、S 是缩放，保证半正定并支持各向异性形状。
- 颜色用球谐函数表示，以支持视角相关效果；渲染时按深度排序，对投影后的 2D 高斯做 alpha compositing。
- 训练中会根据梯度进行自适应密度控制：欠重建区域分裂/克隆高斯，冗余区域剪枝。
- 3DGS 依赖较好的初始点云和相机位姿；无纹理、反光、透明、运动模糊场景仍然困难。

## 表示与渲染

高斯属性包括：

| 属性 | 含义 | 优化方式 |
| --- | --- | --- |
| position | 高斯中心 μ | 梯度下降，需注意尺度 |
| covariance | 椭球形状 Σ | 优化旋转四元数与缩放 |
| opacity | α 透明度 | sigmoid 约束到 [0,1] |
| color | 球谐系数 | 按视角计算颜色 |
| semantic feature | 语义/语言嵌入 | 蒸馏 2D 模型特征 |

渲染过程：

1. 将相机外参/内参作用于高斯中心；
2. 计算 3D 协方差在屏幕空间的 2D 投影；
3. 按 tile 分配高斯，做并行光栅化；
4. 按深度排序并 alpha 混合得到像素颜色；
5. 与真值图像计算 L1 + SSIM 等损失。

## 与 NeRF 对比

| 维度 | NeRF | 3DGS |
| --- | --- | --- |
| 场景表示 | 隐式 MLP + 体密度 | 显式高斯集合 |
| 渲染 | 光线步进采样 | 投影 + 光栅化 |
| 训练速度 | 相对慢 | 通常快很多 |
| 实时渲染 | 需蒸馏/加速 | 原生高效 |
| 编辑 | 需间接控制隐式场 | 可直接操作高斯 |
| 缺点 | 速度慢 | 显存占用大、几何精度依赖初始化 |

## 动态与 4D 扩展

静态 3DGS 假设场景不变；动态场景常用以下方法：

- **Canonical space + deformation field**：把每一时刻的高斯变形到规范空间，用时间条件 MLP 预测位移/旋转。
- **逐帧高斯 + 时间轨迹**：每帧独立优化，再用光流或跟踪建立对应。
- **非刚体形变约束**：加入物理平滑、骨架先验或关键点轨迹，减少飘移。
- **事件/视频联合训练**：利用时序一致性处理快速运动和遮挡。
- **4D 编辑**：在形变场上做时间裁剪、速度重定时或动作迁移。

动态 4DGS 的难点是“几何变化”和“外观变化”耦合，容易被相机运动误导，需要轨迹、深度或传感先验辅助。

## 语义与编辑

- **语义蒸馏**：把 CLIP/SAM/DINO 等 2D 特征蒸馏到高斯属性，实现按文本查询区域（LangSplat 系）。
- **局部编辑**：删除/移动/重着色某组高斯，再重新渲染；比隐式场更直观。
- **重建与生成结合**：3DGS 可作为 `3d-gen` 的显式表示输出，也可作为 `slam` 的地图后端。
- **与 VLM 结合**：文本查询 → 语义高斯掩码 → 机器人操作目标定位（见 `vlm`、`generalist-policy`）。

## 工程要点

- **相机位姿质量**：SfM 误差会直接变成重影和漂浮物；必要时用标定板或 SLAM 后端优化。
- **显存管理**：百万级高斯属性占用大，需分块训练、压缩球谐阶数、剪枝透明高斯。
- **尺度与最近平面**：场景尺度、near/far 设置不当会导致投影数值不稳。
- **背景与天空**：远处背景可用天空盒或低阶球谐简化，避免大量高斯浪费在无穷远。
- **评测**：同时看 PSNR/SSIM/LPIPS、渲染 FPS、高斯数量、显存和几何质量；仅看 PSNR 容易忽略漂浮伪影。
- **下游适配**：机器人/自动驾驶更关心深度一致性、遮挡边界和语义可用，而非纯视觉相似（见 `eval-ml`、`depth-est`）。

## 面试追问链

1. **Q**：3DGS 为什么比 NeRF 快？
   **A**：NeRF 每条光线需在 MLP 上多次采样积分；3DGS 把场景存成显式高斯，用 GPU tile 光栅化直接投影并混合，避免大量 ray marching 查询。

2. **Q**：为什么使用各向异性高斯？
   **A**：真实场景表面和物体在不同方向上的尺度差异很大，各向同性球体会浪费大量 primitive；各向异性椭球能用更少高斯贴合细长边缘和平面结构。

3. **Q**：3DGS 的漂浮伪影从哪里来？
   **A**：常来自错误的相机位姿、透明/反光物体、动态物体未建模、密度控制过度或深度歧义。可通过更好初始化、时序约束、剪枝和正则缓解。

4. **Q**：如何把 3DGS 变成可查询语义地图？
   **A**：把 2D 基础模型特征蒸馏到高斯语义属性，建立文本-特征对齐；推理时按文本相似度筛选高斯，得到可渲染、可定位的语义区域。

5. **Q**：动态 4DGS 的核心难点是什么？
   **A**：需要同时解释相机运动和物体运动。若没有轨迹、深度或物理约束，优化容易把真实形变错误归因到相机，导致几何漂移和时序闪烁。

<!-- course-full-migration:autodrive:面向科研落地的3DGS全栈实战教程-8eb67b44 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250128-面向科研落地的3DGS全栈实战教程（视频+答疑） · 第一章

一、视觉重建基础
主  讲:Jeff
公众号:自动驾驶之心

主要内容
1
视觉重建基础算法2
计算机图形学
3 3DGS 和 NERF
4 课程框架与配置

计算机图形学01

计算机图形学
自动驾驶之心
www.zdjszx.com
什么是计算机图形学?
-计算机图形学是利用计算机研究图形的表示、生成、处理和显示的学科
-计算机图形学是计算机科学中最为活跃的分支之一,相关技术(比如渲染、仿
真和重建)在工业界得到了广泛应用
为什么研究图形学?

电影特效
自动驾驶之心
www.zdjszx.com

游戏
自动驾驶之心
www.zdjszx.com

计算机仿真
自动驾驶之心
www.zdjszx.com

计算机图形学
自动驾驶之心
www.zdjszx.com
如何在计算机中表示、计算、处理和显示图形,构成了计算机
图形学的主要研究内容,这些内容包含以下几个方面:
– 几何表示、
– 光的传播理论、
– 光栅化成像、
– 动画与模拟

几何表示
自动驾驶之心
www.zdjszx.com
隐式表示:
显式表示:
-代数曲面
-水平集
-符号距离函数(SDF)
...
-点云
-多边形面
-占据网格(OCC)
...

光的传播理论
自动驾驶之心
www.zdjszx.com
在计算机图形学中,光是模拟现实世界中的光线传播和相互作用的重要因素。
光线在场景中从光源发出,经过物体表面的反射、折射和吸收等过程,最终
到达相机或观察者的眼睛,从而形成我们所看到的图像。

光栅化成像
自动驾驶之心
www.zdjszx.com
所有物体的三维模型都是由多边形组成的,而多边形的面数决定了模型的光
滑程度,而组成模型的最基本图形是三角形,这些三角形的顶点在经过变换
投影到屏幕上后仍然为三角形,而通过知道这些三角形覆盖了哪些像素从而
在屏幕上采样,进而画出一张该模型二维图像的过程就称作光栅化。

动画与模拟
自动驾驶之心
www.zdjszx.com
动画:
在图形学中,动画可以理解为物体建模或者是几何的一种扩展,动画就是可以让这些
建模和几何在不同的时间有不同的形状或其它属性,也就是加了一个时间的维度。
模拟:
通过计算各种不同的物理公式,从而知道物体在不同时刻的位置,速度和受力情况等
物理属性。

计算机图形学
自动驾驶之心
www.zdjszx.com
计算机图形学的会议和期刊
–会议:SIGGRAPH/SIGGRAPH ASIA, Eurographics, Pacific Graphics, Computer
Graphics International Graphics Interface, Computational Visual media SMP, IEEE
SMI, GMP
–期刊:ACM Transactions on Graphics, IEEE Transactions on Visualization and
Computer Graphics, Computer Graphics Forum, IEEE Computer Graphics and
Application Computer & Graphics, The Visual Computer, Computational Visual
Media

视觉重建基础算法02

视觉重建
自动驾驶之心
www.zdjszx.com
计算机视觉 计算机图形学
视觉重建

发展历程
自动驾驶之心
www.zdjszx.com
《Multiple view geometry in computer vision》
图像特征点检测与匹配
从运动恢复结构(SFM)
多视图立体(MVS)
无序图像 图像检索 图像特征点匹配 稀疏重建 稠密重建
同时定位和建图(SLAM)

图像特征点的检测与匹配
自动驾驶之心
www.zdjszx.com
-特征点:
通常是角点,区分度高
-描述子:
通常是一个向量,用来描
述特征点周围像素的信息
-关键性能:
尺度不变性和旋转不变性
-常用方法:
(a): SIFT  (b): SURF  (c): ORB
计算速度:ORB>SURF>SIFT
旋转鲁棒性:SURF>ORB>SIFT
尺度鲁棒性:SURF>SIFT>ORB
旋转不变性 尺度不变性

从动作恢复结构(SFM)
自动驾驶之心
www.zdjszx.com
图像特征点检测与匹配
从运动恢复结构(SFM)
多视图立体(MVS)
同时定位和建图(SLAM)

从动作恢复结构(SFM)
自动驾驶之心
www.zdjszx.com
输入 输出
-欧式结构恢复(相机内参已知,外参未知)
-仿射结构恢复(相机为仿射相机,内、外参均
未知)
-透视结构恢复(相机为透视相机,内、外参均
未知)
缺点:仅靠图像去重建的三维场景与真实场景相差一个相似变换(旋转、平移、缩放)
算法细节:
1.求解基础矩阵F;
采用归一化八点法:首先对左图o1和右图o2进行SIFT特征提取,得到每一
个特征点的描述子,从而建立两张图的特征点的对应关系。然后用
RANSAC的方法去估计变换矩阵从而剔除错误的匹配点。
2.利用F与摄像机内参数K求解本质矩阵E;
3.通过奇异值分解(SVD)来分解E,从而获得旋转矩阵R与位移向量T;
4.三角化求解三维点坐标;
5.捆集调整(BA):优化重投影误差来优化R,T和点云

相关工作
自动驾驶之心
www.zdjszx.com
LoFTR: Detector-Free Local Feature Matching with Transformers. CVPR 2021.

相关工作
自动驾驶之心
www.zdjszx.com
Pixel-Perfect Structure-from-Motion with Featuremetric Refinement. ICCV 2021.

相关工作
自动驾驶之心
www.zdjszx.com
Detector-Free Structure from Motion. CVPR 2024.

多视角立体(MVS)
自动驾驶之心
www.zdjszx.com
图像特征点检测与匹配
从运动恢复结构(SFM)
多视图立体(MVS)
同时定位和建图(SLAM)

多视角立体(MVS)
自动驾驶之心
www.zdjszx.com
缺点:依赖图片数量和相机参数的精度,无法处理高光,阴影以及弱纹理区域。
多视图立体(MVS)是假设相机参数已知的情况下,寻找空间中具有光度一致性的
点,对场景进行立体匹配的过程。
1. 进行全局视图选择:根据 SfM 提取的三维特征、以及 SIFT 提取的像素特征等特
征,从所有的视图中挑选出一批与参考视图相邻的视图,以用于立体视觉匹配;
2. 进行局部视图选择:在处理某个特定像素时,根据其它已估计出的像素深度、像
素对应物体表面的朝向、相邻视图和参考视图之间的视差等特征,从上一步挑选
出的一批相邻视图之中再次进行挑选,得到一小批真正用于计算像素深度的视图;
3. 根据匹配的优先级从这一小批视图中估计出像素的深度。

相关工作
自动驾驶之心
www.zdjszx.com
COLMAP

相关工作
自动驾驶之心
www.zdjszx.com
MVSNet: Depth Inference for Unstructured Multi-view Stereo. ECCV 2018.

相关工作
自动驾驶之心
www.zdjszx.com
DUSt3R: Geometric 3D Vision Made Easy. CVPR 2024.

同时定位与建图(SLAM)
自动驾驶之心
www.zdjszx.com
图像特征点检测与匹配
从运动恢复结构(SFM)
多视图立体(MVS)
同时定位和建图(SLAM)

同时定位与建图(SLAM)
自动驾驶之心
www.zdjszx.com
同时定位与建图(SLAM)机器人自主导航的核心,它通过同步定位和建图,使机器人能够
在未知环境中自主移动。其中定位主要是解决“在什么地方”的问题,而建图主要是解
决“周围环境是什么样”的问题。
ORB-SLAM: a Versatile and Accurate Monocular SLAM System.
IEEE Transactions on Robotics 2015.
LSD-SLAM: Large-Scale Direct Monocular SLAM. ECCV 2024.

3DGS 和 NeRF03

神经辐射场(NeRF)
自动驾驶之心
www.zdjszx.com
NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. ECCV 2020
神经网络 + 体渲染
-优点:
1.渲染高质量的任意
分辨率的场景新视角
图像;
2.生成完整的物体几
何信息。
-缺点:
1.训练时间长:通常
需要十几个小时;
2.渲染速度慢:通常
不到1Hz。

3D高斯泼溅(GS)
自动驾驶之心
www.zdjszx.com
-优点:
1.训练时间短,渲染
速度快(可达到实时);
2.可以逼真地还原真
实场景。
-缺点:
1.几何精度较低;
2.对于大规模场景有
性能瓶颈;
3.对场景光照建模难,
在复杂光照条件下表
现不佳。

3DGS的研究方向
自动驾驶之心
www.zdjszx.com
1.存储优化
2. 渲染质量增强
3. 物理仿真
4. 表面重建
5. SLAM
6. 场景重打光

3DGS的应用
自动驾驶之心
www.zdjszx.com
自动驾驶闭环仿真:
机器人真实训练数据增广:

3DGS的应用
自动驾驶之心
www.zdjszx.com
图像编辑:
动作跟踪:

课程框架与配置04

课程框架与配置
自动驾驶之心
www.zdjszx.com
-第一章:视觉重建基础
-主要是三维重建的相关基础知识
-第二章:3DGS大观
-主要是对3DGS的框架进行梳理
-第三章:静态场景重建
-主要是3DGS在静态场景中的改进工作
以及相关实战
-第四章:动态场景重建
-主要是3DGS在动态场景中的改进工作
以及相关实战
-第五章:场景表面重建
-主要是3DGS在场景表面重建中的改进工作
以及相关实战
-第六章:自动驾驶场景重建
-主要是3DGS在自动驾驶场景中的改进工作
以及相关实战
-第七章:课程大作业
-动手搭建一个自动驾驶场景仿真系统
-第八章:升学和求职模块
-升学和求职中的一些经验分享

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

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 39

<!-- course-full-migration:autodrive:面向科研落地的3DGS全栈实战教程-ca8c68b0 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250128-面向科研落地的3DGS全栈实战教程（视频+答疑） · 第七章

七、课程大作业
主 讲:Jeff
公众号:自动驾驶之心

主要内容
1
驾驶场景光照计算
2 驾驶场景表面重建
3
驾驶场景编辑4
真实感优化5
大作业说明
后续工作6

大作业说明01

大作业说明
自动驾驶之心
www.zdjszx.com
What: 在驾驶场景中加入运动的车和障碍物

大作业说明
自动驾驶之心
www.zdjszx.com
Why:
1、仿真自动驾驶的长尾问题场景,测试端到端模型的鲁棒性,从而挑
选出可以处理长尾问题的模型参数;
2、通过生成这些边缘场景来扩充用于训练模型的数据集,从而改进模
型在这些场景中的表现。

大作业说明
自动驾驶之心
www.zdjszx.com
How:
表面重建 光照计算 场景编辑 真实感优化视频 视频
其他相关项目代码:在本章材料中的mipgaus_light/submodules下

驾驶场景表面重建02

驾驶场景表面重建
自动驾驶之心
www.zdjszx.com
泊松重建算法详解:
https://zhuanlan.zhihu.com/p/658160257
点云+法线 Mesh

驾驶场景表面重建
自动驾驶之心
www.zdjszx.com
泊松重建TSDF Fusion重建 TSDF Fusion重建

驾驶场景表面重建
自动驾驶之心
www.zdjszx.com
获得场景法线先验:
命令:cd submodules/DSINE
python test.py –temp_path 数据集路径
RGB 法线

驾驶场景表面重建
自动驾驶之心
www.zdjszx.com
提取场景天空部分的掩膜:
命令:cd submodules/Grounded-Segment-Anything
python grounded_sam_demo_p.py –temp_path 数据集路径
RGB 天空的掩膜

驾驶场景表面重建
自动驾驶之心
www.zdjszx.com
读取法线先验:
计算法线损失:

驾驶场景表面重建
自动驾驶之心
www.zdjszx.com
计算深度平滑损失:

驾驶场景表面重建
自动驾驶之心
www.zdjszx.com
训练和测试:
命令:python scripts/run_ad.py
python scripts/run_nerf_synthetic_mtmt.py
获取场景mesh:
命令:pip install vdbfusion
cd submodules/depthfusion
python generate_gt.py --data_path 训好的模型路径

驾驶场景光照计算03

驾驶场景光照计算
自动驾驶之心
www.zdjszx.com
HDR生成网络:

驾驶场景光照计算
自动驾驶之心
www.zdjszx.com
命令:cd  submodules/skydome_lighting
python mc_to_sky/tools/infer.py -y ./mc_to_sky/logs/stage2_log/config.yaml \
-c ./mc_to_sky/logs/stage2_log/lightning_logs/version_0/checkpoints/epoch=269 \
-val_loss=0.10.ckpt -i {训好的模型路径}/train/ours_30000/gt_2 -o {训好的模型路径}/light
计算场景光照:
RGB图
HDR图

驾驶场景编辑04

驾驶场景编辑
自动驾驶之心
www.zdjszx.com
下载链接:
https://www.blender.org/download/

真实感优化05

真实感优化
自动驾驶之心
www.zdjszx.com
优化前 优化后
alpha-blending融合:融合图像=物体图像 x alpha + 环境图像 x (1-alpha)

真实感优化
自动驾驶之心
www.zdjszx.com
Harmonizer: High-Resolution Image/Video Harmonization. ECCV 2024.

真实感优化
自动驾驶之心
www.zdjszx.com
命令:python run.py
submodules/Harmonizer/demo/video_harmonization/run.py

后续工作06

后续工作
自动驾驶之心
www.zdjszx.com
1、将手动编辑过程自动化:
AutoVFX: Physically Realistic Video Editing from Natural Language Instructions. 3DV 2025.

后续工作
自动驾驶之心
www.zdjszx.com
2、进一步优化编辑结果的真实感:
Scaling In-the-Wild Training for Diffusion-based Illumination Harmonization and Editing by Imposing
Consistent Light Transport. ICLR 2025.

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
28

<!-- course-full-migration:autodrive:面向科研落地的3DGS全栈实战教程-62eeee89 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250128-面向科研落地的3DGS全栈实战教程（视频+答疑） · 1 表面重建开山之作-2DGS

五、场景表面重建-2DGS
主 讲:Jeff
公众号:自动驾驶之心

表面重建开山之作:
2DGS01
2DGS: 2D Gaussian Splatting for Geometrically Accurate
Radiance Fields. SIGGRAPH 2024.
原文链接: https://arxiv.org/abs/2403.17888
代码链接: https://github.com/hbb1/2d-gaussian-splatting

算法动机和研究思路
3
www.zdjszx.com
- 场景中物体的表面本质上是一个薄层,而非 Gaussian 球体
- 3D Gaussian 没有明确的法向定义
- 渲染过程中 3D Gaussian 有视角不一致问题

算法动机和研究思路
4
www.zdjszx.com
- 2D Gaussian 是一个面,符合表面的本质
- 2D Gaussian 有明确的法向定义
- 2D Gaussian 在多视角下一致

方法介绍
5
www.zdjszx.com

方法介绍
6
www.zdjszx.com

损失函数
7
www.zdjszx.com

性能比较
8
www.zdjszx.com

性能比较
9
www.zdjszx.com

性能比较
10
www.zdjszx.com
局限性:
-semi-transparent surfaces 透明表面重建困难
-favors texture-rich over geometry-rich areas 优化策略偏向纹理丰富区域
-trade-off between image quality and geometry 质量-精度权衡

引入深度和法向先验:
DN-Splatter03
DN-Splatter: Depth and Normal Priors for Gaussian
Splatting and Meshing. WACV 2025
原文链接: https://arxiv.org/pdf/2403.17822
代码链接: https://github.com/maturk/dn-splatter

算法动机和研究思路
12
www.zdjszx.com

13
www.zdjszx.com
算法动机和研究思路

方法介绍
14
www.zdjszx.com

方法介绍
15
www.zdjszx.com

方法介绍
16
www.zdjszx.com

方法介绍
17
www.zdjszx.com

性能比较
18
www.zdjszx.com

性能比较
19
www.zdjszx.com

性能比较
20
www.zdjszx.com

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星
球,获取更多硬核干货
公众号
知识星球
22

<!-- course-full-migration:autodrive:面向科研落地的3DGS全栈实战教程-1203a85f -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250128-面向科研落地的3DGS全栈实战教程（视频+答疑） · 2 PGSR

浙大快速重建表示算法:
PGSR02
PGSR: Planar-based Gaussian Splatting for Efficient and High-Fidelity Surface Reconstruction. TVCG 2024.
文章链接:https://arxiv.org/pdf/2406.06521
代码链接:https://github.com/zju3dv/PGSR

算法动机和研究思路
自动驾驶之心
www.zdjszx.com

算法动机和研究思路
自动驾驶之心
www.zdjszx.com
动机:
1、传统方法表面重建质量低;
2、基于NeRF的方法训练速度慢;
3、基于3DGS的方法表面重建精度低

方法介绍
自动驾驶之心
www.zdjszx.com

方法介绍
自动驾驶之心
www.zdjszx.com
椭球 -> 椭圆盘:
渲染法线:
平面距离:
渲染深度:

方法介绍
自动驾驶之心
www.zdjszx.com

方法介绍
自动驾驶之心
www.zdjszx.com
多视图正则化损失:
1、多视图几何一致性
2、多视图光度一致性

方法介绍
自动驾驶之心
www.zdjszx.com
多视图几何一致性:
多视图光度一致性:
归一化交叉关联度(NCC):

方法介绍
自动驾驶之心
www.zdjszx.com

方法介绍
自动驾驶之心
www.zdjszx.com
建立长方体包围盒 划分网格 迭代更新TSDF网格 找等值面
TSDF Fusion

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

应用
自动驾驶之心
www.zdjszx.com

实战
自动驾驶之心
www.zdjszx.com
1、环境和数据集的配置
2、 核心代码讲解
3、 局限性分析和改进策略
4、 未来研究方向

实战
自动驾驶之心
www.zdjszx.com
1、环境和数据集的配置
2、 核心代码讲解
3、 局限性分析和改进策略
4、 未来研究方向

实战
自动驾驶之心
www.zdjszx.com
1、环境和数据集的配置
2、 核心代码讲解
3、 局限性分析和改进策略
4、 未来研究方向

实战
自动驾驶之心
www.zdjszx.com

实战
自动驾驶之心
www.zdjszx.com
无偏深度

实战
自动驾驶之心
www.zdjszx.com
无偏深度

实战
自动驾驶之心
www.zdjszx.com
深度滤波

实战
自动驾驶之心
www.zdjszx.com

实战
自动驾驶之心
www.zdjszx.com

实战
自动驾驶之心
www.zdjszx.com

实战
自动驾驶之心
www.zdjszx.com

实战
自动驾驶之心
www.zdjszx.com

实战
自动驾驶之心
www.zdjszx.com

实战
自动驾驶之心
www.zdjszx.com
多视图几何一致性损失:
遮挡相关的掩膜

实战
自动驾驶之心
www.zdjszx.com
多视图光度一致性损失1:

实战
自动驾驶之心
www.zdjszx.com
多视图光度一致性损失2:
单应性矩阵:

实战
自动驾驶之心
www.zdjszx.com
曝光补偿:

实战
自动驾驶之心
www.zdjszx.com
建立长方体包围盒并划分网格
迭代更新TSDF网格

实战
自动驾驶之心
www.zdjszx.com

实战
自动驾驶之心
www.zdjszx.com
1、环境和数据集的配置
2、 核心代码讲解
3、 局限性分析和改进策略
4、 未来研究方向

实战
自动驾驶之心
www.zdjszx.com
局限性:场景中的反光和阴影会破坏多视角一致性,导致PGSR的重建结果在这些区域的质量比较差

实战
自动驾驶之心
www.zdjszx.com
2. 加入几何先验约束:
1. 获得几何先验:
https://github.com/baegwangbin/DSINE

实战
自动驾驶之心
www.zdjszx.com
1、环境和数据集的配置
2、 核心代码讲解
3、 局限性分析和改进策略
4、 未来研究方向

实战
自动驾驶之心
www.zdjszx.com
Structured 3D Latents for Scalable and Versatile 3D Generation. CVPR 2025.
GenFusion: Closing the Loop between Reconstruction and Generation via Videos. CVPR 2025.
1. 结合生成模型解决物体表面缺失问题
2. 结合Diffusin模型解决场景内容缺失问题

自动驾驶之心
全栈知识矩阵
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

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
40

<!-- course-full-migration:autodrive:面向科研落地的3DGS全栈实战教程-5fd6ac2c -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250128-面向科研落地的3DGS全栈实战教程（视频+答疑） · 1 DrivingGaussian

六、自动驾驶场景重建-混合GS
主  讲:Jeff
公众号:自动驾驶之心

主要内容
1
自动驾驶场景重建代表作:STREET GAUSSIANS2
北大环视场景重建算法:DRIVINGGAUSSIAN
3 动静态解耦巅峰之作:DESIRE-GS
4 实战:STREET GAUSSIANS
5 本章总结

北大环视场景重建算法:
DrivingGaussian01
Drivinggaussian: Composite gaussian splatting for surrounding dynamic autonomous driving scenes.
CVPR 2024.
文章链接:
https://openaccess.thecvf.com/content/CVPR2024/papers/Zhou_DrivingGaussian_Composite_Gaussian_Spl
atting_for_Surrounding_Dynamic_Autonomous_Driving_Scenes_CVPR_2024_paper.pdf
代码链接:
https://github.com/VDIGPKU/DrivingGaussian?tab=readme-ov-file

算法动机和研究思路
自动驾驶之心
www.zdjszx.com

算法动机和研究思路
自动驾驶之心
www.zdjszx.com

算法动机和研究思路
自动驾驶之心
www.zdjszx.com
4D Gaussian Splatting for Real-Time Dynamic Scene Rendering
Deformable 3D Gaussians for High-Fidelity Monocular Dynamic Scene Reconstruction
Spacetime Gaussian Feature Splatting for Real-Time Dynamic View Synthesis

方法介绍
自动驾驶之心
www.zdjszx.com

方法介绍
自动驾驶之心
www.zdjszx.com

增量式的静态3D高斯
自动驾驶之心
www.zdjszx.com

组合动态高斯图
自动驾驶之心
www.zdjszx.com

环视视角下的LiDAR先验
自动驾驶之心
www.zdjszx.com

通过GS进行全局渲染及损失函数
自动驾驶之心
www.zdjszx.com
损失函数:

数据集
自动驾驶之心
www.zdjszx.com
nuScenes:
KITTI-360:

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com
不同的初始化方法:
不同子模块的作用:

性能比较
自动驾驶之心
www.zdjszx.com
边界情况仿真:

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

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 20

<!-- course-full-migration:autodrive:面向科研落地的3DGS全栈实战教程-f0697946 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250128-面向科研落地的3DGS全栈实战教程（视频+答疑） · 2 Street Gaussians

自动驾驶场景重建代表作:
Street Gaussians02
Street Gaussians: Modeling Dynamic Urban Scenes with Gaussian Splatting. ECCV 2024.
文章链接:https://arxiv.org/pdf/2401.01339
代码链接:https://github.com/zju3dv/street_gaussians

算法动机和研究思路
自动驾驶之心
www.zdjszx.com
EmerNeRF: Emergent Spatial-Temporal Scene Decomposition via Self-
Supervision.

算法动机和研究思路
自动驾驶之心
www.zdjszx.com
渲染图像 场景深度,分割和光流
语义信息

算法动机和研究思路
自动驾驶之心
www.zdjszx.com

方法介绍
自动驾驶之心
www.zdjszx.com

背景模型
自动驾驶之心
www.zdjszx.com

物体模型
自动驾驶之心
www.zdjszx.com

物体模型
自动驾驶之心
www.zdjszx.com

初始化
自动驾驶之心
www.zdjszx.com

渲染
自动驾驶之心
www.zdjszx.com

损失函数
自动驾驶之心
www.zdjszx.com

数据集
自动驾驶之心
www.zdjszx.com
Waymo:
KITTI:

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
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

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 21

<!-- course-full-migration:autodrive:面向科研落地的3DGS全栈实战教程-ba2d4293 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250128-面向科研落地的3DGS全栈实战教程（视频+答疑） · 3 DESIRE-GS

动静态解耦巅峰之作:
DESIRE-GS03
文章链接: https://arxiv.org/abs/2411.11921
代码链接: https://github.com/chengweialan/DeSiRe-GS
DeSiRe-GS: 4D Street Gaussians for Static-Dynamic Decomposition and Surface Reconstruction for Urban Driving
Scenes

算法动机和研究思路
自动驾驶之心
www.zdjszx.com

算法动机和研究思路
自动驾驶之心
www.zdjszx.com
HUGS: Holistic Urban 3D Scene Understanding via Gaussian Splatting.
CVPR 2024.

算法动机和研究思路
自动驾驶之心
www.zdjszx.com

算法动机和研究思路
自动驾驶之心
www.zdjszx.com
Periodic Vibration Gaussian: Dynamic Urban Scene Reconstruction and Real-time Rendering

算法动机和研究思路
自动驾驶之心
www.zdjszx.com

方法介绍
自动驾驶之心
www.zdjszx.com

阶段1:动态掩码解析
自动驾驶之心
www.zdjszx.com

阶段2:静态动态分解
自动驾驶之心
www.zdjszx.com

表面重建
自动驾驶之心
www.zdjszx.com

损失函数
自动驾驶之心
www.zdjszx.com

数据集
自动驾驶之心
www.zdjszx.com
Waymo:
KITTI:

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

自动驾驶之心
全栈知识矩阵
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

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星
球,获取更多硬核干货
公众号
知识星球
20

<!-- course-full-migration:autodrive:面向科研落地的3DGS全栈实战教程-d83a23e6 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250128-面向科研落地的3DGS全栈实战教程（视频+答疑） · 1 动态场景重建开山之作-4DGS

四、动态场景重建-4DGS
主 讲:Jeff
公众号:自动驾驶之心

动态场景重建开山之作:
4DGS01
4D Gaussian Splatting for Real-Time Dynamic Scene
Rendering. CVPR 2024
原文链接: https://arxiv.org/abs/2310.08528
代码链接: https://github.com/hustvl/4DGaussians

算法动机和研究思路
3
www.zdjszx.com
VR/AR 电影/游戏

算法动机和研究思路
4
www.zdjszx.com

方法介绍
5
www.zdjszx.com

方法介绍
6
www.zdjszx.com

方法介绍
7
www.zdjszx.com

方法介绍
8
www.zdjszx.com
为什么使用累乘?
Hadamard积:

损失函数
9
www.zdjszx.com

损失函数
10
www.zdjszx.com
不加TV损失 加TV损失
TV 损失:

性能比较
11
www.zdjszx.com

性能比较
12
www.zdjszx.com

性能比较
13
www.zdjszx.com

性能比较
14
www.zdjszx.com
数据局限性:
-Large motion 大幅度运动
-Absence of background points 背景点缺失
-Unprecise camera poses 相机位姿不精确
功能局限性:
-Split the joint motion of static and dynamic Gaussians 动静共同运动的分离
- Heavy querying on urban-scale reconstruction 城市规模重建中的大量查询

时空高斯算法:
Spacetime Gaussian03
Spacetime Gaussian Feature Splatting for Real-Time
Dynamic View Synthesis. CVPR 2024.
原文链接: https://arxiv.org/abs/2312.16812
代码链接: https://github.com/oppo-us-
research/SpacetimeGaussians

算法动机和研究思路
16
www.zdjszx.com

方法介绍
17
www.zdjszx.com

方法介绍
18
www.zdjszx.com

方法介绍
19
www.zdjszx.com

优化过程
20
www.zdjszx.com
L1 Loss and D-SSIM loss

优化过程
21
www.zdjszx.com

性能比较
22
www.zdjszx.com

性能比较
23
www.zdjszx.com

性能比较
24
www.zdjszx.com

性能比较
25
www.zdjszx.com

性能比较
26
www.zdjszx.com
局限性:
-On-the-fly training 不支持在线训练
-Multi-view video input 需求多视角视频输入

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
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星
球,获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 28

<!-- course-full-migration:autodrive:面向科研落地的3DGS全栈实战教程-bdc890d5 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250128-面向科研落地的3DGS全栈实战教程（视频+答疑） · 实战：Deformable GS

可变形高斯算法:
Deformable GS02
Deformable 3D Gaussians for High-Fidelity Monocular Dynamic Scene Reconstruction. CVPR 2024.
文章链接:https://arxiv.org/abs/2309.13101
代码链接:https://github.com/ingra14m/Deformable-3D-Gaussians

算法动机和研究思路
自动驾驶之心
www.zdjszx.com

算法动机和研究思路
自动驾驶之心
www.zdjszx.com
复杂的拓扑结构 复杂的物理属性

算法动机和研究思路
自动驾驶之心
www.zdjszx.com
D-NeRF: Neural Radiance Fields for Dynamic Scenes.
CVPR2021.

算法动机和研究思路
自动驾驶之心
www.zdjszx.com
Ψt : (x, 0) → 0 Ψx : (x + ∆x, d) → (c, σ)

算法动机和研究思路
自动驾驶之心
www.zdjszx.com

方法介绍
自动驾驶之心
www.zdjszx.com

方法介绍
自动驾驶之心
www.zdjszx.com

方法介绍
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

性能比较
自动驾驶之心
www.zdjszx.com

实战
自动驾驶之心
www.zdjszx.com
1、环境和数据集的配置
2、 核心代码讲解
3、 局限性分析和改进策略
4、 未来研究方向

实战
自动驾驶之心
www.zdjszx.com
1、环境和数据集的配置
2、 核心代码讲解
3、 局限性分析和改进策略
4、 未来研究方向

实战
自动驾驶之心
www.zdjszx.com
git clone https://github.com/ingra14m/Deformable-3D-Gaussians --
recursive
cd Deformable-3D-Gaussians
conda create -n deformable_gaussian_env python=3.7
conda activate deformable_gaussian_env
# install pytorch
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 --extra-index-url
https://download.pytorch.org/whl/cu116
# install dependencies
pip install -r requirements.txt

实战
自动驾驶之心
www.zdjszx.com
requirements.txt

实战
自动驾驶之心
www.zdjszx.com
1、环境和数据集的配置
2、 核心代码讲解
3、 局限性分析和改进策略
4、 未来研究方向

实战
自动驾驶之心
www.zdjszx.com
scene.json:
metadata.json:

实战
自动驾驶之心
www.zdjszx.com

实战
自动驾驶之心
www.zdjszx.com
平滑项:

实战
自动驾驶之心
www.zdjszx.com

实战
自动驾驶之心
www.zdjszx.com
1、环境和数据集的配置
2、 核心代码讲解
3、 局限性分析和改进策略
4、 未来研究方向

实战
自动驾驶之心
www.zdjszx.com
局限性:
1、对可变形场的建模方式比较单一,只是用神经网络去隐式地拟合高斯参
数的偏置,缺乏可解释性;
2、 直接将高斯参数偏置加在原始高斯参数上,没有约束可变形场的输出。

实战
自动驾驶之心
www.zdjszx.com
多项式拟合:
傅利叶级数拟合:
可变形场:

实战
自动驾驶之心
www.zdjszx.com
时域平滑损失:
KNN刚体损失:

实战
自动驾驶之心
www.zdjszx.com
GT Deformable GS 加入改进策略

实战
自动驾驶之心
www.zdjszx.com
1、环境和数据集的配置
2、 核心代码讲解
3、 局限性分析和改进策略
4、 未来研究方向

实战
自动驾驶之心
www.zdjszx.com
结合仿真引擎:
结合动态点云估计模型:
Gaussian-Informed Continuum for Physical Property Identification and Simulation.
NeurIPS 2024.
Stereo4D: Learning How Things Move in 3D from Internet Stereo Videos. CVPR 2025.

自动驾驶之心
全栈知识矩阵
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

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
30

<!-- course-full-migration:autodrive:3DGS理论与算法实战教程-27577501 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20251201-3DGS理论与算法实战教程（视频+答疑） · CH1 3DGS 的技术背景

3DGS的背景知识

• 如何表示3D 空间 • 认识渲染管线
扫码学习课程

三维空间的表示
显式表达 隐式表达
几何场 Mesh
Point Cloud
Voxel
SDF
辐射场 3DGS NeRF

显式表达-Mesh
1. 用于车机的SR显示
2. 用于SiL/HiL仿真

显式表达-Mesh
• 定义:
• 顶点 (Vertices):
• 面片 (Faces):
• UV / 法线 / 纹理坐标:用于着色

显式表达-Mesh
• 定义:
• 顶点 (Vertices):
• 面片 (Faces):
• UV / 法线 / 纹理坐标:用于着色
tesla AI day 2022

显式表达-Mesh
• 定义:
• 顶点 (Vertices):
• 面片 (Faces):
• UV / 法线 / 纹理坐标:用于着色
tesla AI day 2022

显式表达-Mesh
• Mesh 表达存在的问题:不同人做出来效果差异极大
学了三年动画,毕业作品被老师轰出了教室!
虚幻引擎5.6杀疯了!角色也能Nanite了!MetaHuman史诗级进化,制作效率原地起飞!

显式表达-Point Cloud
1. 用于4D 自动标注
2. 用于图商建图
1. 无法表示无穷远的天空
2. 激光雷达成本高
1. 多雷达+补盲+多趟+同步成本高

显式表达-Point Cloud
• 定义:
• 顶点 (Vertices):

显式表达-Point Cloud
- 存在视角盲区,遮挡
- 难以编辑
- 稠密点云体积大
- 稀疏点云信息少

显式表达-Voxel
Tesla 的occupancy network(占据网格)
使用voxel 来感知通用的障碍物
1. 固定输出尺寸
2. 使用occupancy的属性

显式表达-Voxel
体素的索引
体素的体积
体素的属性(占据,颜色,透明度,语义,材质 ...)
体素的场景
扫码学习课程

隐式表达: Field
• 动机:使用显示表达需要构建复杂的数据结构以及存储庞大的数据,我们往
往只能看到物体的表面,能否使用一个函数来表达视觉范围内看到的物体

隐式表达 - SDF
• d+ 是距离场 (unsigned distance field)
• x 是空间中的一个点
• Γ表示物体的表面

隐式表达 - SDF

隐式表达 - NeRF
tesla AI day 2022

隐式表达 - NeRF

显示表达 - 3DGS

显示表达 - 3DGS
2024 蔚来创新科技日发布会理想i8发布会

3DGS: 可学习的显示表征
思考:神经网络能够拟合任意函数,那么高斯函数能否
拟合任意函数呢?
假设目标函数
使用高斯基函数
进行线性组合

渲染管线
扫码学习课程

渲染管线

渲染管线
1. 模型坐标系转到世界坐标系
2. 世界坐标系转到相机坐标系
3. 剔除视锥以外看不到的顶点
和面
4. 剔除被遮挡的顶点和面
5. 裁切相机近平面和远平面

光线追踪
每条光线需要判断和物体表面的交点
每条光线都需要在场景内无限次反弹
扫码学习课程

光线追踪: 计算SDF

光线追踪: 光线步进

COLMAP
• COLMAP是一个通用的多视图三维重建工具集
• 用于3DGS的前处理,COLMAP 通过多视觉几何和特征点以及全
局优化提取相机位姿(SfM - Structure from Motion)
扫码学习课程

COLMAP
• 准备Image Dir

COLMAP

COLMAP
• 得到输出
存储相机的模型以及参
数
• pinhole模型
• fx fy cx cy
• Simple pinhole
• f cx cy
• OpenCV
• fx fy cx cy k1
k2 p1 p2
存储图片的位置以及姿
态
四元数
位置
num_points 2D (u, v,
point_id)
储存点云
Point_id
x , y, z
r, g, b
Error
Track[]
扫码学习课程

SuperSplat
• supersplat 是一个基于web的3DGS 编辑器,它无需安装,开箱
即用
•  但是要注意坐标系

<!-- course-full-migration:autodrive:3DGS理论与算法实战教程-afc76247 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20251201-3DGS理论与算法实战教程（视频+答疑） · CH2-1 3DGS

回顾
1
https://www.youtube.com/watch?v=KFOy354zf9E
2019 - 2023- 2019 2023 -

目标任务-新视角合成 (novel-view synthesis)
新视角合成任务 (Novel View Synthesis)
指的是给定源图像 (Source Image) 及源姿
态 (Source Pose),以及目标姿态 (Target
Pose),渲染生成目标姿态对应的的图片
(Target Image)。
简单来说:
输入:不同角度拍摄的一组真实照片
输出:从未拍过的新视角图像
[1] https://zhuanlan.zhihu.com/p/486710656 2

场景重建的物理基础:为什么只用照片能“重建世界”?
3
相机捕捉的是什么?
现实世界里:
每一点都向周围发射光线
相机只能捕捉一小部分光
最终记录成二维图像(像素)
因此:
二维图像是三维世界光线的部分采样。
什么是光场(Light Field)
Light Field 的思想:
“如果我在空间中的每个位置,都记录下从每个方向
来的光线,那么我就能从任意角度渲染这幅场景。”
数学上:
Light Field = 4D 函数 L(u, v, s, t)
优点()
 可以直接重建任意视角,无需几何
 非常真实
缺点(✗)
✗ 需要非常密集的摄像机阵列
✗ 数据量巨大(无法大规模应用)
✗ 要拍很多照片 → 不实用
因此,光场方法几乎只适用于研究原型。
[1] Marc Levoy and Pat Hanrahan. 1996. Light field rendering. In Proceedings of the 23rd annual conference on Computer graphics and interactive techniques
(SIGGRAPH '96). Association for Computing Machinery, New York, NY, USA, 31–42. https://doi.org/10.1145/237170.237199

推断几何的时代:SfM(稀疏) → MVS(稠密)
4
SfM(Structure-from-Motion)
首先恢复相机与稀疏点云
SfM 的核心目标:
1.恢复相机参数(位姿:位置 + 方向)
2.恢复稀疏点云(通过特征点三角化)
其流程:
• 检测特征点(SIFT 等)
• 多图匹配同一个点
• 通过相机运动求解几何
• 得到稀疏点云 & 精确相机姿态
• 通过 Bundle Adjustment 全局优化
 只需普通照片  相机姿态恢复非常可靠
 是后续所有方法的基础(包含 NeRF、3DGS)
✗ 输出的只是稀疏点云(细节非常少)
✗ 不适合直接渲染
MVS(Multi-View Stereo)从稀疏到稠密
MVS 在 SfM 基础上进一步:
• 为每个像素估计深度
• 融合多视角信息
• 得到稠密点云或网格(mesh)
 得到完整 3D 几何
 用于图像重投影(view synthesis)非常有效
✗ 遮挡区、有反射区域容易失败
✗ 复杂区域容易 mis-reconstruction
✗ 重建不到的地方无法生成新视角
[1] Noah Snavely, Steven M. Seitz, and Richard Szeliski. 2006. Photo
tourism: exploring photo collections in 3D. ACM Trans. Graph. 25, 3
(July 2006), 835–846. https://doi.org/10.1145/1141911.1141964
[2] M. Goesele, N. Snavely, B. Curless, H. Hoppe and S. M. Seitz,
"Multi-View Stereo for Community Photo Collections," 2007 IEEE 11th
International Conference on Computer Vision, Rio de Janeiro, Brazil,
2007, pp. 1-8, doi: 10.1109/ICCV.2007.4408933.
[3] https://zhuanlan.zhihu.com/p/34160526

NeRF:用神经网络表示 3D 世界的突破性方法
5
1. NeRF (Neural Radiance Field) 解决了什么问题?
传统方法依赖几何(深度/点云/网格),几何一错就
全错。NeRF 用神经网络“直接建模光与密度”,不
再依赖几何重建,从根本避免 Missing / Over-
reconstruction
2. NeRF 的核心思想
NeRF 通过训练神经网络学习一个函数:
输入:空间中的一个点 + 一个观察方向
输出:该点的颜色 + 密度
F(x, d) → (density σ, color c)
也就是说:
不存网格, 不存点云, 不存 MVS 深度
全部用神经网络自动学习
3. NeRF 如何生成新视角图像?
对每个像素:
1)从新相机发射一条光线(ray)
2)在光线上采样几十/几百个点
3)每个点经过网络 → 得到密度和颜色
4)沿光线整合(积分)得到最终像素
效果:
✔ 非常真实
✔ 没有几何裂缝
✔ 可渲染透明、反射等复杂材质
4. NeRF 的优点与局限
 优点
画面真实、连续、光滑
不依赖显式几何
能处理复杂材质
✗ 局限
训练慢(数小时~数天)
渲染更慢(实时不可能)
场景越大越难优化
[1] Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi,
and Ren Ng. 2020. NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. In
ECCV.

3DGS
https://arxiv.org/abs/2308.04079

3DGS
https://arxiv.org/abs/2308.04079

总结:3D Gaussian Splatting(3DGS)
8
1.什么是 3DGS?
3D Gaussian Splatting(3DGS)是
一种利用 大量可学习的 3D 高斯分
布(椭球云团)来表示 3D 场景,并
通过 高速、可微分的渲染器 生成任
意新视角图像的方法。它的目标是:
在达到 NeRF 等级的图a像质量的同
时,实现真正的实时渲染(1080p
30–100+ FPS)
3. 3DGS 为什么重要?
• 质量接近甚至超过 SOTA NeRF
• 训练速度远快于 NeRF
• 实时渲染速度
3DGS 被认为是 Radiance Field 技术的重
要突破。
2. 3DGS 的核心创新点
(1)新的 3D 表示方式:3D 高斯基元 (3D Gaussian Primitive)
每个 3D 高斯包含可学习参数:
• 位置:高斯的中心点
• 各向异性协方差:决定其形状、大小、朝向
• 颜色:用球谐函数(SH)表示方向相关颜色
• 不透明度(alpha):控制其贡献
这种表示让场景被分解为许多柔和、可变形的“椭球云团”,能够
贴合几何细节(如树枝、电线、墙角)。
(2)自适应加密(Densification)
在训练过程中,系统根据梯度情况自动调整高斯数量与分布:
• Clone:当某区域细节不足,复制高斯
• Split:当某高斯太大、覆盖太多细节时,将其拆分
• Prune:删除几乎透明或过大、不贡献渲染的高斯
这一机制让场景密度自动增加,几何精度逐步提高。
(3)可微分且高速的高斯渲染器
3DGS 设计了一个专门用于训练与实时渲染的光栅化器:
• 完全可微分:能反向传播更新高斯参数
• 考虑可见性:正确处理遮挡关系
• 极快:基于 tile 的 GPU 加速、一次排序、快速 alpha 混合
最终实现:
首次让高质量 Radiance Field 能够实时渲染。

3DGS 的整体流程 Pipeline:从照片到可实时渲染的 3D 表示
9
初始化
投影
自适应密度控制
可微分瓦片化高斯光栅化器
前向操作流程:从 SfM 点到最终渲染图像
梯度回传路径:从渲染图像反向更新高斯参数

3DGS 的整体流程 Pipeline:从照片到可实时渲染的 3D 表示
10

3DGS 的整体流程 Pipeline:从照片到可实时渲染的 3D 表示
11
# gaussian-splatting/scene/gaussian_model.py
class GaussianModel:
def __init__(self, sh_degree, optimizer_type="default"):
self.active_sh_degree = 0
self.optimizer_type = optimizer_type
self.max_sh_degree = sh_degree
self._xyz = torch.empty(0)
self._features_dc = torch.empty(0)
self._features_rest = torch.empty(0)
self._scaling = torch.empty(0)
self._rotation = torch.empty(0)
self._opacity = torch.empty(0)
self.max_radii2D = torch.empty(0)
self.xyz_gradient_accum = torch.empty(0)
self.denom = torch.empty(0)
self.optimizer = None
self.percent_dense = 0
self.spatial_lr_scale = 0
self.setup_functions()

3DGS 的整体流程 Pipeline:从照片到可实时渲染的 3D 表示
12
# gaussian-splatting/scene/gaussian_model.py
class GaussianModel:
def __init__(self, sh_degree, optimizer_type="default"):
self.active_sh_degree = 0
self.optimizer_type = optimizer_type
self.max_sh_degree = sh_degree
self._xyz = torch.empty(0)
self._features_dc = torch.empty(0)
self._features_rest = torch.empty(0)
self._scaling = torch.empty(0)
self._rotation = torch.empty(0)
self._opacity = torch.empty(0)
self.max_radii2D = torch.empty(0)
self.xyz_gradient_accum = torch.empty(0)
self.denom = torch.empty(0)
self.optimizer = None
self.percent_dense = 0
self.spatial_lr_scale = 0
self.setup_functions()

3DGS 的整体流程 Pipeline:从照片到可实时渲染的 3D 表示
13
# gaussian-splatting/scene/gaussian_model.py
class GaussianModel:
def __init__(self, sh_degree, optimizer_type="default"):
self.active_sh_degree = 0
self.optimizer_type = optimizer_type
self.max_sh_degree = sh_degree
self._xyz = torch.empty(0)
self._features_dc = torch.empty(0)
self._features_rest = torch.empty(0)
self._scaling = torch.empty(0)
self._rotation = torch.empty(0)
self._opacity = torch.empty(0)
self.max_radii2D = torch.empty(0)
self.xyz_gradient_accum = torch.empty(0)
self.denom = torch.empty(0)
self.optimizer = None
self.percent_dense = 0
self.spatial_lr_scale = 0
self.setup_functions()

球谐函数 SH
球谐函数是什么?
球谐系数是在球面坐标上,用一组正交
的球面基函数(球谐函数)展开方向相
关函数时得到的权重,用于表示随方向
变化的光照或颜色信息。
14

15
补充说明:球谐函数
https://zhuanlan.zhihu.com/p/430163791
什么是球谐函数?(Spherical Harmonics, SH)
球谐函数是一组定义在球面上的正交基函数,用于表
示方向相关的函数。
可以类比为:
傅里叶级数 → 表示随角度变化的 1D 周期函数
球谐函数 → 表示随方向变化的 3D 球面函数
球谐函数就是“在球面上分布的波纹图案”,不同 �,�对应不同方
向频率的纹理(即右图上的n,k)。

3DGS 的整体流程 Pipeline:从照片到可实时渲染的 3D 表示
16

3D Gaussian 场景表示
3D 高斯是什么?
在 3DGS 中,每个高斯是一个 椭球形的
小云团(splat),用于表示场景中的一
个微小体积元素。
它不是概率模型,而是一种可微分几何
基元,通过学习优化它的:
位置(x, y, z)
形状(由 协方差 Σ  决定)
旋转(quaternion)
尺度(scale)
透明度 α
方向相关颜色(球谐系数 SH)
class GaussianModel:
def setup_functions(self):
# 在类的内部定义一个函数,用来根据「缩放 + 旋转」构造协方差矩阵
def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
# 调用一个工具函数 build_scaling_rotation
# 输入:缩放(scaling_modifier * scaling)和旋转(rotation)
# 输出:一个 3x3 的线性变换矩阵 L,可以理解为把单位球拉伸成椭球的变换
L = build_scaling_rotation(scaling_modifier * scaling, rotation)
# 协方差 Σ = L · L^T,这样可以保证 Σ 一定是对称正定矩阵(符合高斯的要求)
actual_covariance = L @ L.transpose(1, 2)
# strip_symmetric 会把对称矩阵的冗余信息去掉(比如只保留上三角部分),
# 方便存储和后续计算
symm = strip_symmetric(actual_covariance)
# 返回处理好的对称协方差表示
return symm
# 对缩放参数的激活函数:用 exp 把任意实数映射成正数,
# 确保高斯的「尺度」永远为正(不能有负的尺寸)
self.scaling_activation = torch.exp
# 缩放的反激活函数:log 是 exp 的反函数,
# 在需要从「物理尺寸」反推回可训练参数时使用
self.scaling_inverse_activation = torch.log
# 协方差的激活函数:给定当前的缩放和旋转,构造对应的协方差矩阵
self.covariance_activation = build_covariance_from_scaling_rotation
# 不透明度(opacity)的激活函数:用 sigmoid 把实数映射到 (0, 1),
# 刚好符合“透明度”的物理意义
self.opacity_activation = torch.sigmoid
# 不透明度的反激活函数:inverse_sigmoid 把 (0, 1) 区间拉回到实数,
# 方便把初始化的透明度转换成可训练的原始参数
self.inverse_opacity_activation = inverse_sigmoid
# 旋转的激活函数:对四元数做归一化(normalize),
# 确保它代表一个正确的单位四元数(即一个合法的旋转)
self.rotation_activation = torch.nn.functional.normalize
# scene/gaussian_model.py
17

18
调 COLMAP 可执行程序,
读 COLMAP 输出的相机位姿 + 稀疏点云
3DGS 的整体流程 Pipeline:代码精讲

def training_setup(self, training_args):
# 记录当前训练中“致密化”的比例(后面做 densification / clone / split 时会用到)
# 例如:只对前 percent_dense 的高斯点做一些操作
self.percent_dense = training_args.percent_dense
# xyz_gradient_accum 用来“累计每个高斯坐标的梯度大小”
# 形状是 [高斯个数, 1],初始全 0,放在 GPU 上(device="cuda")
# 后面在训练过程中,会不断往里面加梯度的绝对值/平方,用来判断哪些点需要 clone / split
self.xyz_gradient_accum = torch.zeros(
(self.get_xyz.shape[0], 1),  # 行数 = 高斯数量(get_xyz 返回所有高斯的坐标)
device="cuda"                # 存在 GPU 上
)
# denom 是“分母”,一般和 xyz_gradient_accum 一起用
# 比如:平均梯度 = 累积梯度 / 累积次数,这里 denom 多半记录“每个高斯被更新了多少次”
self.denom = torch.zeros(
(self.get_xyz.shape[0], 1),
device="cuda"
)
# 下面开始构建一个列表 l,用来传给 torch.optim.Adam 之类的优化器
# 每个元素都是一个“参数组”(param group),可以给不同参数设置不同的学习率
l = [
{
# 第一组:高斯的 3D 位置参数 _xyz
"params": [self._xyz],
# 位置的学习率:position_lr_init * spatial_lr_scale
# spatial_lr_scale 一般和场景大小相关,避免大场景/小场景学习率不合适
"lr": training_args.position_lr_init * self.spatial_lr_scale,
"name": "xyz"  # 仅用于标识,方便调试/打印
},
{
# 第二组:_features_dc,表示颜色的“DC 分量”(球谐函数的 0 阶系数,相当于基础颜色)
"params": [self._features_dc],
# 颜色特征的学习率:feature_lr
"lr": training_args.feature_lr,
"name": "f_dc"
},
{
# 第三组:_features_rest,表示颜色的“高阶分量”(球谐函数的其他阶数)
"params": [self._features_rest],
# 高阶分量的学习率更小:feature_lr / 20
# 因为高阶 SH 更敏感,学习率太大会震荡,所以缩小 20 倍更稳定
"lr": training_args.feature_lr / 20.0,
"name": "f_rest"
},
{
# 第四组:_opacity,不透明度参数(每个高斯的 α)
"params": [self._opacity],
# 不透明度的学习率:opacity_lr
# 控制每个高斯对最终图像贡献的强度
"lr": training_args.opacity_lr,
"name": "opacity"
},
{
# 第五组:_scaling,高斯的尺度(大小),其实是协方差矩阵的缩放部分
"params": [self._scaling],
# 尺度的学习率:scaling_lr
# 决定高斯是小而精细,还是大而模糊
"lr": training_args.scaling_lr,
"name": "scaling"
},
{
# 第六组:_rotation,高斯的旋转(用四元数表示)
"params": [self._rotation],
# 旋转的学习率:rotation_lr
# 决定椭球体在 3D 空间中的朝向,太大会不稳定,所以单独设学习率
"lr": training_args.rotation_lr,
"name": "rotation"
}
]
# scene/gaussian_model.py
19

20
调 COLMAP 可执行程序,
读 COLMAP 输出的相机位姿 + 稀疏点云
3DGS 的整体流程 Pipeline:代码精讲

21
把这些点初始化成 3D 高斯,作为后面优化的起点
3DGS 的整体流程 Pipeline:代码精讲
# scene/gaussian_model.py

22
3DGS 的整体流程 Pipeline:代码精讲
投影到摄像机视角(3D → 2D)
当我们决定从一个摄像机视角渲染图像时:
1.把每个 3D 高斯的中心点转换到摄像机坐标系
→ 就像把它移到“摄像机眼中看到的位置”
2.计算高斯在图像平面的椭圆形状
→ 3D 中的椭球被投影成 2D 图像上的椭圆
3.过滤掉不可见的高斯
→ 位于视野外、太近或太远的高斯不渲染
这一步的目标:
把每个高斯从 3D 空间变成“屏幕上一块模糊的椭圆

23
3DGS 的整体流程 Pipeline:代码精讲

24
3DGS 的整体流程 Pipeline:代码精讲
投影到摄像机视角(3D → 2D)
当我们决定从一个摄像机视角渲染图像时:
1.把每个 3D 高斯的中心点转换到摄像机坐标系
→ 就像把它移到“摄像机眼中看到的位置”
2.计算高斯在图像平面的椭圆形状
→ 3D 中的椭球被投影成 2D 图像上的椭圆
3.过滤掉不可见的高斯
→ 位于视野外、太近或太远的高斯不渲染
这一步的目标:
把每个高斯从 3D 空间变成“屏幕上一块模糊的椭圆
分配到光栅器(Rasterizer)
这一部分由 GPU 完成:
1.屏幕切成很多 Tile(16×16 像素的小区域)
→ 用来减少计算量
2.每个高斯被分配到它覆盖的 Tile
→ 哪些 Tile 的区域被它的椭圆遮到,就进入哪些 Tile
3.在所有 Tile 内对高斯排序(前近后远)
→ 确保渲染时透明度叠加正确
这一步的目标:
按分区、高效组织好所有要画的高斯,让 GPU 能快速画出来

25
补充说明:EWA Volume Splatting
投影到摄像机视角(3D → 2D)的数学原理
[1] M. Zwicker, H. Pfister, J. van Baar and M. Gross, "EWA volume splatting," Proceedings Visualization, 2001. VIS '01., San
Diego, CA, USA, 2001, pp. 29-538, doi: 10.1109/VISUAL.2001.964490.
[2] https://zhuanlan.zhihu.com/p/680669616
1. 3D 高斯核定义
• 一个 3D 高斯由中心 p 和 协方差矩阵 V 控制形状。
• 这是 3DGS 中每个高斯实体的数学基础。
• V 可是椭球形,因此高斯可以表达不同方向的拉伸。
2. 关键性质:高斯对仿射变换封闭
仿射变换(旋转+缩放)作用在 Gaussian 上,仍然是 Gaussian
将一个高斯通过相机矩阵、投影矩阵变换(仿射矩阵 M)后,
它还是一个高斯,只是变成新的均值与协方差。
3. 3D Gaussian 沿某一维积分后变成 2D Gaussian
• 3D Gaussian 的“厚度”方向被积分掉,剩下的就是投影到屏幕
后得到的椭圆形 footprint (2D Gaussian)。
• 这一步是 3DGS 能够不用采样、直接快速渲染的数学核心。
Note:EWA本身是一个抗锯齿方法,在这篇论文里并没有
用到后续内容,到这一步就是3DGS获得2D投影的数学原
理

26
补充说明的补充说明:3D Gaussian 沿某一维积分后变成 2D Gaussian 简易数学原
理
https://www.bilibili.com/video/BV1wu411W7uU/?spm_id_from=333.337.search-
card.all.click&vd_source=9d89c7e6259b630fe04ed19f83cb155e
如果你对这个结论的原理感兴趣,
可以看看这个视频。

27
补充说明的补充说明:3D Gaussian 沿某一维积分后变成 2D Gaussian 简易数学原
理

28
补充说明的补充说明:3D Gaussian 沿某一维积分后变成 2D Gaussian 简易数学原
理
所以我们看到:
即使一开始 3D 高斯里有各种交叉项 푥 , 푦 , 푥푦,对  积分之后,剩下的关于
푥 푦 的部分仍然是一个二次型指数函数—也就是 2D 高斯。
这就是“从数学上”证明了:
G x y z  dz = 常数 × exp (关于 x, y 的二次函数)

29
3DGS 的整体流程 Pipeline:代码精讲
光栅化(真正画出像素)
在每个 Tile 内:
1.遍历排序后的高斯
→ 从离摄像机近的开始累积颜色
2.每个高斯在像素上的椭圆范围内做 α-blending
1. 近处的高斯贡献大
2. 远处的高斯贡献小
3. 遮挡关系自动体现
3.当一个像素累计到“完全不透明”时提前停止
→ 节省大量时间
最终得到的,就是其视角下的 新视角渲染图像(novel view)
gaussian_renderer/__init__.py

30
3DGS 的整体流程 Pipeline:代码精讲
https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/main/cuda_rasterizer/forward.cu

31
3DGS 的整体流程 Pipeline:代码精讲
计算损失 + 反向传播(Backpropagation)
1.训练目标:
让一组 3D 高斯,在某个相机视角下渲染出的图像 尽可能接近真实照片。
所以需要计算两者之间的误差(loss),作为优化依据。
2.论文使用的损失函数
1) L1 Loss(像素差异)
衡量渲染图像与真实图像逐像素的差。
优点:简单、稳定
作用:保证整体颜色亮度接近
3.渲染得到颜色 → 计算损失
流程:
1)可微光栅器把所有高斯 “喷溅” 到图像平面
2)得到渲染图像 RenderedImage
3)与真实照片 GroundTruth 作比较
4)得到 Loss 数值
4.反向传播 Backpropagation
损失如何影响每一个高斯?
渲染器是 完全可微分的,意味着:
Loss 的梯度可以沿着渲染计算路径,
回传到每一个高斯的参数。
2) D-SSIM(结构相似度)
衡量图像结构、边缘、纹理的相似度。
作用:让细节更清晰
可以弥补 L1 在结构方面的不足
最终损失:

32
3DGS 的整体流程 Pipeline:代码精讲
scene /gaussian_model.py

33
补充说明:Adaptive Density Control 的代码实现

34
补充说明:Adaptive Density Control 的代码实现

35
补充说明:Adaptive Density Control 的代码实现

36
补充说明:Adaptive Density Control 的代码实现

37
优化

38
数据集介绍
3D Gaussian Splatting(Kerbl et al., SIGGRAPH 2023)使用了
多种“真实拍摄 + 多视角”的数据集来评估重建质量与新视角合
成能力,主要包括:
1. Mip-NeRF 360 Dataset(室外、宽范围场景)
来源: Barron et al. 2022(Mip-NeRF 360)
特点:
• 大尺度户外与室内场景
• 相机围绕对象一周、多角度拍摄
• 包含大量复杂几何(灌木、树叶、电线、地面纹理)
• 高分辨率照片,视角跨度大
• 大量遮挡、反光、纹理重复 → 对算法是挑战
3DGS 在这个 dataset 上展示了与 NeRF 类方法相当甚至更好的
视觉质量,同时提供 1080p 实时渲染
2. Tanks & Temples(现实扫描、复杂几何)
来源: Knapitsch et al. 2017
特点:
• 真实场景,通过结构光 / 深度相机采集
• 大量高频几何:雕塑、建筑、复杂物体
• 变化光照、噪声
• 真正“难处理”的 real-world structure-from-motion 数据
这是一套传统 MVS / SfM 评测数据集,
3DGS 在这些场景中展示了密度控制带来的 良好细节恢复能力
3. Deep Blending Dataset(室内场景)
来源: Hedman et al. 2018
特点:
• 多视角拍摄的 indoor scene
• 强遮挡、物体密集
• 光照各异
• 非常适合测试 novel view synthesis
NeRF 系方法在这个 dataset 上很容易出现模糊、穿帮,
而 3DGS 具有快速收敛 + 细节保存优势
Mip-NeRF 360 Dataset
Tanks & Temples
Deep Blending Dataset

39
模型评估:同类模型对比(Ours: 3DGS)

## 推荐学习资源

- [3D Gaussian Splatting for Real-Time Radiance Field Rendering (arXiv:2308.04079)](https://arxiv.org/abs/2308.04079)
- [NeRF (arXiv:2003.08934)](https://arxiv.org/abs/2003.08934)
- [Dynamic 3D Gaussians](https://arxiv.org/abs/2309.16680)
- [LangSplat: 3D Language Gaussian Splatting](https://arxiv.org/abs/2401.02509)
- [Open3D 官方文档](https://www.open3d.org/)

## 关联技能点

→ `ner`、`depth-est`、`bev`、`slam`、`occupancy`、`3d-gen`

