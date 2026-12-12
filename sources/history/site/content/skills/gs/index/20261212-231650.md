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

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/08-3D场景重建/20251201-3DGS理论与算法实战教程（视频+答疑）/29.自动驾驶之心3DGS理论与算法实战教程（视频+答疑）/二、3DGS的原理和算法/CH2-1 3DGS.pdf`（sha `15d5ab7a8c9b`）· 第8页

总结：3D Gaussian Splatting（3DGS）
8
1.什么是 3DGS？
3D Gaussian Splatting（3DGS）是
一种利用 大量可学习的 3D 高斯分
布（椭球云团）来表示 3D 场景，并
通过 高速、可微分的渲染器 生成任
意新视角图像的方法。它的目标是：
在达到 NeRF 等级的图a像质量的同
时，实现真正的实时渲染（1080p
30–100+ FPS）
3. 3DGS 为什么重要？
• 质量接近甚至超过 SOTA NeRF
• 训练速度远快于 NeRF
• 实时渲染速度
3DGS 被认为是 Radiance Field 技术的重
要突破。
2. 3DGS 的核心创新点
（1）新的 3D 表示方式：3D 高斯基元 (3D Gaussian Primitive)
每个 3D 高斯包含可学习参数：
• 位置：高斯的中心点
• 各向异性协方差：决定其形状、大小、朝向
• 颜色：用球谐函数（SH）表示方向相关颜色
• 不透明度（alpha）：控制其贡献
这种表示让场景被分解为许多柔和、可变形的“椭球云团”，能够
贴合几何细节（如树枝、电线、墙角）。
（2）自适应加密（Densification）
在训练过程中，系统根据梯度情况自动调整高斯数量与分布：
• Clone：当某区域细节不足，复制高斯
• Split：当某高斯太大、覆盖太多细节时，将其拆分
• Prune：删除几乎透明或过大、不贡献渲染的高斯
这一机制让场景密度自动增加，几何精度逐步提高。
（3）可微分且高速的高斯渲染器
3DGS 设计了一个专门用于训练与实时渲染的光栅化器：
• 完全可微分：能反向传播更新高斯参数
• 考虑可见性：正确处理遮挡关系
• 极快：基于 tile 的 GPU 加速、一次排序、快速 alpha 混合
最终实现：
首次让高质量 Radiance Field 能够实时渲染。

### 来源：`AutoDrive/08-3D场景重建/20251201-3DGS理论与算法实战教程（视频+答疑）/29.自动驾驶之心3DGS理论与算法实战教程（视频+答疑）/预习资料/Fisheye-GS.pdf`（sha `288c62e603dc`）· 第12页

12 Z. Liao et al.
Fig. 5: Comparisonbetweenrenderedimagesinfisheyecamerasandpanoramacameras
from the scene "Office Night" trained from Scannet++ dataset.
6 Conclusion
This paper introduces a new approach, Fisheye-GS, addressing the adaptability
issues of 3D Gaussian Splatting (3DGS) across different camera models, partic-
ularly fisheye lenses. Fisheye-GS not only enables the reconstruction of 3DGS
scenes captured by fisheye lenses but also functions as a lightweight module
that can seamlessly integrate into high-performance 3DGS rendering algorithms.
Additionally, it can be adapted for use with other camera models. This paper
demonstrates that Fisheye-GS can effectively expand the application range of
3DGS technology to various camera perspectives, which is crucial for its broader
real-life applications. We anticipate that the outcomes of this study will provide
robust support and new perspectives for research and development in related
fields.
Acknowledgment
This work was supported by the National Key R&D Program of China (Grant
No. 2022ZD0160201).
References
1. Bai, J., Huang, L., Guo, J., Gong, W., Li, Y., Guo, Y.: 360-GS: Layout-guided
panoramic gaussian splatting for indoor roaming. arXiv preprint arXiv:2402.00763
(2024) 4
2. Barron, J.T., Mildenhall, B., Tancik, M., Hedman, P., Martin-Brualla, R., Srini-
vasan, P.P.: Mip-NeRF: A multiscale representation for anti-aliasing neural radi-
ance fields. In: Proceedings of the IEEE/CVF International Conference on Com-
puter V

### 来源：`AutoDrive/08-3D场景重建/20250128-面向科研落地的3DGS全栈实战教程（视频+答疑）/面向科研&落地的3DGS全栈实战教程（视频+答疑）.pdf`（sha `374234cac5b4`）· 第2页

所需的算⼒⾮常⼩，基本上单卡就能运⾏，训练往往只需要分钟级。在⼤家都在研究数⼗亿个参数组成的模型的⼈⼯
智能世界⾥，这种⽅法越来越受欢迎，令⼈⽿⽬⼀新。
⽬前为⽌，3D Gaussian Splatting已经衍⽣出很多⼦领域，原始3DGS关注静态场景的重建；引⼊时序位姿进化为
4DGS，重建动态场景；压缩三维表示到2DGS，重建表⾯场景；动静态结合可以重建⾃动驾驶场景。
重建效果如何？
静态场景重建：

### 来源：`AutoDrive/08-3D场景重建/20251201-3DGS理论与算法实战教程（视频+答疑）/29.自动驾驶之心3DGS理论与算法实战教程（视频+答疑）/预习资料/AnySplat.pdf`（sha `dbdaf8c0934f`）· 第13页

AnySplat: Feed-forward 3D Gaussian Splatting from Unconstrained Views • 13
3D-GS GTMip-Splatting Ours +3000Ours +1000Ours
PSNR: 15.67
 PSNR: 18.27
 PSNR: 19.54
 PSNR: 21.47
 PSNR: 21.65
Fig. 7. Improved Rendering with Post-Optimization. In our experiments using 200 input views, an optional post-optimization stage yields noticeably
higher rendering fidelity, particularly in dense-view scenarios.
GT Consistency
Diﬀ
GS
Depth
Model
Depth
AbsRel: 14.0
δ1: 77.1
AbsRel: 6.2
δ1: 95.9
GS
Depth
Model
Depth
Consistency
Diﬀ
（a) Step 0 （b) Step 10K
Fig. 8. Improvements of Multiview Consistency. From the initial iteration to 10k training steps, we observe a marked enhancement in multiview geometry
consistency, clearly visible in the depth renderings, across both the model’s outputs and the 3D Gaussian Splatting renderings. This confirms the effectiveness
of our geometry consistency enhancement design.
16 Views
FLARE NoPoSplat AnySplat
2 Views GT Novel View GT Novel View
…
…
32 Views GT Novel View 64 Views GT Novel View
FLARE NoPoSplat AnySplat
3DGS MipSplatting AnySplat
…
3DGS MipSplatting AnySplat
Input3D GaussiansRenderingInput3D GaussiansRendering
Fig. 9. Qualitative comparisons against baseline methods: for sparse-view inputs, we benchmark against the state-of-the-art FLARE [Zhang et al. 2025]
and NoPoSplat [Ye et al. 2024]; for dense-view inputs, we include 3DGS [Kerbl et al. 2023] and MipSplatting [Yu et al. 2024a] as representative comparisons.
The slight misalignment between the re

### 来源：`AutoDrive/08-3D场景重建/20251201-3DGS理论与算法实战教程（视频+答疑）/29.自动驾驶之心3DGS理论与算法实战教程（视频+答疑）/预习资料/AnySplat.pdf`（sha `dbdaf8c0934f`）· 第15页

AnySplat: Feed-forward 3D Gaussian Splatting from Unconstrained Views • 15
GT
Views
Predi-
ctions
(a) (b) (c) (d)
Fig. 10. Example failure cases. AnySplat exhibits visible artifacts under (a) variable illumination or transient occluders for the Brandenburg Gate (Photo-
tourism [Jin et al. 2021]); (b) specular highlights on the sedan (Ref-NeRF [Verbin et al. 2022]); (c) a dynamic bus scene (DAVIS [Perazzi et al. 2016]); and (d) the
bicycle’s thin structures (Mip-NeRF360 [Barron et al. 2022]).
3D-GS Mip-Splatting Ours GT
NoPoSplat FLARE Ours GT
Fig. 11. Example visualization results on the Mip-NeRF360 [Barron et al. 2022] dataset (bonsai, kitchen, room).
ACM Trans. Graph., Vol. 44, No. 6, Article . Publication date: December 2025.

