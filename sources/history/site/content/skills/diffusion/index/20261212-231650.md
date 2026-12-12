+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "扩散模型"
skill_id = "diffusion"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "DDPM/DDIM/DiT、加噪去噪调度"
math = false
source = "sources/content/skills/diffusion.md"
+++

# 扩散模型

> **等级**：进阶 ｜ **子领域**：深度学习 ｜ **技能 ID**：`diffusion`

## 技能概述

DDPM/DDIM/DiT、加噪去噪调度

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 3.通过W&B训练一个扩散模型 Training a Diffusion Model with Weights and Biases (W&B) copy.ipynb | IPYNB |
| LLMs/llm-cookbook | 4.评估一个扩散模型 Evaluating a Diffusion Model.ipynb | IPYNB |
| PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok | 1.2 扩散模型走向具身（一).pdf | PDF |
| PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok | 1.2 扩散模型走向具身（二).pdf | PDF |
| Learning/LLMs | 3.通过W&B训练一个扩散模型 Training a Diffusion Model with Weights and Biases (W&B) copy.ipynb | IPYNB |
| Learning/LLMs | 4.评估一个扩散模型 Evaluating a Diffusion Model.ipynb | IPYNB |
| Learning/LLMs-Interview | 3.通过W&B训练一个扩散模型 Training a Diffusion Model with Weights and Biases (W&B) copy.ipynb | IPYNB |
| Learning/LLMs-Interview | 4.评估一个扩散模型 Evaluating a Diffusion Model.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 2 状态扩散策略基石DIFFUSER概述
- 3 状态扩散策略 DIFFUSER 关键模块讲解
- 4 状态扩散策略 DIFFUSER性能效果
- 一个简单的强化学习和数据驱动控制的算法流程
- • 基于神经网络的reward model会在轨迹空间产生类似对抗的样本
- 1 动作扩散策略基石 DIFFUSION POLICY 概述
- 2 动作扩散策略 DIFFUSION POLICY 关键模块讲解
- 3 动作扩散策略 DIFFUSION POLICY性能效果
- Diffuser是对(s,a)的轨迹序列进行建模，而Diffusion Policy只建模action
- Why is Diffusion Policy?

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（ 视频+答疑）/011.第六讲课件.pdf`（sha `d84f678b49e5`）· 第5页

题目&摘要
自动驾驶之心
• 世界模型
• 尤其是自动驾驶领域的世界模型，由于其理解驾
驶环境的能力受到广泛关注。
• 在生成高质量驾驶视频和安全的驾驶policy方面
具有巨大的潜力。
• 之前研究局限
• 主要关注游戏环境或模拟器
• 缺乏对现实世界驾驶场景的表征
• DriveDreamer 是第一个根据现实驾驶场景建立的世界模型
• 在 nuScenes 上实现的 DriveDreamer，
• 能够生成精确、可控的视频
• 捕捉现实世界交通场景的结构约束
• 能够生成合理的驾驶策略
• 提出DriveDreamer
• 完全基于现实世界驾驶场景的世界模型
• 鉴于在复杂的驾驶场景中对世界进行建模需要巨
大的搜索空间，用扩散模型来构建复杂环境
• 引入了两阶段训练pipline
• 在初始阶段，DriveDreamer 深入了解结
构化交通约束，
• 而后续阶段则使其具备预测未来状态的
能力。
Motivation
方法
效果

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（ 视频+答疑）/011.第六讲课件.pdf`（sha `d84f678b49e5`）· 第9页

背景
自动驾驶之心
提出DriveDreamer
• 提出了 DriveDreamer，它开创了根据真实驾驶视频
和人类驾驶员行为构建综合世界模型的先河。
• 引入了自动驾驶扩散模型（AutoDM），该模型能
够创建复杂驾驶环境的全面表示
方法上分两个训练阶段:
• 在第一阶段，将结构信息作为条件来训练Auto-DM，
这显着提高了采样效率。因此，Auto-DM 在理解
现实世界驾驶场景方面表现出卓越的能力，特别
是在动态前景物体和静态背景方面。
• 在第二阶段，通过视频预测建立世界模型, 这使得
DriveDreamer能够根据不同的驾驶策略预测驾驶环
境的变化
此外，DriveDreamer 还扩展了其预测能力，可以根据
历史观察和 Auto-DM 特征来预测驾驶policy,
从而创建一个可执行的、可预测的世界模型

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（ 视频+答疑）/011.第六讲课件.pdf`（sha `d84f678b49e5`）· 第29页

总结
自动驾驶之心
• DriveDreamer 代表了世界模型领域的重大进步，特别是
在自动驾驶领域。通过关注现实世界的驾驶场景并利用
扩散模型的能力
• DriveDreamer 展示了其理解复杂环境、生成高质量驾驶
视频的能力。
• 虽然之前的研究主要集中在游戏或模拟环境上，但
DriveDreamer 扩展了世界模型的边界
• DriveDreamer 为自动驾驶的未来研究提供了新的思考方
向，强调了真实世界的表示对于更准确的建模和决策的
重要性。
思考:
1. 生成环视的效果与方法需要验证
• Frame-wise attention 如何保证几何一致性?
2. 生成的视频里面是否可以有标注信息
3. 长时间的生成

### 来源：`AutoDrive/08-3D场景重建/20250128-面向科研落地的3DGS全栈实战教程（视频+答疑）/第八章：升学和求职模块/第八章：升学和求职.pdf`（sha `f76c5acc9f87`）· 第4页

3DGS实际落地场景和未来趋势
自动驾驶之心
www.zdjszx.com
1.自动驾驶与仿真：比如第六章提到的Street Gaussians模型，通过分离动态车辆与静态背景的3DGS建模，实现高分辨
率实时渲染（133fps），支持车辆行为仿真和场景编辑，显著优于传统NeRF方案。3DGS在自动驾驶闭环仿真中用于重
建动静态混合场景，支持高精度环境感知与路径规划，成为行业落地的关键技术；
2.数字人与虚拟化身高效数字人重建：如苹果与ETH的HUGS技术，仅需单目视频和30分钟训练即可生成动态数字人，
远超NeRF的效率。类似技术GaussianAvatars、GauHuman等也在影视、元宇宙社交中广泛应用。Meta利用3DGS实现
实时光传输，优化头发、眼睛等细节，推动虚拟社交的真实感；
3.3D扫描与AR/VR：如PolyCam和KIRI Engine等应用支持手机端扫描生成3D模型，1分钟内完成场景重建并导出至
Blender等工具，加速虚拟现实和增强现实的内容创作；Meta的AR传送门技术均基于3DGS实现云端渲染与实时交互，
提升用户体验；
4.游戏与数字孪生：Unreal Engine、Unity等已支持3DGS插件，兼容传统图形管线，实现复杂场景的高效渲染。
Mapmost SDK通过3DGS支持5km²大范围地理场景加载，应用于城市规划和文化遗产保护；
5.生成式3D建模： 如DreamGaussian结合扩散模型，2分钟内生成带纹理的3D网格，速度提升10倍，推动设计、电商
等领域的快速原型开发。商汤的GaussianEditor支持对象移除、添加和语义控制，ETH的Gaussian Grouping实现场景分
割与后期编辑，提升工业设计效率。

### 来源：`AutoDrive/08-3D场景重建/20250128-面向科研落地的3DGS全栈实战教程（视频+答疑）/第八章：升学和求职模块/第八章：升学和求职.pdf`（sha `f76c5acc9f87`）· 第5页

3DGS实际落地场景和未来趋势
自动驾驶之心
www.zdjszx.com
1.动态场景与4DGS的深化：当前动态3DGS（4DGS）通过时间维度建模运动轨迹，但仍需优化长期序列的连续性。未
来可能结合物理引擎或时序预测模型，实现更复杂的动态交互场景，如交通流模拟或人体运动分析；
2.生成式AI与3DGS融合：通过扩散模型（如Wonderland）或大语言模型生成3DGS场景，降低创作门槛。例如，单图
生成广阔视角场景的技术将进一步普及，推动元宇宙内容生态的自动化；
3.跨平台与轻量化部署：3DGS的低计算需求（单卡训练、分钟级优化）使其在移动端、XR设备中更具优势。未来可能
出现更多轻量化框架，如PICO的3DGS渲染插件，支持头显端实时渲染；
4.标准化与行业应用扩展：随着工具链完善（如Blender插件，MCP协议），3DGS将渗透至建筑、医疗（如内窥镜重
建）、教育等领域。数字孪生结合多源数据融合组成成智慧城市核心；
5.与NeRF的互补与融合：3DGS（显式点云）与NeRF（隐式辐射场）并非替代关系，而是互补。例如，NeRF用于高质
量静态场景，3DGS用于动态实时渲染，两者结合可能催生混合表示方法，平衡质量与效率。

