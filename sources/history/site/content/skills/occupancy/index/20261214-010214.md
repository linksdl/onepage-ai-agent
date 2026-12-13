+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Occupancy"
skill_id = "occupancy"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 13
description = "Occupancy 占用网络：类别无关障碍物表达、体素/Tpv/高斯表示演进、时序世界模型化，含表示对比、架构、代码与面试追问链。"
math = false
+++

# occupancy

> **等级**：进阶 ｜ **子领域**：感知 ｜ **技能 ID**：`occupancy`

## 技能概述

Occupancy Network（占用网络）把 3D 空间切成体素，预测每个体素是否被占用（以及语义类别），用"类别无关的障碍物表达"取代固定检测框。它不依赖预定义类别，能描述任意形状障碍物（异形、碎片、路面凸起），是自动驾驶感知从"检测框"走向"稠密理解"的关键一步。

主线：**体素化 → 占用预测 → 表示演进（TPV/稀疏/高斯）→ 时序融合 → 下游规控**。

```mermaid
flowchart TD
    A[多相机/雷达特征] --> B[BEV/体素特征]
    B --> C[占用预测头<br/>每个体素 occupied?]
    C --> D[表示演进]
    D --> D1[稠密体素]
    D --> D2[TPV 三平面]
    D --> D3[稀疏/自适应分辨率]
    D --> D4[高斯表示 + Mamba 骨干]
    D1 & D2 & D3 & D4 --> E[时序融合/世界模型化]
    E --> F[下游: 规划/占用流/可视化]
```

## 占用表达

- **体素表达**：把空间离散成 $H\times W\times D$ 网格，每个体素输出占用概率与语义。
- **类别无关**：核心优势——不枚举类别，输出"是否有障碍"，对长尾/未知物体鲁棒。
- **损失**：占用用 BCE，语义用 CE，配合类别不平衡处理（前景体素远少于背景）。

## 表示演进

| 表示 | 特点 | 权衡 |
|---|---|---|
| 稠密体素 | 直观、精度高 | 内存/计算随分辨率立方增长 |
| TPV 三平面 | 三个正交平面分解 3D | 压缩高效、保留 3D 结构 |
| 稀疏 / 自适应分辨率 | 只在有物体的地方细划分 | 省算力、近处精细远处粗 |
| 高斯表示 | 3D Gaussian 表达占用 | 连续、可微、渲染友好 |
| Mamba 骨干 | 线性复杂度序列建模 | 替代注意力、长序列高效 |

## 时序与世界模型化

占用序列天然带时序：把多帧占用对齐到自车坐标系，形成"占用流（Occupancy Flow）"，预测未来体素如何变化——这就是从感知走向时序世界模型。下游规控直接用占用网格做碰撞检查，比检测框更精细。

## 代码：占用预测头骨架

```python
import torch
import torch.nn as nn
class OccupancyHead(nn.Module):
    def __init__(self, feat_dim, num_classes, grid=(200, 200, 16)):
        super().__init__()
        self.grid = grid
        self.occ = nn.Conv3d(feat_dim, 1, kernel_size=1)      # 占用
        self.sem = nn.Conv3d(feat_dim, num_classes, kernel_size=1)  # 语义

    def forward(self, bev_volume):
        occ_logits = self.occ(bev_volume)      # (B,1,H,W,D)
        sem_logits = self.sem(bev_volume)      # (B,C,H,W,D)
        return occ_logits, sem_logits

# 损失：占用 BCE + 语义 CE，前景加权
loss = bce_with_logits(occ_logits, occ_gt, pos_weight=fg_weight) + ce(sem_logits, sem_gt)
```

## 面试追问链

- **Q：占用网络相对检测框的优势？** → 不依赖预定义类别、能表达任意形状障碍物（异形/碎片）、对长尾物体鲁棒、规划可直接用占据网格做碰撞。
- **Q：为什么占用网络计算量大？** → 3D 体素数量随分辨率立方增长；TPV/稀疏表示/自适应分辨率就是为了缓解这个问题。
- **Q：什么是 TPV 表示？** → 用三个正交平面（三视图）分解 3D 体素，把 3D 计算降到近似 2D，同时保留空间结构。
- **Q：占用流（Occupancy Flow）是什么？** → 预测占用体素随时间的运动，把静态占用扩展为动态时序表达，用于预测与规划。
- **Q：类别无关表达如何用于语义任务？** → 在占用头上再加语义分类分支，兼顾"是否有障碍"的鲁棒性与"是什么"的语义信息。

<!-- course-full-migration:autodrive:Occupancy从入门到精通全栈课程-90bbe52c -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230910-Occupancy从入门到精通全栈课程 · 第三章

OCCUPPANCY NETWORKS
第三章:占用网络应用
主  讲:思凯 (Mousketai)

公众号
B站
知识星球
视频号

课程大纲回顾
自动驾驶之心
课程采用T型结构,横向注重基础,纵向注重深度:
第1~3部分注重Occupancy Networks的理论基础和完整
实践,让学员快速打通由初识到训练到应用的全链路;
第4部分进阶,深入理解多传感器前融合在Occupancy的
应用;
第5部分进阶,深入理解Occupancy的细分领域及优化和
改进方向;
第6部分前沿探索,探讨Occupancy的交叉领域和发展方
向
课程全部资料来自公开内容的重构。
在第一章/第二章中,大家已经完整了解了Occupancy的
数据结构,评测指标,网络结构,训练过程以及可视
化效果。本节课程是第三章,衔接第一,第二章,主
要讲解占用网络的应用场景和后处理过程。

学员预习/复习指引
自动驾驶之心
为了方便一些希望预习/复习的朋友,这里提出一些方案:
1~3章,是打基础的部分:
• Occupancy Networks和Occupancy Flow的原始论文
• 《概率机器人》中的gridmap部分
• 3D视觉中的坐标系转换
上面3点是需要耗时比较多,大家不一定能在课程上100%理解的部分。
其他容易理解的部分就不在此赘述。
4~6章,是从优化到前沿的部分:
• Lidar,RGB相机,Radar,超声波的传感器基本信息
• 占用网络的细节,多看论文和读代码,思考其中的motivation和优
化方案,以及针对它提出的问题,这篇论文做到了什么程度,上限
在哪里。
• NeRF,WorldModel等背后领域知识比较庞大的概念。
上面3点也是耗时比较多,难于精通的点,如果有预习会更容易理解。
1~3章,Occupancy Networks从基础到落地
4~6章,
Occupancy
Networks
从优化到
前沿
课程的T型结构

主要内容
1 OCCUPANCY NETWORKS 应用场景
2 OCCUPANCY NETWORKS 后处理
3 代码实战

OCCUPANCY NETWORKS
应用场景
01

为什么要讲应用场景
自动驾驶之心
理论知识 在某个应用场景 落地 ?
从理论知识到某个应用场景的落地,中间往往有着巨大的gap。这些也是区别业内专业人士和
只了解了理论的其他行业人士的关键。
个人认为,其中的差别在于以下3点:
• 理论知识的完整性:了解多个领域并理清其中的关联,是非常重要的。通常,应用场景不
一定完全和理论知识最早提出的场景一致。具体到我们的occupancy networks,最早在数字
人的领域提出,tesla将其应用到了自动驾驶领域,这如果不是其员工扎实且多样的理论背
景是不可能做到的。另外,掌握相关领域的基础知识,也有利于我们快速follow新的工作。
• 对应用领域的了解:把握应用领域的关键问题。例如,Occupancy networks的应用,实际
上是自动驾驶领域发现道路场景的很多物体,即使不知道明确的语义,从安全角度也必须
要检出。这个语义和占用解耦的思路,促使tesla的人去探索解决方案。
• 对业务流程的把握:熟悉业务也是非常重要的,因为一种新的方法的引入,往往涉及到整
体流程的转变。旧的pipeline和新的pipeline有什么区别,怎么重新涉及数据采集/目标函数
以及网络结构,甚至工作流程和跨部门合作方式,都是需要对旧的业务流程有完善的理解
的。
因此,本章是在课程设计时候经过专业思考,为学员们补齐以上3部分的短板,体现课程价值。

移动机器人/自动驾驶
自动驾驶之心
移动机器人和自动驾驶领域的关系
移动机器人 自动驾驶
室内
园区
高速
低速

移动机器人/自动驾驶
自动驾驶之心
移动机器人和自动驾驶领域的关系
共同点:
• 自动驾驶车辆可以看作是一种大型的移动机器人,如果假设接触水平地面的话,都是4DoF位姿。自
动驾驶技术让车辆能够感知环境并进行自主导航,这需要移动机器人技术作为支持。
• 自动驾驶技术借鉴并应用了移动机器人在环境感知、路径规划、自主导航等方面的算法与技术。比
如激光雷达、视觉传感、规划路径算法等。
• 移动机器人研究为自动驾驶技术积累了大量的基础研究成果。自动驾驶车在一开始阶段很大程度上
依靠移动机器人的理论和技术支撑。最近的就是embodied intelligence(具身智能)
• 移动机器人为自动驾驶技术提供了一个研究和试验平台。在自动驾驶车上搭载各种算法和设备进行
测试需要大量资源,而移动机器人提供了一个更为经济和方便的试验平台。
• 两者在技术路线和应用领域有交叉。比如自动驾驶车技术可以应用于机器人快递车,移动机器人中的
自主导航技术也可应用于自动驾驶车辆。
区别:
• 自动驾驶车辆是一种特殊的移动机器人,4个轮子固定了自动驾驶车辆的动力学和运动学模型。
•  自动驾驶的速度一般远高于移动机器人。一些低速送货无人车,或者自动驾驶里面的泊车等低速场
景,其技术栈更接近传统意义上的移动机器人。
• 移动机器人还可能配置有机械臂,机械臂部分就不属于移动机器人的范畴了。

移动机器人/自动驾驶
自动驾驶之心
自动驾驶领域一些大厂商的occupancy networks应用
Tesla Occupancy Networks

移动机器人/自动驾驶
自动驾驶之心
自动驾驶领域一些大厂商的occupancy networks应用
华为GOD
从公开资料来看,华为的GOD网络和Tesla的方案原理上并无明显区别。其白名单障碍物
就是能识别boundingbox的物体,异形障碍物就是Occupancy的世界表征。
不同点在于华为用的是前融合方案,传感器是有激光雷达。

移动机器人/自动驾驶
自动驾驶之心
自动驾驶领域一些大厂商的occupancy networks应用
极越(百度-吉利)的纯视觉occupancy方案
上海城区高架9分钟无接管

移动机器人/自动驾驶
自动驾驶之心
自动驾驶领域的
occupancy networks相关
papers。
大致可以分为2个部分,
一个是使用BEV架构下的
Occupancy networks来回
归Occupancy的如
SurroudOcc,OccFormer等。
另一类是使用Occupancy
来进行语义场景补全的,
如MonoScene,VoxFormer
等。
其他场景还有最近出现的
单目Occ等。这个自动驾
驶之心另有一门课程,这
里不做赘述了。

移动机器人/自动驾驶
自动驾驶之心
Occupancy - Occupancy 表征用于其他任务
之前讲到Occupancy Networks接
Occupancy Head. 其实,这种Occupancy的
3D表征也可用于其他任务当中,比如目
标检测/场景补全/运动规划等。
OccNet (Scene as occupancy)
采用ViDAR(a)或3D占用空间(b)来表示物体,
已经得到了行业的认可[1,2],因为传统的
3D边界框无法详细描述日常驾驶场景中不
规则的车辆,例如(a)或(c)中的突出尾部。
如(d)中所示,将3D世界定义为占用空间更
有利于表示障碍物和避免碰撞。在本文中,
我们将占用空间视为如(e)所示的一种通用
的场景描述符,适用于检测之外的广泛驾
驶任务,如规划,并与以前的替代方案相比,
证明了其性能提升。

移动机器人/自动驾驶
自动驾驶之心
Scene as occupancy

移动机器人/自动驾驶
自动驾驶之心
Occupancy - Occupancy networks语义补全
的一篇比较出名的论文是旷视科技的
OccDepth。
本项工作借鉴了“人类使用双眼能比单
眼更好地感知3D世界中的深度信息”的
思想,提出了名为 OccDepth 的语义场景
补全方法。它分别显式和隐式地利用图
像中含有的深度信息,以帮助恢复良好
的 3D 几何结构。
在 SemanticKITTI 和 NYUv2 等数据集上的
大量实验表明,与当前基于纯视觉的 SSC
方法相比,提出的 OccDepth 方法均达到
了 SOTA,在 SemanticKITTI 上整体实现了
+4.82% mIoU 的提升,其中+2.49% mIoU
的提升来自隐式的深度优化,+2.33%
mIoU 提升来自于显式的深度蒸馏。 在
NYUv2 数据集上,与当前基于纯视觉的
SSC 方法相比, OccDepth 实现了+4.40%
mIoU 的提升。 甚至相比于所有 2.5D 、
3D 的方法, OccDepth 仍然实现了
+1.70% mIoU 的提升。

移动机器人/自动驾驶
自动驾驶之心
OccDepth整体架构图

移动机器人/自动驾驶
自动驾驶之心
Stereo SFA模块,隐式地将特征提升到3D空间

移动机器人/自动驾驶
自动驾驶之心
Occupancy aware depth module,使用蒸馏方法提升深度预测地能力.
加入深度信息即加入occ的先验概率,这是机器学习里面典型的inductive bias思想。
其中
是对双目图像输入之间可视重叠区域
的体素像素进行平均的掩码,重叠区
域的值为 0.5,其他为 1.0。
可以被理解成体素空间中的先验占用
概率。

数字人
自动驾驶之心
occupancy networks不仅在自动驾驶领域有所应用,在数字人/人形机器人领域也是非常重要的部分。因
为数字人/人形机器人也是占据了3D空间,需要对3D空间信息进行充分感知。
Tesla bot
数字人的3D占用估计(ARCH++论文中截图)

数字人
自动驾驶之心
Occupancy networks,其实是Occupancy这种表征的一种可微分实现。
相比自动驾驶领域,在数字人领域中,全面涉及了各种3D表征的3D可微分实现。
常见的3D显示表示有:点云pointclouds,体素voxels,三角面片mesh等,
常见的3D隐式表示有:occupancy fields, signed distance field(SDF),以及neural radiance field(NeRF)等。
函数 f(x)=y 是自变量 x 的集合到因变量 y 集合的映射,也就是每个x对应一个y。
场的定义是向量到向量或数的映射,空间中的场可以认为是 “空间中点”到“点的属性”的映射,也就
是每个点对应这个点的属性。
点不一定对应到向量,也可以对应到标量或者其他属性,只要是空间中点到属性的映射都是空间场。
( 一般用坐标 ( x , y , z ) (x,y,z)(x,y,z)表示空间中的点,所以点到属性的映射实际上是( x , y , z ) (x,y,z)(x,y,z)
对应属性s ,如场F : ( x , y , z ) → s F: (x,y,z)→sF:(x,y,z)→s,这里的s 可以是向量也可以是标量)
三种隐式表示都可以看做是一种映射关系,而且我们都可以用神经网络去拟合这种映射关系,达到用神
经网络去表示三维空间的目的。

数字人
自动驾驶之心

数字人
自动驾驶之心

数字人
自动驾驶之心

数字人
自动驾驶之心
occupancy networks 从19年
发布后,在19~21年之间就
有很多虚拟人上的论文。
其中NeRF,SIREN等都是跨
领域的重要论文。
而PiFU,PiFUHD,
Occupancy Flow,UniSURF等
也是数字人和三维重建领域
的重要论文。
下面会对这些重要论文做一
个初步的分享。大家可以根
据需要熟悉起来,因为其中
的部分内容会成为第五/第
六章中的基础知识。

数字人-Occupancy Networks
自动驾驶之心
之前讲Occupancy Networks的时候,注重
其occupancy可微分的设计。这里想提一
下其中的另外一个点:多分辨率输出。
思考:
怎么将BEV框架下训练出可以任意
尺度输出的Occupancy?
Marching Cubes算法:
• 将一个3D几何体划分为若干个小正方
体的组成(体素化)。
• 判断每一个体素的顶点是否在3D几何
体内。
• 通过体素顶点可以进行重建。

数字人-Occupancy Flow
自动驾驶之心

数字人-Occupancy Flow
自动驾驶之心

数字人-DeepSDF
自动驾驶之心

数字人-NeRF
自动驾驶之心

数字人-NeRF
自动驾驶之心

数字人-NeRF
自动驾驶之心

数字人 - SIREN激活函数
自动驾驶之心
Siren函数能够通过平滑的表面,极大提升隐式重建的效果。其想达到的效果是:

数字人 - SIREN激活函数
自动驾驶之心

Occupancy Networks应用领域-总结
自动驾驶之心
目前详细讲解了Occupancy Networks的应用领域:
• 不仅讲解Occupancy在自动驾驶/数字人的领域知识:
• 自动驾驶:占用预测,语义补全等任务
• 数字人:占用预测,占用flow预测
• 还拓展了可微分方法在除了Occupancy之外的3D表征上的应用:
• occupancy field
• deep signed distance field
• neural radiance field
• 这一章的知识扩展,是为了后面一些理论和实践铺路。不要求大家完全弄懂其中的细节,但是
关键的概念需要掌握。

OCCUPANCY NETWORKS
后处理
02

Occupancy Networks后处理 - 为什么要后处理
自动驾驶之心
• 需要和其他感知的输出进行融合:
• 如单目3D检测得到的bounding box
• 在线矢量化高精地图方案如maptr/vectormapnet等
输出的结果
• 语义场景补全的结果
• motion planning的结果
• 需要只保留部分业务用到的类别:
• 道路边界:如左上图中tesla的occupancy方案中的绿
色部分
• 左下图teslabot只保留人物相关的voxels
• 需要只保留部分实际场景需要的高度的voxels
• 需要得到freespace等

Occupancy Networks后处理 - 3D坐标转换关系
自动驾驶之心
自动驾驶中有3个坐标系:
• 自车坐标系:一般以后轴中心为原点。
我们常用的ego motion也是从这个坐
标系衍生而来
• odometry提供的坐标系
• 真实世界earth坐标系,也略等于map
的坐标系
另外还有传感器的坐标系:RGB相机,激光
雷达的坐标系,以及BEV方案中的BEV特征图
坐标系
左边展示了一种常见的BEV坐标系到自车坐标
系的转换关系
VCS坐标系

Occupancy Networks后处理 - GridMap
自动驾驶之心
《概率机器人》9.2节的内容

Occupancy Networks后处理 - GridMap
自动驾驶之心

Occupancy Networks后处理 - 3D Voxel -> 2D Grid
自动驾驶之心
这一步其实非常简单,就是投影即可。
假设3D的voxel volume的尺寸是(x, y, z), 投影到的平面BEV的尺寸就是(x, y)
根据实际需求,我们还可能有以下操作:
• cut range:
一般来说,自车的一定范围之内是我们需要单独关注的区域,这时候会在x, y限定范围。可以用到
我们前面提到的BEV特征和真实世界之间的转换关系来换算
• 投影到2D后的占用情况:
这个没有统一的策略,可以根据需要来定自己的策略。比如只要z方向上有占用就是占用,或者z
方向上超过多少高度是占用,或者z方向上出现某些特定的类别就是占用
• 投影到2D后的语义情况:
同理,这个也是没有统一的策略。但是考虑到2D Grid Map一般是用来看是否占用,引导建图和规
划控制的,所以一般保留的类别也就是可行驶区域,道路边界,异形障碍物等

Occupancy Networks后处理 - Distance Field
自动驾驶之心

Occupancy Networks后处理 - Distance Field
自动驾驶之心

Occupancy Networks后处理 - Distance Field
自动驾驶之心
那么,我们怎么定义一个distance field呢?
这里面可能有多种方式:
• 直接使用occupancy的结果,得到极坐标系下每个角度所对应的distance
• 在occupancy的volume上,接一个distance field的head,用来回归极坐标系下每个角度所对应的
distance
如果使用第二种方案,具体来说:
1. 数据表示:将360度距离场表示为一个包含距离值的二维图像,其中每个像素表示一个角度方向上的
距离值。
2. 网络结构:在在occupancy的volume上增加head即可
3. 损失函数:可以使用像L1、L2等regression loss,要求网络输出的距离值与ground truth之间的误差最小。
也可以添加一定的平滑损失来正则化距离场。
4. 训练:使用合适的360度距离场数据进行训练,可以使用方案一的方法人工合成或从其他传感器获取。
需要充分的训练数据覆盖所有角度范围。
5. 推理:输入网络一个角度方向的图像,网络可以预测这个角度下整个360度的距离场。
6. 应用:获得的360度距离场可以用于自主导航、避障,以及泊车等场景。

代码实战03

代码实战 - CPU矩阵计算库Eigen基础
自动驾驶之心
Eigen是一个c++的矩阵
计算库,由于只有hpp,
使用时候直接include即
可,方便快捷,因此使
用范围十分广泛。
eigen的主页:
http://eigen.tuxfamily.or
g/index.php?title=Main_
Page
快速上手:
https://eigen.tuxfamily.o
rg/dox/group__QuickRef
Page.html

代码实战 - CPU矩阵计算库Eigen基础
自动驾驶之心

代码实战 - CPU矩阵计算库Eigen基础
自动驾驶之心

代码实战 - CPU矩阵计算库Eigen基础
自动驾驶之心

代码实战 - CPU矩阵计算库Eigen基础
自动驾驶之心

代码实战 - CPU矩阵计算库Eigen基础
自动驾驶之心

代码实战 - CPU矩阵计算库Eigen基础
自动驾驶之心

代码实战 - CPU矩阵计算库Eigen基础
自动驾驶之心

代码实战 - CPU矩阵计算库Eigen基础
自动驾驶之心
更多内容:https://eigen.tuxfamily.org/dox/group__QuickRefPage.html

代码实战 - 自动驾驶和Occupancy Networks后处理算法
自动驾驶之心
https://github.com/ROBOTIS-GIT/humanoid_navigation/blob/master/gridmap_2d/include/gridmap_2d/GridMap2D.h

代码实战 - 自动驾驶和Occupancy Networks后处理算法
自动驾驶之心

代码实战 - 自动驾驶和Occupancy Networks后处理算法
自动驾驶之心

代码实战 - 自动驾驶和Occupancy Networks后处理算法
自动驾驶之心
其他比较好的gridmap的实现 :
• https://github.com/ANYbotics/grid_map,是一个ros的gridmap的封装
• https://github.com/mitkina/dogma 一个包含occupancy grid的python代码库

本章回顾
自动驾驶之心

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
60

<!-- course-full-migration:autodrive:Occupancy从入门到精通全栈课程-fe532e15 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230910-Occupancy从入门到精通全栈课程 · 第四章

OCCUPPANCY NETWORKS
第四章:多传感器和占用网络模型
主  讲:思凯 (Mousketai)

公众号
B站
知识星球
视频号

课程大纲回顾
自动驾驶之心
课程采用T型结构,横向注重基础,纵向注重深度:
第1~3部分注重Occupancy Networks的理论基础和完整
实践,让学员快速打通由初识到训练到应用的全链路;
第4部分进阶,深入理解多传感器前融合在Occupancy的
应用;
第5部分进阶,深入理解Occupancy的细分领域及优化和
改进方向;
第6部分前沿探索,探讨Occupancy的交叉领域和发展方
向
课程全部资料来自公开内容的重构。
在第一章/第二章/第三章中,大家已经完整了解了
Occupancy的数据结构,评测指标,网络结构,训练过
程以及可视化效果,及具体应用。本节课程是第四章,
主要讲解多传感器和占用网络模型。

学员预习/复习指引
自动驾驶之心
为了方便一些希望预习/复习的朋友,这里提出一些方案:
1~3章,是打基础的部分:
• Occupancy Networks和Occupancy Flow的原始论文
• 《概率机器人》中的gridmap部分
• 3D视觉中的坐标系转换
上面3点是需要耗时比较多,大家不一定能在课程上100%理解的部分。
其他容易理解的部分就不在此赘述。
4~6章,是从优化到前沿的部分:
• Lidar,RGB相机,Radar,超声波的传感器基本信息
• 占用网络的细节,多看论文和读代码,思考其中的motivation和优
化方案,以及针对它提出的问题,这篇论文做到了什么程度,上限
在哪里。
• NeRF,WorldModel等背后领域知识比较庞大的概念。
上面3点也是耗时比较多,难于精通的点,如果有预习会更容易理解。
1~3章,Occupancy Networks从基础到落地
4~6章,
Occupancy
Networks
从优化到
前沿
课程的T型结构

主要内容
1 传感器基础
2 基于OCCUPANCY的多传感器
前融合
3 代码实战

传感器基础01

自动驾驶中的4种常用传感器
自动驾驶之心
camera
lidar lidar点云图
rgb图像效果

自动驾驶中的4种常用传感器
自动驾驶之心
radar
sonar/USS sonar的BEV俯视图
radar点云图

Camera:RGB相机
自动驾驶之心
Camera是自动驾驶传感器当中最便宜,也是分辨率最高的传感器。
Camera传感器输入一般是RGB信息,当然也有前沿的厂商用的是传感器的原始输入来训练网络。
一般来说,Camera分为单目相机,双目相机和多视角相机。
其基础概念有内参,外参,对极(epipolar)等
掌握好这3种相机系统及基础几何意义是比较简单的,本次课上会详细介绍。
但其复杂的几何内容,以及如何在网络里更好地利用几何信息去学习,则非常吃理论基础和经验,需
要大家多看论文多实践。
• 多视角相机 Multi-View Stereo其实是BEV方案的核心输入。
• 双目相机 Stereo-Camera是一种和动物/人类的视觉系统非常接近的相机。在矫正良好的双目视觉系
统中,两个相机只有水平方向的视差,可以利用epipolar信息来恢复真实的深度,从而得到真实的
3D信息。目前这是一种替代camrea+lidar的自动驾驶方案,业内有DJI, PhiGent Robotics等厂商使用和
探索。
• 单目相机,一般用于自动驾驶的前视摄像头,可以看到比较远的距离。其缺点在于因为没有相机视
野之间的overlap,无法从epipolar信息来恢复真实深度,只能用数据驱动的方法来估计,存在泛化性
问题。
• 需要注意的是,自动驾驶种的MVS其实overlap也非常少,类似于单目相机系统。纯视觉的
BEV/Occupancy方案其实仍然是一种数据驱动的方案。
基于MVS的BEV/Occupancy1~3章已经详细讲过,这里分别就单目/双目如何用于bev/occupancy
进行进一步讲解。

Camera:RGB相机-OccupancyM3D
自动驾驶之心
OccupancyM3D是一种将Occupancy学习用于提升单目3D检测效果的方法。Occupancy输
出的内容在实际应用种辅助静态和动态的障碍物识别。这里即是一种辅助动态障碍物提
升效果的方案。我们重点学习单目视觉+occupancy在其中的用法。

Camera:RGB相机-OccupancyM3D
自动驾驶之心OccupancyM3D使用了Frustum和voxel这2种坐标系下面的feature来学习occupancy。

Camera:RGB相机-OccupancyM3D
自动驾驶之心
Frustum坐标系下面的occupancy和loss定义
Voxel坐标系下面的occupancy和loss定义

Camera:RGB相机-OccupancyM3D
自动驾驶之心
最终的loss定义是Frustum坐标系和voxel坐标系下面的loss的加权

Camera:RGB相机-OccupancyM3D
自动驾驶之心
从Ablation study可见,frustum space的occupancy学习,对最终单目3D目标检测有很明显
的提升。3D space 空间的occpancy学习也带来了提升。

Camera:stereo RGB相机-OccDepth
自动驾驶之心
OccDepth的可视化效果。
可以看到道路边界/树木/车辆等动静态类别的语义信息,在近处和远处都有着比较不错的表现。但是其
细节和groundtruth仍有不少差距。

Camera:stereo RGB相机-OccDepth
自动驾驶之心
OccDepth整体架构图。输入stereo图像,输出3D 场景语义。双目特征软融合(Stereo-SFA )模块
用于隐式地将特征提升到 3D 空间,占用深度感知(OAD) 模块用于显式地增强深度预测。3D U-
Net 用于提取几何和语义信息。双目深度Teacher网络仅在训练的时候使用,用蒸馏的方法帮助
OAD 模块提升深度预测能力。

移动机器人/自动驾驶
自动驾驶之心
Stereo SFA模块,隐式地将特征提升到3D空间

Camera:stereo RGB相机-OccDepth
自动驾驶之心
Stereo SFA模块,隐式地将特征提升到3D空间

Camera:stereo RGB相机-OccDepth
自动驾驶之心
Occupancy aware depth module,使用蒸馏方法提升深度预测地能力.
加入深度信息即加入occ的先验概率,这是机器学习里面典型的inductive bias思想。
其中
是对双目图像输入之间可视重叠区域
的体素像素进行平均的掩码,重叠区
域的值为 0.5,其他为 1.0。
可以被理解成体素空间中的先验占用
概率。

Camera:stereo RGB相机-OccDepth
自动驾驶之心
深度信息本来在frustum空间,通过可微分grid sampling来转换到voxel空间。深度信
息的离散化使用了LID的算法。LID等方法的目的是让远处的可见性差的depth不要主
导loss

Camera:stereo RGB相机-OccDepth
自动驾驶之心CaDDN这篇文章中详细讲解了深度信息离散化的几种方法。LID是目前主要采用的方 案,因为对接近的depth的loss更为偏重。

Lidar:激光雷达
自动驾驶之心
根据扫描方式的不同,激光雷达可分为机械式、半固态(又叫混合固态)和固态三种。
其中,半固态激光雷达又可分为一维扫描和二维扫描两类比较常见的方案。而固态激光雷达则主要有
OPA(相控阵)和 Flash(泛光面阵式)两种主流技术路线。
360度机械式lidar:点云为禾赛科技 Pandar128 实测点云。其中处理好的点云,每个点是[x, y, z,
intensity]的格式。点云图中的不同颜色代表不同intensity即反射强度。

Lidar:激光雷达
自动驾驶之心
目前,量产车领域主要搭载的是半固态激光雷达。这类激光雷达可分为一维扫描和二维扫描,它们的
共同之处是,都通过内部运动的反射镜来改变激光的方向.这一技术方案又可细分为 MEMS 和二维转镜
两种。
MEMS 方案的核心是一个厘米尺度的振镜,通过悬
臂梁在横纵两轴高速周期运动,从而改变激光反射
方向,实现扫描。但这一方案悬臂梁转动角度有限,
使得单个振镜覆盖的视场角很小,需要多台拼接才
能实现大视场角覆盖,导致点云图像在叠加边缘出
现不均匀的畸变和重叠,加大后续算法处理的难度。
二维转镜方案,它由一个在横轴不断旋转的多边
形棱镜和一个可以在纵轴摆动的镜子组成。不断
旋转的多边形棱镜可以让光源实现水平扫描,而
同时纵轴摆镜则可以改变光源的垂直扫描方向。
仅需一束光源,就可以完成机械式雷达若干个光
源才能完成的扫描任务。

Lidar:激光雷达
自动驾驶之心
只有在内部没有任何运动部件的,才是纯固态激光雷达。这种激光雷达结构最简单,集成度最高。
固态激光雷达主要有 OPA ,Flash,FMCW 三种技术路线。
OPA 的原理是通过多个激光发射单元组成发射阵列,通过调节发射阵列中各个单元的相位差,来改变
激光光束的发射角度。
而 Flash 则是通过高密度的激光源阵列,像手电筒一样,能在短时间内发射出覆盖一片区域的激光,
并用高灵敏度的接收器来构建三维图像。
FMCW 激光雷达发射调频连续激光,通过回波信号与参考光进行相干拍频得到频率差,从而间接获得
飞行时间反推目标物距离,同时也能够根据多普勒频移信息直接测量目标物的速度,技术发展方向有
利用硅基光电子技术实现激光雷达系统的芯片化。
例如禾赛科技的FT120补盲lidar,是基于Flash技术改进的

Lidar:激光雷达
自动驾驶之心
RangeDet: In Defense of Range View for LiDAR-based 3D Object Detection这篇文章中对Lidar的数据结构以及点
云/rangemap这2种常用格式的产生有比较完整的阐述。

Lidar:激光雷达
自动驾驶之心
RangeDet等论文中,类似rangemap的2D图像形式的激光lidar,往往在3D空间中采样来聚
合产生特征图。同理,这种方法也可以用于BEV方案。

Radar:毫米波雷达
自动驾驶之心
由于LiDAR使用的是在纳米范围内工
作的光信号,LiDAR系统比Radar系
统更为精准。
Radar的准确性不够,但比LiDAR要
可靠得多。
• LiDAR由于波长较短,很容易收到
空气介质中的各种杂质干扰。大
气中的水分会影响LiDAR系统的性
能,而且在恶劣天气下(比如雨
雪雾天),LiDAR系统表现并不理
想。
• 较短的波长也容易发生信号衰减,
在晴朗天气中,LiDAR的探测范围
就小于Radar系统;而在恶劣天气
中,LiDAR的感知范围会远小于
Radar。在晴天的条件下,Radar
的探测范围要略大于于LiDAR;而
在其他几种恶劣天气条件下,尤
其是雾天,Radar的探测范围要远
大于LiDAR的范围。
Radiate: A radar dataset for automotive perception

Radar:毫米波雷达
自动驾驶之心
Radiate数据集:
雷达:RADIATE采用Navtech CTS350-X雷达,
这是一种扫描雷达,可在4 Hz频率下提供
360°高分辨率距离-方位图像。其最大工作
距离设定为100米,距离分辨率为0.175m,
方位分辨率为1.8°,仰角分辨率为1.8°,
目前不提供多普勒信息。
立体摄像机:使用现成的ZED立体摄像机。每
台摄像机的分辨率设置为672×376,每秒15帧。
它由防水外壳保护,以防极端天气。注:由于
雨滴、浓雾和/或大雪,数据集中的图像可能
会严重模糊、模糊或完全遮挡。
激光雷达:32线Velodyne HDL-32e激光雷达设置为10Hz,360度覆盖。由于LiDAR信号可能会严重衰减并
被雾或雪所反射,因此在极端天气下,点云数据可能会丢失、有噪声且某些序列不正确。
另外也包含GPS/IMU数据集。

Radar:毫米波雷达
自动驾驶之心
RODNet: A Real-Time Radar Object Detection
Network Cross-Supervised by Camera-Radar Fused
Object 3D Localization
RODNet提出了一种方案,将radar转化成RF images,并且
和图像融合。

Radar:毫米波雷达
自动驾驶之心
RODNet 在range-Azimuth图层面,通过probability
map,对radar和图像进行了融合。

Radar:毫米波雷达
自动驾驶之心
CRN: Camera Radar Net for Accurate,
Robust, Efficient 3D Perception。这篇文
章中对Radar(PV) occupancy特征进行了
利用,在融合特征后再转换到BEV视角
下。

Radar:毫米波雷达
自动驾驶之心
Radar Occupancy特征,在
Perspective View进行了和Image特
征的融合,在Frustum View下和
depth特征concat。
最后Frustum特征通过bev
encoding转换成BEV特征。

Sonar:超声波雷达
自动驾驶之心
超声波传感器,通过向环境发射超声波并测量返回时间来估计物体的距离。如果想在量产中,将实际
超声波转换成BEV/occupancy视角,则需要有以下算法流程:
• 超声波传感器供应商会提供超声波包络面的3D模型。我们可以将其采样并投影到2D BEV平面/3D
occupancy,来设计probability map。
• 遍历汽车的多个超声波传感器,根据其安装位置和角度,将单个超声波probability map分别投影,得
到BEV/occupancy视角下所有超声波传感器的probability map
• 拿到Sonar的BEV/occupancy特征后,即可尝试使用现有的多种前融合方案,进行试验,看是否能提升
Occupancy的指标。

Sonar:超声波雷达
自动驾驶之心
• 下图是《概率机器人》书中提到的一种理想情况下的
3D 占用概率模型。右图是其公式定义。该超声波数学
模型可以用于仿真,但是严谨的选择还是使用厂商提
供的3D模型,再进行数学建模。
• 可以看到,此数学模型不仅对没有遮挡的区域的
occupancy设置成空;而且对遮挡部分也按从中心到两
边设置了不同的occupancy概率。

Sonar:超声波雷达
自动驾驶之心
我们参考《概率机器人》中的算法,可以用超声波建立出来占用概率地图。
• 下图给出了一个使用用超声波建立出来占用概率地图的仿真结果,其中黑色是障碍物、白色是非障
碍物,灰色表示置信度的不同。
• 可以看到,车上的超声波传感器都被建模并投影到bev视角,然后车辆在向右行进的过程中进行扫描
和occupancy grid的建图

Sonar:超声波雷达
自动驾驶之心
超声波在BEV/occupancy框架下的
融合,NVIDIA有一篇技术博客,
early-grid-fusion(EGF):
• EGF 输出一个网格分辨率为 4cm
的高度图。高度图中的每个像
素都有一个浮点值,表示相对
于本地地面的高度。
• 在图 2 中,绿色高亮面板是 EGF
DNN 的输出。浅蓝色代表地面。
黄色代表较低的障碍物,例如
后面的路缘石。亮红色表示高
障碍物的轮廓,例如,停放汽
车的圆弧 L 形轮廓和目标车辆后
面的树的点。亮红色轮廓后面
的暗红色区域表示高障碍物后
面的潜在遮挡区域。
https://developer.nvidia.com/blog/near-range-obstacle-perception-with-early-grid-fusion/

Sonar:超声波雷达
自动驾驶之心
EGF的整体架构图如下所示:
• 对于超声波传感器, EGF 进入原始包
络界面,提供亚厘米精度的反射强度。
使用超声波传感器的外部位置和内部
波束特性,将这些包络信号投影到平
面图中。
• 这些超声波图捕捉了比三角定位检测
更多的信息。这使得 EGF 能够进行高
度检测。
• 对于摄像头传感器,首先,我们通过
CNN 层处理图像特征。然后,我们使
用每个摄像头的学习转换将特征从图
像空间提升到鸟瞰图空间
• 然后在编码器网络中融合超声波和摄
像头特征图,并从组合特征中解码高
度图

传感器基础-总结
自动驾驶之心
目前详细讲解了4种自动驾驶种的传感器如何转化成BEV特征:
• Camera:单目,双目,多相机均可转化成BEV特征图。RGB特征和Depth特征的融合是关键。
• Lidar:Voxelization后,可自然转化成BEV空间并提取特征
• Radar:和Lidar原理类似,Voxelization后,可转化成BEV空间并提取特征
• Sonar:需要结合波束模型,建立数学模型进行投影和概率估计,转化成BEV空间并提取特征
• 在转化成BEV空间后,4种特征的融合方法,结合业务/前沿论文进行探索和实验。

基于OCCUPANCY 的
多传感器前融合
02

基于Occupancy的多传感器前融合 - BEV特征图
自动驾驶之心
在第四章第一节中,对自动驾驶中的4种常用传感器做了完整的讲述,这里总结一下他们的BEV特征图。
Radar
Lidar Sonar
Camera BEV
当4种传感器都转换到BEV特征空间下后,即可在统一的自车坐标系BEV特征空间下面
进行特征融合。具体融合方式需要结合业务需求。

基于Occupancy的多传感器前融合 - BEV特征图
自动驾驶之心
自动驾驶领域一些大厂商的occupancy networks应用,
目前Lidar + Camera的融合已经在量产中发挥作用。
华为GOD
从公开资料来看,华为的GOD网络和Tesla的方案原理上并无明显区别。其白名单障碍物
就是能识别boundingbox的物体,异形障碍物就是Occupancy的世界表征。
不同点在于华为用的是前融合方案,传感器是有激光雷达。

基于Occupancy的多传感器前融合 - BEV特征图
自动驾驶之心
基于BEV特征的多模态特征融合,通常有Early/late/Deep等几种形式。
这里示意图种是Detection任务,Occupancy任务在特
征提取部分也类似。我们看到,可以在2D特征提取
时/提取后/检测head后等进行融合,对应
Early/Late/Deep这几种方案。
目前我们主要探讨的是Late Fusion方案,即各个传感
器分别提取特征,在BEV特征空间进行融合,以保证
良好的特征对齐。

基于Occupancy的多传感器前融合 - BEVFusion
自动驾驶之心
目前Radar / Sonar多处于学术探讨阶段,实际量产中的应用比较有限。
即使是Camera + Lidar,其前融合也并未在业界完全推广开来。
因此本章的融合部分,着重讲解Camera + Lidar的方法即相关文章。
BEVFusion有2篇文章:
• 2022年6月16日 MIT的:BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird's-Eye View Representation
• 2022年11月11日阿里+北大的:BEVFusion: A Simple and Robust LiDAR-Camera Fusion Framework
关于时序方面的拓展,还有一篇文章:
• 2023年3月30日上汽的:BEVFusion4D: Learning LiDAR-Camera Fusion Under Bird's-Eye-View via Cross-Modality
Guidance and Temporal Aggregation
MIT的这篇文章最早也最清晰,我们先讲解一下其中的方法。

基于Occupancy的多传感器前融合 - BEVFusion - MIT
自动驾驶之心
可以看到,
• 相比于Camera-based的方案,Lidar的BEV特征实在BEV空间中融合的。
• 图中只给出了Map Seg和3D obj Detection这2个任务,事实上基于Fused Features也可进
行Occupancy任务

基于Occupancy的多传感器前融合 - BEVFusion - MIT
自动驾驶之心
文章并非直接就转换到BEV空间下,而是探讨了不同方案的优缺点(因为前两种方案也有很
多前序工作。)

基于Occupancy的多传感器前融合 - BEVFusion - MIT
自动驾驶之心
文章提出了Efficient BEV pooling的方案。

基于Occupancy的多传感器前融合 - BEVFusion - MIT
自动驾驶之心
BEVFusion的ablation实验:
• 可以看到,Camera +
Lidar的实验,在3D目标
检测任务中有了几个点
到十几个点的提升
• 在不同的目标尺寸/距离/
不同lidar线束中,也能取
得比较好的表现
• 在实际Occupancy任务中,
bevfusion的多模态融合,
也会带来几个点到十几
个点的提升

基于Occupancy的多传感器前融合 - BEVFusion - MIT
自动驾驶之心
BEVFusion的ablation实验:
• 作者对Modality,Voxel sieze, Image size, FPN size, Data
augmentation和Image Backbone等都做了消融实验

基于Occupancy的多传感器前融合 - BEVFusion - 阿里&北大
自动驾驶之心
Motivation:
• lidar有故障的时候
仍能工作。

基于Occupancy的多传感器前融合 - BEVFusion - 阿里&北大
自动驾驶之心

基于Occupancy的多传感器前融合 - BEVFusion - 阿里&北大
自动驾驶之心
• 在ablation study中,
CSF模型在检测任务中
提升了3~4个点,AFS
模块有1个点左右的提
升
• 个人观点,这个模块
基本上没什么用,属
于为了写论文发明出
来的。不过大家可以
在实际业务中试一下
有没有效果,对比
concat,element-wise
add等操作

基于Occupancy的多传感器前融合 - UniTR
自动驾驶之心
本文主要介绍了一个名为UniTR的多模态Transformer backbone,可用于处理多种感知模态以提
高自动驾驶系统的准确性和鲁棒性:
• UniTR引入了一个模态不可知(modality-agnostic)的Transformer编码器,以处理视角不同的
传感器数据,实现了并行模态表示学习和自动跨模态交互,而无需额外的融合步骤。
• UniTR还提出了一种新颖的多模态数据集成策略,同时考虑了语义丰富的2D视角和几何感知
的3D稀疏邻域关系。
• UniTR还是一个基本任务不可知(task-agnostic)的backbone,自然支持不同的3D感知任务。
该方法在nuScenes基准测试中取得了最新的性能,实现了3D物体检测+1.1 NDS和BEV地图分割
+12.0更高的mIoU,同时推理延迟更低。
UniTR的前置工作是DSVT: Dynamic Sparse Voxel Transformer with Rotated Sets

基于Occupancy的多传感器前融合 - UniTR
自动驾驶之心
UniTR和前面基于BEVFusion系列的前融合
方案完全不同,这个网络并不区分具体
模态和任务,属于一个预训练大模型。
UniTR在3D目标检测任务中的指标/性能达
到了当前方案的SOTA,好于BEVFusion

基于Occupancy的多传感器前融合 - UniTR
自动驾驶之心

基于Occupancy的多传感器前融合 - UniTR
自动驾驶之心
UniTR的基本模块之一是前序工作DVST。
• Transformer应用在2D图像上是稠密的,但对于
点云来说有稀疏性,会有空白的voxel,这是
DSVT layer设计的motivation
• 在将点云转换为3D体素后,进一步划分为大小
为L × W × H的非重叠3D窗口列表
• 中间会通过一系列启发式的定义来划分subset,
和模块主要功能关系不大,暂不详述。
Dynamic set partition Rotated set attention
交替进行:1) 取出F O
2)MHSA(F,PE(O))

基于Occupancy的多传感器前融合 - UniTR
自动驾驶之心

基于Occupancy的多传感器前融合 - UniTR
自动驾驶之心

基于Occupancy的多传感器前融合 - UniTR
自动驾驶之心

基于Occupancy的多传感器前融合 - 总结
自动驾驶之心
本节主要讲解了BEV/Occupancy范式下的,Camera和Lida~r的融合,主要有以下2种方式:
• 基于BEVFusion的前融合方案,和纯视觉的方案差别较小,只是增加了Lidar的
BEV/Occupancy特征。适用于智能驾驶的量产方案
• 基于UniTR的大模型预训练方法。其最大的特点是module-agnostic和task-agnostic,提供
了一个通用的多传感器预训练范式。或许可以用于云端标注。
另外,还有几点细节:
• 前融合的Occupancy方案,基本相比纯视觉可以在不同类别提升5~20个点的mIoU。当然
结论跟具体的传感器和数据集有关。
• 关于特征融合的方案,大家可以尝试concat/elementwise-add/阿里的BEVFusion中的方案
等,看看实际项目中的效果
• UniTR的方案,相比BEVFusion等其他方案,对于Map Segmentation提升的较多,对于3D
object detection也有一定提升。

<!-- course-full-migration:autodrive:Occupancy从入门到精通全栈课程-c474159b -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230910-Occupancy从入门到精通全栈课程 · 第五章

OCCUPPANCY NETWORKS
第五章:占用网络优化
主  讲:思凯 (Mousketai)

公众号
B站
知识星球
视频号

课程大纲回顾
自动驾驶之心
课程采用T型结构,横向注重基础,纵向注重深度:
第1~3部分注重Occupancy Networks的理论基础和完整
实践,让学员快速打通由初识到训练到应用的全链路;
第4部分进阶,深入理解多传感器前融合在Occupancy的
应用;
第5部分进阶,深入理解Occupancy的细分领域及优化和
改进方向;
第6部分前沿探索,探讨Occupancy的交叉领域和发展方
向
课程全部资料来自公开内容的重构。
在第一章/第二章/第三章中,大家已经完整了解了
Occupancy的数据结构,评测指标,网络结构,训练过
程以及可视化效果,及具体应用。本节课程是第四章,
主要讲解多传感器和占用网络模型。

学员预习/复习指引
自动驾驶之心
为了方便一些希望预习/复习的朋友,这里提出一些方案:
1~3章,是打基础的部分:
• Occupancy Networks和Occupancy Flow的原始论文
• 《概率机器人》中的gridmap部分
• 3D视觉中的坐标系转换
上面3点是需要耗时比较多,大家不一定能在课程上100%理解的部分。
其他容易理解的部分就不在此赘述。
4~6章,是从优化到前沿的部分:
• Lidar,RGB相机,Radar,超声波的传感器基本信息
• 占用网络的细节,多看论文和读代码,思考其中的motivation和优
化方案,以及针对它提出的问题,这篇论文做到了什么程度,上限
在哪里。
• NeRF,WorldModel等背后领域知识比较庞大的概念。
上面3点也是耗时比较多,难于精通的点,如果有预习会更容易理解。
1~3章,Occupancy Networks从基础到落地
4~6章,
Occupancy
Networks
从优化到
前沿
课程的T型结构

主要内容
1 OCCUPANCY NETWORKS优化方向
2 OCCUPANCY NETWORKS细分领域
3 代码实战

Occupancy
networks 优化方向
01

特征提取:FB-OCC
自动驾驶之心
FB-OCC: 3D Occupancy Prediction based on Forward-Backward View Transformation
是
the winning solution for the 3D Occupancy Prediction Challenge (CVPR2023)
主要解决的问题:还是3D occupancy任务,使用额外数据以及large-scale models and pre-training techniques
在nuScenes上将mIoU尽可能提高。
输入和输出:输入是nuScenes数据集的Multi-View Images, 输出是Occupancy预测。
之前的文章为什么没解决这个问题:
• 一是因为BEV架构迁移到Occupancy仍有很大空间,因此FB-OCC之前的文章,大多主要聚焦于将BEV架
构改动成Occupancy并添加一些新的设计
• 二是因为large-scale models 和 pre-training techniques是作者新引入Occupancy领域的(当然一定程度上
也是为了打比赛,比赛允许引入额外数据),这点之前工作并未被深入研究过。而且因为数据量有限,
直接增大2D backbone会导致overfitting
• 三是提升Occupancy的mIoU,仅从网络结构入手确实已经遇到了难点,LSS和BEVFormer这2种view-
transformer的方案被广泛应用,但仍有其优缺点。LSS是正向投影,生成的3D Voxels比较稀疏;而
BEVFormer的queries是随机生成的,前向时候的BEV queries是启发式的。

特征提取:FB-OCC
自动驾驶之心
这个问题有什么难点:
前面提到了怎么设计更精确更高效的view-transformer结构和如何引入大规模数据进行预训练这2个问题。它们
分别存在以下难点。
怎么设计更精确更高效的view-transformer结构?
• 如果是LSS这样的正向投影的过程,输入是图片和内外参数,特征只能沿着depth方向映射到空间中,难免存
在3D空间的稀疏性问题

特征提取:FB-OCC
自动驾驶之心
这个问题有什么难点:
前面提到了怎么设计更精确更高效的view-transformer结构和如何引入大规模数据进行预训练这2个问题。它们
分别存在以下难点。
怎么设计更精确更高效的view-transformer结构?
• 如果是BEVFormer这样的反向投影的过程,BEV queries的初始值怎么生成就成了一个比较关键的问题。虽然
如比赛中另一篇文章OccTransformer所述,其他setting相同的情况下,BEVFormer本身比Lss, Flosp,
FlospDepth等方案的mIoU指标要高,但是这个本质问题仍有改进的空间。比较直接的想法是,像BEVFormer
一样把3D空间限定范围内HWC随机初始化quires,时序上在过去2s内随机选择3个时间戳生成quires。

特征提取:FB-OCC
自动驾驶之心
key idea:
• 在view-transformer中,能不能结合前向映射和反向映射各自的优缺点?
• 在可以利用外部数据集的情况下,使用large-scale models and pre-training techniques提升最终的
mIoU指标
key contribution:
• Model design:
• LSS tends to produce relatively sparse 3D representations. To tackle this issue, we incorporate a
backward projection method to optimize these sparse 3D representations.
• Scaling up and pre-training:
• 探索出了一个在BEV/Occupancy框架下加入预训练但不overfitting的方案

特征提取:FB-OCC
自动驾驶之心
method:
Model design:
• The backward projection method draws inspiration from BEVFormer [2]. However, unlike BEVFormer, which
employs randomly initialized parameters as BEV queries, we compress the obtained 3D voxel representation into
a BEV representation, thereby incorporating stronger semantic priors
• backward projection method leverages the depth distribution during the projection phase, enabling more
precise modeling of projection relationships.

特征提取:FB-OCC
自动驾驶之心
method:
Model design:
• The backward projection method draws inspiration from BEVFormer [2]. However, unlike BEVFormer, which
employs randomly initialized parameters as BEV queries, we compress the obtained 3D voxel representation into
a BEV representation, thereby incorporating stronger semantic priors
• backward projection method leverages the depth distribution during the projection phase, enabling more
precise modeling of projection relationships.

特征提取:FB-OCC
自动驾驶之心
method:
Scaling up and pre-training:
• Building upon the open-source
InternImage-H checkpoint, we
conduct model training on the
Object365 dataset [14], which is a
vast 2D object detection dataset
comprising 2 million images. This
pre-training on large-scale 2D
detection tasks enhances the
model's semantic perception
capabilities.
• 2D-3D domain gap:we conduct
extensive pre-training on the
nuScenes dataset, primarily
focusing on depth estimation.
其他tricks:

特征提取:FB-OCC
自动驾驶之心

特征提取:FB-OCC
自动驾驶之心
Experiments and Ablations:

特征提取:FB-OCC
自动驾驶之心
Experiments and Ablations:

特征提取:TPVFormer
自动驾驶之心
Tri-Perspective View for Vision-Based 3D Semantic Occupancy Prediction
主要解决的问题:how to effectively represent a 3D scene。
输入和输出:还是3D occupancy任务(文中说是LiDAR segmentation),在nuScenes上将mIoU尽可能提高,第
一次仅用camera输入就达到了和lidar相似的水平。
之前的文章为什么没解决这个问题:
• 这确实是一个新定义的问题和范式,BEV方案只是TPV方案的简化形式。之前的工作受Tesla的vector space
影响,大多是在BEV或者3D voxel的范式下更改特征提取或者head部分,没有人想到对空间表示做新的改
进。这篇文章的创新性还是比较强的,可见作者同时对NeRF领域和自动驾驶领域的常用方法比较熟悉。

特征提取:TPVFormer
自动驾驶之心
之前的文章为什么没解决这个问题:
• 基于Voxel的方案:Conventional methods split the 3D space into voxels and assign each voxel a vector to
represent its status. Despite its accuracy, the vast number of voxels poses a great challenge to computation and
requires specialized techniques like sparse convolution
• 基于BEV的方案:As the information in outdoor scenes is not isotropically distributed, modern methods
collapse the height dimension and mainly focus on the ground plane (bird's-eye-view) where information varies
the most. They implicitly encode the 3D information of each object in the vector representation in each BEV grid.
Though more efficient, BEV-based methods perform surprisingly well on the 3D object detection task.
这个问题有什么难点:
• This is because 3D object detection only demands predictions of coarse-level bounding boxes for commonly
seen objects such as cars and pedestrians. However, objects with various 3D structures can be encountered in
real scenes and it is difficult (if not impossible) to encode all of them using a flattened vector. Therefore, it
requires a more comprehensive and fine-grained understanding of the 3D surroundings toward a safer and
more robust vision-centric autonomous driving system. Still, it remains unknown how to generalize BEV to
model fine-grained 3D structures while preserving its efficiency and detection performance.

特征提取:TPVFormer
自动驾驶之心
这个问题有什么难点:
• Voxel-based Scene Representation: One direct way is to discretize the 3D space into voxels and assign a vector
to represent each voxel.
• However, it is still challenging to generalize it to 3D perception with multi-view images due to the inefficiency
of voxel representations. This motivates us to explore more efficient and expressive ways to describe the fine-
grained 3D structure of a scene.
• BEV-based Scene Representation: Considering that the height dimension contains less information than the
other two dimensions, BEV-based methods implicitly encode the height information in each BEV grid for a
more compact representation of scenes.
• Yet, it is difficult to apply BEV to 3D semantic occupancy prediction which requires a more fine-grained
description of the 3D space.
• Implicit Scene Representation: They learn a continuous function that takes as input the 3D coordinate of a
point and outputs the representation of this point. Compared with explicit representations like voxel and BEV,
implicit representations usually share the advantage of arbitrary-resolution modeling and computation-
efficient architectures.
• Still, they mainly focus on small-scale complex scenes for 3D-aware image rendering.

特征提取:TPVFormer
自动驾驶之心
key idea:使用TPV表示来代替Voxel或者BEV表示
key contribution:
• Generalizing BEV to TPV,可以用于多种任务
• 提出了TPVFormer来学习TPV特征

特征提取:TPVFormer
自动驾驶之心
Method:

特征提取:TPVFormer
自动驾驶之心
Method:

特征提取:TPVFormer
自动驾驶之心
Method:

特征提取:TPVFormer
自动驾驶之心
Method:
TPV Queries: Each TPV query maps to a 2D grid cell region
of size s × s m2 in the corresponding view, and further to a
3D pillar region extending from the view in the
perpendicular direction.
Image Cross-Attention(ICA) & cross-view hybridattention
(CVHA) :
• 其中Cross-Attention就是在不同相机或者不同尺度上
的特征层做self-attention,

特征提取:TPVFormer
自动驾驶之心
Method:
• HyBrid-Attention是TPV三个特征之间做self-attention,且全部
使用deformable transformer来减少计算量。
• 通过TPVFormer之后,就得到了TPV特征。通过TPV特征,即
可获得任意一个Voxel在3D空间中的特征,然后利用分割头
即可对其分类,以达到Occupancy的效果。

特征提取:TPVFormer
自动驾驶之心
Experiments and Ablations:

特征提取:TPVFormer
自动驾驶之心
Experiments and Ablations:

特征提取:TPVFormer
自动驾驶之心
Experiments and Ablations:

特征提取:TPVFormer
自动驾驶之心
Experiments and Ablations:

特征提取:TPVFormer
自动驾驶之心
Experiments and Ablations:

Occupancy
networks 细分领域
02

课程大纲回顾
自动驾驶之心
课程采用T型结构,横向注重基础,纵向注重深度:
第1~3部分注重Occupancy Networks的理论基础和完整
实践,让学员快速打通由初识到训练到应用的全链路;
第4部分进阶,深入理解多传感器前融合在Occupancy的
应用;
第5部分进阶,深入理解Occupancy的细分领域及优化和
改进方向;
第6部分前沿探索,探讨Occupancy的交叉领域和发展方
向
课程全部资料来自公开内容的重构。
在第一章/第二章/第三章中,大家已经完整了解了
Occupancy的数据结构,评测指标,网络结构,训练过
程以及可视化效果,及具体应用。本节课程是第四章,
主要讲解多传感器和占用网络模型。

3D semantics - VoxFormer
自动驾驶之心
主要要解决的问题:
语义场景补全,SSC, semantic scene completion。SSC解决方案必须同时解决两个子任务:可见区域的场景重
建和遮挡区域的场景推断。
原文:
• An SSC solution has to simultaneously address two subtasks: scene reconstruction for visible areas and scene
hallucination for occluded regions.
• there is still a significant performance gap between state-of-the-art SSC methods [2] and human perception in
driving scenes.
输入和输出:
输入是Multi-view camera图片,输出是经过语义补全的occupancy场景。
之前的文章为什么没解决这个问题:
• 之前有部分工作是基于Lidar的,而不是camera based
• 纯视觉SSC领域的第一篇文章MonoScene,MonoScene lifts 2D image inputs to 3D using dense feature
projection. However, such a projection inevitably assigns 2D features of visible regions to the empty or occluded
voxels. For example, an empty voxel occluded by a car will still get the car's visual feature. As a result, the
generated 3D features contain many ambiguities for subsequent geometric completion and semantic
segmentation, resulting in unsatisfactory performance.

3D semantics - VoxFormer
自动驾驶之心
这个问题有什么难点:
总的来说,ssc这个问题在MonoScene中提出来了,但因为没有对遮挡做好处理所以没有完美解决。
• 3D reconstruction and completion:
• Unlike 3D reconstruction, 3D completion requires the model to hallucinate the unseen structure related to
single-view 3D reconstruction, yet the input is in 3D except for 2D.
• Semantic segmentation:3D场景比较稀疏,如果不补全的话很难有效进行语义分割。
• 3D semantic scene completion:
• Existing works commonly depend on 3D input such as LiDAR point clouds
• MonoScene [4] has studied semantic scene completion from a monocular image. It proposes 2D-3D feature
projections and uses successive 2D and 3D UNets to achieve camera-only 3D semantic scene completion.
However, 2D-to-3D feature projection is prone to introduce false features for unoccupied 3D positions, and
the heavy 3D convolution will lower the system's efficiency.
• Camera-based 3D perception:
• Compared to object detection(DETR), semantic scene completion can provide occupancy for each small cell
instead of assigning a fixed-size bounding box to an object. This could help identify an irregularly-shaped
object with an overhanging obstacle.
• Compared to 2D BEV representation(BEVFormer), 3D voxelized scene representation has more information,
which is particularly helpful when vehicles are driving over bumpy roads.
• Hence, dense volumetric semantics can provide a more comprehensive 3D scene representation, while how
to create it with only cameras receives scarce attention.

3D semantics - VoxFormer
自动驾驶之心
这篇文章的key idea和key contribution,核心想法是什么:
key idea:A key idea of this design is that the visual features on 2D images correspond only to the visible
scene structures rather than the occluded or empty spaces.
The proposed design is motivated by two insights:
(1) reconstruction-before-hallucination: the non-visible region's 3D information can be better completed
using the reconstructed visible areas as starting points; and
(2) sparsityin-3D-space: since a large volume of the 3D space is usually unoccupied, using a sparse
representation instead of a dense one is certainly more efficient and scalable.
key contribution:
Our contributions in this work can be summarized as follows:
• A novel two-stage framework that lifts images into a complete 3D voxelized semantic scene.
• A novel query proposal network based on 2D convolutions that generates reliable queries from image
depth.
• A novel Transformer similar to masked autoencoder (MAE) [3] that yields complete 3D scene
representation.
• VoxFormer sets a new state-of-the-art in camera-based SSC on SemanticKITTI [5], as shown in Fig. 1 (b).

3D semantics - VoxFormer
自动驾驶之心
方案的实现细节:
a 2-stage framework:stage 1负责得到query proposals, stage2负责基于cross-
attention的queries update和基于self-attention的propagate

3D semantics - VoxFormer
自动驾驶之心
方案的实现细节:
Stage-1: Class-Agnostic Query ProposalClass-Agnostic Query
Proposal
• Depth estimation:
• We leverage off-the-shelf depth estimation models such as
monocular depth [69] or stereo depth [70] to directly
predict the depth Z(u, v) of each image pixel (u, v).
• Afterwards, the depth map Z will be backprojected into a
3D point cloud
• Depth correction:

3D semantics - VoxFormer
自动驾驶之心
方案的实现细节:
Stage-1: Class-Agnostic Query ProposalClass-Agnostic Query
Proposal
• Query proposal:
• save computations and memories by removing many
empty spaces
• ease attention learning by reducing ambiguities caused by
erroneous 2D-to-3D correspondences

3D semantics - VoxFormer
自动驾驶之心
方案的实现细节:
Stage-2: Class-Specific Segmentation

3D semantics - VoxFormer
自动驾驶之心
方案的实现细节:
Stage-2: Class-Specific Segmentation

3D semantics - VoxFormer
自动驾驶之心
方案的实现细节:
Stage-2: Class-Specific Segmentation

3D semantics - VoxFormer
自动驾驶之心
方案的实现细节:
Stage-2: Class-Specific Segmentation

3D semantics - VoxFormer
自动驾驶之心
Results & Ablations:

3D semantics - VoxFormer
自动驾驶之心
Results & Ablations:

3D semantics - VoxFormer
自动驾驶之心
Results & Ablations:

3D semantics - OccFormer
自动驾驶之心
主要要解决的问题:
• To this end, this paper focuses on building a fine-grained 3D representation, namely 3D semantic occupancy, for
the surrounding environment with multi-view images.
• The task of 3D semantic occupancy prediction aims to reconstruct the surrounding 3D environment with
finegrained geometry and semantics, which is also known as 3D semantic scene completion when the LiDAR point
cloud is taken as input.
• 和VoxFormer是几乎同时期的文章
输入和输出:
输入是Multi-view camera图片,输出是3D sematic occupancy
之前的文章为什么没解决这个问题:
• 之前的MonoScene用的是3D UNet,However, the 3D convolution suffers from several limitations. First, it reasons
the semantics within a relatively fixed receptive field, while different semantic classes may distribute following
various patterns. Also, its spatial invariance cannot well process the sparse and discontinuous 3D features,
generated from the state-of-the-art practices for image-to-3D transformation [LSS, BevDet, BevDepth]. Finally, the
3D convolution filters can consume massive parameters. Therefore, we believe a longrange, dynamic, and
efficient method for encoding 3D features is needed to pave the way.

3D semantics - OccFormer
自动驾驶之心
这个问题有什么难点:
• 3D特征的稀疏性:the sparse and discontinuous 3D features。即同一semantic的物体在geometry上可能有各种
分布。比如树木,可行驶区域,不规则障碍物,道路栏杆等,分布都非常不一样,这给学习带来了困难。
• 纯视觉方案所带来的难点:
• To transform the perspective image features into the BEV features, LSS [40] and its follow-ups [42, 29, 19, 60]
predict the pixel-wise depth distribution to project the image features into 3D points, which are then voxelized
into the BEV features.
• Other methods like BEVFormer [31] utilize the deformable attention [63, 50] to update the BEV queries with
corresponding image features.
• 这些方案用到BEV的特征,但 3D semantic occupancy任务更适合用3D稠密特征
• 网络结构设计的难点: CNN在处理3D点云/Voxel的数据结构时候,存在2个问题,一个是a relatively fixed
receptive field,比如stride等是固定的;另外一个是consume massive parameters,因为CNN在稠密3D连续空
间输入时候有稠密的结构

3D semantics - OccFormer
自动驾驶之心
这篇文章的key idea和key contribution,核心想法是什么
Key idea:
• 用transformer-based encoder-decoder network来代替基于CNN的3D UNet对3D Featre Volume进行解析
Key contribution:
OccFormer achieves a long-range, dynamic, and efficient encoding of the camera-generated 3D voxel features.
• long-range对应cnn的比较小的receptive field
• dynamic对应原始3D数据的稀疏性
• efficient是作者针对occ任务设计的transformer的优势所在
Inspired by the widespread success of vision transformers [14, 35] in various vision tasks [5, 61, 17, 56, 35, 30], we
are motivated to utilize the attention mechanism for building the encoder-decoder network for 3D semantic
occupancy prediction.
效果:
• on SemanticKITTI [2] dataset, OccFormer outperforms MonoScene by 1.24% mIoU
• Our method surpasses TPVFormer by 1.4% mIoU and generates more complete

3D semantics - OccFormer
自动驾驶之心
方案的实现细节:

3D semantics - OccFormer
自动驾驶之心
方案的实现细节:

3D semantics - OccFormer
自动驾驶之心
方案的实现细节:

3D semantics - OccFormer
自动驾驶之心
方案的实现细节:

3D semantics - OccFormer
自动驾驶之心
Results & Ablations:

3D semantics - OccFormer
自动驾驶之心
Results & Ablations:

3D semantics - OccFormer
自动驾驶之心
Results & Ablations:

3D semantics - OccFormer
自动驾驶之心
Results & Ablations:

预训练 - Occ-BEV
自动驾驶之心
主要要解决的问题:
• 多摄像头3D感知模型通常依赖于在单目图像上预训练的ImageNet模型或深度估计模型;这些模型无法考虑
多摄像头系统中呈现的固有空间和时间相关性
• 单目预训练增强了图像特征提取的能力,但它并不能充分解决后续任务的预训练要求。自动驾驶车辆收集
大量的图像-LiDAR对,其中包含有价值的三维空间和结构信息。
输入和输出:
• 输入:Lidar Frames和  Multi-view Images
• 输出:3D Scene Reconstruction。通过这个预训练任务,给下游提供预训练模型。
之前的文章为什么没解决这个问题:
• 这确实是一个新定义的问题。Occ-BEV这篇文章是2023年6月的文章,BEV方案从2021年发展了不到2年之后
才逐步成熟
• 而使用3D reconstruction任务来做预训练任务的思想,依赖于纯视觉Occupancy的任务,因此2022年下半年之
前也并不具备相关方面探索的前提
• 虽然文中并没有提到,但OccupancyM3D等用Occupancy方法提升单目3D检测的思想,都说明downstream
tasks对于预训练的需求,而occupancy的预训练是获取精细化表征的一个潜在方案。

预训练 - Occ-BEV
自动驾驶之心
这个问题有什么难点:
• 到底什么任务适合做预训练:
• 自动驾驶经典的任务有目标检测,车道线检测,occupancy等等。这些任务的共同点在于都用了
BEV框架。但是不同点也是存在的。目标检测只需要动态物体的boundingbox信息,这个信息量要
少于occupancy。同理,车道线的拓扑信息也是一种几何和语义信息,信息量也要少于voxel级别的
occupancy。因此用occupancy任务来做预训练是一种insight。
• 不过,在occupancy任务出来之前,这个想法并非那么直接。3D reconstruction的传统pipeline是利
用VSLAM等信息输出稀疏点或者3D mesh,这个要不经过voxelization直接反向传播来监督网络,还
是不太好设计或者work的。
• 预训练的过程中,怎么尽量保存车辆的multi-view camera这种几何信息:
• 近期的研究,如BEVDepth和DD3D,强调了深度估计在基于视觉的感知算法中的重要性。单目深度
估计在获取物体的空间位置信息方面起着关键作用。然而,深度估计方法通常专注于估计物体表
面的深度,忽略了物体的整体三维结构和遮挡元素。
• 对于 多摄像头感知系统,可以使用三维几何占据网格来描述三维场景。精确的几何占据预测对于
提高多摄像头感知系统中整体三维感知的准确性至关重要。因此,在自动驾驶感知领域中,相对
于仅强调深度预测,模型的预训练通过优先重构整个三维场景的占据网格会带来更大的收益。

预训练 - Occ-BEV
自动驾驶之心
这篇文章的key idea和key contribution,核心想法是什么
key idea:
• 人们具有惊人的能力,可以在头脑中重构被遮挡场景的完整三维几何形状
• 同理,是否能运用包含语义/几何信息的occupancy以及包含遮挡关系的occupancy mask来重构场景呢?这些都
包含在Occupancy方案中
key contribution:
• 使用纯视觉的occupancy任务当作预训练
• occupancy的监督标签,由多帧点云聚合生成
• 由于occupancy,3D目标检测,车道线检测等任务可以公用到bev encoder的部分,所以直到encoder的部分都
是预训练模型和其他任务的模型所公用的。pre-training 有单独的decoder,downstream tasks 也有单独的
decoder
疑问:
是不是多任务训练的模型当作预训练,会比只用occupancy来当作预训练效果更好?

预训练 - Occ-BEV
自动驾驶之心
这篇文章的key idea和key contribution,核心想法是什么
key idea:
• 人们具有惊人的能力,可以在头脑中重构被遮挡场景的完整三维几何形状
• 同理,是否能运用包含语义/几何信息的occupancy以及包含遮挡关系的occupancy mask来重构场景呢?这些都
包含在Occupancy方案中
key contribution原文:

预训练 - Occ-BEV
自动驾驶之心
这篇文章的key idea和key contribution,核心想法是什么
key idea:
• 人们具有惊人的能力,可以在头脑中重构被遮挡场景的完整三维几何形状
• 同理,是否能运用包含语义/几何信息的occupancy以及包含遮挡关系的occupancy mask来重构场景呢?这些都
包含在Occupancy方案中
key contribution原文:

预训练 - Occ-BEV
自动驾驶之心
方案的实现细节:
作者首先对比了单目预训
练和multi-camera预训练
的区别:
• 单目预训练,只能加强
单张图片的特征提取能
力,而BEV/Occupancy
框架在feature
extraction之后,还有
view transformer,bev
encoder,downstream
tasks head等步骤
• 如果在BEV encoder步
骤之后再接预训练head,
就能同时聚合spatial和
temporal的information

预训练 - Occ-BEV
自动驾驶之心
方案的实现细节:

预训练 - Occ-BEV
自动驾驶之心
方案的实现细节:

预训练 - Occ-BEV
自动驾驶之心
方案的实现细节:
作者先训练了是否占用,再在semantic scenes completion task上进行训练。

预训练 - Occ-BEV
自动驾驶之心
方案的实现细节:

预训练 - Occ-BEV
自动驾驶之心
方案的实现细节:

预训练 - Occ-BEV
自动驾驶之心
Experiments & Ablations:

预训练 - Occ-BEV
自动驾驶之心
Experiments & Ablations:

预训练 - Occ-BEV
自动驾驶之心
Experiments & Ablations:

预训练 -  UniTR
自动驾驶之心
UniTR这篇文章已经在4.2节讲过,因此这里只做一个简单梳理。
它是一种多传感器前融合算法,因此也可以用于多传感器预训练。
主要要解决的问题:
• 之前的多模态方案,为了达到比较好的效果,需要对每个模块单独做预训练,然后再放在同一架构下一
起训练。
• 原文:Unlike the dominant two-step training strategies [BEVFusion,TransFusion] that contain separate single-
modal pretraining and joint multi-modal post-training, our UniTR is trained by a simpler one-step training
scheme in an end-toend manner with aligned multi-modal data augmentations.
输入和输出:
• 输入:输入是lidar,camera,radar,sonar等多模型数据
• 输出:3D object detection,bev map segmentation等多种任务
之前的文章为什么没解决这个问题:
• 不同模态之间的差别非常大,以至于大家很难想到能有一个modality-agnostic的方案能work

预训练 -  UniTR
自动驾驶之心
这个问题有什么难点:
• integrating the complementary signals captured from different sensors
• 不同数据差别太大:
• Data obtained from multi-sensory systems are represented in fundamentally different
modalities: e.g., cameras capture visually rich perspective images, while LiDARs acquire
geometry-sensitive point clouds in 3D space.
• However, due to the view discrepancy in raw data representations, developing an effective
fusion approach is non-trivial. Previous works can be broadly classified into point-based,
proposal-based, and BEV-based fusion methods.
• these fusion schemes generally require modality-specific encoders that process different
sensor data in a sequential manner, leading to increased inference latency and hindering their
real-world applicability.
UniTR的前置工作是DSVT: Dynamic Sparse Voxel Transformer with Rotated Sets

预训练 -  UniTR
自动驾驶之心
这篇文章的key idea和key contribution,核心想法是什么
Key idea:
• 使用Transformers这种和模态关系比较弱的网络结构,而且inter和intra的transformer结构天然有利于挖掘同
一模态和不同模态之间的关系。
Key contribution:
1) We present a weight-sharing intra-modal transformer block for efficient modal-wise representation learning in
parallel.
2) To bridge sensors with disparate views, a powerful crossmodal transformer block is designed for integrating
different modalities by considering both 2D perspective and 3D geometric structural relations.
3) With the above designs, we introduce a novel multi-modal backbone for outdoor 3D perception named UniTR,
which processes a variety of modalities with shared parameters in a unified manner.
4) Our UniTR achieves state-of-the-art performance on nuScenes [3] benchmark of various 3D perception tasks,i.e., 3D
Object Detection (+1.1) and BEV Map Segmentation (+12.0), with lower latency, as shown in Figure 1

预训练 - UniTR
自动驾驶之心
UniTR和前面基于BEVFusion系列的前融合
方案完全不同,这个网络并不区分具体
模态和任务,属于一个预训练大模型。
UniTR在3D目标检测任务中的指标/性能达
到了当前方案的SOTA,好于BEVFusion

<!-- course-full-migration:autodrive:Occupancy从入门到精通全栈课程-258358fb -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230910-Occupancy从入门到精通全栈课程 · 第六章-part1

OCCUPPANCY NETWORKS
第六章:占用网络前沿探索
主  讲:思凯 (Mousketai)

公众号
B站
知识星球
视频号

课程大纲回顾
自动驾驶之心
课程采用T型结构,横向注重基础,纵向注重深度:
第1~3部分注重Occupancy Networks的理论基础和完整
实践,让学员快速打通由初识到训练到应用的全链路;
第4部分进阶,深入理解多传感器前融合在Occupancy的
应用;
第5部分进阶,深入理解Occupancy的细分领域及优化和
改进方向;
第6部分前沿探索,探讨Occupancy的交叉领域和发展方
向
课程全部资料来自公开内容的重构。
在第一章/第二章/第三章中,大家已经完整了解了
Occupancy的数据结构,评测指标,网络结构,训练过
程以及可视化效果,及具体应用。本节课程是第四章,
主要讲解多传感器和占用网络模型。

学员预习/复习指引
自动驾驶之心
为了方便一些希望预习/复习的朋友,这里提出一些方案:
1~3章,是打基础的部分:
• Occupancy Networks和Occupancy Flow的原始论文
• 《概率机器人》中的gridmap部分
• 3D视觉中的坐标系转换
上面3点是需要耗时比较多,大家不一定能在课程上100%理解的部分。
其他容易理解的部分就不在此赘述。
4~6章,是从优化到前沿的部分:
• Lidar,RGB相机,Radar,超声波的传感器基本信息
• 占用网络的细节,多看论文和读代码,思考其中的motivation和优
化方案,以及针对它提出的问题,这篇论文做到了什么程度,上限
在哪里。
• NeRF,WorldModel等背后领域知识比较庞大的概念。
上面3点也是耗时比较多,难于精通的点,如果有预习会更容易理解。
1~3章,Occupancy Networks从基础到落地
4~6章,
Occupancy
Networks
从优化到
前沿
课程的T型结构

主要内容
1 OCCUPANCY NETWORKS优化方向
2 OCCUPANCY NETWORKS细分领域
3 代码实战

基于NeRF的
Occupancy
01

Radiance field和Occupancy
自动驾驶之心
nerf用于Occupancy的思想,最早源自于Tesla的AI DAY以及CVPR 2022 workshop

Radiance field和Occupancy
自动驾驶之心NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis是一篇ECCV2020年的文章

Radiance field和Occupancy
自动驾驶之心NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis是一篇ECCV2020年的文章
Radiance Field一词通常与计算机图形学和
计算机视觉中的一些高级技术,如光线
追踪和反射率场渲染等相关联。
在最近的发展中,尤其是在用于3D场景
重建和渲染方面,Radiance Field或Neural
Radiance Fields (NeRF)提供了一种通过深
度学习建模光线在场景中的传播的方法。
NeRF使用一个全连接的神经网络来预测
每个空间位置的光线颜色和密度,然后
利用体积渲染技术得到高质量的3D图像。
这种方法可以创建极其逼真的3D场景,
并被用于虚拟现实、游戏、电影制作等
领域。简单来说,它是一种模拟真实世
界光场并能够产生高度逼真视觉效果的
技术。
如果用Open3D等可视化辐射场,其实就
是(射线上的)一个个3D点。
注意,Radiance field,通过volume rendering技术渲染到
2D之后,可以代表多种语义,比如RGB,深度图,
attention权重等等,并非只能rgb图片。
例如,
LERF: Language Embedded Radiance Fields这篇文章中,给
出了visuall rendering和语义relevancy renderings

Radiance field和Occupancy
自动驾驶之心NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis是一篇ECCV2020年的文章
NeRF是基于立体渲染(Volume rendering)技术来生成2D图像的。

Radiance field和Occupancy
自动驾驶之心NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis是一篇ECCV2020年的文章
NeRF生成高频细节是靠Positional Encoding来实现的。

NeRF监督Occupancy Networks
自动驾驶之心
OccNeRF: Self-Supervised Multi-Camera Occupancy Prediction with Neural Radiance Fields
是
2023年12月14日的一篇新文章,因为应对的是纯视觉的Occupancy任务,更切合主题,所以直接进行讲解。
主要解决的问题:还是3D occupancy任务,解决vision-based system中,3D occupancy的真值生成,仍然需
要依赖LiDAR point clouds,只是在infer的时候不需要
输入和输出:输入是Multi-View Images, 输出是Occupancy预测。
之前的文章为什么没解决这个问题:
• 在vision-based system中,去除LiDAR point clouds的方案,一直是一个比较有吸引力的方向。很显然,
如果有比较好的纯视觉方案,可以用众包的方式,从用户的车辆中直接对场景进行建模。而用户的车
辆所覆盖的区域,和用户经常走的区域,因为是同源的,所以分布是完全一致的。经常走的地方信息
采集的就更精细。这个特性非常方便实际使用。
• 之前的文章也对这个方向上进行过探索,OccNeRF不能说是第一篇把NeRF引入到Occupancy任务当中的
文章,但是它做的比较简洁,可以说是结合了selfocc,renderocc等文章中的关键部分并且有自己的创
新点。

NeRF监督Occupancy Networks
自动驾驶之心
这个问题有什么难点:
有2个难点,
• 一个是纯视觉的occupancy预测,
• 第二个是occupancy的有限范围以及nerf所
考虑的真实场景的unbounded environments
之间的gap
原文:
• to explore self-supervised occupancy
prediction with only image data.
• Different from bounded 3D occupancy labels,
we need to consider unbounded scenes with
raw image supervision.

NeRF监督Occupancy Networks
自动驾驶之心
key idea & contribution:
• 仿照NeRF的一些文章的做法,将坐标分
为inside和outside regions:split the whole
3D space into the inside and outside regions.
The inside one maintains the original
coordinate while the outside one adopts a
contracted coordinate.提出了参数化占据
栅格场(parameterized occupancy fields)
去表示无穷远范围
• 几何监督:Rendering loss中加入时序:To
better leverage temporal cues, we perform
multi-frame photometric constraints.多帧光
度一致性约束(photometric loss)
• 语义监督:semantic occupancy:使用
open-vocabulary segmentation model来生
成语义信息。预训练好的开放词汇分割模
型(open vocabulary semantic
segmentation model)
使用预训练模型来生成语义信息标签

NeRF监督Occupancy Networks
自动驾驶之心
method - overall:
这张图展示了OccNeRF
的pipeline。前面和其
他全监督occupancy方
法一样,利用2D
backbone提取2D
feature并投影到参数化
的三维空间得到volume
feature。之后利用三维
卷积继续提取特征,并
得到semantic和density
两个分支,分别利用体
素渲染得到每个相机下
的深度图和语义图。深
度图利用多帧
photometric loss进行监
督而语义图利用预处理
好的2D语义标签进行
监督。

NeRF监督Occupancy Networks
自动驾驶之心
method - parameterized occupancy fields:
Parameterized Space
参数化占据栅格的提出借鉴了mipNeRF 360和NeRF++中的思想。具体来说,我们将整个三维空间
拆成了两个部分,分别记为内空间(蓝色区域)和外空间(黄色区域)。内空间对应于全监督
方法中所有的占据栅格场,例如±50m的范围,用正常的欧氏空间进行表示。而外空间则用一个
公式将无穷远范围变换到有限范围内的长方体中

NeRF监督Occupancy Networks
自动驾驶之心
method  - parameterized occupancy fields:
参数化占据栅格的提出借鉴了mipNeRF 360和NeRF++中的思想。具体来说,我们将整个三维空间
拆成了两个部分,分别记为内空间(蓝色区域)和外空间(黄色区域)。内空间对应于全监督
方法中所有的占据栅格场,例如±50m的范围,用正常的欧氏空间进行表示。而外空间则用一个
公式将无穷远范围变换到有限范围内的长方体中

NeRF监督Occupancy Networks
自动驾驶之心
method - multi frame photometric loss:
其实最直接的对预测的occupancy进行自监督学习的方式是NeRF原始的方式,即用渲染得到的
RGB图片与训练图片之间计算loss。但不幸的,通过实验我们发现这种朴素的方式效果并不好,
可能是因为训练视角太少,并且大范围室外场景本身也对NeRF不友好。而自监督深度估计是比
较成熟的技术,可以很好的学出geometry信息。
为了得到每一视角下的深度图,我们需要体素渲染(volume rendering)。NeRF中的采样方式是
在欧式三维空间中的一条射线上均匀采样。但这种方式显然在我们的方法中不适用,在相机位
置距离坐标系原点比较近的假设下,我们首先在参数化空间中进行均匀采样。我们固定了采样
距离,由于内外空间边界处是各向异性的,所以每条射线上的采样点数都不同。最后我们再将
这些采样点反变换到原始欧氏空间得到真实的采样距离,从而计算深度值。

NeRF监督Occupancy Networks
自动驾驶之心
method - open-vocabulary segmentation model:
使用Grounded-SAM去生成2D语义标签。但Grounded-
SAM生成的结果也并不是完美无缺的,其实是有很多
瑕疵的。为了提升标签的质量,我们使用了三种策略
去优化提示词:
1. 同义词替换,例如将car替换成sedan使得模型可以
更好和truck,bus区分。
2.将比较大或者比较模糊的类进行细分,例如将
manmade拆分成building,billboard,bridge几个类别。
3.增加近似类,例如增加bicyclist提升bicycle的检测精
度。为了保证分割结果的连续性,我们使用Grounding
DINO的logits而不是SAM的logits去决定每个像素的
label。我们最后得到的标签并不是完全稠密的,有一
些uncertain类别,这些地方的像素我们不进行监督。

NeRF监督Occupancy Networks
自动驾驶之心
Experiments and Ablations:
作者对比了nuScenes数据集上,自监督多相机深度估计的结果。
可以看到,OccNeRF相比与其他方案具有明显的优势。

NeRF监督Occupancy Networks
自动驾驶之心
Experiments and Ablations:
在3D occupancy实测的任务上,作者去掉了open-vocabulary models中没有的other类别。可以看
到OccNeRF在自监督任务中

NeRF监督Occupancy Networks
自动驾驶之心
Experiments and Ablations:
Depth 表示时序上的光度误差约束
Multi表示多相机约束
2个都使用时候效果最好
CC表示使用contracted coordinates截断坐标
Resample表示作者提出的

NeRF监督Occupancy Networks
自动驾驶之心
Experiments and Ablations:
作者展示了使用Unbounded environments
情况下,可以在远景的天空等地方取得
更精细的深度估计的效果

NeRF监督Occupancy Networks
自动驾驶之心
Experiments and Ablations:
SAM logits存在noisy和discontinuous的问
题,
而category names则依赖open-vocabulary
model,因为原始的类别描述并不够fine-
grained
最终作者的方案取得了比较好的mIoU效
果。

<!-- course-full-migration:autodrive:Occupancy从入门到精通全栈课程-2c991ab1 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230910-Occupancy从入门到精通全栈课程 · 第六章-part2

OCCUPPANCY NETWORKS
第六章:占用网络前沿探索
主  讲:思凯 (Mousketai)

公众号
B站
知识星球
视频号

课程大纲回顾
自动驾驶之心
课程采用T型结构,横向注重基础,纵向注重深度:
第1~3部分注重Occupancy Networks的理论基础和完整
实践,让学员快速打通由初识到训练到应用的全链路;
第4部分进阶,深入理解多传感器前融合在Occupancy的
应用;
第5部分进阶,深入理解Occupancy的细分领域及优化和
改进方向;
第6部分前沿探索,探讨Occupancy的交叉领域和发展方
向
课程全部资料来自公开内容的重构。
在第一章/第二章/第三章中,大家已经完整了解了
Occupancy的数据结构,评测指标,网络结构,训练过
程以及可视化效果,及具体应用。本节课程是第四章,
主要讲解多传感器和占用网络模型。

学员预习/复习指引
自动驾驶之心
为了方便一些希望预习/复习的朋友,这里提出一些方案:
1~3章,是打基础的部分:
• Occupancy Networks和Occupancy Flow的原始论文
• 《概率机器人》中的gridmap部分
• 3D视觉中的坐标系转换
上面3点是需要耗时比较多,大家不一定能在课程上100%理解的部分。
其他容易理解的部分就不在此赘述。
4~6章,是从优化到前沿的部分:
• Lidar,RGB相机,Radar,超声波的传感器基本信息
• 占用网络的细节,多看论文和读代码,思考其中的motivation和优
化方案,以及针对它提出的问题,这篇论文做到了什么程度,上限
在哪里。
• NeRF,WorldModel等背后领域知识比较庞大的概念。
上面3点也是耗时比较多,难于精通的点,如果有预习会更容易理解。
1~3章,Occupancy Networks从基础到落地
4~6章,
Occupancy
Networks
从优化到
前沿
课程的T型结构

主要内容
1 OCCUPANCY NETWORKS优化方向
2 OCCUPANCY NETWORKS细分领域
3 代码实战

Occupancy
networks 和自动驾
驶前沿
02

Occupancy Networks和自动驾驶前沿
自动驾驶之心
领域背景:
• 自动驾驶的前沿方向在2022年末已经初有端倪,在2023年其重点方向基本已经形成业内共识,在2024
年已经成为各家自动驾驶公司必须要落地或者至少预研的事情。
• 具体来说就是端到端自动驾驶和World Models这2个方向。
• 端到端自动驾驶从2022年的争相研究,到2023年UniAD的提出,再到Tesla的FSD v12向部分非员工的推
送,可以说已经走出了实验室并且成为落地的重点方向。
• World Models则目前仍处于实验室阶段,因为其终极目标比较高,是让智能体具备一定的预测环境如
何响应其行为的能力。视觉生成式大模型的研究,比如Wayve在CVPR2023的workshop上展示的GAIA-1,
给World Models提供了新的研究热点和实现方向。因为World Models相关研究的潜在应用范围不止限于
自动驾驶行业,所以对大家拓宽职业道路非常有帮助。
本课程6.2节的重点方向:
• 结合本课程价值点,挖掘Occupancy Networks对于自动驾驶前沿的潜在方法和应用
• 希望本节课程能够给大家带来启发,帮助大家一是至少对自动驾驶产业发展和落地的timing有所认识,
二是有可能的话形成对端到端自动驾驶/world models领域深入且独特的理解。

Occupancy Networks和自动驾驶前沿
自动驾驶之心
基本概念 典型案例 定义
端到端自动驾驶 上海AILab的
UniAD,
鉴智机器人的
GraphAD
端到端自动驾驶是一个使用深度学习直接从输入传感器数据(如相
机、雷达和激光雷达)到控制命令(如转向、加速和制动)映射的
自动驾驶系统设计方法。这种方法尝试通过一个单一的复杂网络
(通常是一个深度神经网络)学习整个驾驶任务,而不是将驾驶任
务分解为不同的子任务(检测、规划、控制等)。
World Models Wayve在
CVPR2023的
workshop上展
示的GAIA-1
世界模型(World models)在自动驾驶的上下文中,指的是车辆试图
构建其周围环境的内部模型。它使用来自车辆传感器的数据来理解
和预测环境中其他参与者的行为,以及路况的变化。这些模型试图
捕捉环境的复杂动态,以便可以在不确定的、实时的情况下做出合
适的决策。
Foundation Models OpenAI的
chatGPT
Foundation model特指被大量数据预训练,且能在很多不同任务上进
行微调的模型。它们通常是大型的深度学习模型,例如GPT-3或BERT,
它们在NLP(自然语言处理)任务中非常受欢迎。Foundation model
因为其广泛的适用性和强大的泛化能力而受到关注。这类模型训练
成本很高,但一旦训练完成,可以适用于多种不同的下游任务。
LLM(Large Language Models)是foundation models的一个子集。

Occupancy Networks和自动驾驶前沿 - 本节课程大纲细化
自动驾驶之心
• World models
• End2End Autonomous
driving
• Foundation models
的
业界趋势/学界发展/整
体理解 • End2End Autonomous
driving的发展关键节
点详解
• World models的发展
关键节点详解
• World models
• End2End Autonomous
driving
中的
Occupancy
入门 熟悉 洞察

Occupancy Networks和自动驾驶前沿-整体理解
自动驾驶之心
成功的关键(个人观点)
• 目前端到端自动驾驶,是介于基于规则的自动驾驶系统和最新提出的基于LLM的自动驾驶系统之间的
一条比较可行的路径。至少Tesla FSD V12 Beta向非员工的推送已经说明了这一点。
• 端到端自动驾驶的初步成功,根本上来说是可微分训练的成功,是把深度学习端到端/可微分应用于自
动驾驶任务这个想法的比较成功的学术探索/工程实践。感知的Occupancy,和可微分PNC的提出,都是
其中的重要部分。
• 目前理论上暂时看不到阻碍端到端自动驾驶成功的因素:
• 一方面因为自动驾驶车辆最后是否碰撞,有着明确的物理边界。路测所导致的case,全部可以记
录并且仿真回测
• 另一方面,端到端可微分的网络,其感知,预测,控制等等步骤,全部可以去进行单独的loss监督,
其特征图和badcase,也可以根据最终端到端的case进行分解和归因,并不会被可解释性问题困扰
其实际实现。
• 目前World Models的火热,主要来源于2点:
• 一个是自动驾驶本身的场景是一个World Models落地的理想场景,原因在于该场景非常简单:自动
驾驶车辆在机器人领域属于移动机器人,相比于人形机器人和其他特种机器人其运动学和动力学
模型还是非常简单的;
• 另外一个是Foundation Models的研究范式,基于多模态,生成式AI和大模型的范式(GPT等工作),
给World Models引入了新的探索方向。因为World Models核心的“预测环境如何响应其行为的能力”
和生成式模型紧密相关。

Occupancy Networks和自动驾驶前沿-业界趋势-World Models
自动驾驶之心
目前公开资料中比较明确有系统的World models解决方案的有Tesla,Wayve,Waabi,GigaAI/清华等。
Tesla的World Models可以看其CVPR2023的workshop(在~16min的地方):
https://www.bilibili.com/video/BV1ku4y1S7vX/?spm_id_from=333.337.search-
card.all.click&vd_source=d6d6ea7ba1c278beee4666839c7edd99

Occupancy Networks和自动驾驶前沿-业界趋势-World Models
自动驾驶之心
目前公开资料中比较明确有系统的World models解决方案的有Tesla,Wayve,Waabi,GigaAI/清华。
Tesla的World Models可以看其CVPR2023的workshop(在~16min的地方):
https://www.bilibili.com/video/BV1ku4y1S7vX/?spm_id_from=333.337.search-
card.all.click&vd_source=d6d6ea7ba1c278beee4666839c7edd99
Prompt功能,指定一条新的
行驶路径来获取传感器输入。
这点可以明确看出,Tesla使
用了生成式模型的技术。

Occupancy Networks和自动驾驶前沿-业界趋势-World Models
自动驾驶之心
目前公开资料中比较明确有系统的World models解决方案的有Tesla,Wayve,Waabi,GigaAI/清华。
Tesla的World Models可以看其CVPR2023的workshop(在~16min的地方):
https://www.bilibili.com/video/BV1ku4y1S7vX/?spm_id_from=333.337.search-
card.all.click&vd_source=d6d6ea7ba1c278beee4666839c7edd99
训练的2D domain不止局限于
2D feature,同时也用于
Semantic spaces

Occupancy Networks和自动驾驶前沿-业界趋势-World Models
自动驾驶之心
目前公开资料中比较明确有系统的World models解决方案的有Tesla,Wayve,Waabi,GigaAI/清华。
Tesla的World Models可以看其CVPR2023的workshop(在~16min的地方):
https://www.bilibili.com/video/BV1ku4y1S7vX/?spm_id_from=333.337.search-
card.all.click&vd_source=d6d6ea7ba1c278beee4666839c7edd99
Tesla的演讲者举了个例子,
现有论文中的occupancy和
occupancy flow等等方法,在
面对烟雾场景的时候,空间
中会有占用信息而不是通过
的信息。这是一个典型的需
要泛化的场景。Tesla通过多
样化的数据,来保证类似这
样的场景可以顺利解决,像
人一样快速安全地驾驶,并
应用于世界各地。(细节没
说)

Occupancy Networks和自动驾驶前沿-业界趋势-World Models
自动驾驶之心
目前公开资料中比较明确有系统的World models解决方案的有Tesla,Wayve,Waabi,GigaAI/清华。
Tesla的World Models可以看其CVPR2023的workshop(在~16min的地方):
https://www.bilibili.com/video/BV1ku4y1S7vX/?spm_id_from=333.337.search-
card.all.click&vd_source=d6d6ea7ba1c278beee4666839c7edd99
即使我们把Agent从自动驾驶
汽车换成人形机器人等,
World Models的方案依然是
非常有效的。
tesla.com/AI

Occupancy Networks和自动驾驶前沿-业界趋势-World Models
自动驾驶之心
目前公开资料中比较明确有系统的World models解决方案的有Tesla,Wayve,Waabi,GigaAI/清华。
Wayve的World Models是GAIA-1,还有基于大语言模型的LINGO-1。可以看:
GAIA-1:
GAIA-1(“Generative AI for Autonomy”),这是一种生成世界模型,利用视频、文本和动作输入生成
真实的驾驶场景,同时对自车行为和场景特征提供精细控制。其方法将输入映射到离散token,并预测
序列中的下一个token,将世界建模视为一个无监督序列建模问题。该模型的涌现特性包括学习高级结
构和场景动力学、上下文意识、泛化和对场景3-D几何的理解。GAIA-1的学习表达捕捉了对未来事件的
期望,再加上其生成真实样本的能力,为自主驾驶领域的创新提供了新的可能性,从而增强和加速了
自动驾驶技术的训练。
LINGO-1:
LINGO-1 创建了一个可扩展且多样化的数据集,其中包含在英国各地收集的图像、语言和动作数据。
驾驶人员通过语音的方式描述当前的行驶情况
因前车减速或红绿灯变化/改变车道/加速到极限速度/观察到他方车辆驶上道路或停在十字路口/接近
危险,例如环岛和让路标志/停放的汽车、交通信号灯或学校/其他交通参与者正在采取的行动,例如
改变车道或超越停放的车辆/在斑马线等待或在自行车道上从汽车后面过来的骑自行车者和行人。
这些短语,车载设备采集的图像和驾驶动作在同步采集,丰富的视觉-语言-动作数据集用于训练不同
任务的模型。

Occupancy Networks和自动驾驶前沿-业界趋势-World Models
自动驾驶之心
目前公开资料中比较明确有系统的World models解决方案的有Tesla,Wayve,Waabi,GigaAI/清华。
GAIA-1可以生成不同天
气和光照效果的场景

Occupancy Networks和自动驾驶前沿-业界趋势-World Models
自动驾驶之心
目前公开资料中比较明确有系统的World models解决方案的有Tesla,Wayve,Waabi,GigaAI/清华。
GAIA-1能够预测未来几
分钟的视频。
可以看到,GAIA-1在给
定一段视频后,具有生
成不同场景的后续视频
的能力。
比如有的场景,进行了
拐弯;有的场景,会被
行人阻挡然后有所停顿。

Occupancy Networks和自动驾驶前沿-业界趋势-World Models
自动驾驶之心
目前公开资料中比较明确有系统的World models解决方案的有Tesla,Wayve,Waabi,GigaAI/清华。
GAIA-1能够使用Video +
text prompt,来仿真一
些比较特殊的case。
• 例如公交车离的很近
的情况
• 例如白天变成黑夜,
天空会变暗,车等会
打开
• 车辆撞上马路边缘

Occupancy Networks和自动驾驶前沿-业界趋势-World Models
自动驾驶之心
目前公开资料中比较明确有系统的World models解决方案的有Tesla,Wayve,Waabi,GigaAI/清华。
Wayve的World Models是GAIA-1,还有基于大语言模型的LINGO-1。可以看:
LINGO-1:
LINGO-1更多的是沿
着LLM的思路,实现
VLAM,即视觉-语言
-动作模型。
• 使用语言来解释
驾驶场景中的因
果关系,可以实
现更快的训练和
并迁移到新环境。
• 帮助提高驾驶模
型的推理和决策
能力
• 让用户更信任

Occupancy Networks和自动驾驶前沿-业界趋势-World Models
自动驾驶之心
目前公开资料中比较明确有系统的World models解决方案的有Tesla,Wayve,Waabi,GigaAI/清华。
Waabi的World Models
是Waabi World,基于
CVPR2023的UniSim,
2024的Learning
Unsupervised World
Models For
Autonomous Driving
Via Discrete Diffusion
等后续的一系列论文。
可见其已经从neural
simulator和基于
diffusion的生成式模型
等方面来攻坚World
Models这一领域。

Occupancy Networks和自动驾驶前沿-业界趋势-World Models
自动驾驶之心
目前公开资料中比较明确有系统的World models解决方案的有Tesla,Wayve,Waabi,GigaAI/清华。
GigaAI的World Models是DriveDreamer,其特点是扩散模型的引入,让世界模型中的环境表征更强。
• DriveDreamer展示了
对自动驾驶场景的全
面理解。它擅长可连
续驾驶视频生成、与
文本提示和结构化交
通限制无缝对齐。
• DriveDreamer还可以
与驾驶场景进行交互,
并根据输入的驾驶动
作预测不同的未来驾
驶视频。
• 此外,DriveDreamer
扩展了其实用性,以
预测未来的驾驶行为。

Occupancy Networks和自动驾驶前沿-学界发展-World Models
自动驾驶之心
DriveDreamer
LINGO-1
GAIA-1
UniSIM
SEM2
World Models
2018                2019                2020                2021                2022                2023                2024
FIERY
MILE
OccWorld
ADriver-I
Driving into the Future
MUVO
Learning
Unsupervised
World Models
For Autonomous
Driving Via
Discrete
Diffusion
可以很明显的看到,2021年后,World Models的概念逐步进
入自动驾驶领域;2023年及以后,迎来了大爆发。
考虑到滞后性,2022年许多World Models的相关工作已经在
做了,这和业界发展的时间基本一致。

Occupancy Networks和自动驾驶前沿 - 本节课程大纲细化
自动驾驶之心
• World models
• End2End
Autonomous
driving
• Foundation models
的
业界趋势/学界发展/整
体理解
• End2End Autonomous
driving的发展关键节
点详解
• World models的发展
关键节点详解
• World models
• End2End Autonomous
driving
中的
Occupancy
入门 熟悉 洞察

Occupancy Networks和自动驾驶前沿-业界趋势-端到端自动驾驶
自动驾驶之心
目前公开资料中,比较明确有系统的端到端自动驾驶解决方案的有国外的NVIDIA,Tesla等,以及国内的鉴智
机器人,毫末智行等。其他自动驾驶公司和汽车企业也正在紧密规划这一方面。
Tesla的端到端自动驾驶就是其FSD V12 beta,2023年早期就已经向员工推送,
今年已经向部分非员工推送。可以说走在了落地中。
• 特斯拉FSD将迎来重磅级更新!马斯克现场直播演示第一个端到端AI自动驾
驶系统FSD V12测试版,引百万网友围观。
• 当地时间2023年8月26日,马斯克亲自上线开启了一场FSD Beta V12试驾直
播,引百万人现场围观。
• 据称,FSD Beta V12是有史以来第一个端到端AI自动驾驶系统(Full AI End-
to-End),是特斯拉最重要的一次升级。
• 直播45分钟,FSD Beta V12系统在行驶全程进展非常顺利,能够轻松绕过障
碍物,识别道路各种标志。
• 马斯克激动地表示:V12系统从头到尾都是通过AI实现。我们没有编程,没
有程序员写一行代码来识别道路、行人等,全部交给了神经网络。
• 具体来说,V12的C++代码控制减少了10倍,从2万多行减少到2千行。
• 独特的地方在于,特斯拉99%的决策都交给神经网络给出,视觉输入,控
制输出,就像人类大脑一样。
• 另外,它所拥有的超强能力,是经过巨量的「视频数据」、1万个H100加
持下完成的。
• 不过,直播中,V12出现仅有一次的小失误,试图闯过红灯,让人类去主动
干预。马斯克现场来了个紧急刹车。

Occupancy Networks和自动驾驶前沿-业界趋势-端到端自动驾驶
自动驾驶之心
目前公开资料中,比较明确有系统的端到端自动驾驶解决方案的有国外的NVIDIA,Tesla等,以及国内的鉴智
机器人,毫末智行等。其他自动驾驶公司和汽车企业也正在紧密规划这一方面。
Tesla的端到端自动驾驶就是其FSD V12 beta,2023年早期就已经向员工推送,今年已经向部分非员工推
送。可以说走在了落地中。
FSD v11 beta -> FSD v12 beta:与 FSD Beta v11 相比,v12 的绕行速度提升明显,面对停在路上的同一辆
车,v12 的绕行动作完全可以媲美人类驾驶员,v11 则被「困」在马路中间,驾驶员不得不踩上一脚油
门,帮助车辆通过。
下雨的黑夜,窄路会车
无保护左转

Occupancy Networks和自动驾驶前沿-业界趋势-端到端自动驾驶
自动驾驶之心
目前公开资料中,比较明确有系统的端到端自动驾驶解决方案的有国外的NVIDIA,Tesla等,以及国内的鉴智
机器人,毫末智行等。其他自动驾驶公司和汽车企业也正在紧密规划这一方面。
Tesla的端到端自动驾驶就是其FSD V12 beta,2023年早期就已经向员工推送,今年已经向部分非员工推
送。可以说走在了落地中。

Occupancy Networks和自动驾驶前沿-业界趋势-端到端自动驾驶
自动驾驶之心
目前公开资料中,比较明确有系统的端到端自动驾驶解决方案的有国外的NVIDIA,Tesla等,以及国内的鉴智
机器人,毫末智行等。其他自动驾驶公司和汽车企业也正在紧密规划这一方面。
毫末智行的端到端自动驾驶是DriveGPT。

Occupancy Networks和自动驾驶前沿-业界趋势-端到端自动驾驶
自动驾驶之心
目前公开资料中,比较明确有系统的端到端自动驾驶解决方案的有国外的NVIDIA,Tesla等,以及国内的鉴智
机器人,毫末智行等。其他自动驾驶公司和汽车企业也正在紧密规划这一方面。
毫末智行的端到端自动驾驶是DriveGPT。

Occupancy Networks和自动驾驶前沿-业界趋势-端到端自动驾驶
自动驾驶之心
目前公开资料中,比较明确有系统的端到端自动驾驶解决方案的有国外的NVIDIA,Tesla等,以及国内的鉴智
机器人,毫末智行等。其他自动驾驶公司和汽车企业也正在紧密规划这一方面。
毫末智行的端到端自动驾驶是DriveGPT。
• 通过大模型的有效表征,数据具备了可被编辑能力。例如,采集到的原始视频中,没有车辆障碍物,
但通过DriveGPT可以将对它们进行粘贴、剪辑、随意旋转,再放进视频当中,从而获得新的仿真合成
数据。
• 除了感知领域的应用,在智能驾驶决策和规划上,大模型在应用中也发挥了很大的价值和作用,
DriveGPT使用人驾的用户数据,持续地迭代和学习更好的驾驶行为和决策。
• 另外,毫末的DriveGPT不仅能够完成轨迹预测、图片合成类的辅助工作,还具备智能的决策能力。潘
兴博士表示,“DriveGPT具备输入一段视频可以去预测未来轨迹以及回答驾驶决策过程中问题的能力,
可以给出可解释性的决策。”
可见,虽然DriveGPT更像是一个World Models,但是它已经和自动驾驶领域深度绑定,具备实现端到端自
动驾驶的潜力。目前暂无更近一部的资料表明毫末智行在端到端自动驾驶上的进展。

Occupancy Networks和自动驾驶前沿-业界趋势-端到端自动驾驶
自动驾驶之心
目前公开资料中,比较明确有系统的端到端自动驾驶解决方案的有国外的NVIDIA,Tesla等,以及国内的鉴智
机器人,毫末智行等。其他自动驾驶公司和汽车企业也正在紧密规划这一方面。
鉴智机器人(PhiGentRobotics)的端到端自动驾驶GraphAD在其公众号也有透露。

Occupancy Networks和自动驾驶前沿-业界趋势-端到端自动驾驶
自动驾驶之心
目前公开资料中,比较明确有系统的端到端自动驾驶解决方案的有国外的NVIDIA,Tesla等,以及国内的鉴智
机器人,毫末智行等。其他自动驾驶公司和汽车企业也正在紧密规划这一方面。
鉴智机器人(PhiGentRobotics)的端到端自动驾驶GraphAD在其公众号也有透露。
• PhiAD采用了感知决策统一,时空联合建模的端到端网络架构,并针对已有端到端框架的问题做了大
量创新。现有的端到端框架存在若干问题:场景建模与交互全部依赖隐式学习,结构化先验信息表
达不充分,使得算法复杂度高,并且Attention交互带来的性能提升也相对有限。PhiAD提出了一种基
于Scene-Graph的结构化建模方式,将自车、障碍物、矢量地图等驾驶元素组织为图网络上的节点,
并通过动态的局部图对其进行连接,从而实现更加有效的信息传递。在主流公开数据集上,PhiAD各
项核心指标均达到领域最佳性能,尤其路径规划与避障效果远超此前最佳方案。其中,规划碰撞率
较此前SOTA降低近60%,规划误差降低超50%,车道线预测准确率提升25%。效果优化的具体细节将
于近期发布的论文中公开。
• 同时,为了满足自动驾驶实时性要求,实现实车部署和应用,PhiAD做了大量的模型压缩和工程优化
工作。PhiAD将云端大模型通过蒸馏的方式,迁移到更加轻量化的车端模型。通过软硬一体协同优化,
PhiAD能够在当前主流域控平台上达到20+fps的运行速度,单帧计算时延小于80ms,而CPU资源占用
不到2个核。极致的算法和算力协同优化,是实现端到端模型实车应用的必要前提。

Occupancy Networks和自动驾驶前沿-业界趋势-端到端自动驾驶
自动驾驶之心
目前公开资料中,比较明确有系统的端到端自动驾驶解决方案的有国外的NVIDIA,Tesla等,以及国内的鉴智
机器人,毫末智行等。其他自动驾驶公司和汽车企业也正在紧密规划这一方面。
鉴智机器人(PhiGentRobotics)的端到端自动驾驶GraphAD在其公众号也有透露。

Occupancy Networks和自动驾驶前沿-业界趋势-端到端自动驾驶
自动驾驶之心
目前公开资料中,比较明确有系统的端到端自动驾驶解决方案的有国外的NVIDIA,Tesla等,以及国内的鉴智
机器人,毫末智行等。其他自动驾驶公司和汽车企业也正在紧密规划这一方面。
鉴智机器人(PhiGentRobotics)的端到端自动驾驶GraphAD在其公众号也有透露。
鉴智机器人联合创始人&CTO都大龙博士表示,正如过去两年,自动驾驶感知范式由后融合后处理的AI+规
则方法升级为端到端的BEV&Occupancy 4D感知范式,当前自动驾驶的感知决策一体化范式面临着进一步升
级,这既受到生成式大模型技术的创新驱动,又是城区点对点自动驾驶复杂场景的需求使然。鉴智在生成
式大模型应用于自动驾驶端到端自动驾驶方面,正在开展一系列工作:
一是,将LLM的common sense、事实性知识以及因果推理能力引入自动驾驶,将LLM与自动驾驶模型在语
义空间进行对齐。一个很直接的示例是,仅仅端到端的决策与规划训练,并不能本质解决因果关系和相关
关系的混淆问题,比如自车是因为红灯停还是因为旁边车道的他车刹停。
二是,通过AIGC和NeRF生成真实数据、构建逼真的4D环境,以解决数据生产效率问题,并一定程度实现闭
环仿真。该方案已在实际工作中取得显著效果。
三是,World model,通过大规模数据自监督训练得到的世界模型,将在基于模型的模仿学习、强化学习,
以及决策规划等认知问题的闭环评价方面发挥作用。

Occupancy Networks和自动驾驶前沿-学界发展-端到端自动驾驶
自动驾驶之心
2016            2017            2018            2019            2020            2021            2022            2023            2024
UniAD
(CVPR2023)
ST-P3
(ECCV2022)
LAV
(CVPR2022)
TCP
(NeurIPS2022)
NEAT
(ICCV2021)
End to End
Learning for Self-
Driving Cars
2016年,Nvidia的DAVE-2将CNN和GPU引入端到端自动驾驶,开启了自动驾驶一个全新的时代。
2022年末,UniAD获得CVPR2023 best paper之一,是业界首个具备全栈关键任务的端到端自动驾驶模型。
DriveGPT4
(ICLR2024
openreview)
ThinkTwice
(CVPR2023)

Occupancy Networks和自动驾驶前沿 - 本节课程大纲细化
自动驾驶之心
• World models
• End2End Autonomous
driving
• Foundation
models
的
业界趋势/学界发展/整
体理解 • End2End Autonomous driving的发展关键节
点详解
• World models的发展
关键节点详解
• World models
• End2End Autonomous
driving
中的
Occupancy
入门 熟悉 洞察

Occupancy Networks和自动驾驶前沿-业界趋势-Foundation Models
自动驾驶之心
• OpenAI 所代表的LLM是
Foundation Models的最成
功的应用。
• 从LM发展到LLM有一个过
程,ChatGPT(GPT3.5)可以
认为是典型的LLM
• 与早期的BERT模型类似,
ChatGPT或GPT-3.5都是根
据输入语句,根据语言/
语料概率来自动生成回答
的每一个字(词语)。从
数学或从机器学习的角度
来看,语言模型是对词语
序列的概率相关性分布的
建模,即利用已经说过的
语句(语句可以视为数学
中的向量)作为输入条件,
预测下一个时刻不同语句
甚至语言集合出现的概率
分布。

Occupancy Networks和自动驾驶前沿-业界趋势-Foundation Models
自动驾驶之心 38
What:
语言模型 (LM) 是描述自然语言概率分布的模型。
How:
LM 旨在对单词序列的生成可能性进行建模,以便预测未来(或缺失)token
(文本中的最小单位)的概率。
History:
• 基于统计学习方法的统计语言模型(马尔可夫假设构建词预测模型)
• 基于神经网络构建的神经网络语言模型(RNN,LSTM,GRU)
• 预训练语言模型大部分基于transformer架构,先在原始语料上进行预训练,然后进
行fine-tune以适用不同的下游任务(BERT,GPT-2和BART)
• 模型容量提高的大语言模型,LLM 的一个显著应用是 ChatGPT
LLM能力:
• In-context learning. Instruction following. Step-by-step reasoning。

Occupancy Networks和自动驾驶前沿-业界趋势-Foundation Models
自动驾驶之心
GPT1是和BERT同时期
的作品

Occupancy Networks和自动驾驶前沿-业界趋势-Foundation Models
自动驾驶之心
视觉Foundation Models的几种范式

Occupancy Networks和自动驾驶前沿-学界发展-Foundation Models
自动驾驶之心
On the Opportunities
and Risks of
Foundation Models
InstructGPT
DriveGPT4
Driving with LLMS
2018                2019                2020                2021                2022                2023                2024
BERT
RoBERTa
GPT-2
BigBiGAN
DeepCluster
RotNet
UNITER
GPT-3
MoCo
SimCLR
BEiT
MAEBART
GPT4
ChatGPT
ViT CLIP BLIP
MetaLM
Flamingo
stable
diffussion
BLIP-2
InstructBLIP
LLaVA
MiniGPT-4
虽然GPT3.5开始,才取得了巨大的成功并进入公众视野。但是NLP上的
Foundation Models一直在稳步发展。基于视觉的基础模型,也在GPT推出后有
了很大进步。

Occupancy Networks和自动驾驶前沿-学界发展-Foundation Models
自动驾驶之心

Occupancy Networks和自动驾驶前沿-整体理解-总结
自动驾驶之心
当下自动驾驶领域中World Models的目标还不是非常清晰。如前面所述,基于生成式AI/多模态/大模型这几
个Foundation Models带来的启发,以及自动驾驶领域的场景,其目的总结可能有这样几个:
• 一、做虚拟场景的仿真、测试、以及可视化,
• 二、通过场景数据的生成进行模型的训练以及自监督学习,
• 三、通过模拟仿真器来进行强化学习,训练规控策略。
• 四、当车辆进入未知或者变化快速的环境时,通过一定的涌现能力更好地理解和适应新的驾驶情况。
• 五、实际使用中预测未来事件,进行实时策略支持,
• 六、结合语言大模型的能力,通过全新的语言交互模式,例如利用视频、文本和动作等抽象的输入方式
生成真实的驾驶场景,灵活的文本场景编辑和场景修改能力。
总结:场景生成,预测。
当下自动驾驶领域中端到端自动驾驶的目标是非常清晰的。如前面所述,
• 端到端自动驾驶是一个使用深度学习直接从输入传感器数据(如相机、雷达和激光雷达)到控制命令
(如转向、加速和制动)映射的自动驾驶系统设计方法。这种方法尝试通过一个单一的复杂网络(通常
是一个深度神经网络)学习整个驾驶任务,而不是将驾驶任务分解为不同的子任务(检测、规划、控制
等)。
• 使用端到端自动驾驶后,代码量会大为减少,主要变成数据驱动的范式。

Occupancy Networks和自动驾驶前沿 - 本节课程大纲细化
自动驾驶之心
• World models
• End2End Autonomous
driving
• Foundation models
的
业界趋势/学界发展/整
体理解 • End2End Autonomous
driving的发展关键节
点详解
• World models的发展
关键节点详解
• World models
• End2End Autonomous
driving
中的
Occupancy
入门 熟悉 洞察

Occupancy Networks和自动驾驶前沿 - World Models论文
自动驾驶之心
DriveDreamer
World Models在自动驾驶领域的发展目前有1~2年左右的时间,论文集中出现也就几个月,还不算太长,大家把握
下最新的论文即可。这里选了DriveDreamer来讲解。DriveDreamer(2023年11月)是比GAIA-1(2023年9月)晚2个
月的工作,其aim比较相似。
主要解决的问题:establish world model from real world scenarios
输入和输出:
输入一段视频,text和action等,输出未来的驾驶视频和驾驶动作
之前的文章为什么没解决:
• 在GAIA-1和DriveDreamer之前,video prediction可以基本完成pixel-level的预测工作。但是由于没有从World model
的角度来思考和实现,因此大多数工作受限于对真实世界的理解不充分/先验信息缺乏,从而在video predition任
务的巨大搜索空间中很难使用深度学习做出很好的效果。
• ISO-Dream,MILE,SEM-2等方法,尝试使用动态特征解耦,BEV视角等方案来降低学习难度,但依然是在仿真
空间中
• 当然,它们在研究目标和方法上存在差异。GAIA-1的主要目标是生成高质量的驾驶场景视频,强调了对驾驶环
境的理解和生成能力。它利用大规模数据进行训练,生成连贯的场景,包括车辆、行人、交通信号灯等元素的
合理交互。相较而言,DriveDreamer 更侧重于生成驾驶策略,它不仅可以生成驾驶场景,还能生成未来驾驶动
作,更具决策性。

Occupancy Networks和自动驾驶前沿 - World Models论文
自动驾驶之心
这个问题有什么难点,理论上的或者现实上的:
• 面对视频输入这种pixel-level的信息,怎么构建World Models,包括怎么加入先验,哪些是可以学习的,
整个的训练流程是什么等等
• 如果有text,转向等额外信息输入,怎么构建良好的生成式模型,来输出未来的驾驶视频和驾驶动作
key idea:
• Driverdreamer认为在真实驾驶场景中世界模型具有广泛的搜索空间,所以采用一个两阶段的训练策略。
key contribution:
• 将Diffusion Models引入了自动驾驶领域的生成式World Models
• DriveDreamer 采用多个经过设计的子模块组成的两阶段训练策略。第一阶段关注交通结构信息的理解,
第二阶段则侧重于与环境的交互和未来状态的预测,使得模型更全面地理解驾驶世界。
• 将text prompts和action等信息引入World Models,使得在自动场景下可以根据真实数据来预测某个
action下的自动驾驶未来状态

Occupancy Networks和自动驾驶前沿 - World Models论文
自动驾驶之心
method

Occupancy Networks和自动驾驶前沿 - World Models论文
自动驾驶之心
method

Occupancy Networks和自动驾驶前沿 - World Models论文
自动驾驶之心
method

Occupancy Networks和自动驾驶前沿 - World Models论文
自动驾驶之心
method

Occupancy Networks和自动驾驶前沿 - World Models论文
自动驾驶之心
method
DriveDreamer 的设计保证了,它在结
构化交通条件下可以有效的进行可控
生成多样驾驶视频。比如:
• 它能够响应不同的输入动作,实现
对车辆轨迹的精确控制,生成多样
化的驾驶视频。
• 与直接使用视频预测训练方法相比,
该模型对驾驶场景有了更深入的理
解,生成的视频质量更高,包括HD
地图和3D框等元素。
• 它还能够通过调整文本提示引发视
频的变化,例如天气和时间的变化,
展现了其高度的适应性,增强了生
成视频的多样性。
• DriveDreamer 具备适应不同驾驶动
作的能力,使得生成的驾驶视频更
加多样化,能够处理角落案例和长
尾场景。可以看到,这样的展望和
愿景还是非常的强大的。

Occupancy Networks和自动驾驶前沿 - World Models论文
自动驾驶之心
Ablation study

Occupancy Networks和自动驾驶前沿 - World Models论文
自动驾驶之心
Ablation study

Occupancy Networks和自动驾驶前沿 - 本节课程大纲细化
自动驾驶之心
• World models
• End2End Autonomous
driving
• Foundation models
的
业界趋势/学界发展/整
体理解 • End2End Autonomous
driving的发展关键节
点详解
• World models的发展
关键节点详解
• World models
• End2End Autonomous
driving
中的
Occupancy
入门 熟悉 洞察

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
UniAD是端到端自动驾驶的开创性论文,也是CVPR2023的2篇best paper之一。
主要要解决的问题:端到端自动驾驶中,缺乏比较明确的感知/决策/规划一体化方案。这种方案一方面需要可学
习,另一方面复杂度不能太高,需要通过合理的网络结构设计来让从pixel-level的视频中学习的复杂度降低到现有
数据量能学会的程度。
输入和输出:输入是传感器信息,输出是planner的结果。
之前的文章为什么没解决这个问题:
• 自动驾驶是一项高度复杂的技术,需要多个学科领域的知识和技能,包括传感器硬件、机器学习、多模态融
合等内容。自动驾驶还需要适应不同国家与地区的道路规则和交通文化,与其他车辆和行人进行良好的交互,
以实现高度可靠和安全的自动驾驶系统。面对这种复杂的场景,大部分自动驾驶相关的工作都聚焦在具体的
某个模块,关于框架性的研究与思考相对匮乏。
• 虽然以往大多数显式端到端自动驾驶工作都关注了感知、决策和规划三部分,但具体任务存在差异,且没有
框架融合所有的任务。究其原因可能有两方面:
• 一方面受限于对自动驾驶的认识,研究者们没有对任务之间的关联和构建方式研究清楚;
• 另一方面受限于模型的最终效果,或许有人曾经尝试过把全部任务融合,但是效果不佳。

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
这个问题有什么难点:
怎么选择和组合子任务,来达到良好的学习效果

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
key idea:端到端自动驾驶;Transformer模型;planning oriented
key contribution:

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
method

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
method

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
method

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
method

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
method

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
method

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
Ablation Study

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
Ablation Study

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
Ablation Study

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
Ablation Study

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶论文
自动驾驶之心
Ablation Study

Occupancy Networks和自动驾驶前沿 - 本节课程大纲细化
自动驾驶之心
• World models
• End2End Autonomous
driving
• Foundation models
的
业界趋势/学界发展/整
体理解 • End2End Autonomous
driving的发展关键节
点详解
• World models的发展
关键节点详解
• World models
• End2End Autonomous
driving
中的
Occupancy
入门 熟悉 洞察

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶中的Occupancy
自动驾驶之心
在了解了端到端自动驾驶的产
业背景和学术进展之后,结合
本课程的价值点,为大家梳理
了Occupancy在端到端自动驾驶
当中的潜在使用方法。
有关端到端自动驾驶的一些方
案,大家可以参考下CVPR2023
的Autonomous Driving Workshop
的比赛中的Track 4的nuPlan
Planning Challenge。
https://opendrivelab.com/AD23C
hallenge.html#Track4

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶中的Occupancy
自动驾驶之心
在Agent Forecast中进行了速度和
Heading angle的预测,并存储在
Occupancy地图中。
左边的视频,显示了一个无保护左
转的场景。

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶中的Occupancy
自动驾驶之心
在Agent Forecast中进行了速度和
Heading angle的预测,并存储在
Occupancy地图中。

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶中的Occupancy
自动驾驶之心
• 我们通过假设恒定的速度和航向角来预测 8 秒规划范围的动态代理。
• 投影边界框,以及静态障碍物,存储在占用地图中。
• 我们只考虑最近的 50 辆车、25 名行人、10 辆自行车和 50 个静态物体给自
我代理。
• 因此,规划器避免了在靠近大量实体(例如,一群行人)时爆炸式增长的
计算成本。
• 与 IDM 一样,我们添加路线上以红色交通灯为静止物体的交叉路口。

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶中的Occupancy
自动驾驶之心
UniAD中的Occupancy
UniAD中,Occupancy作为一个Planner前的预测结果的表示,包含了Map,Motion等多种信息。
Occupancy在其整体结构中,由于其voxel-level的高分辨率特性,被用作一个比较适用于学习的中间表
示。

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶中的Occupancy
自动驾驶之心
Imitation with Spatial-Temporal Heatmap: 2nd Place Solution for NuPlan Challenge
https://arxiv.org/pdf/2306.15700.pdf
在地平线的方案中,Occupancy也
是作为planner的帮我目标,对于
initial plan进行更新。

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶中的Occupancy
自动驾驶之心
Imitation with Spatial-Temporal Heatmap: 2nd Place Solution for NuPlan Challenge
https://arxiv.org/pdf/2306.15700.pdf

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶中的Occupancy
自动驾驶之心
https://opendrivelab.com/e2ead/AD23Challenge/Track_4_AID.pdf
Nanyang Technological University

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶中的Occupancy
自动驾驶之心

Occupancy Networks和自动驾驶前沿 - 端到端自动驾驶中的Occupancy
自动驾驶之心
总结:
从2023年到现在的工作来看,端到端自动驾驶中,Occupancy的作用主要是精细化的预测。具体来说有以下几
点:
• 全局环境理解:Occupancy grid提供了一个关于车辆周围环境全局的理解,包含了所有潜在障碍物的位置信
息,而不仅仅是几个具体目标的预测轨迹。
• 静态和动态障碍物处理:Occupancy grid能处理静态和动态障碍物,这使得车辆能有效避开一切可能的障碍,
而不是仅关注其他移动物体的预测轨迹。
• 稳健性和鲁棒性:由于提供了整个感知范围内的占用情况,occupancy grid方法在处理传感器遮挡或某一移
动物体轨迹不确定的情况时可以更加稳健。
• 简化决策过程:使用occupancy grid能够简化决策过程,自动驾驶系统直接在网格上进行路径规划,而不需
要依赖于不同物体的复杂运动预测。
• 直观的风险评估:Occupancy grid能够更直观地评估行驶路线上的风险,因为它表示的是环境的实时占用状
态,而不是基于预测可能存在较大不确定性的轨迹。
• 适用性:Occupancy grids可以很好地适用于规模不一、结构复杂的环境,因为它们通过栅格化简化了表示方
式。

<!-- course-full-migration:autodrive:Occupancy数据生成与模型实战教程-d3f3ee25 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240528-Occupancy数据生成与模型实战教程（视频+答疑） · OCC第一章

一. OCC感知算法介绍
主  讲:Kimi, Michael
公众号:自动驾驶之心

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

主要内容
1OCC 感知算法的概念
23D分割与2D分割有什么不同?
3OCC 感知算法数据形式
4OCC开源数据集介绍
5OCC感知方法分类
6OCC感知算法的优劣
7OCC感知算法的应用介绍
8课程框架介绍与配置

OCC 感知算法的概念1.1

OCC感知算法的概念
自动驾驶之心
www.zdjszx.com
p什么是OCC感知?
p对于自车周围三维空间中的任意一点,预测其是否被占有以及占用的种类
p目标类别包括未占用、车、行人、可行驶区域、建筑物等
输入
三维语义占用
- 密集预测
- 涵盖前背景
- 形状敏感
OCC感知
输出

OCC感知算法的概念
自动驾驶之心
www.zdjszx.com
p三维语义占用预测 (3D Semantic
Occupancy Prediction, OCC)
p通常针对于环视相机输入
p代表方法:TPVFormer
p三维场景语义补全 (3D Semantic
Scene Completion, SSC)
p通常针对于点云、单目相机输入
p代表方法:MonoScene
Only RGB Images As Inputs
Vision-based Occupancy Prediction
TPVFormer

3D 分割与 2D 分割有什么不同1.2

3D 分割与 2D 分割有什么不同
自动驾驶之心
www.zdjszx.com
pOCC感知是2D语义分割的3D扩展
p2D语义分割
p输入:2D图片
p输出:每个2D像素的类别
p3D点云分割
p输入:激光雷达点云
p输出:每个3D点的类别
p3D语义占用预测
p输入:激光雷达点云/2D图片
p输出:每个3D体素的类别

3D 分割与 2D 分割有什么不同
自动驾驶之心
www.zdjszx.com
pOCC感知是深度估计的3D扩展
p深度估计
p输入:图片
p输出:每个2D像素的深度
p3D占用预测
p输入:图片
p输出:每个3D体素是否被占有
p3D占用可以被转化为深度
p深度估计只预测了3D占用在相机可
视范围内的表面占用情况

3D 分割与 2D 分割有什么不同
自动驾驶之心
www.zdjszx.com
pOCC感知是BEV感知的3D扩展
p以视觉为中心的自动驾驶发展脉络
p弥补与激光雷达在场景表示上的弱点(提高上限)
p利用大数据训练的神经网络来推理信息(达到上限)
激光雷达优势
非显式三维空间
BEV感知 OCC感知
异形障碍物
深度估计
缺乏深度信息
图片
三维空间建模 细粒度结构深度信息

OCC 感知算法数据形式1.3

OCC感知算法数据形式
自动驾驶之心
www.zdjszx.com
p基于图像的三维语义占用预测 (Vision-Based 3D Semantic Occupancy Prediction)
p优点:视觉信息丰富,低成本
p缺点:缺少深度信息,精度低
p核心挑战:三维结构信息的准确预测

OCC感知算法数据形式
自动驾驶之心
www.zdjszx.com
p基于点云的三维语义占用预测 (Point-Based 3D Semantic Occupancy Prediction)
p优点:定位准确,检测精度高
p缺点:数据稀疏且不规则,缺乏纹理
p核心挑战:点云数据的表示学习

OCC开源数据集介绍1.4

OCC 开源数据集介绍
pSemanticKITTI(http://semantic-kitti.org/index.html)
p19130 / 815 / 3992 samples for train / val/ test @ 2Hz
p目标类别:空(0)、车、行人、自行车等20类
p主要传感器:
p2个RGB相机、2个灰度相机(向前)@ 10Hz
p1个64线激光雷达 @ 10Hz
自动驾驶之心
www.zdjszx.com

OCC 开源数据集介绍
pSemanticKITTI–标注文件 dataset/sequences/xx/voxels/
p范围 [0, -25.6, -2, 51.2, 25.6, 4.4],分辨率 0.2m
pxxxxxx.bin点云的体素化
pxxxxxx.label每个体素的语义标签
pxxxxxx.invalid在视频序列中不可见的体素
pxxxxxx.occluded在当前帧中不可见的体素
p标定文件
pdataset/poses/xx.txt
各帧0号相机坐标系到第一帧0号相机坐标系的变换
pdataset/sequences/xx/calib.txt
Px:0号相机坐标系到x号相机像素坐标系的变换
Tr:LiDAR坐标系到0号相机坐标系的变换
自动驾驶之心
www.zdjszx.com

OCC 开源数据集介绍
pSemanticKITTI–读取OCC标签
p读取xxxxxx.label,包含原始标签,在0-259之间的34个类别
p使用semantic-kitti.yaml中的learning_map进行映射
将0-259映射为0-19的常规标签,0为包括unlabeled在内的空类
p读取xxxxxx.invalid,将invalid体素的标签置为255
监督时和评测时应该忽略invalid体素
自动驾驶之心
www.zdjszx.com

OCC 开源数据集介绍
pOcc3D-nuScenes (CVPR2023-3D-Occupancy-Prediction)
p28130 / 6,019 / 6008 samples for train / val/ test @ 2Hz
p目标类别:其他(0)、车、行人、自行车、空(17)等18类
p主要传感器:
p6个RGB相机 @ 12Hz
p1个32线激光雷达 @ 20Hz
自动驾驶之心
www.zdjszx.com

OCC 开源数据集介绍
pOcc3D-nuScenes –标注文件 data/occ3d/gts/scene-xxxx/sample_token/
p范围 [-40, -40, -1, 40, 40, 5.4],分辨率 0.4m
plabels.npzNpzFile类型的对象,包含:
psemantics 每个体素的语义标签
pmask_camera当前帧中相机不可见体素
pmask_lidar在视频序列中LiDAR不可见的体素
p读取OCC标签
p读取labels.npz中的semantics,包含0-17类
0表示others,1-16类与点云分割相同,17表示空
p读取labels.npz中的mask_camera
测试时要求根据mask_camera忽略部分体素
训练时也可以使用,对性能有很大帮助
自动驾驶之心
www.zdjszx.com

OCC 开源数据集介绍
pOcc3D-nuScenes –标定信息
p所有标定信息均由NuScenes类得到
NuScenes类根据各种token查询json文件
Pickle文件事先完成了这一步
psamples为关键帧:同步,标注
每个sample属于一个scene
sample之间存在若干sweep
p关键标定信息
calibrated_sensor:传感器坐标到ego坐标
ego_pose:当前时刻ego坐标到global坐标
自动驾驶之心
www.zdjszx.com

OCC 开源数据集介绍
p其他OCC开源数据集
pOpenOccupancy
pSurroundOcc
pOcc3D-Waymo
pOpenScene
pSSCBench-KITTI-360/nuScenes/Waymo
自动驾驶之心
www.zdjszx.com

OCC感知方法分类1.5

OCC感知方法分类
自动驾驶之心
www.zdjszx.com
p三维场景表示方法是自动驾驶感知发展的核心推动力

OCC感知方法分类
自动驾驶之心
www.zdjszx.com
p基于体素(Voxel)表示的OCC感知
p特点:为每个体素分配一个特征向量
p不足:计算和空间复杂度与N^3成正比
p优势:对三维空间的描述更精确
SurroundOcc, 图像输入
OpenOccupancy, 点云输入

OCC感知方法分类
自动驾驶之心
www.zdjszx.com
p基于鸟瞰图(BEV)的OCC感知
p特点:用一个特征向量编码整个柱状区域
p不足:对三维空间的描述较粗糙,缺失高度维信息
p优势:计算和空间复杂度仅与N^2成正比
FlashOcc, 图像输入

OCC感知方法分类
自动驾驶之心
www.zdjszx.com
p基于三视图(TPV)的OCC感知
p显式-隐式表示相结合
p结合了显式和隐式表示的优势
p将单平面BEV推广为正交的三个平面
TPV
TPVFormer, 图像输入
PointOcc, 图像输入

OCC感知算法的优劣1.6

OCC感知算法的优劣
自动驾驶之心
www.zdjszx.com
p为什么要做OCC感知?
p未见过的异形障碍物

OCC感知算法的优劣
自动驾驶之心
www.zdjszx.com
p为什么要做OCC感知?
p三维目标检测无法提供对三维场景的全面感知
p描述物体过于粗糙,忽略了物体的几何形状
p三维点云分割只能得到稀疏的场景表示
p仅完成对前景物体的预测,忽略了背景环境信息
输入点云 输入图像 稀疏的场景表示

OCC感知算法的优劣
自动驾驶之心
www.zdjszx.com
p为什么要做OCC感知?
pOCC感知通过对每个体素进行语义标签的预测,生成密集预测的环境表示
p对于物体形状、背景环境、异常障碍等都能进行可靠的表示和识别
三维目标检测& 三维点云分割
三维语义占有预测
密集预测的环境表示使环境感知更加可靠、稳定

OCC感知算法的优劣
自动驾驶之心
www.zdjszx.com
pOCC感知算法的劣势
p计算效率低
p三维场景的稀疏性-OCC感知的稠密性

OCC感知算法的应用介绍1.7

OCC感知算法的应用介绍
自动驾驶之心
www.zdjszx.com
p基于OCC的自动驾驶世界模型OccWorld
p同时建模自车运动和周围环境演化来完成轨迹规划

OCC感知算法的应用介绍
自动驾驶之心
www.zdjszx.com
p各大厂商对OCC感知进行部署
特斯拉
小米
华为

课程框架介绍与配置1.8

课程框架介绍与配置
自动驾驶之心
www.zdjszx.com
p第一章 OCC感知算法介绍
pOCC感知的基本概念、方法分类等
p第二章 OCC感知基础知识
pOCC感知的基础模块、优化目标等
p第三章 OCC数据生成详解
p如何生成OCC的真值
p第四章 基于真值监督的OCC方法
pSurroundOcc、PointOcc等稠密监督方法
p第五章 基于点云监督的OCC方法
pTPVFormer、RenderOcc等基于弱监督的方法
p第六章 自监督OCC方法
p如何不使用标注进行OCC感知
p第七章 大作业:LV融合的OCC感知
p自己动手搭建多模态OCC感知模型

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
37

<!-- course-full-migration:autodrive:Occupancy数据生成与模型实战教程-5161f9a2 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240528-Occupancy数据生成与模型实战教程（视频+答疑） · OCC第三章

三. OCC数据生成详解
主  讲:Kimi
公众号:自动驾驶之心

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

主要内容
1 OCCUPANCY真值获取
2 前景目标与背景目标的定义
3 点云太过稀疏的解决方案
4 前景和背景目标的稠密化
5 OCC如何体素化
6 遮挡和非遮挡VOXEL的定义
7 存储模式与真值格式
8 路面不干净怎么优化
9 目标有拖影怎么优化
10 OCC真值生成实战

OCCUPANCY真值获取3.1

获取OCC真值的前期准备
自动驾驶之心
www.zdjszx.com
 多帧图像/点云原始数据、点云语义标注、3d bbox标注
 提供3D结构、语义、动态物体信息

获取OCC真值的主流pipeline
自动驾驶之心
www.zdjszx.com
 SurroundOcc:多帧点云融合 + 动态物体对齐 + 表面稠密化 + 体素化

获取OCC真值的主流pipeline
自动驾驶之心
www.zdjszx.com
 Occ3D:多帧点云融合 + 动态物体对齐 + 表面稠密化 + 体素化
 增加了图像语义引导的voxel优化;增加对相机遮挡区域的标注

获取OCC真值的主流pipeline
自动驾驶之心
www.zdjszx.com
 OpenOccupancy:多帧点云融合 + 动态物体对齐 + 表面稠密化 + 体素化
 增加半自动标注迭代:初始标注 → 模型生成伪标签 → 人工去噪

后续章节安排
自动驾驶之心
www.zdjszx.com
 以SurroundOcc为例,详述获取OCC真值各关节的基本原理和方法
 前、背景目标定义(静态场景与动态物体)
 点云太过稀疏的解决方案(多帧点云融合)
 前、背景目标的稠密化(表面重建)
 OCC体素化(语义标签获取)
 遮挡和非遮挡voxel定义(camera visible mask)
 存储模式与真值格式(密集存储与稀疏存储)
 路面不干净如何优化
 目标有拖影如何优化
 Occ真值生成实战

前景和背景目标的定义3.2

以nuScenes为例
自动驾驶之心
www.zdjszx.com
 OCC语义标签来自原始点云语义分割标签,共包含16类(不包含空的类别)
 前景目标(10类):汽车、公交车、货车、拖车、工程车、摩托车、
自行车、行人、路障、交通锥
 背景环境(6类):可行使区域、人行道、建筑物、植被、草地、其他

点云太过稀疏的解决方案3.3

激光雷达感知的基本原理
自动驾驶之心
www.zdjszx.com
 以自车激光雷达为中心,向四周发射激光射线,计算和自车的距离
 nuScenes LiDAR参数:20Hz;感知范围可达方圆100米;水平方向360°感知,每
圈1080个点;垂直方向-30°~10°感知,每列32个点(雷达线数)
 对比nuScenes CAM参数:900 x 1600分辨率,6视角环视图像

激光雷达点云的稀疏性问题
自动驾驶之心
www.zdjszx.com
 由于激光雷达线数较少,点云呈现以自车为中心的环状分布,导致密集表面无法被
完整采样(例如完整路面只能采到环状点云)
 由于是以自车为中心的沿射线采点,点云在近处分布密集而在远处分布稀疏,导致
远处物体只能采样极少数点,增加了感知和重建难度

多帧点云融合缓解点云的稀疏性
自动驾驶之心
www.zdjszx.com
 不同帧之间由于自车位置不同、采样位置不同,不同帧点云可能采样到同一场景的
不同位置,从而具有结构互补的性质
 nuScenes标注的关键帧率为2Hz,采样帧率为20Hz,可考虑用多帧关键帧来补全
3D结构和语义,还可用多帧采样帧来进一步补全3D结构

多帧点云融合的具体方法
自动驾驶之心
www.zdjszx.com
 场景中存在动态物体和静态背景,多帧点云融合时需要分别考虑
 对于多帧点云中的静态背景点Ps = {Ps1, Ps2, ... , Psn},可直接根据自车运动将其转化到
当前帧坐标系下,与当前帧的静态背景点融合
 对于多帧点云中的动态物体点Pd = {Pd 1, Pd 2, ... , Pd n},可根据不同帧的3d bbox标注将
其转化到当前帧对应bbox内(注意考虑3d bbox的方向角)

前、背景目标的稠密化3.4

多帧点云融合存在的问题
自动驾驶之心
www.zdjszx.com
 尽管多帧点云相比单帧点云更加密集,但其仍只能采样到物体的部分表面,且点云
分布不均匀,导致生成的OCC表面存在空洞、缺失、不连续等问题

泊松高斯重建
自动驾驶之心
www.zdjszx.com
 从点云数据生成平滑曲面模型,输出3D mesh
 核心思想是点云代表了物体表面的位置,其法向量代表内外方向;通过隐式地拟合
物体表面的指示函数,可得到对平滑的物体表面的估计
 通过求解泊松方程实现,可得到平滑的曲面模型,该模型与点云数据尽可能匹配

前、背景目标的稠密化
自动驾驶之心
www.zdjszx.com
 输入多帧融合点云,利用泊松表面重建,将点云表面的空洞补齐,得到尽可能平滑
的表面,并转化为密集体素
 泊松表面重建仅考虑3D结构重建,输出体素不含语义,需要对体素进一步处理
输入多帧点云
重建3D Mesh 输出密集体素
泊松表面重建

OCC如何体素化3.5

体素化OCC语义标签
自动驾驶之心
www.zdjszx.com
 对于多帧融合得到的语义点云Ps = {xi, yi, zi, ci}i=1 N ,先计算每个点的voxel index,再
对每个voxel内的点进行投票得到语义标签,最终得到稀疏occ标签(带语义)
 对于经泊松表面重建的密集体素Vd = {xi, yi, zi}i=1 M ,通过在上述稀疏occ标签中进行k
近邻搜索,可得到密集的occ语义标签
经泊松表面重建的
密集体素
密集occ标签
经多帧点云融合的
稀疏occ标签
K近邻搜索

遮挡和非遮挡体素定义3.6

遮挡和非遮挡体素定义
自动驾驶之心
www.zdjszx.com
 遮挡与非遮挡体素的判定发生在标注完成之后
 遮挡体素:体素与传感器之间的连线经过了非空体素
 非遮挡体素:体素与传感器之间的连线仅存在空体素
 Occ3D-nuScenes数据集可视化示例
原Occupancy LiDAR mask Camera mask

存储模式与真值格式3.7

存储模式与真值格式
 存储格式和真值格式直接决定了标注文件的大小
 密集存储格式:Occ3D-nuScenes
 (H, W, D) 存储包括空体素在内的所有体素标签
 稀疏存储格式:SurroundOcc,OpenOccupancy
 (N, 4) 仅存储非空体素的索引和类别
 真值格式
 受限于存储对象的取值范围
 密集存储一般采用uint8,范围0-255
 稀疏存储一般采用int32
自动驾驶之心
www.zdjszx.com

路面不干净,怎么优化?3.8

路面不干净,怎么优化?
 路面不干净的可能原因:
 传感器噪声、泊松重建参数选择等
 可能的优化思路:
 提高激光雷达的线数、采样频率、精度等
 调节泊松重建算法的参数
 八叉树深度
 基于密度的后处理
 借助占有预测模型去噪
 利用模型学习到的先验
 借助深度估计模型去噪
 利用密集而平滑的深度图
自动驾驶之心
www.zdjszx.com
路面噪声
泊松重建八叉树深度
占有预测模型去噪

目标有拖影,怎么优化?3.9

目标有拖影,怎么优化?
自动驾驶之心
www.zdjszx.com
 目标拖影的可能原因:
 未区分动态物体
 BBox不够准确导致区分的不够好
 可能的优化思路:
 首先确认有前背景分离的步骤
 利用图像分割模型筛选存在拖影现象的样本
 利用检测模型提升BBox精度

实战 | 从零开始 OCC
真值生成
3.10

实战 | 从零开始 OCC 真值生成
 SurroundOcc生成标注的代码解析
 链接:https://github.com/weiyithu/SurroundOcc
 tools/generate_occupancy_with_own_data/process_your_own_data.py
 1. 逐帧进行前背景点云分离
 2. 分别进行背景和前景点云的多帧融合
 3. 逐帧生成Occupancy标注
 a. 将前背景点云投影到当前帧坐标系
 b. 通过泊松表面重建得到更密集点云
 c. 将上述密集点云体素化
 d. 利用最近邻算法得到每个体素的标签
自动驾驶之心
www.zdjszx.com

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
职位内推! 33

<!-- course-full-migration:autodrive:Occupancy数据生成与模型实战教程-3b6fa5ad -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240528-Occupancy数据生成与模型实战教程（视频+答疑） · OCC第二章

二. OCC感知基础知识
主  讲:Kimi
公众号:自动驾驶之心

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

主要内容
12D-3D特征转换的方法
2NERF渲染与OCCUPANCY
3优化目标详解
4常用的LOSS与评测方式

2D-3D特征转换的方法2.1

自动驾驶感知的基础模块
自动驾驶之心
www.zdjszx.com
p主要由特征提取模块、特征转换模块和具体任务模块组成
特征表示 空间表示 预测结果模型 特征转换 Task Head or Heads
TPV
BEVDet
BEVDepth
PETR
BEVFormer
BEVFusion
Lanes Network
DETR3D
ResNet
DeiT
Swin
Voxel
BEV
MultiSiam
FSL
SimIPU
AutoLabeling
Photometric
3DIoUMatch
Occupancy BEVerse
SimMOD
SurroundDepth
HASS

特征提取模块(图像)
自动驾驶之心
www.zdjszx.com
p卷积神经网络

特征提取模块(图像)
自动驾驶之心
www.zdjszx.com
p视觉Transformer

特征提取模块(点云)
自动驾驶之心
www.zdjszx.com
p基于体素的模型:VoxelNet

特征提取模块(点云)
自动驾驶之心
www.zdjszx.com
p基于图像模型:PointOcc

任务模块
自动驾驶之心
www.zdjszx.com
p三维目标检测:CenterPoint

任务模块
自动驾驶之心
www.zdjszx.com
p三维占用预测:OccFormer

特征转换模块 (2D->3D)
自动驾驶之心
www.zdjszx.com
p为什么需要2D->3D的特征转换
p适用于不同的下游任务

特征转换模块 (2D->3D)
自动驾驶之心
www.zdjszx.com
p主要有两大范式
p基于深度预测的特征转换:通过预测深度,将特征投影到3d
p基于特征查询的特征转换:直接在3D空间使用Query聚合2d特征
CaDDN/LSS
BEVDet
BEVDepth
BEVFusion
DETR3D
BEVFormer
TPVFormer

相机参数和坐标转换
自动驾驶之心
www.zdjszx.com
p相机外参:世界坐标系变换到相机坐标系
p逆矩阵为camera-to-world (c2w)矩阵
p相机内参:相机坐标系变换到图像平面坐标系(3D坐标-> 2D 坐标)
p小孔成像

基于深度预测的特征转换
自动驾驶之心
www.zdjszx.com
pLift, Splat, Shoot
p利用深度分布,将二维特征扩展到三维

基于深度预测的特征转换
自动驾驶之心
www.zdjszx.com
pBEVDepth
p显式利用深度监督,得到更加准确的深度分布

基于特征查询的特征转换
自动驾驶之心
www.zdjszx.com
pDETR3D
p针对三维目标检测任务,使用物体级别的稀疏查询

基于特征查询的特征转换
自动驾驶之心
www.zdjszx.com
pBEVFormer
p对于BEV中的每一个位置,使用一个特征查询

2D-3D特征转换的方法
自动驾驶之心
www.zdjszx.com
p基于深度预测和特征查询的特征转换方法对比
p都无法摆脱3D到2D投影的模式
基于深度预测 基于特征查询

NeRF渲染与Occupancy2.2

什么是NeRF渲染
自动驾驶之心
www.zdjszx.com
p已有一个物体/场景不同视角的图片,如何得到一个新视角的图片
p核心:从多视角二维图像中学习出场景的三维结构

离线NeRF
自动驾驶之心
www.zdjszx.com
p针对一个特定的场景训练出一个NeRF,其可以渲染该场景下的新视角
p自动驾驶场景下的多视角图片,是由连续视频中的不同时刻得到的
p如何建模大场景
p如何处理动态物体

可泛化的NeRF
自动驾驶之心
www.zdjszx.com
p训练一个网络,可针对不同场景,渲染出该场景给定视角的图片
p核心:如何得到NeRF渲染的底层特征

自动驾驶为什么需要NeRF
自动驾驶之心
www.zdjszx.com
p进行三维场景建模,得到场景三维结构
p进行自动驾驶仿真,评测自动驾驶模型

OCC感知为什么需要NeRF
自动驾驶之心
www.zdjszx.com
pOCC本质上是一种对三维场景的表示
pNeRF是使用二维图片学习三维场景表示的一种方式

NeRF在OCC感知中的应用
自动驾驶之心
www.zdjszx.com
p自监督三维占用预测(SelfOcc,CVPR 2024)
p仅使用视频序列训练得到Occ
p一定程度解决了三维占用数据标注困难的问题

优化目标详解2.3

OCC感知的优化目标
自动驾驶之心
www.zdjszx.com
p基于点云的优化目标 (TPVFormer、OccFormer)
p使用带有语义的点云进行监督
p优势:数据标注简单
p劣势:预测结果稀疏

OCC感知的优化目标
自动驾驶之心
www.zdjszx.com
p基于稠密三维体素的优化目标 (SurroundOcc、PointOcc)
p监督信号为每个体素是否被占用以及占用类别
p优势:预测结果稠密
p劣势:数据标注困难
自动化标注的密集三维语义占用 密集三维语义占用预测

OCC感知的优化目标
自动驾驶之心
www.zdjszx.com
p基于深度图的优化目标(RenderOcc)
p监督信号为每个体素是否被占用以及占用类别
p优势:数据标注简单,可使用自监督深度估计结果
p劣势:难以解决Occ在三维空间中的拖影现象

OCC感知的优化目标
自动驾驶之心
www.zdjszx.com
p基于二维图像的优化目标(SelfOcc、OccNeRF)
p从二维图像序列中推理三维结构
p优势:无需使用额外的监督信号
p劣势:预测结果欠佳

常用的Loss与评测方式2.4

评测指标
自动驾驶之心
www.zdjszx.com
pIntersection-of-Union (IoU)
p预测结果与GT的交并比

常用的损失函数
自动驾驶之心
www.zdjszx.com
p交叉熵损失
p约束分类结果的正确性
p交叉熵:衡量分布P与分布Q之间的差异
p将GT的分类结果看为真实分布P,预测结果看为近似分布Q

常用的损失函数
自动驾驶之心
www.zdjszx.com
pLovasz-softmax损失函数
p交叉熵损失只考虑了单个点的分类结果
p能否直接优化IoU?
p离散->连续

评测方式
自动驾驶之心
www.zdjszx.com
p点云分割:mean Intersection-of-Union (mIoU)

评测方式
自动驾驶之心
www.zdjszx.com
p几何结构:Intersection-of-Union (IoU)
p语义理解:mean Intersection-of-Union (mIoU)
SurroundOcc数据集

评测方式
自动驾驶之心
www.zdjszx.com
p只有语义理解?
Occ3D数据集

评测方式
自动驾驶之心
www.zdjszx.com
p相机掩码(Camera Mask)
p训练和测试都不应该被使用

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
40

<!-- course-full-migration:autodrive:Occupancy数据生成与模型实战教程-dade7a99 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240528-Occupancy数据生成与模型实战教程（视频+答疑） · OCC第五章

五、基于点云监督的OCC方法
主 讲:Kimi & Michael
公众号:自动驾驶之心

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

主要内容
1 TPVFORMER模型
2 TPVFORMER实战
3 RENDEROCC模型

TPVFormer模型01

TPVFormer 模型
自动驾驶之心
Tri-Perspective View for Vision-Based
3D Semantic Occupancy Prediction
CVPR 2023
www.zdjszx.com

TPVFormer 模型
自动驾驶之心
www.zdjszx.com
Voxel
- per-voxel feature
- complexity:  N3
- potentially redundant
with finest detail
BEV
- single ground plane
- complexity:  N2
- compact but
insensitive to height
TPV
- three orthogonal views
- complexity:  3 ∗ N2
- compact with
moderate details
三维感知的核心是三维表示,TPVFormer 率先将 TPV 表示引入自动驾驶

TPVFormer 模型
自动驾驶之心
www.zdjszx.com
TPV(三平面)表示使用相互正交的三个平面特征图描述三维空间
fwz
fhw
fzh fs = fhw + fzh + fwz
summed
feature
2-layer MLP 3D feature
Classification

TPVFormer 模型
自动驾驶之心
www.zdjszx.com
TPVFormer 的整体网络结构由以下四部分组成
图像特征提取
TPV特征编码
三维特征聚合
预测类别
Extract multi-scale image features
with ResNets and FPN
Encoding compact and meaningful
TPV features with attention
Query, sum up and decode TPV
features according to (x, y, z)
Forward decoded 3D feature through
classification head

TPVFormer 模型
自动驾驶之心
www.zdjszx.com
TPVFormer 在进行 TPV 特征编码时主要使用了以下两种注意力机制
Image Cross Attention
(image feature         TPV planes)
- aggregate visual clues from
image features
- used in the early stages of
TPVFormer
Cross-View Hybrid Attention
(TPV planes     )
- interactions in the self plane
and also other planes
- used throughout TPVFormer

TPVFormer 模型
自动驾驶之心
www.zdjszx.com
在缺少OCC真值时,TPVFormer 提出使用点云作为OCC的监督信号
Training Stage.
We use only sparse semantic
supervision from LiDAR point
cloud. We assign unoccupied
voxels with “empty” label.
Test Stage.
Our model can effectively
predict the semantic occu-
pancy for all voxels.

TPVFormer 模型
自动驾驶之心
www.zdjszx.com
TPVFormer 是 nuScenes 上首个基于视觉的点云语义分割方法
Despite critical modal difference,
our TPVFormer-Base achieves
comparable performance with
LiDAR-based methods.
Especially, TPVFormer predicts a
higher mIoU than other
methods on small and rare
objects, i.e. bicycles.
Results
test set
validation set

TPVFormer 模型
自动驾驶之心
www.zdjszx.com
TPVFormer 在 nuScenes 上的可视化结果

TPVFormer 模型
自动驾驶之心
www.zdjszx.com
TPVFormer 与 Tesla 方案的对比
Tesla's Occupancy Network TPVFormer
Training Supervision Dense Offline Reconstruction Sparse LiDAR Annotation
Training Data (#frames) ~1,440,000,000 28,130
Training Time (gpu hour) ~100,000 ~300

TPVFormer实战02

RenderOcc模型03

RenderOcc 模型
自动驾驶之心
www.zdjszx.com

RenderOcc 模型
自动驾驶之心
www.zdjszx.com
RenderOcc 的模型结构主要由 三维特征提取 和 体渲染监督 两部分组成

RenderOcc 模型
自动驾驶之心
www.zdjszx.com
RenderOcc 的模型结构主要由 三维特征提取 和 体渲染监督 两部分组成

RenderOcc 模型
自动驾驶之心
www.zdjszx.com
RenderOcc 使用时序监督得到立体的几何结构

RenderOcc 模型
自动驾驶之心
www.zdjszx.com
RenderOcc 在 Occ3D-nuScenes 和 SemanticKITTI 上的性能

RenderOcc 模型
自动驾驶之心
www.zdjszx.com
RenderOcc 在 Occ3D-nuScenes 上的可视化对比(相机视角)

RenderOcc 模型
自动驾驶之心
www.zdjszx.com
TPVFormer 在 nuScenes 上的可视化结果

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
23

<!-- course-full-migration:autodrive:Occupancy数据生成与模型实战教程-e0269062 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240528-Occupancy数据生成与模型实战教程（视频+答疑） · OCC第四章

四. 基于真值监督的OCC方法
主 讲:Kimi
公众号:自动驾驶之心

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

主要内容
1 MonoScene
2 OpenOccupancy
3 SurroundOcc
4 FB-Occ
5 PointOcc
6 PointOcc实战

MonoScene4.1

整体介绍
自动驾驶之心
www.zdjszx.com
 基于单视角图像的场景语义补全(室内/室外的视觉occ任务)
 无需深度信息,例如occ、点云、深度图等
 关键贡献:
 FLoSP模块,2D-3D转换
 3D CRP模块,全局特征交互
 Scene-class affinity loss & frustum proportion loss

FLoSP:2D-3D转换
自动驾驶之心
www.zdjszx.com
 动机:由于scale的不确定性,2D-3D转换是一个病态问题
 方法:不考虑深度估计,直接将2D图像特征均匀投影回3D空间的对应视锥
 实现:将3D空间中voxel坐标投影到multi-scale图像特征,采样并求和

3D-CRP:全局特征交互
自动驾驶之心
www.zdjszx.com
 思想:为实现全局特征交互,考虑voxel之间的四种对应关系并对特征加权求和
 为降低复杂度,提出voxel-supervoxel对应关系:
 采用ASPP层,预测每个voxel对于每个supervoxel的四种关系的概率,用于
supervoxel特征求和;该概率用真值进行监督:
 3D-CRP类似于带有预定义关系类型的全局attention交互

Scene-Class Affinity Loss
自动驾驶之心
www.zdjszx.com
 逐voxel的CE loss只能考虑到单个voxel的优化,不能保证整体occ预测的一致
性,与occ的iou指标不能完全匹配
 考虑对每个类别的occ,优化其precision、recall、specificity
 对于semantic、geometry预测,分别有

Frustum Proportion Loss
自动驾驶之心
www.zdjszx.com
 动机:单视角图像下物体后被遮挡区域预测不可控,需施加显式约束
 方法:给定每个image patch对应3D空间中的视锥,统计其中预测 / 真值occ
中各类别的概率分布,并使用KL散度将其拉近

总结
自动驾驶之心
www.zdjszx.com
 第一个基于纯视觉输入的3D Occ模型,在室内、外场景具有一致提升
 FLoSP模块建模2D-3D转换,过于简单直接 → LSS 、BEVFormer
 3D CRP模块建模全局特征交互,相对复杂低效
 Scene-class affinity loss对于提升IoU指标具有显著作用

OpenOccupancy4.2

整体结构
自动驾驶之心
www.zdjszx.com
 点云分支:voxelize + 3D sparse conv + 多帧点云融合
 图像分支:2D encoder + LSS transform + 3D decoder
 多模态分支:adaptive fusion + depth supervision

Coarse-to-Fine Prediction
自动驾驶之心
www.zdjszx.com
 原始分辨率512×512×40复杂度过高;需降采样至128×128×10进行监督
 coarse-to-fine思想:先预测低分辨率occ,对预测占有处进行高分辨率refine
 实现:先预测128×128×10分辨率,对占有处进行细划分、采样特征、微调

总结
自动驾驶之心
www.zdjszx.com
 基于dense voxel prediction的复杂度过高,显存约束限制了模型性能(SparseOcc)
 coarse-to-fine思想能够有效节省显存、提升性能(OctreeOcc)
 LSS-based voxel特征缺少3D交互,可能有稀疏性问题
 occ性能还有很大提升空间

SurroundOcc4.3

整体结构
自动驾驶之心
www.zdjszx.com
 基于密集体素表示的occupancy预测
 基于voxel deformable attention的2D-3D transform
 采用multi-scale occupancy supervision

Attention-based 2D-3D Transform
自动驾驶之心
www.zdjszx.com
 BEVFormer在BEV空间均匀
采点,投影到环视图像上计
算cross-view attention
 Temporal self-attention聚
合历史帧BEV信息
 SurroundOcc在Voxel空间
均匀采点,相比BEV特征保
留了高度信息,更适合Occ
 采用3D稀疏卷积编码Voxel
特征,节省显存开销

Coarse-to-Fine Prediction & Supervision
自动驾驶之心
www.zdjszx.com
 基于multi-scale image feature,由粗到
细编码多分辨率的体素特征,并分别监督
 相比OpenOccupancy仅在占有处监督高
分辨率,SurroundOcc对所有分辨率监督
全部体素
 通过coarse-to-fine监督帮助模型优化

总结
自动驾驶之心
www.zdjszx.com
 基于coarse-to-fine思想,采用多尺度体素特征进行建模和监督,促进模型多尺度特征交
互,帮助模型“由易到难”地逐步预测出高分辨率occupancy
 Attention-based voxel特征相比直接FLoSP和BEV特征效果更好
 仍是基于dense voxel prediction,显存限制仍然制约着模型性能

FB-Occ4.4

整体结构
自动驾驶之心
www.zdjszx.com
 当前2D-3D transform有两种范式:基于
前向投影和基于反向投影
 前向投影会导致稀疏的BEV / Voxel特征
 反向投影缺少深度建模,会导致特征拖影
 提出基于前向-反向投影的方法FB-Occ(FB-BEV)

前向投影
自动驾驶之心
www.zdjszx.com
 前向投影,即LSS-based 2D-3D transform
 每个像素特征对应从相机出发到3D空间的一条射线,
沿射线预测深度分布概率,并作为3D特征的权重
 相机射线在近处密集、远处稀疏,导致体素特征在3D空间分布不均匀、远处稀疏,
需要密集2D/3D backbone处理

反向投影
自动驾驶之心
www.zdjszx.com
 反向投影,即Attention-based 2D-3D transform
 3D空间中均匀分布的每一个点,投影到图像特征上采样,
通过deformable attention动态聚合3D特征
 缺少深度建模,沿同一相机射线的点都采样到相同图像特征,导致特征拖影、出现
False Positive问题

前向-反向投影
自动驾驶之心
www.zdjszx.com
 先采用前向投影,通过对图像特征进行深度建模和投影,
获得3D空间具有深度信息的稀疏的体素特征
 再采用反向投影,将3D特征投影会图像平面,通过
deformable attention对3D特征进行补全和refine
 既包含深度建模、防止特征拖影,又避免3D特征稀疏

具有深度建模的反向投影
自动驾驶之心
www.zdjszx.com
 反向投影时,为对同一相机射线上的3D特征建模时显式区分,加入深度建模
 利用前向投影时预测的深度分布,在对3D特征聚合图像特征时乘以对应深度的概率
 前向、反向投影采用相同的深度分布建模,并可用点云深度进行显式监督

其他实验尝试
自动驾驶之心
www.zdjszx.com
 更加复杂的occupancy head设计,Unet结构的3D体素特征交互
 利用nuscenes的bbox、lidar标注以及SAM模型,进行semantic & depth预训练
 尝试了显式深度监督、时序融合、scale-up等操作,实现occupancy SOTA性能
Occupancy head Semantic & Depth Pretrain

总结
自动驾驶之心
www.zdjszx.com
 针对前向投影特征稀疏、反向投影特征拖影问题,提出前向-反向投影融合的方法
 可视化结果清晰,实验结果充实,对于occupancy任务做了扎实的实验探索
 前向投影仍需3D backbone,反向投影只有一层refine,2D-3D transform有待探索

PointOcc4.5

总体结构
自动驾驶之心
www.zdjszx.com
 基于点云输入,相比于range表示损失深度信息、voxel表示计算复杂度高,采用柱
坐标三平面表示,兼顾模型的性能与效率
 采用image-pretrained 2D backbone处理点云特征,高效预测occupancy任务

Voxel表示
自动驾驶之心
www.zdjszx.com
 在3D空间均匀划分,对点云进行体素化,获得voxel特征
 对voxel特征采用密集3D卷积/attention计算,复杂度高,难以建模高分辨率特征
 考虑到激光雷达点云的稀疏性,采用3D稀疏卷积以降低计算量
 问题:SparseConv降低稀疏性,SubMConv限制感受野

Range表示
自动驾驶之心
www.zdjszx.com
 激光雷达成像方式:以自车为中心,向四周发射激光射线(由倾斜角和方位角决定)
 Range表示:在球坐标系下沿径向r轴投影,点云近似在θ − φ平面均匀分布
 可采用2D image backbone高效处理点云特征;损失深度信息,无法预测occupancy

Cylindrical TPV表示
自动驾驶之心
www.zdjszx.com
 采用TPV表示,将3D点云分别投影到三个正交互补的平面,保留3D结构信息
 考虑到点云密度分布不均匀,在柱坐标系下划分点云体素,并投影到三个坐标平面
 三平面特征可用2D image backbone高效处理,建模高分辨率特征,提升occ性能

总结
自动驾驶之心
www.zdjszx.com
 采用柱坐标三平面表示,既能高效处理2D特征,又保留了3D结构信息
 在显存占用和计算效率上高效,从而能够建模更高分辨率特征,occupancy性能更好
 可以探索更好的三平面/K平面表示方式、更好的3D-2D投影方式

PointOcc实战4.6

数据集处理
自动驾驶之心
www.zdjszx.com
 dataset.py
 点云数据读取
 多帧点云融合
 坐标对齐
 时间戳
 Occupancy标注读取

数据集处理
自动驾驶之心
www.zdjszx.com
 dataset-wrapper.py
 直角坐标→柱坐标转换
 计算点云的voxel index
 计算occupancy标注在
柱坐标下的voxel index
 将稀疏表示occupancy
标注转换为密集表示

模型整体结构
自动驾驶之心
www.zdjszx.com
 pointtpv-occ.py
 Lidar tokenizer
 Lidar backbone
 TPV aggregator

Lidar Tokenizer
自动驾驶之心
www.zdjszx.com
 cylinder_encoder.py
 随机打乱点云顺序
 Point-wise MLP + voxel-
wise max-pooling
 沿柱坐标三个轴向进行分
组pooling+concat,获
得投影后的三平面特征

Lidar backbone
自动驾驶之心
www.zdjszx.com
 Swin-T
(image backbone)
 FPN
(image neck)

TPV aggregator & supervision
自动驾驶之心
www.zdjszx.com
 tpv_aggregator.py
 Occupancy特征采样+融合
 Occupancy标注降采样监督
 CE_loss + Lovasz_loss +
sem_scale_loss +
geo_scale_loss

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
41

## 推荐学习资源

- [Occupancy Networks (CVPR 2019)](https://arxiv.org/abs/1812.03828)
- [OpenOccupancy 基准](https://arxiv.org/abs/2306.02858)

## 关联技能点

→ `bev`、`det-3d`、`pointcloud`、`gs`、`traj-pred`、`sensors`

<!-- merge:occupancy -->

## 并入：占用流预测

### 技能概述

传统 3D 检测只用框描述目标，遇到异形障碍物（散落物、施工锥、植物）就无能为力。**占用栅格（Occupancy）**把空间体素化，预测每个体素是否被占据，能描述任意形状；**占用流（Occupancy Flow）**进一步预测每个体素未来会往哪移动（3D 流场），从而推断未来时刻的占用分布。这是纯视觉/激光方案里"通用障碍物 + 运动预测"的前沿方向（见 `bev`/`traj-pred`）。

主线：**占用栅格 → 场景流/Occupancy Flow → 时序演化预测 → 应用与评估**。

```mermaid
flowchart TD
    A[传感器输入<br/>多相机/LiDAR] --> B[BEV/体素特征]
    B --> C[Occupancy 预测<br/>每个体素占据概率+语义]
    B --> D[Flow 预测<br/>每个体素3D运动矢量]
    C & D --> E[占用流<br/>推动体素 → 未来占用]
    E --> F[未来时序占用序列]
    F --> G[应用<br/>可行驶空间/碰撞预警/规划]
    F --> H[评估<br/>IoU/未来占用精度]
```

### 占用栅格

把 3D 空间划成体素网格，模型预测每个体素的**占据概率**（有的还预测语义类别）。相比 3D 框：
- 能表示任意形状障碍物（不依赖框假设）；
- 细粒度描述可行驶空间；
- 输出量大（体素数多），计算与存储昂贵。

代表工作：Occupancy Networks、MonoScene（单目）、BEVDet-Occ（见 `bev`）。

### 场景流与 Occupancy Flow

**场景流（Scene Flow）**：每个点/体素的 3D 运动矢量 $(v_x,v_y,v_z)$，描述"这个东西在往哪动"。Occupancy Flow 把 occupancy 与 flow 结合：给当前占据的体素预测流矢量，把体素按流"推"到未来位置，得到未来占用分布。这样既知道"现在哪里被占"，也知道"未来哪里会被占"。

数学上，体素中心 $\mathbf{p}$ 经流 $\mathbf{f}$ 移到 $\mathbf{p}+\Delta t\cdot\mathbf{f}$，聚集所有移动后的体素得到未来 occupancy。

### 时序演化与应用

- **多步预测**：递归应用 flow 或直接预测多帧 occupancy，得到未来时空占用序列；
- **可行驶空间**：未来占用为空的区域即安全可行驶区（见 `path-planning`）；
- **碰撞预警**：结合自车轨迹（见 `traj-pred`）判断未来是否与占用区域冲突；
- **端到端规划**：占用表征直接喂给规划器（见 `e2e-ad`）。

| 方法 | 输出 | 特点 |
| --- | --- | --- |
| 3D 检测 | 框 | 紧凑、只覆盖规则目标 |
| Occupancy | 体素占据 | 任意形状、细粒度 |
| Occupancy Flow | 占据+运动 | 未来演化预测 |

评估：occupancy IoU、未来占用预测精度、场景流 end-point-error（EPE）、以及对规划的下游增益。

### 代码：流推动体素概念

```python
import numpy as np
# 概念：当前占据体素 + 流矢量 → 未来占用
occ = np.random.rand(20, 20, 8) > 0.7     # 当前占用体素网格 [x,y,z]
flow = np.zeros((*occ.shape, 3))          # 每个体素的3D流
flow[occ] = np.random.randn(occ.sum(), 3) * 0.1
dt = 1.0
future_occ = np.zeros_like(occ)
idx = np.argwhere(occ)
for p in idx:
    q = np.round(p + dt * flow[tuple(p)]).astype(int)   # 推动到未来位置
    if all(0 <= q[i] < occ.shape[i] for i in range(3)):
        future_occ[tuple(q)] = True
print("当前占用:", occ.sum(), "未来占用:", future_occ.sum())
```

### 面试追问链

- **Q：Occupancy 比 3D 框的优势？** → 描述任意形状障碍物、细粒度可行驶空间，不依赖框假设。
- **Q：Occupancy Flow 是什么？** → 给每个占据体素预测3D运动流，推动体素得到未来占用分布。
- **Q：场景流怎么表示？** → 每个点/体素的3D速度矢量，描述运动方向与大小。
- **Q：为什么需要预测未来占用？** → 规划需要知道未来哪里安全，提前避让（见 `traj-pred`/`path-planning`）。
- **Q：Occupancy 的代价？** → 输出量大、计算/存储昂贵，分辨率与成本权衡。
- **Q：纯视觉能否做 occupancy？** → 可以（MonoScene/BEVDet-Occ），但深度/遮挡带来精度挑战。
- **Q：怎么评估 occupancy flow？** → occupancy IoU、未来占用精度、场景流 EPE、下游规划增益。
- **Q：Occupancy 和端到端驾驶的关系？** → 作为统一环境表征直接喂给规划器（见 `e2e-ad`）。

### 推荐学习资源

- [Occupancy Networks 论文](https://arxiv.org/abs/1905.04610)
- [MonoScene 论文](https://arxiv.org/abs/2206.00651)
- [nuScenes Occupancy 任务](https://www.nuscenes.org/)

### 关联技能点

→ `bev`、`cv-det`、`traj-pred`、`e2e-ad`、`path-planning`、`cv-seg`
