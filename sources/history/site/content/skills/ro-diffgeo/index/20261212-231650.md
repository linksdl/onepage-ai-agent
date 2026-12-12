+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "微分几何"
skill_id = "ro-diffgeo"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "流形/坐标卡、切空间/切丛、微分映射（Jacobian 推广）、黎曼度量、完整/非完整约束"
math = false
source = "sources/content/skills/ro-diffgeo.md"
+++

# 微分几何

> **等级**：进阶 ｜ **子领域**：机器人数学 ｜ **技能 ID**：`ro-diffgeo`

## 技能概述

流形/坐标卡、切空间/切丛、微分映射（Jacobian 推广）、黎曼度量、完整/非完整约束

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学机器学习 | 机器学习个人笔记完整版v5.52-A4打印版.pdf | PDF |
| AI Basics/动手学机器学习 | 机器学习个人笔记完整版v5.52.docx | DOCX |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/08-3D场景重建/20251201-3DGS理论与算法实战教程（视频+答疑）/29.自动驾驶之心3DGS理论与算法实战教程（视频+答疑）/二、3DGS的原理和算法/CH2-1 3DGS.pdf`（sha `15d5ab7a8c9b`）· 第17页

3D Gaussian 场景表示
3D 高斯是什么？
在 3DGS 中，每个高斯是一个 椭球形的
小云团（splat），用于表示场景中的一
个微小体积元素。
它不是概率模型，而是一种可微分几何
基元，通过学习优化它的：
位置（x, y, z）
形状（由 协方差 Σ  决定）
旋转（quaternion）
尺度（scale）
透明度 α
方向相关颜色（球谐系数 SH）
class GaussianModel:
    def setup_functions(self):
        # 在类的内部定义一个函数，用来根据「缩放 + 旋转」构造协方差矩阵
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            # 调用一个工具函数 build_scaling_rotation
            # 输入：缩放（scaling_modifier * scaling）和旋转（rotation）
            # 输出：一个 3x3 的线性变换矩阵 L，可以理解为把单位球拉伸成椭球的变换
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            # 协方差 Σ = L · L^T，这样可以保证 Σ 一定是对称正定矩阵（符合高斯的要求）
            actual_covariance = L @ L.transpose(1, 2)
            # strip_symmetric 会把对称矩阵的冗余信息去掉（比如只保留上三角部分），
            # 方便存储和后续计算
            symm = strip_symmetric(actual_covariance)
            # 返回处理好的对称协方差表示
            return symm
        # 对缩放参数的激活函数：用 exp 把任意实数映射成正数，
        # 确保高斯的「尺度」永远为正（不能有负的尺寸）
        self.scaling_activation = torch.exp
        # 缩放的反激活函数：log 是 exp 的反函数，
        # 在需要从「物理尺寸」反推回可训练参数时使用
        self.scaling_inverse_activation = torch.log
        # 协方差的激活函数：给定当前的缩放和旋转，构造对应的协方差矩阵
        self.covariance_activation = build_covariance_from_scaling_rotation
        # 不透明度（opacity）的激活函数：用 sigmoid 把实数映射到 (0, 1)，
        # 刚好符合“透明度”的物理意义
        self.opacity_activation = torch.sigmoid
        # 不透明度的反激活函数：inverse_sigmoid 把 (0, 1) 区间拉回到实数，
        # 方便把初始化的透明度转换成可训练的原始参数
        self.inverse_opacity_a

