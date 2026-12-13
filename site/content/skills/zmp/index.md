+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "双足平衡控制"
skill_id = "zmp"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "ZMP/Capture Point、步态规划与全身平衡，双足机器人稳定行走的核心判据。"
math = true
+++

# 双足平衡控制

> **等级**：进阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`zmp`

## 技能概述

双足机器人与轮式/四足不同，支撑面小且步态中存在单脚支撑，稳定行走必须显式管理重心与支撑域。ZMP（Zero Moment Point）是地面反力作用点，要求它落在支撑多边形内；Capture Point 则回答"当前状态需要把脚放到哪里才能停下"。二者是步态规划、落脚点选择与全身平衡控制的基础。

主线：**质心动力学 → ZMP 稳定域 → Capture Point → 落脚点规划 → 全身力矩分配**。

```mermaid
flowchart TD
    A[目标速度/路径] --> B[步态计划: 步幅/步频]
    B --> C[质心轨迹生成]
    C --> D[ZMP 计算]
    D --> E{ZMP 在支撑域内?}
    E -->|否| F[调整质心/落脚点/节奏]
    F --> C
    E -->|是| G[Capture Point 停步判据]
    G --> H[落脚点规划]
    H --> I[全身动力学与力矩分配]
    I --> J[执行与力反馈]
```

## 核心机制

### 1. ZMP

忽略水平动量变化时，ZMP 可近似为：
$$
x_{zmp}=x_{com}-\frac{z_{com}}{g}\ddot x_{com},\qquad
y_{zmp}=y_{com}-\frac{z_{com}}{g}\ddot y_{com}
$$

其中 $(x_{com},y_{com},z_{com})$ 是质心位置。稳定条件是 ZMP 位于支撑多边形内。

局限性：
- 假设地面平坦、接触充分。
- 忽略角动量变化。
- 在动态跑跳或强外力下不够充分。

### 2. Linear Inverted Pendulum Model

LIPM 假设质心高度恒定、地面反力沿腿方向：
$$
\ddot x=\frac{g}{z_c}(x-x_{zmp})
$$

它是 ZMP 步态规划最常用的简化模型，可生成平滑 CoM 轨迹与 ZMP 轨迹。

### 3. Capture Point

Capture Point 是 ideal LIPM 下使机器人最终停下的落脚点：
$$
\xi=x+\frac{\dot x}{\omega},\qquad \omega=\sqrt{\frac{g}{z_c}}
$$

只要下一步能落在 Capture Point 附近，就能通过 LIPM 动态把质心带到该点上并停下。步态规划中用 Capture Point 决定落脚位置与恢复步。

### 4. 全身平衡

LIPM 给出质心与落脚目标，真实人形还需：
- QP 分配接触力与关节力矩。
- 保持角动量在合理范围。
- 手臂摆动补偿腿部动量。
- 脚底摩擦锥与接触稳定性。
- 扰动下触发 recovery step。

## 代码骨架

```python
def zmp_from_com(com, acc_com, g=9.81):
    x, y, z = com
    ax, ay, _ = acc_com
    return (x - z * ax / g, y - z * ay / g)

def capture_point(com, vel_com, z=0.9, g=9.81):
    omega = np.sqrt(g / z)
    return com + vel_com / omega

def inside_support_polygon(zmp, foot_polygon, margin=0.02):
    return point_in_polygon(zmp, shrink_polygon(foot_polygon, margin))
```

工程要点：
- ZMP 接近支撑域边缘说明稳定裕度低。
- 落脚点规划要考虑下一步可达性和摩擦锥。
- 外部推力下优先生成 recovery step，而不是强行保持原轨迹。
- 真机中力传感与状态估计误差必须进入安全裕度。

## 对比表

| 判据 | 关注 | 优点 | 局限 |
|---|---|---|---|
| ZMP | 地面反力作用点 | 直观、经典 | 假设较强 |
| Capture Point | 停步落脚点 | 适合扰动恢复 | 依赖 LIPM |
| CoM 支撑域投影 | 静态稳定 | 简单 | 动态场景不足 |
| 动量/角动量 | 全身动态 | 更完整 | 控制复杂 |
| 触地摩擦锥 | 接触可行 | 必需约束 | 需力估计 |

## 面试追问链

- **Q：ZMP 为什么要落在支撑域内？** → 地面反力作用点超出支撑域会产生翻转力矩，导致失衡。
- **Q：LIPM 做了什么简化？** → 假设质心高度恒定、腿质量忽略、动力学近似倒立摆。
- **Q：Capture Point 的物理意义？** → 若脚能落到该点，LIPM 动态会让质心收敛并停下。
- **Q：为什么动态跑跳不能只看 ZMP？** → 腾空相没有支撑面，角动量与冲量也关键。
- **Q：扰动恢复如何决策？** → 根据 Capture Point 偏移选择是否跨出 recovery step。
- **Q：全身 QP 在双足控制中做什么？** → 在满足接触、摩擦和限位约束下分配力矩与接触力。

## 推荐学习资源

- [Modern Robotics: Legged Robots 相关章节](http://modernrobotics.us/)
- [The Capture Point: A Step Toward Humanoid Push Recovery](https://www.ri.cmu.edu/pub_files/2006/4/Pratt-capturepoint-IROS-2006.pdf)
- [Humanoid Robot Control 综述](https://arxiv.org/abs/2104.05747)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)

## 关联技能点

→ `humanoid`、`humanoid-wholebody`、`motion-control`、`ro-control`、`contact-mech`、`planning`

