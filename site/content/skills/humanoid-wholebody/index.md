+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "人形全身运动控制"
skill_id = "humanoid-wholebody"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 4
description = "人形全身运动控制：GMR 动作重定向、教师-学生全身跟踪、分层 RL 导航、蹲姿/行走 MDP 与 Isaac Gym 大规模并行训练，含架构、对比表、代码与面试追问链。"
+++

# 人形全身运动控制

> **等级**：进阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`humanoid-wholebody`

## 技能概述

人形机器人是四足之后更难的一档：自由度更多、双足支撑切换更脆弱、还要兼顾上半身操作与下半身平衡。全身控制（Whole-Body Control）的目标是把高层意图（走、跑、蹲、导航）转化为全身关节的协调力矩/位置指令。两条主线：**基于模型的 WBC**（任务空间 + 优化）与**基于学习的全身跟踪**（RL 跟踪人类动作参考）。近年 RL 路线在 Isaac Gym 大规模并行下取得突破（G1 行走、BeyondMimic 全身跟踪、分层导航）。

主线：**动作获取 → 重定向到本体 → 跟踪策略训练 → 分层与部署**。

```mermaid
flowchart TD
    A[动作源: 动捕/视频/参考轨迹] --> B[GMR 泛化运动重定向<br/>人→本体形态适配]
    B --> C[参考动作库]
    C --> D[全身跟踪策略<br/>教师-学生 + 域随机化]
    D --> E[技能库: 走/跑/蹲/起身]
    E --> F[分层: 高层导航调用底层技能]
    F --> G[真机部署: 状态估计 + 安全层]
```

## GMR 动作重定向

人类动作与人形本体在比例、自由度、关节限位上都不一样，直接套用会失衡。**GMR（Generalized Motion Retargeting）** 用带约束的优化把人类运动重定向到机器人：保留关键末端/接触轨迹，满足关节限位、足底接触与平衡约束。

- 关键：足端接触时序与质心轨迹要保持，上半身可适度放宽。
- 输出：本体可参考的关节角/末端轨迹序列，作为跟踪策略的目标。

## 全身跟踪策略

跟踪策略让机器人复现参考动作，同时对抗扰动：
- **教师-学生**：教师用特权信息（真值状态）学高质量跟踪，学生用机载观测蒸馏，解决部署时的可观测性差距。
- **域随机化**：随机质量、摩擦、延迟、推力扰动，提升鲁棒性。
- **奖励**：关节角跟踪误差 + 末端位姿误差 + 姿态稳定 + 足端接触 + 正则。

| 方法 | 参考来源 | 适用场景 |
|---|---|---|
| 步态 MDP（G1 行走） | 手工设计速度指令与奖励 | 稳定行走、速度跟踪 |
| 全身跟踪（BeyondMimic 类） | 动捕动作库 | 类人动作复现、灵活ity |
| 动作重定向跟踪（GMR） | 视频/动捕 | 从人类动作快速迁移 |
| 分层 RL 导航 | 高层策略调用底层技能 | 长程任务、自主探索 |

## 蹲姿与行走 MDP 设计

- **蹲姿行走**：把基座高度、俯仰角加入指令空间，MDP 同时跟踪速度、骨盆高度与姿态，实现低姿态通过障碍。
- **状态与动作**：观测含基座姿态/速度、关节状态、参考相位；动作为关节目标角；PD 跟踪。
- **相位编码**：步态周期用相位变量（sin/cos）编码，策略学周期性模式。

## 代码：全身跟踪奖励骨架

```python
def wholebody_tracking_reward(obs, ref, action):
    # 关节角跟踪
    q_err = np.sum((obs['q'] - ref['q']) ** 2)
    # 末端（手/足）位姿跟踪
    ee_err = sum(np.linalg.norm(obs[f'ee_{k}'] - ref[f'ee_{k}']) for k in ['lh','rh','lf','rf'])
    # 基座姿态与高度
    up = obs['base_z_axis'] @ ref['gravity_up']
    r = (2.0 * np.exp(-q_err / 0.1)
         + 1.0 * np.exp(-ee_err / 0.05)
         + 0.5 * up
         - 0.0001 * np.sum(action ** 2))
    return r
```

## 分层架构与部署

高层策略（导航/语义）输出速度指令或技能选择，底层运动控制器（RL 或 WBC）执行，中间用状态机管理技能切换与恢复行为（摔倒起身）。部署时状态估计融合 IMU/关节编码器/视觉里程计，安全层做限位保护与紧急停止。

## 面试追问链

- **Q：人形比四足难在哪？** → 自由度更高、双足支撑切换更脆弱、需兼顾上下半身协调、质心高易摔倒。
- **Q：为什么需要动作重定向？** → 人与机器人形态/比例/关节限位不同，直接用人类动作会违反约束或失衡，需带约束优化适配。
- **Q：教师-学生蒸馏解决什么问题？** → 教师用仿真特权信息学到高质量行为，学生只用可观测信息模仿，弥合部署时的信息差距。
- **Q：全身跟踪和纯步态控制的区别？** → 步态控制跟踪速度指令、动作较单一；全身跟踪复现丰富参考动作（起蹲、挥手），更灵活但训练更难。
- **Q：分层架构为什么必要？** → 底层运动技能与高层任务解耦，高层不必关心平衡细节，提升长程任务的可组合性与鲁棒性。

<!-- course-full-migration:phyai:40-人形机器人运动控制-c7648c2e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 40-人形机器人运动控制 · 2实践4：蹲姿行走策略，G1速度+骨盆高度MDP设计

实践4:蹲姿行走策略,G1速度+⻣盆高度MDP
设计
深蓝学院《人形机器人运动控制》课程第3章
课程链接:https://www.shenlanxueyuan.com/course/864
1. 作业目标
本作业对应课程第3章理论。本作业在mjlab框架中完成MDP设计→并行训练→Viser可视化验证
的完整RL工作流,为UnitreeG1设计并实现速度+⻣盆高度双指令MDP,训练策略使其能在平地
行走的同时蹲低或站高。
为什么需要掌握mjlab?mjlab是面向人形/足式机器人的轻量级RL训练框架,底层基于MuJoCo物
理引擎与NVIDIAWarpGPU并行。MuJoCo在接触动力学建模上精度高,Warp则支持在单块GPU
上同时rollout并行环境,大幅缩短策略训练时间。近年来RSS、CoRL、RA-L等人形机器人方向的顶
会/期刊工作中,越来越多团队采用mjlab或其上游生态进行locomotion研究——掌握mjlab的任务
注册、MDP配置、train/play命令是进入该方向研究的实用技能。
主任务(完成全部TODO后训练):
代码块

cd mjlab
uv run train Mjlab-VelocityHeight-Flat-Unitree-G1 --env.scene.num-envs 4096
完成本作业后,你应当能够:
能力项 说明
掌握mjlab工作流 会使用 list-envs / train / play ,理解任务
ID、envcfg、MDPmanager的配置方式
理解双指令MDP 掌握velocity+base_height联合指令空间的设计与采样
实现高度指令逻辑 在 height_command.py 中完成均匀采样与跟踪
metrics
完成环境接线 在 env_cfgs.py 中注册命令、观测与奖励项
实现高斯跟踪奖励 编写 track_base_height 及速度跟踪奖励的误差与
return
奖励四维分类 理解Task/Style/Reg/Penalty分类,并在代码与报告
中逐项阐述设计意图
补全课程与特权观测 速度课程学习三阶段+Critic足部接触观测
实验报告与消融 撰写设计思路、权重依据、≥2组消融对比及训练曲线
Viser交互验证 在h=0.5m下验证蹲姿行走≥10s,强烈建议录屏作为
性能佐证
作业边界(重要):
•
10处TODO为必做实现(能否训练与提交的前提);最终成绩按评分细则的四个维度评定,不按
TODO逐项给分
•
配置中weight/std已预填;代码侧以完成TODO逻辑为主,不强制在代码里精细调参
•
须在实验报告中说明各项奖励的设计意图与权重选择依据,并完成≥2组消融对比(⻅§8.2)
•
variable_posture 、速度 command 观测等已实现内容供阅读,不是本作业TODO
2. 作业背景(理论)
本节介绍蹲姿行走任务的MDP设计,以及本作业所使用的mjlab/Viser工具链。请先通读本节,再
阅读环境配置与TODO实现——理论中的每个公式,都将在后续内容汇总有直接的代码对应。
1
2

符号说明:下文公式均用纯文本表示,变量与代码/config的对应关系⻅各节表格。
2.0仿真与训练工具链:mjlab与Viser
本作业不仅要求你实现MDP公式,还要求你熟悉mjlab的使用方式——后续课程与科研中,你将反
复用到「改cfg→训练→play验证」这一流程。
mjlab是什么?
mjlab是基于MuJoCo的轻量级RL环境框架,采用ManagerBased设计:命令(Command)、观
测(Observation)、奖励(Reward)、课程(Curriculum)等MDP组件各自注册为独立term,由
manager统一调度。本作业的10个TODO正是围绕这一架构展开。
特性 说明 与本作业的关系
MuJoCo动力学精度 接触、摩擦、关节约束建模成熟 蹲姿行走依赖足地接触,仿真可信度
直接影响策略质量
NVIDIAWarp并行 GPU上批量运行数千个独立
MuJoCo实例
默认4096envs训练,数小时即可收
敛
轻量、可定制 纯Python配置,无重型IDE依赖 你修改的 env_cfgs.py 、
rewards.py 等即MDP定义
人形研究生态 多篇RSS/CoRL/RA-L人形
locomotion工作采用类似栈
本作业是进入该生态的最小可行练
习
与实践3手写MuJoCo循环相比,mjlab将仿真步进、并行采样、PPO更新、日志与checkpoint封
装为 uv run train 一条命令;你的核心工作是定义MDP(指令、观测、奖励),而非重写训练
循环。
Viser是什么?本作业为何使用它?
Viser是Web端3D交互可视化库。mjlab的 play 命令支持 --viewer viser ,在浏览器中打
开仿真视图,并提供GUI控件:
•
速度slider―实时改变 (v_x, v_y, ω_z) 指令,观察行走/转向
•
高度slider―实时改变 h_cmd ,观察蹲低/站高(TODO1‒6的直接效果)
•
调试标记― base_height 命令开启 debug_vis 后,Viser中用橙色/⻘色球体显示目标与
实际⻣盆高度
本作业强烈建议使用Viser录屏作为蹲走性能(§11.130%)的佐证,原因有三:
1. 验证策略是否真正跟踪双指令,而非只在固定指令下偶然成功
2. 培养调试习惯―训练loss下降不等于行为正确,play+交互slider是更直观的验收方式

3. Viser是mjlab生态的默认可视化入口,与 train 一样属于框架的常规用法
录屏可嵌入实验报告或作为zip附件(⻅§8.3)。
代码对应:uvrunplay...--viewerviser→§7.3;高度slider与球体标记→TODO1‒2采
样/metrics+TODO6奖励生效后的行为表现。
与实践3的对比
 实践3(HoSTSim2Sim) 实践4(本作业)
仿真入口 手写
deploy_mujoco_host_student.py 
mjlab train / play 
策略来源 预训练checkpoint部署 自己训练PPO策略
可视化 MuJoCo原生viewer ViserWebviewer+指令slider
核心技能 观测/动作空间映射 MDP设计+mjlab配置
2.1任务概述
在mjlab中加载UnitreeG1模型,机器人在平地上同时跟踪两类指令:
1. 速度指令 (v_x, v_y, ω_z) ―与baseline速度任务相同
2. ⻣盆绝对高度指令 h_cmd ∈ [0.45, 0.80] m―控制机器人蹲低或站高
训练成功后,策略应能:
•
按速度指令在平地上行走(前进、侧移、转向)
•
按高度指令调整⻣盆(root/pelvis)的世界坐标z
•
在Viser可视化中,橙色/⻘色球体标记目标高度,机器人实际高度应跟随变化
2.2指令空间(Command)
环境每 resampling_time_range 秒重新采样指令。联合指令向量可写为:
式(1)
代码块
c_t = [ v_x, v_y, ω_z, h_cmd ]
符号 配置键 采样方式 代码位置
1

(v_x, v_y, ω_z)  commands["velocity"
] 
UniformVelocityComm
andCfg 
velocity_env_cfg.p
y 
h_cmd  commands["base_heig
ht"] 
UniformBaseHeightCo
mmandCfg 
TODO3+
height_command.py 
TODO1‒2
高度指令采样(TODO1):
式(2)
代码块
h_cmd ~ Uniform(h_min, h_max),   h_min=0.45, h_max=0.80
高度跟踪metrics(TODO2):每步累积
式(3)
代码块
error_height ← error_height + |h_cmd - z_root| / max_command_step
其中 z_root = root_link_pos_w[:, 2] 为⻣盆世界坐标高度。
代码对应:
式(2)→TODO1_resample_command();
式(3)→TODO2_update_metrics();
命令注册→TODO3。
2.3观测空间(Observation)
策略网络分为Actor(部署可用)与Critic(训练专用,含特权信息)。
Actor观测项( velocity_env_cfg.py 中 actor_terms ,部分由G1配置扩展):
观测项 含义 维度(约)
base_lin_vel  基座线速度(IMU,带噪声) 3
base_ang_vel  基座⻆速度(IMU,带噪声) 3
projected_gravity  投影重力 3
1
1

joint_pos  关节位置(相对default) 29(G1)
joint_vel  关节速度 29
actions  上一时刻动作 29
command  速度指令 (v_x, v_y, ω_z)  3
height_command  ⻣盆高度指令 h_cmd  1(TODO4接入)
Critic额外特权观测:
观测项 含义 TODO
foot_height  足部离地高度 已实现
foot_air_time  足部腾空时间 已实现
foot_contact  足部是否接触地面 TODO10
foot_contact_forces  接触力(log压缩) 已实现
关键设计:Actor必须观测到 height_command ,否则策略无法知道当前目标蹲姿高度。TODO4
通过 generated_commands 将 base_height 命令接入actor/critic观测组。
代码对应:
height_command观测→TODO4;
foot_contact→TODO10。
2.4奖励设计(Reward)
跟踪类奖励统一采用高斯(指数)形式:
式(4)
代码块
r = exp( - error2 / std2 )
其中 std 已在 RewardTermCfg.params 中预填,你只需实现error计算与return。
奖励项 误差定义 weight(已配置) TODO
track_base_height  (h_cmd - z_root)2  1.0 5(接线)+6(实现)
1

track_linear_velocity  ||v_xy_cmd - v_xy|
2 + v_z2 
2.0 7
track_angular_velocity  (ω_z_cmd - ω_z)2
+ ||ω_xy||2 
2.0 8
高度跟踪奖励(TODO6,核心):
式(5)
代码块
height_error = (h_cmd - z_root)2
r_height = exp( - height_error / std2 )
线速度跟踪(TODO7):
式(6)
代码块
lin_vel_error = Σ(v_xy_cmd - v_xy_actual)2 + v_z_actual2
r_lin = exp( - lin_vel_error / std2 )
⻆速度跟踪(TODO8):
式(7)
代码块
ang_vel_error = (ω_z_cmd - ω_z_actual)2 + Σ(ω_xy_actual)2
r_ang = exp( - ang_vel_error / std2 )
说明:TODO7‒8与「蹲姿」无直接公式关系,但是行走所必需的基础奖励;高度任务在baseline
速度MDP上叠加高度指令与奖励,速度跟踪逻辑仍需你补全。
2.4.1奖励项四维分类(Task/Style/Reg/Penalty)
课件与评分要求奖励设计覆盖以下四个维度。请在代码注释与实验报告中对每一项标注所属维度及
设计意图。
维度 英文 含义 本任务代表项
任务 Task 跟踪外部指令 track_linear_velocit
y 、
1
2
1
2
1
2

track_angular_veloci
ty 、
track_base_height
(TODO5‒8)
⻛格 Style 步态/姿态⻛格 upright 、 pose
( variable_posture
)、 air_time 
正则 Reg 动作平滑、软约束 action_rate_l2 、
soft_landing 
惩罚 Penalty 硬约束、不良行为惩罚 dof_pos_limits 、
foot_clearance 、
foot_slip 、
foot_swing_height 、
body_ang_vel 、
angular_momentum 等
完整reward配置⻅ velocity_env_cfg.py 与 env_cfgs.py (TODO5接入
track_base_height )。
评分对应:
§11.1奖励设计合理性(40%)考察四维覆盖是否完整、Task项公式是否正确、高度与速度奖励是
否协调。
2.5课程学习(Curriculum)
速度指令采样范围随训练步数由易到难扩大(TODO9):
阶段 触发step lin_vel_x 范围 ang_vel_z 范围
Stage0 0 (-1.0,1.0) (-0.5,0.5)
Stage1 5000×24 (-1.5,2.0) (-0.7,0.7)
Stage2 10000×24 (-2.0,3.0) (保持Stage1)
step 以环境步为单位; 5000 * 24 表示约5000次PPOrollout(每次24步)后进入下一阶
段。
代码对应:
TODO9在velocity_env_cfg.py的curriculum["command_vel"]中补全Stage1、Stage2。
2.6MDP数据流图

代码块
flowchart TD
heightCmd["height_command.py\nTODO 1-2"] --> envCfg["env_cfgs.py\nTODO 3-5"]
envCfg --> rewards["rewards.py\nTODO 6-8"]
velCfg["velocity_env_cfg.py\nTODO 9"] --> train["PPO train"]
rewards --> train
obsPriv["observations.py\nTODO 10"] --> train
train --> play["play + Viser"]
从理论到代码的闭环:
代码块
环境 reset
→ [TODO 1] 采样 h_cmd                      (式 2)
→ [TODO 2] 更新 error_height metrics       (式 3)
→ [TODO 3] 注册 base_height 命令
→ [TODO 4] Actor/Critic 观测 height_command
→ 策略推理 → 关节动作
→ [TODO 6] r_height                        (式 5)
→ [TODO 7-8] r_lin, r_ang                  (式 6-7)
→ [TODO 5] 奖励管理器汇总
→ PPO 更新
→ [TODO 9] 扩大速度采样范围
→ [TODO 10] Critic 读取 foot_contact 特权信息
接下来,将介绍环境配置与代码结构,并给出10个TODO的详细实现要求。
3. 环境配置
前置要求:已完成实践1Linux+NVIDIAGPU基础环境
本节从下载作业zip→解压→安装依赖→自检逐步说明。按顺序完成即可开始TODO。
一键流程概览(细节⻅各小节):
代码块
# 1. 解压
mkdir -p ~/shenlan_hw4 && cd ~/shenlan_hw4
unzip /path/to/HW4_蹲姿行走作业.zip
# 2. 安装 uv(若未安装)
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
1
2
3
4
5
6
7
1
2
3
4
5
6
7
8
9
10
11
12
1
2
3
4
5
6

# 3. 安装 mjlab 依赖(在 mjlab/ 目录,需联网)
cd mjlab && uv sync --extra cu128
# 4. 自检
uv run list-envs
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run python -m pytest
tests/test_velocity_task.py -q
说明:作业zip不含预装虚拟环境(.venv)和训练日志,体积约25MB。PyTorch、MuJoCo、
Warp等大依赖会在你本机执行uvsync时联网下载(首次约3‒8GB,视网络速度需10‒30分
钟)。
3.1系统要求
项目 要求
操作系统 Linux(Ubuntu20.04+推荐;WSL2可用但Viser需额外配置)
GPU NVIDIAGPU(训练必需;建议RTX3060及以上)
显卡驱动 支持CUDA12.x( cu128 对应CUDA12.8版PyTorch)
磁盘空间 ≥15GB可用(依赖+训练checkpoint)
网络 首次安装需联网下载Python包
Python 3.10‒3.13(作业包指定3.13,由 uv 自动管理,无需系统预装)
检查GPU与驱动(可选):
代码块
nvidia-smi
若命令正常输出GPU型号与驱动版本,则硬件侧基本满足要求。
3.2获取与解压作业包
1. 从深蓝学院《人形机器人运动控制》课程第3章下载 HW4_蹲姿行走作业.zip 
2. 在终端进入你希望存放作业的目录,例如:
代码块
7
8
9
10
11
12
13
1

mkdir -p ~/shenlan_hw4
cd ~/shenlan_hw4
3. 解压(将 /path/to/HW4_蹲姿行走作业.zip 替换为实际路径):
代码块
unzip /path/to/HW4_蹲姿行走作业.zip
4. 确认解压后的目录结构如下:
代码块
~/shenlan_hw4/                    # 你选择的解压目录
└── mjlab/                        # 作业代码(所有命令在此目录下执行)
├── pyproject.toml            # 项目依赖定义
├── uv.lock                   # 锁定版本(保证可复现安装)
├── .python-version           # Python 3.13
├── src/mjlab/                # 源码(含 10 个 TODO)
├── tests/                    # 测试
├── scripts/                  # 辅助脚本
└── typings/                  # 类型 stub
注意:
•
zip中没有 .venv/ 、 .git/ 、 logs/ 、 __pycache__/ ,这些会在安装或运行后在本机
生成
•
后续所有 uv run train/play 命令均在 mjlab/ 目录下执行
3.3安装uv包管理器
mjlab使用uv管理Python版本与依赖。若尚未安装:
代码块
curl -LsSf https://astral.sh/uv/install.sh | sh
安装后重新打开终端,或执行:
代码块
source $HOME/.local/bin/env   # 或 source ~/.bashrc
1
2
1
1
2
3
4
5
6
7
8
9
1
1

验证:
代码块
uv --version
无报错即可进入下一步。
3.4安装mjlab依赖
进入作业代码目录并同步依赖(需联网,首次较慢):
代码块
cd ~/shenlan_hw4/mjlab          # 替换为你的实际路径
uv sync --extra cu128
参数 含义
uv sync  按 uv.lock 创建 .venv/ 并安装全部依赖
--extra cu128  安装CUDA12.8版PyTorch(GPU训练必需)
安装过程中uv会自动:
1. 下载并安装Python3.13(若本机没有)
2. 创建虚拟环境 mjlab/.venv/ 
3. 安装MuJoCo、PyTorch、NVIDIAWarp、Viser、RSL-RL等
无GPU、仅跑配置测试时(不能训练):
代码块
uv sync --extra cpu
常⻅安装问题:
现象 处理
uv: command not found  完成§3.3,确认 $HOME/.local/bin 在 PATH 中
下载PyTorch超时 检查网络;校园网可尝试代理或多次重试
1
1
2
1

CUDA/驱动不匹配 升级NVIDIA驱动;或联系助教确认GPU型号
磁盘空间不足 清理旧 .venv ;确保≥15GB可用
3.5快速自检
安装完成后,在 mjlab/ 目录下依次执行:
Step1―列出已注册任务
代码块
cd ~/shenlan_hw4/mjlab
uv run list-envs
预期输出包含:
代码块
Mjlab-Velocity-Flat-Unitree-G1
Mjlab-VelocityHeight-Flat-Unitree-G1
Step2―运行velocity配置测试
代码块
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run python -m pytest
tests/test_velocity_task.py -q
未完成TODO3‒5时,部分height相关测试预期失败;若出现ModuleNotFoundError或uvrun本
身报错,说明环境未装好,回到§3.4排查。
Step3―确认TODO可定位
代码块
grep -rn "【作业 TODO" src/mjlab/tasks/velocity/ | head
应能看到10处TODO标记。
环境OK的标志:
uvrunlist-envs输出两个G1任务ID
uvrunpython-c"importmjlab;importtorch;print(torch.cuda.is_available())"输出
True(GPU机器)
1
2
1
2
1
1

能在源码中搜到 【作业 TODO 
全部通过后,即可阅读§6作业任务开始实现。
安装完成后,建议熟悉三条mjlab常用命令:
命令 作用
uv run list-envs  列出已注册任务ID(确认环境装对)
uv run train <Task-ID> ...  启动GPU并行PPO训练
uv run play <Task-ID> --viewer viser ...  加载checkpoint,浏览器中Viser交互验证
3.6GPU与显存建议
默认训练配置使用4096个并行环境:
代码块
uv run train Mjlab-VelocityHeight-Flat-Unitree-G1 --env.scene.num-envs 4096
GPU显存 建议 num-envs 
≥24GB(如RTX4090) 4096
16GB 2048
12GB 1024(训练较慢)
4. 代码库结构
解压 HW4_蹲姿行走作业.zip 后,作业相关路径如下(以 ~/shenlan_hw4/ 为例):
代码块
~/shenlan_hw4/
└── mjlab/
├── src/mjlab/tasks/velocity/
│   ├── mdp/
│   │   ├── height_command.py      # TODO 1-2:高度指令采样与 metrics
│   │   ├── rewards.py             # TODO 6-8:跟踪奖励
│   │   └── observations.py        # TODO 10:foot_contact 特权观测
│   ├── config/g1/
1
1
2
3
4
5
6
7
8

│   │   ├── env_cfgs.py            # TODO 3-5:G1 高度任务接线
│   │   └── __init__.py            # 任务注册
│   ├── velocity_env_cfg.py        # TODO 9:速度课程 + 共享 MDP 工厂
│   └── HOMEWORK_TODO_INDEX.py     # TODO 索引(grep 用)
├── tests/test_velocity_task.py     # 自动评分参考
└── src/mjlab/scripts/              # train, play, list-envs 入口
4.1如何定位TODO
在 mjlab/ 目录下:
代码块
grep -rn "【作业 TODO" src/mjlab/tasks/velocity/
grep -rn "HOMEWORK_TODO_" src/mjlab/tasks/velocity/
每个TODO使用 >>> HOMEWORK_TODO_N_START / <<< HOMEWORK_TODO_N_END 标记边
界。
每处TODO下方有中文提示;再下方 # --- 实现提示 --- 为非可执行的步骤/概念指引,不可直
接copy-paste运行。请结合§6与§2理论自行实现;删除 raise NotImplementedError 后
填入你的代码。
4.3mjlab配置层级(阅读导览)
完成TODO时,建议理解以下mjlab配置层级(只读,无需修改):
代码块
任务 ID(如 Mjlab-VelocityHeight-Flat-Unitree-G1)
└─ config/g1/__init__.py          # 注册任务 → 指向 env_cfgs 工厂函数
└─ env_cfgs.py               # G1 专用:传感器、TODO 3-5 接线
└─ velocity_env_cfg.py  # 共享 MDP 模板:obs/reward/curriculum 默认值
└─ mdp/*.py        # 各 term 的具体实现(你的 TODO 1-2, 6-8,
10)
•
make_velocity_env_cfg() ―所有velocity任务的MDP模板(观测项、奖励项、PPO相
关配置)
•
unitree_g1_flat_height_env_cfg() ―在G1flat配置之上叠加高度命令/观测/奖励
(TODO3‒5)
•
Manager―运行时按cfg实例化CommandManager、ObservationManager、RewardManager
等
9
10
11
12
13
14
1
2
1
2
3
4
5

4.4主任务与baseline对比
任务ID 说明
Mjlab-Velocity-Flat-Unitree-G1  仅速度跟踪(baseline,无高度TODO)
Mjlab-VelocityHeight-Flat-Unitree-G1  本作业主任务―速度+⻣盆高度
5. MDP与训练流程概览
5.1训练流程(mjlab+Warp并行)
代码块
uv run train Mjlab-VelocityHeight-Flat-Unitree-G1
│
├─ mjlab 加载 env cfg,Warp 在 GPU 上创建 4096 个并行 MuJoCo 实例
├─ 每步:CommandManager 采样/保持指令 → ObservationManager 计算 obs
├─ 每步:策略推理 → 物理步进 → RewardManager 调用 track_*(TODO 6-8)
├─ 每 rollout:RSL-RL PPO 更新 Actor-Critic
└─ 定期保存 checkpoint → logs/rsl_rl/g1_velocity_height/<run>/
4096个并行环境意味着每步同时采集4096条transition,这是mjlab/Warp相对「单环境MuJoCo
脚本」的核心优势——同样的wall-clock时间内⻅到更多样本,人形locomotion策略通常在2‒4万
iter内可⻅可用行为。
5.2Play验证流程(Viser)
代码块
uv run play ... --viewer viser
│
├─ mjlab 加载 checkpoint 与 env cfg(单环境或少量 env)
├─ 启动 Viser 本地 Web 服务,浏览器打开 3D 视图
├─ GUI:速度 slider + 高度 slider(交互式改指令)
├─ debug_vis:橙色/⻘色球体标记 base_height 目标/实际高度
└─ 录屏(建议)→ outputs/play_demo.mp4,助评 §7.4 / §11.1
Viser与训练共用同一套envcfg,因此play中slider的行为直接反映你在TODO1‒6中的实现是否
正确。若高度slider无效,优先排查TODO3‒4接线与TODO6奖励。
1
2
3
4
5
6
7
1
2
3
4
5
6
7

5.3学生需实现的10步在流程中的位置
流程阶段 对应TODO
指令采样(reset/定时重采样) TODO1,2
环境配置(命令/观测/奖励注册) TODO3,4,5
每步奖励计算 TODO6,7,8
训练过程中扩大速度范围 TODO9
Critic特权观测 TODO10
6. 作业任务(10个TODO)
打开 mjlab/src/mjlab/tasks/velocity/ 下各文件,找到10处 【作业 TODO N/10】 标
记,按推荐顺序完成实现。
说明:本节TODO为实现指引与必做前提,帮助你搭好可训练的MDP;最终成绩不按TODO逐项给
分,而以§11评分细则中的奖励设计、蹲走性能、消融分析与代码规范四维评定。
建议顺序:TODO1→2→3→4→5→6→7→8→9→10
优先级 TODO 主题 文件
核心 1‒2 高度指令逻辑 height_command.py 
核心 3‒5 环境接线 env_cfgs.py 
核心 6 高度跟踪奖励 rewards.py 
配套 7‒8 速度跟踪奖励 rewards.py 
配套 9‒10 课程+特权obs velocity_env_cfg.py
, observations.py 
TODO1:高度指令均匀采样
目标文件: height_command.py 
函数: UniformBaseHeightCommand._resample_command() 

理论对应:式(2)
简要提示:
•
在 cfg.ranges.height 给定的 (h_min, h_max) 范围内均匀随机采样
•
使用已创建的 r = torch.empty(len(env_ids), device=self.device) 
•
写入 self.height_command[env_ids, 0] 
•
删除 raise NotImplementedError 后填入实现
验证标准:
•
函数不再抛出 NotImplementedError 
•
采样值落在 [0.45, 0.80] 内
•
训练/play时Viser中高度slider可正常工作
常⻅错误:
•
忘记指定 env_ids 索引,导致只更新了部分环境
•
使用 random.uniform 而非 torch 向量化采样
TODO2:高度跟踪误差metrics
目标文件: height_command.py 
函数: UniformBaseHeightCommand._update_metrics() 
理论对应:式(3)
简要提示:
•
actual_height = self.robot.data.root_link_pos_w[:, 2] 
•
height_error = torch.abs(self.height_command[:, 0] - actual_height) 
•
累积: self.metrics["error_height"] += height_error / max_command_step 
•
更新: self.metrics["target_height_mean"] = self.height_command[:, 0] 
验证标准:
•
训练日志中可看到 error_height 相关metrics
•
无 NotImplementedError 
常⻅错误:
•
使用 .item() 或Pythonfloat破坏批量张量运算
•
忘记除以 max_command_step 导致metrics数值过大

TODO3:注册base_height命令
目标文件: env_cfgs.py 
函数: unitree_g1_flat_height_env_cfg() 
理论对应:式(1)中 h_cmd 的配置入口
简要提示:
•
向 cfg.commands 注册 "base_height" ,使用 UniformBaseHeightCommandCfg 
•
参考 velocity_env_cfg.py 中 commands["velocity"] 的注册模式
•
entity_name="robot" 与scene中机器人实体一致; ranges.height ⻅§2.2
•
resampling_time_range 控制高度指令重采样间隔
验证标准:
•
test_g1_velocity_height_task_has_commands 通过
•
load_env_cfg("Mjlab-VelocityHeight-Flat-Unitree-G1").commands 含
"base_height" 
常⻅错误:
•
在 unitree_g1_flat_env_cfg() 而非 unitree_g1_flat_height_env_cfg() 中注
册
•拼写错误: base_heigh / height_base 
TODO4:接入height_command观测
目标文件: env_cfgs.py 
函数: unitree_g1_flat_height_env_cfg() 
理论对应:§2.3Actor观测表
简要提示:
•
完善 height_command_obs : params["command_name"] 须与TODO3注册的
commands键一致
•
将 height_command 加入actor与critic的 cfg.observations[...].terms 
•
func=envs_mdp.generated_commands 从命令管理器读取当前指令
验证标准:
•
test_g1_velocity_height_task_has_observations_and_rewards 通过
•
"height_command" in cfg.observations["actor"].terms 
常⻅错误:

•
command_name 与TODO3中注册的键不一致(必须均为 "base_height" )
•
只接入actor忘记critic
TODO5:注册track_base_height奖励项
目标文件: env_cfgs.py 
函数: unitree_g1_flat_height_env_cfg() 
理论对应:式(5)的配置入口
简要提示:
•
向 cfg.rewards 注册 "track_base_height" ,使用 RewardTermCfg 
•
func=mdp.track_base_height 指向TODO6将实现的函数
•
params 含 command_name 与 std ; weight ⻅§2.4/课件预填值
验证标准:
•
"track_base_height" in cfg.rewards 
•
训练启动后奖励项列表含 track_base_height (完成TODO6后实际产生非NaN奖励)
常⻅错误:
•
在未完成TODO6时期望训练reward正常(会 NotImplementedError )
•
修改weight/std导致与参考策略不一致(本作业不要求调参)
TODO6:高度跟踪奖励(核心)
目标文件: rewards.py 
函数: track_base_height() 
理论对应:式(5)
简要提示:
•
command = env.command_manager.get_command(command_name) 已提供
•
actual_height = asset.data.root_link_pos_w[:, 2] 
•
height_error = torch.square(command[:, 0] - actual_height) 
•
return torch.exp(-height_error / std**2) 
•
返回shape为 [num_envs] 的一维张量
验证标准:
•
无 NotImplementedError 

•
训练时 track_base_height 奖励为合理正值(约0‒1)
•
Play时改变高度slider,⻣盆高度跟随
常⻅错误:
•
使用bodyframe高度而非世界坐标 root_link_pos_w[:, 2] 
•
忘记平方: abs 而非 square 仍有一定效果但公式不符
TODO7:线速度跟踪奖励
目标文件: rewards.py 
函数: track_linear_velocity() 
理论对应:式(6)
简要提示:
•
actual = asset.data.root_link_lin_vel_b 已提供(bodyframe)
•
xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]),
dim=1) 
•
z_error = torch.square(actual[:, 2]) (惩罚vertical漂移,指令z速度为0)
•
lin_vel_error = xy_error + z_error 
•
return torch.exp(-lin_vel_error / std**2) 
验证标准:
•
无 NotImplementedError 
•
训练能正常进行,机器人可行走
常⻅错误:
•
只跟踪xy忘记z漂移惩罚
•
使用世界frame速度而非 root_link_lin_vel_b 
TODO8:⻆速度跟踪奖励
目标文件: rewards.py 
函数: track_angular_velocity() 
理论对应:式(7)
简要提示:
•
actual = asset.data.root_link_ang_vel_b 已提供

•
z_error = torch.square(command[:, 2] - actual[:, 2]) (yaw⻆速度跟踪)
•
xy_error = torch.sum(torch.square(actual[:, :2]), dim=1) (惩罚
roll/pitch⻆速度)
•
ang_vel_error = z_error + xy_error 
•
return torch.exp(-ang_vel_error / std**2) 
验证标准:
•
无 NotImplementedError 
•
训练时转向指令可跟踪
常⻅错误:
•
混淆 command[:, 2] 与 actual[:, 2] 的顺序
•
对xy⻆速度也做指令跟踪(应为惩罚接近0,而非跟踪非零指令)
TODO9:速度指令课程学习
目标文件: velocity_env_cfg.py 
区域: curriculum["command_vel"] 
理论对应:§2.5课程表
简要提示:
•
在 velocity_stages 列表中追加两个阶段(Stage0已给出)
•
Stage1: {"step": 5000 * 24, "lin_vel_x": (-1.5, 2.0), "ang_vel_z":
(-0.7, 0.7)} 
•
Stage2: {"step": 10000 * 24, "lin_vel_x": (-2.0, 3.0)} ( ang_vel_z 可
省略,沿用上一阶段)
验证标准:
•
配置可正常 load_env_cfg ,无语法错误
•
训练日志中后期速度指令范围扩大
常⻅错误:
•
step 写为 5000 而非 5000 * 24 
•
覆盖Stage0而非追加到列表
TODO10:足部接触特权观测(Critic)

目标文件: observations.py 
函数: foot_contact() 
理论对应:§2.3Critic特权观测
简要提示:
•
sensor_data.found 已assert非None
•
返回 (sensor_data.found > 0).float() ―形状 [num_envs, num_feet] 
•
该观测仅Critic可⻅(actor观测组中无foot_contact,配置已写好)
验证标准:
•
无 NotImplementedError 
•
训练Critic可正常收敛(完整训练后play效果更稳定)
常⻅错误:
•
返回bool而非floattensor
•
使用错误的contact字段(应为 found 而非 force )
7. 运行与验证
7.1单元/配置测试
完成TODO3‒5后,height相关配置测试应通过:
代码块
cd mjlab
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run python -m pytest
tests/test_velocity_task.py -q
关键测试项:
测试函数 验证内容
test_g1_velocity_height_task_has_command
s 
TODO3: base_height 命令
test_g1_velocity_height_task_has_observat
ions_and_rewards 
TODO4‒5: height_command obs+
track_base_height reward
说明:未完成TODO3‒5时,上述测试预期失败。全部TODO完成后应全部通过。
1
2

7.2训练
代码块
cd mjlab
uv run train Mjlab-VelocityHeight-Flat-Unitree-G1 --env.scene.num-envs 4096
•
日志目录: logs/rsl_rl/g1_velocity_height/<timestamp>/ 
•
建议训练≥20000iter再用于实验报告、蹲走性能验收与checkpoint附件
•
可用TensorBoard或终端打印观察 error_height 、 track_base_height 等指标
7.3Play验证(Viser)
代码块
uv run play Mjlab-VelocityHeight-Flat-Unitree-G1 \
--checkpoint-file logs/rsl_rl/g1_velocity_height/<run>/model_29999.pt \
--viewer viser
命令启动后,终端会打印Viser本地URL(通常为 http://localhost:8080 )。在浏览器中打开
即可。
Viser操作要点:
1. 在GUI面板找到velocity与base_height相关slider
2. 先固定速度、只调高度―确认蹲低/站高(验证TODO1,4,6)
3. 再固定高度、给非零速度―确认蹲姿行走
4. 观察⻣盆处橙色(实际)/⻘色(目标)球体是否对⻬
5. 强烈建议录屏,用于§7.4蹲走性能验收与实验报告
7.4蹲走性能验收(评分用)
课件要求:在h=0.5m下稳定行走≥10s。按以下步骤自测(助评§11.1蹲走性能30%):
1. 启动Viserplay(§7.3),加载自训练checkpoint
2. 将base_heightslider设为0.5m
3. 给非零前进速度(如 v_x ≈ 0.5–1.0 m/s )
4. 观察机器人连续行走≥10s,不倒地,⻣盆高度接近0.5m
5. 在实验报告中记录:checkpointiter、速度指令、是否达标;建议附Viser录屏
1
2
1
2
3

等级(自评参考) 现象
达标 h=0.5m下连续行走≥10s,无明显失稳
部分达标 能蹲走但<10s或偶发倒地
未达标 无法蹲走或无法维持0.5m高度
7.5训练曲线导出(报告用)
实验报告须包含高度跟踪误差、速度跟踪误差、总回报三类曲线。数据来源:
曲线 来源 说明
高度跟踪误差 error_height metric TODO2在 height_command.py 
中实现;训练日志/TensorBoard中
可⻅
速度跟踪误差 track_linear_velocity /
track_angular_velocity 奖励
或相关metrics
终端训练输出或TensorBoard
总回报 Episodereward/ mean_reward  logs/rsl_rl/g1_velocity_hei
ght/<run>/ 下日志;若启用W&B
可从网⻚导出
导出方式(任选其一):
代码块
# 训练日志目录(具体文件名因 run 而异)
ls logs/rsl_rl/g1_velocity_height/<run>/
# 若配置了 TensorBoard
tensorboard --logdir logs/rsl_rl/g1_velocity_height/
将曲线截图嵌入实验报告即可;消融对比(§8.2)中不同方案也建议使用相同指标便于横向比较。
7.6预期现象
•
机器人平地行走,同时跟踪速度指令
•
⻣盆高度随 base_height 指令在0.45‒0.80m范围内变化
•
Viser中橙色(实际)/⻘色(目标)球体高度一致
•
终端无 NotImplementedError 
1
2
3
4
5

7.7调试表
现象 可能原因 排查方向
NotImplementedError  对应TODO未实现 grep NotImplementedError
src/mjlab/tasks/velocity/ 
高度不跟踪 TODO4或6错误 检查
command_name="base_height" 
与 root_link_pos_w[:, 2] 
测试缺 base_height  TODO3未注册 运行pytest单测
训练reward全NaN TODO6‒8公式错误 打印rewardterm中间值
机器人不行走 TODO7‒8未实现 检查速度奖励是否抛出异常
checkpoint无法load 训练未完成或路径错误 确认 model_*.pt 存在
8. 提交要求
请将奖励函数代码与实验报告打包为 用戶名-实践4.zip 提交(格式⻅§8.4)。
8.1提交内容(必交)
序号 内容 格式 说明
1 奖励函数相关代码

Python源文件 至少含 rewards.py
(TODO6‒8)及
env_cfgs.py (TODO
5接线);建议提交完整
mjlab/src/mjlab/task
s/velocity/ 目录。每
项奖励须有注释说明设计
意图与所属维度
(Task/Style/Reg/Penal
ty)
2 实验报告 PDF或Markdown 结构⻅§8.2,建议命名
用戶名-实践4-报告.pdf 
8.2实验报告结构(必含)

1. 奖励函数设计思路―按Task/Style/Reg/Penalty四维组织;说明蹲姿+速度双指令MDP的整
体reward结构
2. 权重选择依据―对照 velocity_env_cfg.py / env_cfgs.py 中预填的 weight 、
std ;解释为何如此配置(即使未改代码也须分析)
3. 消融实验―至少2组不同设计方案对比,例如:
◦
方案A:无 track_base_height (或weight=0)vs方案B:完整高度奖励(主方案)
◦
或不同reward组合/权重比例的分析或短训对比
◦
每组须有对比指标(如 error_height 、总回报、蹲走是否成功)与结论
4. 训练曲线―至少包含:
◦
高度跟踪误差( error_height )
◦
速度跟踪相关误差或奖励
◦
总回报(episodereward)
◦
截图来源:终端日志/TensorBoard/W&B(⻅§7.5)
8.3建议附件(助评「蹲走性能30%」)
以下非课件必交项,但强烈建议提供,便于助教验收§11.1:
附件 说明
自训练 model_*.pt  复现实验与play验证
Viser录屏(mp4) h_cmd=0.5m下稳定行走≥10s(⻅§7.4);可嵌
入报告或单独放入zip
8.4打包示例
代码块
cd ~/shenlan_hw4
zip -r 用戶名-实践4.zip \
mjlab/src/mjlab/tasks/velocity/ \
用戶名-实践4-报告.pdf \
outputs/play_demo.mp4 \
logs/rsl_rl/g1_velocity_height/<run>/model_29999.pt
后两项(录屏、checkpoint)为建议附件,可按实际情况取舍。
8.5提交前检查清单
1
2
3
4
5
6

10个TODO均已实现,无NotImplementedError(计分前提,⻅§11.3)
奖励代码中每项reward有设计意图注释(含Task/Style/Reg/Penalty标注)
实验报告含设计思路、权重依据、消融≥2组、训练曲线四部分
已完成h=0.5m蹲走≥10s自测(建议附录屏)
zip内含代码+实验报告(必交)
压缩包命名符合 用戶名-实践4.zip 规范
评分标准⻅评分细则。
9. 评分细则
总分:100分
本作业按课件四个维度评定,与§8提交要求对⻬。助教依据奖励代码+实验报告综合打分;
checkpoint/Viser录屏作为蹲走性能的辅助佐证。
11.1分值分配
评分项 分值 考察内容
奖励设计合理性 40% 覆盖Task/Style/Reg/Penalty四
维;公式与注释清晰;高度+速度
Task奖励协调
蹲走性能 30% h=0.5m下稳定行走≥10s
(Viser录屏或报告内说明+曲线佐
证)
消融分析质量 20% ≥2组设计方案;有对比指标/曲线
/结论
代码规范与注释 10% 命名与结构;每项奖励的设计意图注
释(含四维标注)
合计 100% —
11.2各维度评分标准
奖励设计合理性(40%)
得分 标准

36‒40分 Task/Style/Reg/Penalty四维覆盖完整;TODO6‒8公式正
确;报告与代码注释一致;高度与速度reward分工清晰
20‒35分 四维均有涉及但某维分析偏薄;或Task公式minor错误;权
重依据论述不完整
0‒19分 缺整维分析;或 NotImplementedError 未消除;reward
设计明显不合理
蹲走性能(30%)
得分 标准
27‒30分 h=0.5m下连续稳定行走≥10s,有录屏或报告内清晰说明
测试条件与结果
15‒26分 能蹲走但时⻓不足10s,或高度跟踪误差偏大
0‒14分 无法蹲走/无法维持0.5m/无性能说明且训练曲线显示未收
敛
消融分析质量(20%)
得分 标准
18‒20分 ≥2组方案对比清晰;有定量指标或曲线;结论与设计理论一
致
10‒17分 有两组对比但指标或结论较粗糙;或仅定性分析
0‒9分 无消融/仅一组/与reward设计无关
代码规范与注释(10%)
得分 标准
9‒10分 代码可读;TODO实现处及reward项均有设计意图注释;无
冗余deadcode
5‒8分 能运行但注释不足或四维标注缺失
0‒4分 代码混乱/大量未注释粘贴/仍含 NotImplementedError 

11.3计分前提
以下情况影响评定上限或整体不合格:
情况 处理
缺实验报告 整体不合格或总分上限≤40分
10个TODO未全部实现(含
NotImplementedError )
奖励设计与蹲走性能项上限各扣至50%;代
码规范≤4分
无录屏但报告有h=0.5m测试说明+曲线 可正常评蹲走性能,凭证据给分
仅交代码、无报告 不予完整评分
11.4提交物要求(计分前提)
以下两项缺一不可:
1. 奖励函数相关代码―含TODO实现的Python源文件,reward注释完整
2. 实验报告―PDF或Markdown,含§8.2四部分
打包格式: 用戶名-实践4.zip 
建议附件:checkpoint、Viser录屏(h=0.5m蹲走≥10s)
10. FAQ
Q1:为什么要观测 height_command ?
A:策略是指令跟踪型RL:Actor必须知道当前目标高度 h_cmd 才能输出合适的蹲姿动作。若只观
测本体状态而不观测指令,MDP变为「盲猜」目标,无法训练。
Q2: track_base_height 与velocity奖励是什么关系?
A:高度奖励(TODO6)是本作业的核心新增(Task维);线速度/⻆速度奖励(TODO7‒8)是行
走能力的基础(Task维)。两者加权求和构成总reward。须在实验报告中按§2.4.1阐述各维设计意
图与权重依据。
Q3:TODO7‒8与蹲姿有什么关系?
A:无直接公式关系,但没有速度跟踪奖励,机器人无法稳定行走,蹲姿行走任务也无法完成。可以理
解为在baseline速度MDP上叠加高度维度。
Q4:checkpoint和录屏必须交吗?
A:课件必交为奖励代码+实验报告。checkpoint与Viser录屏为建议附件,用于助评「蹲走性能
30%」;若无录屏,须在报告中用文字+曲线说明h=0.5m蹲走是否达标。须为自训练策略,不可

用他人checkpoint冒充。
Q5:pytest报ROS插件错误怎么办?
A:使用 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 前缀运行pytest(⻅§3.5)。
Q6:zip里没有 .venv ,是正常的吗?
A:正常。作业包只含源码与 uv.lock ,不含虚拟环境(否则体积达数GB)。解压后必须在
mjlab/ 下执行 uv sync --extra cu128 生成本地 .venv/ 。
Q7:解压后应该 cd 到哪个目录?
A:所有 uv run train/play/list-envs 命令均在 mjlab/ 目录执行。
Q8:为什么要学mjlab,而不是继续写MuJoCo脚本?
A:作业2的脚本式部署适合理解单策略、单环境的推理链路;本作业的RL训练需要大规模并行采
样与MDP模块化配置,手写成本过高。mjlab将MuJoCo精度与Warp并行结合,且被人形
locomotion社区广泛采用——本作业让你用最小任务量熟悉这一工业/科研界常用栈,而不仅是完成
一次公式推导。
Q9:Viser打不开的常⻅原因?
A:检查防火墙是否拦截本地端口;确认 --viewer viser 参数已加;在无图形界面的远程服务器
上,可能需要SSH端口转发(如 ssh -L 8080:localhost:8080 )后在本地浏览器访问。
11. 参考资料
1. mjlab官方仓库
https://github.com/mujocolab/mjlab―框架设计与任务注册方式
2. Viser可视化
https://github.com/nerfstudio-project/viser―Web3Dviewer;本作业通过 play --viewer
viser 调用
3. TODO快速索引
mjlab/docs/HOMEWORK_TODO.md 
4. RSL-RL/PPO
本作业使用on-policyPPO训练;checkpoint格式为 model_<iter>.pt 
5. uv包管理器
https://docs.astral.sh/uv/―安装与 uv sync 用法
6. MuJoCo文档
https://mujoco.readthedocs.io/―物理引擎与接触建模原理

7. NVIDIAWarp
https://github.com/NVIDIA/warp―GPU并行计算;mjlab用它批量驱动MuJoCo实例
如有疑问,请在课程群联系助教。祝训练顺利,期待看到你的G1蹲姿行走!

<!-- course-full-migration:phyai:40-人形机器人运动控制-bc95bc8e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 40-人形机器人运动控制 · 1实践5：基于分层强化学习的人形机器人导航

实践5:基于分层强化学习的人形机器人导航
深蓝学院《人形机器人运动控制》课程第4章
课程链接:https://www.shenlanxueyuan.com/course/864
1. 作业目标
本作业基于IsaacLab、RSL-RL与UnitreeG1(29DoF),实现一个两层分层强化学习导航系统:
•
高层导航策略(需要训练):根据目标、局部高度感知和机器人状态输出速度指令;
•
低层运动控制策略(已提供并冻结):将速度指令转换为29维关节位置动作。
代码块
目标与局部感知
│
▼
高层 PPO planner ── (vx, vy, yaw_rate) ──► 冻结低层策略 ──► 29维关节动作 ──►
G1
▲
pretrained/g1_29dof_lowlevel/policy.pt
1
2
3
4
5
6

本作业不要求:
•
重新训练低层运动控制策略;
•
从零设计低层locomotionreward;
•
重复安装IsaacSim、IsaacLab或UnitreeG1模型资产;
•
从零实现一套通用路径规划器。
本作业要求:
1. 完成7个代码TODO,理解高层observation与冻结低层controller的连接方式;
2. 在静态预构建地图上训练 HRL-Baseline ;
3. 理解高层、低层与物理仿真的不同控制频率;
4. 至少选择一个开放方向,将baseline推向更难的导航场景;
5. 在相同训练预算下完成定量与定性对比。
本次作业分为2大部分:
•
Part1基础实现:50分;
•
Part2开放探索:50分。
完成本作业后,你应当具备以下能力:
能力 你应当能够解释或完成
分层建模 为什么导航规划与全身运动控制适合使用不同状态、动作和时间尺度

策略复用 如何将冻结的低层locomotionpolicy接入新的高层任务
接口设计 为什么速度指令是比29维关节动作更紧凑、可检查的层间接口
观测设计 高层为何同时需要目标、局部地形、本体状态和控制历史
实验分析 如何在固定预算下比较baseline与更难任务,并分析失败模式
课程学习 当地图、障碍或目标难度提高时,何时需要curriculumlearning
2. 作业背景
2.1 为什么使用分层强化学习
直接让单个策略从地图观测输出29个关节动作,既要学习避障与目标规划,又要学习平衡和步态,会
把⻓时程决策与高频稳定控制耦合在同一个搜索空间中。分层强化学习(Hierarchical
ReinforcementLearning,HRL)利用时间抽象和状态/动作抽象,将复杂任务拆成多个可复用的子问
题[1,2]:
•
低层策略专注于短时间尺度的稳定行走;
•
高层策略专注于较⻓时间尺度的目标导航与避障。
在低层技能已经可用时,高层不必重新探索每一种关节级步态,因此通常能减少当前任务中无效的探
索,并通过技能复用提高训练效率。需要注意:HRL并不无条件保证样本效率更高;收益依赖于层间
接口是否合适、低层技能是否覆盖任务需求,以及预训练成本能否在多个任务间摊销[1]。
三维速度命令 (vx, vy, yaw_rate) 还提供了可解释的层间接口:可以直接检查高层要求机器人
往哪里走、命令是否饱和,以及失败来自规划层还是运动层。这类“高层负责语义/子目标,低层负责
连续控制”的解耦也广泛出现在分层VLA和通才机器人系统中[4]。它们与本作业并非同一种训练算
法,但共享相似的模块化思想。
在机器人导航中,类似的层级设计也可将学习式局部导航器与鲁棒locomotioncontroller连接起来,
在复杂地形和障碍环境中分别处理移动决策与运动执行[5]。
方法 策略输出 优点 主要挑战
端到端单策略 29维关节动作 接口少、可联合优化 ⻓短时间尺度耦合,探索
与归因困难
本作业HRL 高层3维速度;低层29
维关节目标
复用locomotion、接口
清晰、便于分层调试
受低层能力边界和接口设
计约束
经典Options/技能层级 高层选择temporally
extendedaction
可组合和复用技能[3] 技能发现与终止条件设计
较难
2.2 与其他实践的关系

•
实践1:宇树G1仿真环境搭建与基础功能验证已完成IsaacSim、IsaacLab、
unitree_rl_lab 与G1模型资产的安装。本实践可直接复用该环境。
•
低层策略由 Unitree-G1-29dof-LowLevel 任务训练。本实践把它视为已经掌握的运动技
能,只训练上层导航策略(如果你感兴趣,也可以自己训练更好的底层策略!我们提供的预训练权
重训练了4w轮)。
2.3 冻结的低层策略
随作业提供的低层策略位于:
代码块
pretrained/g1_29dof_lowlevel/
├── policy.pt          # 导航任务实际加载的 TorchScript 策略
└── params/            # 训练配置快照
导航训练中只进行推理,不对低层策略反向传播,也不更新其参数。
关键约束:
1. 高层速度指令必须裁剪到低层策略熟悉的范围;
2. 推理推荐使用 torch.inference_mode() ;
其中本体观测采用5帧历史。
2.4 理论与代码对应
数据流环节 输入→输出 主要代码位置
高层观测 目标、地形、本体状态、控制历史→
actorobservation
tasks/navigation/mdp/observ
ations.py ;
navigation_env_cfg.py 
高层动作桥接 3维速度动作→裁剪后的低层速度命令 tasks/navigation/mdp/pre_tr
ained_policy_action.py 
冻结低层推理 低层观测历史→29维关节目标 PreTrainedPolicyAction ;
pretrained/g1_29dof_lowleve
l/policy.pt 
任务与算法配置 scene、command、reward、
termination、PPO
navigation_env_cfg.py ;
agents/rsl_rl_ppo_cfg.py 
训练与评估入口 taskID+配置→日志/checkpoint/可视
化
scripts/rsl_rl/train.py ;
scripts/rsl_rl/play.py 
1
2
3

上述路径均相对于:
代码块
source/unitree_rl_lab/unitree_rl_lab/
2.5 两个导航任务
TaskID 作业⻆色 地图与目标 Curriculum
Unitree-G1-29dof-
Navigation-HRL-
Baseline 
Part1baseline/Part2
对照组
三种静态预构建地图;每
episode一个5‒10m目
标;进入0.5m成功半径
即结束
无

Unitree-G1-29dof-
Navigation-HRL-
Extension 
开放题参考模板 每次reset随机生成混合
障碍;⻓距离、多目标
障碍数量curriculum
HRL-Baseline 是本作业的baseline。它并不随机生成新地图:三种模板在环境启动时分配给各并
行环境,并在后续episode中保持不变。它使用2×2maxpooling将1092维高度扫描压缩为273
维,以降低高层网络输入规模。
HRL-Extension 不是要求直接完成的第二份作业,而是一个可运行的扩展参考。重点阅读它如何
随机布置障碍、如何增加障碍数量,以及如何配置curriculum。
3. 环境配置
实践1已安装IsaacSim、IsaacLab、Unitree模型资产并创建conda环境;本实践只安装完整学生作
业包中的Pythonpackage,并做增量更新。若实践1的基础任务尚不能运行,请先回到实践1排查,不
要在两个仓库之间逐文件覆盖。
3.1 系统要求
•
Linux(推荐Ubuntu22.04或更新版本);
•
NVIDIAGPU与兼容的驱动;
•
IsaacSim5.1或更新(推荐5.1);
•
IsaacLab2.3.2或更新(推荐3.0.0);
•
能够运行原生UnitreeG1USD资产。
3.2 作业包与工作目录
1

本实践直接使用课程提供的 unitree_rl_lab_student.zip 。压缩包已经包含完整代码、低层
TorchScript权重和可选ONNX文件,不需要Gitclone,也不需要GitLFS。
先检查压缩包完整性,再解压到一个新建的空目录。以下路径仅为示例:
代码块
# 1. 检查压缩包;最后应显示 No errors detected
unzip -t /path/to/unitree_rl_lab_student.zip
# 2. 创建新的目标目录。若目录已存在,请换一个新目录,不要覆盖旧作业包
mkdir ~/projects/unitree_rl_lab_student
# 3. 解压。压缩包内部已经包含顶层 unitree_rl_lab/ 目录
unzip /path/to/unitree_rl_lab_student.zip -d ~/projects/unitree_rl_lab_student
# 4. 进入仓库根目录
cd ~/projects/unitree_rl_lab_student/unitree_rl_lab
正确目录结构如下:
代码块
unitree_rl_lab_student/unitree_rl_lab/    # 以下命令的工作目录
├── unitree_rl_lab.sh
├── pretrained/g1_29dof_lowlevel/
│   ├── policy.pt                         # 已包含在课程压缩包中,训练/play 实际加
载
│   ├── policy.onnx                       # 已包含,可选检查/部署,本作业不加载
│   └── params/
├── source/unitree_rl_lab/unitree_rl_lab/
│   └── tasks/navigation/                 # 7 个 TODO
├── scripts/
└── logs/                                 # 训练后生成,不提交
本作业包已经包含匹配的navigation、locomotion、训练入口和配置;它只复用实践1创建的运行环
境。
3.3 增量安装
保持当前目录为含 unitree_rl_lab.sh 的作业包根目录,激活实践1创建的conda环境,并指向
实践1的IsaacLab:
代码块
conda activate env_isaaclab
1
2
3
4
5
6
7
8
9
10
11
1
2
3
4
5
6
7
8
9
10
1

export ISAACLAB_PATH=~/projects/IsaacLab  # 按实践1的实际路径修改
./unitree_rl_lab.sh -i
如果实践1使用了其他conda环境名或IsaacLab路径,请替换示例值。 -i 只增量安装本作业的
Pythonpackage;Unitree模型目录等资产配置沿用实践1。
unitree_rl_lab.sh 中可能仍会执行一条兼容Git仓库发布方式的 git lfs install ;课程
压缩包运行并不依赖它,因为实际权重已经随zip解压。安装是否成功应以editablepackage安装完
成及下一节任务注册结果为准。
3.4 快速自检
以下命令均在作业包根目录执行。
Step1:确认任务注册。
代码块
./unitree_rl_lab.sh -l
预期至少包含:
代码块
Unitree-G1-29dof-LowLevel
Unitree-G1-29dof-Navigation-HRL-Baseline
Unitree-G1-29dof-Navigation-HRL-Extension
Step2:确认低层checkpoint。
代码块
test -s pretrained/g1_29dof_lowlevel/policy.pt \
&& echo "low-level policy: OK" \
|| echo "ERROR: policy.pt missing or empty"
课程压缩包中已经包含 pretrained/g1_29dof_lowlevel/policy.pt (约1.7MB)和
policy.onnx 。若上一步输出 ERROR ,说明解压目录不完整、使用了旧目录,或下载的压缩包损
坏。不要执行 git lfs pull ,也不要从网络下载其他模型替代;应重新执行:
代码块
unzip -t /path/to/unitree_rl_lab_student.zip
2
3
1
1
2
3
1
2
3
1

确认压缩包无错误后,将它重新解压到一个新的空目录,再从新目录执行§3.3。不要覆盖一个已经修
改过TODO的目录;如需保留代码,先单独备份你修改的3个作业文件。
Step3:确认GPU与关键依赖。
代码块
python -c "import torch; print('CUDA:', torch.cuda.is_available()); import
isaaclab, rsl_rl; print('imports: OK')"
预期看到 CUDA: True 与 imports: OK 。
Step4:定位作业TODO。
代码块
grep -R -n "HOMEWORK_TODO"
source/unitree_rl_lab/unitree_rl_lab/tasks/navigation
应能定位7组 HOMEWORK_TODO_N_START/END 标记。开始时导航环境会在未完成的TODO处抛
出 NotImplementedError ,这是预期行为;低层任务仍应可以独立运行。
4. MDP与控制数据流
4.1 高层action
高层action为:
代码块
[forward_velocity, lateral_velocity, yaw_rate]
参考裁剪范围:
代码块
forward_velocity ∈ [-0.5, 1.0]
lateral_velocity ∈ [-0.5, 0.5]
yaw_rate         ∈ [-0.5, 0.5]
高层输出不能直接写入关节。 PreTrainedPolicyAction 将它作为低层observation中的
velocity_commands ,再由冻结策略生成关节动作。
4.2 高层policyobservation
1
1
1
1
2
3

参考baseline将目标、局部感知、本体状态和控制历史拼接:
Term 维度 作用
base_lin_vel  3 机体线速度
projected_gravity  3 机体姿态/倾斜信息
base_ang_vel  3 机体⻆速度,scale0.2
pose_command  4 机器人坐标系下的目标位置与朝向
last_cmd  3 上一条裁剪后的高层指令
height_scan_pooled  273 2×2max-pooled局部高度扫描
joint_pos_rel  29 相对关节位置
joint_vel_rel  29 相对关节速度,scale0.05
low_level_last_action  29 冻结低层策略上一关节动作
合计 376 Compactactorobservation
Critic额外观察baseheight与目标距离。你可以在开放题中尝试其他设计,但Part1首先实现给定
baseline,以便统一验证。376是当前Compact配置的参考值;若你主动修改了观测空间,请在报告
中重新给出维度分解。
4.3 时间尺度
仿真、低层策略与高层策略使用不同时间尺度:
层级 配置 周期 频率
物理仿真 sim.dt = 0.005 s  0.005s 200Hz
低层策略 low_level_decimation = 4  0.02s 50Hz
高层策略 decimation = 4 × 10 = 40  0.2s 5Hz
低层动作在两次低层推理之间保持,但底层jointactionterm仍需在每个物理步执行。
5. Part1:基础实现(50分)
你需要在3个文件中完成7个TODO。不得删除TODO边界标记;删除对应的 raise
NotImplementedError 后填入实现。

建议按 TODO 6 → 3 → 4 → 5 → 1 → 2 → 7 完成(请根据自己的代码习惯和阅读习惯动态
调整):先恢复低层输入契约并打通冻结策略执行链,再补⻬高层观测。该顺序不是评分要求,但能让
报错更接近根因。
以下区域不是Part1的修改目标:
•
tasks/locomotion/ 中的低层训练任务;
•
pretrained/g1_29dof_lowlevel/ 中的权重和配置快照;
•
scripts/rsl_rl/train.py 、 play.py 等通用入口。
除非你的Part2方案确有需要且在报告中说明,否则不要修改这些区域。
5.1 文件索引
文件 TODO 内容
tasks/navigation/mdp/observ
ations.py 
1‒2 高层动作历史与高度扫描池化
tasks/navigation/mdp/pre_tr
ained_policy_action.py 
3‒5 加载冻结策略、动作裁剪、分层执行
循环
tasks/navigation/robots/g1/
29dof/navigation_env_cfg.py 
6‒7 低层推理observation与高层
observation配置
完整路径均位于:
代码块
source/unitree_rl_lab/unitree_rl_lab/
💡以下内容是对代码TODO区域的补充说明,建议结合代码上下文阅读。
5.2 TODO1:上一条高层命令(5分)
函数: last_high_level_command 
作用:让高层策略观察低层实际接收的速度命令。
•
根据 action_name 从 env.action_manager 取得对应actionterm。
•
返回裁剪后的 processed_actions ,而不是 raw_actions 。
5.3 TODO2:高度扫描池化(8分)
1

函数: height_scan_pooled 
作用:在保留局部障碍空间结构的同时压缩高度扫描。
1. 调用IsaacLab height_scan 得到扁平高度;
2. 复用同文件的辅助函数,根据raypattern恢复二维网格;
3. 添加channel维后执行 F.max_pool2d ;
4. 将池化结果重新展平。
不要直接对一维向量池化;reshape顺序必须与gridpattern一致。
5.4 TODO3:加载并连接冻结低层策略(10分)
位置: PreTrainedPolicyAction.__init__ 
作用:连接高层速度命令、低层观测管理器与冻结的locomotionpolicy。
•
从 cfg.policy_path 加载TorchScript,将其移动到环境device并设为eval;
•
将低层observation的 velocity_commands 绑定到裁剪后的高层动作;
•
将 last_action (或兼容名称 actions )绑定到缓存的低层动作;
•
创建低层 ObservationManager 。
该策略在导航训练中保持冻结,不创建optimizer,也不进入训练模式。
5.5 TODO4:高层动作裁剪(5分)
函数: PreTrainedPolicyAction.process_actions 
作用:将高层动作限制在低层策略熟悉的速度范围内。
•
完整保存输入到 _raw_actions ;
•
按预先构造的逐维上下界裁剪,并写入 _processed_actions 。
不要原地修改输入,否则会同时覆盖用于日志与调试的原始动作。
5.6 TODO5:分层动作执行循环(10分)
函数: PreTrainedPolicyAction.apply_actions 
作用:实现高层、低层与物理仿真的多频率控制。
1. 仅在counter到达 low_level_decimation 周期时更新低层策略;
2. 更新时计算低层observation,并在 torch.inference_mode() 中执行冻结策略;
3. 将输出交给低层actionterm的 process_actions ;
4. 每个物理步调用低层actionterm的 apply_actions ,并维护counter。
低层策略在相邻两次推理之间保持最近一次关节目标;“不重新推理”不等于“不执行动作”。

5.7 TODO6:构造低层推理observation(6分)
函数: make_low_level_inference_observations 
作用:从低层训练配置派生与checkpoint兼容的推理观测。
•
从低层训练环境的policyobservation做 deepcopy ;
•
关闭corruption,保持termconcatenate和5帧history;
•
关闭 base_ang_vel 、 projected_gravity 、 joint_pos_rel 、 joint_vel_rel 
的noise。
完成时移除 _raise_homework_todo_6 占位替换。不要手写或删除observationterm。
5.8 TODO7:设计高层plannerobservation(6分)
位置: NavigationObservationsCfg.PolicyCfg 
作用:为高层策略组合目标、本体状态与控制历史。
在基础 PolicyCfg 中配置以下terms:
•
base_lin_vel 、 projected_gravity 、 base_ang_vel (scale0.2);
•
pose_command 、 last_cmd ;
•
joint_pos_rel 、 joint_vel_rel (scale0.05);
•
low_level_last_action 。
高度扫描由V5子类配置,基础 PolicyCfg 中不要重复添加。保持corruption关闭并
concatenateterms;critic额外使用的baseheight与commanddistance不加入actor。
6. 训练与验证
6.1 Smoketest
完成全部TODO后,先运行:
代码块
./unitree_rl_lab.sh -t \
--task Unitree-G1-29dof-Navigation-HRL-Baseline \
--num_envs 16 \
--max_iterations 1
Smoketest只验证环境创建、observation维度、低层策略加载和一次PPOupdate。通过标志是进
程完成1次iteration,且没有:
•
HOMEWORK_TODO_N ;
1
2
3
4

•
TorchScriptinputshape/device错误;
•
observationgroup或commandname错误;
•
CUDAoutofmemory。
它不证明策略已经学会导航。若smoke通过,可先用相同seed做500‒1000iterations的短训,确
认reward、成功率和跌倒率能够被记录,再投入完整训练。
6.2 Baseline完整训练
当前PPO配置默认 max_iterations=30000 、 num_steps_per_env=8 。为便于复现,建议
把预算和seed显式写入命令:
代码块
./unitree_rl_lab.sh -t \
--task Unitree-G1-29dof-Navigation-HRL-Baseline \
--num_envs 4096 \
--seed 42 \
--max_iterations 30000
若显存不足,可降低并行环境数量,例如2048、1024或512。环境数量改变后,每次iteration收集
的transition数量也会改变;因此对比实验必须保持相同的 num_envs 、
num_steps_per_env 、iteration与随机种子,或改用总environmentsteps作为统一预算。
日志与checkpoint默认写入:
代码块
logs/rsl_rl/unitree_g1_29dof_navigation_hrl_baseline/
6.3 Play
代码块
./unitree_rl_lab.sh -p \
--task Unitree-G1-29dof-Navigation-HRL-Baseline \
--num_envs 1 \
--checkpoint /path/to/model_x.pt
若不显式指定checkpoint,play脚本会按其默认规则查找最近一次run。
建议先检查机器人是否能稳定响应目标速度,再观察是否能绕开障碍并进入目标半径。Play中偶尔成
功不能代替批量评估。
1
2
3
4
5
1
1
2
3
4

6.4 TensorBoard
代码块
tensorboard --logdir logs/rsl_rl
建议记录和比较:
指标 主要含义
meanreward 总体学习趋势;需结合各rewardterm判断
meanepisodelength episode是否因成功、跌倒或超时提前结束
goalreached/successfraction 进入0.5m成功半径的比例
baseheight/badorientationfraction 跌倒或失稳的主要终止原因
commandpositionerror 到目标的距离是否持续下降
actionrate/actionmagnitude 高层命令是否剧烈变化或⻓期饱和
policymeanactionstd/valueloss 探索尺度与critic拟合状态
不要只根据meanreward选择模型:奖励可能上升,但机器人仍可能通过保守不动、频繁跌倒或命令
饱和形成非预期行为。
6.5 Baseline对照协议
本作业不提供预训练高层checkpoint。你的Part1训练结果就是对照组。进入Part2前,请固定:
•
baseline配置;
•
随机种子;
•
并行环境数量;
•
总iteration;
•
评估episode数量。
开放题实验只修改你声明的因素,其余条件尽量保持一致。至少保存一组baseline曲线和一组
extension曲线。算力允许时使用3个或更多随机种子并报告均值与波动。若只能使用单个seed,请
在报告中明确这一限制,不要把单次结果解释为稳定改进。
6.6 分阶段验收
1

阶段 最低验收
环境 三个taskID可⻅, policy.pt 存在,CUDA与
imports正常
TODO 7个占位异常均移除;低层输入契约与高层376维观测
正确
Smoke 1次PPOupdate完成,无shape/device/manager错
误
短训 TensorBoard中reward、termination和command
error可正常记录
完整训练 成功率出现改善趋势,跌倒率和命令误差可解释
Play 机器人能响应目标、保持行走,并在部分地图中完成导
航
7. Part2:开放探索(50分)
当前 HRL-Baseline 只是一个受控baseline:
•
使用静态预构建地图;
•
只有三种固定模板;
•
每个episode只有一个5‒10m目标;
•
没有障碍难度curriculum;
•
障碍不会移动。
请选择至少一个方向“pushthelimits”。你可以组合多个方向,但评分更看重实验闭环与分析,而
不是修改数量。
HRL-Extension 可作为配置参考,也可直接作为扩展实验起点:
代码块
./unitree_rl_lab.sh -t \
--task Unitree-G1-29dof-Navigation-HRL-Extension \
--num_envs 2048 \
--seed 42
它比Baseline更耗显存, num_envs 应按硬件调整。若以该任务作为实验组,仍需明确你实际修改
了什么,不能把仓库已有Extension配置本身当作开放题贡献。
7.1 方向A:更难的静态地图
1
2
3
4

修改:
代码块
tasks/navigation/mdp/obstacles/mixed_arena_templates.py
可增加:
•
更高障碍密度;
•
更窄通道;
•
U形、死胡同或遮挡结构;
•
需要绕行而不能只朝目标直走的布局。
要求说明地图难点,并给出至少一张俯视图或play录像。
7.2 方向B:随机障碍生成
参考 HRL-Extension 任务实现:
•
NavigationV5MixedObstacleEventCfg ;
•
randomize_mixed_obstacle_layout ;
•
MixedObstacleLayoutCfg 。
配置类位于 navigation_env_cfg.py ,具体布局逻辑位于
tasks/navigation/mdp/events/ 与 tasks/navigation/mdp/obstacles/ 。将
startup时固定分配地图改为reset时随机生成,比较训练分布和测试分布上的泛化表现。请明确
randomseed、障碍数量和几何尺寸范围。
7.3 方向C:动态移动障碍
可为kinematicobstacles添加intervalevent或逐步更新逻辑。建议先从少量、低速、可预测轨迹开
始,再增加随机性。
推荐处理:
•
移动障碍不得瞬移到机器人内部;
•
heightscanner的meshtransform必须保持更新;
•
碰撞与GPUbuffer开销;
•
训练时障碍速度范围和测试时范围。
仅把障碍移动起来但未训练出可比较策略,不能获得完整实现分。
7.4 方向D:更⻓目标或多阶段目标
当前目标距离为5‒10m。可尝试:
1

•
10‒20m或更⻓距离;
•
到达一个waypoint后生成下一个目标;
•
需要穿越多个区域的目标序列。
目标变远时,应同步检查episodelength;否则很多episode会因时间不足而结束。
7.5 方向E:Curriculumlearning
当障碍更密、地图随机或目标更⻓时,直接从最难分布训练可能失败。参考 HRL-Extension 任务
实现:
代码块
NavigationV5MixedObstacleCurriculumCfg
V5_OBSTACLE_COUNT_LEVELS = (0, 50, 80, 100, 120)
tasks/navigation/mdp/curriculums/obstacle_count.py
你可以设计:
•
障碍数量curriculum;
•
障碍速度curriculum;
•
目标距离curriculum;
•
通道宽度curriculum;
•
根据成功率而非固定iteration升级的curriculum。
报告中必须给出升级规则,并解释curriculum是否真正改善最终难度下的表现。
7.6 开放题评分(50分)
项目 分值 要求
问题定义与实现 20 修改可运行;难度提升清楚;代码结
构合理
实验与定量对比 15 与Part1baseline使用可比预算;
报告成功率、终止原因和训练曲线
分析与定性结果 15 解释失败模式、方法局限;提供
play截图/视频;讨论curriculum或
其他改进
最低实验闭环:
1. 写清唯一主要变量与假设;
1
2
3

2. 使用可比预算训练baseline和extension;
3. 在相同评估协议下报告成功率、目标误差、跌倒/超时比例;
4. 提供训练曲线与至少一段定性演示;
5. 分析至少一种失败模式,而不仅是报告最终分数。
8. 常⻅问题
8.1 NotImplementedError: HOMEWORK_TODO_N 
对应TODO尚未完成,或答案仍在标记之外。使用 grep -R -n "HOMEWORK_TODO" 定位。
8.2 TorchScript输入维度错误
优先检查TODO6:
•
是否使用 deepcopy ;
•
history是否为5;
•
term顺序是否来自低层训练配置;
•
是否错误删除了lastaction或velocitycommand。
•
是否仍保留 _raise_homework_todo_6 占位函数。
8.3 高层动作饱和
检查TODO4是否正确逐维裁剪,并在TensorBoard或debugvisualization中比较raw与
processedaction。
8.4 训练看似正常但机器人不走
检查:
•
TODO3的velocitycommand是否指向 _processed_actions ;
•
TODO5是否调用低层 process_actions ;
•
counter是否更新;
•
checkpoint路径是否正确。
还应确认实践1中的G1基础任务和资产可以运行,并重新检查本作业的低层checkpoint路径,以区
分基础环境问题与高层桥接问题。
8.5 Baselineobservation不是376维
检查TODO7是否同时加入了原始 height_scan 和 height_scan_pooled 。Baseline的
Compact子类应只保留273维池化项;同时检查是否遗漏29维低层上一动作或重复加入critic-only
terms。

8.6 随机或动态地图显存不足
减少 num_envs 或最大障碍数量。大量kinematicrigidobjects会显著增加broadphasepair与
contactbuffer使用量。
9. 实验报告
报告建议包含:
1. 分层控制结构与物理、高层、低层三个更新频率;
2. Part1observation设计与376维分解;
3. 冻结低层策略如何加载与连接;
4. baseline训练配置、总environmentsteps、seed与结果;
5. Part2问题定义、代码修改和难度设置;
6. baseline与extension的定量曲线和统一评估协议;
7. play的定性结果;
8. 失败模式、局限与下一步改进。
10. 评分检查清单
Part1(50分)
•
7个TODO全部完成,边界标记保留;
•
HRL-Baselinesmoketest能完成PPOupdate;
•
低层模型处于eval,推理无梯度;
•
Compactactorobservation为376维;
•
baseline可以训练并play;
•
Unitree-G1-29dof-LowLevel 未被作业修改破坏。
Part2(50分)
•
至少完成一个难度扩展;
•
有可复现的训练配置;
•
有公平的baseline对照;
•
有定量指标与定性演示;
•
分析了失败模式;
•
若任务明显变难,讨论或实现了curriculum。

11. 提交说明
提交一个压缩包:
代码块
用戶名-实践5.zip
├── code/
│   └── 你修改过的源文件(保持仓库相对路径)
├── report/
│   ├── HW5_report_用戶名.pdf
│   └── figures/
└── README.txt
README.txt 应说明:
•
选择的开放方向;
•
训练与play命令;
•
主要配置改动;
•
最佳checkpoint的相对路径;
•
复现实验所需的随机种子。
不要提交整个IsaacSim、完整 logs/ 或无关依赖。若checkpoint过大,请按课程平台要求单独提
交或提供下载方式。
12. 延伸阅读
1. “HierarchicalReinforcementLearning:ASurveyandOpenResearchChallenges,”Machine
LearningandKnowledgeExtraction,2022.https://doi.org/10.3390/make4010009
2. O.Nachum,S.Gu,H.Lee,andS.Levine,“Data-EfficientHierarchicalReinforcement
Learning,”NeurIPS,2018.
https://proceedings.neurips.cc/paper/2018/hash/e6384711491713d29bc63fc5eeb5ba4f-
Abstract.html
3. R.S.Sutton,D.Precup,andS.Singh,“BetweenMDPsandSemi-MDPs:AFrameworkfor
TemporalAbstractioninReinforcementLearning,”ArtificialIntelligence,1999.
https://doi.org/10.1016/S0004-3702(99)00052-1
4. HiRobot:Open-EndedInstructionFollowingwithHierarchicalVision-Language-Action
Models,2025.https://arxiv.org/abs/2502.19417
5. J.Leeetal.,“LearningRobustAutonomousNavigationandLocomotionforWheeled-Legged
Robots,”ScienceRobotics,2024.https://doi.org/10.1126/scirobotics.adi9641
1
2
3
4
5
6
7

## 推荐学习资源

- [Unitree RL Gym（G1 行走）](https://github.com/unitreerobotics/unitree_rl_gym)
- [DeepMotion / BeyondMimic 全身跟踪相关研究](https://arxiv.org/search/?query=humanoid+whole+body+tracking&searchtype=all)

## 关联技能点

→ `zmp`、`mobile-robots`、`il`、`quadruped-rl`、`ro-control`、`hier-policy`

