# 具身智能知识体系词表（素材记录）

> 来源：用户 2026-11-24 会话投喂的巨型素材（知识体系领域树 + L0-L9 层级表 + 18 分类约 450
> 关键词词表 + 学习闭环五步法 + 上海具身 JD 实测技能栈）。
> 说明：原始消息全文经会话压缩未能逐字保留，本文件按当时 Agent 的分析记录重建，
> **分类与关键词清单完整**，逐条 1-2 句说明的文字未能逐字恢复。
> 本文件是「本地保存记录」，不进 content/，不渲染为站点文章。

## 一、素材结构总览

1. 知识体系领域树：基础学科（数学/物理）→ 人工智能（ML/DL/NLP/语音/CV）→ 大小模型
   （LLM/VLM/Agent）→ 自动驾驶 → 具身智能
2. L0-L9 十层学习路线（两版：100 KP 概览版 / 153 KP 完整版）
3. 18 大分类关键词词表（约 450 条，每条附简要说明）
4. 学习闭环五步法
5. 上海具身智能公司 JD 实测技能栈（P0/P1/P2 优先级）

## 二、词表 20 分类关键词清单（重建）

### 1. 共享基础：数学与物理（17）
线性代数 / 概率统计 / 微积分与优化 / 信息论 / 矩阵微积分 / 随机过程 / 图论 /
李群李代数 / 状态估计 / 计算几何 / 控制论 / 拓扑学 / 刚体动力学 / 接触力学 /
流体力学 / 弹性力学

### 2. 编程语言与工具链（25）
Python / C++ / CUDA / SIMD / Rust / PyTorch / TensorFlow / JAX / NumPy / SciPy /
ROS / ROS2 / Gazebo / MuJoCo / Isaac Sim / CARLA / Isaac Gym / SAPIEN / Genesis /
ONNX / TensorRT / Triton / Docker / K8s

### 3. 感知与视觉
骨干网络（ViT/Swin/ConvNeXt/MAE/DINOv2）/ 检测（YOLO v1-v11、DETR 系、RT-DETR）/
分割（Mask R-CNN、SAM、SegFormer）/ 跟踪 / 3D 视觉与点云（PointNet 系）/ BEV /
Occupancy / 视频理解 / 多模态 VLM（CLIP、BLIP、LLaVA、Qwen-VL）

### 4. 定位与建图
视觉 SLAM（ORB-SLAM、VINS、DSO）/ 激光 SLAM（LOAM、LIO-SAM、Cartographer）/
GNSS / RTK / IMU / 组合导航 / HD Map（OpenDRIVE、Lanelet2）/ 在线建图
（MapTR、HDMapNet、MapLite、VMA）/ 向量地图

### 5. 预测
轨迹预测（HiVT、MTR、QCNet、MultiPath++、DenseTNT、CoverNet、TNT、Wayformer）/
行为预测 / 意图预测 / 多模态预测 / 交互预测 / 概率预测 / 联合预测

### 6. 规划与决策
行为决策（FSM、POMDP）/ 路径搜索（A*、D*、RRT、Lattice）/ EM Planner / ST 图 /
DP 与优化 / 端到端规划（UniAD、VAD、GenAD、PARA-Drive、SparseDrive、GameFormer）/
Apollo / Autoware

### 7. 控制
PID / LQR / LQG / H∞ / MPC / iLQR / DDP / 自适应 / 滑模 / Pure Pursuit / Stanley /
纵横控制 / 阻抗 / 导纳 / 力位混合 / 视觉伺服 / WBC / ZMP / Capture Point

### 8. 决策规划具身
HTN / STRIPS / PDDL / SayCan / Code as Policies / PaLM-E / Re-Act / Reflexion /
Inner Monologue / VoxPoser / 操作规划 / 6DoF 抓取 / 长程任务分解 / 子目标生成 /
DreamerV3 / iVideoGPT / UniSim

### 9. VLA 与视觉运动策略
VLA / RT-1 / RT-2 / RT-X / OpenVLA / Octo / Pi0 / 3D-VLA / HPT / Diffusion Policy /
3D DP / ACT / Action Chunking / 模仿学习 / BC / DAgger / GAIL / Diffuser /
robomimic / robosuite / LIBERO / RLBench / Meta-World

### 10. 强化学习
Q-Learning / SARSA / DQN 系 / 策略梯度 / PPO / TRPO / A2C / A3C / IMPALA /
DDPG / TD3 / SAC / World Models / Dreamer / MuZero / TD-MPC / 离线 RL（CQL、IQL、
TD3+BC、Decision Transformer）/ 多智能体（QMIX、MADDPG、MAPPO、IPPO）/ RLHF /
GRPO / DPO / KTO / IPO / RLOO

### 11. 世界模型与生成式 AI
World Model / Dreamer 系 / UniSim / Sora / Veo / Genie / DIAMOND / SD 系 / FLUX /
ControlNet / HunyuanVideo / CogVideoX / 视频生成 / 图像生成

### 12. Sim2Real
Sim2Real / Real2Sim / 域随机化 / 域适应 / 系统辨识 / 鲁棒 RL / SERL / RoMo-Hub /
真实部署 / 数字孪生

### 13. 灵巧操作与触觉
灵巧手（Allegro、LEAP、Shadow、Inspire）/ 触觉传感（GelSight、DIGIT）/
视触融合 / 力控制 / 多指抓取 / 铰接物体 / 插入装配 / 柔性物体 deformable

### 14. 人形机器人与移动操作
Optimus / Figure / Digit / Unitree / Apollo / Neo / 星动纪元 / 智元 / 全身控制 /
双足 / 四足 / 移动操作（导航+操作）/ Helix / 原力无限 / HiMem-WAM / 人机交互

### 15. V2X
C-V2X / DSRC / 5G-V2X / 车路云 / 协同感知 / 协同规划 / 盲区预警 / 信号灯优化

### 16. 功能安全
ISO 26262 / SOTIF / ASIL / 冗余 / FDIR / 网络安全 / L3 试点 / UN R157 / ODD

### 17. 数据集与基准
KITTI / nuScenes / Waymo / Argoverse / nuPlan / ONCE / Lyft / CALB / OXE /
DROID / RH20T / Calvin / Procgen / ImageNet / COCO / ADE20K / Cityscapes / RoboCup

### 18. 经典论文里程碑
（AlexNet → ResNet → Transformer → CLIP → ChatGPT → RT-2 … 各领域代表作）

### 19. 深度学习核心基础术语
ANN / MLP / CNN / RNN / LSTM / SGD / BN / LN / LR / PEFT / SFT / RLHF

### 20. 学习闭环 + L0-L9 路线 + JD 技能栈
- **学习闭环五步法**：学习 → 实践 → 复盘 → 输出 → 迭代
- **L0-L9 路线（153 KP 完整版）**：L0 数学/算法/编程/工具/深度学习核心/机器人学基础 →
  L1 … → L2 强化学习 12 → L3 大语言模型 10 → L4 视觉语言模型 8 → L5 具身智能基础 8 →
  L6 VLA/世界-动作模型 15 → L7 前沿+应用 → L8 多 Agent/产品化/安全 → L9 研究领袖
  （论文研读/开源贡献/技术写作/技术路线图）
- **上海具身 JD 实测**：P0（必备）= 生成式策略架构（Transformer/Diffusion/Flow
  Matching/Action Chunking）、CUDA、数据闭环…；P1（加分）= 跨本体动作重定向、
  触觉融合…；P2（少见）= 拓扑学、流体力学等理论深化

## 三、技能点提取决策（2026-11-24，Agent 执行）

用户指令：从素材提取技能点入 `data/skilltree.toml`，**只提取确定属于当前 5 大领域
（机器学习 / 大模型 / AI Agent / 自动驾驶 / 具身智能）的技能**。

### 提取入库（技术能力类原子点，约 50 个）

| 类别 | 新增技能点（skilltree id） |
| --- | --- |
| 工程与部署 | cuda / simd / triton / onnx-trt / jax / tensorflow / scipy |
| 数学物理 | geo-compute / contact-mech |
| 感知 | vit / nerf / gs / pointcloud / video-underst |
| 控制 | mpc / ilqr / robust-ctrl / visual-servo / zmp |
| RL 家族 | dqn / sac / a2c / model-rl / offline-rl / marl / grpo |
| VLA 与操作 | dp / act / dagger / gail / flow-match / grasp-6dof / artic-obj / deformable / tactile / dexterous / retarget / nav-manip / humanoid |
| Sim2Real | sim2real / domain-rand / sysid / digital-twin |
| 仿真平台 | gazebo / mujoco / isaac / carla / sapien / genesis（sim 转为复合技能保留） |
| 机器人系统 | moveit / ethercat |

### 不提取（及原因）

| 类别 | 原因 |
| --- | --- |
| 具体模型名（YOLO 系、DETR 系、RT-1/2、OpenVLA、Pi0、Sora、Genie…） | 属里程碑/知识点，非技能；作为 note 举例 |
| 数据集与基准（KITTI/nuScenes/OXE/DROID…） | 资源非技能（自驾已有 ad-datasets 覆盖概念） |
| 公司与产品（Optimus/Figure/智元/星动…） | 行业信息非技能 |
| 经典论文里程碑 | 论文非技能，留待 research 板块 |
| 语音识别 / NLP（素材领域树中列出） | **不在当前 5 大领域内**（用户明确要求过滤） |
| Rust / K8s | 通用工程语言/运维，非 5 大领域特有，暂不建点 |
| 拓扑学 / 流体力学 / 弹性力学 | 纯物理学科、JD P2 级，不属 5 大领域必备 |
| 随机过程 / 图论 | 已被 ad-proc / algo-graph 覆盖 |
| CLIP/BLIP/LLaVA 等 VLM 模型 | 已被 contrastive / vlm 覆盖（note 举例） |
| 功能安全 / V2X / 组合导航 / 在线建图 | 已有 ad-safety / v2x / ad-localization / hd-map 覆盖 |
| L9 领袖技能（论文研读/开源/写作/路线图） | 学习方法论非领域技术点，暂缓，待用户定 |

### 状态与等级

- 新增技能点状态一律 `planned`（用户实际学习进度由本人确认后流转）
- 等级按学习曲线定：基础（cuda/scipy/TF/vit/仿真器入门）→ 进阶（MPC/RL 家族/
  操作技能）→ 高阶（iLQR/离线 RL/Sim2Real/人形全身控制）
