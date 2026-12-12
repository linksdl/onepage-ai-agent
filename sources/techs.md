# 本地知识库信息源台账（Techs）—— 唯一数据源，由脚本生成

> **本表登记本地知识库 `/Users/shengdaolin/Techs/` 的全部信息源**：课程 / 书籍 / 面试题库 / 论文 / 代码库。
> Techs 是技能内容的本地知识库源头——每个技能从此处提取文档/PDF/论文内容补充到 `sources/content/skills/`。
> 视频文件不作为内容源（仅登记课程信息）；只统计文档类：PDF / Markdown / ipynb / PPT / Doc / txt / CAJ。
> 由 `materials/techs/` 扫描脚本生成，关联技能经语义匹配（score≥3 去噪）；改 Techs 后重跑生成脚本 + sync。

## 字段说明

| 列 | 说明 |
| --- | --- |
| id | 信息源唯一键（目录 slug）|
| 名称 | 课程/书/题库名称 |
| 类型 | 面试题库 / 书籍教材 / 视频课程 / 论文资料 / 代码开源 / 综合资料 |
| 文档数 | 该信息源下文档类文件数量 |
| 主要格式 | 文档格式分布 |
| 关联技能数 | 语义匹配到的技能点数（score≥3）|
| 本地路径 | 相对 Techs 根目录 |
| 样例文档 | 代表性文档名 |

## 信息源清单

| id | 名称 | 类型 | 文档数 | 主要格式 | 关联技能数 | 本地路径 | 样例文档 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| learning-llms | LLMs | 综合资料 | 418 | pdf×212, md×120, ipynb×73 | 34 | Learning / LLMs | 清华大学104页《DeepSeek：从入门到精通》.pdf；LLM-v1.0.0.pdf |
| ai-basics-动手学深度学习 | 动手学深度学习 | 书籍教材 | 408 | md×338, pdf×39, txt×20 | 13 | AI Basics / 动手学深度学习 | 深度学习500问-Tan-00目录.docx；第十八章_后端架构选型、离线及实时计算.md |
| learning-llms-interview | LLMs-Interview | 面试题库 | 386 | md×151, pdf×139, ipynb×78 | 25 | Learning / LLMs-Interview | 附录-高频手撕代码题.pdf；面经实录-2024大模型岗位面试全纪录.md |
| ai-basics-动手学强化学习 | 动手学强化学习 | 书籍教材 | 228 | pdf×144, caj×42, ipynb×41 | 11 | AI Basics / 动手学强化学习 | 第12章-PPO算法.ipynb；第19章-目标导向的强化学习.ipynb |
| llms-llm-cookbook | llm-cookbook | 书籍教材 | 208 | md×114, ipynb×73, pdf×12 | 22 | LLMs / llm-cookbook | 环境配置.md；6. 文本转换 Transforming.md |
| llms-llms | LLMs | 论文资料 | 201 | pdf×197, txt×2, docx×2 | 24 | LLMs / LLMs | 大模型学习路线.pdf；学习指南（务必看一下）.pdf |
| autodrive-03-规划控制与预测 | 03-规划控制与预测 | 视频课程 | 187 | pdf×65, txt×53, md×38 | 13 | AutoDrive / 03-规划控制与预测 | 轨迹预测理论与实战课程（视频+答疑）.pdf；规划控制理论&实战课程.pdf |
| learning-03-规划控制与预测 | 03-规划控制与预测 | 综合资料 | 187 | pdf×67, txt×49, md×40 | 10 | Learning / 03-规划控制与预测 | 轨迹预测理论与实战课程（视频+答疑）.pdf；01-面试强化补充.pdf |
| autodrive-01-感知与融合 | 01-感知与融合 | 视频课程 | 135 | pdf×93, pptx×33, docx×8 | 6 | AutoDrive / 01-感知与融合 | CUDA与TensorRT部署实战课程V1.1.pdf；CUDA与TensorRT部署实战课程.pdf |
| ai-basics-动手学机器学习 | 动手学机器学习 | 书籍教材 | 123 | ipynb×38, md×33, pdf×20 | 3 | AI Basics / 动手学机器学习 | 机器学习个人笔记完整版v5.52-A4打印版.pdf；SUMMARY.md |
| ai-basics-interview-for-algorithm-engine | Interview-for-Algorithm-Engineer | 面试题库 | 99 | md×88, docx×10, pdf×1 | 3 | AI Basics / Interview-for-Algorithm-Engineer | C和C++基础知识高频考点.md；C和C++进阶知识高频考点.md |
| autodrive-vla-04-端到端与vla-端到端-多模态-大模型-vla | 04-端到端与VLA（端到端-多模态-大模型-VLA） | 视频课程 | 85 | pdf×83, txt×1, pptx×1 | 13 | AutoDrive-VLA / 04-端到端与VLA（端到端-多模态-大模型-VLA） | 首个面向工业级的端到端算法与实战教程.pdf；多模态大模型与自动驾驶实战课程（视频+答疑）.pdf |
| pnc-codes-pythonrobotics-master | PythonRobotics-master | 代码/开源 | 83 | rst×77, md×4, txt×2 | 6 | PnC_Codes / PythonRobotics-master | users_comments.md；SECURITY.md |
| phyai-shenlan-17-吴恩达机器人学习课件 | 17-吴恩达机器人学习课件 | 视频课程 | 59 | ipynb×55, txt×4 | 4 | PhyAI-shenlan / 17-吴恩达机器人学习课件 | 01_andrej-karpathy-interview.en.txt；01_ruslan-salakhutdinov- |
| ai-basics-动手学计算机视觉 | 动手学计算机视觉 | 书籍教材 | 51 | ipynb×51 | 3 | AI Basics / 动手学计算机视觉 | 6-corner-notebook.ipynb；8-stitch-notebook.ipynb |
| ai-basics-deeplearning-500-questions | DeepLearning-500-questions | 面试题库 | 46 | md×25, txt×18, pdf×2 | 0 | AI Basics / DeepLearning-500-questions | 深度学习500问-Tan-00目录.docx；第十八章_后端架构选型、离线及实时计算.md |
| phyais-20250915-具身大脑-小脑算法与实战全栈教程-ok | 20250915-具身大脑+小脑算法与实战全栈教程-ok | 视频课程 | 39 | pdf×31, pptx×8 | 14 | PhyAIs / 20250915-具身大脑+小脑算法与实战全栈教程-ok | 具身大脑+小脑算法与实战全栈教程.pdf；具身大脑+小脑算法与实战全栈教程 一年期.pdf |
| phyai-shenlan-深蓝大模型微调与部署-ok | 深蓝大模型微调与部署-ok | 视频课程 | 39 | pdf×36, txt×3 | 0 | PhyAI-shenlan / 深蓝大模型微调与部署-ok | Project1-摘要生成Part3.pdf；大模型微调 L4 v2.1-1理论.pdf |
| autodrive-08-3d场景重建 | 08-3D场景重建 | 视频课程 | 37 | pdf×35, pptx×2 | 3 | AutoDrive / 08-3D场景重建 | 面向科研&落地的3DGS全栈实战教程（视频+答疑）.pdf；3DGS理论与算法实战教程（视频+答疑）.pdf |
| autodrive-02-传感器标定与融合 | 02-传感器标定与融合 | 视频课程 | 36 | pdf×29, pptx×6, docx×1 | 0 | AutoDrive / 02-传感器标定与融合 | 多传感器标定全栈系统学习教程.pdf；多传感器融合跟踪全栈教程.pdf |
| phyai-shenlan-18-移动机器人运动规划新版 | 18-移动机器人运动规划新版 | 视频课程 | 29 | pdf×29 | 1 | PhyAI-shenlan / 18-移动机器人运动规划新版 | 开发环境准备文档ubuntu+ROS.pdf；68-1.pdf |
| phyais-20241101-具身智能算法与实战课程-ok | 20241101-具身智能算法与实战课程-ok | 视频课程 | 28 | pdf×24, pptx×4 | 4 | PhyAIs / 20241101-具身智能算法与实战课程-ok | 具身智能算法与实战课程.pdf；12.6D抓取位姿估计_20250116171038.pptx |
| phyais-20250120-具身智能vla算法与实战教程-视频-答疑-ok | 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok | 视频课程 | 25 | pdf×19, pptx×6 | 1 | PhyAIs / 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok | 具身智能VLA算法与实战教程（视频+答疑）.pdf；2.7 RDT算法详解.pptx |
| learning-llms-git | LLMs-Git | 代码/开源 | 25 | md×12, txt×8, ipynb×5 | 2 | Learning / LLMs-Git | 学习与环境准备.md；Readme.md |
| phyais-20260310-vla-rl算法与实战课程-ok | 20260310-VLA+RL算法与实战课程-ok | 视频课程 | 23 | pdf×18, md×3, txt×2 | 2 | PhyAIs / 20260310-VLA+RL算法与实战课程-ok | VLA+RL算法与实战课程（一年期）.pdf；5 物理世界强化学习.pdf |
| phyai-shenlan-34-深蓝-机器人抓取与操作 | 34-深蓝-机器人抓取与操作 | 视频课程 | 23 | pdf×23 | 3 | PhyAI-shenlan / 34-深蓝-机器人抓取与操作 | L7&8 sec4 LLM&VLM for planning.pdf；L3 sec3 位姿估计.pdf |
| phyai-shenlan-39-四足机器人从动力学建模到强化学习 | 39-四足机器人从动力学建模到强化学习 | 视频课程 | 22 | pdf×22 | 0 | PhyAI-shenlan / 39-四足机器人从动力学建模到强化学习 | 四足机器人开班.pdf；21-2第4章 强化学习与运动控制-电子书.pdf |
| phyais-20250330-diffusion-policy算法与实战教程- | 20250330-Diffusion Policy算法与实战教程（视频课）-ok | 视频课程 | 20 | pdf×20 | 3 | PhyAIs / 20250330-Diffusion Policy算法与实战教程（视频课）-ok | Diffusion Policy算法与实战教程（视频课）.pdf；Diffusion Policy算法与实战教程（视频课 |
| autodrive-00-产品与开发 | 00-产品与开发 | 视频课程 | 19 | pdf×19 | 0 | AutoDrive / 00-产品与开发 | 自动驾驶与C++实战训练营（视频+答疑）第二期.pdf；自动驾驶产品经理全栈教程（视频+答疑）.pdf |
| autodrive-07-论文带读 | 07-论文带读 | 视频课程 | 18 | pdf×18 | 1 | AutoDrive / 07-论文带读 | 端到端自动驾驶论文带读课程（视频+答疑）.pdf；在线高精地图与自动驾驶论文带读（视频+答疑）.pdf |
| ai-basics-deep-learning-interview-book | Deep-Learning-Interview-Book | 面试题库 | 17 | md×17 | 2 | AI Basics / Deep-Learning-Interview-Book | 自我介绍.md；SLAM.md |
| phyai-shenlan-11-机器人中的数值优化-最新课程 | 11-机器人中的数值优化 最新课程 | 视频课程 | 17 | pdf×16, docx×1 | 0 | PhyAI-shenlan / 11-机器人中的数值优化 最新课程 | 机器人中的数值优化开课仪式.pdf；第一章作业分享-坦克小白.pdf |
| ai-basics-动手学自然语言处理 | 动手学自然语言处理 | 书籍教材 | 16 | ipynb×13, txt×3 | 0 | AI Basics / 动手学自然语言处理 | 第10章-成分句法分析.ipynb；第5章-文本聚类.ipynb |
| ai-basics-deeplearning-master | DeepLearning-master | 综合资料 | 15 | pdf×12, txt×3 | 0 | AI Basics / DeepLearning-master | reference.txt；5 机器学习基础.pdf |
| phyai-shenlan-40-人形机器人运动控制 | 40-人形机器人运动控制 | 视频课程 | 15 | pdf×15 | 3 | PhyAI-shenlan / 40-人形机器人运动控制 | 17深蓝学院-人形机器人运动控制-第3章-课件_学员版.pdf；21-2实践4：蹲姿行走策略，G1速度+骨盆高度MDP设 |
| phyai-shenlan-38-人形机器人系统-理论与实践第五期 | 38-人形机器人系统：理论与实践第五期 | 视频课程 | 15 | pdf×14, txt×1 | 0 | PhyAI-shenlan / 38-人形机器人系统：理论与实践第五期 | 54.6 实践：基于YOLO11的足球、球门、球场标线检测和识别 (1).pdf；45.6 基于 RealSense 深 |
| phyai-shenlan-15-工业机器人控制课程 | 15-工业机器人控制课程 | 视频课程 | 15 | pdf×15 | 0 | PhyAI-shenlan / 15-工业机器人控制课程 | 第三讲_机械臂运动学和D-H参数_V (1).pdf；第十二讲_非线性系统控制-6.7 (1).pdf |
| ai-basics-动手学数据结构与算法 | 动手学数据结构与算法 | 书籍教材 | 13 | txt×12, docx×1 | 0 | AI Basics / 动手学数据结构与算法 | CMakeLists.txt；station.txt |
| phyais-20250215-视觉语言导航-vln算法与实战课程-视频-答疑 | 20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） | 视频课程 | 12 | pdf×12 | 1 | PhyAIs / 20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） | 视觉语言导航！VLN算法与实战课程（视频+答疑）.pdf；5. VLN中的数据策略.pdf |
| autodrive-05-仿真开发 | 05-仿真开发 | 视频课程 | 11 | pdf×8, pptx×3 | 1 | AutoDrive / 05-仿真开发 | Carla-Autoware联合仿真实战（视频+答疑）.pdf；国内首个面向工业级的Carla仿真项目小班课（视频+答疑 |
| autodrive-09-4d标注 | 09-4D标注 | 视频课程 | 9 | pdf×9 | 0 | AutoDrive / 09-4D标注 | 自动驾驶4D标注算法就业小班课（视频+答疑）.pdf；第二课（点云3D目标检测）.pdf |
| phyai-shenlan-09-机器人学中的状态估计 | 09-机器人学中的状态估计 | 视频课程 | 9 | pdf×8, txt×1 | 0 | PhyAI-shenlan / 09-机器人学中的状态估计 | 第2讲 线性系统中的状态估计.pdf；第5讲三维几何学基础.pdf |
| phyais-20260310-具身智能产品经理全栈教程 | 20260310-具身智能产品经理全栈教程 | 视频课程 | 8 | pdf×8 | 0 | PhyAIs / 20260310-具身智能产品经理全栈教程 | 具身智能产品经理全栈教程（一年期）.pdf；具身智能产品经理课程1.1章节+课程预告20260113(1).pdf |
| phyai-shenlan-21-cuda入门与深度神经网络加速 | 21-CUDA入门与深度神经网络加速 | 视频课程 | 8 | pdf×8 | 1 | PhyAI-shenlan / 21-CUDA入门与深度神经网络加速 | 1-CUDA入门与深度神经网络加速 第一期 开课仪式.pdf；22-1：【课件】CUDA C编程：卷积实现与cudnn、 |
| phyais-20260130-具身数采与遥操算法全栈课程-课程-答疑 | 20260130-具身数采与遥操算法全栈课程（课程+答疑） | 视频课程 | 7 | pdf×7 | 1 | PhyAIs / 20260130-具身数采与遥操算法全栈课程（课程+答疑） | 机器人遥操作技术与实践_第六章.pdf；机器人遥操作技术与实践_第四章_new.pdf |
| ai-basics-deeplearing-interview-awesome- | DeepLearing-Interview-Awesome-2024 | 面试题库 | 6 | md×6 | 1 | AI Basics / DeepLearing-Interview-Awesome-2024 | Reference.md；Reference.md |
| phyais-20260320-具身世界模型算法与实战教程 | 20260320-具身世界模型算法与实战教程 | 视频课程 | 6 | pdf×6 | 0 | PhyAIs / 20260320-具身世界模型算法与实战教程 | 具身世界模型算法与实战教程.pdf；第五章_笔记.pdf |
| phyai-shenlan-41-工业级-rag系统与agent应用开发实践 | 41-工业级 RAG系统与Agent应用开发实践 | 视频课程 | 6 | pdf×6 | 2 | PhyAI-shenlan / 41-工业级 RAG系统与Agent应用开发实践 | 13第2讲课件 提示词与ReAct基础_学员版.pdf；37第5讲课件 MCP入门与Agent协议_学员版.pdf |
| learning-llms-re | LLMs-Re | 综合资料 | 4 | pdf×4 | 0 | Learning / LLMs-Re | Transformer专题.pdf；LLMs 面试之模型基础专题.pdf |
| phyais-20250405-足式机器人算法与实战教程 | 20250405-足式机器人算法与实战教程 | 视频课程 | 3 | pdf×3 | 0 | PhyAIs / 20250405-足式机器人算法与实战教程 | 足式机器人算法与实战教程（视频+答疑）.pdf；足式机器人算法与实战教程.pdf |
| pnc-codes-python-motion-planning | python_motion_planning | 代码/开源 | 3 | md×2, txt×1 | 3 | PnC_Codes / python_motion_planning | requirements.txt；reference.md |
| llms-re-transformer专题-pdf | Transformer专题.pdf | 论文资料 | 1 | pdf×1 | 1 | LLMs-Re / Transformer专题.pdf | Transformer专题.pdf |
| llms-re-llms-面试之模型基础专题-pdf | LLMs 面试之模型基础专题.pdf | 面试题库 | 1 | pdf×1 | 0 | LLMs-Re / LLMs 面试之模型基础专题.pdf | LLMs 面试之模型基础专题.pdf |
| llms-re-llms-面试之langchain专题-pdf | LLMs 面试之Langchain专题.pdf | 面试题库 | 1 | pdf×1 | 0 | LLMs-Re / LLMs 面试之Langchain专题.pdf | LLMs 面试之Langchain专题.pdf |
| llms-re-大模型微调-pdf | 大模型微调.pdf | 论文资料 | 1 | pdf×1 | 1 | LLMs-Re / 大模型微调.pdf | 大模型微调.pdf |
| learning-ai-agents-in-depth-zh-cn-pdf | AI-Agents-in-Depth-zh-CN.pdf | 综合资料 | 1 | pdf×1 | 0 | Learning / AI-Agents-in-Depth-zh-CN.pdf | AI-Agents-in-Depth-zh-CN.pdf |
| rl-books-rlbook2020-pdf | RLbook2020.pdf | 书籍教材 | 1 | pdf×1 | 0 | RL Books / RLbook2020.pdf | RLbook2020.pdf |
| interview-具身智能算法工程师-pdf | 具身智能算法工程师.pdf | 面试题库 | 1 | pdf×1 | 1 | Interview / 具身智能算法工程师.pdf | 具身智能算法工程师.pdf |
| interview-vla算法工程师面试题库-pdf | VLA算法工程师面试题库.pdf | 面试题库 | 1 | pdf×1 | 2 | Interview / VLA算法工程师面试题库.pdf | VLA算法工程师面试题库.pdf |
| llms-清华大学104页-deepseek-从入门到精通-pdf | 清华大学104页《DeepSeek：从入门到精通》.pdf | 论文资料 | 1 | pdf×1 | 0 | LLMs / 清华大学104页《DeepSeek：从入门到精通》.pdf | 清华大学104页《DeepSeek：从入门到精通》.pdf |
| llms-llm-v1-0-0-pdf | LLM-v1.0.0.pdf | 论文资料 | 1 | pdf×1 | 0 | LLMs / LLM-v1.0.0.pdf | LLM-v1.0.0.pdf |
| llms-2512-00021v1-pdf | 2512.00021v1.pdf | 论文资料 | 1 | pdf×1 | 0 | LLMs / 2512.00021v1.pdf | 2512.00021v1.pdf |
| phyais-20250715-mujoco实战-强化学习与sim2real-视 | 20250715-MuJoCo实战：强化学习与Sim2Real（视频+答疑） | 视频课程 | 1 | pdf×1 | 2 | PhyAIs / 20250715-MuJoCo实战：强化学习与Sim2Real（视频+答疑） | MuJoCo实战：强化学习与Sim2Real（视频+答疑）.pdf |
| phyais-20250725-目标导航算法与实战教程-视频-答疑 | 20250725-目标导航算法与实战教程（视频+答疑） | 视频课程 | 1 | pdf×1 | 0 | PhyAIs / 20250725-目标导航算法与实战教程（视频+答疑） | 目标导航算法与实战教程（视频+答疑）.pdf |

共 **64** 个信息源，**3515** 份文档类文件。
