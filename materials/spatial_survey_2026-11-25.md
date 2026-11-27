# 素材记录：空间智能综述（2026-11-25 投喂）

- **素材**：《空间智能综述》——空间智能（三维感知/空间表示/关系推理/空间交互）
  的能力栈、传感器与三维表示、相机模型与旋转数学、任务分类（几何感知/
  三维重建/三维检测识别/空间理解推理/具身导航）、技术演进范式（点云
  处理/深度估计/神经三维重建/三维检测与占用/空间感知语言模型）、
  数据集与空间推理评测基准、总结与展望。
- **作者**：Tingde Liu；更新日期 2026-11-14；预计阅读 55 分钟（全文完整）
- **投喂时间**：2026-11-25（skill-extractor 流程，免确认直执）

## 提取决策

### 入库（3 个新点 + 9 项 note 扩展）

| 新 id | 名称 | 等级 | 子领域 | 来源内容 |
|---|---|---|---|---|
| `ff-3d` | 前馈几何基础模型 | 高阶 | 感知与表征;计算机视觉 | DUSt3R/MASt3R 端到端点图回归、VGGT 单次前馈输出相机/深度/点图/轨迹（无需 BA）、MapAnything 任意几何先验与度量尺度、流式长序列（StreamVGGT）、寄存器注意力扩展（§4.3） |
| `3d-gen` | 三维生成与单图重建 | 进阶 | 多模态;计算机视觉 | Zero-1-to-3 视角生成、LRM 前馈单图重建、CAT3D 少图生成多视角、SAM 3D 真实场景单图（几何+纹理+布局）、可探索三维世界生成（§4.3 末） |
| `3d-llm` | 三维场景语言模型 | 进阶 | 多模态;感知与表征 | 3D-LLM 点云 token 注入、ScanRefer 三维视觉定位、EmbodiedScan 第一人称 RGB-D 流多任务、多视角 LMM（LLaVA-3D/Ross3D）、几何编码器接入、3D 场景图（§4.5） |

### note 扩展（并入已有技能点，9 项）

| 技能点 | 追加要点 | 素材章节 |
|---|---|---|
| `pointcloud` | PointNet++ 层级化（FPS/Ball Query/多尺度分组）、DGCNN EdgeConv 动态 k-NN 图、Point Transformer 向量注意力、Uni3D/OpenShape 三维对比预训练 | §4.1 |
| `det-3d` | LiDAR 体素路线（VoxelNet/SECOND 稀疏卷积/PointPillars 柱编码） | §4.4 |
| `occupancy` | 表示演进（TPV 三平面→稀疏与自适应分辨率→高斯表示与 Mamba 线性骨干）、时序世界模型化 | §4.4 |
| `spatial-reason` | VSI-Bench 空间记忆评测、可验证奖励 RL 空间推理（SpaceR）、分层空间认知（几何→物体→关系→抽象） | §4.5/5.2 |
| `nerf` | Mip-NeRF 无界场景、Block-NeRF 城市级 | §4.3 |
| `gs` | 动态 4D（时间轨迹/变形场/非刚体形变）、语言嵌入可查询语义（LangSplat 系） | §4.3/4.5 |
| `depth-est` | Depth Anything 半监督数据引擎（伪标签+强增强）、DPT ViT 密集预测、扩散先验（Marigold） | §4.2 |
| `ad-projgeo` | Zhang 平面标定、SGM 半全局匹配与 Census 代价 | §2.6/4.2 |
| `slam` | 离线 SfM/MVS 管线（COLMAP）对照 | §4.3 |

### 已存在映射（不新建）

综述主干与现有库高度重合：传感器与标定（sensors）、相机模型/对极几何/
单应/PnP/BA/畸变（ad-projgeo）、旋转表示（ad-geo/ro-lie/coord）、
SIFT/RANSAC（cv-feature）、SLAM（slam）、NeRF 含 Instant-NGP（nerf）、
3DGS（gs）、PointNet 系与配准（pointcloud）、深度估计含 Metric3D
（depth-est）、BEVFormer 类（bev）、纯视觉 3D 检测（det-3d）、占用预测
（occupancy/occ-flow）、VLM 空间理解（spatial-reason）、视觉 Token 化与
多模态骨干（vis-token/vlm/vit）、世界模型（world-model）、开放词汇
（open-vocab）。

### 不提取（有据可查）

- **数据集/基准名**：ShapeNet/ModelNet/ScanNet/Matterport3D/HM3D/S3DIS/
  NYU/KITTI/nuScenes/Waymo/DTU/Tanks and Temples/ScanRefer/ScanQA/
  EmbodiedScan/VSI-Bench/VSI-SUPER/MMSI-Bench/MindCube/OmniSpatial/SITE/
  SpatialScore/Spatial4D-Bench/OVO-S-Bench——数据集与基准名不建点
- **论文/模型/产品/公司名**：VGGT/MapAnything/DUSt3R/MASt3R/Depth
  Anything/Marigold/DPT/PointNet/DGCNN/Point Transformer/Uni3D/OpenShape/
  Zero-1-to-3/LRM/CAT3D/SAM 3D/Marble/SpatialVLM/3D-LLM/HiSpatial/
  SenseNova-SI/Cambrian-S/World Labs/Meta/Microsoft/腾讯混元等——
  概念要点进 note，名字不建点
- **§2.4 评价指标速查表**（CD/EMD/AbsRel/mIoU/mAP/PSNR）→ metrics
  已有 + 指标名不建点
- **§2.5 研究趋势汇聚路径/里程碑年表**——组织性框架
- **§5.4 数据集选型建议**——方法论不建点
- **§6 论文精读（26 篇）**——配套页面引用
- **§7 总结与展望**（统一空间基础模型/流式记忆/闭环交互）——展望不建点

## 原文要点留档

### 能力栈（§1-2）
- 四层次：空间感知→空间重建→空间理解→空间推理（感知供重建原始数据、
  重建供理解几何基础、理解供推理语义上下文）
- 传感器五类对比：LiDAR（ToF 精度高/稀疏无颜色）、RGB-D（像素对齐/
  室外易干扰）、立体（成本低/依赖纹理）、单目（廉价/尺度歧义）、
  事件相机（高动态低延迟/分辨率低）
- 三维表示六类：点云/体素/网格/隐式场/3D 高斯/深度图
- 相机数学：针孔模型 P=K[R|t]、径向/切向畸变、DLT 标定（6 点对 SVD）、
  Zhang 平面标定（单应+LM 精化）；旋转：欧拉角万向节锁、四元数双覆盖、
  轴角/Rodrigues 公式、3GS 朝向四元数参数化
- 任务五分类：几何感知/三维重建/检测识别/理解推理/具身导航

### 点云处理（§4.1）
- PointNet：共享 MLP+max pooling 对称聚合解决无序性、T-Net 对齐变换
- PointNet++：FPS+Ball Query 层级化局部特征、MSG 多尺度抗密度变化
- DGCNN：特征空间动态 k-NN 图+EdgeConv 边特征
- Point Transformer：向量自注意力（逐维权重）+位置编码；v2 分组多头
- 三维基础模型：Uni3D（千万级对比预训练、零样本跨模态检索）、
  OpenShape（CLIP 迁移）、Point-BERT/Point-MAE（自监督）

### 深度估计（§4.2）
- DPT：ViT 多层 patch 融入解码器、尺度不变损失
- Depth Anything：150 万种子→教师伪标签 6200 万无标注+强增强；
  V2 合成数据+度量尺度版
- Marigold：Stable Diffusion 先验+微调，多步去噪生成深度
- 经典立体：对极几何（F/E 矩阵、SVD 恢复位姿）、立体纠正+视差
  d=fB/Z、SGM 多方向路径聚合（P1/P2 平滑惩罚）、Census 变换抗光照；
  局限=弱纹理空洞/透明物体/手工参数/依赖标定双目

### 神经三维重建（§4.3）
- 经典 SfM：SIFT→RANSAC F 矩阵→本质矩阵分解→三角化→增量 PnP 注册→
  BA（Huber 鲁棒核）→MVS；COLMAP 为基准（AUC@5/10/20°）
- NeRF：MLP (x,d)→(c,σ)、体积渲染、光度监督；扩展 Mip-NeRF 360/
  Instant-NGP（秒级）/Block-NeRF
- 3DGS：各向异性高斯（位置/协方差/不透明度/SH）、splatting 投影+
  深度排序 α-blend、自适应密度控制（clone/split）；实时 30FPS、
  分钟级训练；动态化=Dynamic 3DGS/4DGS/Deformable
- 前馈：DUSt3R（图像对→点图，突破高重叠依赖）、MASt3R（+特征匹配）、
  VGGT（单 Transformer 一次前馈出相机/深度/点图/轨迹，CVPR 2025
  Best Paper）、MapAnything（任意先验输入+度量尺度，12+ 任务）
- 2026 前馈进展：VGGT-Ω 寄存器注意力（显存 30%、数据 15×、Sintel
  +77%）、π³ 置换等变、StreamVGGT/InfiniteVGGT/LingBot-Map 流式
  上万帧、WorldMirror 任意先验多输出
- 三维生成：Zero-1-to-3（视角生成）、LRM（秒级前馈 NeRF）、CAT3D
  （1-3 张图）、SAM 3D（真实场景单图：几何+纹理+布局，胜率 5:1）、
  World Labs Marble（可生成可探索三维世界）

### 三维检测与场景理解（§4.4）
- LiDAR 体素三件套：VoxelNet（VFE+3D 卷积，开销大）→SECOND（稀疏
  卷积实用化）→PointPillars（柱编码 2D CNN，62 FPS 工业基线）
- BEVFormer：可变形注意力空间交叉+时间自注意力
- 占用预测演进：稠密 Transformer（TPVFormer 三平面）→稀疏/自适应
  （AdaOcc ROI 分辨率/SparseOcc/GaussianFormer 高斯）→线性骨干
  （OccMamba 希尔伯特曲线/OccRWKV）→时序世界模型（GaussianWorld）、
  V2V 协同抗遮挡
- 3D 场景图（3DSSG）：节点物体/边空间关系，与稠密占用互补

### 空间感知语言模型（§4.5）
- ScanRefer：3D 视觉定位（语言→三维框，5.2 万条描述）
- 3D-LLM：扩散特征提取器把点云映射为 token 注入 LLM，统一问答/
  定位/对话
- SpatialVLM：三维传感器自动生成定量空间 QA（距离/方位/大小）
- EmbodiedScan：第一人称 RGB-D 流、5000+ 场景 146 万实例
- 四主线（2025-26）：几何编码器接入（Spatial-MLLM 双编码器/VLM-3R/
  SpatialStack 多层对齐）、空间数据规模化（SenseNova-SI 800 万条
  VSI 68.8%）、可验证奖励 RL（SpaceR 地图想象 +11.6pp/SpatialLadder/
  Spatial-SSRL 无标注自 RL）、流式长时记忆（Cambrian-S 空间超感知
  四级/预测式感知）
- 多视角路线：LLaVA-3D（2D patch 按位姿提升）、Video-3D LLM、
  Ross3D（跨视角重建+全局 BEV 重建自监督目标，缓解 3D 数据瓶颈）
- 语言高斯溅射：语义喷涂到 3DGS+渲染蒸馏（SplatTalk/LangSplatV2/
  OpenGaussian/GaussianVLM），3DGS 作空间记忆支撑语言推理

### 数据集与评测（§5）
- 选型组合：合成原型（ModelNet/ShapeNet）、室内（ScanNet+S3DIS+
  ScanRefer）、渲染（DTU+T&T+Mip-NeRF 360）、自驾（nuScenes+Waymo）、
  具身（Habitat+HM3D）、空间推理（VSI-Bench+MMSI+MindCube）
- 陷阱：域匹配/标注一致性（坐标系与度量统一）/训练测试泄露
  （scene-level split）
- 基准洞察：多视角对应与视角转换最弱（map-then-reason 优于纯 CoT）、
  长时流式断崖（>60min 几乎全败）、早期基准饱和（VSI 60-70%）

### 总结（§7）
- 三点变化：几何感知基础模型化（前馈+扩展规律、几何 token 成 VLM/
  VLA 输入）、空间推理从补数据到改训练架构（编码器/数据/RL 三路）、
  评测转向难设定（多图/视角转换/长时/流式）
- 未来：统一空间基础模型（重建理解生成共享表示）、流式长时空间记忆、
  闭环具身交互（任务成功率检验）、物理推理（因果/具身常识）
