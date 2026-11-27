---
title: "深度学习数学基础（张量/矩阵微积分/生成模型）"
description: "在机器学习数学基础上深入深度学习特有数学工具：张量运算、矩阵微积分与自动微分、非凸优化、变分推断与生成模型、数值方法。"
skill_id: "dl-math"
level: "进阶"
status: "learning"
draft: false
---

深度学习用多层非线性变换从原始数据中逐层提取抽象特征。相比传统机器学习，它引入了更复杂的矩阵运算、更深的优化挑战、以及独特的信息论应用（如生成模型中的变分推断）。本文档在 L1 机器学习数学基础上，深入讲解深度学习特有的数学工具。

## 一、线性代数进阶

深度网络的每一层都是一次矩阵变换，理解高阶线性代数概念对分析网络行为至关重要。

### 核心知识点

- 张量运算：标量、向量、矩阵、高阶张量的定义与运算规则，张量缩并（contraction），einsum 表示法（如 `einsum('ij,jk->ik', A, B)` 表示矩阵乘法）
- 矩阵分解进阶：LU 分解（高斯消元的矩阵形式）、QR 分解（Gram-Schmidt 正交化）、Cholesky 分解（对称正定矩阵 $$A = LL^T$$），在参数初始化和预条件中的作用
- 条件数与数值稳定性：条件数 $$\kappa(A) = \|A\| \cdot \|A^{-1}\|$$，条件数过大导致梯度爆炸/消失，与网络深度的关系
- 正交矩阵与正交变换：$$Q^TQ = I$$，保范性（不改变向量长度），正交初始化（Orthogonal Initialization）的理论动机
- 特征值分解的应用：谱图理论（Graph Neural Networks 基础）、PCA 的矩阵推导、协方差矩阵的特征分解与白化变换
- 低秩近似与参数压缩：SVD 分解用于模型压缩，LoRA（Low-Rank Adaptation）的数学原理：$$\Delta W = BA$$ 其中 $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$, $r \ll \min(d,k)$

### 参考资源

- 《Deep Learning》（Goodfellow, Bengio, Courville）第 2 章 — 深度学习中的线性代数，deeplearningbook.org 免费在线阅读
- 《The Matrix Calculus You Need For Deep Learning》（Terence Parr, Jeremy Howard）— explained.ai/matrix-calculus 免费阅读
- Stanford CS229 Linear Algebra Review — cs229.stanford.edu/materials.html
- LoRA 原论文：Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022, arxiv.org/abs/2106.09685

### 验收自测

1. 用 einsum 表示以下运算：批量矩阵乘法 $C_{bij} = \sum_k A_{bik} B_{bkj}$
2. 解释为什么深层网络容易出现梯度消失/爆炸，以及正交初始化和残差连接如何缓解
3. 推导 LoRA 的参数量相比全量微调减少了多少倍（用 $d$, $k$, $r$ 表示）

## 二、矩阵微积分

反向传播是深度学习训练的基石，其本质是多层 Jacobian 矩阵的链式乘积。

### 核心知识点

- 标量对向量求导：$\frac{\partial L}{\partial \mathbf{x}}$ 是梯度向量，方向为 $L$ 增长最快的方向
- 标量对矩阵求导：$\frac{\partial L}{\partial W}$ 是与 $W$ 同形的矩阵，$(\frac{\partial L}{\partial W})_{ij} = \frac{\partial L}{\partial W_{ij}}$
- 向量对向量求导（Jacobian）：$\mathbf{y} = f(\mathbf{x})$ 的 Jacobian $J_{ij} = \frac{\partial y_i}{\partial x_j}$，链式法则 $$J_{total} = J_L \cdot J_{L-1} \cdots J_1$$
- 矩阵对矩阵求导：使用向量化（vec 算子）和 Kronecker 积处理，$$\mathrm{vec}(AXB) = (B^T \otimes A)\mathrm{vec}(X)$$
- 反向传播的矩阵形式：全连接层 $y = Wx + b$，$$\frac{\partial L}{\partial W} = \frac{\partial L}{\partial y} \cdot x^T$$，$$\frac{\partial L}{\partial x} = W^T \cdot \frac{\partial L}{\partial y}$$
- 自动微分原理：前向模式 vs 反向模式自动微分，计算图（Computational Graph），反向模式等价于反向传播
- 二阶信息：Hessian 矩阵在深度学习中的角色，Fisher 信息矩阵与 Hessian 的关系，K-FAC（Kronecker-Factored Approximate Curvature）

### 参考资源

- 《The Matrix Calculus You Need For Deep Learning》（Terence Parr, Jeremy Howard）— explained.ai/matrix-calculus 最直观的矩阵微积分教程
- Stanford CS231n 反向传播笔记 — cs231n.github.io/optimization-2，手推反向传播的最佳教程
- 《Deep Learning》第 4 章 — 数值计算，第 6 章 — 深度前馈网络中的反向传播推导
- Jukka Suomela《Matrix Calculus》— 矩阵微积分的系统笔记，涵盖向量化和 Kronecker 积

### 验收自测

1. 手推一个两层全连接网络 $L = \ell(W_2 \sigma(W_1 x + b_1) + b_2, y)$ 的反向传播全过程，写出每个参数的梯度
2. 解释为什么反向模式自动微分（反向传播）比前向模式更适合深度学习（输入维度 >> 输出维度）
3. 推导 Batch Normalization 前向传播的反向传播梯度，说明为什么它比普通层更复杂

## 三、优化理论进阶

深度学习的优化面临非凸地形、大规模参数、鞍点密集等独特挑战，催生了一系列专门的优化算法。

### 核心知识点

- 动量法（Momentum）：$$v_{t+1} = \beta v_t + \nabla f(\theta_t)$$，$$\theta_{t+1} = \theta_t - \alpha v_{t+1}$$，物理类比（球在损失曲面上滚动），Nesterov 加速动量
- RMSProp：自适应学习率 $$r_t = \rho r_{t-1} + (1-\rho)g_t^2$$，$$\theta \leftarrow \theta - \frac{\alpha}{\sqrt{r_t + \epsilon}}g_t$$，解决 Adagrad 学习率单调递减问题
- Adam 优化器：同时跟踪一阶矩 $m_t$ 和二阶矩 $v_t$，偏差修正 $$\hat{m}_t = \frac{m_t}{1-\beta_1^t}$$，$$\hat{v}_t = \frac{v_t}{1-\beta_2^t}$$，理解超参数 $\beta_1=0.9, \beta_2=0.999$ 的含义
- AdamW：解耦权重衰减 $$\theta_{t+1} = \theta_t - \alpha(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon} + \lambda\theta_t)$$，与 L2 正则化的区别
- 学习率调度：Warmup（线性预热）、Cosine Annealing（$$\alpha_t = \alpha_{min} + \frac{1}{2}(\alpha_{max} - \alpha_{min})(1 + \cos(\frac{t\pi}{T}))$$）、Step Decay、One-Cycle Policy
- Batch Normalization 数学：训练时 $$\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$$，推理时使用移动平均统计量，$\gamma$ 和 $\beta$ 的可学习参数
- 梯度裁剪：按范数裁剪 $\|g\| > c$ 时 $g \leftarrow g \cdot \frac{c}{\|g\|}$，按值裁剪 $g \leftarrow \mathrm{clip}(g, -c, c)$，防止梯度爆炸
- 分布式优化：数据并行（Data Parallel）的梯度同步，梯度累积（Gradient Accumulation），通信瓶颈与 AllReduce

### 参考资源

- 《Deep Learning》第 8 章 — 深度网络优化，系统覆盖各种优化器及收敛分析
- Sebastian Ruder《An overview of gradient descent optimization algorithms》— ruder.io/optimizing-gradient-descent 最佳优化器综述
- Adam 原论文：Kingma & Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015, arxiv.org/abs/1412.6980
- AdamW 原论文：Loshchilov & Hutter, "Decoupled Weight Decay Regularization", ICLR 2019, arxiv.org/abs/1711.05101
- Lilian Weng《Learning Rate Scheduling》— lilianweng.github.io

### 验收自测

1. 推导 Adam 优化器的参数更新公式，解释偏差修正的必要性（为什么 $m_0 = 0$ 会导致初期估计偏低）
2. 比较 SGD + Momentum、RMSProp、Adam 在不同损失地形上的行为差异
3. 解释 Batch Normalization 为什么能加速训练（从梯度流和内部协变量偏移两个角度）

## 四、概率与信息论

深度学习中概率与信息论的应用从基础的交叉熵损失，扩展到变分推断和生成模型的理论基础。

### 核心知识点

- 变分推断（Variational Inference）：将后验推断转为优化问题，$q(z|x) \approx p(z|x)$，证据下界 $$\mathrm{ELBO} = E_{q}[\log p(x|z)] - D_{KL}(q(z|x)\|p(z))$$
- VAE 的数学推导：重参数化技巧 $$z = \mu + \sigma \odot \epsilon$$（$\epsilon \sim \mathcal{N}(0,1)$），ELBO 作为损失函数，KL 项的正则化作用
- GAN 的博弈论：$$\min_G \max_D V(D,G) = E[\log D(x)] + E[\log(1 - D(G(z)))]$$，纳什均衡、模式崩塌的数学解释
- Flow Matching / 连续归一化流：常微分方程（ODE）建模概率分布，$$p(x) = p(z_0) \exp(-\int_0^T \mathrm{tr}(\frac{\partial f}{\partial z})dt)$$，变量替换公式
- 互信息：$$I(X;Y) = H(X) - H(X|Y) = D_{KL}(p(x,y)\|p(x)p(y))$$，信息瓶颈理论（Information Bottleneck）与泛化的关系
- 扩散模型数学：前向过程 $$q(x_t|x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t}x_{t-1}, \beta_t I)$$，反向过程学习去噪，ELBO 分解，Score Matching 与 Langevin 采样

### 参考资源

- 《Deep Learning》第 20 章 — 深度生成模型，覆盖 VAE 和 GAN 的数学
- Stanford CS228 概率图模型 — ermongroup.github.io/cs228-notes，变分推断的清晰讲解
- VAE 原论文：Kingma & Welling, "Auto-Encoding Variational Bayes", ICLR 2014, arxiv.org/abs/1312.6114
- Lilian Weng《Understanding Diffusion Models: A Unified Perspective》— lilianweng.github.io 扩散模型最佳综述
- Flow Matching 综述：Lipman et al., "Flow Matching for Generative Modeling", ICLR 2023, arxiv.org/abs/2210.02747

### 验收自测

1. 从变分推断出发推导 VAE 的 ELBO，解释重参数化技巧解决了什么问题
2. 推导扩散模型前向过程的边际分布 $q(x_t|x_0)$，证明它也是高斯分布
3. 解释 GAN 训练不稳定性的数学原因，以及 WGAN（Wasserstein GAN）如何用 Earth Mover Distance 改善

## 五、数值方法

大模型训练的工程细节背后都是数值分析问题，理解浮点精度和数值稳定性直接影响训练成败。

### 核心知识点

- 浮点表示：IEEE 754 标准，FP32（32 位，1+8+23）、FP16（16 位，1+5+10）、BF16（16 位，1+8+7），动态范围和精度的权衡
- 混合精度训练：前向和反向使用 FP16/BF16，主权重和梯度累加保持 FP32，损失缩放（Loss Scaling）防止梯度下溢
- 梯度累积：在显存不足时通过累积多个 mini-batch 的梯度等效大 batch，$$\nabla L = \frac{1}{K}\sum_{k=1}^{K}\nabla L_k$$
- 数值稳定性技巧：LogSumExp 技巧 $$\log\sum_i e^{x_i} = c + \log\sum_i e^{x_i - c}$$（$c = \max_i x_i$），Softmax 的数值稳定实现
- 条件数在深度学习中的表现：深层网络的 Hessian 条件数分析，预条件技术（Preconditioning）
- 量化（Quantization）：训练后量化（PTQ）、量化感知训练（QAT），INT8/INT4 量化的数学原理，$q = \mathrm{round}(x/s) + z$

### 参考资源

- 《Deep Learning》第 4 章 — 数值计算，覆盖浮点精度、条件数、数值稳定性
- NVIDIA Mixed Precision Training 文档 — docs.nvidia.com/deeplearning/performance/mixed-precision-training
- GPTQ 论文：Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", arxiv.org/abs/2210.17323
- AWQ 论文：Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", arxiv.org/abs/2306.00978

### 验收自测

1. 解释 FP16 和 BF16 各自的优缺点，为什么大模型训练更倾向 BF16
2. 推导 LogSumExp 的数值稳定实现，解释为什么直接计算 $\log\sum e^{x_i}$ 会溢出
3. 说明混合精度训练中 Loss Scaling 的作用机制，以及为什么 BF16 通常不需要 Loss Scaling

## 六、学科间的递进关系

深度学习的数学建立在机器学习基础之上，并向更专业的方向延伸：

- **L1 线性代数 → L2 线性代数进阶**：从矩阵运算扩展到张量运算和高级分解，新增条件数分析
- **L1 微积分 → L2 矩阵微积分**：从标量/向量微积分扩展到矩阵和张量微积分，支撑反向传播分析
- **L1 优化 → L2 优化进阶**：从凸优化扩展到非凸优化，引入自适应学习率和分布式优化
- **L1 概率/信息论 → L2 概率与信息论**：从基础分布扩展到变分推断和生成模型的概率框架
- **新增数值方法**：深度学习特有的工程数学，浮点精度和数值稳定性

深度学习的全部数学工具又是 L3-L5（自动驾驶、机器人、具身智能）的感知和决策模块的基础。

## 七、推荐学习顺序

| 阶段 | 内容 | 产出 |
|------|------|------|
| 第 1 周 | 前置复习：回顾 L1 线性代数和微积分核心 | 能流畅进行矩阵求导 |
| 第 2-3 周 | 线性代数进阶：张量运算、矩阵分解、条件数 | 能用 einsum 表示复杂张量运算 |
| 第 4-5 周 | 矩阵微积分：Jacobian、反向传播、自动微分 | 能手推任意网络的反向传播 |
| 第 6-7 周 | 优化进阶：Adam/AdamW、学习率调度、BN | 能分析不同优化器的收敛行为 |
| 第 8-9 周 | 概率与信息论：VAE、GAN、扩散模型数学 | 能推导主流生成模型的损失函数 |
| 第 10 周 | 数值方法：混合精度、量化、数值稳定性 | 能诊断训练中的数值问题 |

## 八、跨领域交叉

深度学习数学是连接基础数学和应用领域的桥梁：

- **与自动驾驶**：视觉感知骨干网络（CNN/ViT）依赖深度学习全套数学；3D 检测网络需要理解点云上的张量运算
- **与机器人**：策略学习（Policy Learning）需要概率推断和优化理论；Sim-to-Real 迁移涉及域适应的概率建模
- **与具身智能**：VLA 模型的视觉编码器是深度网络；扩散策略（Diffusion Policy）直接建立在扩散模型数学之上；强化学习中的 Value 网络和 Policy 网络都是深度模型
