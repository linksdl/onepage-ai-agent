# 全库文档驱动阅读清单（脚本生成 · `python3 scripts/gen_source_backlog.py`）

> **以本地课程/书籍文档为准**：逐篇逐节读内容 → 反推并校验它该映射到哪些技能 → 填充或纠正技能 md / 补面试题。
> 清单覆盖 Techs 全部有效课程（md + pdf），原有 7 源 key 兼容旧已读记录；跨目录重复课程已去重。

## 每轮流程（取 1 篇文档）
1. 取下表第一个「待读」文档。md 直接读全文；pdf 用 `python3` + `pypdf` 抽文本。Techs 目录**只读**。
2. 逐章/逐节理解内容，列出它实际讲的知识点（不要依赖预置映射）。
3. 反推每个知识点对应哪些现有技能 ID；缺失/错误则补进该技能 md；全新领域则新增技能点。
4. 文档里若是题目/例题，按 `sources/content/interview/` 规范补题。
5. `python3 scripts/sync.py` → `~/.local/bin/hugo --minify --source site` → 清洁度校验（本地痕迹必须为 0）。
6. 把该文档 key 写入 `docs-reading-state.json` 值为 `已读`，刷新本清单。
7. 按课程主题批量推进；每 10 个技能一批校验、构建、提交、推送。

## 进度：587/1826 篇文档已读


## 动手学深度学习 d2l（129/146）


### chapter_preliminaries

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `autograd.md` | 自动微分 | ✅ 已读 |
| `calculus.md` | 微积分 | ✅ 已读 |
| `index.md` | 预备知识 | ⬜ 待读 |
| `linear-algebra.md` | 线性代数 | ✅ 已读 |
| `lookup-api.md` | 查阅文档 | ✅ 已读 |
| `ndarray.md` | 数据操作 | ✅ 已读 |
| `pandas.md` | 数据预处理 | ✅ 已读 |
| `probability.md` | 概率 | ✅ 已读 |

### chapter_linear-networks

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `image-classification-dataset.md` | 图像分类数据集 | ✅ 已读 |
| `index.md` | 线性神经网络 | ⬜ 待读 |
| `linear-regression-concise.md` | 线性回归的简洁实现 | ✅ 已读 |
| `linear-regression-scratch.md` | 线性回归的从零开始实现 | ✅ 已读 |
| `linear-regression.md` | 线性回归 | ✅ 已读 |
| `softmax-regression-concise.md` | softmax回归的简洁实现 | ✅ 已读 |
| `softmax-regression-scratch.md` | softmax回归的从零开始实现 | ✅ 已读 |
| `softmax-regression.md` | softmax回归 | ✅ 已读 |

### chapter_multilayer-perceptrons

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `backprop.md` | 前向传播、反向传播和计算图 | ✅ 已读 |
| `dropout.md` | 暂退法（Dropout） | ✅ 已读 |
| `environment.md` | 环境和分布偏移 | ✅ 已读 |
| `index.md` | 多层感知机 | ⬜ 待读 |
| `kaggle-house-price.md` | 实战Kaggle比赛：预测房价 | ✅ 已读 |
| `mlp-concise.md` | 多层感知机的简洁实现 | ✅ 已读 |
| `mlp-scratch.md` | 多层感知机的从零开始实现 | ✅ 已读 |
| `mlp.md` | 多层感知机 | ✅ 已读 |
| `numerical-stability-and-init.md` | 数值稳定性和模型初始化 | ✅ 已读 |
| `underfit-overfit.md` | 模型选择、欠拟合和过拟合 | ✅ 已读 |
| `weight-decay.md` | 权重衰减 | ✅ 已读 |

### chapter_deep-learning-computation

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `custom-layer.md` | 自定义层 | ✅ 已读 |
| `deferred-init.md` | 延后初始化 | ✅ 已读 |
| `index.md` | 深度学习计算 | ⬜ 待读 |
| `model-construction.md` | 层和块 | ✅ 已读 |
| `parameters.md` | 参数管理 | ✅ 已读 |
| `read-write.md` | 读写文件 | ✅ 已读 |
| `use-gpu.md` | GPU | ✅ 已读 |

### chapter_convolutional-neural-networks

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `channels.md` | 多输入多输出通道 | ✅ 已读 |
| `conv-layer.md` | 图像卷积 | ✅ 已读 |
| `index.md` | 卷积神经网络 | ⬜ 待读 |
| `lenet.md` | 卷积神经网络（LeNet） | ✅ 已读 |
| `padding-and-strides.md` | 填充和步幅 | ✅ 已读 |
| `pooling.md` | 汇聚层 | ✅ 已读 |
| `why-conv.md` | 从全连接层到卷积 | ✅ 已读 |

### chapter_convolutional-modern

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `alexnet.md` | 深度卷积神经网络（AlexNet） | ✅ 已读 |
| `batch-norm.md` | 批量规范化 | ✅ 已读 |
| `densenet.md` | 稠密连接网络（DenseNet） | ✅ 已读 |
| `googlenet.md` | 含并行连结的网络（GoogLeNet） | ✅ 已读 |
| `index.md` | 现代卷积神经网络 | ⬜ 待读 |
| `nin.md` | 网络中的网络（NiN） | ✅ 已读 |
| `resnet.md` | 残差网络（ResNet） | ✅ 已读 |
| `vgg.md` | 使用块的网络（VGG） | ✅ 已读 |

### chapter_recurrent-neural-networks

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `bptt.md` | 通过时间反向传播 | ✅ 已读 |
| `index.md` | 循环神经网络 | ⬜ 待读 |
| `language-models-and-dataset.md` | 语言模型和数据集 | ✅ 已读 |
| `rnn-concise.md` | 循环神经网络的简洁实现 | ✅ 已读 |
| `rnn-scratch.md` | 循环神经网络的从零开始实现 | ✅ 已读 |
| `rnn.md` | 循环神经网络 | ✅ 已读 |
| `sequence.md` | 序列模型 | ✅ 已读 |
| `text-preprocessing.md` | 文本预处理 | ✅ 已读 |

### chapter_recurrent-modern

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `beam-search.md` | 束搜索 | ✅ 已读 |
| `bi-rnn.md` | 双向循环神经网络 | ✅ 已读 |
| `deep-rnn.md` | 深度循环神经网络 | ✅ 已读 |
| `encoder-decoder.md` | 编码器-解码器架构 | ✅ 已读 |
| `gru.md` | 门控循环单元（GRU） | ✅ 已读 |
| `index.md` | 现代循环神经网络 | ⬜ 待读 |
| `lstm.md` | 长短期记忆网络（LSTM） | ✅ 已读 |
| `machine-translation-and-dataset.md` | 机器翻译与数据集 | ✅ 已读 |
| `seq2seq.md` | 序列到序列学习（seq2seq） | ✅ 已读 |

### chapter_attention-mechanisms

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `attention-cues.md` | 注意力提示 | ✅ 已读 |
| `attention-scoring-functions.md` | 注意力评分函数 | ✅ 已读 |
| `bahdanau-attention.md` | Bahdanau 注意力 | ✅ 已读 |
| `index.md` | 注意力机制 | ⬜ 待读 |
| `multihead-attention.md` | 多头注意力 | ✅ 已读 |
| `nadaraya-waston.md` | 注意力汇聚：Nadaraya-Watson 核回归 | ✅ 已读 |
| `self-attention-and-positional-encoding.md` | 自注意力和位置编码 | ✅ 已读 |
| `transformer.md` | Transformer | ✅ 已读 |

### chapter_optimization

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `adadelta.md` | Adadelta | ✅ 已读 |
| `adagrad.md` | AdaGrad算法 | ✅ 已读 |
| `adam.md` | Adam算法 | ✅ 已读 |
| `convexity.md` | 凸性 | ✅ 已读 |
| `gd.md` | 梯度下降 | ✅ 已读 |
| `index.md` | 优化算法 | ⬜ 待读 |
| `lr-scheduler.md` | 学习率调度器 | ✅ 已读 |
| `minibatch-sgd.md` | 小批量随机梯度下降 | ✅ 已读 |
| `momentum.md` | 动量法 | ✅ 已读 |
| `optimization-intro.md` | 优化和深度学习 | ✅ 已读 |
| `rmsprop.md` | RMSProp算法 | ✅ 已读 |
| `sgd.md` | 随机梯度下降 | ✅ 已读 |

### chapter_computational-performance

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `async-computation.md` | 异步计算 | ✅ 已读 |
| `auto-parallelism.md` | 自动并行 | ✅ 已读 |
| `hardware.md` | 硬件 | ✅ 已读 |
| `hybridize.md` | 编译器和解释器 | ✅ 已读 |
| `index.md` | 计算性能 | ⬜ 待读 |
| `multiple-gpus-concise.md` | 多GPU的简洁实现 | ✅ 已读 |
| `multiple-gpus.md` | 多GPU训练 | ✅ 已读 |
| `parameterserver.md` | 参数服务器 | ✅ 已读 |

### chapter_computer-vision

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `anchor.md` | 锚框 | ✅ 已读 |
| `bounding-box.md` | 目标检测和边界框 | ✅ 已读 |
| `fcn.md` | 全卷积网络 | ✅ 已读 |
| `fine-tuning.md` | 微调 | ✅ 已读 |
| `image-augmentation.md` | 图像增广 | ✅ 已读 |
| `index.md` | 计算机视觉 | ⬜ 待读 |
| `kaggle-cifar10.md` | 实战 Kaggle 比赛：图像分类 (CIFAR-10) | ✅ 已读 |
| `kaggle-dog.md` | 实战Kaggle比赛：狗的品种识别（ImageNet Dogs） | ✅ 已读 |
| `multiscale-object-detection.md` | 多尺度目标检测 | ✅ 已读 |
| `neural-style.md` | 风格迁移 | ✅ 已读 |
| `object-detection-dataset.md` | 目标检测数据集 | ✅ 已读 |
| `rcnn.md` | 区域卷积神经网络（R-CNN）系列 | ✅ 已读 |
| `semantic-segmentation-and-dataset.md` | 语义分割和数据集 | ✅ 已读 |
| `ssd.md` | 单发多框检测（SSD） | ✅ 已读 |
| `transposed-conv.md` | 转置卷积 | ✅ 已读 |

### chapter_natural-language-processing-pretraining

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `approx-training.md` | 近似训练 | ✅ 已读 |
| `bert-dataset.md` | 用于预训练BERT的数据集 | ✅ 已读 |
| `bert-pretraining.md` | 预训练BERT | ✅ 已读 |
| `bert.md` | 来自Transformers的双向编码器表示（BERT） | ✅ 已读 |
| `glove.md` | 全局向量的词嵌入（GloVe） | ✅ 已读 |
| `index.md` | 自然语言处理：预训练 | ⬜ 待读 |
| `similarity-analogy.md` | 词的相似性和类比任务 | ✅ 已读 |
| `subword-embedding.md` | 子词嵌入 | ✅ 已读 |
| `word-embedding-dataset.md` | 用于预训练词嵌入的数据集 | ✅ 已读 |
| `word2vec-pretraining.md` | 预训练word2vec | ✅ 已读 |
| `word2vec.md` | 词嵌入（word2vec） | ✅ 已读 |

### chapter_natural-language-processing-applications

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `finetuning-bert.md` | 针对序列级和词元级应用微调BERT | ✅ 已读 |
| `index.md` | 自然语言处理：应用 | ⬜ 待读 |
| `natural-language-inference-and-dataset.md` | 自然语言推断与数据集 | ✅ 已读 |
| `natural-language-inference-attention.md` | 自然语言推断：使用注意力 | ✅ 已读 |
| `natural-language-inference-bert.md` | 自然语言推断：微调BERT | ✅ 已读 |
| `sentiment-analysis-and-dataset.md` | 情感分析及数据集 | ✅ 已读 |
| `sentiment-analysis-cnn.md` | 情感分析：使用卷积神经网络 | ✅ 已读 |
| `sentiment-analysis-rnn.md` | 情感分析：使用循环神经网络 | ✅ 已读 |

### chapter_appendix-tools-for-deep-learning

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `aws.md` | 使用Amazon EC2实例 | ✅ 已读 |
| `contributing.md` | 为本书做贡献 | ✅ 已读 |
| `d2l.md` | `d2l` API 文档 | ✅ 已读 |
| `index.md` | 附录：深度学习工具 | ⬜ 待读 |
| `jupyter.md` | 使用Jupyter Notebook | ✅ 已读 |
| `sagemaker.md` | 使用Amazon SageMaker | ✅ 已读 |
| `selecting-servers-gpus.md` | 选择服务器和GPU | ✅ 已读 |

### contrib

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `autorec.md` | AutoRec：使用自动编码器预测评分 | ✅ 已读 |
| `ctr.md` | 特征丰富的推荐系统 | ✅ 已读 |
| `fm.md` | 因子分解机 | ✅ 已读 |
| `index.md` | 推荐系统（Recommender Systems） | ⬜ 待读 |
| `mf.md` | 矩阵分解 | ✅ 已读 |
| `movielens.md` | MovieLens数据集 | ✅ 已读 |
| `machine-translation.md` | 机器翻译 | ✅ 已读 |
| `sentiment-analysis-cnn.md` | 文本情感分类：使用卷积神经网络（textCNN） | ✅ 已读 |
| `sentiment-analysis-rnn.md` | 文本情感分类：使用循环神经网络 | ✅ 已读 |
| `similarity-analogy.md` | 求近义词和类比词 | ✅ 已读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `index.md` |  | ⬜ 待读 |

## 深度学习500问（27/27）


### English version

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Chapter 1_MathematicalBasis.md` | Chapter 1 Mathematical Foundation | ✅ 已读 |
| `Chapter 2_TheBasisOfMachineLearning.md` | Chapter 2 Fundamentals of Machine Learni | ✅ 已读 |
| `ChapterIII_DeepLearningFoundation.md` | Chapter 3 Foundation of Deep Learning | ✅ 已读 |
| `ChapterIV_ClassicNetwork.md` | Chapter 4 Classic Network | ✅ 已读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `_sidebar.md` |  | ✅ 已读 |

### ch01_数学基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第一章_数学基础.md` | 第一章 数学基础 | ✅ 已读 |

### ch02_机器学习基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第二章_机器学习基础.md` | 第二章 机器学习基础 | ✅ 已读 |

### ch03_深度学习基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第三章_深度学习基础.md` | 第三章 深度学习基础 | ✅ 已读 |

### ch04_经典网络

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第四章_经典网络.md` | 第四章 经典网络解读 | ✅ 已读 |

### ch05_卷积神经网络(CNN)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第五章_卷积神经网络(CNN).md` | 第五章 卷积神经网络（CNN） | ✅ 已读 |

### ch06_循环神经网络(RNN)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第六章_循环神经网络(RNN).md` | 第六章 循环神经网络(RNN) | ✅ 已读 |

### ch07_生成对抗网络(GAN)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `ch7.md` | 第七章 生成对抗网络 | ✅ 已读 |

### ch08_目标检测

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第八章_目标检测.md` | 第八章  目标检测 | ✅ 已读 |

### ch09_图像分割

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第九章_图像分割.md` | 第九章 图像分割 | ✅ 已读 |

### ch10_强化学习

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第十章_强化学习.md` | 第十章 强化学习 | ✅ 已读 |

### ch11_迁移学习

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第十一章_迁移学习.md` | 第十一章 迁移学习 | ✅ 已读 |

### ch12_网络搭建及训练

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第十二章_网络搭建及训练.md` | 第十二章 网络搭建及训练 | ✅ 已读 |

### ch13_优化算法

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第十三章_优化算法.md` | 第一十三章 优化算法 | ✅ 已读 |

### ch14_超参数调整

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第十四章_超参数调整.md` | 第十四章 超参数调整 | ✅ 已读 |

### ch15_GPU和框架选型

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第十五章_异构运算、GPU及框架选型.md` | 第十五章 异构计算， GPU和框架选型指南 | ✅ 已读 |

### ch16_自然语言处理(NLP)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第十六章_NLP.md` | 第十六章 NLP | ✅ 已读 |

### ch17_模型压缩、加速及移动端部署

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `17.8.1 NCNN部署.md` | add_subdirectory(examples) | ✅ 已读 |
| `第十七章_模型压缩、加速及移动端部署.md` | 第十七章 模型压缩及移动端部署 | ✅ 已读 |

### ch18_后端架构选型、离线及实时计算

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第十八章_后端架构选型、离线及实时计算.md` | 第十八章_后端架构选型、离线及实时计算 | ✅ 已读 |

### ch18_后端架构选型及应用场景

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第十八章_后端架构选型及应用场景.md` | 第十八章  后端架构选型及应用场景 | ✅ 已读 |

### ch19_软件专利申请及权利保护

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第十九章_软件专利申请及权利保护.md` | 第十九章  软件（算法）专利申请及权利保护 | ✅ 已读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `目录预览.md` | 目录	2 | ✅ 已读 |

## 算法岗面试宝典（88/88）


### AI多模态基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `多模态-大模型主干.md` |  | ✅ 已读 |
| `多模态-核心模型.md` |  | ✅ 已读 |
| `多模态-模态生成器.md` |  | ✅ 已读 |
| `多模态-模态编码器.md` | 加载模型 | ✅ 已读 |
| `多模态-理论知识.md` |  | ✅ 已读 |
| `多模态-训练与微调.md` |  | ✅ 已读 |
| `多模态-输入映射器.md` |  | ✅ 已读 |
| `多模态-输出映射器.md` |  | ✅ 已读 |

### AI绘画基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `AI绘画大模型基础.md` | 目录 | ✅ 已读 |
| `AI绘画提示词工程基础.md` | 目录 | ✅ 已读 |
| `AI绘画框架基础.md` | 目录 | ✅ 已读 |
| `GAN模型基础.md` | 目录 | ✅ 已读 |
| `人脸分析基础.md` | 目录 | ✅ 已读 |
| `图像处理基础.md` | 目录 | ✅ 已读 |
| `类ControlNet技术基础.md` | 目录 | ✅ 已读 |
| `类LoRA技术基础.md` | 目录 | ✅ 已读 |

### AI视频基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `AI视频训练与微调技术.md` | 目录 | ✅ 已读 |
| `视频理解典型模型与架构.md` | 目录 | ✅ 已读 |
| `视频理解基础知识.md` | 目录 | ✅ 已读 |
| `视频生成典型模型与架构.md` | 目录 | ✅ 已读 |
| `视频生成基础知识.md` |  | ✅ 已读 |
| `视频编辑典型模型与架构.md` | 目录 | ✅ 已读 |
| `视频编辑基础知识.md` | 目录 | ✅ 已读 |
| `训练数据集与性能评测.md` | 目录 | ✅ 已读 |

### 大厂高频算法题

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `各大厂算法面试题.md` | 简介 | ✅ 已读 |
| `大厂高频手撕算法题.md` | 目录 | ✅ 已读 |
| `面试笔试算法题精华.md` | 目录 | ✅ 已读 |

### 大模型基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `基础知识.md` | gensim是自然语言处理的一个重要Python库，它包括了Word2vec | ✅ 已读 |
| `大模型的安全性.md` |  | ✅ 已读 |
| `模型推理与应用.md` | 加载语言模型 | ✅ 已读 |
| `经典模型与架构.md` |  | ✅ 已读 |
| `训练与微调技术.md` |  | ✅ 已读 |
| `训练数据集与性能评测.md` |  | ✅ 已读 |

### 开放性问题

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `AI业务场景问题.md` | 目录 | ✅ 已读 |
| `AI行业发展趋势问题.md` | 目录 | ✅ 已读 |
| `算法工程师个人成长问题.md` | 目录 | ✅ 已读 |

### 数字人基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `2D数字人生成基础.md` | 目录 | ✅ 已读 |
| `3D数字人生成基础.md` | 目录 | ✅ 已读 |
| `3D数据的表示.md` | 目录 | ✅ 已读 |
| `渲染的基础知识.md` | 目录 | ✅ 已读 |

### 数据结构基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `数据结构基础.md` | 目录 | ✅ 已读 |

### 机器学习基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `损失函数知识点.md` | 目录 | ✅ 已读 |
| `机器学习优化方法知识点.md` | 目录 | ✅ 已读 |
| `机器学习基础概念知识点.md` | 目录 | ✅ 已读 |
| `模型评估知识点.md` | 目录 | ✅ 已读 |
| `经典机器学习算法知识点.md` | 目录 | ✅ 已读 |

### 模型部署基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `大模型部署方案.md` | 目录 | ✅ 已读 |
| `推理框架知识点.md` | 目录 | ✅ 已读 |
| `数据处理知识点.md` | 目录 | ✅ 已读 |
| `模型压缩知识点.md` | 目录 | ✅ 已读 |
| `模型部署基础概念.md` | 目录 | ✅ 已读 |
| `自定义算子实现.md` | 目录 | ✅ 已读 |
| `边云端部署知识点.md` | 目录 | ✅ 已读 |

### 深度学习基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `全连接层知识点.md` | 目录 | ✅ 已读 |
| `卷积层知识点.md` | 目录 | ✅ 已读 |
| `数据预处理知识点.md` | 目录 | ✅ 已读 |
| `池化层知识点.md` | 目录 | ✅ 已读 |
| `注意力机制知识点.md` | 目录 | ✅ 已读 |
| `深度学习优化方法知识点.md` | 目录 | ✅ 已读 |
| `深度学习基础概念知识点.md` | 简繁体转换 | ✅ 已读 |
| `深度学习框架知识点.md` | 目录 | ✅ 已读 |
| `激活函数层知识点.md` | 目录 | ✅ 已读 |

### 算法岗面试求职宝典

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `2025年AI算法岗招聘&内推信息汇总.md` |  | ✅ 已读 |
| `AIGC招聘求职关键时间节点.md` |  | ✅ 已读 |
| `AIGC类公司清单与介绍.md` |  | ✅ 已读 |
| `AI算法岗面试经验汇总.md` |  | ✅ 已读 |
| `各AI公司面试辛秘资讯.md` |  | ✅ 已读 |
| `往届AIGC算法岗薪资情况汇总.md` |  | ✅ 已读 |
| `校招违约话术模版.md` |  | ✅ 已读 |

### 经典模型

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `OCR高频知识点.md` | 目录 | ✅ 已读 |
| `ReID高频知识点.md` |  | ✅ 已读 |
| `人脸模型高频知识点.md` | 目录 | ✅ 已读 |
| `图像分割高频知识点.md` | 目录 | ✅ 已读 |
| `图像分类高频知识点.md` | 目录 | ✅ 已读 |
| `强化学习高频知识点.md` | 目录 | ✅ 已读 |
| `目标检测高频知识点.md` | 目录 | ✅ 已读 |
| `目标跟踪高频知识点.md` | 目录 | ✅ 已读 |
| `自然语言处理高频知识点.md` |  | ✅ 已读 |

### 编程基础：C和C++

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `C和C++基础知识高频考点.md` | 目录 | ✅ 已读 |
| `C和C++实战及经典考点.md` |  | ✅ 已读 |
| `C和C++进阶知识高频考点.md` | 目录 | ✅ 已读 |

### 编程基础：Python

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `AI行业常用Python代码案例考频考点.md` | 目录 | ✅ 已读 |
| `Python基础知识高频考点.md` | 目录 | ✅ 已读 |
| `Python进阶知识高频考点.md` | 目录 | ✅ 已读 |

### 计算机基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `操作系统高频知识点.md` | 目录 | ✅ 已读 |
| `数据库高频知识点.md` | 目录 | ✅ 已读 |
| `计算机工程基础高频知识点.md` | 目录 | ✅ 已读 |
| `计算机网络高频知识点.md` | 目录 | ✅ 已读 |

## 深度学习面试宝典（17/17）


### docs

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `SLAM.md` | SLAM | ✅ 已读 |
| `传统图像处理.md` | 传统图像处理 | ✅ 已读 |
| `其它.md` | 其它 | ✅ 已读 |
| `学习资料.md` | 目标检测 | ✅ 已读 |
| `强化学习.md` | 强化学习 | ✅ 已读 |
| `推荐算法.md` | 推荐算法 | ✅ 已读 |
| `数学.md` | 一、线性代数 | ✅ 已读 |
| `数据结构与算法.md` | 数据结构与算法 | ✅ 已读 |
| `机器学习.md` | 机器学习 | ✅ 已读 |
| `深度学习.md` | 深度学习 | ✅ 已读 |
| `深度学习框架.md` | 深度学习框架 | ✅ 已读 |
| `编程语言.md` | 编程语言 | ✅ 已读 |
| `自我介绍.md` | 自我介绍 | ✅ 已读 |
| `自然语言处理.md` | 自然语言处理 | ✅ 已读 |
| `计算机视觉.md` | 计算机视觉 | ✅ 已读 |
| `面试技巧.md` | 面试技巧 | ✅ 已读 |
| `面试经验.md` | 面试经验 | ✅ 已读 |

## 动手学机器学习（35/35）


### 机器学习-吴恩达

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1.CS229-LinearAlgebra.md` | CS229 机器学习课程复习材料-线性代数 | ✅ 已读 |
| `2.CS229-Prob.md` | CS229 机器学习课程复习材料-概率论 | ✅ 已读 |
| `SUMMARY.md` | 斯坦福大学2014机器学习教程中文笔记目录 | ✅ 已读 |
| `math.md` |  | ✅ 已读 |
| `week1.md` |  | ✅ 已读 |
| `week10.md` |  | ✅ 已读 |
| `week2.md` |  | ✅ 已读 |
| `week3.md` |  | ✅ 已读 |
| `week4.md` |  | ✅ 已读 |
| `week5.md` |  | ✅ 已读 |
| `week6.md` |  | ✅ 已读 |
| `week7.md` |  | ✅ 已读 |
| `week8.md` |  | ✅ 已读 |
| `week9.md` |  | ✅ 已读 |

### 机器学习（西瓜书）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `README_french.md` |  | ✅ 已读 |
| `_sidebar.md` |  | ✅ 已读 |
| `chapter1.md` |  | ✅ 已读 |
| `chapter1_FR.md` |  | ✅ 已读 |
| `chapter10.md` |  | ✅ 已读 |
| `chapter11.md` |  | ✅ 已读 |
| `chapter12.md` |  | ✅ 已读 |
| `chapter13.md` |  | ✅ 已读 |
| `chapter14.md` |  | ✅ 已读 |
| `chapter15.md` |  | ✅ 已读 |
| `chapter16.md` |  | ✅ 已读 |
| `chapter2.md` |  | ✅ 已读 |
| `chapter2_FR.md` |  | ✅ 已读 |
| `chapter3.md` |  | ✅ 已读 |
| `chapter4.md` |  | ✅ 已读 |
| `chapter5.md` |  | ✅ 已读 |
| `chapter6.md` |  | ✅ 已读 |
| `chapter7.md` |  | ✅ 已读 |
| `chapter8.md` |  | ✅ 已读 |
| `chapter9.md` |  | ✅ 已读 |
| `errata.md` | 纸质版勘误表 | ✅ 已读 |

## 花书 DeepLearning（12/12）


### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `11 实践方法论.pdf` | 11 实践方法论 | ✅ 已读 |
| `2 线性代数.pdf` | 2 线性代数 | ✅ 已读 |
| `3 概率与信息论.pdf` | 3 概率与信息论 | ✅ 已读 |
| `4 数值计算.pdf` | 4 数值计算 | ✅ 已读 |
| `5 机器学习基础.pdf` | 5 机器学习基础 | ✅ 已读 |
| `6 深度前馈网络.pdf` | 6 深度前馈网络 | ✅ 已读 |
| `7 深度学习中的正则化.pdf` | 7 深度学习中的正则化 | ✅ 已读 |
| `8 深度模型中的优化.pdf` | 8 深度模型中的优化 | ✅ 已读 |
| `9 卷积网络.pdf` | 9 卷积网络 | ✅ 已读 |
| `DL中文.pdf` | DL中文 | ✅ 已读 |
| `DL英文.pdf` | DL英文 | ✅ 已读 |
| `default.pdf` | default | ✅ 已读 |

## 动手学强化学习（143/144）


### DeepLearning-master

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Algorithms for Reinforcement Learning 书籍.pdf` | Algorithms for Reinforcement Learning 书籍 | ✅ 已读 |
| `DP.pdf` | DP | ✅ 已读 |
| `FA.pdf` | FA | ✅ 已读 |
| `MC-TD.pdf` | MC-TD | ✅ 已读 |
| `MDP.pdf` | MDP | ✅ 已读 |
| `RLbook2018.pdf` | RLbook2018 | ✅ 已读 |
| `XX.pdf` | XX | ✅ 已读 |
| `control.pdf` | control | ✅ 已读 |
| `dyna.pdf` | dyna | ✅ 已读 |
| `games.pdf` | games | ✅ 已读 |
| `intro_RL.pdf` | intro_RL | ✅ 已读 |
| `pg.pdf` | pg | ✅ 已读 |
| `Deep-Learning-with-PyTorch.pdf` | Deep-Learning-with-PyTorch | ✅ 已读 |
| `1701.07274.pdf` | 1701.07274 | ✅ 已读 |
| `1810.06339.pdf` | 1810.06339 | ✅ 已读 |
| `Imitation Learning Tutorial.pdf` | Imitation Learning Tutorial | ✅ 已读 |
| `RLbook2020.pdf` | RLbook2020 | ✅ 已读 |
| `Software Manual, UR.pdf` | Software Manual, UR | ✅ 已读 |
| `immitation_learning_I_katef.pdf` | immitation_learning_I_katef | ✅ 已读 |
| `刘树田-论文写作讲义V0.02.pdf` | 刘树田-论文写作讲义V0.02 | ✅ 已读 |
| `强化学习在阿里的技术演进与业务创新.pdf` | 强化学习在阿里的技术演进与业务创新 | ✅ 已读 |
| `机器人学导论（第三版）.pdf` | 机器人学导论（第三版） | ✅ 已读 |
| `AC.pdf` | AC | ✅ 已读 |
| `IRL (v2).pdf` | IRL (v2) | ✅ 已读 |
| `PPO (v3).pdf` | PPO (v3) | ✅ 已读 |
| `QLearning (v2).pdf` | QLearning (v2) | ✅ 已读 |
| `Reward (v3).pdf` | Reward (v3) | ✅ 已读 |
| `深入浅出强化学习：原理入门.pdf` | 深入浅出强化学习：原理入门 | ✅ 已读 |
| `AlphaZero原理与启示.pdf` | AlphaZero原理与启示 | ✅ 已读 |
| `CNN Explain.pdf` | CNN Explain | ✅ 已读 |
| `DQN2015.pdf` | DQN2015 | ✅ 已读 |
| `-1709.06670.pdf` | -1709.06670 | ✅ 已读 |
| `10.1.1.80.7501.pdf` | 10.1.1.80.7501 | ✅ 已读 |
| `1301.3592.pdf` | 1301.3592 | ✅ 已读 |
| `1309.2660.pdf` | 1309.2660 | ✅ 已读 |
| `1504.00702.pdf` | 1504.00702 | ✅ 已读 |
| `1509.06113.pdf` | 1509.06113 | ✅ 已读 |
| `1509.06461.pdf` | 1509.06461 | ✅ 已读 |
| `1509.06825.pdf` | 1509.06825 | ✅ 已读 |
| `1512.03012.pdf` | 1512.03012 | ✅ 已读 |
| `1603.02199.pdf` | 1603.02199 | ✅ 已读 |
| `1610.00673.pdf` | 1610.00673 | ✅ 已读 |
| `1701.08878.pdf` | 1701.08878 | ✅ 已读 |
| `1703.00727.pdf` | 1703.00727 | ✅ 已读 |
| `1709.06009.pdf` | 1709.06009 | ✅ 已读 |
| `1709.06560.pdf` | 1709.06560 | ✅ 已读 |
| `1709.06670.pdf` | 1709.06670 | ✅ 已读 |
| `1709.07857.pdf` | 1709.07857 | ✅ 已读 |
| `1709.10089.pdf` | 1709.10089 | ✅ 已读 |
| `1710.01330 (1).pdf` | 1710.01330 (1) | ✅ 已读 |
| `1710.01330.pdf` | 1710.01330 | ✅ 已读 |
| `1710.06537.pdf` | 1710.06537 | ✅ 已读 |
| `1802.01561.pdf` | 1802.01561 | ✅ 已读 |
| `1802.10264.pdf` | 1802.10264 | ✅ 已读 |
| `1803.00933.pdf` | 1803.00933 | ✅ 已读 |
| `1803.09956.pdf` | 1803.09956 | ✅ 已读 |
| `1804.05172.pdf` | 1804.05172 | ✅ 已读 |
| `1806.10293.pdf` | 1806.10293 | ✅ 已读 |
| `1807.02303.pdf` | 1807.02303 | ✅ 已读 |
| `1811.06711.pdf` | 1811.06711 | ✅ 已读 |
| `1812.03201.pdf` | 1812.03201 | ✅ 已读 |
| `1812.06298.pdf` | 1812.06298 | ✅ 已读 |
| `1903.03227.pdf` | 1903.03227 | ✅ 已读 |
| `1903.11239.pdf` | 1903.11239 | ✅ 已读 |
| `1904.02223.pdf` | 1904.02223 | ✅ 已读 |
| `1904.06703.pdf` | 1904.06703 | ✅ 已读 |
| `1907.11035.pdf` | 1907.11035 | ✅ 已读 |
| `1908.05546.pdf` | 1908.05546 | ✅ 已读 |
| `1908.08659.pdf` | 1908.08659 | ✅ 已读 |
| `1910.02291.pdf` | 1910.02291 | ✅ 已读 |
| `1910.13675.pdf` | 1910.13675 | ✅ 已读 |
| `2004.00784.pdf` | 2004.00784 | ✅ 已读 |
| `2007.04499.pdf` | 2007.04499 | ✅ 已读 |
| `2007.04499v1.pdf` | 2007.04499v1 | ✅ 已读 |
| `3964-double-q-learning.pdf` | 3964-double-q-learning | ✅ 已读 |
| `GraspIt-ICRA04-SVM.pdf` | GraspIt-ICRA04-SVM | ✅ 已读 |
| `GraspIt_RA04-complete-system.pdf` | GraspIt_RA04-complete-system | ✅ 已读 |
| `Kober_IJRR_2013 (1).pdf` | Kober_IJRR_2013 (1) | ✅ 已读 |
| `Kober_IJRR_2013.pdf` | Kober_IJRR_2013 | ✅ 已读 |
| `Learning to See_before Learning to Act.pdf` | Learning to See_before Learning to Act | ✅ 已读 |
| `Motion-Control-of-a-Ball-Throwing-Robot-with-a-Flexible-Robotic-Arm.pdf` | Motion-Control-of-a-Ball-Throwing-Robot-with-a-Flexible-Robotic-Arm | ✅ 已读 |
| `RLbook2020.pdf` | RLbook2020 | ✅ 已读 |
| `arulkumaran2017.pdf` | arulkumaran2017 | ✅ 已读 |
| `deng2019 (1).pdf` | deng2019 (1) | ✅ 已读 |
| `deng2019.pdf` | deng2019 | ✅ 已读 |
| `jwu-shenghu2010.pdf` | jwu-shenghu2010 | ✅ 已读 |
| `ng2006.pdf` | ng2006 | ✅ 已读 |
| `peters2008.pdf` | peters2008 | ✅ 已读 |
| `05_cart_pole.pdf` | 05_cart_pole | ✅ 已读 |
| `1412.6980.pdf` | 1412.6980 | ✅ 已读 |
| `1502.05477.pdf` | 1502.05477 | ✅ 已读 |
| `1506.02438.pdf` | 1506.02438 | ✅ 已读 |
| `1506.05254.pdf` | 1506.05254 | ✅ 已读 |
| `1604.06778.pdf` | 1604.06778 | ✅ 已读 |
| `1707.02286.pdf` | 1707.02286 | ✅ 已读 |
| `1810.01940.pdf` | 1810.01940 | ✅ 已读 |
| `2009.10897.pdf` | 2009.10897 | ✅ 已读 |
| `DeepMind Control Suite.pdf` | DeepMind Control Suite | ✅ 已读 |
| `KakadeLangford-icml2002.pdf` | KakadeLangford-icml2002 | ✅ 已读 |
| `Playing Atari with Deep Reinforcement Learning.pdf` | Playing Atari with Deep Reinforcement Learning | ✅ 已读 |
| `simplified_ppo_objective.pdf` | simplified_ppo_objective | ✅ 已读 |
| `thesis.pdf` | thesis | ✅ 已读 |
| `Dexterous Manipulation with Deep Reinforcement Learning.pdf` | Dexterous Manipulation with Deep Reinforcement Learning | ✅ 已读 |
| `From Virtual Demonstration to Real-World using LSTM and MDN.pdf` | From Virtual Demonstration to Real-World using LSTM and MDN | ✅ 已读 |
| `GAN application.pdf` | GAN application | ✅ 已读 |
| `GAN.pdf` | GAN | ✅ 已读 |
| `1811.06711.pdf` | 1811.06711 | ✅ 已读 |
| `18ICLR_ZERO-SHOT VISUAL IMITATION.pdf` | 18ICLR_ZERO-SHOT VISUAL IMITATION | ✅ 已读 |
| `3054912.pdf` | 3054912 | ✅ 已读 |
| `4545-imitation-learning-by-coaching.pdf` | 4545-imitation-learning-by-coaching | ✅ 已读 |
| `95-alvinn-an-autonomous-land-vehicle-in-a-neural-network.pdf` | 95-alvinn-an-autonomous-land-vehicle-in-a-neural-network | ✅ 已读 |
| `AVID Learning Multi-Stage Tasks viaPixel-Level Translation of Human Videos.pdf` | AVID Learning Multi-Stage Tasks viaPixel-Level Translation of Human Videos | ✅ 已读 |
| `Billard-Grollman2012_ReferenceWorkEntry_ImitationLearningInRobots.pdf` | Billard-Grollman2012_ReferenceWorkEntry_ImitationLearningInRobots | ✅ 已读 |
| `CS234 Notes - Lecture 7Imitation Learning.pdf` | CS234 Notes - Lecture 7Imitation Learning | ✅ 已读 |
| `Generative_Adversarial_Imitation_Learning.pdf` | Generative_Adversarial_Imitation_Learning | ✅ 已读 |
| `Imitation Learning A Survey of Learning Methods.pdf` | Imitation Learning A Survey of Learning Methods | ✅ 已读 |
| `Imitation from Observation--Learning to Imitate Behaviors from Raw Video.pdf` | Imitation from Observation--Learning to Imitate Behaviors from Raw Video | ✅ 已读 |
| `Learning human behaviors from motion capture by adversarial imitation.pdf` | Learning human behaviors from motion capture by adversarial imitation | ✅ 已读 |
| `Model-Free_Imitation_Learning_with_Policy_Optimiza.pdf` | Model-Free_Imitation_Learning_with_Policy_Optimiza | ✅ 已读 |
| `One-Shot Visual Imitation Learning via Meta-Learning.pdf` | One-Shot Visual Imitation Learning via Meta-Learning | ✅ 已读 |
| `One-shot imitation learning.pdf` | One-shot imitation learning | ✅ 已读 |
| `Robust Imitation of Diverse Behaviors.pdf` | Robust Imitation of Diverse Behaviors | ✅ 已读 |
| `Third-Person Imitation Learning.pdf` | Third-Person Imitation Learning | ✅ 已读 |
| `Time-Contrastive Networks-Self-Supervised Learning from Multi-View Observation.pdf` | Time-Contrastive Networks-Self-Supervised Learning from Multi-View Observation | ✅ 已读 |
| `Unsupervised Perceptual Rewards.pdf` | Unsupervised Perceptual Rewards | ✅ 已读 |
| `ho16.pdf` | ho16 | ✅ 已读 |
| `Mastering Chess and Shogi by Self-Play with aGeneral Reinforcement Learning Algorithm.PDF` | Mastering Chess and Shogi by Self-Play with aGeneral Reinforcement Learning Algorithm | ⬜ 待读 |
| `Modeling Purposeful Adaptive Behavior with.pdf` | Modeling Purposeful Adaptive Behavior with | ✅ 已读 |
| `ProofQlearning.pdf` | ProofQlearning | ✅ 已读 |
| `PyRoboLearn.pdf` | PyRoboLearn | ✅ 已读 |
| `Comparative Analysis Between Gazebo and V-REP Robotic Simulators.pdf` | Comparative Analysis Between Gazebo and V-REP Robotic Simulators | ✅ 已读 |
| `ROS2Learn.pdf` | ROS2Learn | ✅ 已读 |
| `Simulation Tools for Model-Based Robotics.pdf` | Simulation Tools for Model-Based Robotics | ✅ 已读 |
| `The Challenge of Reinforcement Learning.pdf` | The Challenge of Reinforcement Learning | ✅ 已读 |
| `alvinn_self_driving.pdf` | alvinn_self_driving | ✅ 已读 |
| `avid.pdf` | avid | ✅ 已读 |
| `cyclegan.pdf` | cyclegan | ✅ 已读 |
| `moba_tencent.pdf` | moba_tencent | ✅ 已读 |
| `sawyer_ball_in_a_cup.pdf` | sawyer_ball_in_a_cup | ✅ 已读 |
| `zero_shot_imitation.pdf` | zero_shot_imitation | ✅ 已读 |
| `中文核心期刊要目总览（2018）(2).pdf` | 中文核心期刊要目总览（2018）(2) | ✅ 已读 |
| `基于层次深度强化学习的带电作业机械臂控制技术.pdf` | 基于层次深度强化学习的带电作业机械臂控制技术 | ✅ 已读 |
| `多智能体深度强化学习研究综述.pdf` | 多智能体深度强化学习研究综述 | ✅ 已读 |
| `模仿学习方法综述及其在机器人领域的应用.pdf` | 模仿学习方法综述及其在机器人领域的应用 | ✅ 已读 |

## 具身·大脑+小脑全栈（0/31）


### 具身大小脑算法综述

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `2505.04769v1.pdf` | 2505.04769v1 | ⬜ 待读 |
| `2507.10672v1.pdf` | 2507.10672v1 | ⬜ 待读 |
| `2508.15201v1.pdf` | 2508.15201v1 | ⬜ 待读 |
| `Large VLM-based Vision-Language-Action Models for Robotic Manipulation A Survey.pdf` | Large VLM-based Vision-Language-Action Models for Robotic Manipulation A Survey | ⬜ 待读 |
| `Survey on Vision-Language-Action Models.pdf` | Survey on Vision-Language-Action Models | ⬜ 待读 |
| `A Survey of Embodied AI：From Simulators to Research Tasks.pdf` | A Survey of Embodied AI：From Simulators to Research Tasks | ⬜ 待读 |
| `Exploring Embodied Multimodal Large Models Development, Datasets, and Future Directions.pdf` | Exploring Embodied Multimodal Large Models Development, Datasets, and Future Directions | ⬜ 待读 |
| `2505.01458v1.pdf` | 2505.01458v1 | ⬜ 待读 |
| `Reinforcement Learning in Vision A Survey.pdf` | Reinforcement Learning in Vision A Survey | ⬜ 待读 |
| `The Developments and Challenges towards Dexterous and Embodied Robotic Manipulation A Survey.pdf` | The Developments and Challenges towards Dexterous and Embodied Robotic Manipulation A Survey | ⬜ 待读 |
| `Teleoperation of Humanoid Robots：A Survey.pdf` | Teleoperation of Humanoid Robots：A Survey | ⬜ 待读 |

### 具身大小脑论文学习资料

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Refined Policy Distillation From VLA Generalists to RL Experts.pdf` | Refined Policy Distillation From VLA Generalists to RL Experts | ⬜ 待读 |
| `Scaling diffusion policy in transformer to 1 billion parameters for robotic manipulation.pdf` | Scaling diffusion policy in transformer to 1 billion parameters for robotic manipulation | ⬜ 待读 |
| `VLA-RL_Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning.pdf` | VLA-RL_Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning | ⬜ 待读 |
| `CoT-VLA_Visual_Chain-of-Thought_Reasoning_for_Vision-Language-Action_Models_CVPR_2025_paper.pdf` | CoT-VLA_Visual_Chain-of-Thought_Reasoning_for_Vision-Language-Action_Models_CVPR_2025_paper | ⬜ 待读 |
| `Smolvla A vision-language-action model for affordable and efficient robotics.pdf` | Smolvla A vision-language-action model for affordable and efficient robotics | ⬜ 待读 |
| `3d-vla A 3d vision-language-action generative world model.pdf` | 3d-vla A 3d vision-language-action generative world model | ⬜ 待读 |
| `ForceVLA_Enhancing VLA Models with a Force-aware MoE for Contact-rich Manipulation.pdf` | ForceVLA_Enhancing VLA Models with a Force-aware MoE for Contact-rich Manipulation | ⬜ 待读 |
| `TLA_Tactile-language-action model for contact-rich manipulation.pdf` | TLA_Tactile-language-action model for contact-rich manipulation | ⬜ 待读 |
| `Tactile-VLA_Unlocking Vision-Language-Action Model's Physical Knowledge for Tactile Generalization.pdf` | Tactile-VLA_Unlocking Vision-Language-Action Model's Physical Knowledge for Tactile Generalization | ⬜ 待读 |
| `VTLA_Vision-tactile-language-action model with preference learning for insertion manipulation.pdf` | VTLA_Vision-tactile-language-action model with preference learning for insertion manipulation | ⬜ 待读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `具身大脑+小脑算法与实战全栈教程 一年期.pdf` | 具身大脑+小脑算法与实战全栈教程 一年期 | ⬜ 待读 |
| `具身大脑+小脑算法与实战全栈教程.pdf` | 具身大脑+小脑算法与实战全栈教程 | ⬜ 待读 |

### 课程PPT汇总

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第2章ppt.pdf` | 第2章ppt | ⬜ 待读 |
| `第3章ppt.pdf` | 第3章ppt | ⬜ 待读 |
| `第一章：具身基础介绍.pdf` | 第一章：具身基础介绍 | ⬜ 待读 |
| `第七章ppt.pdf` | 第七章ppt | ⬜ 待读 |
| `第五章ppt.pdf` | 第五章ppt | ⬜ 待读 |
| `第八章ppt.pdf` | 第八章ppt | ⬜ 待读 |
| `第六章ppt.pdf` | 第六章ppt | ⬜ 待读 |
| `第四章ppt.pdf` | 第四章ppt | ⬜ 待读 |

## LLM Cookbook（111/127）


### content

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1. 简介.md` | 第一章 简介 | ✅ 已读 |
| `9. 总结.md` |  | ✅ 已读 |
| `1.简介 Introduction.md` | 第一章 简介 | ✅ 已读 |
| `8.总结 Conclusion.md` | 第八章 总结 | ✅ 已读 |
| `1.简介 Introduction.md` | 使用 ChatGPT API 搭建系统 | ✅ 已读 |
| `11.总结 conclusion.md` | 第十一章、吴恩达《用 ChatGPT API 构建系统》总结篇 | ✅ 已读 |
| `1.简介 Introduction.md` | 第一章 简介 | ✅ 已读 |
| `8.总结 summary.md` | 第八章、总结 | ✅ 已读 |
| `#letstalkaboutstress 64040a0733074994976118bbe0acc7fb.md` | #letstalkaboutstress | ✅ 已读 |
| `Good reads e817491d84d549f886af972e0668192e.md` | Good reads | ✅ 已读 |
| `Intro two things you should know b5fd0c5393a9498b93396e79fe71e8bf.md` | Intro: two things you should know | ✅ 已读 |
| `What can Blendle do 618ab89df4a647bf96e7b432af82779f.md` | What can Blendle do? | ✅ 已读 |
| `What can I do 09c1b13703ef42d4a889e2059c5b25fe.md` | What can I do | ✅ 已读 |
| `What is stress b198b685ed6a474ab14f6fafff7004b6.md` | What is stress | ✅ 已读 |
| `When is there too much stress dc135b9a86a843cbafd115aa128c5c90.md` | When is there too much stress? | ✅ 已读 |
| `About this document and the author 76a144f94cbd4d779f0098fe25b7ec74.md` | About this document and the author | ✅ 已读 |
| `Blendle Social Code 33b085aa2d4d430185fe2bb9a63027e6.md` | Blendle Social Code | ✅ 已读 |
| `Addressing harassment 4605ba2f211445c19ef7f0ba79b4768c.md` | Addressing harassment | ✅ 已读 |
| `General disciplinary measures 99aa3536e14f4055b7563101d1ec38e1.md` | General disciplinary measures | ✅ 已读 |
| `Sexual harassment ad537dbaafd74442a86785d41b5df204.md` | Sexual harassment | ✅ 已读 |
| `Blendle library a8ce7db8587a4ae5bf786446454bf45e.md` | Blendle library | ✅ 已读 |
| `Blendle's Employee Handbook d331da39bd0341ed8d5ee2942fecf17a.md` | Blendle's Employee Handbook | ✅ 已读 |
| `Calling in sick better 9219eaa9dabc456bb1b49f2e9decbc1a.md` | Calling in sick/better | ✅ 已读 |
| `DNA & culture 237e15b3264d46adb866936cd13f6dd3.md` | DNA & culture | ✅ 已读 |
| `Diversity and inclusion 460f5e9759fd439bb7bccceae81c21ff.md` | Diversity and inclusion | ✅ 已读 |
| `Feedback cycle 76db1b6873c9447780fc41d81a69441b.md` | Feedback cycle | ✅ 已读 |
| `Firing d930cdc39090418ea504f297425c97d7.md` | Firing | ✅ 已读 |
| `General & practical 437c608f7c4e4cfeabf76af7b831a441.md` | General & practical | ✅ 已读 |
| `Tools and tips 3a39f08a1bf04e659a4d91e15bc5c8de.md` | Tools and tips | ✅ 已读 |
| `Getting people in (branding&sourcing) 3c64133079924ff6820b3b7631074a83.md` | Getting people in (branding&sourcing) | ✅ 已读 |
| `Goals 96276a9614204d1ea000613c432d5724.md` | Goals | ✅ 已读 |
| `Highly Skilled Migrants and relocation ddf512ef9032450f9d4b2ad8a2221bea.md` | Highly Skilled Migrants and relocation | ✅ 已读 |
| `Hiring 553b27f441d44be6bc98653afbe0dd61.md` | Hiring | ✅ 已读 |
| `Hiring process 21b759ccebb1488bb11de2cc783fe418.md` | Hiring process | ✅ 已读 |
| `Interviewing 9e084758ad2a4922a2cbc86a6d01b3d4.md` | Interviewing | ✅ 已读 |
| `Opening up a new job df2ca8fd3d4e4e1ab62a0c97618141a8.md` | Opening up a new job | ✅ 已读 |
| `History 73f3f1512c1949079eed545034c25739.md` | History | ✅ 已读 |
| `Holidays b309d1e278d2418f828a0f85b733c5d1.md` | Holidays | ✅ 已读 |
| `How to lead at Blendle 08d66c91017c4a3c85da0601bf9fe150.md` | How to lead at Blendle | ✅ 已读 |
| `Leading Feedback 304a48f9a954482bb434e75cc581f04b.md` | Leading Feedback | ✅ 已读 |
| `Office aa9cf6e6bdfa4277932056d700608387.md` | Office | ✅ 已读 |
| `Parenthood 909ce46f34174854a7b011778689ff56.md` | Parenthood | ✅ 已读 |
| `Party and study budget 93163720d55940beb0a1e70c7f121a96.md` | Party and study budget | ✅ 已读 |
| `Perks and benefits 2f1a58f0a86d4c4d88c178e131dde968.md` | Perks and benefits | ✅ 已读 |
| `Fitness subscription with discount 6d96d6b1bc3647b6a415c170e666bd57.md` | Fitness subscription with discount | ✅ 已读 |
| `Headspace Things 2f805b807f734860858677534b7c0c45.md` | Headspace/Things | ✅ 已读 |
| `Personal User Guide c4cfa4e0683144aabf09ff955a5177be.md` | Personal User Guide | ✅ 已读 |
| `Alexander's personal user guide e12c70a9ad9e4450924c012213e036c5.md` | Alexander's personal user guide | ✅ 已读 |
| `Rating systems 53c7d4de5be4490f8277a30f4019c805.md` | Rating systems | ✅ 已读 |
| `Salary talks 9878e565393348189d8816689013b4f1.md` | Salary talks | ✅ 已读 |
| `Sickness absence 2a1d61a941c940068ecbb1e4521a90b2.md` | Sickness absence | ✅ 已读 |
| `When is there too much stress a4f312be82cd46d8a8660be180f29fb8.md` | When is there too much stress? | ✅ 已读 |
| `Soft shizzle 7fa3bb0ec8114b34b18fd6143cd17171.md` | Soft shizzle | ✅ 已读 |
| `The Matrix™ (job profiles) 215d09c0ccc84239ab64f7a16d7c0f7c.md` | The Matrix™ (job profiles) | ✅ 已读 |
| `Time off holidays and national holidays dc2d206a3096412abe58e1db0ac79450.md` | Time off: holidays and national holidays | ✅ 已读 |
| `To Do Read in your first week 3b93655c75fc4b0db0f20d09be26ab1d.md` | To Do/Read in your first week | ✅ 已读 |
| `Travel costs and reimbursements 0fbe38e2e708470b8079e33ec39205a0.md` | Travel costs and reimbursements | ✅ 已读 |
| `Your 1st month eef9b2e7b3a54d11ae0aa7d64e77e30f.md` | Your 1st month | ✅ 已读 |
| `Your check-list 6928b6412e4a4026a25bb9003661dcab.md` | Your check-list | ✅ 已读 |
| `MachineLearning-Lecture01.pdf` | MachineLearning-Lecture01 | ⬜ 待读 |
| `MachineLearning-Lecture02.pdf` | MachineLearning-Lecture02 | ⬜ 待读 |
| `MachineLearning-Lecture03.pdf` | MachineLearning-Lecture03 | ⬜ 待读 |
| `MachineLearning-Lecture04.pdf` | MachineLearning-Lecture04 | ⬜ 待读 |
| `第一回：Matplotlib初相识.pdf` | 第一回：Matplotlib初相识 | ⬜ 待读 |
| `第三回：布局格式定方圆.pdf` | 第三回：布局格式定方圆 | ⬜ 待读 |
| `第二回：艺术画笔见乾坤.pdf` | 第二回：艺术画笔见乾坤 | ⬜ 待读 |
| `1. 简介 Introduction.md` |  | ✅ 已读 |
| `1. 简介 Introduction.md` | 基于Chroma的高级检索技术 | ✅ 已读 |
| `7. 其他技术 Other techniques.md` | 7. 其他技术 | ⬜ 待读 |
| `2024年北京市政府工作报告.pdf` | 2024年北京市政府工作报告 | ⬜ 待读 |
| `microsoft_annual_report_2022.pdf` | microsoft_annual_report_2022 | ⬜ 待读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ✅ 已读 |
| `7. 总结 Conclusion.md` | 第七章 总结 | ⬜ 待读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ✅ 已读 |
| `6.总结 conclusion.md` | 第六章 结课与展望 | ✅ 已读 |
| `eBook-How-to-Build-a-Career-in-AI.pdf` | eBook-How-to-Build-a-Career-in-AI | ⬜ 待读 |
| `人工智能.pdf` | 人工智能 | ⬜ 待读 |
| `1.简介 Introduction.md` | 评估和调试生成式 AI | ✅ 已读 |
| `7.总结 Conclusion.md` |  | ✅ 已读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ✅ 已读 |
| `8. 入门注意事项 Consideration on getting started now.md` | 第八章 入门注意事项 | ✅ 已读 |
| `9. 总结 Conclusion.md` | 第九章 总结 | ⬜ 待读 |
| `lamini安装使用教程.md` |  | ✅ 已读 |
| `lamini安装使用教程.pdf` | lamini安装使用教程 | ⬜ 待读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ✅ 已读 |
| `8. 总结 Conclusion.md` | 第八章 总结 | ⬜ 待读 |
| `1.简介 introduction.md` | 第一章、简介 | ✅ 已读 |
| `8.总结 summary.md` | 第八章、总结 | ✅ 已读 |

### docs

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1. 简介 Introduction.md` | 第一章 简介 | ✅ 已读 |
| `2. 提示原则 Guidelines.md` | 第二章 提示原则 | ✅ 已读 |
| `3. 迭代优化 Iterative.md` | 第三章 迭代优化 | ✅ 已读 |
| `4. 文本概括 Summarizing.md` | 第四章 文本概括 | ✅ 已读 |
| `5. 推断 Inferring.md` | 第五章 推断 | ✅ 已读 |
| `6. 文本转换 Transforming.md` | 第六章 文本转换 | ✅ 已读 |
| `7. 文本扩展 Expanding.md` | 第七章 文本扩展 | ✅ 已读 |
| `8. 聊天机器人 Chatbot.md` | 第八章 聊天机器人 | ✅ 已读 |
| `9. 总结 Summary.md` | 第九章 总结 | ✅ 已读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ✅ 已读 |
| `10. 评估（下）Evaluation-part2.md` | 第十章 评估（下）——当不存在一个简单的正确答案时 | ✅ 已读 |
| `11.总结 conclusion.md` | 第十一章 总结 | ✅ 已读 |
| `2. 语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.md` | 第二章 语言模型，提问范式与 Token | ✅ 已读 |
| `3. 评估输入-分类 Classification.md` | 第三章 评估输入——分类 | ✅ 已读 |
| `4. 检查输入-监督 Moderation.md` | 第四章 检查输入 - 审核 | ✅ 已读 |
| `5. 处理输入-思维链推理 Chain of Thought Reasoning.md` | 第五章 处理输入-思维链推理 | ✅ 已读 |
| `6. 处理输入-链式 Prompt Chaining Prompts.md` | 第六章 处理输入-链式 | ✅ 已读 |
| `7. 检查结果 Check Outputs.md` | 第七章 检查结果 | ✅ 已读 |
| `8. 搭建一个带评估的端到端问答系统 Evaluation.md` | 第八章 搭建一个带评估的端到端问答系统 | ✅ 已读 |
| `9. 评估（上） Evaluation-part1.md` | 第九章 评估（上）——存在一个简单的正确答案时 | ✅ 已读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ✅ 已读 |
| `2. 模型、提示和解析器 Models, Prompts and Output Parsers.md` | 第二章 模型，提示和输出解释器 | ✅ 已读 |
| `3. 储存 Memory.md` | 第三章 储存 | ✅ 已读 |
| `4. 模型链 Chains.md` | 第四章 模型链 | ✅ 已读 |
| `5. 基于文档的问答 Question and Answer.md` | 第五章 基于文档的问答 | ✅ 已读 |
| `6. 评估 Evaluation.md` | 第六章 评估 | ✅ 已读 |
| `7. 代理 Agent.md` | 第七章 代理 | ✅ 已读 |
| `8. 总结 Conclusion.md` | 第八章 总结 | ✅ 已读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ✅ 已读 |
| `2. 文档加载 Document Loading.md` | 第二章 文档加载 | ✅ 已读 |
| `3. 文档分割 Splitting.md` | 第三章 文档分割 | ✅ 已读 |
| `4. 向量数据库与词向量 Vectorstores and Embeddings.md` | 第四章 向量数据库与词向量(Vectorstores and Embedding | ✅ 已读 |
| `5. 检索 Retrieval.md` | 第五章 检索(Retrieval) | ✅ 已读 |
| `6. 问答 Question Answering.md` | 第六章 问答 | ✅ 已读 |
| `7. 聊天 Chat.md` | 第七章、聊天 Chat | ✅ 已读 |
| `8. 总结 Summary.md` | 第八章、总结 | ✅ 已读 |
| `_sidebar.md` |  | ✅ 已读 |
| `前言.md` |  | ✅ 已读 |
| `环境配置.md` | 环境配置 | ✅ 已读 |

## 大模型专题与面试题（0/197）


### 大模型原理&基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Attention Is All You Need.pdf` | Attention Is All You Need | ⬜ 待读 |
| `The Annotated Transformer.pdf` | The Annotated Transformer | ⬜ 待读 |
| `GPT4 GPTs are GPTs- An Early Look at the Labor Market Impact Potential of Large Language Models.pdf` | GPT4 GPTs are GPTs- An Early Look at the Labor Market Impact Potential of Large Language Models | ⬜ 待读 |
| `GPT4 Toolformer- Language Models Can Teach Themselves to Use Tools.pdf` | GPT4 Toolformer- Language Models Can Teach Themselves to Use Tools | ⬜ 待读 |
| `gpt1.pdf` | gpt1 | ⬜ 待读 |
| `gpt2.pdf` | gpt2 | ⬜ 待读 |
| `gpt3.pdf` | gpt3 | ⬜ 待读 |
| `The Llama 3 Herd of Models.pdf` | The Llama 3 Herd of Models | ⬜ 待读 |
| `A Comparative Study on ChatGPT and Fine-tuned BERT.pdf` | A Comparative Study on ChatGPT and Fine-tuned BERT | ⬜ 待读 |
| `A Survey on ChatGPT and Beyond.pdf` | A Survey on ChatGPT and Beyond | ⬜ 待读 |
| `A Survey on Evaluation of Large Language  Models .pdf` | A Survey on Evaluation of Large Language  Models  | ⬜ 待读 |
| `A Systematic Study and Comprehensive Evaluation of ChatGPT on  Benchmark Datasets.pdf` | A Systematic Study and Comprehensive Evaluation of ChatGPT on  Benchmark Datasets | ⬜ 待读 |
| `An Independent Evaluation of ChatGPT on  Mathematical Word Problems (MWP) .pdf` | An Independent Evaluation of ChatGPT on  Mathematical Word Problems (MWP)  | ⬜ 待读 |
| `BERT Rediscovers the Classical NLP Pipeline.pdf` | BERT Rediscovers the Classical NLP Pipeline | ⬜ 待读 |
| `ChatGPT- A Meta-Analysis after 2.5 Months.pdf` | ChatGPT- A Meta-Analysis after 2.5 Months | ⬜ 待读 |
| `ChatLog- Recording and Analyzing ChatGPT Across Time.pdf` | ChatLog- Recording and Analyzing ChatGPT Across Time | ⬜ 待读 |
| `GPT Understands, Too.pdf` | GPT Understands, Too | ⬜ 待读 |
| `GPT-3- Its Nature, Scope, Limits, and Consequences.pdf` | GPT-3- Its Nature, Scope, Limits, and Consequences | ⬜ 待读 |
| `How Contextual are Contextualized Word Representations.pdf` | How Contextual are Contextualized Word Representations | ⬜ 待读 |
| `Is ChatGPT A Good Translator.pdf` | Is ChatGPT A Good Translator | ⬜ 待读 |
| `Sparks of Artificial General Intelligence.pdf` | Sparks of Artificial General Intelligence | ⬜ 待读 |
| `Summary of ChatGPT GPT-4 Research .pdf` | Summary of ChatGPT GPT-4 Research  | ⬜ 待读 |
| `What Makes Good In-Context Examples for GPT-3.pdf` | What Makes Good In-Context Examples for GPT-3 | ⬜ 待读 |
| `gpt3_whats_it_good_for.pdf` | gpt3_whats_it_good_for | ⬜ 待读 |
| `Movie Gen- A Cast of Media Foundation Models.pdf` | Movie Gen- A Cast of Media Foundation Models | ⬜ 待读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `大模型学习路线.pdf` | 大模型学习路线 | ⬜ 待读 |

### 大模型高频面试资料

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `10-LLMs 训练经验帖.pdf` | 10-LLMs 训练经验帖 | ⬜ 待读 |
| `11-大模型（LLMs）langchain 面.pdf` | 11-大模型（LLMs）langchain 面 | ⬜ 待读 |
| `26-大模型（LLMs）参数高效微调(PEFT) 面.pdf` | 26-大模型（LLMs）参数高效微调(PEFT) 面 | ⬜ 待读 |
| `27-适配器微调（Adapter-tuning）篇.pdf` | 27-适配器微调（Adapter-tuning）篇 | ⬜ 待读 |
| `28-提示学习（Prompting）篇.pdf` | 28-提示学习（Prompting）篇 | ⬜ 待读 |
| `29-LoRA 系列篇.pdf` | 29-LoRA 系列篇 | ⬜ 待读 |
| `30-如何使用 PEFT库 中 LoRA？.pdf` | 30-如何使用 PEFT库 中 LoRA？ | ⬜ 待读 |
| `31-大模型（LLMs）推理面.pdf` | 31-大模型（LLMs）推理面 | ⬜ 待读 |
| `32-大模型（LLMs）增量预训练篇.pdf` | 32-大模型（LLMs）增量预训练篇 | ⬜ 待读 |
| `33-增量预训练（Pretrain）样本拼接篇.pdf` | 33-增量预训练（Pretrain）样本拼接篇 | ⬜ 待读 |
| `35-大模型（LLMs）评测面.pdf` | 35-大模型（LLMs）评测面 | ⬜ 待读 |
| `36-大模型（LLMs）强化学习面.pdf` | 36-大模型（LLMs）强化学习面 | ⬜ 待读 |
| `37-大模型（LLMs）强化学习——RLHF及其变种面.pdf` | 37-大模型（LLMs）强化学习——RLHF及其变种面 | ⬜ 待读 |
| `38-大模型（LLMs）强化学习—— PPO 面.pdf` | 38-大模型（LLMs）强化学习—— PPO 面 | ⬜ 待读 |
| `39-强化学习在自然语言处理下的应用篇.pdf` | 39-强化学习在自然语言处理下的应用篇 | ⬜ 待读 |
| `40-大模型（LLMs）训练集面.pdf` | 40-大模型（LLMs）训练集面 | ⬜ 待读 |
| `41-大模型（LLMs）LLM生成SFT数据方法面.pdf` | 41-大模型（LLMs）LLM生成SFT数据方法面 | ⬜ 待读 |
| `42-大模型（LLMs）显存问题面.pdf` | 42-大模型（LLMs）显存问题面 | ⬜ 待读 |
| `43-显存优化策略篇.pdf` | 43-显存优化策略篇 | ⬜ 待读 |
| `45-图解分布式训练（一） —— 流水线并行（Pipeline Parallelism）.pdf` | 45-图解分布式训练（一） —— 流水线并行（Pipeline Parallelism） | ⬜ 待读 |
| `48-图解分布式训练（四） —— torch.multiprocessing 详细解析.pdf` | 48-图解分布式训练（四） —— torch.multiprocessing 详细解析 | ⬜ 待读 |
| `53-大模型分布式训练故障恢复篇.pdf` | 53-大模型分布式训练故障恢复篇 | ⬜ 待读 |
| `54-pytorch 分布式计算 坑-bug 梳理篇.pdf` | 54-pytorch 分布式计算 坑-bug 梳理篇 | ⬜ 待读 |
| `56-LLMs 位置编码篇.pdf` | 56-LLMs 位置编码篇 | ⬜ 待读 |
| `57-LLMs Tokenizer 篇.pdf` | 57-LLMs Tokenizer 篇 | ⬜ 待读 |
| `61-大模型（LLMs）加速篇.pdf` | 61-大模型（LLMs）加速篇 | ⬜ 待读 |
| `62-LLMs 推理性能面.pdf` | 62-LLMs 推理性能面 | ⬜ 待读 |
| `63-LLM（大语言模型）部署加速方法——PagedAttention篇.pdf` | 63-LLM（大语言模型）部署加速方法——PagedAttention篇 | ⬜ 待读 |
| `64-大模型推理加速工具 —— vLLM.pdf` | 64-大模型推理加速工具 —— vLLM | ⬜ 待读 |
| `65-LLM（大语言模型）部署加速方法——Faster Transformer篇.pdf` | 65-LLM（大语言模型）部署加速方法——Faster Transformer篇 | ⬜ 待读 |
| `66-纯Python超轻量高性能LLM推理框架 —— LightLLM.pdf` | 66-纯Python超轻量高性能LLM推理框架 —— LightLLM | ⬜ 待读 |
| `67-LLM推理技术之StreamingLLM：如何拥有无限长生成能力.pdf` | 67-LLM推理技术之StreamingLLM：如何拥有无限长生成能力 | ⬜ 待读 |
| `68-SwiftInfer —— 大模型无限流式输入推理飙升46%，打破多轮对话长度限制.pdf` | 68-SwiftInfer —— 大模型无限流式输入推理飙升46%，打破多轮对话长度限制 | ⬜ 待读 |
| `69-大模型幻觉（LLM Hallucination）面.pdf` | 69-大模型幻觉（LLM Hallucination）面 | ⬜ 待读 |
| `70-大模型的幻觉问题篇.pdf` | 70-大模型的幻觉问题篇 | ⬜ 待读 |
| `71-如何缓解大模型幻觉？.pdf` | 71-如何缓解大模型幻觉？ | ⬜ 待读 |
| `72-LLMs 对比篇.pdf` | 72-LLMs 对比篇 | ⬜ 待读 |
| `73-百川智能baichuan7B、13B、53B、baichuan2 总结篇.pdf` | 73-百川智能baichuan7B、13B、53B、baichuan2 总结篇 | ⬜ 待读 |
| `74-LLaMA 常见面试题篇.pdf` | 74-LLaMA 常见面试题篇 | ⬜ 待读 |
| `75-GPT 经验篇.pdf` | 75-GPT 经验篇 | ⬜ 待读 |
| `76-思维链 Chain-of-Thought（COT）.pdf` | 76-思维链 Chain-of-Thought（COT） | ⬜ 待读 |
| `77-思维链 Chain-of-Thought（COT）变体篇.pdf` | 77-思维链 Chain-of-Thought（COT）变体篇 | ⬜ 待读 |
| `78-小样本提示学习篇.pdf` | 78-小样本提示学习篇 | ⬜ 待读 |
| `79-LLMs 测试集 中 数据泄露 问题篇.pdf` | 79-LLMs 测试集 中 数据泄露 问题篇 | ⬜ 待读 |
| `80-MOE（Mixture-of-Experts）篇.pdf` | 80-MOE（Mixture-of-Experts）篇 | ⬜ 待读 |
| `81-大模型蒸馏篇.pdf` | 81-大模型蒸馏篇 | ⬜ 待读 |
| `82-LLMs 浮点数篇.pdf` | 82-LLMs 浮点数篇 | ⬜ 待读 |
| `83-自定义 CUDA 函数的轻量级包装器 —— bitsandbytes篇.pdf` | 83-自定义 CUDA 函数的轻量级包装器 —— bitsandbytes篇 | ⬜ 待读 |
| `84-大模型（LLMs）软硬件配置面.pdf` | 84-大模型（LLMs）软硬件配置面 | ⬜ 待读 |
| `85-Token及模型参数准备篇.pdf` | 85-Token及模型参数准备篇 | ⬜ 待读 |
| `86-多模态常见面试篇.pdf` | 86-多模态常见面试篇 | ⬜ 待读 |
| `87-NLP Trick 篇.pdf` | 87-NLP Trick 篇 | ⬜ 待读 |
| `88-文本分类常见面试篇.pdf` | 88-文本分类常见面试篇 | ⬜ 待读 |
| `89-文本摘要常见面试篇.pdf` | 89-文本摘要常见面试篇 | ⬜ 待读 |
| `90-命名实体识别常见面试篇.pdf` | 90-命名实体识别常见面试篇 | ⬜ 待读 |
| `91-向量检索常见面试篇.pdf` | 91-向量检索常见面试篇 | ⬜ 待读 |
| `92-LLMs 其他 Trick.pdf` | 92-LLMs 其他 Trick | ⬜ 待读 |
| `1-大模型（LLMs）基础面.pdf` | 1-大模型（LLMs）基础面 | ⬜ 待读 |
| `2-Layer normalization 篇.pdf` | 2-Layer normalization 篇 | ⬜ 待读 |
| `3-LLMs 激活函数篇.pdf` | 3-LLMs 激活函数篇 | ⬜ 待读 |
| `4-Attention 升级面.pdf` | 4-Attention 升级面 | ⬜ 待读 |
| `6-LLMs 损失函数篇.pdf` | 6-LLMs 损失函数篇 | ⬜ 待读 |
| `7-相似度函数篇.pdf` | 7-相似度函数篇 | ⬜ 待读 |
| `5-transformers 操作篇.pdf` | 5-transformers 操作篇 | ⬜ 待读 |
| `9-大模型（LLMs）微调面.pdf` | 9-大模型（LLMs）微调面 | ⬜ 待读 |
| `12-多轮对话中让AI保持长期记忆的8种优化方式篇.pdf` | 12-多轮对话中让AI保持长期记忆的8种优化方式篇 | ⬜ 待读 |
| `13-基于langchain RAG问答应用实战.pdf` | 13-基于langchain RAG问答应用实战 | ⬜ 待读 |
| `14-基于LLM+向量库的文档对话 经验面.pdf` | 14-基于LLM+向量库的文档对话 经验面 | ⬜ 待读 |
| `15-大模型 RAG 经验面.pdf` | 15-大模型 RAG 经验面 | ⬜ 待读 |
| `16-LLM文档对话 —— pdf解析关键问题.pdf` | 16-LLM文档对话 —— pdf解析关键问题 | ⬜ 待读 |
| `17-大模型（LLMs）RAG 版面分析——表格识别方法篇.pdf` | 17-大模型（LLMs）RAG 版面分析——表格识别方法篇 | ⬜ 待读 |
| `18-大模型（LLMs）RAG 版面分析——文本分块面.pdf` | 18-大模型（LLMs）RAG 版面分析——文本分块面 | ⬜ 待读 |
| `19-大模型外挂知识库优化——如何利用大模型辅助召回？.pdf` | 19-大模型外挂知识库优化——如何利用大模型辅助召回？ | ⬜ 待读 |
| `20-大模型外挂知识库优化——负样本样本挖掘篇.pdf` | 20-大模型外挂知识库优化——负样本样本挖掘篇 | ⬜ 待读 |
| `21-RAG（Retrieval-Augmented Generation）评测面.pdf` | 21-RAG（Retrieval-Augmented Generation）评测面 | ⬜ 待读 |
| `22-检索增强生成(RAG) 优化策略篇.pdf` | 22-检索增强生成(RAG) 优化策略篇 | ⬜ 待读 |
| `23-大模型（LLMs）RAG —— 关键痛点及对应解决方案.pdf` | 23-大模型（LLMs）RAG —— 关键痛点及对应解决方案 | ⬜ 待读 |
| `24-大模型（LLMs）RAG 优化策略 —— RAG-Fusion篇.pdf` | 24-大模型（LLMs）RAG 优化策略 —— RAG-Fusion篇 | ⬜ 待读 |
| `25-Graph RAG 面 — 一种 基于知识图谱的大模型检索增强实现策略.pdf` | 25-Graph RAG 面 — 一种 基于知识图谱的大模型检索增强实现策略 | ⬜ 待读 |
| `2021Q2最新大厂AI面试121题.pdf` | 2021Q2最新大厂AI面试121题 | ⬜ 待读 |
| `2021Q3最新大厂AI面试题：107题.pdf` | 2021Q3最新大厂AI面试题：107题 | ⬜ 待读 |
| `2021Q4大厂面试题及解析92题.pdf` | 2021Q4大厂面试题及解析92题 | ⬜ 待读 |
| `2021最新大厂AI面试题：Q3版107题（含答案及解析） (1).pdf` | 2021最新大厂AI面试题：Q3版107题（含答案及解析） (1) | ⬜ 待读 |
| `2024-最新大厂AI面试题q2版121题：含答案及解析21.7.23.pdf` | 2024-最新大厂AI面试题q2版121题：含答案及解析21.7.23 | ⬜ 待读 |
| `34-基于lora的llama2二次预训练.pdf` | 34-基于lora的llama2二次预训练 | ⬜ 待读 |
| `44-大模型（LLMs）分布式训练面.pdf` | 44-大模型（LLMs）分布式训练面 | ⬜ 待读 |
| `46-图解分布式训练（二） —— nn.DataParallel篇.pdf` | 46-图解分布式训练（二） —— nn.DataParallel篇 | ⬜ 待读 |
| `47-图解分布式训练（三） —— nn.parallel.DistributedDataParallel.pdf` | 47-图解分布式训练（三） —— nn.parallel.DistributedDataParallel | ⬜ 待读 |
| `49-图解分布式训练（五） —— AMP混合精度训练 详细解析.pdf` | 49-图解分布式训练（五） —— AMP混合精度训练 详细解析 | ⬜ 待读 |
| `50-图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析.pdf` | 50-图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析 | ⬜ 待读 |
| `51-图解分布式训练（七）—— accelerate 分布式训练 详细解析.pdf` | 51-图解分布式训练（七）—— accelerate 分布式训练 详细解析 | ⬜ 待读 |
| `52-图解分布式训练（八）—— ZeRO 学习.pdf` | 52-图解分布式训练（八）—— ZeRO 学习 | ⬜ 待读 |
| `55-大模型（LLMs）agent 面.pdf` | 55-大模型（LLMs）agent 面 | ⬜ 待读 |
| `58-怎么让英文大语言模型支持中文？（一） —— 构建中文tokenization.pdf` | 58-怎么让英文大语言模型支持中文？（一） —— 构建中文tokenization | ⬜ 待读 |
| `59-怎么让英文大语言模型支持中文？（二） —— 继续预训练篇.pdf` | 59-怎么让英文大语言模型支持中文？（二） —— 继续预训练篇 | ⬜ 待读 |
| `60-怎么让英文大语言模型支持中文？（三） —— 对预训练模型进行指令微调.pdf` | 60-怎么让英文大语言模型支持中文？（三） —— 对预训练模型进行指令微调 | ⬜ 待读 |
| `8-大模型（LLMs）进阶面.pdf` | 8-大模型（LLMs）进阶面 | ⬜ 待读 |
| `AI大模型面试题(102).pdf` | AI大模型面试题(102) | ⬜ 待读 |
| `LLMs大模型面试问题和答案97页.pdf` | LLMs大模型面试问题和答案97页 | ⬜ 待读 |
| `人工智能面试图--问题+答案.pdf` | 人工智能面试图--问题+答案 | ⬜ 待读 |
| `名企 AI面试100题.pdf` | 名企 AI面试100题 | ⬜ 待读 |
| `大模型 LLM 最全八股和答案.pdf` | 大模型 LLM 最全八股和答案 | ⬜ 待读 |
| `大模型岗位面试全纪录.pdf` | 大模型岗位面试全纪录 | ⬜ 待读 |
| `大模型常考面试题总结（含答案）.pdf` | 大模型常考面试题总结（含答案） | ⬜ 待读 |
| `大模型常见面试题3.pdf` | 大模型常见面试题3 | ⬜ 待读 |
| `大模型常见面试题及解答1.pdf` | 大模型常见面试题及解答1 | ⬜ 待读 |
| `大模型常见面试题及解答2.pdf` | 大模型常见面试题及解答2 | ⬜ 待读 |
| `大模型校招面试题.pdf` | 大模型校招面试题 | ⬜ 待读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `学习指南（务必看一下）.pdf` | 学习指南（务必看一下） | ⬜ 待读 |

### 推荐论文

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `01-On Layer Normalization in the Transformer Architecture.pdf` | 01-On Layer Normalization in the Transformer Architecture | ⬜ 待读 |
| `02-NEURAL MACHINE TRANSLATION.pdf` | 02-NEURAL MACHINE TRANSLATION | ⬜ 待读 |
| `03-Linear Transformers Are Secretly Fast Weight Programmers.pdf` | 03-Linear Transformers Are Secretly Fast Weight Programmers | ⬜ 待读 |
| `04-Attention Is All You Need.pdf` | 04-Attention Is All You Need | ⬜ 待读 |
| `05-Transformer with Dual Residual.pdf` | 05-Transformer with Dual Residual | ⬜ 待读 |
| `06-Universal Language Model Fine-tuning for Text Classification.pdf` | 06-Universal Language Model Fine-tuning for Text Classification | ⬜ 待读 |
| `07-Pre-training of Deep Bidirectional Transformers for.pdf` | 07-Pre-training of Deep Bidirectional Transformers for | ⬜ 待读 |
| `08-Improving Language Understanding.pdf` | 08-Improving Language Understanding | ⬜ 待读 |
| `09-A Survey on Efficient Training of Transformers.pdf` | 09-A Survey on Efficient Training of Transformers | ⬜ 待读 |
| `10-Fast and Memory-Efficient Exact Attention.pdf` | 10-Fast and Memory-Efficient Exact Attention | ⬜ 待读 |
| `11-Asynchronous Methods for Deep Reinforcement Learning.pdf` | 11-Asynchronous Methods for Deep Reinforcement Learning | ⬜ 待读 |
| `12-Harnessing the Power of LLMs in Practice A Survey on ChatGPT and Beyond.pdf` | 12-Harnessing the Power of LLMs in Practice A Survey on ChatGPT and Beyond | ⬜ 待读 |
| `13-Efficient Transformers A Survey.pdf` | 13-Efficient Transformers A Survey | ⬜ 待读 |
| `14-CRAMMING TRAINING A LANGUAGE MODEL ON A.pdf` | 14-CRAMMING TRAINING A LANGUAGE MODEL ON A | ⬜ 待读 |
| `15-LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS.pdf` | 15-LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS | ⬜ 待读 |
| `16-Scaling Down to Scale Up A Guide to Parameter-Efficient Fine-Tuning.pdf` | 16-Scaling Down to Scale Up A Guide to Parameter-Efficient Fine-Tuning | ⬜ 待读 |
| `17-A Suite for Analyzing Large Language Models.pdf` | 17-A Suite for Analyzing Large Language Models | ⬜ 待读 |
| `18-Training Compute-Optimal Large Language Models.pdf` | 18-Training Compute-Optimal Large Language Models | ⬜ 待读 |
| `19-Scaling Language Models  Methods, Analysis.pdf` | 19-Scaling Language Models  Methods, Analysis | ⬜ 待读 |
| `20-Harmlessness from AI Feedback.pdf` | 20-Harmlessness from AI Feedback | ⬜ 待读 |
| `20-Training language models to follow instructions.pdf` | 20-Training language models to follow instructions | ⬜ 待读 |
| `21-Aligning Language Models.pdf` | 21-Aligning Language Models | ⬜ 待读 |
| `22-Fine-Tuning Language Models from Human Preferences.pdf` | 22-Fine-Tuning Language Models from Human Preferences | ⬜ 待读 |
| `23-Learning to summarize from human feedback.pdf` | 23-Learning to summarize from human feedback | ⬜ 待读 |
| `24-Denoising Sequence-to-Sequence Pre-training for Natural.pdf` | 24-Denoising Sequence-to-Sequence Pre-training for Natural | ⬜ 待读 |
| `25-Training language models to follow instructions.pdf` | 25-Training language models to follow instructions | ⬜ 待读 |
| `26-YOUR VIT BUT FASTER.pdf` | 26-YOUR VIT BUT FASTER | ⬜ 待读 |
| `27-A Fast Post-Training Pruning Framework for.pdf` | 27-A Fast Post-Training Pruning Framework for | ⬜ 待读 |
| `28-Swin Transformer Hierarchical Vision Transformer using Shifted Windows.pdf` | 28-Swin Transformer Hierarchical Vision Transformer using Shifted Windows | ⬜ 待读 |
| `29-TRANSFORMERS FOR IMAGE RECOGNITION AT SCALE.pdf` | 29-TRANSFORMERS FOR IMAGE RECOGNITION AT SCALE | ⬜ 待读 |
| `大模型如何处理事实？西湖大学等最新《大型语言模型中的事实性研究》综述，详述_LLM的知识、检索与领域特异性.pdf` | 大模型如何处理事实？西湖大学等最新《大型语言模型中的事实性研究》综述，详述_LLM的知识、检索与领域特异性 | ⬜ 待读 |
| `中文介绍.pdf` | 中文介绍 | ⬜ 待读 |
| `文章.pdf` | 文章 | ⬜ 待读 |
| `小型语言模型综述.pdf` | 小型语言模型综述 | ⬜ 待读 |
| `论文.pdf` | 论文 | ⬜ 待读 |

### 推荐读物

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `2022中国大模型发展白皮书.pdf` | 2022中国大模型发展白皮书 | ⬜ 待读 |
| `2023中国大模型市场商业化进展研究报告.pdf` | 2023中国大模型市场商业化进展研究报告 | ⬜ 待读 |
| `2023年  【100页】从CHAT-GPT到生成式AI(Generative AI)：人工智能新范式，重新定义生产力.pdf` | 2023年  【100页】从CHAT-GPT到生成式AI(Generative AI)：人工智能新范式，重新定义生产力 | ⬜ 待读 |
| `2023年中国AIGC产业全景报告.pdf` | 2023年中国AIGC产业全景报告 | ⬜ 待读 |
| `2023年中国AIGC产业算力发展报告.pdf` | 2023年中国AIGC产业算力发展报告 | ⬜ 待读 |
| `66个ChatGPT副业赚钱技巧.pdf` | 66个ChatGPT副业赚钱技巧 | ⬜ 待读 |
| `6G内生AI架构及AI大模型.pdf` | 6G内生AI架构及AI大模型 | ⬜ 待读 |
| `AIGC人才趋势洞察报告-猎聘.pdf` | AIGC人才趋势洞察报告-猎聘 | ⬜ 待读 |
| `ChatGPT 调研报告 (哈尔滨工业大学自然语言处理研究所) (Z-Library).pdf` | ChatGPT 调研报告 (哈尔滨工业大学自然语言处理研究所) (Z-Library) | ⬜ 待读 |
| `GPT-5_你需要知道的一切.pdf` | GPT-5_你需要知道的一切 | ⬜ 待读 |
| `PyTorch模型训练调优&GPU并行加速宝典.pdf` | PyTorch模型训练调优&GPU并行加速宝典 | ⬜ 待读 |
| `《2024年中国AI大模型产业发展报告》.pdf` | 《2024年中国AI大模型产业发展报告》 | ⬜ 待读 |
| `《大模型基础》.pdf` | 《大模型基础》 | ⬜ 待读 |
| `《大语言模型》.pdf` | 《大语言模型》 | ⬜ 待读 |
| `《知识图谱与大模型融合实践研究报告》.pdf` | 《知识图谱与大模型融合实践研究报告》 | ⬜ 待读 |
| `【Air Street Capital】2023年AI现状报告.pdf` | 【Air Street Capital】2023年AI现状报告 | ⬜ 待读 |
| `亚信科技清华大学2023年AIGCGPT-4赋能通信行业应用白皮书132页.pdf` | 亚信科技清华大学2023年AIGCGPT-4赋能通信行业应用白皮书132页 | ⬜ 待读 |
| `多态大模型平台的应用研发与思考.pdf` | 多态大模型平台的应用研发与思考 | ⬜ 待读 |
| `大模型综述 97页 英文版.pdf` | 大模型综述 97页 英文版 | ⬜ 待读 |
| `大语言模型 电子书.pdf` | 大语言模型 电子书 | ⬜ 待读 |
| `大语言模型在推荐系统的实践应用.pdf` | 大语言模型在推荐系统的实践应用 | ⬜ 待读 |
| `如何选择大模型 英文综述.pdf` | 如何选择大模型 英文综述 | ⬜ 待读 |
| `推荐系统&大模型.pdf` | 推荐系统&大模型 | ⬜ 待读 |
| `清华AIGC和ChatGPT报告-192页.pdf` | 清华AIGC和ChatGPT报告-192页 | ⬜ 待读 |
| `自然语言处理白皮书&发展现状.pdf` | 自然语言处理白皮书&发展现状 | ⬜ 待读 |
| `！推荐 《ChatGPT：读懂人工智能新纪元》.pdf` | ！推荐 《ChatGPT：读懂人工智能新纪元》 | ⬜ 待读 |
| `！推荐 大规模语言模型-从理论到实践.pdf` | ！推荐 大规模语言模型-从理论到实践 | ⬜ 待读 |

## LLM 面试题库（18/293）


### L1-基础概念

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `01-LLM基础与全景.md` | 01 · LLM 基础与全景 | ✅ 已读 |
| `01-LLM基础与全景.pdf` | 01-LLM基础与全景 | ⬜ 待读 |
| `02-Tokenizer与Embedding.md` | 02 · Tokenizer 与 Embedding | ✅ 已读 |
| `02-Tokenizer与Embedding.pdf` | 02-Tokenizer与Embedding | ⬜ 待读 |
| `03-损失函数与相似度.md` | 03 · 损失函数与相似度 | ✅ 已读 |
| `03-损失函数与相似度.pdf` | 03-损失函数与相似度 | ⬜ 待读 |

### L2-Transformer核心

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `04-Attention机制.md` | 04 · Attention 机制 | ✅ 已读 |
| `04-Attention机制.pdf` | 04-Attention机制 | ⬜ 待读 |
| `05-位置编码.md` | 05 · 位置编码 | ✅ 已读 |
| `05-位置编码.pdf` | 05-位置编码 | ⬜ 待读 |
| `06-归一化与激活函数.md` | 06 · 归一化与激活函数 | ✅ 已读 |
| `06-归一化与激活函数.pdf` | 06-归一化与激活函数 | ⬜ 待读 |

### L3-训练与微调

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `07-预训练与数据工程.md` | 07 · 预训练与数据工程 | ✅ 已读 |
| `07-预训练与数据工程.pdf` | 07-预训练与数据工程 | ⬜ 待读 |
| `08-SFT与微调.md` | 08 · SFT 与微调 | ✅ 已读 |
| `08-SFT与微调.pdf` | 08-SFT与微调 | ⬜ 待读 |
| `09-PEFT与LoRA.md` | 09 · PEFT 与 LoRA | ✅ 已读 |
| `09-PEFT与LoRA.pdf` | 09-PEFT与LoRA | ⬜ 待读 |
| `10-显存与分布式训练.md` | 10 · 显存与分布式训练 | ✅ 已读 |
| `10-显存与分布式训练.pdf` | 10-显存与分布式训练 | ⬜ 待读 |

### L4-对齐与强化学习

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `11-RLHF与对齐.md` | 11 · RLHF 与对齐 | ✅ 已读 |
| `11-RLHF与对齐.pdf` | 11-RLHF与对齐 | ⬜ 待读 |

### L5-推理与部署

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `12-解码与推理优化.md` | 12 · 解码与推理优化 | ✅ 已读 |
| `12-解码与推理优化.pdf` | 12-解码与推理优化 | ⬜ 待读 |
| `13-推理框架与部署.md` | 13 · 推理框架与部署 | ✅ 已读 |
| `13-推理框架与部署.pdf` | 13-推理框架与部署 | ⬜ 待读 |
| `14-评测与幻觉.md` | 14 · 评测与幻觉 | ✅ 已读 |
| `14-评测与幻觉.pdf` | 14-评测与幻觉 | ⬜ 待读 |

### L6-应用与前沿

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `15-Prompt工程与CoT.md` | 15 · Prompt 工程与 CoT | ✅ 已读 |
| `15-Prompt工程与CoT.pdf` | 15-Prompt工程与CoT | ⬜ 待读 |
| `16-RAG.md` | 16 · RAG 检索增强生成 | ✅ 已读 |
| `16-RAG.pdf` | 16-RAG | ⬜ 待读 |
| `17-LangChain与应用开发.md` | 17 · LangChain 与应用开发 | ✅ 已读 |
| `17-LangChain与应用开发.pdf` | 17-LangChain与应用开发 | ⬜ 待读 |
| `18-Agent与多模态.md` | 18 · Agent 与多模态 | ✅ 已读 |
| `18-Agent与多模态.pdf` | 18-Agent与多模态 | ⬜ 待读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `外部题库-DeepLearning-Interview-Awesome-2024.md` | 外部题库 · DeepLearning-Interview-Awesome-20 | ⬜ 待读 |
| `推荐读物与论文.md` | 推荐读物与论文（延伸阅读资料） | ⬜ 待读 |

### 推荐资料

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `01-On Layer Normalization in the Transformer Architecture.pdf` | 01-On Layer Normalization in the Transformer Architecture | ⬜ 待读 |
| `02-Neural Machine Translation by Jointly Learning to Align and Translate.pdf` | 02-Neural Machine Translation by Jointly Learning to Align and Translate | ⬜ 待读 |
| `03-Linear Transformers Are Secretly Fast Weight Programmers.pdf` | 03-Linear Transformers Are Secretly Fast Weight Programmers | ⬜ 待读 |
| `04-Attention Is All You Need.pdf` | 04-Attention Is All You Need | ⬜ 待读 |
| `05-ResiDual Transformer with Dual Residual Connections.pdf` | 05-ResiDual Transformer with Dual Residual Connections | ⬜ 待读 |
| `06-Universal Language Model Fine-tuning for Text Classification.pdf` | 06-Universal Language Model Fine-tuning for Text Classification | ⬜ 待读 |
| `07-BERT Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf` | 07-BERT Pre-training of Deep Bidirectional Transformers for Language Understanding | ⬜ 待读 |
| `08-GPT-1 Improving Language Understanding with Generative Pre-Training.pdf` | 08-GPT-1 Improving Language Understanding with Generative Pre-Training | ⬜ 待读 |
| `09-A Survey on Efficient Training of Transformers.pdf` | 09-A Survey on Efficient Training of Transformers | ⬜ 待读 |
| `10-FlashAttention Fast and Memory-Efficient Exact Attention with IO-Awareness.pdf` | 10-FlashAttention Fast and Memory-Efficient Exact Attention with IO-Awareness | ⬜ 待读 |
| `11-Asynchronous Methods for Deep Reinforcement Learning.pdf` | 11-Asynchronous Methods for Deep Reinforcement Learning | ⬜ 待读 |
| `12-Harnessing the Power of LLMs in Practice A Survey on ChatGPT and Beyond.pdf` | 12-Harnessing the Power of LLMs in Practice A Survey on ChatGPT and Beyond | ⬜ 待读 |
| `13-Efficient Transformers A Survey.pdf` | 13-Efficient Transformers A Survey | ⬜ 待读 |
| `14-Cramming Training a Language Model on a Single GPU in One Day.pdf` | 14-Cramming Training a Language Model on a Single GPU in One Day | ⬜ 待读 |
| `15-LoRA Low-Rank Adaptation of Large Language Models.pdf` | 15-LoRA Low-Rank Adaptation of Large Language Models | ⬜ 待读 |
| `16-Scaling Down to Scale Up A Guide to Parameter-Efficient Fine-Tuning.pdf` | 16-Scaling Down to Scale Up A Guide to Parameter-Efficient Fine-Tuning | ⬜ 待读 |
| `17-Pythia A Suite for Analyzing Large Language Models Across Training and Scaling.pdf` | 17-Pythia A Suite for Analyzing Large Language Models Across Training and Scaling | ⬜ 待读 |
| `18-Training Compute-Optimal Large Language Models.pdf` | 18-Training Compute-Optimal Large Language Models | ⬜ 待读 |
| `19-Gopher Scaling Language Models Methods Analysis and Insights from Training Gopher.pdf` | 19-Gopher Scaling Language Models Methods Analysis and Insights from Training Gopher | ⬜ 待读 |
| `20-Harmlessness from AI Feedback.pdf` | 20-Harmlessness from AI Feedback | ⬜ 待读 |
| `20-Training language models to follow instructions.pdf` | 20-Training language models to follow instructions | ⬜ 待读 |
| `21-Self-Instruct Aligning Language Models with Self-Generated Instructions.pdf` | 21-Self-Instruct Aligning Language Models with Self-Generated Instructions | ⬜ 待读 |
| `22-Fine-Tuning Language Models from Human Preferences.pdf` | 22-Fine-Tuning Language Models from Human Preferences | ⬜ 待读 |
| `23-Learning to summarize from human feedback.pdf` | 23-Learning to summarize from human feedback | ⬜ 待读 |
| `24-BART Denoising Sequence-to-Sequence Pre-training for Natural Language Generation.pdf` | 24-BART Denoising Sequence-to-Sequence Pre-training for Natural Language Generation | ⬜ 待读 |
| `25-Training language models to follow instructions.pdf` | 25-Training language models to follow instructions | ⬜ 待读 |
| `26-Token Merging Your ViT But Faster.pdf` | 26-Token Merging Your ViT But Faster | ⬜ 待读 |
| `27-A Fast Post-Training Pruning Framework for Transformers.pdf` | 27-A Fast Post-Training Pruning Framework for Transformers | ⬜ 待读 |
| `28-Swin Transformer Hierarchical Vision Transformer using Shifted Windows.pdf` | 28-Swin Transformer Hierarchical Vision Transformer using Shifted Windows | ⬜ 待读 |
| `29-ViT An Image is Worth 16x16 Words.pdf` | 29-ViT An Image is Worth 16x16 Words | ⬜ 待读 |
| `01-LLM事实性研究综述-西湖大学等.pdf` | 01-LLM事实性研究综述-西湖大学等 | ⬜ 待读 |
| `01-多模态持续预训练实用指南-中文介绍.pdf` | 01-多模态持续预训练实用指南-中文介绍 | ⬜ 待读 |
| `02-多模态持续预训练实用指南-英文原文.pdf` | 02-多模态持续预训练实用指南-英文原文 | ⬜ 待读 |
| `01-小型语言模型综述.pdf` | 01-小型语言模型综述 | ⬜ 待读 |
| `02-小型语言模型综述-论文.pdf` | 02-小型语言模型综述-论文 | ⬜ 待读 |
| `01-自动驾驶轨迹规划基础模型综述.pdf` | 01-自动驾驶轨迹规划基础模型综述 | ⬜ 待读 |
| `01-大规模语言模型-从理论到实践.pdf` | 01-大规模语言模型-从理论到实践 | ⬜ 待读 |
| `02-大模型基础.pdf` | 02-大模型基础 | ⬜ 待读 |
| `03-大语言模型.pdf` | 03-大语言模型 | ⬜ 待读 |
| `04-大语言模型-电子书.pdf` | 04-大语言模型-电子书 | ⬜ 待读 |
| `05-ChatGPT读懂人工智能新纪元.pdf` | 05-ChatGPT读懂人工智能新纪元 | ⬜ 待读 |
| `01-大模型综述-97页英文版.pdf` | 01-大模型综述-97页英文版 | ⬜ 待读 |
| `02-如何选择大模型-英文综述.pdf` | 02-如何选择大模型-英文综述 | ⬜ 待读 |
| `03-ChatGPT调研报告-哈工大.pdf` | 03-ChatGPT调研报告-哈工大 | ⬜ 待读 |
| `04-清华AIGC与ChatGPT报告-192页.pdf` | 04-清华AIGC与ChatGPT报告-192页 | ⬜ 待读 |
| `05-自然语言处理白皮书与发展现状.pdf` | 05-自然语言处理白皮书与发展现状 | ⬜ 待读 |
| `03-2024中国AI大模型产业发展报告.pdf` | 03-2024中国AI大模型产业发展报告 | ⬜ 待读 |
| `06-2023年AI现状报告-AirStreet.pdf` | 06-2023年AI现状报告-AirStreet | ⬜ 待读 |
| `2022中国大模型发展白皮书.pdf` | 2022中国大模型发展白皮书 | ⬜ 待读 |
| `2023中国大模型市场商业化进展研究报告.pdf` | 2023中国大模型市场商业化进展研究报告 | ⬜ 待读 |
| `2023年中国AIGC产业全景报告.pdf` | 2023年中国AIGC产业全景报告 | ⬜ 待读 |
| `2023年中国AIGC产业算力发展报告.pdf` | 2023年中国AIGC产业算力发展报告 | ⬜ 待读 |
| `AIGC人才趋势洞察报告-猎聘.pdf` | AIGC人才趋势洞察报告-猎聘 | ⬜ 待读 |
| `01-从ChatGPT到生成式AI-人工智能新范式.pdf` | 01-从ChatGPT到生成式AI-人工智能新范式 | ⬜ 待读 |
| `02-GPT-5你需要知道的一切.pdf` | 02-GPT-5你需要知道的一切 | ⬜ 待读 |
| `01-PyTorch模型训练调优与GPU并行加速宝典.pdf` | 01-PyTorch模型训练调优与GPU并行加速宝典 | ⬜ 待读 |
| `02-知识图谱与大模型融合实践研究报告.pdf` | 02-知识图谱与大模型融合实践研究报告 | ⬜ 待读 |
| `03-2023亚信清华GPT-4赋能通信行业应用白皮书.pdf` | 03-2023亚信清华GPT-4赋能通信行业应用白皮书 | ⬜ 待读 |
| `06-推荐系统与大模型.pdf` | 06-推荐系统与大模型 | ⬜ 待读 |
| `多态大模型平台的应用研发与思考.pdf` | 多态大模型平台的应用研发与思考 | ⬜ 待读 |
| `大语言模型在推荐系统的实践应用.pdf` | 大语言模型在推荐系统的实践应用 | ⬜ 待读 |
| `66个ChatGPT副业赚钱技巧.pdf` | 66个ChatGPT副业赚钱技巧 | ⬜ 待读 |
| `6G内生AI架构及AI大模型.pdf` | 6G内生AI架构及AI大模型 | ⬜ 待读 |
| `Attention Is All You Need.pdf` | Attention Is All You Need | ⬜ 待读 |
| `The Annotated Transformer.pdf` | The Annotated Transformer | ⬜ 待读 |
| `GPT4 GPTs are GPTs- An Early Look at the Labor Market Impact Potential of Large Language Models.pdf` | GPT4 GPTs are GPTs- An Early Look at the Labor Market Impact Potential of Large Language Models | ⬜ 待读 |
| `GPT4 Toolformer- Language Models Can Teach Themselves to Use Tools.pdf` | GPT4 Toolformer- Language Models Can Teach Themselves to Use Tools | ⬜ 待读 |
| `gpt1.pdf` | gpt1 | ⬜ 待读 |
| `gpt2.pdf` | gpt2 | ⬜ 待读 |
| `gpt3.pdf` | gpt3 | ⬜ 待读 |
| `The Llama 3 Herd of Models.pdf` | The Llama 3 Herd of Models | ⬜ 待读 |
| `A Comparative Study on ChatGPT and Fine-tuned BERT.pdf` | A Comparative Study on ChatGPT and Fine-tuned BERT | ⬜ 待读 |
| `A Survey on ChatGPT and Beyond.pdf` | A Survey on ChatGPT and Beyond | ⬜ 待读 |
| `A Survey on Evaluation of Large Language Models .pdf` | A Survey on Evaluation of Large Language Models  | ⬜ 待读 |
| `A Systematic Study and Comprehensive Evaluation of ChatGPT on Benchmark Datasets.pdf` | A Systematic Study and Comprehensive Evaluation of ChatGPT on Benchmark Datasets | ⬜ 待读 |
| `An Independent Evaluation of ChatGPT on Mathematical Word Problems (MWP) .pdf` | An Independent Evaluation of ChatGPT on Mathematical Word Problems (MWP)  | ⬜ 待读 |
| `BERT Rediscovers the Classical NLP Pipeline.pdf` | BERT Rediscovers the Classical NLP Pipeline | ⬜ 待读 |
| `ChatGPT- A Meta-Analysis after 2.5 Months.pdf` | ChatGPT- A Meta-Analysis after 2.5 Months | ⬜ 待读 |
| `ChatLog- Recording and Analyzing ChatGPT Across Time.pdf` | ChatLog- Recording and Analyzing ChatGPT Across Time | ⬜ 待读 |
| `GPT Understands, Too.pdf` | GPT Understands, Too | ⬜ 待读 |
| `GPT-3- Its Nature, Scope, Limits, and Consequences.pdf` | GPT-3- Its Nature, Scope, Limits, and Consequences | ⬜ 待读 |
| `How Contextual are Contextualized Word Representations.pdf` | How Contextual are Contextualized Word Representations | ⬜ 待读 |
| `Is ChatGPT A Good Translator.pdf` | Is ChatGPT A Good Translator | ⬜ 待读 |
| `Sparks of Artificial General Intelligence.pdf` | Sparks of Artificial General Intelligence | ⬜ 待读 |
| `Summary of ChatGPT GPT-4 Research .pdf` | Summary of ChatGPT GPT-4 Research  | ⬜ 待读 |
| `What Makes Good In-Context Examples for GPT-3.pdf` | What Makes Good In-Context Examples for GPT-3 | ⬜ 待读 |
| `gpt3_whats_it_good_for.pdf` | gpt3_whats_it_good_for | ⬜ 待读 |
| `Movie Gen- A Cast of Media Foundation Models.pdf` | Movie Gen- A Cast of Media Foundation Models | ⬜ 待读 |

### 未收录题库-散装合集

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `2021Q2最新大厂AI面试121题.pdf` | 2021Q2最新大厂AI面试121题 | ⬜ 待读 |
| `2021Q3最新大厂AI面试题：107题.pdf` | 2021Q3最新大厂AI面试题：107题 | ⬜ 待读 |
| `2021Q4大厂面试题及解析92题.pdf` | 2021Q4大厂面试题及解析92题 | ⬜ 待读 |
| `2021最新大厂AI面试题：Q3版107题（含答案及解析） (1).pdf` | 2021最新大厂AI面试题：Q3版107题（含答案及解析） (1) | ⬜ 待读 |
| `2024-最新大厂AI面试题q2版121题：含答案及解析21.7.23.pdf` | 2024-最新大厂AI面试题q2版121题：含答案及解析21.7.23 | ⬜ 待读 |
| `AI大模型面试题(102).pdf` | AI大模型面试题(102) | ⬜ 待读 |
| `LLMs大模型面试问题和答案97页.pdf` | LLMs大模型面试问题和答案97页 | ⬜ 待读 |
| `人工智能面试图--问题+答案.pdf` | 人工智能面试图--问题+答案 | ⬜ 待读 |
| `名企 AI面试100题.pdf` | 名企 AI面试100题 | ⬜ 待读 |
| `大模型 LLM 最全八股和答案.pdf` | 大模型 LLM 最全八股和答案 | ⬜ 待读 |
| `大模型岗位面试全纪录.pdf` | 大模型岗位面试全纪录 | ⬜ 待读 |
| `大模型常考面试题总结（含答案）.pdf` | 大模型常考面试题总结（含答案） | ⬜ 待读 |
| `大模型常见面试题3.pdf` | 大模型常见面试题3 | ⬜ 待读 |
| `大模型常见面试题及解答1.pdf` | 大模型常见面试题及解答1 | ⬜ 待读 |
| `大模型常见面试题及解答2.pdf` | 大模型常见面试题及解答2 | ⬜ 待读 |
| `大模型校招面试题.pdf` | 大模型校招面试题 | ⬜ 待读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `模型原理与论文.md` | 模型原理与论文（GPT/Llama/Transformer 原始论文与复现实践） | ⬜ 待读 |

### 课程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `01-LLM系列课程中文版-v1.0.0.pdf` | 01-LLM系列课程中文版-v1.0.0 | ⬜ 待读 |
| `1. 简介.md` | 第一章 简介 | ⬜ 待读 |
| `9. 总结.md` |  | ⬜ 待读 |
| `1.简介 Introduction.md` | 第一章 简介 | ⬜ 待读 |
| `8.总结 Conclusion.md` | 第八章 总结 | ⬜ 待读 |
| `1.简介 Introduction.md` | 使用 ChatGPT API 搭建系统 | ⬜ 待读 |
| `11.总结 conclusion.md` | 第十一章、吴恩达《用 ChatGPT API 构建系统》总结篇 | ⬜ 待读 |
| `1.简介 Introduction.md` | 第一章 简介 | ⬜ 待读 |
| `8.总结 summary.md` | 第八章、总结 | ⬜ 待读 |
| `#letstalkaboutstress 64040a0733074994976118bbe0acc7fb.md` | #letstalkaboutstress | ⬜ 待读 |
| `Good reads e817491d84d549f886af972e0668192e.md` | Good reads | ⬜ 待读 |
| `Intro two things you should know b5fd0c5393a9498b93396e79fe71e8bf.md` | Intro: two things you should know | ⬜ 待读 |
| `What can Blendle do 618ab89df4a647bf96e7b432af82779f.md` | What can Blendle do? | ⬜ 待读 |
| `What can I do 09c1b13703ef42d4a889e2059c5b25fe.md` | What can I do | ⬜ 待读 |
| `What is stress b198b685ed6a474ab14f6fafff7004b6.md` | What is stress | ⬜ 待读 |
| `When is there too much stress dc135b9a86a843cbafd115aa128c5c90.md` | When is there too much stress? | ⬜ 待读 |
| `About this document and the author 76a144f94cbd4d779f0098fe25b7ec74.md` | About this document and the author | ⬜ 待读 |
| `Blendle Social Code 33b085aa2d4d430185fe2bb9a63027e6.md` | Blendle Social Code | ⬜ 待读 |
| `Addressing harassment 4605ba2f211445c19ef7f0ba79b4768c.md` | Addressing harassment | ⬜ 待读 |
| `General disciplinary measures 99aa3536e14f4055b7563101d1ec38e1.md` | General disciplinary measures | ⬜ 待读 |
| `Sexual harassment ad537dbaafd74442a86785d41b5df204.md` | Sexual harassment | ⬜ 待读 |
| `Blendle library a8ce7db8587a4ae5bf786446454bf45e.md` | Blendle library | ⬜ 待读 |
| `Blendle's Employee Handbook d331da39bd0341ed8d5ee2942fecf17a.md` | Blendle's Employee Handbook | ⬜ 待读 |
| `Calling in sick better 9219eaa9dabc456bb1b49f2e9decbc1a.md` | Calling in sick/better | ⬜ 待读 |
| `DNA & culture 237e15b3264d46adb866936cd13f6dd3.md` | DNA & culture | ⬜ 待读 |
| `Diversity and inclusion 460f5e9759fd439bb7bccceae81c21ff.md` | Diversity and inclusion | ⬜ 待读 |
| `Feedback cycle 76db1b6873c9447780fc41d81a69441b.md` | Feedback cycle | ⬜ 待读 |
| `Firing d930cdc39090418ea504f297425c97d7.md` | Firing | ⬜ 待读 |
| `General & practical 437c608f7c4e4cfeabf76af7b831a441.md` | General & practical | ⬜ 待读 |
| `Tools and tips 3a39f08a1bf04e659a4d91e15bc5c8de.md` | Tools and tips | ⬜ 待读 |
| `Getting people in (branding&sourcing) 3c64133079924ff6820b3b7631074a83.md` | Getting people in (branding&sourcing) | ⬜ 待读 |
| `Goals 96276a9614204d1ea000613c432d5724.md` | Goals | ⬜ 待读 |
| `Highly Skilled Migrants and relocation ddf512ef9032450f9d4b2ad8a2221bea.md` | Highly Skilled Migrants and relocation | ⬜ 待读 |
| `Hiring 553b27f441d44be6bc98653afbe0dd61.md` | Hiring | ⬜ 待读 |
| `Hiring process 21b759ccebb1488bb11de2cc783fe418.md` | Hiring process | ⬜ 待读 |
| `Interviewing 9e084758ad2a4922a2cbc86a6d01b3d4.md` | Interviewing | ⬜ 待读 |
| `Opening up a new job df2ca8fd3d4e4e1ab62a0c97618141a8.md` | Opening up a new job | ⬜ 待读 |
| `History 73f3f1512c1949079eed545034c25739.md` | History | ⬜ 待读 |
| `Holidays b309d1e278d2418f828a0f85b733c5d1.md` | Holidays | ⬜ 待读 |
| `How to lead at Blendle 08d66c91017c4a3c85da0601bf9fe150.md` | How to lead at Blendle | ⬜ 待读 |
| `Leading Feedback 304a48f9a954482bb434e75cc581f04b.md` | Leading Feedback | ⬜ 待读 |
| `Office aa9cf6e6bdfa4277932056d700608387.md` | Office | ⬜ 待读 |
| `Parenthood 909ce46f34174854a7b011778689ff56.md` | Parenthood | ⬜ 待读 |
| `Party and study budget 93163720d55940beb0a1e70c7f121a96.md` | Party and study budget | ⬜ 待读 |
| `Perks and benefits 2f1a58f0a86d4c4d88c178e131dde968.md` | Perks and benefits | ⬜ 待读 |
| `Fitness subscription with discount 6d96d6b1bc3647b6a415c170e666bd57.md` | Fitness subscription with discount | ⬜ 待读 |
| `Headspace Things 2f805b807f734860858677534b7c0c45.md` | Headspace/Things | ⬜ 待读 |
| `Personal User Guide c4cfa4e0683144aabf09ff955a5177be.md` | Personal User Guide | ⬜ 待读 |
| `Alexander's personal user guide e12c70a9ad9e4450924c012213e036c5.md` | Alexander's personal user guide | ⬜ 待读 |
| `Rating systems 53c7d4de5be4490f8277a30f4019c805.md` | Rating systems | ⬜ 待读 |
| `Salary talks 9878e565393348189d8816689013b4f1.md` | Salary talks | ⬜ 待读 |
| `Sickness absence 2a1d61a941c940068ecbb1e4521a90b2.md` | Sickness absence | ⬜ 待读 |
| `When is there too much stress a4f312be82cd46d8a8660be180f29fb8.md` | When is there too much stress? | ⬜ 待读 |
| `Soft shizzle 7fa3bb0ec8114b34b18fd6143cd17171.md` | Soft shizzle | ⬜ 待读 |
| `The Matrix™ (job profiles) 215d09c0ccc84239ab64f7a16d7c0f7c.md` | The Matrix™ (job profiles) | ⬜ 待读 |
| `Time off holidays and national holidays dc2d206a3096412abe58e1db0ac79450.md` | Time off: holidays and national holidays | ⬜ 待读 |
| `To Do Read in your first week 3b93655c75fc4b0db0f20d09be26ab1d.md` | To Do/Read in your first week | ⬜ 待读 |
| `Travel costs and reimbursements 0fbe38e2e708470b8079e33ec39205a0.md` | Travel costs and reimbursements | ⬜ 待读 |
| `Your 1st month eef9b2e7b3a54d11ae0aa7d64e77e30f.md` | Your 1st month | ⬜ 待读 |
| `Your check-list 6928b6412e4a4026a25bb9003661dcab.md` | Your check-list | ⬜ 待读 |
| `MachineLearning-Lecture01.pdf` | MachineLearning-Lecture01 | ⬜ 待读 |
| `MachineLearning-Lecture02.pdf` | MachineLearning-Lecture02 | ⬜ 待读 |
| `MachineLearning-Lecture03.pdf` | MachineLearning-Lecture03 | ⬜ 待读 |
| `MachineLearning-Lecture04.pdf` | MachineLearning-Lecture04 | ⬜ 待读 |
| `第一回：Matplotlib初相识.pdf` | 第一回：Matplotlib初相识 | ⬜ 待读 |
| `第三回：布局格式定方圆.pdf` | 第三回：布局格式定方圆 | ⬜ 待读 |
| `第二回：艺术画笔见乾坤.pdf` | 第二回：艺术画笔见乾坤 | ⬜ 待读 |
| `1. 简介 Introduction.md` |  | ⬜ 待读 |
| `1. 简介 Introduction.md` | 基于Chroma的高级检索技术 | ⬜ 待读 |
| `7. 其他技术 Other techniques.md` | 7. 其他技术 | ⬜ 待读 |
| `2024年北京市政府工作报告.pdf` | 2024年北京市政府工作报告 | ⬜ 待读 |
| `microsoft_annual_report_2022.pdf` | microsoft_annual_report_2022 | ⬜ 待读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ⬜ 待读 |
| `7. 总结 Conclusion.md` | 第七章 总结 | ⬜ 待读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ⬜ 待读 |
| `6.总结 conclusion.md` | 第六章 结课与展望 | ⬜ 待读 |
| `eBook-How-to-Build-a-Career-in-AI.pdf` | eBook-How-to-Build-a-Career-in-AI | ⬜ 待读 |
| `人工智能.pdf` | 人工智能 | ⬜ 待读 |
| `1.简介 Introduction.md` | 评估和调试生成式 AI | ⬜ 待读 |
| `7.总结 Conclusion.md` |  | ⬜ 待读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ⬜ 待读 |
| `8. 入门注意事项 Consideration on getting started now.md` | 第八章 入门注意事项 | ⬜ 待读 |
| `9. 总结 Conclusion.md` | 第九章 总结 | ⬜ 待读 |
| `lamini安装使用教程.md` |  | ⬜ 待读 |
| `lamini安装使用教程.pdf` | lamini安装使用教程 | ⬜ 待读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ⬜ 待读 |
| `8. 总结 Conclusion.md` | 第八章 总结 | ⬜ 待读 |
| `1.简介 introduction.md` | 第一章、简介 | ⬜ 待读 |
| `8.总结 summary.md` | 第八章、总结 | ⬜ 待读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ⬜ 待读 |
| `2. 提示原则 Guidelines.md` | 第二章 提示原则 | ⬜ 待读 |
| `3. 迭代优化 Iterative.md` | 第三章 迭代优化 | ⬜ 待读 |
| `4. 文本概括 Summarizing.md` | 第四章 文本概括 | ⬜ 待读 |
| `5. 推断 Inferring.md` | 第五章 推断 | ⬜ 待读 |
| `6. 文本转换 Transforming.md` | 第六章 文本转换 | ⬜ 待读 |
| `7. 文本扩展 Expanding.md` | 第七章 文本扩展 | ⬜ 待读 |
| `8. 聊天机器人 Chatbot.md` | 第八章 聊天机器人 | ⬜ 待读 |
| `9. 总结 Summary.md` | 第九章 总结 | ⬜ 待读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ⬜ 待读 |
| `10. 评估（下）Evaluation-part2.md` | 第十章 评估（下）——当不存在一个简单的正确答案时 | ⬜ 待读 |
| `11.总结 conclusion.md` | 第十一章 总结 | ⬜ 待读 |
| `2. 语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.md` | 第二章 语言模型，提问范式与 Token | ⬜ 待读 |
| `3. 评估输入-分类 Classification.md` | 第三章 评估输入——分类 | ⬜ 待读 |
| `4. 检查输入-监督 Moderation.md` | 第四章 检查输入 - 审核 | ⬜ 待读 |
| `5. 处理输入-思维链推理 Chain of Thought Reasoning.md` | 第五章 处理输入-思维链推理 | ⬜ 待读 |
| `6. 处理输入-链式 Prompt Chaining Prompts.md` | 第六章 处理输入-链式 | ⬜ 待读 |
| `7. 检查结果 Check Outputs.md` | 第七章 检查结果 | ⬜ 待读 |
| `8. 搭建一个带评估的端到端问答系统 Evaluation.md` | 第八章 搭建一个带评估的端到端问答系统 | ⬜ 待读 |
| `9. 评估（上） Evaluation-part1.md` | 第九章 评估（上）——存在一个简单的正确答案时 | ⬜ 待读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ⬜ 待读 |
| `2. 模型、提示和解析器 Models, Prompts and Output Parsers.md` | 第二章 模型，提示和输出解释器 | ⬜ 待读 |
| `3. 储存 Memory.md` | 第三章 储存 | ⬜ 待读 |
| `4. 模型链 Chains.md` | 第四章 模型链 | ⬜ 待读 |
| `5. 基于文档的问答 Question and Answer.md` | 第五章 基于文档的问答 | ⬜ 待读 |
| `6. 评估 Evaluation.md` | 第六章 评估 | ⬜ 待读 |
| `7. 代理 Agent.md` | 第七章 代理 | ⬜ 待读 |
| `8. 总结 Conclusion.md` | 第八章 总结 | ⬜ 待读 |
| `1. 简介 Introduction.md` | 第一章 简介 | ⬜ 待读 |
| `2. 文档加载 Document Loading.md` | 第二章 文档加载 | ⬜ 待读 |
| `3. 文档分割 Splitting.md` | 第三章 文档分割 | ⬜ 待读 |
| `4. 向量数据库与词向量 Vectorstores and Embeddings.md` | 第四章 向量数据库与词向量(Vectorstores and Embedding | ⬜ 待读 |
| `5. 检索 Retrieval.md` | 第五章 检索(Retrieval) | ⬜ 待读 |
| `6. 问答 Question Answering.md` | 第六章 问答 | ⬜ 待读 |
| `7. 聊天 Chat.md` | 第七章、聊天 Chat | ⬜ 待读 |
| `8. 总结 Summary.md` | 第八章、总结 | ⬜ 待读 |
| `_sidebar.md` |  | ⬜ 待读 |
| `前言.md` |  | ⬜ 待读 |
| `环境配置.md` | 环境配置 | ⬜ 待读 |
| `01-大模型学习路线.pdf` | 01-大模型学习路线 | ⬜ 待读 |
| `02-学习指南.pdf` | 02-学习指南 | ⬜ 待读 |
| `01-DeepSeek从入门到精通-清华104页.pdf` | 01-DeepSeek从入门到精通-清华104页 | ⬜ 待读 |
| `Readme.md` |  | ⬜ 待读 |
| `README_en.md` |  | ⬜ 待读 |
| `_sidebar.md` |  | ⬜ 待读 |
| `第一章 NLP基础概念.md` | 第一章 NLP 基础概念 | ⬜ 待读 |
| `第二章 Transformer架构.md` | 第二章 Transformer 架构 | ⬜ 待读 |
| `第三章 预训练语言模型.md` | 第三章 预训练语言模型 | ⬜ 待读 |
| `第四章 大语言模型.md` | 第四章 大语言模型 | ⬜ 待读 |
| `第五章 动手搭建大模型.md` | 第五章 动手搭建大模型 | ⬜ 待读 |
| `6.4[WIP] 偏好对齐.md` | 6.4 通过强化学习进行偏好对齐 | ⬜ 待读 |
| `第六章 大模型训练流程实践.md` | 第六章 大模型训练流程实践 | ⬜ 待读 |
| `第七章 大模型应用.md` | 大模型应用 | ⬜ 待读 |
| `第八章 大模型强化学习.md` | 第八章 大模型强化学习 | ⬜ 待读 |
| `前言.md` | 前言 | ⬜ 待读 |
| `学习与环境准备.md` | 学习与环境准备 | ⬜ 待读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `课程导读.md` | 课程导读（5 门系统课程） | ⬜ 待读 |
| `资料总索引.md` | 资料总索引（题库 PDF → 模块映射） | ⬜ 待读 |
| `附录-高频手撕代码题.md` | 附录 · 高频手撕代码题 | ⬜ 待读 |
| `附录-高频手撕代码题.pdf` | 附录-高频手撕代码题 | ⬜ 待读 |
| `面经实录-2024大模型岗位面试全纪录.md` | 面经实录：2024 大模型岗位面试全纪录 | ⬜ 待读 |

## 大模型微调与部署（0/36）


### 第一章 课程概述与模型应用

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Project1-摘要生成Part1.pdf` | Project1-摘要生成Part1 | ⬜ 待读 |
| `大模型微调 L1 v2.1-2实践.pdf` | 大模型微调 L1 v2.1-2实践 | ⬜ 待读 |

### 第七章 模型部署实践

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Project3-模型部署实践.pdf` | Project3-模型部署实践 | ⬜ 待读 |
| `大模型部署+L7+v2.1.pdf` | 大模型部署+L7+v2.1 | ⬜ 待读 |

### 第三章 指令数据进阶与增强

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第3章：指令数据进阶与增强.pdf` | 第3章：指令数据进阶与增强 | ⬜ 待读 |

### 第二章 指令数据准备与构建

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Project1-摘要生成Part2.pdf` | Project1-摘要生成Part2 | ⬜ 待读 |
| `大模型微调 L2 v2.1-1理论.pdf` | 大模型微调 L2 v2.1-1理论 | ⬜ 待读 |
| `大模型微调 L2 v2.1-2实践.pdf` | 大模型微调 L2 v2.1-2实践 | ⬜ 待读 |

### 第五章 微调后的模型评估

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Project1-摘要生成Part4.pdf` | Project1-摘要生成Part4 | ⬜ 待读 |
| `大模型微调+L5+v2.1-1理论.pdf` | 大模型微调+L5+v2.1-1理论 | ⬜ 待读 |
| `大模型微调+L5+v2.1-2实践.pdf` | 大模型微调+L5+v2.1-2实践 | ⬜ 待读 |
| `第四期Project2大作业-模型工具调用.pdf` | 第四期Project2大作业-模型工具调用 | ⬜ 待读 |

### 第八章 课程总结

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `大模型微调+L8+v2.1.pdf` | 大模型微调+L8+v2.1 | ⬜ 待读 |

### 第六章 模型部署理论

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `大模型部署+L6+v2.1.pdf` | 大模型部署+L6+v2.1 | ⬜ 待读 |

### 第四章 大模型微调理论

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Project1-摘要生成Part3.pdf` | Project1-摘要生成Part3 | ⬜ 待读 |
| `大模型微调 L4 v2.1-1理论.pdf` | 大模型微调 L4 v2.1-1理论 | ⬜ 待读 |
| `大模型微调 L4 v2.1-2实践.pdf` | 大模型微调 L4 v2.1-2实践 | ⬜ 待读 |

### 课件

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Project1-摘要生成Part1.pdf` | Project1-摘要生成Part1 | ⬜ 待读 |
| `Project1-摘要生成Part2.pdf` | Project1-摘要生成Part2 | ⬜ 待读 |
| `Project1-摘要生成Part3.pdf` | Project1-摘要生成Part3 | ⬜ 待读 |
| `Project1-摘要生成Part4.pdf` | Project1-摘要生成Part4 | ⬜ 待读 |
| `Project3-模型部署实践.pdf` | Project3-模型部署实践 | ⬜ 待读 |
| `大模型微调 L1 v2.1-1理论(1).pdf` | 大模型微调 L1 v2.1-1理论(1) | ⬜ 待读 |
| `大模型微调 L1 v2.1-2实践.pdf` | 大模型微调 L1 v2.1-2实践 | ⬜ 待读 |
| `大模型微调 L2 v2.1-1理论.pdf` | 大模型微调 L2 v2.1-1理论 | ⬜ 待读 |
| `大模型微调 L2 v2.1-2实践.pdf` | 大模型微调 L2 v2.1-2实践 | ⬜ 待读 |
| `大模型微调 L4 v2.1-1理论.pdf` | 大模型微调 L4 v2.1-1理论 | ⬜ 待读 |
| `大模型微调 L4 v2.1-2实践.pdf` | 大模型微调 L4 v2.1-2实践 | ⬜ 待读 |
| `大模型微调+L5+v2.1-1理论.pdf` | 大模型微调+L5+v2.1-1理论 | ⬜ 待读 |
| `大模型微调+L5+v2.1-2实践.pdf` | 大模型微调+L5+v2.1-2实践 | ⬜ 待读 |
| `大模型微调+L8+v2.1.pdf` | 大模型微调+L8+v2.1 | ⬜ 待读 |
| `大模型微调与部署开课仪式-PPT.pdf` | 大模型微调与部署开课仪式-PPT | ⬜ 待读 |
| `大模型部署+L6+v2.1.pdf` | 大模型部署+L6+v2.1 | ⬜ 待读 |
| `大模型部署+L7+v2.1.pdf` | 大模型部署+L7+v2.1 | ⬜ 待读 |
| `第3章：指令数据进阶与增强.pdf` | 第3章：指令数据进阶与增强 | ⬜ 待读 |
| `第四期Project2大作业-模型工具调用.pdf` | 第四期Project2大作业-模型工具调用 | ⬜ 待读 |

## 工业级 RAG 与 Agent（0/6）


### 第1章 大模型与Agent入门

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1.Agent第三期开班.pdf` | 1.Agent第三期开班 | ⬜ 待读 |
| `2.第1讲课件 大模型与Agent入门_学员版.pdf` | 2.第1讲课件 大模型与Agent入门_学员版 | ⬜ 待读 |

### 第2章 提示词与ReAct基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `13第2讲课件 提示词与ReAct基础_学员版.pdf` | 13第2讲课件 提示词与ReAct基础_学员版 | ⬜ 待读 |

### 第4章 RAG深度优化

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `29-第4讲课件 RAG深度优化_学员版.pdf` | 29-第4讲课件 RAG深度优化_学员版 | ⬜ 待读 |

### 第5章 MCP入门与Agent协议

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `37第5讲课件 MCP入门与Agent协议_学员版.pdf` | 37第5讲课件 MCP入门与Agent协议_学员版 | ⬜ 待读 |

### 第6章 DeepResearch复现

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `44第6讲课件 DeepResearch复现_学员版.pdf` | 44第6讲课件 DeepResearch复现_学员版 | ⬜ 待读 |

## 自驾·规划控制与预测（0/107）


### 20230718-规划控制理论&实战课程-ok

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1_第一章课件 课程导论.pdf` | 1_第一章课件 课程导论 | ⬜ 待读 |
| `12_2.2 课件-基于采样的规划算法.pdf` | 12_2.2 课件-基于采样的规划算法 | ⬜ 待读 |
| `18_2.3 课件-基于车辆运动学的规划算法.pdf` | 18_2.3 课件-基于车辆运动学的规划算法 | ⬜ 待读 |
| `27_2.4 课件-基于优化的规划方法.pdf` | 27_2.4 课件-基于优化的规划方法 | ⬜ 待读 |
| `5_2.1 课件-基于搜索的规划算法.pdf` | 5_2.1 课件-基于搜索的规划算法 | ⬜ 待读 |
| `33_第三章课件 planning_algorithm_framework.pdf` | 33_第三章课件 planning_algorithm_framework | ⬜ 待读 |
| `40_第四章课件 常用控制算法.pdf` | 40_第四章课件 常用控制算法 | ⬜ 待读 |
| `46_第五章课件.pdf` | 46_第五章课件 | ⬜ 待读 |
| `规划控制理论&实战课程.pdf` | 规划控制理论&实战课程 | ⬜ 待读 |

### 20231020-轨迹预测理论与实战课程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1_第一章课件.pdf` | 1_第一章课件 | ⬜ 待读 |
| `11_第二章课件.pdf` | 11_第二章课件 | ⬜ 待读 |
| `42_第三章课件.pdf` | 42_第三章课件 | ⬜ 待读 |
| `52_第四章课件.pdf` | 52_第四章课件 | ⬜ 待读 |
| `67_第五章课件.pdf` | 67_第五章课件 | ⬜ 待读 |
| `轨迹预测理论与实战课程（视频+答疑）.pdf` | 轨迹预测理论与实战课程（视频+答疑） | ⬜ 待读 |

### 20241116-自动驾驶规划控制小班课（第一&二期）-ok

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `自动驾驶规划控制小班课（第二期）.pdf` | 自动驾驶规划控制小班课（第二期） | ⬜ 待读 |

### 20250519-自动驾驶轨迹预测小班课（第一&二期）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `自动驾驶二阶段端到端小班课（第二期）.pdf` | 自动驾驶二阶段端到端小班课（第二期） | ⬜ 待读 |
| `003、【第一章轨迹预测基础模块】第一章轨迹预测基础模块.pdf` | 003、【第一章轨迹预测基础模块】第一章轨迹预测基础模块 | ⬜ 待读 |

### 20250615-自动驾驶端到端与规划控制小班课（第三期）-ok

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `自动驾驶端到端与规划控制小班课（第三期）.pdf` | 自动驾驶端到端与规划控制小班课（第三期） | ⬜ 待读 |

### 深蓝学院-规划控制实战-ok

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L1 Introduction.pdf` | L1 Introduction | ⬜ 待读 |
| `L7 FSM&BT.pdf` | L7 FSM&BT | ⬜ 待读 |
| `L7 learning-based decision planning.pdf` | L7 learning-based decision planning | ⬜ 待读 |
| `基于学习的决策规划背景知识.pdf` | 基于学习的决策规划背景知识 | ⬜ 待读 |
| `L3 Autonomous Vehicle.pdf` | L3 Autonomous Vehicle | ⬜ 待读 |
| `第三章作业思路提示.pdf` | 第三章作业思路提示 | ⬜ 待读 |
| `L2 Vehicle Longitudinal Control.pdf` | L2 Vehicle Longitudinal Control | ⬜ 待读 |
| `CHANGELOG.md` |  | ⬜ 待读 |
| `carla_ackermann_control.md` | Carla Ackermann Control | ⬜ 待读 |
| `carla_ad_agent.md` | CARLA AD Agent | ⬜ 待读 |
| `carla_ad_demo.md` | CARLA AD Demo | ⬜ 待读 |
| `carla_manual_control.md` | Carla Manual Control | ⬜ 待读 |
| `carla_ros_scenario_runner.md` | Carla ROS Scenario Runner | ⬜ 待读 |
| `carla_spawn_objects.md` | Carla Spawn Objects | ⬜ 待读 |
| `carla_twist_to_control.md` | Carla Twist to Control | ⬜ 待读 |
| `carla_waypoint.md` | CARLA Waypoint Publisher | ⬜ 待读 |
| `index.md` | ROS Bridge Documentation | ⬜ 待读 |
| `pcl_recorder.md` | Point Cloud Map Creation | ⬜ 待读 |
| `ros_compatibility.md` | ROS Compatiblity Node | ⬜ 待读 |
| `ros_installation_ros1.md` | ROS bridge installation for ROS 1 | ⬜ 待读 |
| `ros_installation_ros2.md` | ROS bridge installation for ROS 2 | ⬜ 待读 |
| `ros_msgs.md` | CARLA messages reference | ⬜ 待读 |
| `ros_sensors.md` | ROS Bridge Sensors | ⬜ 待读 |
| `rqt_plugin.md` | RQT Carla Plugin | ⬜ 待读 |
| `run_ros.md` | The ROS Bridge package | ⬜ 待读 |
| `rviz_plugin.md` | RVIZ Carla Plugin | ⬜ 待读 |
| `第二章作业分享.pdf` | 第二章作业分享 | ⬜ 待读 |
| `L5 MPC.pdf` | L5 MPC | ⬜ 待读 |
| `AUTHORS.md` |  | ⬜ 待读 |
| `CHANGELOG.md` |  | ⬜ 待读 |
| `ROSBRIDGE_PROTOCOL.md` | rosbridge v2.0 Protocol Specification | ⬜ 待读 |
| `MPC模型构建.pdf` | MPC模型构建 | ⬜ 待读 |
| `A Model Predictive Control Approach for Combined Braking and Steering in Autonomous Vehicles.pdf` | A Model Predictive Control Approach for Combined Braking and Steering in Autonomous Vehicles | ⬜ 待读 |
| `Model predictive control- past, present and future.pdf` | Model predictive control- past, present and future | ⬜ 待读 |
| `ModelPredictiveControl_TheoryandPracticeaSurveyGarca1989.pdf` | ModelPredictiveControl_TheoryandPracticeaSurveyGarca1989 | ⬜ 待读 |
| `Strategic decision making for automated driving on two-lane, one way roads using model predictive control.pdf` | Strategic decision making for automated driving on two-lane, one way roads using model predictive control | ⬜ 待读 |
| `The Scenario Approach for Stochastic Model Predictive Control with Bounds on Closed-Loop Constraint Violations.pdf` | The Scenario Approach for Stochastic Model Predictive Control with Bounds on Closed-Loop Constraint Violations | ⬜ 待读 |
| `Tutorial Overview of MPC.pdf` | Tutorial Overview of MPC | ⬜ 待读 |
| `README.pdf` | README | ⬜ 待读 |
| `frames.pdf` | frames | ⬜ 待读 |
| `CHANGELOG.md` |  | ⬜ 待读 |
| `carla_ackermann_control.md` | Carla Ackermann Control | ⬜ 待读 |
| `carla_ad_agent.md` | CARLA AD Agent | ⬜ 待读 |
| `carla_ad_demo.md` | CARLA AD Demo | ⬜ 待读 |
| `carla_manual_control.md` | Carla Manual Control | ⬜ 待读 |
| `carla_ros_scenario_runner.md` | Carla ROS Scenario Runner | ⬜ 待读 |
| `carla_spawn_objects.md` | Carla Spawn Objects | ⬜ 待读 |
| `carla_twist_to_control.md` | Carla Twist to Control | ⬜ 待读 |
| `carla_waypoint.md` | CARLA Waypoint Publisher | ⬜ 待读 |
| `index.md` | ROS Bridge Documentation | ⬜ 待读 |
| `pcl_recorder.md` | Point Cloud Map Creation | ⬜ 待读 |
| `ros_compatibility.md` | ROS Compatiblity Node | ⬜ 待读 |
| `ros_installation_ros1.md` | ROS bridge installation for ROS 1 | ⬜ 待读 |
| `ros_installation_ros2.md` | ROS bridge installation for ROS 2 | ⬜ 待读 |
| `ros_msgs.md` | CARLA messages reference | ⬜ 待读 |
| `ros_sensors.md` | ROS Bridge Sensors | ⬜ 待读 |
| `rqt_plugin.md` | RQT Carla Plugin | ⬜ 待读 |
| `run_ros.md` | The ROS Bridge package | ⬜ 待读 |
| `rviz_plugin.md` | RVIZ Carla Plugin | ⬜ 待读 |
| `深蓝学院-自动驾驶控制与规划-第五章-作业分享-dazhou.pdf` | 深蓝学院-自动驾驶控制与规划-第五章-作业分享-dazhou | ⬜ 待读 |
| `第五章思路提示.pdf` | 第五章思路提示 | ⬜ 待读 |
| `L8 mission planning.pdf` | L8 mission planning | ⬜ 待读 |
| `第八章优秀作业分享-dazhou.pdf` | 第八章优秀作业分享-dazhou | ⬜ 待读 |
| `第八章作业思路提示-朱助教.pdf` | 第八章作业思路提示-朱助教 | ⬜ 待读 |
| `Frenet - Cartesian Transformation.pdf` | Frenet - Cartesian Transformation | ⬜ 待读 |
| `L6.pdf` | L6 | ⬜ 待读 |
| `Local_Path_Planning_And_Motion_Control_For_Agv_In_Positioning.pdf` | Local_Path_Planning_And_Motion_Control_For_Agv_In_Positioning | ⬜ 待读 |
| `WerlingOptimalTrajectoryGenerationforDynamicStreetScenariosinaFrenetFrame.pdf` | WerlingOptimalTrajectoryGenerationforDynamicStreetScenariosinaFrenetFrame | ⬜ 待读 |
| `第六章优秀作业分享-Jinxiaoxin.pdf` | 第六章优秀作业分享-Jinxiaoxin | ⬜ 待读 |
| `第六章作业分享-牛一勋.pdf` | 第六章作业分享-牛一勋 | ⬜ 待读 |
| `第六章作业思路提示.pdf` | 第六章作业思路提示 | ⬜ 待读 |
| `10.16答疑.pdf` | 10.16答疑 | ⬜ 待读 |
| `L4 LQR.pdf` | L4 LQR | ⬜ 待读 |
| `Project Ⅲ LQR 轨迹跟踪.pdf` | Project Ⅲ LQR 轨迹跟踪 | ⬜ 待读 |
| `状态反馈.pdf` | 状态反馈 | ⬜ 待读 |
| `第四章分享.pdf` | 第四章分享 | ⬜ 待读 |
| `自动驾驶运动控制_第二期_第四章_作业分享_阿小关.pdf` | 自动驾驶运动控制_第二期_第四章_作业分享_阿小关 | ⬜ 待读 |
| `10.16答疑.pdf` | 10.16答疑 | ⬜ 待读 |
| `CARLA-ROS 联合仿真环境搭建.pdf` | CARLA-ROS 联合仿真环境搭建 | ⬜ 待读 |
| `ROS环境配置参考.pdf` | ROS环境配置参考 | ⬜ 待读 |
| `Ubuntu1804安装ROS_melodic.pdf` | Ubuntu1804安装ROS_melodic | ⬜ 待读 |
| `Ubuntu多个版本官方安装教程.pdf` | Ubuntu多个版本官方安装教程 | ⬜ 待读 |
| `乌宁老师直播答疑问题11.20.pdf` | 乌宁老师直播答疑问题11.20 | ⬜ 待读 |
| `A Survey of Motion Planning and Control Techniques for Self-driving Urban Vehicles 2016.pdf` | A Survey of Motion Planning and Control Techniques for Self-driving Urban Vehicles 2016 | ⬜ 待读 |
| `Deep Reinforcement Learning for Autonomous Driving：A Survey 2020.pdf` | Deep Reinforcement Learning for Autonomous Driving：A Survey 2020 | ⬜ 待读 |
| `自动驾驶控制与规划第二期开课仪式.pdf` | 自动驾驶控制与规划第二期开课仪式 | ⬜ 待读 |
| `自动驾驶控制与规划第二期经验建议分享-助教.pdf` | 自动驾驶控制与规划第二期经验建议分享-助教 | ⬜ 待读 |
| `课程介绍及基础资料.pdf` | 课程介绍及基础资料 | ⬜ 待读 |

## 自驾·感知与融合（0/93）


### 20230420-国内首个BEV感知全栈系列学习教程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `001.BEV感知算法介绍-PPT.pdf` | 001.BEV感知算法介绍-PPT | ⬜ 待读 |
| `7.【文档】BEV感知算法介绍-PPT.pdf` | 7.【文档】BEV感知算法介绍-PPT | ⬜ 待读 |
| `【文档】BEV感知算法介绍-PPT.pdf` | 【文档】BEV感知算法介绍-PPT | ⬜ 待读 |
| `009.BEV感知算法基础模块讲解PPT.pdf` | 009.BEV感知算法基础模块讲解PPT | ⬜ 待读 |
| `8.【文档】BEV感知算法基础模块讲解PPT.pdf` | 8.【文档】BEV感知算法基础模块讲解PPT | ⬜ 待读 |
| `【文档】BEV感知算法基础模块讲解PPT.pdf` | 【文档】BEV感知算法基础模块讲解PPT | ⬜ 待读 |
| `013.Lidar和Camera融合感知算法PPT.pdf` | 013.Lidar和Camera融合感知算法PPT | ⬜ 待读 |
| `12.【文档】Lidar和Camera融合感知算法PPT.pdf` | 12.【文档】Lidar和Camera融合感知算法PPT | ⬜ 待读 |
| `【文档】Lidar和Camera融合感知算法PPT.pdf` | 【文档】Lidar和Camera融合感知算法PPT | ⬜ 待读 |
| `019.基于环视Camera的BEV感知算法PPT.pdf` | 019.基于环视Camera的BEV感知算法PPT | ⬜ 待读 |
| `19.基于环视Camera的BEV感知算法PPT.pdf` | 19.基于环视Camera的BEV感知算法PPT | ⬜ 待读 |
| `【文档】基于环视Camera的BEV感知算法PPT.pdf` | 【文档】基于环视Camera的BEV感知算法PPT | ⬜ 待读 |
| `国内首个BEV感知全栈系列学习教程.pdf` | 国内首个BEV感知全栈系列学习教程 | ⬜ 待读 |

### 20230715-CUDA与TensorRT部署实战课程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1_第一章课件 并行处理、GPU体系架构与课程简介.pdf` | 1_第一章课件 并行处理、GPU体系架构与课程简介 | ⬜ 待读 |
| `10_第二章课件 CUDA编程入门.pdf` | 10_第二章课件 CUDA编程入门 | ⬜ 待读 |
| `26_第三章课件.pdf` | 26_第三章课件 | ⬜ 待读 |
| `39_第四章课件.pdf` | 39_第四章课件 | ⬜ 待读 |
| `71_第八章课件.pdf` | 71_第八章课件 | ⬜ 待读 |
| `CUDA与TensorRT部署实战课程.pdf` | CUDA与TensorRT部署实战课程 | ⬜ 待读 |
| `CUDA与TensorRT部署实战课程V1.1.pdf` | CUDA与TensorRT部署实战课程V1.1 | ⬜ 待读 |

### 20230726-目标检测与Pytorch入门实战课程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `目标检测与PyTorch入门实践课程.pdf` | 目标检测与PyTorch入门实践课程 | ⬜ 待读 |

### 20230820-多模态融合3D目标检测教程（视频+答疑）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1_多模态感知基础介绍PPT.pdf` | 1_多模态感知基础介绍PPT | ⬜ 待读 |
| `001.多模态感知基础介绍PPT.pdf` | 001.多模态感知基础介绍PPT | ⬜ 待读 |
| `多模态融合3D目标检测.pdf` | 多模态融合3D目标检测 | ⬜ 待读 |

### 20230908-首个基于Transformer的分割检测+视觉大模型视频课程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `24_第七章 课程作业解答PPT.pdf` | 24_第七章 课程作业解答PPT | ⬜ 待读 |
| `001.第3节 基于Transformer 的分割与检测方法PPT.pdf` | 001.第3节 基于Transformer 的分割与检测方法PPT | ⬜ 待读 |
| `29_第3节 基于Transformer 的分割与检测方法PPT.pdf` | 29_第3节 基于Transformer 的分割与检测方法PPT | ⬜ 待读 |
| `001.第2节 基于Deep Learning的视觉分割与检测方法PPT.pdf` | 001.第2节 基于Deep Learning的视觉分割与检测方法PPT | ⬜ 待读 |
| `18_第2节 基于Deep Learning的视觉分割与检测方法PPT.pdf` | 18_第2节 基于Deep Learning的视觉分割与检测方法PPT | ⬜ 待读 |
| `1_五、 分割方法在大模型与开放场景中的应用PPT.pdf` | 1_五、 分割方法在大模型与开放场景中的应用PPT | ⬜ 待读 |
| `14_第六讲 三维视觉与自动驾驶场景中的应用.pdf` | 14_第六讲 三维视觉与自动驾驶场景中的应用 | ⬜ 待读 |
| `37_四、Transformer分割在少样本视频多模态场景中的应用PPT.pdf` | 37_四、Transformer分割在少样本视频多模态场景中的应用PPT | ⬜ 待读 |
| `国内首个基于Transformer的分割检测+视觉大模型课程.pdf` | 国内首个基于Transformer的分割检测+视觉大模型课程 | ⬜ 待读 |

### 20230910-Occupancy从入门到精通全栈课程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `14_第三章PPT.pdf` | 14_第三章PPT | ⬜ 待读 |
| `18_第四章PPT.pdf` | 18_第四章PPT | ⬜ 待读 |
| `29_第五章PPT.pdf` | 29_第五章PPT | ⬜ 待读 |
| `35_第六章PPT-part1.pdf` | 35_第六章PPT-part1 | ⬜ 待读 |
| `36_第六章PPT-part2.pdf` | 36_第六章PPT-part2 | ⬜ 待读 |
| `Occupancy从入门到精通全栈课程.pdf` | Occupancy从入门到精通全栈课程 | ⬜ 待读 |

### 20230925-单目3D与单目BEV全栈教程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `26_第四章-单目BEV课件.pdf` | 26_第四章-单目BEV课件 | ⬜ 待读 |
| `32_第五章-Occupancy network课件.pdf` | 32_第五章-Occupancy network课件 | ⬜ 待读 |
| `单目3D与单目BEV全栈教程（视频+答疑）.pdf` | 单目3D与单目BEV全栈教程（视频+答疑） | ⬜ 待读 |

### 20230930-国内首个面向量产级的车道线感知全栈教程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1_第一章 车道线检测介绍PPT.pdf` | 1_第一章 车道线检测介绍PPT | ⬜ 待读 |
| `第一章 车道线检测介绍PPT.pdf` | 第一章 车道线检测介绍PPT | ⬜ 待读 |
| `12_第三章 相机模型与IPM PPT.pdf` | 12_第三章 相机模型与IPM PPT | ⬜ 待读 |
| `6_第二章 基于2D 图像的车道线检测PPT.pdf` | 6_第二章 基于2D 图像的车道线检测PPT | ⬜ 待读 |
| `16_第四章 BEV车道线PPT.pdf` | 16_第四章 BEV车道线PPT | ⬜ 待读 |
| `国内首个面向量产的车道线感知课程（视频+答疑）.pdf` | 国内首个面向量产的车道线感知课程（视频+答疑） | ⬜ 待读 |

### 20231101-点云3D目标检测理论实战教程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `点云3D目标检测理论实战教程（视频+答疑）.pdf` | 点云3D目标检测理论实战教程（视频+答疑） | ⬜ 待读 |

### 20231115-国内首门毫米波&4D毫米波雷达理论实战教程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `3_第一章 毫米波雷达基础PPT.pdf` | 3_第一章 毫米波雷达基础PPT | ⬜ 待读 |
| `16_第三章 毫米波雷达目标检测PPT.pdf` | 16_第三章 毫米波雷达目标检测PPT | ⬜ 待读 |
| `11_第二章 毫米波雷达标定及遮挡检测PPT.pdf` | 11_第二章 毫米波雷达标定及遮挡检测PPT | ⬜ 待读 |
| `28_第五章 4D毫米波雷达 PPT.pdf` | 28_第五章 4D毫米波雷达 PPT | ⬜ 待读 |
| `1_第六章 实战+大作业.pdf` | 1_第六章 实战+大作业 | ⬜ 待读 |
| `22_第四章 毫米波雷达目标跟踪PPT.pdf` | 22_第四章 毫米波雷达目标跟踪PPT | ⬜ 待读 |
| `国内首门毫米波&4D毫米波雷达理论实战教程(视频+答疑).pdf` | 国内首门毫米波&4D毫米波雷达理论实战教程(视频+答疑) | ⬜ 待读 |

### 20240528-Occupancy数据生成与模型实战教程（视频+答疑）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `001.OCC第一章 PPT.pdf` | 001.OCC第一章 PPT | ⬜ 待读 |
| `作业.pdf` | 作业 | ⬜ 待读 |
| `001.OCC第三章 PPT.pdf` | 001.OCC第三章 PPT | ⬜ 待读 |
| `001.OCC第二章 PPT.pdf` | 001.OCC第二章 PPT | ⬜ 待读 |
| `001.OCC第五章 PPT.pdf` | 001.OCC第五章 PPT | ⬜ 待读 |
| `001.OCC第六章 PPT.pdf` | 001.OCC第六章 PPT | ⬜ 待读 |
| `001.OCC第四章PPT.pdf` | 001.OCC第四章PPT | ⬜ 待读 |
| `002.OCC第四章-补充PPT.pdf` | 002.OCC第四章-补充PPT | ⬜ 待读 |
| `Occupancy数据生成与模型实战教程（视频+答疑）.pdf` | Occupancy数据生成与模型实战教程（视频+答疑） | ⬜ 待读 |

### 20240610-BEV模型部署全栈教程（3D检测+车道线+Occ）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `基于bev模型障碍物跟踪实战.pdf` | 基于bev模型障碍物跟踪实战 | ⬜ 待读 |
| `3.1-BEVLane常用算法详解.pdf` | 3.1-BEVLane常用算法详解 | ⬜ 待读 |
| `3.2-BEVLane训练实战.pdf` | 3.2-BEVLane训练实战 | ⬜ 待读 |
| `3.3 BEV车道线部署实战.pdf` | 3.3 BEV车道线部署实战 | ⬜ 待读 |
| `2.1-FastBEV算法详解.pdf` | 2.1-FastBEV算法详解 | ⬜ 待读 |
| `2.2-BEVFusion算法详解.pdf` | 2.2-BEVFusion算法详解 | ⬜ 待读 |
| `2.3.1-FastBEV配置介绍.pdf` | 2.3.1-FastBEV配置介绍 | ⬜ 待读 |
| `2.3.2-FastBEV训练实战.pdf` | 2.3.2-FastBEV训练实战 | ⬜ 待读 |
| `2.3.3 Fastbev部署实战.pdf` | 2.3.3 Fastbev部署实战 | ⬜ 待读 |
| `2.4.1-BEVFusion配置介绍.pdf` | 2.4.1-BEVFusion配置介绍 | ⬜ 待读 |
| `2.4.2-BEVFusion训练实战.pdf` | 2.4.2-BEVFusion训练实战 | ⬜ 待读 |
| `2.4.3 BEVFusion部署实战.pdf` | 2.4.3 BEVFusion部署实战 | ⬜ 待读 |
| `5.1 量化概念介绍.pdf` | 5.1 量化概念介绍 | ⬜ 待读 |
| `5.2 BEVFusion int8 量化实战.pdf` | 5.2 BEVFusion int8 量化实战 | ⬜ 待读 |
| `5.3 如何分享量化掉点问题.pdf` | 5.3 如何分享量化掉点问题 | ⬜ 待读 |
| `8.1-大作业-基于bev的lane-obj-occ多任务网络.pdf` | 8.1-大作业-基于bev的lane-obj-occ多任务网络 | ⬜ 待读 |
| `8.2-大作业-图像特征提取模型设计.pdf` | 8.2-大作业-图像特征提取模型设计 | ⬜ 待读 |
| `8.3-大作业-2d到3d特征转换模块设计.pdf` | 8.3-大作业-2d到3d特征转换模块设计 | ⬜ 待读 |
| `8.4-大作业-各任务检测头设计.pdf` | 8.4-大作业-各任务检测头设计 | ⬜ 待读 |
| `6.1 BEV算法标注常用方法介绍.pdf` | 6.1 BEV算法标注常用方法介绍 | ⬜ 待读 |
| `6.2.1 BEV障碍物自动化标注思考.pdf` | 6.2.1 BEV障碍物自动化标注思考 | ⬜ 待读 |
| `6.2.2 BEV车道线自动化标注思考.pdf` | 6.2.2 BEV车道线自动化标注思考 | ⬜ 待读 |
| `6.2.3 Occupancy自动化标注思考.pdf` | 6.2.3 Occupancy自动化标注思考 | ⬜ 待读 |
| `4.1-Occupancy算法详解.pdf` | 4.1-Occupancy算法详解 | ⬜ 待读 |
| `4.2-Occupancy训练配置说明.pdf` | 4.2-Occupancy训练配置说明 | ⬜ 待读 |
| `4.3-Occupancy训练实战.pdf` | 4.3-Occupancy训练实战 | ⬜ 待读 |
| `4.4 Occupancy 模型训练部署实战.pdf` | 4.4 Occupancy 模型训练部署实战 | ⬜ 待读 |
| `BEV模型部署全栈教程（3D检测+车道线+Occ）.pdf` | BEV模型部署全栈教程（3D检测+车道线+Occ） | ⬜ 待读 |

## 自驾·传感器标定与融合（0/29）


### 20230605-多传感器标定全栈系统学习教程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `多传感器标定全栈系统学习教程.pdf` | 多传感器标定全栈系统学习教程 | ⬜ 待读 |

### 20230605-毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `001.毫米波雷达介绍PPT.pdf` | 001.毫米波雷达介绍PPT | ⬜ 待读 |
| `009.毫米波雷达基础算法详解ppt.pdf` | 009.毫米波雷达基础算法详解ppt | ⬜ 待读 |
| `1.毫米波雷达介绍PPT.pdf` | 1.毫米波雷达介绍PPT | ⬜ 待读 |
| `1_毫米波雷达介绍PPT.pdf` | 1_毫米波雷达介绍PPT | ⬜ 待读 |
| `9_毫米波雷达基础算法详解ppt.pdf` | 9_毫米波雷达基础算法详解ppt | ⬜ 待读 |
| `016.基于深度学习的雷达点云目标检测ppt.pdf` | 016.基于深度学习的雷达点云目标检测ppt | ⬜ 待读 |
| `16_基于深度学习的雷达点云目标检测ppt.pdf` | 16_基于深度学习的雷达点云目标检测ppt | ⬜ 待读 |
| `021.毫米波雷达视觉融合的2D检测任务PPT.pdf` | 021.毫米波雷达视觉融合的2D检测任务PPT | ⬜ 待读 |
| `026.毫米波雷达视觉融合3D检测.pdf` | 026.毫米波雷达视觉融合3D检测 | ⬜ 待读 |
| `21_毫米波雷达视觉融合的2D检测任务PPT.pdf` | 21_毫米波雷达视觉融合的2D检测任务PPT | ⬜ 待读 |
| `037.课程第四章节实战PPT.pdf` | 037.课程第四章节实战PPT | ⬜ 待读 |
| `045.课程第五章节实战PPT.pdf` | 045.课程第五章节实战PPT | ⬜ 待读 |
| `多传感器融合：毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式）.pdf` | 多传感器融合：毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式） | ⬜ 待读 |

### 20230810-多传感器融合跟踪全栈教程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `多传感器融合跟踪全栈教程.pdf` | 多传感器融合跟踪全栈教程 | ⬜ 待读 |
| `001.第0节-课前导学PPT.pdf` | 001.第0节-课前导学PPT | ⬜ 待读 |
| `第0节-课前导学PPT.pdf` | 第0节-课前导学PPT | ⬜ 待读 |
| `003.第1节-自动驾驶中的融合跟踪PPT.pdf` | 003.第1节-自动驾驶中的融合跟踪PPT | ⬜ 待读 |
| `第1节-自动驾驶中的融合跟踪PPT.pdf` | 第1节-自动驾驶中的融合跟踪PPT | ⬜ 待读 |
| `008.第2节-目标跟踪中的状态估计PPT.pdf` | 008.第2节-目标跟踪中的状态估计PPT | ⬜ 待读 |
| `第2节-目标跟踪中的状态估计PPT.pdf` | 第2节-目标跟踪中的状态估计PPT | ⬜ 待读 |
| `016.第3节-目标跟踪中的数据关联PPT.pdf` | 016.第3节-目标跟踪中的数据关联PPT | ⬜ 待读 |
| `第3节-目标跟踪中的数据关联PPT.pdf` | 第3节-目标跟踪中的数据关联PPT | ⬜ 待读 |
| `024.第4节-目标跟踪中的轨迹管理PPT.pdf` | 024.第4节-目标跟踪中的轨迹管理PPT | ⬜ 待读 |
| `第4节-目标跟踪中的轨迹管理PPT.pdf` | 第4节-目标跟踪中的轨迹管理PPT | ⬜ 待读 |
| `030.第5节-基于单传感器的多目标跟踪PPT.pdf` | 030.第5节-基于单传感器的多目标跟踪PPT | ⬜ 待读 |
| `第5节-基于单传感器的多目标跟踪.pdf` | 第5节-基于单传感器的多目标跟踪 | ⬜ 待读 |
| `037.第6节-基于多传感器后融合的多目标跟踪.pdf` | 037.第6节-基于多传感器后融合的多目标跟踪 | ⬜ 待读 |

### 20240415-面向工程和量产级的相机标定与实战教程（就业班）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `面向工程和量产级的相机标定与实战教程（视频+答疑）.pdf` | 面向工程和量产级的相机标定与实战教程（视频+答疑） | ⬜ 待读 |

## 自驾·3D场景重建（0/35）


### 20250128-面向科研落地的3DGS全栈实战教程（视频+答疑）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第一章课件.pdf` | 第一章课件 | ⬜ 待读 |
| `第二章补充文档.pdf` | 第二章补充文档 | ⬜ 待读 |
| `3_2 Mip-Splatting.pdf` | 3_2 Mip-Splatting | ⬜ 待读 |
| `3_3 稀疏视角渲染-PixelSplat.pdf` | 3_3 稀疏视角渲染-PixelSplat | ⬜ 待读 |
| `3_4 实战-Mip-Splatting.pdf` | 3_4 实战-Mip-Splatting | ⬜ 待读 |
| `第三章补充课件.pdf` | 第三章补充课件 | ⬜ 待读 |
| `第七章课件.pdf` | 第七章课件 | ⬜ 待读 |
| `5.1 表面重建开山之作-2DGS.pdf` | 5.1 表面重建开山之作-2DGS | ⬜ 待读 |
| `5_2 PGSR.pdf` | 5_2 PGSR | ⬜ 待读 |
| `第八章：升学和求职.pdf` | 第八章：升学和求职 | ⬜ 待读 |
| `6.1 DrivingGaussian.pdf` | 6.1 DrivingGaussian | ⬜ 待读 |
| `6.2 Street Gaussians.pdf` | 6.2 Street Gaussians | ⬜ 待读 |
| `6.3 DESIRE-GS.pdf` | 6.3 DESIRE-GS | ⬜ 待读 |
| `6.4 StreetGaussian实战.pdf` | 6.4 StreetGaussian实战 | ⬜ 待读 |
| `4.1 动态场景重建开山之作-4DGS.pdf` | 4.1 动态场景重建开山之作-4DGS | ⬜ 待读 |
| `实战：Deformable GS.pdf` | 实战：Deformable GS | ⬜ 待读 |
| `面向科研&落地的3DGS全栈实战教程（视频+答疑）.pdf` | 面向科研&落地的3DGS全栈实战教程（视频+答疑） | ⬜ 待读 |

### 20251201-3DGS理论与算法实战教程（视频+答疑）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `CH1 3DGS 的技术背景.pdf` | CH1 3DGS 的技术背景 | ⬜ 待读 |
| `CH1-workshop 使用gsplat 重建3DGS场景.pdf` | CH1-workshop 使用gsplat 重建3DGS场景 | ⬜ 待读 |
| `CH2-1 3DGS.pdf` | CH2-1 3DGS | ⬜ 待读 |
| `2D Gaussian Splatting.pdf` | 2D Gaussian Splatting | ⬜ 待读 |
| `3DGRT.pdf` | 3DGRT | ⬜ 待读 |
| `3DGUT.pdf` | 3DGUT | ⬜ 待读 |
| `AnySplat.pdf` | AnySplat | ⬜ 待读 |
| `Deformable 3D Gaussians.pdf` | Deformable 3D Gaussians | ⬜ 待读 |
| `Fisheye-GS.pdf` | Fisheye-GS | ⬜ 待读 |
| `Hierarchy UGP.pdf` | Hierarchy UGP | ⬜ 待读 |
| `MILo.pdf` | MILo | ⬜ 待读 |
| `OmniRe.pdf` | OmniRe | ⬜ 待读 |
| `PVG.pdf` | PVG | ⬜ 待读 |
| `Street Gaussians.pdf` | Street Gaussians | ⬜ 待读 |
| `SuGaR.pdf` | SuGaR | ⬜ 待读 |
| `UGP.pdf` | UGP | ⬜ 待读 |
| `WorldSplat.pdf` | WorldSplat | ⬜ 待读 |
| `3DGS理论与算法实战教程（视频+答疑）.pdf` | 3DGS理论与算法实战教程（视频+答疑） | ⬜ 待读 |

## 自驾·仿真开发（0/8）


### 20240301-Carla-Autoware联合仿真实战

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Carla-Autoware联合仿真实战（视频+答疑）.pdf` | Carla-Autoware联合仿真实战（视频+答疑） | ⬜ 待读 |
| `10_第二章文档.pdf` | 10_第二章文档 | ⬜ 待读 |
| `24_第三章课件.pdf` | 24_第三章课件 | ⬜ 待读 |
| `第六章.pdf` | 第六章 | ⬜ 待读 |

### 20241101-国内首个面向工业级的Carla仿真项目小班课（视频+答疑）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Carla课程第一章.pdf` | Carla课程第一章 | ⬜ 待读 |
| `Carla课程第二章.pdf` | Carla课程第二章 | ⬜ 待读 |
| `Carla课程第三章.pdf` | Carla课程第三章 | ⬜ 待读 |
| `国内首个面向工业级的Carla仿真项目小班课（视频+答疑）.pdf` | 国内首个面向工业级的Carla仿真项目小班课（视频+答疑） | ⬜ 待读 |

## 自驾·4D标注与数据闭环（0/9）


### 20250412-自动驾驶4D标注算法就业小班

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第一章：4D标注基础介绍.pdf` | 第一章：4D标注基础介绍 | ⬜ 待读 |
| `数据质检.pdf` | 数据质检 | ⬜ 待读 |
| `第二课（点云3D目标检测）.pdf` | 第二课（点云3D目标检测） | ⬜ 待读 |
| `第四章课件.pdf` | 第四章课件 | ⬜ 待读 |
| `第五章课件.pdf` | 第五章课件 | ⬜ 待读 |
| `第六章课件.pdf` | 第六章课件 | ⬜ 待读 |
| `第七章-数据闭环专题.pdf` | 第七章-数据闭环专题 | ⬜ 待读 |
| `第八章补充课件.pdf` | 第八章补充课件 | ⬜ 待读 |
| `自动驾驶4D标注算法就业小班课（视频+答疑）.pdf` | 自动驾驶4D标注算法就业小班课（视频+答疑） | ⬜ 待读 |

## 自驾·产品与开发（0/19）


### 20250110-自动驾驶产品经理全栈教程（视频+答疑）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `001.第十章PPT.pdf` | 001.第十章PPT | ⬜ 待读 |
| `004.11-13章 PPT.pdf` | 004.11-13章 PPT | ⬜ 待读 |
| `001.专题一（1~3章）PPT.pdf` | 001.专题一（1~3章）PPT | ⬜ 待读 |
| `001.第4章场景体系PPT.pdf` | 001.第4章场景体系PPT | ⬜ 待读 |
| `001.第5章 功能体系PPT.pdf` | 001.第5章 功能体系PPT | ⬜ 待读 |
| `001.第6章 人机交互体系 PPT.pdf` | 001.第6章 人机交互体系 PPT | ⬜ 待读 |
| `001.第七章PPT.pdf` | 001.第七章PPT | ⬜ 待读 |
| `001.第八章PPT.pdf` | 001.第八章PPT | ⬜ 待读 |
| `001.第九章PPT.pdf` | 001.第九章PPT | ⬜ 待读 |
| `自动驾驶产品经理全栈教程（视频+答疑）.pdf` | 自动驾驶产品经理全栈教程（视频+答疑） | ⬜ 待读 |

### 20250930-自动驾驶与C++实战训练营（视频+答疑）第二期-OK

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `自动驾驶与C++实战训练营（视频+答疑）第二期.pdf` | 自动驾驶与C++实战训练营（视频+答疑）第二期 | ⬜ 待读 |

### 20250930-面向自动驾驶的C++实战教程-OK

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `面向自动驾驶的C++实战_第1章.pdf` | 面向自动驾驶的C++实战_第1章 | ⬜ 待读 |
| `面向自动驾驶的C++实战_第2章PPT.pdf` | 面向自动驾驶的C++实战_第2章PPT | ⬜ 待读 |
| `面向自动驾驶的C++实战_第3章PPT.pdf` | 面向自动驾驶的C++实战_第3章PPT | ⬜ 待读 |
| `面向自动驾驶的C++实战_第4章.pdf` | 面向自动驾驶的C++实战_第4章 | ⬜ 待读 |
| `面向自动驾驶的C++实战_第5章.pdf` | 面向自动驾驶的C++实战_第5章 | ⬜ 待读 |
| `面向自动驾驶的C++实战_第6章.pdf` | 面向自动驾驶的C++实战_第6章 | ⬜ 待读 |
| `面向自动驾驶的C++实战_第7章.pdf` | 面向自动驾驶的C++实战_第7章 | ⬜ 待读 |
| `面向自动驾驶的C++实战_第8章.pdf` | 面向自动驾驶的C++实战_第8章 | ⬜ 待读 |

## 自驾·论文带读（0/18）


### 20230930-NeRF与自动驾驶论文带读课程（视频+答疑）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `NeRF与自动驾驶论文带读课程（视频+答疑）.pdf` | NeRF与自动驾驶论文带读课程（视频+答疑） | ⬜ 待读 |

### 20231105-轨迹预测论文带读课程（视频+答疑）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `轨迹预测论文带读课程（视频+答疑）.pdf` | 轨迹预测论文带读课程（视频+答疑） | ⬜ 待读 |

### 20231220-国内首个大模型与自动驾驶应用论文带读教程（视频+答疑）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `国内首个大模型与自动驾驶应用论文带读教程（视频+答疑）.pdf` | 国内首个大模型与自动驾驶应用论文带读教程（视频+答疑） | ⬜ 待读 |

### 20240115-世界模型与自动驾驶论文带读课程（视频+答疑）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `001.第一讲课件.pdf` | 001.第一讲课件 | ⬜ 待读 |
| `003.第二讲课件.pdf` | 003.第二讲课件 | ⬜ 待读 |
| `005.第三讲课件.pdf` | 005.第三讲课件 | ⬜ 待读 |
| `007.第四讲课件.pdf` | 007.第四讲课件 | ⬜ 待读 |
| `010.第五讲课件.pdf` | 010.第五讲课件 | ⬜ 待读 |
| `011.第六讲课件.pdf` | 011.第六讲课件 | ⬜ 待读 |
| `013.第七讲课件.pdf` | 013.第七讲课件 | ⬜ 待读 |
| `015.第八讲课件.pdf` | 015.第八讲课件 | ⬜ 待读 |
| `017.第九讲课件.pdf` | 017.第九讲课件 | ⬜ 待读 |
| `019.第十讲课件.pdf` | 019.第十讲课件 | ⬜ 待读 |
| `021.第十一讲课件.pdf` | 021.第十一讲课件 | ⬜ 待读 |
| `世界模型与自动驾驶论文带读课程（视频+答疑）.pdf` | 世界模型与自动驾驶论文带读课程（视频+答疑） | ⬜ 待读 |

### 20240120-在线高精地图与自动驾驶论文带读

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1_第一章：在线高精地图介绍PPT.pdf` | 1_第一章：在线高精地图介绍PPT | ⬜ 待读 |
| `在线高精地图与自动驾驶论文带读（视频+答疑）.pdf` | 在线高精地图与自动驾驶论文带读（视频+答疑） | ⬜ 待读 |

### 20240422-端到端自动驾驶论文带读课程（视频+答疑）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `端到端自动驾驶论文带读课程（视频+答疑）.pdf` | 端到端自动驾驶论文带读课程（视频+答疑） | ⬜ 待读 |

## 端到端与 VLA 自驾（0/83）


### 20240825-首个面向工业级的端到端算法与实战教程-OK

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `首个面向工业级的端到端算法与实战教程.pdf` | 首个面向工业级的端到端算法与实战教程 | ⬜ 待读 |
| `一，端到端算法介绍.pdf` | 一，端到端算法介绍 | ⬜ 待读 |
| `三，完全端到端 （上）.pdf` | 三，完全端到端 （上） | ⬜ 待读 |
| `二，端到端基本模块.pdf` | 二，端到端基本模块 | ⬜ 待读 |

### 20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `01 第一章、多模态大模型算法介绍.pdf` | 01 第一章、多模态大模型算法介绍 | ⬜ 待读 |
| `10 多模态大模型的基础模块.pdf` | 10 多模态大模型的基础模块 | ⬜ 待读 |
| `18 3.1_Video-LLaVA.pdf` | 18 3.1_Video-LLaVA | ⬜ 待读 |
| `20 3.2_Qwen2-VL.pdf` | 20 3.2_Qwen2-VL | ⬜ 待读 |
| `22 3.3_X-InstructBLIP.pdf` | 22 3.3_X-InstructBLIP | ⬜ 待读 |
| `24 3.4_MiniCPM-V.pdf` | 24 3.4_MiniCPM-V | ⬜ 待读 |
| `26 3.5_Florence2代码实战.pdf` | 26 3.5_Florence2代码实战 | ⬜ 待读 |
| `29 3.6_本章总结.pdf` | 29 3.6_本章总结 | ⬜ 待读 |
| `31 4.1_LoRA.pdf` | 31 4.1_LoRA | ⬜ 待读 |
| `33 4.2_QLoRA.pdf` | 33 4.2_QLoRA | ⬜ 待读 |
| `35 4.3_LLaMA-Adapter-V1V2.pdf` | 35 4.3_LLaMA-Adapter-V1V2 | ⬜ 待读 |
| `37 4.4_PPO.pdf` | 37 4.4_PPO | ⬜ 待读 |
| `39 4.5_DPO代码实战.pdf` | 39 4.5_DPO代码实战 | ⬜ 待读 |
| `41 4.6_KTO.pdf` | 41 4.6_KTO | ⬜ 待读 |
| `43 4.7_本章总结.pdf` | 43 4.7_本章总结 | ⬜ 待读 |
| `45 5.1_DriveGPT4.pdf` | 45 5.1_DriveGPT4 | ⬜ 待读 |
| `47 5.2_DriveLM代码实战.pdf` | 47 5.2_DriveLM代码实战 | ⬜ 待读 |
| `49 5.3_ELM.pdf` | 49 5.3_ELM | ⬜ 待读 |
| `51 5.4_DriveVLM.pdf` | 51 5.4_DriveVLM | ⬜ 待读 |
| `53 5.5_OmniDrive.pdf` | 53 5.5_OmniDrive | ⬜ 待读 |
| `55 5.6_本章总结.pdf` | 55 5.6_本章总结 | ⬜ 待读 |
| `57 多模态大模型求职攻略.pdf` | 57 多模态大模型求职攻略 | ⬜ 待读 |
| `多模态大模型与自动驾驶实战课程（视频+答疑）.pdf` | 多模态大模型与自动驾驶实战课程（视频+答疑） | ⬜ 待读 |

### 20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1.0-第一章课件.pdf` | 1.0-第一章课件 | ⬜ 待读 |
| `2.1-大语言模型.pdf` | 2.1-大语言模型 | ⬜ 待读 |
| `2.2-BEV感知.pdf` | 2.2-BEV感知 | ⬜ 待读 |
| `2.3-扩散模型.pdf` | 2.3-扩散模型 | ⬜ 待读 |
| `2.4-强化学习.pdf` | 2.4-强化学习 | ⬜ 待读 |
| `2.5-DeepSeek.pdf` | 2.5-DeepSeek | ⬜ 待读 |
| `3.1-两段式端到端.pdf` | 3.1-两段式端到端 | ⬜ 待读 |
| `3.2-Carplanner.pdf` | 3.2-Carplanner | ⬜ 待读 |
| `3.3-Plan-R1.pdf` | 3.3-Plan-R1 | ⬜ 待读 |
| `4.1前言.pdf` | 4.1前言 | ⬜ 待读 |
| `4.2 基于感知的一段式端到端.pdf` | 4.2 基于感知的一段式端到端 | ⬜ 待读 |
| `4.3 基于世界模型的一段式端到端.pdf` | 4.3 基于世界模型的一段式端到端 | ⬜ 待读 |
| `4.4 基于扩散模型的一段式端到端.pdf` | 4.4 基于扩散模型的一段式端到端 | ⬜ 待读 |
| `4.5 基于VLA的一段式端到端.pdf` | 4.5 基于VLA的一段式端到端 | ⬜ 待读 |
| `5.0-作业.pdf` | 5.0-作业 | ⬜ 待读 |
| `DiffE2E.pdf` | DiffE2E | ⬜ 待读 |
| `Diffusion Planner.pdf` | Diffusion Planner | ⬜ 待读 |
| `DiffusionDrive.pdf` | DiffusionDrive | ⬜ 待读 |
| `ORION.pdf` | ORION | ⬜ 待读 |
| `OccLLaMA.pdf` | OccLLaMA | ⬜ 待读 |
| `OpenDriveVLA.pdf` | OpenDriveVLA | ⬜ 待读 |
| `PARA-Drive.pdf` | PARA-Drive | ⬜ 待读 |
| `ReCogDrive.pdf` | ReCogDrive | ⬜ 待读 |
| `VAD.pdf` | VAD | ⬜ 待读 |
| `VADv2.pdf` | VADv2 | ⬜ 待读 |
| `端到端与VLA自动驾驶小班课（视频+答疑）.pdf` | 端到端与VLA自动驾驶小班课（视频+答疑） | ⬜ 待读 |

### 20251020-自动驾驶VLA与大模型实战课程-OK

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `自动驾驶VLA与大模型实战课程.pdf` | 自动驾驶VLA与大模型实战课程 | ⬜ 待读 |
| `第一章课件.pdf` | 第一章课件 | ⬜ 待读 |
| `第二章课件.pdf` | 第二章课件 | ⬜ 待读 |
| `自动驾驶VLA课程-Sec3_1_DriveGPT4.pdf` | 自动驾驶VLA课程-Sec3_1_DriveGPT4 | ⬜ 待读 |
| `自动驾驶VLA课程-Sec3_2_TS-VLM.pdf` | 自动驾驶VLA课程-Sec3_2_TS-VLM | ⬜ 待读 |
| `自动驾驶VLA课程-Sec3_4_Senna.pdf` | 自动驾驶VLA课程-Sec3_4_Senna | ⬜ 待读 |
| `自动驾驶VLA课程-Sec3_DynRsl-VLM.pdf` | 自动驾驶VLA课程-Sec3_DynRsl-VLM | ⬜ 待读 |
| `自动驾驶VLA课程-Sec3_前言.pdf` | 自动驾驶VLA课程-Sec3_前言 | ⬜ 待读 |
| `自动驾驶VLA课程-Sec4_1_opendrivevla.pdf` | 自动驾驶VLA课程-Sec4_1_opendrivevla | ⬜ 待读 |
| `自动驾驶VLA课程-Sec4_2_drivemoe.pdf` | 自动驾驶VLA课程-Sec4_2_drivemoe | ⬜ 待读 |
| `自动驾驶VLA课程-Sec4_3_DiffVLA.pdf` | 自动驾驶VLA课程-Sec4_3_DiffVLA | ⬜ 待读 |
| `自动驾驶VLA课程-Sec4_4_s4driver.pdf` | 自动驾驶VLA课程-Sec4_4_s4driver | ⬜ 待读 |
| `自动驾驶VLA课程-Sec5_1_ORION.pdf` | 自动驾驶VLA课程-Sec5_1_ORION | ⬜ 待读 |
| `自动驾驶VLA课程-Sec5_2_FSDrive.pdf` | 自动驾驶VLA课程-Sec5_2_FSDrive | ⬜ 待读 |

### 20251130-面向量产的端到端实战小班课（视频+答疑）-OK

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `三、一段式端到端算法介绍.pdf` | 三、一段式端到端算法介绍 | ⬜ 待读 |
| `二、两段式端到端.pdf` | 二、两段式端到端 | ⬜ 待读 |
| `五、强化学习算法介绍.pdf` | 五、强化学习算法介绍 | ⬜ 待读 |
| `第一章课件.pdf` | 第一章课件 | ⬜ 待读 |
| `第四章课件.pdf` | 第四章课件 | ⬜ 待读 |
| `面向量产的端到端实战小班课（视频+答疑）.pdf` | 面向量产的端到端实战小班课（视频+答疑） | ⬜ 待读 |

### 20260101-世界模型与自动驾驶小班课（视频+答疑）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `世界模型与自动驾驶小班课（视频+答疑）.pdf` | 世界模型与自动驾驶小班课（视频+答疑） | ⬜ 待读 |
| `一、世界模型概述.pdf` | 一、世界模型概述 | ⬜ 待读 |
| `2.0-世界模型基础概述.pdf` | 2.0-世界模型基础概述 | ⬜ 待读 |
| `2.1-大语言模型-transformer.pdf` | 2.1-大语言模型-transformer | ⬜ 待读 |
| `2.1-大语言模型-vit-clip-llava.pdf` | 2.1-大语言模型-vit-clip-llava | ⬜ 待读 |
| `2.2-BEV感知.pdf` | 2.2-BEV感知 | ⬜ 待读 |
| `2.3-扩散模型.pdf` | 2.3-扩散模型 | ⬜ 待读 |
| `2.4-NeRF_3DGS.pdf` | 2.4-NeRF_3DGS | ⬜ 待读 |
| `2.5-生成方法串讲.pdf` | 2.5-生成方法串讲 | ⬜ 待读 |
| `六、世界模型岗位专题.pdf` | 六、世界模型岗位专题 | ⬜ 待读 |

## 具身·算法与实战（0/24）


### 21.自动驾驶之心具身智能算法与实战

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `基于视觉通用抓取综述.pdf` | 基于视觉通用抓取综述 | ⬜ 待读 |
| `6D位姿估计.pdf` | 6D位姿估计 | ⬜ 待读 |
| `通用操作实战.pdf` | 通用操作实战 | ⬜ 待读 |
| `具身智能课程基础(learning).pdf` | 具身智能课程基础(learning) | ⬜ 待读 |
| `基于视觉通用抓取综述.pdf` | 基于视觉通用抓取综述 | ⬜ 待读 |
| `机器人基础——硬件组成及电机驱动.pdf` | 机器人基础——硬件组成及电机驱动 | ⬜ 待读 |
| `机器人基础——坐标系与位姿变换.pdf` | 机器人基础——坐标系与位姿变换 | ⬜ 待读 |
| `机器人轨迹规划.pdf` | 机器人轨迹规划 | ⬜ 待读 |
| `2D图像分割.pdf` | 2D图像分割 | ⬜ 待读 |
| `6D位姿估计.pdf` | 6D位姿估计 | ⬜ 待读 |
| `手眼标定.pdf` | 手眼标定 | ⬜ 待读 |
| `2D平面抓取.pdf` | 2D平面抓取 | ⬜ 待读 |
| `Open-TeleVision 遥操方案分析.pdf` | Open-TeleVision 遥操方案分析 | ⬜ 待读 |
| `Open-TeleVision 遥操源码复现与模型训练.pdf` | Open-TeleVision 遥操源码复现与模型训练 | ⬜ 待读 |
| `遥操作介绍.pdf` | 遥操作介绍 | ⬜ 待读 |
| `遥操作课程-完结.pdf` | 遥操作课程-完结 | ⬜ 待读 |
| `具身操作综述.pdf` | 具身操作综述 | ⬜ 待读 |
| `ACT数据采集.pdf` | ACT数据采集 | ⬜ 待读 |
| `Humanplus原理.pdf` | Humanplus原理 | ⬜ 待读 |
| `diffusion policy原理.pdf` | diffusion policy原理 | ⬜ 待读 |
| `RT原理.pdf` | RT原理 | ⬜ 待读 |
| `RT原理.pdf` | RT原理 | ⬜ 待读 |
| `ACT算法原理.pdf` | ACT算法原理 | ⬜ 待读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `具身智能算法与实战课程.pdf` | 具身智能算法与实战课程 | ⬜ 待读 |

## 具身·VLA 教程（0/19）


### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `具身智能VLA算法与实战教程（视频+答疑）.pdf` | 具身智能VLA算法与实战教程（视频+答疑） | ⬜ 待读 |

### 自动驾驶之心具身智能VLA算法与实战课程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `VLA Project.pdf` | VLA Project | ⬜ 待读 |
| `1.0 第一章 VLA基础介绍.pdf` | 1.0 第一章 VLA基础介绍 | ⬜ 待读 |
| `2.1&2.2.pdf` | 2.1&2.2 | ⬜ 待读 |
| `2.3.pdf` | 2.3 | ⬜ 待读 |
| `2.4.pdf` | 2.4 | ⬜ 待读 |
| `2.5 RT-2&OpenVLA算法详解.pdf` | 2.5 RT-2&OpenVLA算法详解 | ⬜ 待读 |
| `2.6 MDT算法详解.pdf` | 2.6 MDT算法详解 | ⬜ 待读 |
| `2.7 RDT算法详解.pdf` | 2.7 RDT算法详解 | ⬜ 待读 |
| `3.1&3.2.pdf` | 3.1&3.2 | ⬜ 待读 |
| `3.3 Robodreamer算法详解.pdf` | 3.3 Robodreamer算法详解 | ⬜ 待读 |
| `3.4 LAPA.pdf` | 3.4 LAPA | ⬜ 待读 |
| `4.1&4.2 .pdf` | 4.1&4.2  | ⬜ 待读 |
| `4.3 Robodual算法详解.pdf` | 4.3 Robodual算法详解 | ⬜ 待读 |
| `4.4 Pi0-CogACT算法详解.pdf` | 4.4 Pi0-CogACT算法详解 | ⬜ 待读 |
| `5.1 VLA其他重要需求.pdf` | 5.1 VLA其他重要需求 | ⬜ 待读 |
| `5.2 3DDA算法详解.pdf` | 5.2 3DDA算法详解 | ⬜ 待读 |
| `5.3 Octo算法详解.pdf` | 5.3 Octo算法详解 | ⬜ 待读 |
| `5.4 ATM算法详解.pdf` | 5.4 ATM算法详解 | ⬜ 待读 |

## 具身·VLA+RL（0/21）


### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `VLA+RL算法与实战课程（一年期）.pdf` | VLA+RL算法与实战课程（一年期） | ⬜ 待读 |

### 课程PPT

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1.1 VLA模型概述bak.pdf` | 1.1 VLA模型概述bak | ⬜ 待读 |
| `1.2 VLA训练范式-模仿学习30min.pdf` | 1.2 VLA训练范式-模仿学习30min | ⬜ 待读 |
| `1.3 强化学习算法基础 30min.pdf` | 1.3 强化学习算法基础 30min | ⬜ 待读 |
| `1.4 VLA训练范式-强化学习 40min.pdf` | 1.4 VLA训练范式-强化学习 40min | ⬜ 待读 |
| `2.1 模拟数据集与基准-40min.pdf` | 2.1 模拟数据集与基准-40min | ⬜ 待读 |
| `2.2 真实世界数据集与基准-30min.pdf` | 2.2 真实世界数据集与基准-30min | ⬜ 待读 |
| `2.3 评估指标-20min.pdf` | 2.3 评估指标-20min | ⬜ 待读 |
| `3.1 VLA动作建模与RL优化.pdf` | 3.1 VLA动作建模与RL优化 | ⬜ 待读 |
| `3.2.奖励信号设计与优化.pdf` | 3.2.奖励信号设计与优化 | ⬜ 待读 |
| `3.2.奖励信号设计与优化（代码实战）.pdf` | 3.2.奖励信号设计与优化（代码实战） | ⬜ 待读 |
| `3.3 过度建模.pdf` | 3.3 过度建模 | ⬜ 待读 |
| `4.1 online RL+vla代码实战.pdf` | 4.1 online RL+vla代码实战 | ⬜ 待读 |
| `4.1.在线强化学习.pdf` | 4.1.在线强化学习 | ⬜ 待读 |
| `4.2 离线RL-VLA.pdf` | 4.2 离线RL-VLA | ⬜ 待读 |
| `4.3 测试时VLA-RL.pdf` | 4.3 测试时VLA-RL | ⬜ 待读 |
| `5 物理世界强化学习.pdf` | 5 物理世界强化学习 | ⬜ 待读 |
| `6 RL-VLA未来方向.pdf` | 6 RL-VLA未来方向 | ⬜ 待读 |

### 课程配套资料

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `sarm_subtask_annotation_code_explained_zh.md` | SARM 标注脚本代码详解（中文） | ⬜ 待读 |
| `sarm_train_dual_code_explained_zh.md` | SARM 训练命令（dual 模式）代码详解（中文） | ⬜ 待读 |
| `flow_sde_vs_flow_noise.md` | Flow SDE 与 Flow Noise 代码详解 | ⬜ 待读 |

## 具身·Diffusion Policy（0/20）


### Diffusion Policy算法与实战教程

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Diffusion Policy算法与实战教程（视频课）.pdf` | Diffusion Policy算法与实战教程（视频课） | ⬜ 待读 |
| `1.1 扩散策略基础介绍.pdf` | 1.1 扩散策略基础介绍 | ⬜ 待读 |
| `1.2 扩散模型走向具身（一).pdf` | 1.2 扩散模型走向具身（一) | ⬜ 待读 |
| `1.2 扩散模型走向具身（二).pdf` | 1.2 扩散模型走向具身（二) | ⬜ 待读 |
| `3-1.pdf` | 3-1 | ⬜ 待读 |
| `3-2.pdf` | 3-2 | ⬜ 待读 |
| `3-3.pdf` | 3-3 | ⬜ 待读 |
| `3-4.pdf` | 3-4 | ⬜ 待读 |
| `2.1 Diffuser与Decision Diffuser.pdf` | 2.1 Diffuser与Decision Diffuser | ⬜ 待读 |
| `2.2 扩散策略生成数据自进化.pdf` | 2.2 扩散策略生成数据自进化 | ⬜ 待读 |
| `2.3 轻量化Diffuser.pdf` | 2.3 轻量化Diffuser | ⬜ 待读 |
| `2.4 从状态扩散策略到以图片作为状态的扩散策略.pdf` | 2.4 从状态扩散策略到以图片作为状态的扩散策略 | ⬜ 待读 |
| `5-1.pdf` | 5-1 | ⬜ 待读 |
| `5-4.pdf` | 5-4 | ⬜ 待读 |
| `6-大作业.pdf` | 6-大作业 | ⬜ 待读 |
| `4-1.pdf` | 4-1 | ⬜ 待读 |
| `4-2.pdf` | 4-2 | ⬜ 待读 |
| `4-3.pdf` | 4-3 | ⬜ 待读 |
| `4-4.pdf` | 4-4 | ⬜ 待读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `Diffusion Policy算法与实战教程（视频课）.pdf` | Diffusion Policy算法与实战教程（视频课） | ⬜ 待读 |

## 具身·视觉语言导航 VLN（0/12）


### 第1章. VLN基础介绍 (2小节)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1_VLN基础介绍.pdf` | 1_VLN基础介绍 | ⬜ 待读 |

### 第2章. VLN基准与仿真环境(3小节)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `2_基准介绍和仿真.pdf` | 2_基准介绍和仿真 | ⬜ 待读 |

### 第3章. 三隐式端到端VLN(9小节)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `3.1_概述.pdf` | 3.1_概述 | ⬜ 待读 |
| `3.2_端到端基础方法.pdf` | 3.2_端到端基础方法 | ⬜ 待读 |
| `3.3_预训练模型.pdf` | 3.3_预训练模型 | ⬜ 待读 |

### 第4章. 显示端到端VLN(10小节)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `4.1-4.2_显示端到端VLN.pdf` | 4.1-4.2_显示端到端VLN | ⬜ 待读 |
| `4.第四章课件.pdf` | 4.第四章课件 | ⬜ 待读 |

### 第5章 . VLN中的数据增强(3小节)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `5. VLN中的数据策略.pdf` | 5. VLN中的数据策略 | ⬜ 待读 |

### 第6章. 物体导航(4小节)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `6. 目标导航.pdf` | 6. 目标导航 | ⬜ 待读 |

### 第7章. VLN大作业 (3小节)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `7. VLN-CE.pdf` | 7. VLN-CE | ⬜ 待读 |

### 第8章.大作业讲解 (2小节)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `8.+VLN+大作业.pdf` | 8.+VLN+大作业 | ⬜ 待读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `视觉语言导航！VLN算法与实战课程（视频+答疑）.pdf` | 视觉语言导航！VLN算法与实战课程（视频+答疑） | ⬜ 待读 |

## 具身·数采与遥操（0/7）


### 一、遥操作概述与基础

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `机器人遥操作技术与实践_第一章.pdf` | 机器人遥操作技术与实践_第一章 | ⬜ 待读 |

### 三、关节同构遥操作

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `机器人遥操作技术与实践_第三章.pdf` | 机器人遥操作技术与实践_第三章 | ⬜ 待读 |

### 二、夹爪遥操算法调试：MuJoCo仿真环境

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `机器人遥操作技术与实践_第二章.pdf` | 机器人遥操作技术与实践_第二章 | ⬜ 待读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `具身数采与遥操算法全栈课程（课程+答疑）一年期.pdf` | 具身数采与遥操算法全栈课程（课程+答疑）一年期 | ⬜ 待读 |
| `机器人遥操作技术与实践_第五章.pdf` | 机器人遥操作技术与实践_第五章 | ⬜ 待读 |
| `机器人遥操作技术与实践_第六章.pdf` | 机器人遥操作技术与实践_第六章 | ⬜ 待读 |
| `机器人遥操作技术与实践_第四章_new.pdf` | 机器人遥操作技术与实践_第四章_new | ⬜ 待读 |

## 具身·世界模型（0/6）


### 三、世界模型作为数据引擎

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第三章_笔记.pdf` | 第三章_笔记 | ⬜ 待读 |

### 二、具身智能体的序列决策

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第二章课件.pdf` | 第二章课件 | ⬜ 待读 |

### 五、具身世界模型的前沿和挑战

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第五章_笔记.pdf` | 第五章_笔记 | ⬜ 待读 |

### 六、大作业：世界模型用于推理规划

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `大作业.pdf` | 大作业 | ⬜ 待读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `具身世界模型算法与实战教程.pdf` | 具身世界模型算法与实战教程 | ⬜ 待读 |

### 四、世界模型用于推理规划

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第四章_笔记.pdf` | 第四章_笔记 | ⬜ 待读 |

## 机器人·抓取与操作（0/23）


### ppt汇总

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L2-1 经典的规划方法.pdf` | L2-1 经典的规划方法 | ⬜ 待读 |
| `L2-2 控制算法介绍.pdf` | L2-2 控制算法介绍 | ⬜ 待读 |
| `L2-3 操作与抓取算法.pdf` | L2-3 操作与抓取算法 | ⬜ 待读 |
| `L3 sec3 位姿估计.pdf` | L3 sec3 位姿估计 | ⬜ 待读 |
| `L3-2神经网络，2D和3D图像处理.pdf` | L3-2神经网络，2D和3D图像处理 | ⬜ 待读 |
| `L4 sec1 2D Grasping (1).pdf` | L4 sec1 2D Grasping (1) | ⬜ 待读 |
| `L4 sec1 2D Grasping.pdf` | L4 sec1 2D Grasping | ⬜ 待读 |
| `L4 sec2 6DoF Grasping.pdf` | L4 sec2 6DoF Grasping | ⬜ 待读 |
| `L4-3Other Applications.pdf` | L4-3Other Applications | ⬜ 待读 |
| `L5 sec3-4-5 inverse RL and generative IL.pdf` | L5 sec3-4-5 inverse RL and generative IL | ⬜ 待读 |
| `L5-2 interactive IL.pdf` | L5-2 interactive IL | ⬜ 待读 |
| `L6 sec1 强化学习简介.pdf` | L6 sec1 强化学习简介 | ⬜ 待读 |
| `L6 sec2 Q learning.pdf` | L6 sec2 Q learning | ⬜ 待读 |
| `L6-3Policy Learning.pdf` | L6-3Policy Learning | ⬜ 待读 |
| `L6-4 Actor-Critic.pdf` | L6-4 Actor-Critic | ⬜ 待读 |
| `L6-5inverse and offline RL.pdf` | L6-5inverse and offline RL | ⬜ 待读 |
| `L7 sec1 Transformers and Generative Model(1).pdf` | L7 sec1 Transformers and Generative Model(1) | ⬜ 待读 |
| `机器人抓取与操作介绍.pdf` | 机器人抓取与操作介绍 | ⬜ 待读 |
| `机器人视觉方法.pdf` | 机器人视觉方法 | ⬜ 待读 |

### 第七章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L7&8 sec4 LLM&VLM for planning.pdf` | L7&8 sec4 LLM&VLM for planning | ⬜ 待读 |
| `L7 sec6 VLA：RDT, Pi0 and Others.pdf` | L7 sec6 VLA：RDT, Pi0 and Others | ⬜ 待读 |
| `Dataset.pdf` | Dataset | ⬜ 待读 |
| `L7 sec5 VLA：RT系列、Octo与OpenVLA.pdf` | L7 sec5 VLA：RT系列、Octo与OpenVLA | ⬜ 待读 |

## 机器人·四足强化学习（0/22）


### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `四足机器人开班.pdf` | 四足机器人开班 | ⬜ 待读 |

### 第1章 导论：四足控制的演进

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1.第1章 导论：四足控制的演进-课件.pdf` | 1.第1章 导论：四足控制的演进-课件 | ⬜ 待读 |
| `2.第1章 导论：四足控制的演进-电子书.pdf` | 2.第1章 导论：四足控制的演进-电子书 | ⬜ 待读 |

### 第2章 机器人建模：URDF与浮动基座动力学

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `6.1第2章 机器人建模：URDF与浮动基座动力学-课件.pdf` | 6.1第2章 机器人建模：URDF与浮动基座动力学-课件 | ⬜ 待读 |
| `6.2第2章 机器人建模：URDF与浮动基座动力学-电子书.pdf` | 6.2第2章 机器人建模：URDF与浮动基座动力学-电子书 | ⬜ 待读 |
| `9.1Project1：仿真环境搭建与动力学验证作业说明.pdf` | 9.1Project1：仿真环境搭建与动力学验证作业说明 | ⬜ 待读 |

### 第3章 模型精度与系统辨识

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `13-1第3章 模型精度与系统辨识-课件.pdf` | 13-1第3章 模型精度与系统辨识-课件 | ⬜ 待读 |
| `13-2第3章 模型精度与系统辨识-电子书.pdf` | 13-2第3章 模型精度与系统辨识-电子书 | ⬜ 待读 |
| `20-1Project 2：XG 四足机器人摩擦参数辨识.pdf` | 20-1Project 2：XG 四足机器人摩擦参数辨识 | ⬜ 待读 |

### 第4章 强化学习与运动控制（上）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `21-1第4章 强化学习与运动控制-课件.pdf` | 21-1第4章 强化学习与运动控制-课件 | ⬜ 待读 |
| `21-2第4章 强化学习与运动控制-电子书.pdf` | 21-2第4章 强化学习与运动控制-电子书 | ⬜ 待读 |
| `28-1Project3：XG 四足机器人 Trot 步态训练.pdf` | 28-1Project3：XG 四足机器人 Trot 步态训练 | ⬜ 待读 |

### 第5章 强化学习与运动控制（下）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `29-1第5章 强化学习与运动控制-课件.pdf` | 29-1第5章 强化学习与运动控制-课件 | ⬜ 待读 |
| `29-2第5章 强化学习与运动控制-电子书.pdf` | 29-2第5章 强化学习与运动控制-电子书 | ⬜ 待读 |
| `35-1Project4：多地形+DR 下的 Trot 步态训练作业说明.pdf` | 35-1Project4：多地形+DR 下的 Trot 步态训练作业说明 | ⬜ 待读 |

### 第6章 Sim-to-Real 迁移

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `36-1第6章 Sim-to-Real 迁移-课件.pdf` | 36-1第6章 Sim-to-Real 迁移-课件 | ⬜ 待读 |
| `36-2第6章 Sim-to-Real 迁移-电子书.pdf` | 36-2第6章 Sim-to-Real 迁移-电子书 | ⬜ 待读 |
| `44-1Project5：策略部署与摩擦补偿.pdf` | 44-1Project5：策略部署与摩擦补偿 | ⬜ 待读 |

### 第7章 感知导航与系统集成

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `45-1第7章 感知导航与系统集成-课件.pdf` | 45-1第7章 感知导航与系统集成-课件 | ⬜ 待读 |
| `45-2第7章 感知导航与系统集成-课件-电子书.pdf` | 45-2第7章 感知导航与系统集成-课件-电子书 | ⬜ 待读 |

### 第8章 实机部署与案例分析

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `50-1第8章 实机部署与案例分析-课件.pdf` | 50-1第8章 实机部署与案例分析-课件 | ⬜ 待读 |
| `50-2第8章 实机部署与案例分析-电子书.pdf` | 50-2第8章 实机部署与案例分析-电子书 | ⬜ 待读 |

## 机器人·人形运动控制（0/15）


### 第1章 人形机器人运动控制导论

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1.人形机器人运动控制第一期开班PPT.pdf` | 1.人形机器人运动控制第一期开班PPT | ⬜ 待读 |
| `2.深蓝学院-人形机器人运动控制-第1章-课件_扫描版.pdf` | 2.深蓝学院-人形机器人运动控制-第1章-课件_扫描版 | ⬜ 待读 |
| `9实践1：宇树G1仿真环境（Isaac Sim_Lab_MuJoCo）搭建与基础功能验证.pdf` | 9实践1：宇树G1仿真环境（Isaac Sim_Lab_MuJoCo）搭建与基础功能验证 | ⬜ 待读 |

### 第2章 感知与执行系统（RL观测空间与动作空间设计）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `10深蓝学院-人形机器人运动控制-第2章-课件_学员版.pdf` | 10深蓝学院-人形机器人运动控制-第2章-课件_学员版 | ⬜ 待读 |
| `15实践2：设计感知与动作空间，实现宇树G1粗糙地形行走策略.pdf` | 15实践2：设计感知与动作空间，实现宇树G1粗糙地形行走策略 | ⬜ 待读 |
| `16-1实践3：人形机器人动作空间 HoST Sim2Sim 部署.pdf` | 16-1实践3：人形机器人动作空间 HoST Sim2Sim 部署 | ⬜ 待读 |

### 第3章 人形机器人RL奖励函数设计

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `17深蓝学院-人形机器人运动控制-第3章-课件_学员版.pdf` | 17深蓝学院-人形机器人运动控制-第3章-课件_学员版 | ⬜ 待读 |
| `21-2实践4：蹲姿行走策略，G1速度+骨盆高度MDP设计.pdf` | 21-2实践4：蹲姿行走策略，G1速度+骨盆高度MDP设计 | ⬜ 待读 |

### 第4章 人形运控常用RL算法与训练

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `23深蓝学院-人形机器人运动控制-第4章-课件_学员版.pdf` | 23深蓝学院-人形机器人运动控制-第4章-课件_学员版 | ⬜ 待读 |
| `28-1实践5：基于分层强化学习的人形机器人导航.pdf` | 28-1实践5：基于分层强化学习的人形机器人导航 | ⬜ 待读 |
| `29-1实践6：基于教师-学生蒸馏的全身运动跟踪.pdf` | 29-1实践6：基于教师-学生蒸馏的全身运动跟踪 | ⬜ 待读 |

### 第5章 数据重定向与AMP运动模仿

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `30深蓝学院-人形机器人运动控制-第5章-课件_学员版.pdf` | 30深蓝学院-人形机器人运动控制-第5章-课件_学员版 | ⬜ 待读 |
| `37-1实践7：使用 GMR 完成人体动作到 G1 的运动重定向.pdf` | 37-1实践7：使用 GMR 完成人体动作到 G1 的运动重定向 | ⬜ 待读 |

### 第6章 全身运动控制与轨迹跟踪

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `39深蓝学院-人形机器人运动控制-第6章-课件_学员版.pdf` | 39深蓝学院-人形机器人运动控制-第6章-课件_学员版 | ⬜ 待读 |
| `45-1实践9：BeyondMimic关键函数实现与轨迹追踪训练.pdf` | 45-1实践9：BeyondMimic关键函数实现与轨迹追踪训练 | ⬜ 待读 |

## 机器人·人形系统（0/14）


### 第2章 基于强化学习的人形机器人行走控制

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `11. 人形机器人的行走控制_扫描版.pdf` | 11. 人形机器人的行走控制_扫描版 | ⬜ 待读 |
| `18. 实践：训练 G1 人形机器人行走控制强化学习模型 (1).pdf` | 18. 实践：训练 G1 人形机器人行走控制强化学习模型 (1) | ⬜ 待读 |

### 第3章 基于Lidar的人形机器人建图与定位

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `19. 人形机器人的建图与定位（第二期）_扫描版.pdf` | 19. 人形机器人的建图与定位（第二期）_扫描版 | ⬜ 待读 |
| `24 实践：宇树 G1 人形机器人激光雷达建图与定位.pdf` | 24 实践：宇树 G1 人形机器人激光雷达建图与定位 | ⬜ 待读 |

### 第4章 人形机器人的全局路径规划与局部避障

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `26.全局路径规划与局部避障（第二期）_扫描版.pdf` | 26.全局路径规划与局部避障（第二期）_扫描版 | ⬜ 待读 |
| `35.作业 实践：基于A_和DWA的路径规划与避障 (1).pdf` | 35.作业 实践：基于A_和DWA的路径规划与避障 (1) | ⬜ 待读 |

### 第5章 基于TarePlanner与FarPlanner的机器人自主探索

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `36.5 基于TarePlanner与FarPlanner的机器人自主探索（第二期）_扫描版.pdf` | 36.5 基于TarePlanner与FarPlanner的机器人自主探索（第二期）_扫描版 | ⬜ 待读 |
| `44.5 实践：仿真环境中的机器人自主探索实践 (1).pdf` | 44.5 实践：仿真环境中的机器人自主探索实践 (1) | ⬜ 待读 |

### 第6章 基于RealSense的人形机器人感知系统

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `45.6 基于 RealSense 深度相机的人形机器人感知系统（第二期）_扫描版.pdf` | 45.6 基于 RealSense 深度相机的人形机器人感知系统（第二期）_扫描版 | ⬜ 待读 |
| `54.6 实践：基于YOLO11的足球、球门、球场标线检测和识别 (1).pdf` | 54.6 实践：基于YOLO11的足球、球门、球场标线检测和识别 (1) | ⬜ 待读 |

### 第7章 人形机器人RoboCup仿真足球赛

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `55.7 视觉空间定位及RoboCup仿真足球赛（第二期）_扫描版.pdf` | 55.7 视觉空间定位及RoboCup仿真足球赛（第二期）_扫描版 | ⬜ 待读 |
| `62.7 实践：RoboCup仿真足球赛 (1).pdf` | 62.7 实践：RoboCup仿真足球赛 (1) | ⬜ 待读 |

### 第8章 大模型赋能人形机器人

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `63.8 大模型赋能人形机器人（第二期）_扫描版.pdf` | 63.8 大模型赋能人形机器人（第二期）_扫描版 | ⬜ 待读 |
| `71.8 实践：人形机器人语音交互导航系统 .pdf` | 71.8 实践：人形机器人语音交互导航系统  | ⬜ 待读 |

## 机器人·数值优化（0/16）


### 1-第一章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L1_Instruction.pdf` | L1_Instruction | ⬜ 待读 |
| `L1思路提示.pdf` | L1思路提示 | ⬜ 待读 |
| `第一章作业分享-坦克小白.pdf` | 第一章作业分享-坦克小白 | ⬜ 待读 |
| `L1-Numerical Optimization in Robotics.pdf` | L1-Numerical Optimization in Robotics | ⬜ 待读 |
| `Matrix Computations.pdf` | Matrix Computations | ⬜ 待读 |

### 2-第二章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L2-Hints.pdf` | L2-Hints | ⬜ 待读 |
| `L2-Instruction.pdf` | L2-Instruction | ⬜ 待读 |
| `L2-Numerical Optimization in Robotics.pdf` | L2-Numerical Optimization in Robotics | ⬜ 待读 |
| `第二章作业分享-张翀.pdf` | 第二章作业分享-张翀 | ⬜ 待读 |

### 3-第三章约束优化

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L3-Instruction.pdf` | L3-Instruction | ⬜ 待读 |
| `L3-Numerical Optimization in Robotics.pdf` | L3-Numerical Optimization in Robotics | ⬜ 待读 |
| `第三章作业思路提示-助教姜金圻.pdf` | 第三章作业思路提示-助教姜金圻 | ⬜ 待读 |

### 4-第四章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L4 Numerical Optimization in Robotics.pdf` | L4 Numerical Optimization in Robotics | ⬜ 待读 |
| `L4Homework.pdf` | L4Homework | ⬜ 待读 |

### 5-第五章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L5-Numerical Optimization in Robotics.pdf` | L5-Numerical Optimization in Robotics | ⬜ 待读 |

### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `机器人中的数值优化开课仪式.pdf` | 机器人中的数值优化开课仪式 | ⬜ 待读 |

## 机器人·状态估计（0/8）


### 1、第一章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第1讲概述.pdf` | 第1讲概述 | ⬜ 待读 |

### 2、第二章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第2讲 线性系统中的状态估计.pdf` | 第2讲 线性系统中的状态估计 | ⬜ 待读 |

### 3、第三章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `课件.pdf` | 课件 | ⬜ 待读 |

### 4、第四章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第4讲偏差、匹配和外点.pdf` | 第4讲偏差、匹配和外点 | ⬜ 待读 |

### 5、第五章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第5讲三维几何学基础.pdf` | 第5讲三维几何学基础 | ⬜ 待读 |

### 6、第六章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第6讲矩阵李群-gyr-2020.4.25.pdf` | 第6讲矩阵李群-gyr-2020.4.25 | ⬜ 待读 |

### 7、第七章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第7讲位姿估计问题-2020.6.4.pdf` | 第7讲位姿估计问题-2020.6.4 | ⬜ 待读 |

### 8、第八章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第8讲位姿与点的估计问题.pdf` | 第8讲位姿与点的估计问题 | ⬜ 待读 |

## 机器人·移动运动规划（0/29）


### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `开发环境准备文档ubuntu+ROS.pdf` | 开发环境准备文档ubuntu+ROS | ⬜ 待读 |

### 第1章_概述和课程介绍

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L1-V3.pdf` | L1-V3 | ⬜ 待读 |
| `第一章作业思路提示-庆斌助教.pdf` | 第一章作业思路提示-庆斌助教 | ⬜ 待读 |

### 第2章_基于收索的路径规划

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `motionplanningL2.pdf` | motionplanningL2 | ⬜ 待读 |
| `第二章作业思路提示-丁成科助教.pdf` | 第二章作业思路提示-丁成科助教 | ⬜ 待读 |

### 第3章_基于采样的路径规划

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L3.pdf` | L3 | ⬜ 待读 |
| `第三章作业思路提示-庆斌助教.pdf` | 第三章作业思路提示-庆斌助教 | ⬜ 待读 |
| `第三章作业讲评-Franklin同学.pdf` | 第三章作业讲评-Franklin同学 | ⬜ 待读 |

### 第4章_动力学约束下的路径规划

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L4.pdf` | L4 | ⬜ 待读 |
| `第四章作业思路提示-成科助教.pdf` | 第四章作业思路提示-成科助教 | ⬜ 待读 |
| `第四章作业讲评-tkalpha同学.pdf` | 第四章作业讲评-tkalpha同学 | ⬜ 待读 |

### 第5章_轨迹生成

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L5.pdf` | L5 | ⬜ 待读 |
| `第五章作业思路提示-庆斌助教.pdf` | 第五章作业思路提示-庆斌助教 | ⬜ 待读 |
| `第五章作业讲评-PaulX同学.pdf` | 第五章作业讲评-PaulX同学 | ⬜ 待读 |

### 第6章_软约束和硬约束下的轨迹优化

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `L6.pdf` | L6 | ⬜ 待读 |
| `第六章作业思路提示-丁成科助教.pdf` | 第六章作业思路提示-丁成科助教 | ⬜ 待读 |
| `第六章作业讲评-傅同学.pdf` | 第六章作业讲评-傅同学 | ⬜ 待读 |

### 第7章_基于马尔可夫决策过程的运动规划

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `MDP-BasedV3.pdf` | MDP-BasedV3 | ⬜ 待读 |
| `第七章作业思路提示-庆斌助教.pdf` | 第七章作业思路提示-庆斌助教 | ⬜ 待读 |

### 第8章_模型预测控制在运动规划的应用

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第八章作业思路提示-成科助教.pdf` | 第八章作业思路提示-成科助教 | ⬜ 待读 |
| `第8节模型预测控制在运动规划中的应用.pdf` | 第8节模型预测控制在运动规划中的应用 | ⬜ 待读 |

### 第九到十二章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `10.L3 sampling based path finding.pdf` | 10.L3 sampling based path finding | ⬜ 待读 |
| `11.L15-Optimization-Based Trajectory Planning .pdf` | 11.L15-Optimization-Based Trajectory Planning  | ⬜ 待读 |
| `12.pdf` | 12 | ⬜ 待读 |

### 第十三章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `13.pdf` | 13 | ⬜ 待读 |

### 第十四章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `63-1.pdf` | 63-1 | ⬜ 待读 |
| `64-1.pdf` | 64-1 | ⬜ 待读 |
| `66-1.pdf` | 66-1 | ⬜ 待读 |
| `68-1.pdf` | 68-1 | ⬜ 待读 |

## 机器人·工业控制（0/15）


### 1-第一章：背景介绍以及目标

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `工业机器人控制第一讲.pdf` | 工业机器人控制第一讲 | ⬜ 待读 |

### 10-第十章：非线性系统控制

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第十二讲_非线性系统控制-6.7 (1).pdf` | 第十二讲_非线性系统控制-6.7 (1) | ⬜ 待读 |

### 2-第二章：空间运动及轨迹规划

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `空间运动及轨迹规划.pdf` | 空间运动及轨迹规划 | ⬜ 待读 |

### 3-第三章：机械臂运动学

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第三讲_机械臂运动学 (1).pdf` | 第三讲_机械臂运动学 (1) | ⬜ 待读 |

### 4-第四章：机械臂运动学和D-H参数

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第三讲_机械臂运动学和D-H参数_V (1).pdf` | 第三讲_机械臂运动学和D-H参数_V (1) | ⬜ 待读 |

### 5-第五章：More刚体运动

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第四讲_More机械臂运动学 (1).pdf` | 第四讲_More机械臂运动学 (1) | ⬜ 待读 |

### 6-第六章：速度运动学（上）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第五讲 速度运动学(上) (1).pdf` | 第五讲 速度运动学(上) (1) | ⬜ 待读 |

### 7-第七章：速度运动学（下）

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `第六讲_速度运动学(下) (1).pdf` | 第六讲_速度运动学(下) (1) | ⬜ 待读 |

### 讲义

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `工业机器人-第八章_动力学基础（上） (1).pdf` | 工业机器人-第八章_动力学基础（上） (1) | ⬜ 待读 |
| `工业机器人控制_EXTRA_人工势场运动规划.pdf` | 工业机器人控制_EXTRA_人工势场运动规划 | ⬜ 待读 |
| `第九讲_动力学-质量和惯性 (1).pdf` | 第九讲_动力学-质量和惯性 (1) | ⬜ 待读 |
| `第十一讲 线性系统 (1).pdf` | 第十一讲 线性系统 (1) | ⬜ 待读 |
| `第十三讲_自适应控制 (1).pdf` | 第十三讲_自适应控制 (1) | ⬜ 待读 |
| `第十四讲_力控制 (1).pdf` | 第十四讲_力控制 (1) | ⬜ 待读 |
| `第十讲 机械臂动力学 (1).pdf` | 第十讲 机械臂动力学 (1) | ⬜ 待读 |

## CUDA 与网络加速（0/8）


### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `1-CUDA入门与深度神经网络加速 第一期 开课仪式.pdf` | 1-CUDA入门与深度神经网络加速 第一期 开课仪式 | ⬜ 待读 |

### 第1章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `3-CUDA C编程及GPU基本知识.pdf` | 3-CUDA C编程及GPU基本知识 | ⬜ 待读 |

### 第2章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `9：【课件】矩阵乘法（新）.pdf` | 9：【课件】矩阵乘法（新） | ⬜ 待读 |

### 第3章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `15：【课件】CUDA C编程：cuda stream and envet.pdf` | 15：【课件】CUDA C编程：cuda stream and envet | ⬜ 待读 |

### 第4章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `22-1：【课件】CUDA C编程：卷积实现与cudnn、cublas.pdf` | 22-1：【课件】CUDA C编程：卷积实现与cudnn、cublas | ⬜ 待读 |

### 第5章 TensorRT介绍

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `26：【课件】TensorRT介绍 .pdf` | 26：【课件】TensorRT介绍  | ⬜ 待读 |

### 第6章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `33：【课件】TensorRT plugin用法.pdf` | 33：【课件】TensorRT plugin用法 | ⬜ 待读 |

### 第7章

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `39：【课件】TensorRT INT8量化加速.pdf` | 39：【课件】TensorRT INT8量化加速 | ⬜ 待读 |

## 具身与 VLA 面试题库（2/2）


### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `VLA算法工程师面试题库.pdf` | VLA算法工程师面试题库 | ✅ 已读 |
| `具身智能算法工程师.pdf` | 具身智能算法工程师 | ✅ 已读 |

## LLM 面试专题（4/4）


### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `LLMs 面试之Langchain专题.pdf` | LLMs 面试之Langchain专题 | ✅ 已读 |
| `LLMs 面试之模型基础专题.pdf` | LLMs 面试之模型基础专题 | ✅ 已读 |
| `Transformer专题.pdf` | Transformer专题 | ✅ 已读 |
| `大模型微调.pdf` | 大模型微调 | ✅ 已读 |

## 强化学习经典教材（1/1）


### (根目录)

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `RLbook2020.pdf` | RLbook2020 | ✅ 已读 |
