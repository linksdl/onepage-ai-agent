# 文档驱动阅读清单（脚本生成 · `python3 scripts/gen_source_backlog.py`）

> **以本地课程/书籍文档为准**：逐篇逐节读内容 → 反推并校验它该映射到哪些技能 → 填充或纠正技能 md / 补面试题。
> 关键词自动映射（`skill_source_map.json`）不可信，须以文档实际内容为准，改过的映射记入 `source-skill-verified.json`。

## 每轮流程（取 1 篇文档）
1. 取下表第一个「待读」文档。md 直接读全文；pdf 用 `python3` + `pypdf` 抽文本。Techs 目录**只读**。
2. 逐章/逐节理解内容，列出它实际讲的知识点（不要依赖预置映射）。
3. 反推每个知识点对应哪些现有技能 ID（读 `sources/content/skills/` 下技能的 description 判断）；
   - 若某技能现有内容**缺失/错误/与文档不符**，用自己的话纠正、补全进该技能 md；
   - 若某技能现有内容已正确且更全，跳过，不要重复堆砌；
   - 映射关系与旧 `skill_source_map.json` 不一致时，以文档为准，记入 `materials/techs/source-skill-verified.json`。
4. 文档里若是题目/例题，按 `sources/content/interview/` 规范补题（tags=[技能ID]、正文标关联技能点）。
5. `python3 scripts/sync.py` → `cd site && ~/.local/bin/hugo --minify` 构建 → 清洁度校验（本地痕迹必须为 0）。
6. 把该文档 key 写入 `docs-reading-state.json` 值为 `已读`，刷新本清单；当天 memory 日志追加一行。
7. **一轮只处理 1 篇文档**；不 commit/push。

## 进度：451/451 篇文档已读


## 动手学深度学习 d2l（129/129）


### chapter_preliminaries

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `autograd.md` | 自动微分 | ✅ 已读 |
| `calculus.md` | 微积分 | ✅ 已读 |
| `linear-algebra.md` | 线性代数 | ✅ 已读 |
| `lookup-api.md` | 查阅文档 | ✅ 已读 |
| `ndarray.md` | 数据操作 | ✅ 已读 |
| `pandas.md` | 数据预处理 | ✅ 已读 |
| `probability.md` | 概率 | ✅ 已读 |

### chapter_linear-networks

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `image-classification-dataset.md` | 图像分类数据集 | ✅ 已读 |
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
| `model-construction.md` | 层和块 | ✅ 已读 |
| `parameters.md` | 参数管理 | ✅ 已读 |
| `read-write.md` | 读写文件 | ✅ 已读 |
| `use-gpu.md` | GPU | ✅ 已读 |

### chapter_convolutional-neural-networks

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `channels.md` | 多输入多输出通道 | ✅ 已读 |
| `conv-layer.md` | 图像卷积 | ✅ 已读 |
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
| `nin.md` | 网络中的网络（NiN） | ✅ 已读 |
| `resnet.md` | 残差网络（ResNet） | ✅ 已读 |
| `vgg.md` | 使用块的网络（VGG） | ✅ 已读 |

### chapter_recurrent-neural-networks

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `bptt.md` | 通过时间反向传播 | ✅ 已读 |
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
| `lstm.md` | 长短期记忆网络（LSTM） | ✅ 已读 |
| `machine-translation-and-dataset.md` | 机器翻译与数据集 | ✅ 已读 |
| `seq2seq.md` | 序列到序列学习（seq2seq） | ✅ 已读 |

### chapter_attention-mechanisms

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `attention-cues.md` | 注意力提示 | ✅ 已读 |
| `attention-scoring-functions.md` | 注意力评分函数 | ✅ 已读 |
| `bahdanau-attention.md` | Bahdanau 注意力 | ✅ 已读 |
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
| `similarity-analogy.md` | 词的相似性和类比任务 | ✅ 已读 |
| `subword-embedding.md` | 子词嵌入 | ✅ 已读 |
| `word-embedding-dataset.md` | 用于预训练词嵌入的数据集 | ✅ 已读 |
| `word2vec-pretraining.md` | 预训练word2vec | ✅ 已读 |
| `word2vec.md` | 词嵌入（word2vec） | ✅ 已读 |

### chapter_natural-language-processing-applications

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `finetuning-bert.md` | 针对序列级和词元级应用微调BERT | ✅ 已读 |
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
| `jupyter.md` | 使用Jupyter Notebook | ✅ 已读 |
| `sagemaker.md` | 使用Amazon SageMaker | ✅ 已读 |
| `selecting-servers-gpus.md` | 选择服务器和GPU | ✅ 已读 |

### contrib

| 文档 | 标题/主题 | 状态 |
|---|---|---|
| `autorec.md` | AutoRec：使用自动编码器预测评分 | ✅ 已读 |
| `ctr.md` | 特征丰富的推荐系统 | ✅ 已读 |
| `fm.md` | 因子分解机 | ✅ 已读 |
| `mf.md` | 矩阵分解 | ✅ 已读 |
| `movielens.md` | MovieLens数据集 | ✅ 已读 |
| `machine-translation.md` | 机器翻译 | ✅ 已读 |
| `sentiment-analysis-cnn.md` | 文本情感分类：使用卷积神经网络（textCNN） | ✅ 已读 |
| `sentiment-analysis-rnn.md` | 文本情感分类：使用循环神经网络 | ✅ 已读 |
| `similarity-analogy.md` | 求近义词和类比词 | ✅ 已读 |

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

## 动手学强化学习（143/143）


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
