+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "损失函数"
skill_id = "loss-func"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "MSE/Huber/CE/BCE/Focal/KL/InfoNCE 选型、Label Smoothing"
math = false
source = "sources/content/skills/loss-func.md"
+++

# 损失函数

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`loss-func`

## 技能概述

MSE/Huber/CE/BCE/Focal/KL/InfoNCE 选型、Label Smoothing

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | requirements.txt | TXT |
| LLMs/llm-cookbook | 6.总结 conclusion.md | MD |
| LLMs/LLMs | 51-图解分布式训练（七）—— accelerate 分布式训练 详细解析.pdf | PDF |
| LLMs/LLMs | 24-Denoising Sequence-to-Sequence Pre-training for Natural.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 26 3.5_Florence2代码实战.pdf | PDF |
| AI Basics/DeepLearning-master | reference.txt | TXT |
| AI Basics/DeepLearing-Interview-Awesome-2024 | Reference.md | MD |
| AI Basics/DeepLearing-Interview-Awesome-2024 | Reference.md | MD |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/DeepLearning-master/7 深度学习中的正则化.pdf`（sha `bf99af3af433`）· 第13页

深度学习：深度学习中的正则化 朱明超
3 训练方案
3.1 半监督学习
监督学习指训练样本都是带标记的。然⽽在现实中，获取数据是容易的，但是收集到带标记的数据却是⾮常昂贵的。半监督学习指的是既包含部分
带标记的样本也有不带标记的样本，通过这些数据来进⾏学习。在半监督学习的框架下，P (x) 产⽣的未标记样本和 P (x, y) 中的标记样本都⽤于
估计 P (y | x)。在深度学习的背景下，半监督学习通常指的是学习⼀个表⽰ h = f (x)，学习表示的目的是使相同类中的样本有类似的表示。
我们可以构建这样⼀个模型，其中⽣成模型 P (x) 或 P (x, y) 与判别模型 P (y | x) 共享参数，⽽不⽤分离⽆监督和监督部分。例如，我们可以这么
做深度学习下的半监督学习，在损失函数中同时考虑两部分损失，⼀部分是有监督损失，另⼀部分是⽆监督损失 (⽆监督标签为 Pseudo Label，即
直接取⽹络对⽆标签数据的预测的最⼤值为标签)。如果我们还⿎励⽹络学习数据内在的不变性，则可以构造⽆监督代价是对同⼀个输⼊在不同的
正则和数据增强条件下的⼀致性。即要求在不同的条件下，模型的估计要⼀致。
3.2 多任务学习
多任务学习是基于共享表⽰，把多个相关的任务放在一起学习的⼀种机器学习⽅法。当模型的⼀部分被多个额外的任务共享时，这部分将被约束为
良好的值，通常会带来更好的泛化能力。
从深度学习的观点看，底层的先验知识为：能解释数据变化的因素中，某些因素是跨多个任务共享的。
可以考虑对复杂的问题，分解为简单且相互独⽴的⼦问题来单独解决。做单任务学习时，各个任务之间的模型空间是相互独⽴的，但这忽略了问题
之间所富含的丰富的关联信息；⽽多任务学习便把多个相关的任务放在⼀起学习，学习过程中通过⼀个在浅层的共享表⽰来互相分享、互相补充学
习到的领域相关的信息，互相促进学习，提升泛化的效果。
多任务学习是正则化的⼀种⽅法，对于与主任务相关的任务，可以看作是添加额外信息，数据增强；与主任务不相关的任务，可以看作是引入噪音，
从⽽提⾼泛化。
图 1. 多任务学习框架⽰意图，A, B, C
三个任务共享底层。
3.3 提前终止
当训练次数过多时会经常遭遇过拟合，此时训练误差会随时间推移减少，⽽验证集误差会再次上升。提前终⽌ (Early Stopping) 是⼀种交叉验证
策略，我们将⼀部分训练集作为验证集 (Validation Set)。当我们看到验证集的性能越来越差时，我们⽴即停⽌对该模型的训练。
图 2. 学习曲线与提前终⽌。当测试集准确率下降时，可以提前终⽌。
提前终⽌的步骤如下：
• 将训练数据划分为训练集和测试集。
• 在训练集上训练，并在⼀段时间间隔内在测试集上预测。
• 当验证集上的误差⾼于上次时⽴即停⽌训练。
• 使⽤上⼀时刻中所得的权重来作为最终权重。
具体终⽌实现的策略可以多种：
• 策略⼀: 当泛化损失⼤于某个阈值时⽴即停⽌。
13

### 来源：`AI Basics/DeepLearning-master/11 实践方法论.pdf`（sha `d8dca8167ee7`）· 第11页

深度学习：实践⽅法论 朱明超
用 sklearn 实现 ROC 曲线和 AUC 值测试
[16]: from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
fpr, tpr, _ = roc_curve(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred)
plt.scatter(x=fpr,y=tpr,label='(FPR,TPR)',color='k',s=5)
plt.plot(fpr, tpr, 'c',label='AUC = %0.2f'% roc_auc)
plt.legend(loc='lower right')
plt.title('Receiver Operating Characteristic')
plt.plot([(0,0),(1,1)],'r--')
plt.xlim([-0.01,1.01])
plt.ylim([-0.01,01.01])
plt.ylabel('True Positive Rate')
plt.xlabel('False Positive Rate')
plt.show()
3 默认基准模型
如开始时提到的，尽快建⽴⼀个有效的端到端系统⾮常重要。根据问题的复杂性，我们甚⾄可能选择从⼀个⾮常简单的模型开始，例如逻辑回归。
但是，如果你要解决的问题属于 “完全 AI” 的，例如图像分类，语⾳识别等，那么从深度学习模型⼊⼿⼏乎总是更好。
⾸先，你要根据数据的结构选择适合的基准模型。如果你的数据由固定⼤⼩的向量组成，并且你打算执⾏监督学习任务，那么可以使⽤多层感知器。
如果你的数据具有固定的拓扑结构，则使⽤卷积神经⽹络可能是最好的⽅法。同样，如果你的数据具有顺序模式，则循环神经⽹络将是理想的起点。
然⽽，深度学习在不断发展，默认的算法可能会改变。例如，3-4 年前，AlexNet 将是基于图像任务的理想起点。但是，现在 ResNets 是⼴泛接受
的默认选择。
为了训练模型，⼀个合理的起点是使⽤ Adam 优化器。除此之外，具有动量和学习率衰减的 SGD 也被⼴泛使⽤，其中，学习率呈指数衰减直⾄⼀
个点，然后每次验证误差稳定时，线性减⼩ 2-10 倍。通常，批标准化可以提供稳定性并允许使⽤更⼤的学习率帮助更快地达到收敛，从⽽提⾼性能。
随着模型复杂度的增加，由于训练数据有限，最终将变得易于过拟合。因此，建议也为模型添加⼀些正则化。常见的选择包括损失函数的 L2 正则
化，Dropout，提前终⽌和批标准化。使⽤批标准化可以不⽤ Dropout。(请详见第七章和第⼋章)
如果你的任务与已有的先前⼯作的⼀些其他任务相似，建议你仅从后者复制模型 (以及权重)，然后将其⽤作任务的初始值。这种训练⽅式称为迁移
学习 (Transfer Learning)。例如，在 Kaggle 上的 Dogs Vs Cats 图像分类挑战中，使⽤ ImageNet 上预训练的包含相似图像的模型作为获得最佳
性能的起点，⽽不是从头开始训练模型。
最后，某些领域 (如⾃然语⾔处理 (NLP)) 在初始化过程中使⽤⽆监督的学习⽅法会极⼤地受益。在当前应⽤于 NLP 的深度学习趋势中，通常将每
11

### 来源：`AI Basics/动手学强化学习/Hands-on-RL/第17章-基于模型的策略优化.ipynb`（sha `1173c215c2cd`）· 第17章-基于模型的策略优化

```python
real_ratio = 0.5
env_name = 'Pendulum-v0'
env = gym.make(env_name)
num_episodes = 20
actor_lr = 5e-4
critic_lr = 5e-3
alpha_lr = 1e-3
hidden_dim = 128
gamma = 0.98
tau = 0.005  # 软更新参数
buffer_size = 10000
target_entropy = -1
model_alpha = 0.01  # 模型损失函数中的加权权重
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
action_bound = env.action_space.high[0]  # 动作最大值

rollout_batch_size = 1000
rollout_length = 1  # 推演长度k,推荐更多尝试
model_pool_size = rollout_batch_size * rollout_length

agent = SAC(state_dim, hidden_dim, action_dim, action_bound, actor_lr,
            critic_lr, alpha_lr, target_entropy, tau, gamma)
model = EnsembleDynamicsModel(state_dim, action_dim, model_alpha)
fake_env = FakeEnv(model)
env_pool = ReplayBuffer(buffer_size)
model_pool = ReplayBuffer(model_pool_size)
mbpo = MBPO(env, agent, fake_env, env_pool, model_pool, rollout_length,
            rollout_batch_size, real_ratio, num_episodes)

return_list = mbpo.train()

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('MBPO on {}'.format(env_name))
plt.show()

# episode: 1, return: -1083
# episode: 2, return: -1324
# episode: 3, return: -979
# episode: 4, return: -130
# episode: 5, return: -246
# episode: 6, return: -2
# episode: 7, return: -239
# episode: 8, return: -2
# episode: 9, return: -122
# episode: 10, return: -236
# episode: 11, return: -238
# episode: 12, return: -2
# episode: 13, 

### 来源：`AI Basics/动手学强化学习/learn-lr-master/3.前沿篇/16.基于模型的策略优化.ipynb`（sha `f67dd0808c7e`）· 16.基于模型的策略优化

```python
real_ratio = 0.5
env_name = 'Pendulum-v1'
env = gym.make(env_name)
num_episodes = 20
actor_lr = 5e-4
critic_lr = 5e-3
alpha_lr = 1e-3
hidden_dim = 128
gamma = 0.98
tau = 0.005  # 软更新参数
buffer_size = 10000
target_entropy = -1
model_alpha = 0.01  # 模型损失函数中的加权权重
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
action_bound = env.action_space.high[0]  # 动作最大值

rollout_batch_size = 1000
rollout_length = 1  # 推演长度k,推荐更多尝试
model_pool_size = rollout_batch_size * rollout_length

agent = SAC(state_dim, hidden_dim, action_dim, action_bound, actor_lr,
            critic_lr, alpha_lr, target_entropy, tau, gamma)
model = EnsembleDynamicsModel(state_dim, action_dim, model_alpha)
fake_env = FakeEnv(model)
env_pool = ReplayBuffer(buffer_size)
model_pool = ReplayBuffer(model_pool_size)
mbpo = MBPO(env, agent, fake_env, env_pool, model_pool, rollout_length,
            rollout_batch_size, real_ratio, num_episodes)

return_list = mbpo.train()

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('MBPO on {}'.format(env_name))
plt.show()
```

### 来源：`AI Basics/动手学机器学习/Hands-on-ML/第4章 线性回归/.ipynb_checkpoints/04 线性回归-checkpoint.ipynb`（sha `63d4033e14be`）· 04 线性回归-checkpoint

```python
def SGD(num_epoch, learning_rate, batch_size):
    # 拼接原始矩阵
    X = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=-1)
    X_test = np.concatenate([x_test, np.ones((len(x_test), 1))], axis=-1)
    # 随机初始化参数
    theta = np.random.normal(size=X.shape[1])

    # 随机梯度下降
    # 为了观察迭代过程，我们记录每一次迭代后在训练集和测试集上的均方根误差
    train_losses = []
    test_losses = []
    for i in range(num_epoch):
        # 初始化批量生成器
        batch_g = batch_generator(X, y_train, batch_size, shuffle=True)
        train_loss = 0
        for x_batch, y_batch in batch_g:
            # 计算梯度
            grad = x_batch.T @ (x_batch @ theta - y_batch)
            # 更新参数
            theta = theta - learning_rate * grad / len(x_batch)
            # 累加平方误差
            train_loss += np.square(x_batch @ theta - y_batch).sum()
        # 计算训练和测试误差
        train_loss = np.sqrt(train_loss / len(X))
        train_losses.append(train_loss)
        test_loss = np.sqrt(np.square(X_test @ theta - y_test).mean())
        test_losses.append(test_loss)

    # 输出结果，绘制训练曲线
    print('回归系数：', theta)
    return theta, train_losses, test_losses

# 设置迭代次数，学习率与批量大小
num_epoch = 20
learning_rate = 0.01
batch_size = 32
# 设置随机种子
np.random.seed(0)

_, train_losses, test_losses = SGD(num_epoch, learning_rate, batch_size)

# 将损失函数关于运行次数的关系制图，可以看到损失函数先一直保持下降，之后趋于平稳
plt.plot(np.arange(num_epoch), train_losses, color='blue',
    label='train loss')
plt.plot(np.arange(num_epoch), test_losses, color='red',
    ls='--', label='test lo

