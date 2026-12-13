+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "可观测性"
skill_id = "observability"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:57"
version = 8
description = "可观测性：OpenTelemetry、指标/日志/追踪三大支柱、指令级关联（task_id/command_id/世界版本）、关键时间点记录、五类故障来源区分，含架构、对比表与面试追问链。"
math = false
+++

# observability

> **等级**：高阶 ｜ **子领域**：工程与部署 ｜ **技能 ID**：`observability`

## 技能概述

可观测性（Observability）让系统"internal state 可由外部输出推断"，三大支柱：**指标（Metrics）、日志（Logs）、追踪（Traces）**。在复杂系统（尤其机器人/Agent 系统）里，光看日志不够，需要把一次请求的完整调用链串起来、带上下文关联（task_id/command_id/世界版本）、记录关键时间点，才能定位故障根因。

```mermaid
flowchart TD
    A[请求/指令] --> B[分配 task_id/command_id]
    B --> C[埋点: OpenTelemetry]
    C --> D[指标: 延迟/错误率/吞吐]
    C --> E[日志: 结构化事件]
    C --> F[追踪: span 调用链]
    D & E & F --> G[关联: trace_id + 世界版本]
    G --> H[关键时间点记录]
    H --> I[故障定位: 五类来源]
```

## 三大支柱

| 支柱 | 数据形态 | 回答的问题 | 工具 |
|---|---|---|---|
| 指标 | 时间序列数值 | "有多少/多快/多少错" | Prometheus/Grafana |
| 日志 | 结构化事件 | "发生了什么" | ELK/Loki |
| 追踪 | span 调用链 | "请求经过哪些环节" | Jaeger/Zipkin |

OpenTelemetry 统一三者的采集与导出，避免重复埋点。

## 指令级关联与时间点

复杂系统要能回答"这条指令为什么失败"：
- **关联 ID**：每个 task_id/command_id 贯穿全链路，日志/指标/追踪都带它。
- **世界版本**：记录决策时的环境/世界状态版本，便于复现。
- **关键时间点**：指令下发、规划完成、动作执行、异常发生的精确时间戳，用于时延归因。

## 五类故障来源

1. 数据问题（输入异常/漂移）
2. 模型问题（推理错误/性能衰减）
3. 系统问题（超时/资源不足）
4. 执行问题（ actuator 故障/接触异常）
5. 环境问题（场景变化/外部干扰）

区分这五类是定位的根基——把"模型不行"和"数据没到"混为一谈会导致错误修复方向。

## 代码：带关联 ID 的结构化日志骨架

```python
import logging, time
from contextvars import ContextVar
trace_id = ContextVar('trace_id', default='')

def log_event(event, **fields):
    logging.info({'trace_id': trace_id.get(),
                  'ts': time.time(),
                  'event': event, **fields})

def handle_command(cmd):
    token = trace_id.set(cmd['command_id'])
    t0 = time.time()
    try:
        result = execute(cmd)
        log_event('command_done', latency=time.time()-t0,
                  world_version=cmd.get('world_version'))
        return result
    except Exception as e:
        log_event('command_failed', error=str(e))
        raise
    finally:
        trace_id.reset(token)
```

## 面试追问链

- **Q：可观测性和日志的区别？** → 日志只是记录事件；可观测性强调能从外部输出推断系统内部状态，靠指标/日志/追踪三位一体 + 上下文关联。
- **Q：为什么需要 trace_id 贯穿全链路？** → 分布式/异步系统里一次请求跨多个服务，没有统一 ID 就无法把散落日志拼成完整调用链。
- **Q：为什么要记录"世界版本"？** → 决策依赖当时的环境状态，记录版本才能事后复现"当时为什么这么决策"。
- **Q：指标/日志/追踪怎么配合？** → 指标发现异常（错误率升高）、追踪定位到具体环节、日志看该环节的详细上下文。
- **Q：为什么要区分五类故障来源？** → 不同来源对应不同修复策略；混在一起会导致盲目调模型而忽略真正的数据或系统问题。

<!-- course-full-migration:llm-cookbook:选修-Evaluating and Debugging-6 -->
## 吴恩达 LLM 课程 · 评估和调试生成式 AI · 第六章 微调语言模型

### 第六章 微调语言模型

 - [一. 微调语言模型的重要性](#一.-微调语言模型的重要性)
 - [二. 使用 Hugging Face 微调语言模型](#二.-使用-Hugging-Face-微调语言模型)
     - [2.1  数据处理](#2.1--数据处理)
     - [2.2 模型训练](#2.2-模型训练)
 - [三. 模型训练结果的实时查看和分析](#三.-模型训练结果的实时查看和分析)

#### 一. 微调语言模型的重要性

![compare-method.png](/img/llm-cookbook/figures/compare-method.png)

从头开始训练语言模型需要耗费大量时间和资源，而对这些模型进行评估同样需要复杂且资源密集的工作。因此，务必密切留意训练过程，并利用 `checkpoint` 来妥善应对可能出现的意外问题。仪表板（`dashboard`）是一个宝贵的工具，可以展示训练的进度和指标，并且在需要时提供 `checkpoint`。这样可以帮助您及时了解模型的性能，并保证训练过程的顺利进行。

微调语言模型是一种更经济高效的优化方式，特别是在计算资源有限的情况下。然而，在评估过程中仍然需要保持谨慎。根据使用语言模型的目标，可以制定出适合的评估策略，以确保模型达到所需的性能水平。

#### 二. 使用 Hugging Face 微调语言模型

在本课程中，我们将展示如何使用 Hugging Face 微调语言模型。为了在 CPU 上高效地进行这项工作，我们将使用一个名为 `TinyStories` 的小型语言模型，它拥有 3300 万个参数。我们将在《龙与地下城》游戏世界的角色背景故事数据集上微调这个轻量级模型。

```python
from transformers import AutoTokenizer
from datasets import load_dataset
from transformers import AutoModelForCausalLM
from transformers import Trainer, TrainingArguments
import transformers
transformers.set_seed(42)

import wandb
```

```python
wandb.login(anonymous="allow")
```

AutoClasses 从提供给 from_pretrained() 方法的预训练模型的名称或路径中猜测要使用的架构。

AutoConfig、AutoModel 和 AutoTokenizer 可以根据名称/路径自动检索相关模型。

- 远程：huggingface.co 的仓库中根级别的表示，如 bert-base-uncased，或用户或组织名称下的命名空间，如 roneneldan/TinyStories-33M
- 本地：用 save_pretrained() 方法保存的目录

```python
model_checkpoint = "roneneldan/TinyStories-33M"
```

##### 2.1  数据处理

首先，我们将从 Huggingface 加载一个[包含《龙与地下城》角色背景故事的数据集](https://huggingface.co/datasets/MohamedRashad/characters_backstories)。

```python
ds = load_dataset('MohamedRashad/characters_backstories')
```

```python
# 让我们来看一个例子
ds["train"][400]
```

这个数据集包含两列：一列是文本，要求模型生成一个背景故事；另一列是目标，保存了角色的背景故事。

我们将对数据集进行分割，以便创建一个验证集。

```python
# 由于该数据集没有预先分割的验证集，我们需要自行创建
ds = ds["train"].train_test_split(test_size=0.2, seed=42)
```

在训练模型之前，我们需要将 text（角色信息） 和 target（背景故事） 进行拼接，并确保它们经过正确的分词和填充处理。

在这一过程中，Hugging Face 框架会自动为每个输入标记分配相应的正确 label，并将其用于模型的训练。由于模型需要预测序列中的下一个标记，Hugging Face 会自动将原始内容作为 label，并将这些 label 向右移动一个位置，以便模型能够正确地预测序列中的下一个标记。

[AutoTokenizer](https://huggingface.co/learn/nlp-course/zh-CN/chapter6/1?fw=pt) 将会帮助我们获得预训练模型对应的 tokenizer，使模型处理预料与训练时保持一致。

```python
# 我们将从模型 checkpoint 创建一个 tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, use_fast=False)

# 我们需要对样本进行 padding，以便在批次中使用相同长度的序列
tokenizer.pad_token = tokenizer.eos_token

# 将文本和目标首先进行拼接。然后使用 tokenizer 对拼接后的字符串进行分词
def tokenize_function(example):
    merged = example["text"] + " " + example["target"]
    batch = tokenizer(merged, padding='max_length', truncation=True, max_length=128)
    batch["labels"] = batch["input_ids"].copy()
    return batch

# 将其应用于我们的数据集，并删除文本列
tokenized_datasets = ds.map(tokenize_function, remove_columns=["text", "target"])
```

> 您可能会在这里收到一些警告，这没关系

在开始模型训练前，我们会先验证一下生成样本的质量，以确保一切正常。当我们进行解码输出时，您将首先看到一些指令，然后是生成的背景故事。如果一切看起来都很好，我们就可以继续了。

```python
# 让我们看看一个准备好的例子
print(tokenizer.decode(tokenized_datasets["train"][900]['input_ids']))
```

##### 2.2 模型训练
我们将使用 Hugging Face 的 Transformers，及其 wandb 集成在数据集上微调预训练的语言模型。

我们创建的模型用于因果语言建模，这意味着它是一个自回归语言模型，类似于 GPT。它的任务是预测序列中的下一个词。我们将开始一个新的 Weights & Biases 运行，工作类型设置为训练。接下来，我们需要定义一些训练参数，比如训练周期数、学习率、权重衰减，并且非常重要的是，我们将设置 `wandb` 作为报告机制。这意味着您的所有结果将汇集到同一个集中仪表板中。这是您所需要做的一切，以确保指标的流动展示。

[AutoModelForCausalLM](https://huggingface.co/learn/nlp-course/zh-CN/chapter2/3) 会从 checkpoint 自动载入对应的因果语言模型。

```python
# 我们将根据预训练的检查点来训练因果（自回归）语言模型
model = AutoModelForCausalLM.from_pretrained(model_checkpoint);
```

```python
# 启动新的 wandb 运行
run = wandb.init(project='dlai_lm_tuning', job_type="training", anonymous="allow")
```

```python
# 定义训练参数
model_name = model_checkpoint.split("/")[-1]
training_args = TrainingArguments(
    f"{model_name}-finetuned-characters-backstories",
    report_to="wandb", # 我们需要一行来跟踪 wandb 中的实验
    num_train_epochs=1,
    logging_steps=1,
    evaluation_strategy = "epoch",
    learning_rate=1e-4,
    weight_decay=0.01,
    no_cuda=True, # 强制使用 CPU，将改为 use_cpu
)
```

```python
# 我们将使用 HF Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
)
```

```python
# 开始训练
trainer.train()
```

#### 三. 模型训练结果的实时查看和分析

在模型训练过程中，我们可以通过点击链接来实时查看结果。随着时间的推移，我们可以观察到各种指标的变化。其中，我们最关注的指标是训练 loss，我们会持续关注它的变化趋势。在调试模型训练运行时，检查 loss 是否持续下降是非常有用的。因此，您希望看到这个曲线向下并向右移动。

对于一些非常大的语言模型，训练可能需要几天甚至几周的时间。因此，拥有一个可以远程查看图表的功能非常有帮助。这样可以确保我们的模型持续改进，并且有效利用 GPU 资源，避免浪费。

![charts.png](/img/llm-cookbook/figures/charts.png)

| loss0| loss1 
|:------:|:------:|
| ![loss0](/img/llm-cookbook/figures/loss0.png) | ![loss1](/img/llm-cookbook/figures/loss1.png) |

在完成模型训练后，我们将使用该模型生成样本。我们定义了一些 prompt，并使用它们来为我们的角色生成背景故事。接下来，我们创建一个新的表格，用于记录生成的结果。在每个 prompt 上调用 `model.generate` 来生成对应的文本。我们可以在此处传递各种参数，例如 `top_p` 或温度系数（`temperature`），以引导模型生成。生成的结果被添加到表格中，并最终记录在 `wandb` 中。

```python
transformers.logging.set_verbosity_error() # 抑制 tokenizer 警告

prefix = "Generate Backstory based on following information Character Name: "

prompts = [
    "Frogger Character Race: Aarakocra Character Class: Ranger Output: ",
    "Smarty Character Race: Aasimar Character Class: Cleric Output: ",
    "Volcano Character Race: Android Character Class: Paladin Output: ",
]

table = wandb.Table(columns=["prompt", "generation"])
# 在每个 prompt 上调用"model.generate"来生成对应的文本。
for prompt in prompts:
    input_ids = tokenizer.encode(prefix + prompt, return_tensors="pt")
    output = model.generate(input_ids, do_sample=True, max_new_tokens=50, top_p=0.3)
    output_text = tokenizer.decode(output[0], skip_special_tokens=True)
    table.add_data(prefix + prompt, output_text)

wandb.log({'tiny_generations': table})
```

**注意**：LLM 并不总是生成相同的结果。您生成的角色和背景故事可能与视频不同。

```python
wandb.finish()
```

我们可以在仪表板中查看 prompt 以及生成的样本。从中可以观察到，这个小模型存在一些问题。这是可以理解的，因为我们在优化速度而不是性能方面进行了调整。从您所提供的消息和输出中，您可以判断模型的表现是否良好。我们鼓励您提出可能与您特定用例相关的指标，并进行实现和记录。例如，您可以测量唯一单词的数量。在第三个 prompt 生成的样本中，我们可以看到它只使用了三个单词，即 `the tribe of`。这可能不是一个很好的输出。

因此，在下次训练或微调模型时，我们希望您能够利用这些工具更快地获得更好的结果。

![tiny-generations.png](/img/llm-cookbook/figures/tiny-generations.png)

<!-- course-full-migration:llm-cookbook:选修-Evaluating and Debugging-2 -->
## 吴恩达 LLM 课程 · 评估和调试生成式 AI · 第二章 测量权重和偏差 W&B

### 第二章 测量权重和偏差 W&B

在这一节中，我们将学习如何在机器学习训练代码中测量权重和偏差 (Weights and biases)。当我们训练机器学习模型时，很多事情都可能出错。wandb 将帮助我们监控、调试和评估我们的流水线 (pipeline)。  
只需要几行代码，我们就可以试试监控指标，CPU 和 GPU。我们可以对代码进行版本监控，重现模型检查点 (checkpoints)，并在集中式的、交互式的仪表板中可视化预测。  
我们可以进行评估模型、讨论 bugs，并使用可配置报告 (configurable reports) 演示进度。

<div class="toc">
    <ul class="toc-item">
        <li><span><a href="#一将权重和偏差纳入训练过程" data-toc-modified-id="一、将权重和偏差纳入训练过程">一、将权重和偏差纳入训练过程</a></span></li>
        <li><span><a href="#二实战演练——前期准备工作" data-toc-modified-id="二、实战演练——前期准备工作">二、实战演练——前期准备工作</a></span></li>
        <li><span><a href="#三实战演练——使用wandb云平台" data-toc-modified-id="三、实战演练——使用wandb云平台">三、实战演练——使用wandb云平台</a></span></li>
        <li>
        <span><a href="#四实战演练——训练模型" data-toc-modified-id="四、实战演练——训练模型">四、实战演练——训练模型</a></span>
        <ul class="toc-item">
                <li><span><a href="#41同步运行结果" data-toc-modified-id="4.1 同步运行结果">4.1 同步运行结果</a></span></li>
                <li><span><a href="#42项目页" data-toc-modified-id="4.2 项目页">4.2 项目页</a></span></li>
        </ul>
        </li>
    </ul>
</div>

#### 一、将权重和偏差纳入训练过程  
  
首先安装 wandb 库。导入 wandb 库。理想情况下，我们已经在对象中构造了超参数，否则需要将它们一起放到一个配置中。然后启动 wandb。通常情况下，一次运行对应着一次机器学习实验。开始时，我们通过 wandb.init 传递项目名称和配置对象。然后用训练模型的代码继续。当我们到达某点想跟踪和可视化时，可以使用 wandb.log 来记录它们。如果我们用的是 notbook ，建议在最后使用 wandb.finish 。

```python
!pip install wandb
import wandb

# 1. 组织超参数
config = {'learning_rate': 0.001}

# 2. 启动wandb
wandb.init(project='gpt5', config=config)

# 在这里模型训练

# 3. 记录指标来可视化表现
wandb.log({"loss": loss})

# 4. 在notbook里运行时，记得结束
wandb.finish()
```

#### 二、实战演练——前期准备工作  
  
在这个训练脚本中，我们将训练一个精灵分类模型。精灵是一个16\*16像素小图像，我们的目标对精灵分为五类中的一个（图中有一类没画）。

![image.png](/img/llm-cookbook/att/040.png)

```python
# 导入相应库
import math
from pathlib import Path
from types import SimpleNamespace
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from utilities import get_dataloaders

import wandb
```

这里我们定义了一个简单的有两个线性层的分类器模型。

```python
INPUT_SIZE = 3 * 16 * 16
OUTPUT_SIZE = 5
HIDDEN_SIZE = 256
NUM_WORKERS = 2
CLASSES = ["hero", "non-hero", "food", "spell", "side-facing"]
DATA_DIR = Path('./data/')
DEVICE = torch.device("cuda" if torch.cuda.is_available()  else "cpu")

def get_model(dropout):
    "有 Dropout 的简单多层感知机"
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
        nn.BatchNorm1d(HIDDEN_SIZE),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)
    ).to(DEVICE)
```

```python
# 定义一个配置对象来储存我们的超参数
config = SimpleNamespace(
    epochs = 2,
    batch_size = 128,
    lr = 1e-5,
    dropout = 0.5,
    slice_size = 10_000,
    valid_pct = 0.2,
)
```

```python
def train_model(config):
    "用已知的配置来训练模型"
    
    # 启用 wandb 来传递项目名和配置对象
    wandb.init(
        project="dlai_intro",
        config=config,
    )

    # 获取数据
    train_dl, valid_dl = get_dataloaders(DATA_DIR, 
                                         config.batch_size, 
                                         config.slice_size, 
                                         config.valid_pct)
    n_steps_per_epoch = math.ceil(len(train_dl.dataset) / config.batch_size)

    # 一个简单的多层感知机模型
    model = get_model(config.dropout)

    # 制取损失和优化器
    loss_func = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=config.lr)

    example_ct = 0

    for epoch in tqdm(range(config.epochs), total=config.epochs):
        model.train()

        for step, (images, labels) in enumerate(train_dl):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            train_loss = loss_func(outputs, labels)
            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()

            example_ct += len(images)
            metrics = {
                "train/train_loss": train_loss,
                "train/epoch": epoch + 1,
                "train/example_ct": example_ct
            }
            # 记录相应指标
            wandb.log(metrics)
            
        # 计算验证指标，记录上最近epoch的图像
        val_loss, accuracy = validate_model(model, valid_dl, loss_func)
        # 计算训练和验证指标
        val_metrics = {
            "val/val_loss": val_loss,
            "val/val_accuracy": accuracy
        }
        # 记录相应指标
        wandb.log(val_metrics)
    
    # 结束
    wandb.finish()
```

```python
def validate_model(model, valid_dl, loss_func):
    "在验证集上计算模型的表现"
    model.eval()
    val_loss = 0.0
    correct = 0

    with torch.inference_mode():
        for i, (images, labels) in enumerate(valid_dl):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            # 向前传递
            outputs = model(images)
            val_loss += loss_func(outputs, labels) * labels.size(0)

            # 计算准确度并累积
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
            
    return val_loss / len(valid_dl.dataset), correct / len(valid_dl.dataset)
```

#### 三、实战演练——使用 wandb 云平台  

虽然本地也可部署，但有些麻烦！此处介绍云平台使用方法！  
wandb 对个人和学术使用都是免费的，所以鼓励注册！这样，我们就可以跟踪实验结果了。

我们也可以在匿名模式下运行代码  
若想重新登陆请在终端输入 wandb login --relogin

```python
wandb.login(anonymous="allow")
```

第一次登陆会弹出两次弹窗，第一次输入2，在注册后，点击划红线网址，复制API并粘贴至第二次弹窗就成功了

![1.png](/img/llm-cookbook/att/041.png)

#### 四、实战演练——训练模型  

让我们用默认的配置训练模型，并学习在云平台如何查看

```python
train_model(config)
```

##### 4.1 同步运行结果
同步这个运行，在上述结果中 Syncing run 后点击链接

![2.png](/img/llm-cookbook/att/042.png)

##### 4.2 项目页  

我们也可以打开项目页，点击上述结果中 View project at 后面的链接，在这个网页我们可以相关数据

![3.png](/img/llm-cookbook/att/043.png)

此时，val_accuracy 不高，我们可以尝试训练更长时间或者改变学习率来提升模型

```python
# 我们现在改变学习率为1e-4 
# 然后我们看看这会怎样影响我们的结果
config.lr = 1e-4
train_model(config)
```

在项目界面，我们可以自行探索相关事项！！！  
我们在下面尝试改变其他超参数，然后在项目页面一起比较结果！！！

```python
config.dropout = 0.1
config.epochs = 1
train_model(config)
```

```python
config.lr = 1e-3
train_model(config)
```

比较所有训练，我们关注到2次结果的train_loss很低而且val_accuracy结果很好

![4.png](/img/llm-cookbook/att/044.png)

![5.png](/img/llm-cookbook/att/045.png)

我也可以采用另一种方式来查看结果，点击 Expand

![6.png](/img/llm-cookbook/att/046.png)

在这里，你可以通过“三个点”进行相关操作。另外，由于我们对 accuracy 感兴趣，可以点击 Columns，搜索 accuracy 后可以进行相关固定 (Pin)，返回先前页面便可以查看到置顶的数据。最后，点击右上角的 Collapse 即可退出该页面。

![7.png](/img/llm-cookbook/att/047.png)

![8.png](/img/llm-cookbook/att/048.png)

![9.png](/img/llm-cookbook/att/049.png)

另外，我们也可以进行筛选和排序

![10.png](/img/llm-cookbook/att/050.png)

![11.png](/img/llm-cookbook/att/051.png)

最后，我们可以查看最好结果的训练相关信息

![12.png](/img/llm-cookbook/att/052.png)

![13.png](/img/llm-cookbook/att/053.png)

<!-- course-full-migration:llm-cookbook:选修-Evaluating and Debugging-3 -->
## 吴恩达 LLM 课程 · 评估和调试生成式 AI · 第三章 训练一个扩散模型

### 第三章 训练一个扩散模型

在本notebook中，我们将使用 W&B 来训练扩散模型。 我们将使用[扩散模型如何工作](https://www.deeplearning.ai/short-courses/how-diffusion-models-work/)”课程中的 Lab3 笔记本。 我们将添加：

* 记录训练损失和指标
* 在训练期间从模型中采样并将样本上传到 W&B
* 将模型保存到 W&B

```python
from types import SimpleNamespace #是一种简单的命名空间来存储和访问数据的库
from pathlib import Path
from tqdm.notebook import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from utilities import * #实现DDPM、DDIM的一些库

import wandb
```

![image.png](/img/llm-cookbook/att/054.png)

假设你想做一个以文生图的模型，你的目的是给一段文字，再随便给一张图（比如一张噪声），这个模型能帮你产出符合文字描述的逼真图片。在这个目的实现的过程中，首先需要模型为你生成一张逼真的图片，然后模型基于你的文字描述进行修正，进一步生成你想要的图。在此过程中，DDPM(Denoising Diffusion Probalistic Models)的作用就是学习训练数据的分布，尽可能生产符合数据分布的真实图片。

![image.png](/img/llm-cookbook/att/055.png)
神经网络学习预测噪声——真正学习非噪声的分布
对每个图像进行随机时间步长（噪声级别）采样，以更稳定地训练。每一个time_step中都sample一次随机噪声，最终每一次添加的噪声都是一个标准高斯分布。

```python
#登录wb网站
wandb.login(anonymous="allow")
```

![image.png](/img/llm-cookbook/att/056.png)
使用wb的账户的api key就可以链接到wb官网

```python
# 我们正在将要记录的参数存储到 wandb
DATA_DIR = Path('./data/')
SAVE_DIR = Path('./data/weights/')
SAVE_DIR.mkdir(exist_ok=True, parents=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

config = SimpleNamespace(
    # 超参数设置
    num_samples = 30,

    # 扩散模型超参数 
    timesteps = 500,#采样的步长，步长越大，采样时间越长，步长和图片质量没有直接联系
    beta1 = 1e-4,#采样因子
    beta2 = 0.02,#采样因子

    # 网络超参数 
    n_feat = 64, # 64个隐藏层特征
    n_cfeat = 5, # 上下文向量的大小为 5
    height = 16, # 16x16 image
    
    # 训练超参数
    batch_size = 100,
    n_epoch = 32,
    lrate = 1e-3,
)
```

设置 DDPM 噪声调度器和采样器（与扩散课程中的相同）。
* perturb_input：在时间表上相应的时间步长向输入图像添加噪声
* Sample_ddpm_context：使用 DDPM 采样器生成图像，我们将在训练期间使用此函数定期从模型中采样并查看训练进展情况

```python
# 设置 ddpm 采样器功能，通过不同的时间步添加标准高斯分布噪声
perturb_input, sample_ddpm_context = setup_ddpm(config.beta1, #采样因子
                                                config.beta2, #采样因子
                                                config.timesteps, #时间步
                                                DEVICE)
```

```python
'''
DDPM UNet是一个典型的Encoder-Decoder结构，在Encoder中，我们压缩图片大小，
逐步提取图片特征；在Decoder中，我们逐步还原图片大小。
由于压缩图片可能会损失掉信息，因此在decoder做还原时，我们会拼接Encoder层对应的特征图（skip connection），
尽量减少信息损失
'''
# 构建模型 unet构建，去噪过程，这一步中我们训练一个UNet架构的去噪模型
nn_model = ContextUnet(in_channels=3, #输入通道数
                       n_feat=config.n_feat, #中间特征图数
                       n_cfeat=config.n_cfeat, #类别数
                       height=config.height).to(DEVICE)
```

```python
# 加载数据集和定义的超参数
dataset = CustomDataset.from_np(path=DATA_DIR)
dataloader = DataLoader(dataset, 
                        batch_size=config.batch_size, 
                        shuffle=True)
optim = torch.optim.Adam(nn_model.parameters(), lr=config.lrate)
```

我们选择一个固定的上下文向量，每个类别有 6 个样本来指导我们的扩散，加噪过程就是通过给一张图片执行多个时间步进行添加高斯噪声

```python
# Noise向量
# x_T ~ N(0, 1), 样本初始噪声
noises = torch.randn(config.num_samples, 3, 
                     config.height, config.height).to(DEVICE)  

# 用于采样的固定上下文向量，不同的样本进行扩散
ctx_vector = F.one_hot(torch.tensor([0,0,0,0,0,0,   # hero
                                     1,1,1,1,1,1,   # non-hero
                                     2,2,2,2,2,2,   # food
                                     3,3,3,3,3,3,   # spell
                                     4,4,4,4,4,4]), # side-facing 
                       5).to(DEVICE).float()
```

```python
# 初始化一个wandb
run = wandb.init(project="dlai_sprite_diffusion", 
                 job_type="train", 
                 config=config)

# 上传相关信息到wb
config = wandb.config

for ep in tqdm(range(config.n_epoch), leave=True, total=config.n_epoch):
    # 选择train模式
    nn_model.train()
    optim.param_groups[0]['lr'] = config.lrate*(1-ep/config.n_epoch)
    
    pbar = tqdm(dataloader, leave=False)
    for x, c in pbar:   # x: 图片  c: 上下文
        optim.zero_grad()
        x = x.to(DEVICE)
        c = c.to(DEVICE)   
        context_mask = torch.bernoulli(torch.zeros(c.shape[0]) + 0.8).to(DEVICE)#创建mask矩阵
        c = c * context_mask.unsqueeze(-1)        
        noise = torch.randn_like(x)#随机噪声样本
        t = torch.randint(1, config.timesteps + 1, (x.shape[0],)).to(DEVICE) #初始化时间步
        x_pert = perturb_input(x, t, noise) #按照时间步添加噪声     
        pred_noise = nn_model(x_pert, t / config.timesteps, c=c)   #生成扩散结果
        loss = F.mse_loss(pred_noise, noise)
        loss.backward()    
        optim.step()

        wandb.log({"loss": loss.item(),
                   "lr": optim.param_groups[0]['lr'],
                   "epoch": ep})

    # 定时保存训练的模型
    if ep%4==0 or ep == int(config.n_epoch-1):
        nn_model.eval()
        ckpt_file = SAVE_DIR/f"context_model.pth"
        torch.save(nn_model.state_dict(), ckpt_file)

        artifact_name = f"{wandb.run.id}_context_model"
        at = wandb.Artifact(artifact_name, type="model")
        at.add_file(ckpt_file)
        wandb.log_artifact(at, aliases=[f"epoch_{ep}"])

        samples, _ = sample_ddpm_context(nn_model, 
                                         noises, 
                                         ctx_vector[:config.num_samples])
        wandb.log({
            "train_samples": [
                wandb.Image(img) for img in samples.split(1)
            ]})
        
# finish W&B run
wandb.finish()
```

最终通过wb可以看到DDPM是如何通过不同的时间步进行采样，最终生产一张逼真的照片

![image.png](/img/llm-cookbook/att/062.png)
![image.png](/img/llm-cookbook/att/057.png)
![image.png](/img/llm-cookbook/att/058.png)
![image.png](/img/llm-cookbook/att/059.png)
![image.png](/img/llm-cookbook/att/060.png)
![image.png](/img/llm-cookbook/att/061.png)
登录wb官网就可以看到训练的可视化信息

<!-- course-full-migration:llm-cookbook:选修-Evaluating and Debugging-4 -->
## 吴恩达 LLM 课程 · 评估和调试生成式 AI · 第四章 评估一个扩散模型

### 第四章 评估一个扩散模型

在本次实验中，我们将从之前训练的扩散模型中进行采样。

* 我们将比较 DDPM 和 DDIM 采样器的样本
* 使用条件扩散模型可视化混合样品
  

#### 一、初始化

```python
from pathlib import Path
from types import SimpleNamespace #是一种简单的命名空间来存储和访问数据的库
import torch
import torch.nn.functional as F
import numpy as np
from utilities import * #实现DDPM、DDIM的一些库

import wandb
```

```python
#登录wb网站
wandb.login(anonymous="allow")
```

![image.png](/img/llm-cookbook/att/063.png)
使用wb的账户的api key就可以链接到wb官网

设置 DDPM 噪声调度器和采样器（与扩散课程中的相同）。
* perturb_input：在时间表上相应的时间步长向输入图像添加噪声
* Sample_ddpm_context：使用 DDPM 采样器生成图像，我们将在训练期间使用此函数定期从模型中采样并查看训练进展情况

```python
# Wandb 参数
MODEL_ARTIFACT = "dlai-course/model-registry/SpriteGen:latest"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

config = SimpleNamespace(
    # 超参数
    num_samples = 30,
    
    # ddpm 采样层参数 
    timesteps = 500,#采样的步长，步长越大，采样时间越长，步长和图片质量没有直接联系
    beta1 = 1e-4,#采样因子
    beta2 = 0.02,#采样因子
    
    # ddim sampler hp
    ddim_n = 25,
    
    # 网络超参数
    height = 16,# 16x16 image
)
```

在上一个notebook中，我们将最佳模型保存为 wandb Artifact（我们在运行期间存储文件的方式）。 我们现在将从 wandb 加载模型并设置采样循环。

```python
def load_model(model_artifact_name):
    "下载模型"
    api = wandb.Api()
    artifact = api.artifact(model_artifact_name, type="model")
    model_path = Path(artifact.download())

    # 从wb恢复model历史信息
    producer_run = artifact.logged_by()

    # 加载模型训练历史
    model_weights = torch.load(model_path/"context_model.pth", 
                               map_location="cpu")

    # 创建模型
    model = ContextUnet(in_channels=3, 
                        n_feat=producer_run.config["n_feat"], 
                        n_cfeat=producer_run.config["n_cfeat"], 
                        height=producer_run.config["height"])
    
    # 加载模型权重
    model.load_state_dict(model_weights)

    # 评估模型
    model.eval()
    return model.to(DEVICE)
```

```python
nn_model = load_model(MODEL_ARTIFACT)
```

#### 二、采样
在diffusion过程中，模型从数据分布上采样出一个噪声，然后在去噪过程中预测这个噪声，这样就能把梯度传递到了高斯分布的均值和方差中，使得模型在预测噪声的过程中习得真实图片的分布。我们将采样并将生成的样本记录到 wandb。

```python
#设置 ddpm 采样器功能
_, sample_ddpm_context = setup_ddpm(config.beta1, #采样因子
                                    config.beta2, #采样因子
                                    config.timesteps, #时间步
                                    DEVICE)
```

让我们定义一组噪声和一个上下文向量作为条件。

```python
# Noise向量
# x_T ~ N(0, 1), 样本初始噪声
noises = torch.randn(config.num_samples, 3, 
                     config.height, config.height).to(DEVICE)  
# 用于采样的固定上下文向量，不同的样本进行扩散
ctx_vector = F.one_hot(torch.tensor([0,0,0,0,0,0,   # hero
                                     1,1,1,1,1,1,   # non-hero
                                     2,2,2,2,2,2,   # food
                                     3,3,3,3,3,3,   # spell
                                     4,4,4,4,4,4]), # side-facing 
                       5).to(DEVICE).float()
```

```python
#设置 ddpm 采样器功能
sample_ddim_context = setup_ddim(config.beta1, #采样因子
                                 config.beta2, #采样因子
                                 config.timesteps, #时间步
                                 DEVICE)
```

#### 三、DDPM和DDIM对比：
分别使用DDPM和DDIM的方式进行扩散，对比两者的效果

```python
#数组来跟踪生成的绘图步骤，记录不同噪声添加过程的上下文采样结果
'''
nn_model:评估噪声、时间步、上下文关系的模型
noises:添加的高斯噪声
ctx_vector:上下文向量
'''
ddpm_samples, _ = sample_ddpm_context(nn_model, noises, ctx_vector)
```

```python
#对于 DDIM，我们可以通过 n 参数控制步长
'''
nn_model:评估噪声、时间步、上下文关系的模型
noises:添加的高斯噪声
ctx_vector:上下文向量
'''
ddim_samples, _ = sample_ddim_context(nn_model, #评估噪声、时间步、上下文关系的模型
                                      noises, #噪声
                                      ctx_vector, #上下文向量
                                      n=config.ddim_n)
```

在表格上可视化
让我们创建一个 wandb.Table 来存储我们的相关数据

```python
table = wandb.Table(columns=["input_noise", "ddpm", "ddim", "class"])
```

我们可以将行一一添加到表中，我们还将图像投射到 wandb.Image 中，以便我们可以在 UI 中正确渲染它们

```python
#分别添加DDPM和DDIM的采样结果
for noise, ddpm_s, ddim_s, c in zip(noises, #高斯噪声
                                    ddpm_samples, #DDPM的采样结果
                                    ddim_samples, #DDIM的采样结果
                                    to_classes(ctx_vector)):
    
    # 逐行添加数据到表中
    table.add_data(wandb.Image(noise),
                   wandb.Image(ddpm_s), 
                   wandb.Image(ddim_s),
                   c)
```

```python
# 初始化wb
with wandb.init(project="dlai_sprite_diffusion", 
                job_type="samplers_battle", 
                config=config):
    
    wandb.log({"samplers_table":table})
```

![image.png](/img/llm-cookbook/att/069.png)
![image.png](/img/llm-cookbook/att/064.png)
在wb官网就能看到相关的可视化信息，分别看到DDPM和DDIM两者的扩散结果
![image.png](/img/llm-cookbook/att/065.png)
![image.png](/img/llm-cookbook/att/066.png)
![image.png](/img/llm-cookbook/att/067.png)
![image.png](/img/llm-cookbook/att/068.png)

<!-- course-full-migration:llm-cookbook:选修-Evaluating and Debugging-5 -->
## 吴恩达 LLM 课程 · 评估和调试生成式 AI · 第五章 大语言模型评估以及用 W&B 追踪 Evaluation and Tracing

### 第五章 大语言模型评估以及用 W&B 追踪 Evaluation and Tracing  

我们会探究三个例子：  
一、联合使用大语言模型 API 和 wandb 表格  
二、用追踪器 (Tracer) 追踪大语言模型链  
三、追踪 Langchain 代理 (agent)

<div class="toc">
    <ul class="toc-item">
        <li><span><a href="#一使用表格进行评估" data-toc-modified-id="一、使用表格进行评估">一、使用表格进行评估</a></span></li>
        <li><span><a href="#二使用追踪器来记录更复杂的链" data-toc-modified-id="二、使用追踪器来记录更复杂的链">二、使用追踪器来记录更复杂的链</a></span></li>
        <li><span><a href="#三Langchain 代理" data-toc-modified-id="三、Langchain 代理">三、Langchain 代理</a></span></li>
    </ul>
</div>

#### 一、使用表格进行评估  

本节中，我们会调用 OpenAI 的大语言模型来生成我们游戏资产的名字。我们会使用 W&B 表格来进行评估。

在这种情况下，我们将遵循一个简单的工作流程。首先，我们会设计系统和用户 Prompt。之后调用 OpenAI 的 API。随着 API 响应，我们会解析结果，并用 wandb 表格进行记录。

![1.png](/img/llm-cookbook/att/070.png)

```python
# 导入相应的库
import os
import random
import time
import datetime

import openai

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential, # 为指数回退 (for exponential backoff)
)  
import wandb
from wandb.sdk.data_types.trace_tree import Trace
```

```python
# 获取 OpenAI 的 API
import openai

# 您的OpenAI-API
openai.api_key = 'sk-XXX'
```

```python
# 定义相应变量
PROJECT = "dlai_llm"
MODEL_NAME = "gpt-3.5-turbo"
```

```python
# 登陆wandb
wandb.login(anonymous="allow")
```

```python
# 初始化
run = wandb.init(project=PROJECT, job_type="generation")
```

##### 简单的生成

使用 OpenAI 的 `ChatCompletion` 来为游戏资产 (game assets) 生成名字，然乎在 W&B 表格中保存生成。

```python
@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def completion_with_backoff(**kwargs):
    "这个函数能避免速率限制 (rate limits)"
    
    return openai.ChatCompletion.create(**kwargs)
```

这里我们定义一个函数，包含系统和用户 Prompt 和 W&B 表格。我们会使用 `completion_with_backoff` 函数来收集回答。另外，我们也会在每次回答后追踪开始时间和结束时间。对于每个生成的回答，我们会打印出结果。如果我们运行了很多实验，那么打印出的结果就不是很有效。而这也是我们为什么要将所有输出记录到一个表里面。

```python
def generate_and_print(system_prompt, user_prompt, table, n=5):
    messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    start_time = time.time()
    responses = completion_with_backoff(
        model=MODEL_NAME,
        messages=messages,
        n = n,
        )
    elapsed_time = time.time() - start_time
    for response in responses.choices:
        generation = response.message.content
        print(generation)
    table.add_data(system_prompt,
                user_prompt,
                [response.message.content for response in responses.choices],
                elapsed_time,
                datetime.datetime.fromtimestamp(responses.created),
                responses.model,
                responses.usage.prompt_tokens,
                responses.usage.completion_tokens,
                responses.usage.total_tokens
                )
```

接下来，我们定义了系统 Prompt，它要语言模型变成一个有创造力的撰稿人，能根据类别为游戏资产生成名称。

```python
system_prompt = """You are a creative copywriter.
You're given a category of game asset, \
and your goal is to design a name of that asset.
The game is set in a fantasy world \
where everyone laughs and respects each other, 
while celebrating diversity."""
```

```python
system_prompt_cn = """你是一个有创意的撰稿人。 \
根据给定的游戏资产类别， \
你的目标是为该资产设计一个名称。 \
游戏设定在一个幻想的世界里，每个人都很快乐且互相尊重，同时庆祝多样性。"""
```

```python
# 定义包含要追踪的列名的 W&B 表格
columns = ["system_prompt", "user_prompt", "generations", "elapsed_time", "timestamp",\
            "model", "prompt_tokens", "completion_tokens", "total_tokens"]
table = wandb.Table(columns=columns)
```

然后，我们让用户 Prompt 从 hero 开始，看看模型能生成什么

```python
user_prompt = "hero"
generate_and_print(system_prompt, user_prompt, table)
```

```python
user_prompt_cn = "英雄"
generate_and_print(system_prompt_cn, user_prompt_cn, table)
```

接着，我们让用户 Prompt 为 jewel，看看模型能生成什么

```python
user_prompt = "jewel"
generate_and_print(system_prompt, user_prompt, table)
```

```python
user_prompt_cn = "珠宝"
generate_and_print(system_prompt_cn, user_prompt_cn, table)
```

现在，我们记录这个表然后到 wandb 里面看看

```python
wandb.log({"simple_generations": table})
run.finish()
```

打开上述结果第二行的网址，并加上1列成本/cost (token数量*0.0000015)

![2.png](/img/llm-cookbook/att/071.png)

![3.png](/img/llm-cookbook/att/072.png)

![4.png](/img/llm-cookbook/att/073.png)

#### 二、使用追踪器来记录更复杂的链

我们如何获取更有创意的输出？让我们设计一个大语言链，它首先将随机选择一个虚幻世界，然后生成角色名字。我们将演示如何在这样的场景里使用追踪器 (Tracer)。我们将记录输入与输出、开始和结束时间、OpenAI 调用是否成功、token 使用量和额外的元数据。

我们的链会包括两部分。第一步是选择一个虚拟世界，我们将称之为 World Picker。当我们使用这个工具时，我们将跟踪各个方面，例如输入、输出、开始和结束时间、结果，以及操作是否成功。然后将输出(即虚拟世界)传递给链中的下一步，该步骤会生成描述。此步骤有另一组输出和输入，以及它们在最终结果中的开始和结束时间让我们跟踪。这两个步骤都将作为跨度 (span) 进行跟踪。它们将成为 MyChain Trace 的一部分，这将使我们能够理解和分析此工作流程。

![5.png](/img/llm-cookbook/att/074.png)

我们先生成三个 worlds，并随机选择

```python
worlds = [
    "a mystic medieval island inhabited by intelligent and funny frogs",
    "a modern castle sitting on top of a volcano in a faraway galaxy",
    "a digital world inhabited by friendly machine learning engineers"
]
```

```python
worlds_cn = [
    "一个神秘的中世纪岛屿，居住着聪明有趣的青蛙",
    "一座坐落在遥远星系火山顶上的现代城堡",
    "一个由友好的机器学习工程师居住的数字世界"
]
```

```python
# 定义配置
model_name = "gpt-3.5-turbo"
temperature = 0.7
system_message = """You are a creative copywriter. 
You're given a category of game asset and a fantasy world.
Your goal is to design a name of that asset.
Provide the resulting name only, no additional description.
Single name, max 3 words output, remember!"""
system_message_cn = """你是一个有创意的撰稿人。给你一个游戏资产类别和一个幻想世界。您的目标是为该资产设计一个名称。只提供结果名称，不提供其他描述。单一名称，最多3个字输出，记住!"""
```

```python
def run_creative_chain(query):
    # 部分1 - 链开始了
    start_time_ms = round(datetime.datetime.now().timestamp() * 1000)

    # 我们会从顶层的 root span 开始
    root_span = Trace(
          name="MyCreativeChain",
          kind="chain",
          start_time_ms=start_time_ms,
          metadata={"user": "student_1"},
          model_dict={"_kind": "CreativeChain"}
          )

    # 部分2 - 链随机选择一个虚幻世界
    time.sleep(3)
    world = random.choice(worlds)
    expanded_prompt = f'Game asset category: {query}; fantasy world description: {world}'
    tool_end_time_ms = round(datetime.datetime.now().timestamp() * 1000)

    # 创建一个tool span
    tool_span = Trace(
          name="WorldPicker",
          kind="tool",
          status_code="success",
          start_time_ms=start_time_ms,
          end_time_ms=tool_end_time_ms,
          inputs={"input": query},
          outputs={"result": expanded_prompt},
          model_dict={"_kind": "tool", "num_worlds": len(worlds)}
          )

    # 将上面的 tool span 添加为 root span 的子
    root_span.add_child(tool_span)

    # 部分3 - 将工具 span 的输出传递至大语言模型链
    messages=[
      {"role": "system", "content": system_message},
      {"role": "user", "content": expanded_prompt}
    ]

    response = completion_with_backoff(model=model_name,
                                       messages=messages,
                                       max_tokens=12,
                                       temperature=temperature)   

    llm_end_time_ms = round(datetime.datetime.now().timestamp() * 1000)
    response_text = response["choices"][0]["message"]["content"]
    token_usage = response["usage"].to_dict()

    llm_span = Trace(
          name="OpenAI",
          kind="llm",
          status_code="success",
          metadata={"temperature":temperature,
                    "token_usage": token_usage, 
                    "model_name":model_name},
          start_time_ms=tool_end_time_ms,
          end_time_ms=llm_end_time_ms,
          inputs={"system_prompt":system_message, "query":expanded_prompt},
          outputs={"response": response_text},
          model_dict={"_kind": "Openai", "engine": response["model"], "model": response["object"]}
          )

    # 将大模型 span 添加为链 span的子
    root_span.add_child(llm_span)

    # 更新链 span 的输入和输出
    root_span.add_inputs_and_outputs(
          inputs={"query":query},
          outputs={"response": response_text})

    # u更新链 span 的结束时间
    root_span.end_time_ms = llm_end_time_ms

    # 部分4 - 通过记录 root span 来记录所有 spans 到 W&B 表
    root_span.log(name="creative_trace")
    print(f"Result: {response_text}")
```

```python
def run_creative_chain_cn(query):
    # 部分1 - 链开始了
    start_time_ms = round(datetime.datetime.now().timestamp() * 1000)

    # 我们会从顶层的 root span 开始
    root_span = Trace(
          name="MyCreativeChain",
          kind="chain",
          start_time_ms=start_time_ms,
          metadata={"user": "student_1"},
          model_dict={"_kind": "CreativeChain"}
          )

    # 部分2 - 链随机选择一个虚幻世界
    time.sleep(3)
    world = random.choice(worlds_cn)
    expanded_prompt = f'Game asset category: {query}; fantasy world description: {world}'
    tool_end_time_ms = round(datetime.datetime.now().timestamp() * 1000)

    # 创建一个tool span
    tool_span = Trace(
          name="WorldPicker",
          kind="tool",
          status_code="success",
          start_time_ms=start_time_ms,
          end_time_ms=tool_end_time_ms,
          inputs={"input": query},
          outputs={"result": expanded_prompt},
          model_dict={"_kind": "tool", "num_worlds": len(worlds)}
          )

    # 将上面的 tool span 添加为 root span 的子
    root_span.add_child(tool_span)

    # 部分3 - 将工具 span 的输出传递至大语言模型链
    messages=[
      {"role": "system", "content": system_message_cn},
      {"role": "user", "content": expanded_prompt}
    ]

    response = completion_with_backoff(model=model_name,
                                       messages=messages,
                                       max_tokens=12,
                                       temperature=temperature)   

    llm_end_time_ms = round(datetime.datetime.now().timestamp() * 1000)
    response_text = response["choices"][0]["message"]["content"]
    token_usage = response["usage"].to_dict()

    llm_span = Trace(
          name="OpenAI",
          kind="llm",
          status_code="success",
          metadata={"temperature":temperature,
                    "token_usage": token_usage, 
                    "model_name":model_name},
          start_time_ms=tool_end_time_ms,
          end_time_ms=llm_end_time_ms,
          inputs={"system_prompt":system_message, "query":expanded_prompt},
          outputs={"response": response_text},
          model_dict={"_kind": "Openai", "engine": response["model"], "model": response["object"]}
          )

    # 将大模型 span 添加为链 span的子
    root_span.add_child(llm_span)

    # 更新链 span 的输入和输出
    root_span.add_inputs_and_outputs(
          inputs={"query":query},
          outputs={"response": response_text})

    # u更新链 span 的结束时间
    root_span.end_time_ms = llm_end_time_ms

    # 部分4 - 通过记录 root span 来记录所有 spans 到 W&B 表
    root_span.log(name="creative_trace")
    print(f"Result: {response_text}")
```

```python
# 开启新的 W&B 表
wandb.init(project=PROJECT, job_type="generation")
```

```python
# 运行
run_creative_chain("hero")
```

```python
# 运行
run_creative_chain_cn("英雄")
```

```python
# 运行
run_creative_chain("jewel")
```

```python
# 运行
run_creative_chain_cn("珠宝")
```

```python
wandb.finish()
```

我们打开上述结果第二行的网址，查看相关结果！点击 World Picker 和 OpenAI，我们可以看到背后相应的过程！！！

![6.png](/img/llm-cookbook/att/075.png)

![7.png](/img/llm-cookbook/att/076.png)

![8.png](/img/llm-cookbook/att/077.png)

#### 三、Langchain 代理

在第三个场景，我们会介绍一个能使用像 WorldPicker 和 NameValidator 工具来想出最终名字的代理。我们同样会在这里使用 LangChain 并且会阐述其 W&B 整合。

与每个步骤都是预先确定和固定的链相反，代理使用大语言模型推理并决定采取什么步骤或使用什么工具。在演示中，我们会看到代理更加不可预测。它不太确定，因此更难调试，所以使用追踪程序将会很有帮助。除了 WorldPicker 工具之外，这次我们将让代理使用一个新的工具 NameValidator 来检查名称是否合适。

![9.png](/img/llm-cookbook/att/078.png)

```python
# 导入需要的库
from langchain.agents import AgentType, initialize_agent
from langchain.chat_models import ChatOpenAI
from langchain.tools import BaseTool

from typing import Optional

from langchain.callbacks.manager import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
```

```python
# 初始化
wandb.init(project=PROJECT, job_type="generation")
```

```python
# 这将设置跟踪，因此会自动记录这些跟踪
os.environ["LANGCHAIN_WANDB_TRACING"] = "true"
```

```python
class WorldPickerTool(BaseTool):
    # 随机返回列表中的一种选择
    
    name = "pick_world"
    description = "pick a virtual game world for your character or item naming"
    worlds = [
                "a mystic medieval island inhabited by intelligent and funny frogs",
                "a modern anthill featuring a cyber-ant queen and her cyber-ant-workers",
                "a digital world inhabited by friendly machine learning engineers"
            ]

    def _run(
        self, query: str, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """使用 tool"""
        time.sleep(1)
        return random.choice(self.worlds)

    async def _arun(
        self, query: str, run_manager: Optional[AsyncCallbackManagerForToolRun] = None
    ) -> str:
        """不同时使用 tool"""
        raise NotImplementedError("pick_world does not support async")
        
class NameValidatorTool(BaseTool):
    # 检查 query 或 name 是否少于20个字符
    
    name = "validate_name"
    description = "validate if the name is properly generated"

    def _run(
        self, query: str, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """使用 tool"""
        time.sleep(1)
        if len(query) < 20:
            return f"This is a correct name: {query}"
        else:
            return f"This name is too long. It should be shorter than 20 characters."

    async def _arun(
        self, query: str, run_manager: Optional[AsyncCallbackManagerForToolRun] = None
    ) -> str:
        """不同时使用 tool"""
        raise NotImplementedError("validate_name does not support async")
```

```python
class WorldPickerTool_cn(BaseTool):
    # 随机返回列表中的一种选择
    
    name = "pick_world"
    description = "为命名或角色选择一个虚拟的游戏世界"
    worlds = [
                "一个神秘的中世纪岛屿，居住着聪明有趣的青蛙",
                "一个现代蚁丘，有一个网络蚁女王和她的网络蚁工",
                "一个由友好的机器学习工程师居住的数字世界"
            ]

    def _run(
        self, query: str, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """使用 tool"""
        time.sleep(1)
        return random.choice(self.worlds)

    async def _arun(
        self, query: str, run_manager: Optional[AsyncCallbackManagerForToolRun] = None
    ) -> str:
        """不同时使用 tool"""
        raise NotImplementedError("pick_world 不支持异步")
        
class NameValidatorTool_cn(BaseTool):
    # 检查 query 或 name 是否少于20个字符
    
    name = "validate_name"
    description = "验证名称是否正确生成"

    def _run(
        self, query: str, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """使用 tool"""
        time.sleep(1)
        if len(query) < 20:
            return f"这是正确名字: {query}"
        else:
            return f"这个名字太长了，它应该少于20个字符"

    async def _arun(
        self, query: str, run_manager: Optional[AsyncCallbackManagerForToolRun] = None
    ) -> str:
        """不同时使用 tool"""
        raise NotImplementedError("validate_name 不支持异步")
```

```python
# 实例化大模型
llm = ChatOpenAI(temperature=0.7, openai_api_key=openai.api_key)
```

```python
# 生成可选择工具的list、生成代理
tools = [WorldPickerTool(), NameValidatorTool()]
agent = initialize_agent(
    tools, 
    llm, 
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    handle_parsing_errors=True,
    verbose=True
)
```

```python
# 生成可选择的工具库变量、生成代理
tools_cn = [WorldPickerTool_cn(), NameValidatorTool_cn()]
agent_cn = initialize_agent(
    tools_cn, 
    llm, 
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    handle_parsing_errors=True,
    verbose=True
)
```

```python
# 输入、运行
agent.run(
    "Find a virtual game world for me and imagine the name of a hero in that world"
)
```

```python
# 输入、运行
agent_cn.run(
    "为我找一个虚拟的游戏世界，想象一下那个世界里英雄的名字"
)
```

```python
# 输入、运行
agent.run(
    "Find a virtual game world for me and imagine the name of a jewel in that world"
)
```

```python
# 输入、运行
agent_cn.run(
    "为我找一个虚拟的游戏世界，想象一下那个世界里一颗宝石的名字"
)
```

```python
# 输入、运行
agent.run(
    "Find a virtual game world for me and imagine the name of food in that world."
)
```

```python
# 输入、运行
agent_cn.run(
    "给我找一个虚拟的游戏世界，想象一下这个世界里食物的名字。"
)
```

```python
wandb.finish()
```

打开上述结果第三行网址，查看结果！点击相应板块，你可以查看背后的相应过程！！！

![10.png](/img/llm-cookbook/att/079.png)

**注意**：大语言模型输出是可变的，所以结果可能每次不一致。

## 推荐学习资源

- [OpenTelemetry 官方文档](https://opentelemetry.io/docs/)
- [Google SRE Book：监控与告警](https://sre.google/sre-book/monitoring-distributed-systems/)
- [Prometheus 官方文档](https://prometheus.io/docs/)

## 关联技能点

→ `observability`、`model-monitor`、`mlops`、`rt-loop`、`agent-eval`

<!-- merge:observability -->

## 并入：LLM 全链路追踪

### 技能概述

LLM 应用（尤其 Agent/RAG）是一次调用里套着多次模型请求、工具调用、检索、重试的复杂链路，出问题时"为什么这么答、哪步慢、花了多少钱"很难查。**LLM 追踪（Tracing）**把一次请求记录成树状的 **span 调用链**，每个 span 记录输入/输出、耗时、token、成本、状态，支撑调试、评估和优化。代表工具：LangSmith、Langfuse、Phoenix（Arize）。

主线：**trace/span 模型 → 埋点接入 → 工具对比 → 轨迹分析（耗时/成本/质量归因）→ 评估与回归闭环**。

```mermaid
flowchart TD
    A[用户请求] --> B[Trace 一次完整调用]
    B --> C[Span 树]
    C --> C1[Agent 决策 span]
    C --> C2[LLM 调用 span<br/>prompt/输出/token/耗时]
    C --> C3[工具调用 span]
    C --> C4[检索 RAG span]
    C1 & C2 & C3 & C4 --> D[可视化调用链]
    D --> E[分析<br/>耗时归因/成本/错误定位]
    E --> F[评估与回归<br/>数据集/人工反馈]
    F --> G[优化 prompt/模型/流程]
```

### Trace / Span 模型

一次用户请求 = 一个 **Trace**（顶层），内部嵌套多个 **Span**（一段有开始/结束的操作）：Agent 规划、每次 LLM 调用、每次工具调用、向量检索等。Span 记录：
- 类型（llm/tool/retriever/chain）、父子关系；
- 输入/输出（prompt、生成结果、检索文档）；
- 元数据：模型名、token 用量（in/out）、延迟、成本、状态码；
- 标签/反馈（用户点赞、人工评分）。

这就是 OpenTelemetry 的 span 概念在 LLM 场景落地，便于标准化与对接现有 APM。

### 工具对比

| 工具 | 特点 | 适合 |
| --- | --- | --- |
| LangSmith | LangChain 官方、与生态深度集成、评估强 | LangChain 技术栈 |
| Langfuse | 开源可自托管、框架无关、成本低 | 私有化/多框架 |
| Phoenix (Arize) | 开源、可视化 embedding/轨迹、评估调试强 | 可观测+数据分析 |
| OpenTelemetry GenAI | 标准协议 | 对接企业 APM |

选型看：是否自托管（数据合规）、是否绑定框架、成本（按 trace 计费）、评估能力、与现有监控集成。

### 轨迹分析

有了调用链就能做**归因**：
- **耗时归因**：哪个 span 最慢（模型推理/工具等待/检索），对症优化；
- **成本归因**：按 trace/用户/功能统计 token 与费用，发现异常调用；
- **错误定位**：失败发生在哪一步、输入是什么，复现并修 prompt/工具；
- **质量评估**：对 trace 采样打分（人工或 LLM-as-judge），构建评估数据集，回归测试防退化（见 `llm-eval`）。

**采样**：全量记录成本高，按率采样或只记录异常/慢请求。**隐私**：prompt/输出可能含敏感信息，需脱敏与访问控制。

### 代码：Langfuse 埋点

```python
from langfuse import Langfuse
lf = Langfuse()   # 或用装饰器 @observe

with lf.trace(name="qa", user_id="u123") as trace:
    with trace.span(name="retrieve") as sp:
        docs = retriever.invoke("什么是分布偏移")
        sp.end(output={"n": len(docs)})
    with trace.span(name="llm") as sp:
        ans = llm.invoke(build_prompt(docs))
        sp.end(output=ans, metadata={"model": "gpt-4o-mini"})
    trace.score(name="relevance", value=0.9)   # 反馈打分
```

### 面试追问链

- **Q：为什么要做 LLM 追踪？** → 链路复杂、黑盒，需定位错误、归因耗时/成本、支撑评估与优化。
- **Q：trace 和 span 的关系？** → trace 是一次完整请求的顶层记录，span 是其中嵌套的各操作，构成树。
- **Q：span 里通常记什么？** → 输入/输出、类型、父子关系、耗时、token、成本、模型、状态。
- **Q：LangSmith 和 Langfuse 怎么选？** → LangSmith 与 LangChain 集成深、评估强；Langfuse 开源可自托管、框架无关。
- **Q：怎么做耗时归因？** → 看 span 树里各节点耗时占比，找瓶颈（模型/工具/检索）针对性优化。
- **Q：追踪数据怎么用于评估？** → 采样打分构建数据集，做回归测试与 prompt/模型 A/B 对比（见 `llm-eval`）。
- **Q：全量追踪成本高怎么办？** → 采样（按比例/只异常）、控制记录字段、脱敏、分层存储。
- **Q：追踪和传统 APM 区别？** → LLM 追踪更关注 prompt/输出/token/语义质量，常基于 OpenTelemetry span 扩展。

### 推荐学习资源

- [LangSmith 文档](https://docs.smith.langchain.com/)
- [Langfuse 文档](https://langfuse.com/docs)
- [Arize Phoenix 文档](https://docs.arize.com/phoenix)

### 关联技能点

→ `llm-system`、`llm-eval`、`memory`、`multi-agent`、`rag`、`observability`
