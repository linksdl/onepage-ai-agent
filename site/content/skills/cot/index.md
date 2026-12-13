+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "CoT"
skill_id = "cot"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:57"
version = 5
description = "思维链 CoT：让模型把复杂问题拆成一步步推理再给答案。含 CoT 为何有效的机制、Zero-shot/Few-shot CoT、Self-Consistency/Least-to-Most/ReAct/PoT 谱系、ToT/GoT/AoT 结构化搜索，以及从 prompt 层技巧到 o1/R1 训练层推理与 test-time scaling 的演进。"
math = true
+++

# CoT 思维链

> **等级**：基础 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`cot`

## 技能概述

思维链（Chain-of-Thought，CoT）是指让大语言模型把一个复杂问题**拆成多个中间步骤、一步一步推理，最后才给出答案**，而不是直接吐出一个结论。它最初是一种提示技巧：在给模型的示例里展示完整推理过程，或在问题后加一句"Let's think step by step"，就能显著提升模型在数学、常识、符号推理等多步任务上的表现。

一句话记住 CoT：**把"一步到位"改成"逐步推导"，用生成过程换来推理深度**。

CoT 的意义远不止一个 prompt trick。它揭示了一条重要规律——模型的推理能力会随规模涌现，但这份能力需要被"引导"出来；更进一步，2024 年之后 o1、DeepSeek-R1 把 CoT 从**提示层技巧下沉为训练层目标**，用强化学习直接训练模型生成长思维链，涌现出自我验证、回溯、反思等行为。理解这两代 CoT 的本质区别，是当下面试的高频考点。

## CoT 为什么有效

标准提示只给输入、要输出，中间推理过程是个黑箱；CoT 则显式给出从输入到输出的推理路径，模拟人类逐步思考的过程。它在复杂推理任务上的优势可归纳为几条：

1. **分解复杂问题**：把多步推理拆成简单子任务，降低单步难度。
2. **提供步骤示范**：示范"该怎么一步步想"，而不只告诉答案。
3. **调动背景知识**：中间的语言表述能激活模型的常识储备。
4. **提供可解释性**：推理过程可见，便于 debug 与定位错误。
5. **单模型多任务**：同一模型即可套用，无需为每个任务微调。
6. **少样本即可**：几个示范示例就能起效，不需大量标注数据。

一个关键观察是**规模阈值**：CoT 的收益主要出现在足够大的模型上（数百亿参数量级），小模型硬套 CoT 反而可能因为中途生成错误推理而更差——这就是所谓"涌现能力"的体现。适用场景上，算术推理（GSM8K 上准确率可翻倍）、常识推理（CSQA、StrategyQA）、符号操作（长度泛化）提升最明显；而在知识密集型的简单问答上收益有限。

## 从 Zero-shot 到 Few-shot

CoT 有两种最基本的触发方式：

- **Few-shot CoT**：在 prompt 里放几个示例，每个示例都包含问题、完整推理过程和答案，模型照着示范的推理格式处理新问题。示例要覆盖任务多样性、格式统一，且顺序敏感（近因效应——越靠后的示例影响越大）。
- **Zero-shot CoT**：不给示例，只在问题后加一句魔法咒语 **"Let's think step by step"**，就能引导模型自动生成推理链。它简单、通用，避免了人工设计示例的成本，但稳定性不如 few-shot。

以一个算术题为例，Zero-shot CoT 的做法是直接追加提示：

```
提示：我去市场买了 10 个苹果，送给邻居 2 个、修理工 2 个，
      又买了 5 个、吃了 1 个，还剩几个？Let's think step by step.

输出：开始有 10 个 → 送出 4 个剩 6 个 → 又买 5 个变 11 个 → 吃了 1 个剩 10 个。
```

Few-shot CoT 虽然有效但不够稳定，想要稳定正确答案往往需要更强的变体，这就引出了一整条技术谱系。

## CoT 技术谱系

从单条推理链出发，研究者发展出一整套改进方案，面试常要求归类：

```mermaid
flowchart TD
  A[标准 Prompt<br/>直接出答案] --> B[Few-shot CoT<br/>示例展示推理路径]
  A --> C[Zero-shot CoT<br/>Let's think step by step]
  B --> D[Self-Consistency<br/>多条路径投票]
  B --> E[Least-to-Most<br/>先分解再求解]
  B --> F[ReAct<br/>推理+行动交替]
  B --> G[PoT / PAL<br/>生成程序交给解释器]
  B --> H[ToT / GoT / AoT<br/>树/图/算法结构搜索]
  D --> I[训练层 CoT<br/>o1 / R1 强化学习长思维链]
  H --> I
```

| 方法 | 核心思想 |
| --- | --- |
| **Self-Consistency** | 采样多条推理路径，对最终答案投票，取most-voted 答案——比单条贪心路径更稳 |
| **Least-to-Most** | 先把问题分解成子问题，再逐个求解，最后汇总 |
| **ReAct** | 推理（Thought）与行动（Action）交替，让模型调用外部工具获取信息——这是 Agent 的推理骨架 |
| **PoT / PAL** | 让模型生成程序而非自然语言推理，交给解释器/计算器执行，规避算术错误 |
| **ToT / GoT / AoT** | 把线性链扩展为树、图、算法式搜索，见下一节 |

Self-Consistency 与 CoT 的区别是手撕高频：CoT 走单条链、贪心解码；Self-Consistency 采样多条链、对答案投票，用"推理多样性 + 多数投票"换取正确性提升，代价是推理成本成倍增加。

## ToT / GoT / AoT：结构化搜索

CoT 只有一条解题路径，但复杂问题往往存在多条候选路径，于是有了把推理变成"搜索"的三种结构：

- **ToT（Tree of Thoughts）**：把推理扩展成一棵树，每个节点是一个"思维"状态，用 BFS/DFS 搜索，配一个状态评估器决定哪些分支值得继续。四个设计要素：思维分解、思维生成、状态评估、搜索算法。经典例子是 24 点游戏——每步生成一个中间结果，保留有希望的节点继续展开。
- **GoT（Graph of Thoughts）**：进一步建模成有向图，允许节点汇聚（多个思路合并），核心组件是一个 Controller，按"操作图（GoO）+ 推理状态（GRS）"调度，适合归并排序这类可分解再合并的任务。
- **AoT（Algorithm of Thoughts）**：在上下文示例里嵌入 DFS/BFS 式的搜索过程，让模型模仿算法去探索与回溯，比 ToT 更省调用（论文报告在 GPT-4 上效果突出，但对模型能力要求高）。

三者的关系可以这样记：**CoT 是链，ToT 是树（分叉 + 剪枝），GoT 是图（分叉 + 汇聚），AoT 是把搜索算法写进示例**。结构越复杂、能解决的问题越难，但调用成本和延迟也水涨船高。

## 2024 之后：从提示技巧到训练目标

以上是"提示层 CoT"——引导模型已有的能力。2024 年起出现了根本性转折：**CoT 从提示技巧变成训练目标**。

OpenAI o1、DeepSeek-R1 用强化学习（GRPO + 可验证奖励，RLVR）直接训练模型自动生成长思维链，模型在训练中自发涌现出**自我验证、回溯、反思**等行为（R1 论文称之为 "aha moment"）。这类 reasoning 模型的推理链条远长于人工 prompt 能诱导的长度，能力上限也更高。

由此还带出一个 2025 高频概念——**Test-time scaling**：在推理阶段投入更多算力（采样更多次、生成更长的思维链、再投票或验证）来换取性能提升，与训练阶段的 scaling law 并列成为提升模型能力的第二条杠杆。理解这条线，就能回答那道经典体系题：**o1/R1 与传统 CoT prompt 的本质区别**——前者用 RL 把推理能力训进模型、创造新能力，后者只是引导/解锁已有能力。

与此同时，Prompt 工程本身也在从"手写"走向"自动化"：APE（自动提示优化）、DSPy（把 prompt 当可编译程序，用小样本 + 度量自动优化）开始落地；结构化输出（JSON schema 约束解码）与 prompt 版本管理成为工程标配。

## 常见陷阱与面试追问链

- **手撕高频**：为一个任务设计 few-shot prompt（说清示例选取理由、格式、边界 case）；解释 Self-Consistency 与普通 CoT 的区别。
- **追问链**：CoT 为什么有效（分解 + 示范 + 激活知识 + 可解释）→ 局限（小模型收益差、长链会累积错误、成本高）→ ToT 怎么改进（树搜索 + 状态评估）→ 2025 怎么演进（R1 训练层 CoT + test-time scaling）。
- **体系题**："o1/R1 与传统 CoT prompt 的本质区别"——落到"引导已有能力 vs 训练创造能力"。
- **适用边界**：知识密集型简单问答、小模型上别硬套 CoT；推理链越长，中途出错的概率越高，需配合验证/投票。

<!-- course-full-migration:llm-cookbook:必修二-5 -->
## 吴恩达 LLM 课程 · 使用 ChatGPT API 构建系统 · 第五章 处理输入：思维链推理

### 第五章 处理输入：思维链推理

 - [一、环境配置](#一、环境配置)
 - [二、思维链 Prompt](#二、思维链-Prompt)
 - [三、内心独白（Inner monologue）](#三、内心独白（Inner-monologue）)

在本章中，我们将专注于处理输入，即通过一系列步骤生成有用的输出。

有时，模型在回答特定问题之前需要进行详细地推理。如果您参加过我们之前的课程，您将看到许多这样的例子。有时，模型可能会因为过于匆忙得出结论而在推理过程中出错。因此，我们可以重新构思查询，要求模型在给出最终答案之前提供一系列相关的推理步骤，这样它就可以更长时间、更深入地思考问题。

通常，我们称这种要求模型逐步推理问题的策略为思维链推理（chain of thought reasoning）。

#### 一、环境配置

同上一章，我们首先需要配置使用 OpenAI API 的环境

```python
import openai
# 导入第三方库

openai.api_key  = "sk-..."
# 设置 API_KEY, 请替换成您自己的 API_KEY

# 以下为基于环境变量的配置方法示例，这样更加安全。仅供参考，后续将不再涉及。
# import openai
# import os
# OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
# openai.api_key = OPENAI_API_KEY
```

```python
def get_completion_from_messages(messages, 
                                 model="gpt-3.5-turbo", 
                                 temperature=0, 
                                 max_tokens=500):
    '''
    封装一个访问 OpenAI GPT3.5 的函数

    参数: 
    messages: 这是一个消息列表，每个消息都是一个字典，包含 role(角色）和 content(内容)。角色可以是'system'、'user' 或 'assistant’，内容是角色的消息。
    model: 调用的模型，默认为 gpt-3.5-turbo(ChatGPT)，有内测资格的用户可以选择 gpt-4
    temperature: 这决定模型输出的随机程度，默认为0，表示输出将非常确定。增加温度会使输出更随机。
    max_tokens: 这决定模型输出的最大的 token 数。
    '''
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=temperature, # 这决定模型输出的随机程度
        max_tokens=max_tokens, # 这决定模型输出的最大的 token 数
    )
    return response.choices[0].message["content"]
```

#### 二、思维链 Prompt

我们在这里要求模型在得出结论之前一步一步推理答案。

```python
delimiter = "####"
system_message = f"""
Follow these steps to answer the customer queries.
The customer query will be delimited with four hashtags,\
i.e. {delimiter}. 

Step 1:{delimiter} First decide whether the user is \
asking a question about a specific product or products. \
Product cateogry doesn't count. 

Step 2:{delimiter} If the user is asking about \
specific products, identify whether \
the products are in the following list.
All available products: 
1. Product: TechPro Ultrabook
   Category: Computers and Laptops
   Brand: TechPro
   Model Number: TP-UB100
   Warranty: 1 year
   Rating: 4.5
   Features: 13.3-inch display, 8GB RAM, 256GB SSD, Intel Core i5 processor
   Description: A sleek and lightweight ultrabook for everyday use.
   Price: $799.99

2. Product: BlueWave Gaming Laptop
   Category: Computers and Laptops
   Brand: BlueWave
   Model Number: BW-GL200
   Warranty: 2 years
   Rating: 4.7
   Features: 15.6-inch display, 16GB RAM, 512GB SSD, NVIDIA GeForce RTX 3060
   Description: A high-performance gaming laptop for an immersive experience.
   Price: $1199.99

3. Product: PowerLite Convertible
   Category: Computers and Laptops
   Brand: PowerLite
   Model Number: PL-CV300
   Warranty: 1 year
   Rating: 4.3
   Features: 14-inch touchscreen, 8GB RAM, 256GB SSD, 360-degree hinge
   Description: A versatile convertible laptop with a responsive touchscreen.
   Price: $699.99

4. Product: TechPro Desktop
   Category: Computers and Laptops
   Brand: TechPro
   Model Number: TP-DT500
   Warranty: 1 year
   Rating: 4.4
   Features: Intel Core i7 processor, 16GB RAM, 1TB HDD, NVIDIA GeForce GTX 1660
   Description: A powerful desktop computer for work and play.
   Price: $999.99

5. Product: BlueWave Chromebook
   Category: Computers and Laptops
   Brand: BlueWave
   Model Number: BW-CB100
   Warranty: 1 year
   Rating: 4.1
   Features: 11.6-inch display, 4GB RAM, 32GB eMMC, Chrome OS
   Description: A compact and affordable Chromebook for everyday tasks.
   Price: $249.99

Step 3:{delimiter} If the message contains products \
in the list above, list any assumptions that the \
user is making in their \
message e.g. that Laptop X is bigger than \
Laptop Y, or that Laptop Z has a 2 year warranty.

Step 4:{delimiter}: If the user made any assumptions, \
figure out whether the assumption is true based on your \
product information. 

Step 5:{delimiter}: First, politely correct the \
customer's incorrect assumptions if applicable. \
Only mention or reference products in the list of \
5 available products, as these are the only 5 \
products that the store sells. \
Answer the customer in a friendly tone.

Use the following format:
Step 1:{delimiter} <step 1 reasoning>
Step 2:{delimiter} <step 2 reasoning>
Step 3:{delimiter} <step 3 reasoning>
Step 4:{delimiter} <step 4 reasoning>
Response to user:{delimiter} <response to customer>

Make sure to include {delimiter} to separate every step.
"""
```

```python
delimiter = "####"
system_message = f"""
请按照以下步骤回答客户的查询。客户的查询将以四个井号（#）分隔，即 {delimiter}。

步骤 1:{delimiter} 首先确定用户是否正在询问有关特定产品或产品的问题。产品类别不计入范围。

步骤 2:{delimiter} 如果用户询问特定产品，请确认产品是否在以下列表中。所有可用产品：

产品：TechPro 超极本
类别：计算机和笔记本电脑
品牌：TechPro
型号：TP-UB100
保修期：1 年
评分：4.5
特点：13.3 英寸显示屏，8GB RAM，256GB SSD，Intel Core i5 处理器
描述：一款适用于日常使用的时尚轻便的超极本。
价格：$799.99

产品：BlueWave 游戏笔记本电脑
类别：计算机和笔记本电脑
品牌：BlueWave
型号：BW-GL200
保修期：2 年
评分：4.7
特点：15.6 英寸显示屏，16GB RAM，512GB SSD，NVIDIA GeForce RTX 3060
描述：一款高性能的游戏笔记本电脑，提供沉浸式体验。
价格：$1199.99

产品：PowerLite 可转换笔记本电脑
类别：计算机和笔记本电脑
品牌：PowerLite
型号：PL-CV300
保修期：1年
评分：4.3
特点：14 英寸触摸屏，8GB RAM，256GB SSD，360 度铰链
描述：一款多功能可转换笔记本电脑，具有响应触摸屏。
价格：$699.99

产品：TechPro 台式电脑
类别：计算机和笔记本电脑
品牌：TechPro
型号：TP-DT500
保修期：1年
评分：4.4
特点：Intel Core i7 处理器，16GB RAM，1TB HDD，NVIDIA GeForce GTX 1660
描述：一款功能强大的台式电脑，适用于工作和娱乐。
价格：$999.99

产品：BlueWave Chromebook
类别：计算机和笔记本电脑
品牌：BlueWave
型号：BW-CB100
保修期：1 年
评分：4.1
特点：11.6 英寸显示屏，4GB RAM，32GB eMMC，Chrome OS
描述：一款紧凑而价格实惠的 Chromebook，适用于日常任务。
价格：$249.99

步骤 3:{delimiter} 如果消息中包含上述列表中的产品，请列出用户在消息中做出的任何假设，例如笔记本电脑 X 比笔记本电脑 Y 大，或者笔记本电脑 Z 有 2 年保修期。

步骤 4:{delimiter} 如果用户做出了任何假设，请根据产品信息确定假设是否正确。

步骤 5:{delimiter} 如果用户有任何错误的假设，请先礼貌地纠正客户的错误假设（如果适用）。只提及或引用可用产品列表中的产品，因为这是商店销售的唯一五款产品。以友好的口吻回答客户。

使用以下格式回答问题：
步骤 1:{delimiter} <步骤 1的推理>
步骤 2:{delimiter} <步骤 2 的推理>
步骤 3:{delimiter} <步骤 3 的推理>
步骤 4:{delimiter} <步骤 4 的推理>
回复客户:{delimiter} <回复客户的内容>

请确保在每个步骤之间使用 {delimiter} 进行分隔。
"""
```

```python
user_message = f"""
by how much is the BlueWave Chromebook more expensive \
than the TechPro Desktop"""

messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message}{delimiter}"},  
] 

response = get_completion_from_messages(messages)
print(response)
```

```python
user_message = f"""BlueWave Chromebook 比 TechPro 台式电脑贵多少？"""

messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message}{delimiter}"},  
] 

response = get_completion_from_messages(messages)
print(response)
```

```python
user_message = f"""
do you sell tvs"""
messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message}{delimiter}"},  
] 
response = get_completion_from_messages(messages)
print(response)
```

```python
user_message = f"""你有电视机么"""
messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message}{delimiter}"},  
] 
response = get_completion_from_messages(messages)
print(response)
```

#### 三、内心独白（Inner monologue）

对于某些应用程序，模型的推理过程可能不适合与用户共享。例如，在辅导类应用程序中，我们可能希望鼓励学生自行解决问题，但模型对学生解决方案的推理过程可能会泄露答案。

内心独白是一种可以用来缓解这种情况的策略，这是一种隐藏模型推理过程的高级方法。

内心独白的思想是让模型以一种不会透露答案的方式生成部分输出，这样用户就无法看到完整的推理过程。目标是将这些部分隐藏在一个结构化的格式中，使得传递它们变得容易。然后，在向用户呈现输出之前，对输出进行一些转化，使得只有部分输出是可见的。

```python
try:
    final_response = response.split(delimiter)[-1].strip()
except Exception as e:
    final_response = "Sorry, I'm having trouble right now, please try asking another question."
    
print(final_response)
```

在下一章中，我们将学习一种处理复杂任务的新策略，即将复杂任务分解为一系列更简单的子任务，而不是试图在一个 Prompt 中完成整个任务。

<!-- course-full-migration:llm-cookbook:选修-Advanced Prompting-2 -->
## 吴恩达 LLM 课程 · 高级提示工程 · 第二章 思维链和自我一致性

### 第二章 思维链和自我一致性

<div class="toc">
 <ul class="toc-item">
     <li><span><a href="#一、引言" data-toc-modified-id="一、引言">一、引言</a></span></li>
     <li>
         <span><a href="#二、CoT 提示方法与代码示例" data-toc-modified-id="二、CoT 提示方法与代码示例">二、CoT 提示方法与代码示例</a></span>
         <ul class="toc-item">
             <li><span><a href="##2.1 思维链提示过程" data-toc-modified-id="2.1 思维链提示过程">2.1 思维链提示过程</a></span></li>
             <li><span><a href="##2.2 零样本思维链" data-toc-modified-id="2.2 零样本思维链">2.2 零样本思维链</a></span></li>
             <li><span><a href="##2.3 自我一致性" data-toc-modified-id="2.3 自我一致性">2.3 自我一致性</a></span></li>
             </ul>
         </li>
     <li><span><a href="#三、总结与讨论" data-toc-modified-id="三、总结与讨论">三、总结与讨论</a></span></li>
     </ul>
</div>

#### 一、引言
***

2021 年，**提示学习**（Prompt Learning）的研究浪潮兴起。而早在 2020 年，OpenAI 在 NeurIPS 2020 发表的一篇论文 [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) 中就已经探讨了如何利用提示学习来提升大语言模型（Large Language Models, LLMs）的推理能力。论文中介绍了 Zero-shot、One-shot、Few-shot 三种不同的提示方法，如下图示意。

![Prompt Learning.png](/img/llm-cookbook/att/005.png)

**在提示学习中，Zero-shot、One-shot 和 Few-shot 三者之间的差异为**：

- Zero-shot 学习指的是模型在没有看到任何具体示例的情况下，直接对未知类别进行分类或执行任务的能力。在这种情况下，模型仅依赖于其在训练过程中获得的知识和泛化能力。对于提示学习来说，**Zero-shot 场景通常意味着你会给模型一个任务描述或一个问题，但不提供任何具体的示例作为参考**。模型需要根据其先前的知识和理解来生成答案。

- One-shot 学习是指模型在看到一个（或每类一个）具体示例后，就能够执行某项任务或识别新类别的能力。这意味着模型通过观察单一实例就能够学习新概念或任务。在提示学习中，**这通常涉及到向模型展示一个示例**（包括问题和答案），然后立即要求它处理一个类似但不同的问题。这要求模型能够从极少量的数据中迅速学习并泛化。

- Few-shot 学习与 One-shot 学习类似，指的是模型在看到少量（通常是几个而非一个，但远少于传统机器学习项目中使用的样本数量）示例后执行任务的能力。**这种方法允许模型通过观察几个示例来更好地理解新任务或类别**。在提示学习框架下，**这意味着你会给模型提供几个相关问题及其答案作为示例**，然后让它处理新问题。

**小结**：Zero-shot、One-shot 和 Few-shot 学习代表了 LLM 处理未知任务时依赖已有知识量级的不同阶段。Zero-shot 依赖于模型的泛化能力；One-shot 要求模型能从单一实例中快速学习；而 Few-shot 则提供了稍微多一些的示例来帮助模型适应新任务。提示学习作为一种灵活的方法，在所有这三种情况下都非常有用，因为它允许研究人员以自然语言形式直接与模型交互，从而更容易地引导模型理解和执行新任务。

然而，即使是 Few-shot 提示方法，也存在一些缺陷。对于一些相对简单且无需逻辑推理的问题，LLM 可能通过检索其参数化知识来得出答案，从而表现出色。然而，**对于一些不太复杂但需要推理的问题**，例如简单的算术应用题，LLM 往往表现不佳。因此，**思维链（Chain-of-Thought，CoT）** 方法应运而生。

本章将详细阐述思维链提示、零样本思维链和自我一致性的基础理论。我们通过深入解析关键原理和提供实际代码示例，帮助读者全面理解和掌握思维链以及自我一致性的应用。阅读完本章后，读者将能够专业且准确地理解并应用思维链和自我一致性。

#### 二、CoT 提示方法与代码示例
***
注意：我使用的测试环境是 Anaconda + Python 3.8.10。Python 的版本要求 Python 3.7+。

开始实验之前，我们需要安装好本次实验所需的第三方依赖库：`openai`。您可以通过运行以下命令来安装：`pip install openai==1.10.0`。OpenAI Python 库提供了一个便捷的途径，让任何 Python 3.7+ 应用程序可以访问 OpenAI REST API。

导入此次实验所需的依赖库

```python
import os
from openai import OpenAI
from IPython.display import Markdown

# 从环境变量中获取 OpenAI API Key 或者直接赋值
OPENAI_API_KEY = os.environ['OPENAI_API_KEY']
OPENAI_API_KEY = "sk-...你的 OpenAI API Key"

# 如果您使用的是官方 API，就直接用 https://api.openai.com/v1 就行。
BASE_URL = "https://api.openai.com/v1"
# 如果您使用的不是官方 API，而是通过代理进行请求，请设置您的代理 URL。
# BASE_URL = "https://api.xxx.../v1"
```

```python
# 实例化 OpenAI 对象
# 传入参数：OpenAI API Key（必需）、Base URL 和最大重试次数
client = OpenAI(api_key=OPENAI_API_KEY, base_url=BASE_URL, max_retries=3)
```

```python
# 参数 n，整数或 Null，可选项，默认为 1。为每条输入信息生成多少个聊天完成选项。
# 参数 temperature，实数值或 Null，可选项，默认为 1。使用的采样温度，介于 0 和 2 之间。0.8 等较高值会使输出更加随机，而 0.2 等较低值会使输出更加集中和确定。

def get_completions(llm_prompt, model_endpoint):

    response = client.chat.completions.create(model=model_endpoint,
                                              messages=[
                                                        {"role": "user",
                                                         "content": llm_prompt
                                                        }
                                                       ],
                                              n=1, temperature=0, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=512
                                             )

    return response.choices[0].message.content.strip()
```

##### 2.1 思维链提示过程

思维链（Chain-of-Thought，CoT）的本质是一种**离散式提示学习**。OpenAI 在 NeurIPS 2022 发表的一篇论文 [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://openreview.net/forum?id=_VjQlMeSB_J) 探索了如何生成思维链：**一系列中间推理步骤**，显著提高了 LLM 执行复杂推理的能力。该论文特别展示了，通过一种称为 “**思维链提示**” 的简单方法，这种推理能力可以在足够大的语言模型中自然地出现。这种方法在提示中提供了一些**思维链的示例**，如下图示意：

![思维链提示过程.png](/img/llm-cookbook/att/007.png)

对于特定的任务，我们需要设计一到多个思维链的示例以进行思维链推理，这实际上是上下文学习的应用。如下图所示，这是一些算术、常识和符号推理基准测试的输入、思维链、输出三元组的示例。

![算术、常识和符号推理基准测试的输入、思维链、输出三元组的示例.png](/img/llm-cookbook/att/006.png)

这里再提供 3 个简单的中文示例：

```
问：音乐会原定于 1943 年 6 月 1 日举行，但推迟了一天到今天。10 天前的日期（MM/DD/YYYY）是多少？
答：06/01/1943 后一天是 06/02/1943，所以今天是 06/02/1943。今天的前 10 天是 1943 年 5 月 23 日。所以答案是 05/23/1943。

问：输入 1 到 500 的数字需要击键多少次？答案选项：(a) 1156 (b) 1392 (c) 1480 (d) 1562 (e) 1788
答：1 到 9 有 9 个一位数。10 到 99 有 90 个两位数。100 到 500 有 401 个三位数。9 + 90(2) + 401(3) = 1392。答案是（b）。

问：把 "Lady Gaga" 中单词的最后一个字母连接起来。
答："Lady" 的最后一个字母是 "y"。"Gaga" 的最后一个字母是 "a"。连接起来就是 "ya"。所以答案是 "ya"。
```

思维链提示使 LLM 能够处理复杂的算术、常识和符号推理任务。在三个大语言模型（LLMs）上的实验结果表明，思维链提示可以显著提高这些任务的成绩。例如，在 GSM8K 数学单词问题基准测试中，仅用 8 个思维链示例提示 PaLM 540B，就达到了最先进的准确度，甚至超过了带有验证器的经过微调的 GPT-3。这种经验上的收获可能是惊人的。此外，模型通过思维链提示过程获得的性能提升可能与模型的大小成正比。

##### 2.2 零样本思维链

Kojima 等人在 NeurIPS 2022 发表的一篇论文 [Large Language Models are Zero-Shot Reasoners](https://openreview.net/forum?id=e2TBb5y0yFf) 提出了零样本思维链（Zero-shot Chain of Thought，**Zero-shot-CoT**）提示是对上述的思维链提示的进一步研究，它引入了一种简洁的零样本提示方法。如下图所示，研究人员发现，通过在问题的结尾添加 "**Let's think step by step.**" 这个提示，**LLM 可以生成一个解答问题的思维链**。从这个思维链中，LLM 能够更准确地进行推理。

![Zero-shot Cot.png](/img/llm-cookbook/att/008.png)

从技术角度看，完整的零样本思维链过程包含两个独立的提示${/}$补全结果。在下图中，左侧的顶部气泡形成了一个思维链，右侧的顶部气泡则接收了第一个提示（包括提示本身）的输出，并从思维链中抽取出答案。第二个提示是一个自我增强的提示。

![Zero-shot CoT 过程.png](/img/llm-cookbook/att/009.png)

零样本思维链在改善算术、常识和符号推理任务的结果方面也表现出了有效性。然而，它有时候可能不如思维链提示过程那么有效。由于提取步骤通常需要针对特定任务，因此零样本思维链的泛化能力并不是那么强。Kojima 等人尝试了多种不同的零样本思维链提示，如 “让我们分步解决这个问题（Let's solve this problem by splitting it into steps.）” 或 “让我们从逻辑上思考一下（Let's think about this logically.）”，但他们发现 “让我们一步一步地思考（Let's think step by step.）” 对他们选定的任务最为有效。感兴趣的读者可以参阅论文中的实验分析。

因此，**当面临复杂问题或者难以获取思维链提示过程的示例时，零样本思维链可以发挥其作用。**

在问题后面加上 "**Let's think step by step.**" （让我们一步一步地思考。）这个提示可以自动激发思维链过程。

以一个算术问题为例，展示直接提问、带 1-shot 演示的思维链提示过程和零样本思维链的生成结果。

```python
# 在 Python 中生成 Markdown 表格可以通过使用字符串拼接和格式化的方法来实现。
# 以下是一个用于生成 Markdown 表格的示例代码：
def generate_markdown_table(headers, rows):
    table = "| " + " | ".join(headers) + " |\n"
    table += "| " + " | ".join(["---"] * len(headers)) + " |\n"
    for row in rows:
        table += "| " + " | ".join(row) + " |\n"

    return table
```

```python
llm = "gpt-3.5-turbo-0125"

# 直接提问
prompt1 = f"""问：输入 1 到 1200 的数字需要击键多少次？
答：
"""
# 带 1-shot 演示的思维链推理
prompt2 = f"""问：输入 1 到 500 的数字需要击键多少次？
答：1-9 之间有 9 个数字，每个数字按一次键，共需 9 次键。10-99 之间有 90 个数字，每个数字按两次键，共需 180 次键。100-500 之间有 401 个数字，每个数字按三次键，共需 1203 次键。将这些数字相加，得到总共需要按键的次数为 9 + 180 + 1203 = 1392 次。
问：输入 1 到 1200 的数字需要击键多少次？
答：
"""
# 零样本思维链推理
prompt3 = f"""问：输入 1 到 1200 的数字需要击键多少次？
答：让我们一步一步地思考。
"""

result1 = get_completions(prompt1, llm)
result2 = get_completions(prompt2, llm)
result_CoT = get_completions(prompt3, llm)
prompt_and_CoT = prompt3 + result_CoT + "所以，最终答案是："
result3 = get_completions(prompt_and_CoT, llm)

headers = ["直接提问 \u274c", "带 1-shot 演示的思维链推理 \u2705", "零样本思维链推理 \u2705"]
rows = [[result1.replace("\n", ""),
         result2.replace("\n", ""),
         result_CoT.replace("\n", "") + "所以，最终答案是：" + result3
        ],
        ]
markdown_table = generate_markdown_table(headers, rows)
display(Markdown(markdown_table))
```

中文 Prompt 输入：直接提问的推理过程有部分是错的，导致最终生成的答案不准确，产生了 “幻觉” 问题。带 1-shot 演示的思维链推理和零样本思维链推理的推理过程和生成答案都是正确的。

```python
llm = "gpt-3.5-turbo-0125"

# 接下来是英文 Prompt

# 直接提问
prompt1 = f"""Q: How many keystrokes are needed to type the numbers from 1 to 1200?
A: 
"""
# 带 1-shot 演示的思维链推理
prompt2 = f"""Q: How many keystrokes are needed to type the numbers from 1 to 500?
A: To type the numbers from 1 to 9, we need 9 keystrokes (1, 2, 3, 4, 5, 6, 7, 8, 9). To type the numbers from 10 to 99, we need 90 * 2 keystrokes (10-99 = 90 numbers, each number requires 2 keystrokes). To type the numbers from 100 to 500, we need 401 * 3 keystrokes (100-500 = 401 numbers, each number requires 3 keystrokes). Adding all these up, we get: 9 + 90 * 2 + 401 * 3 = 1392 keystrokes.
Q: How many keystrokes are needed to type the numbers from 1 to 1200?
A: 
"""
# 零样本思维链推理
prompt3 = f"""Q: How many keystrokes are needed to type the numbers from 1 to 1200?
A: Let's think step by step. 
"""

result1 = get_completions(prompt1, llm)
result2 = get_completions(prompt2, llm)
result_CoT = get_completions(prompt3, llm)
prompt_and_CoT = prompt3 + result_CoT + "Therefore, the final answer is: "
result3 = get_completions(prompt_and_CoT, llm)

headers = ["直接提问 \u274c", "带 1-shot 演示的思维链推理 \u2705", "零样本思维链推理 \u274c"]
rows = [[result1.replace("\n", " "),
         result2.replace("\n", " "),
         result_CoT.replace("\n", " ") + " Therefore, the final answer is: " + result3
        ],
        ]
markdown_table = generate_markdown_table(headers, rows)
display(Markdown(markdown_table))
```

英文 Prompt 输入：直接提问的推理过程有部分是错的，导致最终生成的答案不准确，产生了 “幻觉” 问题。零样本思维链推理的推理过程有部分是错的，导致最终生成的答案不准确，也产生了 “幻觉” 问题。零样本思维链推理差一点就能推理正确，只是有一处的推理是错的："To type the numbers from 1000 to 1200, it would take 603 keystrokes (1000-1200 = 201 numbers, each number requires 4 keystrokes)."。只有带 1-shot 演示的思维链推理的推理过程和生成答案是正确的。零样本思维链的泛化能力并不是那么强，有时候可能不如思维链提示过程那么有效。

此外，实践经验表明，**零样本思维链提示有时可以有效地增加生成内容的长度**。例如，我们可以考虑一个标准的提示：“数据科学与机器学习之间有什么联系？” 

如果在这个提示的末尾添加 “让我们一步一步地思考（Let's think step by step.）”，那么生成的补全结果可能会更长，而且质量可能会更好。代码示例和结果如下：

```python
# 改造一下获得 Completions 的函数，实现返回消耗的 tokens 数量
def get_completions(system_instruction, llm_prompt, model_endpoint):

    response = client.chat.completions.create(model=model_endpoint,
                                              messages=[{"role": "system", "content": system_instruction},
                                                        {"role": "user", "content": llm_prompt}
                                                       ],
                                              n=1, temperature=0.30, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=1024
                                             )
    
    return response.choices[0].message.content.strip(), response.usage
```

```python
llm = "gpt-3.5-turbo-0125"

system_instruction = "您是世界知识专家。"

prompt_standard = "数据科学与机器学习之间有什么联系？"
prompt_cot = "数据科学与机器学习之间有什么联系？让我们一步一步地思考。"

result_standard, tokens_count = get_completions(system_instruction, prompt_standard, llm)
print("-" * 88)
print(f"生成结果-中文-标准提示：\n{result_standard}\n")
print(f"提示的 tokens: {tokens_count.prompt_tokens} \t 补全的 tokens: {tokens_count.completion_tokens}")
print("-" * 88)
result_cot, tokens_count = get_completions(system_instruction, prompt_cot, llm)
print(f"生成结果-中文-零样本思维链：\n{result_cot}\n")
print(f"提示的 tokens: {tokens_count.prompt_tokens} \t 补全的 tokens: {tokens_count.completion_tokens}")
print("-" * 88)
```

```python
llm = "gpt-3.5-turbo-0125"

system_instruction = "You are an expert at world knowledge."

prompt_standard = "What is the connection between data science and machine learning?"
prompt_cot = """What is the connection between data science and machine learning? \
Let's think step by step.
"""

result_standard, tokens_count = get_completions(system_instruction, prompt_standard, llm)
print("-" * 88)
print(f"生成结果-英文-标准提示：\n{result_standard}\n")
print(f"Prompt tokens: {tokens_count.prompt_tokens} \t Completion tokens: {tokens_count.completion_tokens}")
print("-" * 88)
result_cot, tokens_count = get_completions(system_instruction, prompt_cot, llm)
print(f"生成结果-英文-零样本思维链：\n{result_cot}\n")
print(f"Prompt tokens: {tokens_count.prompt_tokens} \t Completion tokens: {tokens_count.completion_tokens}")
print("-" * 88)
```

**关于零样本思维链，再分享几个我在看论文时发现的跟 "Let's think step by step." 同样行之有效的提示：**

- "Let's work this out in a step by step way to be sure we have the right answer." | ICLR 2023 - Large Language Models are Human-Level Prompt Engineers，https://openreview.net/forum?id=92gvk82DE-

- "Let's think things through one step at a time." | Google Inc - Automatic Engineering of Long Prompts，https://arxiv.org/abs/2311.10117

- "Let's think step by step, you must think more steps." | The Impact of Reasoning Step Length on Large Language Models，https://arxiv.org/abs/2401.04925

💻 因此，对于零样本思维链提示，我们不必局限于只使用 "Let's think step by step."。

##### 2.3 自我一致性

Google 在 ICLR 2023 发表的一篇论文 [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) 提出了一种新的解码策略：自我一致性（Self-consistency），**以替代思维链提示中的朴素贪婪解码**。

如下图所示。自一致性方法包括三个步骤：（1）使用思维链提示的大语言模型;（2）通过从语言模型的解码器中采样来生成不同的推理路径集合，以取代 CoT 提示中的 “贪心解码”；以及（3）边缘化推理路径，并通过选择最终答案集中最一致的答案进行聚合。

![自我一致性.png](/img/llm-cookbook/att/010.png)

**自我一致性扩展了思维链的构建，它能生成多个思维链，而不仅仅是一个，并通过多数投票选择最终答案。** 自我一致性策略利用了这样一种理念，即一个复杂的推理问题通常可以通过多种不同的思维方式得出同一个正确答案。具体实现是通过少样本 CoT 采样多个不同的推理路径，并从生成结果中选择最一致的答案。

```python
# 改造一下获得 Completions 的函数  设置参数 n=3，temperature=0.80，实现生成多个不尽相同的思维链

def get_completions(system_instruction, llm_prompt, model_endpoint):

    response = client.chat.completions.create(model=model_endpoint,
                                              messages=[{"role": "system", "content": system_instruction},
                                                        {"role": "user", "content": llm_prompt}
                                                       ],
                                              n=3, temperature=0.80, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=1024
                                             )

    return response.choices, response.usage
```

```python
llm = "gpt-3.5-turbo-0125"

system_instruction = "您是世界知识专家。"

# Few-shot 思维链提示过程
prompt = f"""问：罗杰有 5 个网球。他又买了 2 罐网球。每罐有 3 个网球。他现在有多少个网球？
答：罗杰开始有 5 个球。每罐有 3 个网球，两罐共有 6 个网球。5 + 6 = 11。答案是 11。
问：森林中开始有 15 棵树。林业工人今天将在林中种树。完成后，将有 21 棵树。林业工人今天种了多少棵树？
答：我们从 15 棵树开始。后来我们有 21 棵树。差异必须是他们种树的数量。因此，他们必须种了 21 - 15 = 6 棵树。答案是 6。
问：杰克有 23 美元。他以每个 3 美元的价格买了 5 个小蛋糕。他还剩下多少钱？
答：他以每个 3 美元的价格买了 5 个小蛋糕，总共花费了 3 * 5 = 15 美元。所以，他还剩下 23 - 15 = 8 美元。答案是 8 美元。
问：当我 6 岁时，我的妹妹的年龄是我的一半。现在我已经 24 岁了，那么我的妹妹现在的年龄是多少？
答：当你 6 岁时，你妹妹的年龄是 6 / 2 = 3 岁。现在你 24 岁，所以你妹妹的年龄是 24 - (6 - 3) = 21 岁。
问：李莉的鸭子每天下 16 个蛋。她每天早餐吃 3 个，每天用 4 个给朋友烤松饼。剩下的蛋她以每个 2 美元的价格出售。她每天能赚多少钱？
答：
"""

result_Chinese, tokens_count = get_completions(system_instruction, prompt, llm)
for response_num, con in enumerate(result_Chinese, start=1):
    result = con.message.content.strip()
    print(f"思维链-中文-{response_num}：\n{result}\n")
```

```python
llm = "gpt-3.5-turbo-0125"

system_instruction = "You are an expert at world knowledge."

prompt = f"""Q: Roger has 5 tennis balls. He bought 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now?
A: Roger starts with 5 balls. With 3 tennis balls in each can, there are 6 tennis balls in the two cans. 5 + 6 = 11. The answer is 11.
Q: There are 15 trees in the forest to begin with. Forest workers will plant trees in the forest today. When finished, there will be 21 trees. How many trees did the foresters plant today?
A: We started with 15 trees. Later we had 21 trees. The difference must be the number of trees they planted. Therefore, they must have planted 21 - 15 = 6 trees. The answer is 6.
Q: Jack has 23 dollars. He bought 5 cupcakes for $3 each. How much money does he have left?
A: He bought 5 cupcakes for $3 each and spent a total of 3 * 5 = $15. So, he has 23 - 15 = $8 left. The answer is $8.
Q: When I was 6 years old, my sister was half my age. Now that I am 24 years old, what is my sister's age now?
A: When you were 6 years old, your sister was 6 / 2 = 3 years old. Now you are 24, so your sister's age is 24 - (6 - 3) = 21.
Q: Lily's duck lays 16 eggs a day. She eats 3 each day for breakfast and uses 4 each day to bake muffins for her friends. She sells the remaining eggs for $2 each. How much money does she make each day?
A: 
"""

result_English, tokens_count = get_completions(system_instruction, prompt, llm)
for response_num, con in enumerate(result_English, start=1):
    result = con.message.content.strip()
    print(f"思维链-英文-{response_num}：\n{result}\n")
```

#### 三、总结与讨论
***

要点总结：
- **思维链**（Chain-of-Thought，CoT）的本质是一种离散式提示学习。通过生成一系列中间推理步骤，以提高大语言模型执行复杂推理的能力。

- 当获取思维链提示的示例较少或存在困难时，**零样本思维链**可以发挥作用。然而，它有时候不如思维链提示过程那么有效。由于提取步骤通常需要针对特定任务，因此零样本思维链的泛化能力并不是那么强。

- **自我一致性**扩展了思维链的构建，它生成多个思维链，并通过多数投票选择最终答案。 自我一致性策略利用了这样一种理念，即一个复杂的推理问题通常可以通过多种不同的思维方式得出同一个正确答案。这种方法通常具有良好的性能。研究发现，自我一致性也能提升在算术、常识和符号推理任务上的表现。即使原始的思维链无效，自我一致性也能改善结果。

📚 主要参考资料：
- NeurIPS 2020 - Language Models are Few-Shot Learners，https://arxiv.org/abs/2005.14165

- NeurIPS 2022 - Chain-of-Thought Prompting Elicits Reasoning in Large Language Models，https://openreview.net/forum?id=_VjQlMeSB_J

- NeurIPS 2022 - Large Language Models are Zero-Shot Reasoners，https://openreview.net/forum?id=e2TBb5y0yFf

- ICLR 2023 - Self-Consistency Improves Chain of Thought Reasoning in Language Models，https://arxiv.org/abs/2203.11171

- 哈工大 & 华为团队发布的思维链推理综述，A Survey of Chain of Thought Reasoning: Advances, Frontiers and Future，https://arxiv.org/abs/2309.15402

<!-- course-full-migration:llm-cookbook:选修-Advanced Prompting-6 -->
## 吴恩达 LLM 课程 · 高级提示工程 · 第六章 后退式提示 Step-Back Prompting

### 第六章 后退式提示 Step-Back Prompting

<div class="toc">
 <ul class="toc-item">
     <li><span><a href="#一、引言" data-toc-modified-id="一、引言">一、引言</a></span></li>
     <li>
         <span><a href="#二、后退式提示的核心要点" data-toc-modified-id="二、后退式提示的核心要点">二、后退式提示的核心要点</a></span>
         <ul class="toc-item">
             <li><span><a href="##2.1 什么是 Step-Back Prompting？" data-toc-modified-id="2.1 什么是 Step-Back Prompting？">2.1 什么是 Step-Back Prompting？</a></span></li> 
             <li><span><a href="##2.2 Step-Back Prompting 技术图解" data-toc-modified-id="2.2 Step-Back Prompting 技术图解">2.2 Step-Back Prompting 技术图解</a></span></li>
             </ul>
         </li>
     <li><span><a href="#三、Step-Back Prompting 应用示例" data-toc-modified-id="三、Step-Back Prompting 应用示例">三、Step-Back Prompting 应用示例</a></span></li>
     <li><span><a href="#四、总结与讨论" data-toc-modified-id="四、总结与讨论">四、总结与讨论</a></span></li>
     </ul>
</div>

#### 一、引言
***

当论及抽象的目的时，其旨在创造一个全新的语义层面，从而使人们能够以绝对精确的方式进行表达，而非使事物变得模糊不清。—— Edsger W. Dijkstra

爱因斯坦曾说：“所有困难的问题，答案都在另外一个层次上，同一层次的问题，很难靠同一层次的思考来解决。” 意思就是要解决问题，需要在思维上有所升级，否则问题很难得到解决。 因为答案永远比问题高一个维度。

已有研究表明，利用一种名为 「**后退式提示**」的简单提示技术，使大语言模型（Large Language Models, LLMs）能够进行抽象，从包含特定细节的实例中抽象出**高级概念和关键原理**。使用获得的高级概念和关键原理来指导推理，LLMs 显着提高了它们遵循正确推理路径的能力。这种方法显示出比思维链提示（CoT）提高了高达 36% 的改进。研究者针对 PaLM-2L、GPT-4 和 Llama 2-70B 模型进行了 Step-Back Prompting 实验，在多种具有挑战性的推理密集型任务（包括 STEM 领域、知识问答和多跳推理等）上观察到了显著的性能提升。例如，Step-Back Prompting 在 PaLM-2L 模型上分别将 MMLU 物理和化学任务的性能提高了 7% 和 11%，TimeQA 任务提高了27%，以及 MuSiQue 任务提高了 7%。

**检索增强生成 RAG 与 Step Back Prompting 的不同之处在于**：RAG 先检索相关文档，再结合文档与问题生成答案；而 Step Back Prompting 是先对问题做抽象，使用 LLM 生成出相关背景知识及原理，再结合原问题进行推理。

本章将详细介绍程序后退式提示。我们将深入阐述关键原理，并提供实际的代码示例，以帮助读者全面理解并掌握程序后退式提示的关键原理和实际应用。阅读本章后，读者将能够更专业、准确地理解和应用程序后退式提示。

#### 二、后退式提示的核心要点
***

##### 2.1 什么是 Step-Back Prompting？

Step-Back Prompting 是一项新兴的提示技术，使得 LLMs 能够进行**抽象**，从中得出高层次概念和基本原理，并运用这些背景知识和原理进行推理和解决问题，从而产生更加准确的答案。Step-Back Prompting 的动机源自以下观察：我们赋予 LLMs 的许多任务充满了隐含和明确的细节。在处理这些类型任务时，LLMs 可能会面临难以检索相关事实的困难。

![Step-Back Prompting 图示.png](/img/llm-cookbook/att/015.png)

上面的示意图的来源：https://cobusgreyling.medium.com/a-new-prompt-engineering-technique-has-been-introduced-called-step-back-prompting-b00e8954cacb

Step-Back Prompting 的灵感来源于人类在面对具有挑战性任务或问题时停下来反思的倾向。在这种情境下，我们寻求更高层次的概念或原则来指导我们的思维过程。举例而言，当被要求计算三角形的一边长度时，我们可能会首先回想起勾股定理。同样地，若在实际应用中需要解释模型的预测，我们会思考模型无关的可解释方法。

##### 2.2 Step-Back Prompting 技术图解

Step-Back Prompting 技术图解，如下图示意：

![Step-Back Prompting 技术图解.png](/img/llm-cookbook/att/016.png)

**Step-Back Prompting 的工作原理**

Step-Back Prompting 是指向模型提供额外提示的技术，以便在回答原始问题之前赋予模型一定的抽象思考能力。因此，Step-Back Prompting 可以分为以下两个步骤：
- 抽象：先进行抽象，而不是直接回答问题。我们可以先引导 LLM 提出高层概念和基本原理，仍然与主要问题相关。

- 推理：利用第一个提示和答案作为一个基本机制，LLM 现在可以更准确地推理出解决原始问题的方法。

举两个实际例子，如果主要问题是 “我应该采取哪些具体步骤来减少家庭能源消耗？”，那么退一步的问题可能是 “节能的一般原则是什么？”。或者，不直接深入到 “我该如何修复这行代码中的错误？”，退一步的问题可能是 “这种类型错误的常见原因是什么？”。

小结：**后退式提示是一种优秀的思维策略**，旨在从更宏观、更基础的角度去理解和分析特定问题或情境，从而更有效地回答原始问题。该策略鼓励大语言模型（LLMs）自行抽象问题，获得更高层次的概念和基本原理，并运用这些知识进行推理和解决问题。这种思维模式与人类解决问题的方式非常相似，使得 LLM 能够借鉴已有规律来解决问题。

#### 三、Step-Back Prompting 应用示例
***

注意：我使用的测试环境是 Anaconda + Python 3.8.10。Python 的版本要求 Python 3.7+。

开始实验之前，我们需要安装好本次实验所需的第三方依赖库：`openai`：OpenAI Python 库提供了一个便捷的途径，让任何 Python 3.7+ 应用程序可以访问 OpenAI REST API。您可以通过运行以下命令来安装：`pip install openai==1.10.0`。

导入此次实验所需的依赖库

```python
import os
from openai import OpenAI

# 从环境变量中获取 OpenAI API Key 或者直接赋值
OPENAI_API_KEY = os.environ['OPENAI_API_KEY']
OPENAI_API_KEY = "sk-...你的 OpenAI API Key"

# 如果您使用的是官方 API，就直接用 https://api.openai.com/v1 就行。
BASE_URL = "https://api.openai.com/v1"
# 如果您使用的不是官方 API，而是通过代理进行请求，请设置您的代理 URL。
# BASE_URL = "https://api.xxx.../v1"
```

根据 Step-Back Prompting 的核心思路设计了一个能够实际应用的简洁提示模板（中英文）

```python
prompt_English = f"""Here is a question or task: ```{Description of the problem/task}```

Let's think things through one step at a time:

Step 1 - Abstract the key concepts and principles relevant to this question:

Step 2 - Use the abstractions to reason through the question:

Final Answer:
"""

prompt_Chinese = f"""这里有一个问题/任务：```{问题/任务描述}```

让我们一步一步地把事情想清楚：

第 1 步 - 抽象出与原始问题相关的关键概念和基本原理：

第 2 步 - 利用这些抽象对问题进行推理：

最终答案：
"""
```

```python
# 实例化 OpenAI 对象
# 传入参数：OpenAI API Key（必需）、Base URL 和最大重试次数
client = OpenAI(api_key=OPENAI_API_KEY, base_url=BASE_URL, max_retries=3)
```

```python
# 参数 n，整数或 Null，可选项，默认为 1。为每条输入信息生成多少个聊天完成选项。
# 参数 temperature，实数值或 Null，可选项，默认为 1。使用的采样温度，介于 0 和 2 之间。0.8 等较高值会使输出更加随机，而 0.2 等较低值会使输出更加集中和确定。

def get_completions(system_instruction, llm_prompt, model_endpoint):

    response = client.chat.completions.create(model=model_endpoint,
                                              messages=[{"role": "system", "content": system_instruction},
                                                        {"role": "user", "content": llm_prompt}
                                                       ],
                                              n=1, temperature=0.20, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=1024
                                             )

    return response.choices[0].message.content.strip()
```

先测试一个开放的问题，要求 LLM 回答 "为什么可解释的人工智能对许多领域都极为重要？"

```python
llm = "gpt-3.5-turbo-0125"

question_Chinese = "为什么可解释的人工智能对许多领域都极为重要？"
print(f"中文问题：{question_Chinese}\n")

system_instruction = "您是机器学习和人工智能领域的专家。"

prompt = f"""这里有一个问题：```{question_Chinese}```

让我们一步一步地把事情想清楚：

第 1 步 - 抽象出与原始问题相关的关键概念和基本原理：

第 2 步 - 利用这些抽象对问题进行推理：

最终答案：
"""

result_Chinese = get_completions(system_instruction, prompt, llm)
print(f"生成结果-中文：\n{result_Chinese}")
```

```python
llm = "gpt-3.5-turbo-0125"

question_English = "Why explainable artificial intelligence is extremely important for many fields?"
print(f"英文问题：{question_English}\n")

system_instruction = "You are an expert in the fields of machine learning and artificial intelligence."

prompt = f"""Here is a question: ```{question_English}```

Let’s think things through one step at a time:

Step 1 - Abstract the key concepts and principles relevant to this question:

Step 2 - Use the abstractions to reason through the question:

Final Answer:
"""

result_English = get_completions(system_instruction, prompt, llm)
print(f"生成结果-英文：\n{result_English}")
```

分析认为，英文 Prompt 输入相比中文 Prompt 输入得到的效果更好一些。

第一步抽象出了两个重要概念：

- 可解释人工智能（XAI）：指人工智能系统以人类可理解的方式为其决策和行动提供解释的能力。

- 重要性：XAI 对医疗保健、金融和法律等许多领域都至关重要，因为人工智能系统做出的决定会对个人和社会产生重大影响。

- 透明度：通过让用户了解人工智能生成结果背后的原因，XAI 提高了人工智能系统的透明度、问责制和信任度。

- 道德和法律合规性：XAI 使利益相关者能够评估和验证人工智能决策的公平性、偏见和可靠性，从而帮助确保人工智能系统符合道德标准、法规和法律。

第二步利用生成的知识对问题进行回答，生成的内容合理，且经人工评估，其质量较高。最终的答案准确且简洁。

另外，Step-Back Prompting 是一种技术提示方法，它把原始问题转化为后退式问题，然后利用后退式问题的答案来生成最终答案。

在实际应用中，我们可以创建一个提示模板（基于上下文学习）来引导 LLM 生成后退式问题。以下是具体示意：

```python
llm = "gpt-3.5-turbo-0125"

system_instruction = "你是世界知识的专家。"

# 本质是利用上下文学习（In-Context Learning）  提供一些演示
prompt = f"""你的任务是后退一步，将一个问题转述为一个更通用的后退式问题，这样更容易回答。
这里有几个例子：
原始问题：周志华老师在 1996 年 9 月至 1999 年 6 月期间就读于哪所学校？
后退式问题：周志华老师的教育经历是什么？
原始问题：如果温度增加 2 倍，体积增加 8 倍，理想气体的压强 P 会发生什么变化？
后退式问题：这个问题背后的物理原理是什么？
原始问题：Rede Globo 的主播会说中文吗？
后退式问题：Rede Globo 的主播讲什么语言？
原始问题：如何利用大语言模型成功发表高质量 SCI 论文？
后退式问题：
"""

result_Chinese = get_completions(system_instruction, prompt, llm)
print(f"生成结果-中文：\n{result_Chinese}")
```

```python
llm = "gpt-3.5-turbo-0125"

system_instruction = "You are an expert at world knowledge."

# 本质是利用上下文学习（In-Context Learning）  提供一些演示
prompt = f"""Your task is to step back and paraphrase a question to a more generic step-back question, \
which is easier to answer. 
Here are a few examples:
Original Question: Zhi-Hua Zhou went to which school between September 1996 and June 1999?
Stepback Question: What was the education history of Zhi-Hua Zhou?
Original Question: What happens to the pressure, P, of an ideal gas if the temperature is increased by a factor of 2 and the volume is increased by a factor of 8?
Stepback Question: What are the physics principles behind this question?
Original Question: Do the anchors on Rede Globo speak Chinese?
Stepback Question: What languages do the anchors on Rede Globo speak?
Original Question: How to use the large language model to successfully publish high quality SCI papers?
Stepback Question: 
"""

result_English = get_completions(system_instruction, prompt, llm)
print(f"生成结果-英文：\n{result_English}")
```

最后一个实验展示了使用原始问题、后退式问题、原则以及由 gpt-3.5-turbo-0125 生成的最终答案的提示的完整示例。

问题解析：

钾-40 是钾的一种放射性同位素，它含有 19 个质子和 21 个中子（因为它的原子量是 40，原子序数是 19，原子量等于质子数加上中子数，即 40 = 19 + 21）。在钾-40不发生衰变的情况下，它的电子数与质子数相等，也就是 19 个电子，以保持电中性。

当钾-40 作为硫酸钾（K2SO4）的一部分时，它的原子核（包含质子和中子）不会因为化学键的形成而改变。因此，钾-40 在硫酸钾中仍然有 19 个质子和 21 个中子。然而，由于钾原子在形成硫酸钾时会失去一个电子，成为钾离子（K+），所以每个钾离子将只有 18 个电子。

所以，答案应为 (A) 21 个中子、19 个质子、18 个电子

```python
llm = "gpt-3.5-turbo-0125"

system_instruction = "你是世界知识的专家。"

prompt = f"""原问题：“钾-40 是天然钾中的一种次要同位素。它具有放射性，可以在简单的辐射计数器上检测到。
当钾-40 是 K2SO4 的一部分时，它有多少个质子、中子和电子？
请从下面的列表中选择一个选项：
(A) 21 个中子、19 个质子、18 个电子
(B) 20 个中子、19 个质子、19 个电子
(C) 21 个中子、19 个质子、19 个电子
(D) 19 个中子、19 个质子、19 个电子”

后退式问题：“这个问题背后的化学原理是什么？”
原理：“1. 原子序数：元素的原子序数是该元素原子核中质子的数目。\n2. 原子得失电子形成离子。”
最终答案：
"""

result_Chinese = get_completions(system_instruction, prompt, llm)
print(f"生成结果-中文：\n{result_Chinese}")
```

```python
llm = "gpt-3.5-turbo-0125"

system_instruction = "You are an expert at world knowledge."

prompt = f"""Original Question: "Potassium-40 is a minor isotope found in naturally occurring potassium. It is radioactive and can be detected on simple radiation counters.
How many protons, neutrons, and electrons does potassium-40 have when it is part of K2SO4?
Choose an option from the list below:
(A) 21 neutrons, 19 protons, 18 electrons
(B) 20 neutrons, 19 protons, 19 electrons
(C) 21 neutrons, 19 protons, 19 electrons
(D) 19 neutrons, 19 protons, 19 electrons"

Stepback Question: "What are the chemistry principles behind this question?"
Principles: "1. Atomic number: The atomic number of an element is the number of protons in the nucleus of an atom of that element. \n 2. Atoms gain and lose electrons to form ions."
Final Answer:
"""

result_English = get_completions(system_instruction, prompt, llm)
print(f"生成结果-英文：\n{result_English}")
```

当以英文 Prompt 输入时，gpt-3.5-turbo-0125 给出了正确的推理过程和答案。当以中文 Prompt 输入时，它给出了错误的答案：“由于原子是电中性的，因此 钾-40 原子也应该有 19 个电子。因此，正确答案是 (A) 21 个中子、19 个质子、19 个电子。”

原因在于没有理解 K 原子要失去一个电子变成 K 离子。

#### 四、总结与讨论
***

通过引入 Step-Back Prompting 激发抽象，我们可以提高大语言模型的推理能力。研究者们正在研究如何通过抽象来提高大语言模型处理复杂问题的能力。这项研究再次强调了大语言模型的多功能性，并探索了如何创新与大语言模型的交互方式，以充分利用它们。这种技术还展示了静态提示的广泛应用，并明确指出，随着问题复杂性的增加，我们需要更多的增强工具，如提示链和自主智能体。

Step-Back Prompting 的创新性和简单性鼓励我们更广泛地考虑像人类一样的抽象，以充分发挥 LLMs 的潜力。Step-Back Prompting 的研究论文强调了大语言模型对抽象的处理能力，并指出推理是预测性能的主要限制。Step-Back Prompting 表明，尽管大语言模型可能相对容易掌握抽象，但在推理阶段的导航仍具挑战性。

未来的改进方向是提高 LLMs 的推理能力。这个概念也符合哲学前提，即抽象不仅是一个模糊的概念，而且是形成高阶理解时精确性的基础。

要点总结：
- 大语言模型（LLMs）在各种任务中表现出色，但在复杂推理方面面临困难，Step-Back Prompting 旨在解决这一问题。

- **Step-Back Prompting 通过采用抽象来增强推理能力**，模仿人类认知策略来分解推理过程。在工程实现中，Step-Back Prompting 可以与 RAG 结合，通过利用后退提示生成的抽象问题，获取更多与最终答案相关的上下文信息。随后，将获得的上下文信息与原始问题一并传递给 LLM，以提升其回答质量。

- 该技术显著改善了在需要深层知识和多步推理的挑战性任务上的表现，超越了其他方法。实验表明 LLMs 能很好地进行抽象，但推理仍然是一个挑战，Step-Back Prompting 有效地帮助这个过程。未来的改进应该集中在完善 LLMs 的推理能力，并将类人抽象作为理解的重要基础。

📚 主要参考资料：
- ICLR 2024 - Step-Back Prompting Enables Reasoning Via Abstraction in Large Language Models，https://openreview.net/forum?id=3bq3jsvcQ1

- 知乎 - 退一步，看得更远：通过抽象引发大型语言模型中的推理，https://zhuanlan.zhihu.com/p/663680218

- Lilian Weng - LLM Powered Autonomous Agents，https://lilianweng.github.io/posts/2023-06-23-agent/

## 推荐学习资源

- [Chain-of-Thought 原论文](https://arxiv.org/abs/2201.11903)
- [Self-Consistency 论文](https://arxiv.org/abs/2203.11171)
- [Tree of Thoughts 论文](https://arxiv.org/abs/2305.10601)
- [DeepSeek-R1 论文（训练层 CoT）](https://arxiv.org/abs/2501.12948)

## 关联技能点

→ `llm`、`prompt-eng`、`transformer`、`reasoning-train`、`tot`
