+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "信息抽取"
skill_id = "ie"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:57"
version = 4
description = "信息抽取：命名实体、关系与事件抽取、结构化输出 schema、小模型微调与高吞吐隐私敏感场景落地。"
math = false
+++

# 信息抽取

> **等级**：进阶 ｜ **子领域**：自然语言处理 ｜ **技能 ID**：`ie`

## 技能概述

信息抽取（Information Extraction）把非结构化文本转成结构化数据：识别实体、抽取属性、判断实体关系、发现事件及论元，最终输出可入库的 JSON/表格。它常见于投诉工单、简历、病历、研报、日志和客服记录处理。难点不在“抽出一个字段”，而在 schema 设计、边界识别、嵌套结构、噪声文本、评测和可运维性。

主线是：**Schema 定义 → 语料标注 → 模型抽取 → 结构化校验 → 业务入库 → 人工纠错闭环**。

```mermaid
flowchart TD
    T[原始文本] --> S[Schema/字段定义]
    S --> M[NER/RE/EE 或 LLM 结构化抽取]
    M --> V[格式与规则校验]
    V --> Q{置信度足够?}
    Q -->|是| D[结构化入库]
    Q -->|否| H[人工抽检/纠错]
    H --> E[错误样本回流]
    E --> M
```

## 任务谱系

| 任务 | 输出 | 示例 | 难点 |
| --- | --- | --- | --- |
| NER | 实体 spans + 类型 | 人名、地址、机构、时间 | 嵌套、简称、歧义 |
| 属性抽取 | 槽位值 | 价格、型号、故障现象 | 同义表达、缺失值 |
| 关系抽取 | 实体对关系 | 用户-投诉对象、公司-产品 | 远距离依赖 |
| 事件抽取 | 事件触发词 + 论元 | 投诉事件、交易事件 | 论元角色重叠 |
| 结构化生成 | JSON/表格 | 工单摘要、字段表 | schema 遵循与幻觉 |

## Schema 设计

好的抽取 schema 应满足：

- 字段名稳定、含义明确，便于长期入库；
- 字段类型清晰：string、enum、number、date、list、nested object；
- 必填/选填明确，缺失值用 `null` 而不是空字符串；
- 枚举值有限且可维护；
- 支持证据字段：原文 span、位置、置信度；
- 允许 `unknown` 而不是强迫模型猜。

示例结构：

```json
{
  "entities": [
    {"type": "PERSON", "text": "...", "start": 12, "end": 15}
  ],
  "relations": [
    {"subject": "...", "predicate": "complains_about", "object": "..."}
  ],
  "events": [],
  "unknown_fields": ["address"]
}
```

## 模型路线

1. **规则/正则**：适合格式固定字段，如订单号、电话号码；维护成本低但泛化弱。
2. **序列标注**：BERT+CRF 做 NER，适合实体边界明确的大规模任务。
3. **管线式 RE/EE**：先实体后关系/事件，解释性好但误差会传播。
4. **联合抽取**：一个模型同时抽实体与关系，减少管线误差。
5. **LLM 结构化抽取**：用 JSON schema/constrained decoding 快速适配复杂 schema；成本与隐私需要评估。
6. **小模型微调**：对高吞吐、敏感数据、固定 schema 场景，用小模型微调实现本地化、低成本和高并发。

## 什么时候微调小模型

大模型 API 在复杂文本上表现好，但当出现以下情况，微调小模型往往更合适：

- 数据量大，调用成本显著；
- 数据敏感，不能离开内网或外部平台；
- schema 固定、任务边界明确；
- 需要高并发、低延迟和稳定输出；
- 有足量高质量标注或可用大模型蒸馏数据。

典型做法：用强模型生成/辅助标注种子数据 → 人工校验 → 微调小模型 → 用难例主动学习迭代 → 保留大模型兜底处理低置信样本。

## 评测与质检

- **Span 级 P/R/F1**：实体边界是否准确；
- **字段级准确率**：结构化字段是否正确；
- **关系/事件 F1**：论元角色是否匹配；
- **Schema 合规率**：输出是否能被解析和入库；
- **空值/幻觉率**：不该填的字段是否乱填；
- **人工抽检**：高风险字段逐条复核；
- **业务指标**：工单分派准确率、处理时效、人工修改率。

评测必须按领域、文本长度、噪声水平和字段复杂度分层，否则总体 F1 会掩盖长尾错误。

## 工程要点

- **先定义 schema 再选模型**：字段边界模糊时，换模型也救不了。
- **保留证据**：每个字段尽量绑定原文片段，方便人工复核与审计。
- **置信度分层**：高置信自动入库，中置信抽检，低置信转人工或大模型兜底。
- **脱敏与访问控制**：投诉、病历、简历等数据要最小化采集与存储。
- **版本管理**：schema、标签定义、模型和提示模板都需版本化。
- **主动学习**：优先标注模型最不确定或业务价值最高的样本。
- **错误闭环**：把人工纠错变成训练数据，而不是只修单条记录。

## 面试追问链

1. **Q**：信息抽取和文本分类有什么本质区别？
   **A**：分类给整段文本一个标签；抽取要从文本中定位具体片段并组织成结构，涉及边界、类型、关系和论元角色，输出空间更复杂。

2. **Q**：为什么高吞吐场景倾向微调小模型？
   **A**：大模型 API 成本与延迟随调用量增长，且敏感数据可能不能出域。固定 schema 的任务可用小模型达到足够精度，同时本地部署、高并发、成本可控。

3. **Q**：管线式抽取有什么问题？
   **A**：前一步实体的漏抽或错界会直接传播到关系/事件阶段。联合抽取能缓解误差传播，但训练和标注更复杂。

4. **Q**：如何降低结构化输出幻觉？
   **A**：用明确 schema、constrained decoding、字段级校验、证据 span 绑定和置信度阈值；没有证据时允许输出 null/unknown，而不是强迫模型填满字段。

5. **Q**：信息抽取系统上线后如何持续提升？
   **A**：记录人工修改、低置信样本和业务反馈，做主动学习标注、难例回归集、模型版本对比，并监控字段准确率与业务指标。

<!-- course-full-migration:llm-cookbook:必修一-5 -->
## 吴恩达 LLM 课程 · 面向开发者的提示工程 · 第五章 推断

### 第五章 推断

在这节课中，你将从产品评论和新闻文章中推断情感和主题。

<div class="toc">
 <ul class="toc-item">
     <li><span><a href="#一引言" data-toc-modified-id="一、引言">一、引言</a></span></li>
     <li>
         <span><a href="#二情感推断与信息提取" data-toc-modified-id="二、情感推断与信息提取">二、情感推断与信息提取</a></span>
         <ul class="toc-item">
             <li><span><a href="#21-情感倾向分析" data-toc-modified-id="2.1 情感倾向分析">2.1 情感倾向分析</a></span></li> 
             <li><span><a href="#22-识别情感类型" data-toc-modified-id="2.2 识别情感类型">2.2 识别情感类型</a></span></li>
             <li><span><a href="#23-识别愤怒" data-toc-modified-id="2.3 识别愤怒">2.3 识别愤怒</a></span></li>
             <li><span><a href="#24-商品信息提取" data-toc-modified-id="2.4 商品信息提取">2.4 商品信息提取</a></span></li>
             <li><span><a href="#25-综合完成任务" data-toc-modified-id="2.5 综合完成任务">2.5 综合完成任务</a></span></li>
             </ul>
         </li>
     <li><span><a href="#三主题推断" data-toc-modified-id="三、主题推断">三、主题推断</a></span></li>
     <ul class="toc-item">
             <li><span><a href="#31-推断讨论主题" data-toc-modified-id="3.1 推断讨论主题">3.1 推断讨论主题</a></span></li> 
             <li><span><a href="#32-为特定主题制作新闻提醒" data-toc-modified-id="3.2 为特定主题制作新闻提醒">3.2 为特定主题制作新闻提醒</a></span></li>
             </ul>
     </ul>
</div>

#### 一、引言

推断任务可以看作是模型接收文本作为输入，并执行某种分析的过程。其中涉及提取标签、提取实体、理解文本情感等等。如果你想要从一段文本中提取正面或负面情感，在传统的机器学习工作流程中，需要收集标签数据集、训练模型、确定如何在云端部署模型并进行推断。这样做可能效果还不错，但是执行全流程需要很多工作。而且对于每个任务，如情感分析、提取实体等等，都需要训练和部署单独的模型。

LLM 的一个非常好的特点是，对于许多这样的任务，你只需要编写一个 Prompt 即可开始产出结果，而不需要进行大量的工作。这极大地加快了应用程序开发的速度。你还可以只使用一个模型和一个 API 来执行许多不同的任务，而不需要弄清楚如何训练和部署许多不同的模型。

```python
import openai
# 导入第三方库

openai.api_key = "sk-..."
# 设置 API_KEY, 请替换成您自己的 API_KEY
```

```python
def get_completion(prompt, model="gpt-3.5-turbo"):
    messages = [{"role": "user", "content": prompt}]
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=0, # this is the degree of randomness of the model's output
    )
    return response.choices[0].message["content"]
```

#### 二、情感推断与信息提取
##### 2.1 情感分类

以电商平台关于一盏台灯的评论为例，可以对其传达的情感进行二分类（正向/负向）。

```python
lamp_review = """
Needed a nice lamp for my bedroom, and this one had \
additional storage and not too high of a price point. \
Got it fast.  The string to our lamp broke during the \
transit and the company happily sent over a new one. \
Came within a few days as well. It was easy to put \
together.  I had a missing part, so I contacted their \
support and they very quickly got me the missing piece! \
Lumina seems to me to be a great company that cares \
about their customers and products!!
"""
```

```python
# 中文
lamp_review_zh = """
我需要一盏漂亮的卧室灯，这款灯具有额外的储物功能，价格也不算太高。\
我很快就收到了它。在运输过程中，我们的灯绳断了，但是公司很乐意寄送了一个新的。\
几天后就收到了。这款灯很容易组装。我发现少了一个零件，于是联系了他们的客服，他们很快就给我寄来了缺失的零件！\
在我看来，Lumina 是一家非常关心顾客和产品的优秀公司！
"""
```

现在让我们来编写一个 Prompt 来分类这个评论的情感。如果我想让系统告诉我这个评论的情感是什么，只需要编写 “以下产品评论的情感是什么” 这个 Prompt ，加上通常的分隔符和评论文本等等。

然后让我们运行一下。结果显示这个产品评论的情感是积极的，这似乎是非常正确的。虽然这盏台灯不完美，但这个客户似乎非常满意。这似乎是一家关心客户和产品的伟大公司，可以认为积极的情感似乎是正确的答案。

```python
prompt = f"""
What is the sentiment of the following product review, 
which is delimited with triple backticks?

Review text: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

```python
# 中文
prompt = f"""
以下用三个反引号分隔的产品评论的情感是什么？

评论文本: ```{lamp_review_zh}```
"""
response = get_completion(prompt)
print(response)
```

如果你想要给出更简洁的答案，以便更容易进行后处理，可以在上述 Prompt 基础上添加另一个指令：*用一个单词回答：「正面」或「负面」*。这样就只会打印出 “正面” 这个单词，这使得输出更加统一，方便后续处理。

```python
prompt = f"""
What is the sentiment of the following product review, 
which is delimited with triple backticks?

Give your answer as a single word, either "positive" \
or "negative".

Review text: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

```python
prompt = f"""
以下用三个反引号分隔的产品评论的情感是什么？

用一个单词回答：「正面」或「负面」。

评论文本: ```{lamp_review_zh}```
"""
response = get_completion(prompt)
print(response)
```

##### 2.2 识别情感类型

仍然使用台灯评论，我们尝试另一个 Prompt 。这次我需要模型识别出评论作者所表达的情感，并归纳为列表，不超过五项。

```python
prompt = f"""
Identify a list of emotions that the writer of the \
following review is expressing. Include no more than \
five items in the list. Format your answer as a list of \
lower-case words separated by commas.

Review text: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

```python
# 中文
prompt = f"""
识别以下评论的作者表达的情感。包含不超过五个项目。将答案格式化为以逗号分隔的单词列表。

评论文本: ```{lamp_review_zh}```
"""
response = get_completion(prompt)
print(response)
```

大型语言模型非常擅长从一段文本中提取特定的东西。在上面的例子中，评论所表达的情感有助于了解客户如何看待特定的产品。

##### 2.3 识别愤怒

对于很多企业来说，了解某个顾客是否非常生气很重要。所以产生了下述分类问题：以下评论的作者是否表达了愤怒情绪？因为如果有人真的很生气，那么可能值得额外关注，让客户支持或客户成功团队联系客户以了解情况，并为客户解决问题。

```python
prompt = f"""
Is the writer of the following review expressing anger?\
The review is delimited with triple backticks. \
Give your answer as either yes or no.

Review text: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

```python
# 中文
prompt = f"""
以下评论的作者是否表达了愤怒？评论用三个反引号分隔。给出是或否的答案。

评论文本: ```{lamp_review_zh}```
"""
response = get_completion(prompt)
print(response)
```

上面这个例子中，客户并没有生气。注意，如果使用常规的监督学习，如果想要建立所有这些分类器，不可能在几分钟内就做到这一点。我们鼓励大家尝试更改一些这样的 Prompt ，也许询问客户是否表达了喜悦，或者询问是否有任何遗漏的部分，并看看是否可以让 Prompt 对这个灯具评论做出不同的推论。

##### 2.4 商品信息提取

接下来，让我们从客户评论中提取更丰富的信息。信息提取是自然语言处理（NLP）的一部分，与从文本中提取你想要知道的某些事物相关。因此，在这个 Prompt 中，我要求它识别以下内容：购买物品和制造物品的公司名称。

同样，如果你试图总结在线购物电子商务网站的许多评论，对于这些评论来说，弄清楚是什么物品、谁制造了该物品，弄清楚积极和消极的情感，有助于追踪特定物品或制造商收获的用户情感趋势。

在下面这个示例中，我们要求它将响应格式化为一个 JSON 对象，其中物品和品牌作为键。

```python
prompt = f"""
Identify the following items from the review text: 
- Item purchased by reviewer
- Company that made the item

The review is delimited with triple backticks. \
Format your response as a JSON object with \
"Item" and "Brand" as the keys. 
If the information isn't present, use "unknown" \
as the value.
Make your response as short as possible.
  
Review text: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

```python
# 中文
prompt = f"""
从评论文本中识别以下项目：
- 评论者购买的物品
- 制造该物品的公司

评论文本用三个反引号分隔。将你的响应格式化为以 “物品” 和 “品牌” 为键的 JSON 对象。
如果信息不存在，请使用 “未知” 作为值。
让你的回应尽可能简短。
  
评论文本: ```{lamp_review_zh}```
"""
response = get_completion(prompt)
print(response)
```

如上所示，它会说这个物品是一个卧室灯，品牌是 Luminar，你可以轻松地将其加载到 Python 字典中，然后对此输出进行其他处理。

##### 2.5 综合完成任务

提取上述所有信息使用了 3 或 4 个 Prompt ，但实际上可以编写单个 Prompt 来同时提取所有这些信息。

```python
prompt = f"""
Identify the following items from the review text: 
- Sentiment (positive or negative)
- Is the reviewer expressing anger? (true or false)
- Item purchased by reviewer
- Company that made the item

The review is delimited with triple backticks. \
Format your response as a JSON object with \
"Sentiment", "Anger", "Item" and "Brand" as the keys.
If the information isn't present, use "unknown" \
as the value.
Make your response as short as possible.
Format the Anger value as a boolean.

Review text: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

```python
# 中文
prompt = f"""
从评论文本中识别以下项目：
- 情绪（正面或负面）
- 审稿人是否表达了愤怒？（是或否）
- 评论者购买的物品
- 制造该物品的公司

评论用三个反引号分隔。将您的响应格式化为 JSON 对象，以 “Sentiment”、“Anger”、“Item” 和 “Brand” 作为键。
如果信息不存在，请使用 “未知” 作为值。
让你的回应尽可能简短。
将 Anger 值格式化为布尔值。

评论文本: ```{lamp_review_zh}```
"""
response = get_completion(prompt)
print(response)
```

这个例子中，我们告诉它将愤怒值格式化为布尔值，然后输出一个 JSON。您可以自己尝试不同的变化，或者甚至尝试完全不同的评论，看看是否仍然可以准确地提取这些内容。

#### 三、主题推断

大型语言模型的另一个很酷的应用是推断主题。给定一段长文本，这段文本是关于什么的？有什么话题？以以下一段虚构的报纸报道为例。

```python
story = """
In a recent survey conducted by the government, 
public sector employees were asked to rate their level 
of satisfaction with the department they work at. 
The results revealed that NASA was the most popular 
department with a satisfaction rating of 95%.

One NASA employee, John Smith, commented on the findings, 
stating, "I'm not surprised that NASA came out on top. 
It's a great place to work with amazing people and 
incredible opportunities. I'm proud to be a part of 
such an innovative organization."

The results were also welcomed by NASA's management team, 
with Director Tom Johnson stating, "We are thrilled to 
hear that our employees are satisfied with their work at NASA. 
We have a talented and dedicated team who work tirelessly 
to achieve our goals, and it's fantastic to see that their 
hard work is paying off."

The survey also revealed that the 
Social Security Administration had the lowest satisfaction 
rating, with only 45% of employees indicating they were 
satisfied with their job. The government has pledged to 
address the concerns raised by employees in the survey and 
work towards improving job satisfaction across all departments.
"""
```

```python
# 中文
story_zh = """
在政府最近进行的一项调查中，要求公共部门的员工对他们所在部门的满意度进行评分。
调查结果显示，NASA 是最受欢迎的部门，满意度为 95％。

一位 NASA 员工 John Smith 对这一发现发表了评论，他表示：
“我对 NASA 排名第一并不感到惊讶。这是一个与了不起的人们和令人难以置信的机会共事的好地方。我为成为这样一个创新组织的一员感到自豪。”

NASA 的管理团队也对这一结果表示欢迎，主管 Tom Johnson 表示：
“我们很高兴听到我们的员工对 NASA 的工作感到满意。
我们拥有一支才华横溢、忠诚敬业的团队，他们为实现我们的目标不懈努力，看到他们的辛勤工作得到回报是太棒了。”

调查还显示，社会保障管理局的满意度最低，只有 45％的员工表示他们对工作满意。
政府承诺解决调查中员工提出的问题，并努力提高所有部门的工作满意度。
"""
```

##### 3.1 推断讨论主题

上面是一篇虚构的关于政府工作人员对他们工作机构感受的报纸文章。我们可以让它确定五个正在讨论的主题，用一两个字描述每个主题，并将输出格式化为逗号分隔的列表。

```python
prompt = f"""
Determine five topics that are being discussed in the \
following text, which is delimited by triple backticks.

Make each item one or two words long. 

Format your response as a list of items separated by commas.

Text sample: ```{story}```
"""
response = get_completion(prompt)
print(response)
```

```python
response.split(sep=',')
```

```python
# 中文
prompt = f"""
确定以下给定文本中讨论的五个主题。

每个主题用1-2个单词概括。

输出时用逗号分割每个主题。

给定文本: ```{story_zh}```
"""
response = get_completion(prompt)
print(response)
```

##### 3.2 为特定主题制作新闻提醒

假设我们有一个新闻网站或类似的东西，这是我们感兴趣的主题：NASA、地方政府、工程、员工满意度、联邦政府等。假设我们想弄清楚，针对一篇新闻文章，其中涵盖了哪些主题。可以使用这样的prompt：确定以下主题列表中的每个项目是否是以下文本中的主题。以 0 或 1 的形式给出答案列表。

```python
topic_list = [
    "nasa", "local government", "engineering", 
    "employee satisfaction", "federal government"
]
```

```python
prompt = f"""
Determine whether each item in the following list of \
topics is a topic in the text below, which
is delimited with triple backticks.

Give your answer as list with 0 or 1 for each topic.\

List of topics: {", ".join(topic_list)}

Text sample: ```{story}```
"""
response = get_completion(prompt)
print(response)
```

```python
topic_dict = {i.split(': ')[0]: int(i.split(': ')[1]) for i in response.split(sep='\n')}
if topic_dict['nasa'] == 1:
    print("ALERT: New NASA story!")
```

```python
# 中文
prompt = f"""
判断主题列表中的每一项是否是给定文本中的一个话题，

以列表的形式给出答案，每个主题用 0 或 1。

主题列表：美国航空航天局、当地政府、工程、员工满意度、联邦政府

给定文本: ```{story_zh}```
"""
response = get_completion(prompt)
print(response)
```

有结果可见，这个故事是与关于 NASA 、员工满意度、联邦政府有关，而与当地政府的、工程学无关。这在机器学习中有时被称为 Zero-Shot （零样本）学习算法，因为我们没有给它任何标记的训练数据。仅凭 Prompt ，它就能确定哪些主题在新闻文章中有所涵盖。

如果我们想生成一个新闻提醒，也可以使用这个处理新闻的过程。假设我非常喜欢 NASA 所做的工作，就可以构建一个这样的系统，每当 NASA 新闻出现时，输出提醒。

```python
topic_dict = {i.split('：')[0]: int(i.split('：')[1]) for i in response.split(sep='\n')}
if topic_dict['美国航空航天局'] == 1:
    print("提醒: 关于美国航空航天局的新消息")
```

这就是关于推断的全部内容了，仅用几分钟时间，我们就可以构建多个用于对文本进行推理的系统，而以前则需要熟练的机器学习开发人员数天甚至数周的时间。这非常令人兴奋，无论是对于熟练的机器学习开发人员，还是对于新手来说，都可以使用 Prompt 来非常快速地构建和开始相当复杂的自然语言处理任务。

<!-- course-full-migration:llm-cookbook:选修-Functions-5 -->
## 吴恩达 LLM 课程 · LangChain 的函数、工具和代理 · 标记和提取

### 标记和提取

 - [一、设置OpenAI API Key](#一、设置OpenAI-API-Key)
 - [二、Tagging](#二、Tagging)
     - [2.1 创建Tagging函数](#2.1-创建Tagging函数)
     - [2.2 通过LangChain实现Tagging](#2.2-通过LangChain实现Tagging)
     - [2.3 结构化解析Tagging结果](#2.3-结构化解析Tagging结果)
 - [三、 Extraction](#三、Extraction)
     - [3.1 创建Extraction函数](#3.1-创建Extraction函数)
     - [3.2 通过LangChain实现创建Extraction函数](#3.2-通过LangChain实现创建Extraction函数)
     - [3.3 结构化解析Extraction结果](#3.3-结构化解析Extraction结果)
 - [四、应用案例](#四、应用案例)
     - [4.1 加载数据](#4.1-加载数据)
     - [4.2 提取文章概览](#4.2-提取文章概览)
     - [4.3 提取文章信息](#4.3-提取文章信息)
     - [4.4 分块文本提取](#4.4-分块文本提取)
         

### 一、设置OpenAI-API-Key

详细内容见`设置OpenAI_API_KEY.ipynb`文件

### 二、Tagging

`Tagging` 是什么：
- LLM 给出一个函数描述，从输入文本中选择参数生成一个结构化的输出，形成函数调用
- 更一般地说，LLM 可以评估输入文本并生成**结构化输出**

#### 2.1 创建Tagging函数

我们定义了一个`Tagging`，它继承自 Pydantic 的 BaseModel 类，因此`Tagging`类也具备了严格的数据类型校验功能。`Tagging`类包含了2给成员变量：`sentiment`和`language`：
- `sentiment`：用来判断用户信息的情感包括 pos(正面)，neg(负面)，neutral(中立)。
- `language`：用来判断用户使用的是哪国的语言，并且要符合 ISO 639-1 编码规范。

```python
# 导入模块
from typing import List  
from pydantic import BaseModel, Field  
from langchain.utils.openai_functions import convert_pydantic_to_openai_function
```

```python
# 创建 Tagging 类
# 该类表是基于输入的文本来标记文本情感的 `pos`（正面）、`neg`（负面）或`neutral`（中立）
class Tagging(BaseModel):
    """用特定信息标记这段文本。"""
    # 文本的情绪标签，可选值为`pos`（正面）、`neg`（负面）或`neutral`（中立）
    sentiment: str = Field(description="文本的情绪，请从“正面”、“负面”或“中立”中选择")
    # 文本的语言标签，应为ISO 639-1标准代码
    language: str = Field(description="文本语言(应采用ISO 639-1代码)")
```

```python
# 将Tagging数据模型转换为OpenAI函数
convert_pydantic_to_openai_function(Tagging)
```

#### 2.2 通过LangChain实现Tagging

接下来我们要将`Tagging`类转换成一个openai能识别的函数描述对象

```python
# 导入模块
from langchain.prompts import ChatPromptTemplate 
from langchain.chat_models import ChatOpenAI
```

```python
# 创建一个温度为0的ChatOpenAI模型实例
model = ChatOpenAI(temperature=0)  
```

```python
# 应用 Tagging 
tagging_functions = [convert_pydantic_to_openai_function(Tagging)]
```

有了函数描述变量，我们使用`LCEL`语法来创建一个 chain。在这之前我们需要创建 prompt，model，并绑定函数描述变量最后创建 chain。

```python
# 使用ChatPromptTemplate的from_messages方法创建聊天提示模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "仔细思考，然后按指示标记文本"),
    ("user", "{input}")
])
```

```python
# 将模型与函数绑定，并指定函数调用的名称
model_with_functions = model.bind(
    functions=tagging_functions,
    function_call={"name": "Tagging"}
)
```

```python
# 创建一个标签链，结合提示模板和模型
tagging_chain = prompt | model_with_functions
```

```python
# 调用标签链并传入输入文本
tagging_chain.invoke({"input": "我爱langchain"})
```

```python
# 再次调用标签链并传入另一个输入文本
tagging_chain.invoke({"input": "我想要问的不是这些问题"})
```

#### 2.3 结构化解析Tagging结果

以上输出 LLM 给出的 AIMessage 格式的结果，我们可以利用`LCEL`语法，在创建 chain 的时候附加一个 json 的输出解析器就可以解决这个问题。

```python
# 从langchain.output_parsers.openai_functions模块导入JsonOutputFunctionsParser
from langchain.output_parsers.openai_functions import JsonOutputFunctionsParser  
```

```python
# 创建一个新的标签链，结合提示模板、模型和JsonOutputFunctionsParser解析器
tagging_chain = prompt | model_with_functions | JsonOutputFunctionsParser()
```

```python
# 调用标签链并传入输入文本
tagging_chain.invoke({"input": "我爱langchain"})
```

### 三、Extraction

Extraction 是什么：
- 提取（Extraction）类似于标记（Tagging），但用于提取多条信息。
- 当给定一个输入Json模式时，LLM已经进行了微调，以查找并填充该模式的参数。
- 该功能并不局限于function模式，可以用于一般用途的提取。

#### 3.1 创建Extraction函数

```python
# 导入模块
from typing import Optional  
from pydantic import BaseModel, Field  
```

定义了`Person`和`Information`两个类：
- `person`类包含了2个成员，name和age，其中age是可选的。
- `Information`类包含了一个people成员，它一个person的集合(List)。

```python
# 创建Person类
class Person(BaseModel):
    """个人信息"""
    name: str = Field(description="人的名字")  # 人的名字
    age: Optional[int] = Field(description="人的年龄")  # 人的年龄，可选字段
```

```python
# 创建Information类别
class Information(BaseModel):
    """要提取的信息"""
    people: List[Person] = Field(description="关于人的信息列表")  # 关于人的信息列表
```

```python
# 将Information数据模型转换为OpenAI函数
convert_pydantic_to_openai_function(Information)
```

```python
# 创建提取功能列表，并将提取功能绑定到模型上
extraction_functions = [convert_pydantic_to_openai_function(Information)]  
extraction_model = model.bind(functions=extraction_functions, function_call={"name": "Information"})  
```

```python
# 调用提取模型，传入文本信息
extraction_model.invoke("乔30岁，他妈妈叫玛莎")
```

#### 3.2 通过LangChain实现创建Extraction函数

```python
# 使用ChatPromptTemplate创建提示模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "提取相关信息，如果没有明确提供不要猜测。可以提取部分信息"), 
    ("human", "{input}")  
])
```

```python
# 创建提取链，结合提示模板和提取模型
extraction_chain = prompt | extraction_model
```

```python
# 调用提取链并传入输入文本
extraction_chain.invoke({"input": "乔30岁，他妈妈叫玛莎"})
```

```python
# 创建新的提取链，加入JsonOutputFunctionsParser来解析输出
extraction_chain = prompt | extraction_model | JsonOutputFunctionsParser()
```

```python
# 再次调用提取链
extraction_chain.invoke({"input": "乔30岁，他妈妈叫玛莎"})
```

#### 3.3 结构化解析Extraction结果

```python
# 导入模块
from langchain.output_parsers.openai_functions import JsonKeyOutputFunctionsParser 
```

```python
# 创建提取链，指定关键字"name"来解析输出
extraction_chain = prompt | extraction_model | JsonKeyOutputFunctionsParser(key_name="people")
```

```python
# 调用提取链并传入输入文本
extraction_chain.invoke({"input": "乔30岁，他妈妈叫玛莎"})
```

### 四、应用案例

我们可以对更大的文本主体应用标记。例如，加载博客文章并从文本的子集中提取标记信息。

#### 4.1 加载数据

```python
# 使用WebBaseLoader加载文档
from langchain.document_loaders import WebBaseLoader  
loader = WebBaseLoader("https://lilianweng.github.io/posts/2023-06-23-agent/") 
documents = loader.load() 
```

```python
# 获取第一个文档
doc = documents[0]  
```

```python
# 获取页面内容的前10000个字符
page_content = doc.page_content[:10000]  
```

#### 4.2 提取文章概览

```python
# 从pydantic导入BaseModel和Field用于创建数据模型
from pydantic import BaseModel, Field  
```

定义一个Pydantic类`Overview`
- `summary`：表示对文章内容的总结
- `language`：表示文章所使用的语言
- `keyword`：表示文章中的关键词

```python
# 创建Overview类别
class Overview(BaseModel):
    """一段文本的概述"""
    summary: str = Field(description="提供内容的简明总结。")  # 内容摘要
    language: str = Field(description="提供编写内容所用的语言。")  # 内容语言
    keywords: str = Field(description="提供与内容相关的关键字。")  # 关键词
```

```python
# 将Overview数据模型转换为OpenAI函数
overview_tagging_function = [
    convert_pydantic_to_openai_function(Overview)
]
tagging_model = model.bind(
    functions=overview_tagging_function,
    function_call={"name":"Overview"}  # 绑定函数调用
)
tagging_chain = prompt | tagging_model | JsonOutputFunctionsParser()  # 创建标注链并加入解析器
```

```python
# 调用标注链
tagging_chain.invoke({"input": page_content})
```

#### 4.3 提取文章信息

```python
# 创建Paper类，用于标题和作者
class Paper(BaseModel):
    """提到的论文信息。"""
    title: str  # 论文标题
    author: Optional[str]  # 作者，可选字段

# 创建Info，用户提取论文论文信息列表
class Info(BaseModel):
    """要提取的信息"""
    papers: List[Paper] 
```

```python
# 将Info数据模型转换为OpenAI函数
paper_extraction_function = [
    convert_pydantic_to_openai_function(Info)
]
extraction_model = model.bind(
    functions=paper_extraction_function, 
    function_call={"name":"Info"}  # 绑定函数调用
)
```

```python
# 创建提取链并加入解析器
extraction_chain = prompt | extraction_model | JsonKeyOutputFunctionsParser(key_name="papers") 
```

```python
# 调用提取链，发现提取了论文本身的名称。因此接下里可以结合prompt改进
extraction_chain.invoke({"input": page_content})  
```

```python
template = """
A article will be passed to you. Extract from it all papers that are mentioned by this article. 
Do not extract the name of the article itself. If no papers are mentioned that's fine - you don't need to extract any! Just return an empty list.
Do not make up or guess ANY extra information. Only extract what exactly is in the text.
"""

template_chinese = """
一篇文章将转交给你。把这篇文章中提到的所有论文都摘录出来。
不要提取文章本身的名称。如果没有提到论文，那很好——你不需要提取任何论文!只返回一个空列表。
不要编造或猜测任何额外的信息。只提取文本中的内容。
"""
```

```python
# 使用定制化提示模板创建聊天提示
prompt = ChatPromptTemplate.from_messages([
    ("system", template_chinese),
    ("human", "{input}")
])
```

```python
# 重新创建提取链
extraction_chain = prompt | extraction_model | JsonKeyOutputFunctionsParser(key_name="papers")  
```

```python
# 再次调用提取链
extraction_chain.invoke({"input": page_content})  
```

```python
# 使用不相关输入调用提取链，不会返回有效信息
extraction_chain.invoke({"input": "hi"})  
```

#### 4.4 分块文本提取

```python
# 导入模块
from langchain.text_splitter import RecursiveCharacterTextSplitter 

# 实例化文本分割器
text_splitter = RecursiveCharacterTextSplitter(chunk_overlap=0)  
```

```python
# 分割文档内容，text_splitter可以将长文本切分成多个短文本
splits = text_splitter.split_text(doc.page_content)  

# 获取分割后的段落数量
len(splits)  
```

```python
# 定义函数用于扁平化列表
def flatten(matrix):
    flat_list = []
    for row in matrix:
        flat_list += row
    return flat_list  
```

```python
# 示例调用扁平化函数
flatten([[1, 2], [3, 4]])  
```

```python
# 打印第一个分割的文本块最后一千个字符
print(splits[0][-1000:])  
```

```python
# 导入模块
from langchain.schema.runnable import RunnableLambda  
```

```python
# 创建Lambda函数用于预处理文本
prep = RunnableLambda(
    lambda x: [{"input": doc} for doc in text_splitter.split_text(x)]  
)
```

```python
# 测试prep
print(prep.invoke("hi"))
print(len(prep.invoke("hi")))

# 将长文本放入，会切分成多个短文本
print(len(prep.invoke(doc.page_content)))
```

```python
# 创建链式调用，包括预处理、映射提取
# 多个短文本分别使用extraction_chain进行提取，将结果的list通过flatten函数扁平化到一起
chain = prep | extraction_chain.map() | flatten  
```

```python
chain.invoke(doc.page_content)
```

### 五、英文版模版

**2.1 创建Tagging函数**

```python
class Tagging(BaseModel):
    """Tag the piece of text with particular info."""
    sentiment: str = Field(description="sentiment of text, should be `pos`, `neg`, or `neutral`")
    language: str = Field(description="language of text (should be ISO 639-1 code)")
```

**2.2 通过LangChain实现Tagging**

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "Think carefully, and then tag the text as instructed"),
    ("user", "{input}")
])
```

**3.1 创建Extraction函数**

```python
class Person(BaseModel):
    """Information about a person."""
    name: str = Field(description="person's name")  
    age: Optional[int] = Field(description="person's age")  
```

```python
class Information(BaseModel):
    """Information to extract."""
    people: List[Person] = Field(description="List of info about people")
```

**3.2 通过LangChain实现创建Extraction函数**

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract the relevant information, if not explicitly provided do not guess. Extract partial info"), 
    ("human", "{input}")  
])
```

**4.2 提取文章概览**

```python
class Overview(BaseModel):
    """Overview of a section of text."""
    summary: str = Field(description="Provide a concise summary of the content.") 
    language: str = Field(description="Provide the language that the content is written in.") 
    keywords: str = Field(description="Provide keywords related to the content.") 
```

**4.3 提取文章信息**

```python
class Paper(BaseModel):
    """Information about papers mentioned."""
    title: str  
    author: Optional[str]  

class Info(BaseModel):
    """Information to extract"""
    papers: List[Paper] 
```

prompt 使用 `template`

```python
template = """
A article will be passed to you. Extract from it all papers that are mentioned by this article. 
Do not extract the name of the article itself. If no papers are mentioned that's fine - you don't need to extract any! Just return an empty list.
Do not make up or guess ANY extra information. Only extract what exactly is in the text.
"""
```

## 推荐学习资源

- [Stanford CS224n NLP](https://web.stanford.edu/class/cs224n/)
- [Hugging Face NLP Course](https://huggingface.co/learn/nlp-course/)
- [spaCy 官方文档](https://spacy.io/usage/)
- [Unified Structure Generation for IE (arXiv:2211.08761)](https://arxiv.org/abs/2211.08761)
- [Hugging Face 微调教程](https://huggingface.co/docs/transformers/main/en/training)

## 关联技能点

→ `embodied-data`、`prompt-eng`、`ft-tools`、`domain-llm`、`eval-ml`、`data-pipeline`

