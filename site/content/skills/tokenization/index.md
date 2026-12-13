+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "文本规范化与分词"
skill_id = "tokenization"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:10"
version = 3
description = "文本规范化与分词：文本规范化（大小写折叠/词目还原）、空格与正则分词、BPE 完整算法（频次合并/词尾符/贪心切分）、SentencePiece、分句、token 成本、中文词表设计与跨模型兼容。"
math = true
+++

# 分词与词表

> **等级**：基础 ｜ **子领域**：预训练 ｜ **技能 ID**：`tokenization`

## 技能概述

Tokenizer 把文本切成模型可处理的 token，是数据成本、上下文长度和多语言能力的第一道关口。它包含一条完整链路：先**规范化**文本、再按某种**切分策略**（规则或子词）断词、训练出词表、定义特殊符号、最后评估 token 成本与推理兼容性。BPE 与 SentencePiece 主导现代 LLM；中文因无空格、字符/词边界模糊，token 效率差异特别明显。

主线：**文本规范化 → 分词（规则 → 子词）→ 词表训练 → 特殊符号 → 成本评估 → 分句与推理兼容**。

```mermaid
flowchart TD
    A[原始语料] --> B[规范化: 大小写折叠/词目还原/Unicode]
    B --> C[切分: 空格/正则 → BPE/Unigram/WordPiece]
    C --> D[词表与合并规则]
    D --> E[特殊 token: BOS/EOS/PAD/tool]
    E --> F[编码: text -> ids]
    F --> G[token 数与成本统计]
    G --> H{效率达标?}
    H -->|否| C
    H -->|是| I[训练/推理使用 + 分句]
```

## 文本规范化

切分之前先把"写法不同但语义相同"的形式统一，减少词表膨胀、提升匹配率：

- **大小写折叠（case folding）**：把英文大写统一成小写。搜索场景用户常用小写，而计算机视大小写为不同字符，不折叠会导致人名/地名的大小写变体匹配失败。
- **词目还原（lemmatization）**：把变形词还原为词典原型——`am/is/are → be`、`cats/cat's → cat`。它借助词典（如 NLTK 的 WordNet），不同于更粗糙的**词干还原（stemming）**（按规则截断词缀，可能得到非真实词）。词形对语义影响小，却大幅撑大词表，故很多任务先做还原。
- **Unicode / 空白 / 全半角规范化**：同义字符不同编码会造成 token 碎片化，训练信号被分散。

注意：是否大小写折叠要看任务——NER、大小写敏感的场景可能要保留原始大小写信号。

## 分词方法：从规则到子词

### 空格与正则分词

印欧语系用空格分词，最简单就是按空格切（`text.split()`），但它**切不开紧跟单词的标点**。改进路线是用正则表达式描述"合法的词元模式"：

| 要处理的现象 | 正则思路 | 例 |
|---|---|---|
| 单词/标点 | `\w+`（字母数字下划线）、`\S\w*`（非空白起头） | 拆出 `No, it's free!` |
| 连字符 | `(?:[-']\w+)*`（非捕获组匹配连字符后接词） | `state-of-the-art` |
| 缩写 / 网址 | `(\w+\.)+\w+(\.)*`，`.` 需转义为 `\.` | `U.S.A.`、`arxiv.org` |
| 货币 / 百分比 | `\$?\d+(\.\d+)?%?` | `$3.40`、`3.5%` |
| 省略号 | `\.\.\.` | `...`（本身表意，需保留） |

要点：`.`、`+`、`?`、`(`、`)`、`$` 在正则中是元字符，匹配字面值必须加反斜杠转义；`\d` 是数字、`?` 表示前一项 0 或 1 次、`*` 是 0 或多次。规则法可控但难覆盖全部语言现象，现代系统多用子词算法。

NLTK 等工具包封装了上述分词、词性标注、词干还原、句法/语义分析等能力，可作为规则分词的现成实现。

### 子词分词与 BPE 算法

子词分词在字符与整词之间取平衡，兼顾词表规模与未登录词。**BPE（Byte-Pair Encoding）** 的训练是一个迭代合并过程：

1. 以字符为初始词表，按空格把语料切成词元，并可加词尾标识符（如 `_`）标记词边界——这样能更好区分相似子串（如 `form` **`al`** 与 `al` **`most`**）；
2. 统计语料中**最常相邻的两个符号** $C_1C_2$；
3. 把新符号 $C_1C_2$ 加入词表，并把语料中所有相邻的 $C_1,C_2$ 替换为它；
4. 重复 $k$ 次（$k$ 即目标合并次数 / 词表增量）。

**切分新句子**时，按合并规则在词表中习得的先后顺序（越早学得优先级越高）**贪心**地把字符反复合并，直到无法再合并。例：`nanjing beijing` 会先合成 `ng`、再合成 `be`、`bei`……得到子词序列。其他主流算法：

- **Unigram LM**：从大词表出发，逐步删除对语料似然贡献最小的 token。
- **WordPiece**：类似 BPE，但按似然增益而非纯频次合并（BERT 采用）。
- **Byte-level BPE**：以字节为基础，可表示任意 Unicode，但中文可能更费 token。

## 中文词表与成本

关注点：
- 单字、常用词、短语的平衡；标点、全角半角、繁简体规范化；数字与代码标识符的切分；中英混排场景；词表大小与 embedding 参数成本。

评价不是"看起来切得对"，而是同等语义下 token 数、下游困惑度与任务表现。

**token 成本**影响：训练时序列长度决定算力与上下文覆盖；推理时输出 token 数决定延迟与费用；RAG 文档切片和上下文预算受 token 限制；缓存命中受 token 边界影响。

**特殊符号与兼容**：BOS/EOS/PAD 必须明确；工具调用分隔符要唯一，避免与自然语言冲突；不同模型 tokenizer 不通用；投机解码要求草稿与目标 tokenizer 一致；升级 tokenizer 通常需要重训或大量适配。

## 分句

长文本（新闻、财报、日志）需先切成句子。最直觉是按 `! ? .` 等标点切，但存在**歧义**：英文句号 `.` 同时是缩写符（`Inc.`、`Ph.D.`、`Mr.`）和小数点（`3.5`、`.3%`）。稳妥做法是**先分词、再据词元判断句子边界**——缩写词元后不切、数字内部不切。

## 代码骨架

```python
import re
from transformers import AutoTokenizer

# 规则分词：组合多种模式（单词/缩写/货币/省略号）
pattern = r"\$?\d+(\.\d+)?%?|(\w+\.)+\w+|[a-zA-Z]+(?:[-'][a-zA-Z]+)*|\S\w*"
tokens = re.findall(pattern, "U.S.A. costs $3.40, not 3.5% ...")

tok = AutoTokenizer.from_pretrained(model_name)
ids = tok.encode("中文 tokenizer 成本分析", add_special_tokens=True)
print("tokens:", len(ids), [tok.decode([i]) for i in ids])
```

工程要点：统计 Chinese chars/token、tokens/1000 chars 和格式符号拆分率；对 prompt 模板做 token 级回归，防止改版后长度暴涨；保留原文与 token ids 的双向诊断工具；多语言任务不要只用英文语料训练词表。

## 对比表

| 算法 | 代表 | 优点 | 局限 |
|---|---|---|---|
| 空格/正则 | 早期系统 | 简单可控 | 难覆盖全部语言现象 |
| BPE | GPT 系列 | 简单高效 | 可能产生不自然切分 |
| Unigram | SentencePiece | 概率化、可控 | 训练更复杂 |
| Byte-BPE | GPT-2/3 | 全覆盖 | 中文效率可能低 |
| 字符级 | 早期模型 | 稳健 | 序列过长 |

## 面试追问链

- **Q：BPE 的训练与切分过程？** → 从字符集出发，迭代把最高频相邻符号对合并进词表；切分时按习得优先级贪心合并字符成子词。词尾标识符有助于区分跨词相同子串。
- **Q：为什么中文 token 成本常高于英文？** → 字节级词表可能把常用中文拆成多个 token，词表覆盖不足。
- **Q：BPE 和 Unigram / WordPiece 区别？** → BPE 按合并频次贪心扩展；Unigram 用语言模型概率删减词表；WordPiece 按似然增益合并。
- **Q：lemmatization 和 stemming 区别？** → 前者借词典还原为真实词目（cats→cat），后者按规则截词缀、可能不是真词。
- **Q：为什么要规范化 Unicode / 大小写？** → 同义字符不同编码或大小写会造成 token 碎片化、匹配失败、训练信号分散。
- **Q：分句为什么不能只按句号切？** → 句号可能是缩写（`Inc.`）或小数点（`3.5`），需先分词再判断边界。
- **Q：特殊 token 冲突会怎样？** → 用户输入可能伪造结构标记，破坏工具调用或对话边界。
- **Q：tokenizer 升级为什么危险？** → 同一文本映射改变，prompt、缓存、上下文长度和模型输入分布都会变。
- **Q：如何评估中文词表好坏？** → 看 token 效率、下游任务表现、格式稳定性和混排覆盖。

<!-- course-full-migration:hnlp:lesson2:start -->

## 动手学自然语言处理 · 第2章 文本规范化

在以英语为代表的印欧语系中，大部分语言都使用空格字符来切分词。因此分词的一种非常简单的方式就是基于空格进行分词：

```python
sentence = "I learn natural language processing with dongshouxueNLP, too."
tokens = sentence.split(' ')
print(f'输入语句：{sentence}')
print(f"分词结果：{tokens}")
```

从上面的代码可以看到，最简单的基于空格的分词方法无法将词与词后面的标点符号分割。如果标点符号对于后续任务（例如文本分类）并不重要，可以去除这些标点符号后再进一步分词：

```python
#引入正则表达式包
import re
sentence = "I learn natural language processing with dongshouxueNLP, too."
print(f'输入语句：{sentence}')

#去除句子中的“,”和“.”
sentence = re.sub(r'\,|\.','',sentence)
tokens = sentence.split(' ')
print(f"分词结果：{tokens}")
```

正则表达式使用单个字符串（通常称为“模式”即pattern）来描述、匹配对应文本中全部匹配某个指定规则的字符串。
我们也可以使用正则表达式来实现空格分词：

```python
import re
sentence = "Did you spend $3.4 on arxiv.org for your pre-print?"+\
    " No, it's free! It's ..."
# 其中，\w表示匹配a-z，A-Z，0-9和“_”这4种类型的字符，等价于[a-zA-Z0-9_]，
# +表示匹配前面的表达式1次或者多次。因此\w+表示匹配上述4种类型的字符1次或多次。
pattern = r"\w+"
print(re.findall(pattern, sentence))
```

处理标点：

```python

# 可以在正则表达式中使用\S来表示除了空格以外的所有字符（\s在正则表达式中表示空格字符，\S则相应的表示\s的补集）
# |表示或运算，*表示匹配前面的表达式0次或多次，\S\w* 表示先匹配除了空格以外的1个字符，后面可以包含0个或多个\w字符。
pattern = r"\w+|\S\w*"
print(re.findall(pattern, sentence))
```

处理连字符：

```python

# -表示匹配连字符-，(?:[-']\w+)*表示匹配0次或多次括号内的模式。(?:...)表示匹配括号内的模式，
# 可以和+/*等符号连用。其中?:表示不保存匹配到的括号中的内容，是re代码库中的特殊标准要求的部分。
pattern = r"\w+(?:[-']\w+)*"
print(re.findall(pattern, sentence))
```

将前面的匹配符号的模式\S\w\*组合起来，可以得到一个既可以处理标点符号又可以处理连字符的正则表达式：

```python
pattern = r"\w+(?:[-']\w+)*|\S\w*"
print(re.findall(pattern, sentence))
```

在英文简写和网址中，常常会使用'.'，它与英文中的句号为同一个符号，匹配这种情况的正则表达式为：

* 正则表达式模式：(\w+\\.)+\w+(\\.)*
* 符合匹配的字符串示例：
    * U.S.A.、arxiv.org
* 不符合的字符串示例：
    * <span style="text-decoration:underline">$</span>3<span style="text-decoration:underline">.</span>4、...

```python
#新的匹配模式
new_pattern = r"(?:\w+\.)+\w+(?:\.)*"
pattern = new_pattern +r"|"+pattern
print(re.findall(pattern, sentence))
```

需要注意的是，字符“.”在正则表达式中表示匹配任意字符，因此要表示字符本身的含义时，需要在该符号前面加入转义字符（Escape Character）"\\"，即“\\.”。同理，想要表示“+”“？”“(”“)”“$”这些特殊字符时，需要在前面加入转义字符“\\”。

在许多语言中，货币和百分比符号与数字是直接相连的，匹配这种情况的正则表达式为：

* 正则表达式模式：\\$?\d+(\\.\d+)?%?
* 符合匹配的字符串示例：
    * \$3.40、3.5%
* 不符合的字符串示例：
    * \$.4、1.4.0、1\%\%

```python
#新的匹配pattern，匹配价格符号
new_pattern2 = r"\$?\d+(?:\.\d+)?%?"
pattern = new_pattern2 +r"|" + new_pattern +r"|"+pattern
print(re.findall(pattern, sentence))
```

其中\d表示所有的数字字符，?表示匹配前面的模式0次或者1次。

省略号本身表达了一定的含义，因此要在分词中将其保留，匹配它的正则表达式为：

* 正则表达式模式：$\text{\\}$.$\text{\\}$.$\text{\\}$.
* 符合匹配的字符串示例：
    * ...

```python
#新的匹配pattern，匹配价格符号
new_pattern3 = r"\.\.\." 
pattern = new_pattern3 +r"|" + new_pattern2 +r"|" +\
    new_pattern +r"|"+pattern
print(re.findall(pattern, sentence))
```

<!-- #### 5. 基于NLTK工具包的分词 -->
NLTK {cite:p}`bird2009natural` 是基于Python的NLP工具包，也可以用于实现前面提到的基于正则表达式的分词。

<!-- 它包含了50个语料库和词汇库（如WordNet），并提供易于使用的接口。NLTK中包含了分类（Classification）、词性标注（Part-of-Speech Tagging，POS Tagging）、词干还原（Stemming）、序列标注（Sequence Labeling）、句法（Syntactic Parsing）和语义分析（Semantic Parsing）等文本处理工具。NLTK 是一个免费、开源、社区驱动的项目，适用于Windows、Mac OS X和Linux等各种平台，适用于各种用户人群。
 -->

```python
import re
import nltk
#引入NLTK分词器
from nltk.tokenize import word_tokenize
from nltk.tokenize import regexp_tokenize

tokens = regexp_tokenize(sentence,pattern)
print(tokens)
```

基于BPE的词元学习器。

给定一个词表包含所有的字符（如，{A, B, C, D, ..., a, b, c, d, ...}），词元学习器重复以下步骤来构建词表：

（1）找出在训练语料中最常相连的两个符号，这里称其为“$C_1$”和“$C_2$”；

（2）将新组合的符号“$C_1$$C_2$”加入词表当中；

（3）将训练语料中所有相连的“$C_1$”和“$C_2$”转换成“$C_1$$C_2$”；

（4）重复上述步骤$k$次。

假设有一个训练语料包含了一些方向和中国的地名的拼音：
```
nan nan nan nan nan nanjing nanjing beijing beijing beijing beijing beijing beijing dongbei dongbei dongbei bei bei
```
首先，我们基于空格将语料分解成词元，然后加入特殊符号“_”来作为词尾的标识符，通过这种方式可以更好地去包含相似子串的词语（例如区分al在form<span style="text-decoration:underline">al</span>和<span style="text-decoration:underline">al</span>most中的区别）。

第一步，根据语料构建初始的词表：

```python
corpus = "nan nan nan nan nan nanjing nanjing beijing beijing "+\
    "beijing beijing beijing beijing dongbei dongbei dongbei bei bei"
tokens = corpus.split(' ')

#构建基于字符的初始词表
vocabulary = set(corpus) 
vocabulary.remove(' ')
vocabulary.add('_')
vocabulary = sorted(list(vocabulary))

#根据语料构建词表
corpus_dict = {}
for token in tokens:
    key = token+'_'
    if key not in corpus_dict:
        corpus_dict[key] = {"split": list(key), "count": 0}
    corpus_dict[key]['count'] += 1

print(f"语料：")
for key in corpus_dict:
    print(corpus_dict[key]['count'], corpus_dict[key]['split'])
print(f"词表：{vocabulary}")
```

第二步，词元学习器通过迭代的方式逐步组合新的符号加入到词表中：

```python
for step in range(9):
    # 如果想要将每一步的结果都输出，请读者自行将max_print_step改成999
    max_print_step = 3
    if step < max_print_step or step == 8: 
        print(f"第{step+1}次迭代")
    split_dict = {}
    for key in corpus_dict:
        splits = corpus_dict[key]['split']
        # 遍历所有符号进行统计
        for i in range(len(splits)-1):
            # 组合两个符号作为新的符号
            current_group = splits[i]+splits[i+1]
            if current_group not in split_dict:
                split_dict[current_group] = 0
            split_dict[current_group] += corpus_dict[key]['count']

    group_hist=[(k, v) for k, v in sorted(split_dict.items(), \
        key=lambda item: item[1],reverse=True)]
    if step < max_print_step or step == 8:
        print(f"当前最常出现的前5个符号组合：{group_hist[:5]}")
    
    merge_key = group_hist[0][0]
    if step < max_print_step or step == 8:
        print(f"本次迭代组合的符号为：{merge_key}")
    for key in corpus_dict:
        if merge_key in key:
            new_splits = []
            splits = corpus_dict[key]['split']
            i = 0
            while i < len(splits):
                if i+1>=len(splits):
                    new_splits.append(splits[i])
                    i+=1
                    continue
                if merge_key == splits[i]+splits[i+1]:
                    new_splits.append(merge_key)
                    i+=2
                else:
                    new_splits.append(splits[i])
                    i+=1
            corpus_dict[key]['split']=new_splits
            
    vocabulary.append(merge_key)
    if step < max_print_step or step == 8:
        print()
        print(f"迭代后的语料为：")
        for key in corpus_dict:
            print(corpus_dict[key]['count'], corpus_dict[key]['split'])
        print(f"词表：{vocabulary}")
        print()
        print('-------------------------------------')
```

得到学习到的词表之后，给定一句新的句子，使用BPE词元分词器根据词表中每个符号学到的顺序，贪心地将字符组合起来。例如输入是“nanjing beijing”，那么根据上面例子里的词表，会先把“n”和“g”组合成“ng”，然后组合“be”“bei”……最终分词成：

```python
ordered_vocabulary = {key: x for x, key in enumerate(vocabulary)}
sentence = "nanjing beijing"
print(f"输入语句：{sentence}")
tokens = sentence.split(' ')
tokenized_string = []
for token in tokens:
    key = token+'_'
    splits = list(key)
    #用于在没有更新的时候跳出
    flag = 1
    while flag:
        flag = 0
        split_dict = {}
        #遍历所有符号进行统计
        for i in range(len(splits)-1): 
            #组合两个符号作为新的符号
            current_group = splits[i]+splits[i+1] 
            if current_group not in ordered_vocabulary:
                continue
            if current_group not in split_dict:
                #判断当前组合是否在词表里，如果是的话加入split_dict
                split_dict[current_group] = ordered_vocabulary[current_group] 
                flag = 1
        if not flag:
            continue
            
        #对每个组合进行优先级的排序（此处为从小到大）
        group_hist=[(k, v) for k, v in sorted(split_dict.items(),\
            key=lambda item: item[1])] 
        #优先级最高的组合
        merge_key = group_hist[0][0] 
        new_splits = []
        i = 0
        # 根据优先级最高的组合产生新的分词
        while i < len(splits):
            if i+1>=len(splits):
                new_splits.append(splits[i])
                i+=1
                continue
            if merge_key == splits[i]+splits[i+1]:
                new_splits.append(merge_key)
                i+=2
            else:
                new_splits.append(splits[i])
                i+=1
        splits=new_splits
    tokenized_string+=splits

print(f"分词结果：{tokenized_string}")
```

大小写折叠（case folding）是将所有的英文大写字母转化成小写字母的过程。在搜索场景中，用户往往喜欢使用小写，而在计算机中，大写字母和小写字母并非同一字符，当遇到用户想要搜索一些人名、地名等带有大写字母的专有名词的情况下，正确的搜索结果可能会比较难匹配上。

```python
# Case Folding
sentence = "Let's study Hands-on-NLP"
print(sentence.lower())
```

在诸如英文这样的语言中，很多单词都会根据不同的主语、语境、时态等情形修改形态，而这些单词本身表达的含义是接近甚至是相同的。例如英文中的am、is、are都可以还原成be，英文名词cat根据不同情形有cat、cats、cat's、cats'等多种形态。这些形态对文本的语义影响相对较小，但是大幅度提高了词表的大小，因而提高了自然语言处理模型的构建成本。因此在有些文本处理问题上，会将所有的词进行词目还原（lemmatization），即找出词的原型。人类在学习这些语言的过程中，可以通过词典找词的原型；类似地，计算机可以通过建立词典来进行词目还原：

```python
# 构建词典
lemma_dict = {'am': 'be','is': 'be','are': 'be','cats': 'cat',\
    "cats'": 'cat',"cat's": 'cat','dogs': 'dog',"dogs'": 'dog',\
    "dog's": 'dog', 'chasing': "chase"}

sentence = "Two dogs are chasing three cats"
words = sentence.split(' ')
print(f'词目还原前：{words}')
lemmatized_words = []
for word in words:
    if word in lemma_dict:
        lemmatized_words.append(lemma_dict[word])
    else:
        lemmatized_words.append(word)

print(f'词目还原后：{lemmatized_words}')
```

另外，也可以利用NLTK自带的词典来进行词目还原：

```python
import nltk
#引入nltk分词器、lemmatizer，引入wordnet还原动词
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

#下载分词包、wordnet包
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)

lemmatizer = WordNetLemmatizer()
sentence = "Two dogs are chasing three cats"

words = word_tokenize(sentence)
print(f'词目还原前：{words}')
lemmatized_words = []
for word in words:
    lemmatized_words.append(lemmatizer.lemmatize(word, wordnet.VERB))

print(f'词目还原后：{lemmatized_words}')
```

很多实际场景中，我们往往需要处理很长的文本，例如新闻、财报、日志等。让计算机直接同时处理整个文本会非常的困难，因此需要将文本分成许多句子来让计算机分别进行处理。对于分句问题，最常见的方法是根据标点符号来分割文本，例如“！”“？”“。”等符号。然而，在某些语言当中，个别分句符号会有歧义。例如英文中的句号“.”也同时有省略符（例如“Inc.”、“Ph.D.”、“Mr.”等）、小数点（例如“3.5”、“.3%”）等含义。这些歧义会导致分句困难。为了解决这种问题，常见的方案是先进行分词，使用基于正则表达式或者基于机器学习的分词方法将文本分解成词元，随后基于符号判断句子边界。例如：

```python
sentence_spliter = set([".","?",'!','...'])
sentence = "Did you spend $3.4 on arxiv.org for your pre-print? " + \
    "No, it's free! It's ..."

tokens = regexp_tokenize(sentence,pattern)

sentences = []
boundary = [0]
for token_id, token in enumerate(tokens):
    # 判断句子边界
    if token in sentence_spliter:
        #如果是句子边界，则把分句结果加入进去
        sentences.append(tokens[boundary[-1]:token_id+1]) 
        #将下一句句子起始位置加入boundary
        boundary.append(token_id+1) 

if boundary[-1]!=len(tokens):
    sentences.append(tokens[boundary[-1]:])

print(f"分句结果：")
for seg_sentence in sentences:
    print(seg_sentence)
```

<!-- ## 参考文献

```{bibliography}
:style: plain
:filter: docname in docnames
``` -->

<!-- course-full-migration:hnlp:lesson2:end -->

## 推荐学习资源

- [Hugging Face Tokenizer 文档](https://huggingface.co/docs/transformers/tokenizer_summary)
- [SentencePiece 项目](https://github.com/google/sentencepiece)
- [Neural Machine Translation of Rare Words with Subword Units (BPE)](https://aclanthology.org/P16-1162/)
- [GPT-2 Byte-level BPE 说明](https://huggingface.co/docs/transformers/model_doc/gpt2)

## 关联技能点

→ `llm`、`transformer`、`embedding`、`prompt-eng`、`quant`、`pt-data`
