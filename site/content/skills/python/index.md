+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Python"
skill_id = "python"
level = "基础"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:50"
version = 4
description = "Python 技能讲解：从零基础到实战的系统路径——环境搭建、语法基础、数据结构、面向对象、模块与包、文件 I/O、异常处理、标准库，再到生成器/装饰器/typing/asyncio 核心特性与 uv/ruff 工程化工具链；每章附代码示例与自测。"
math = false
+++

Python 是当前最流行的通用编程语言之一，以简洁优雅的语法和强大的生态
系统著称。它是整个技能树的宿主语言：PyTorch 训练、数据处理、评测
脚本、Agent 编排全部跑在它上面。本文从零基础到实战系统梳理核心知识
路径：**语法基础 → 数据结构 → 面向对象 → 模块与文件 → 异常 →
标准库 → 核心特性（生成器/装饰器/typing/asyncio）→ 工程化工具链**，
每章附代码示例与自测题。

## 核心知识点

### 1. 环境搭建

- **Python 安装**：推荐 3.10 或更新版本（`match-case` 可用）。
  官网 [python.org/downloads](https://www.python.org/downloads/)；
  macOS 用 Homebrew（`brew install python`），Linux 用包管理器
  （`sudo apt install python3`）。
- **虚拟环境隔离依赖**：pip 装第三方库；每个项目独立环境，避免
  版本冲突：
  ```bash
  python -m venv myenv && source myenv/bin/activate   # venv（内置）
  uv venv && source .venv/bin/activate                # uv（更快，见第 13 章）
  ```
  conda 集包管理与环境一体（数据科学场景）；pipenv/poetry 更现代
  （自动 lock 文件）；**uv** 用 Rust 重写、毫秒级安装，2024 后新项目
  事实标准。
- **编辑器**：VS Code（免费，Python 扩展必装）入门首选；PyCharm
  Community 适合大型项目；Jupyter Notebook 适合交互式学习与数据
  探索。

### 2. 语法基础

- **动态类型**：变量无需声明，赋值即创建。核心类型：`int`（任意
  精度，无溢出）、`float`、`str`、`bool`、`None`。**一切皆对象，
  变量是引用而非容器**：`is` 比较对象身份（内存地址），`==` 比较
  值——这是所有"两个变量怎么互相影响了"问题的答案。
- **缩进是语法**：4 空格表示代码块，不是风格选择。控制流：
  `if-elif-else`、`for`（遍历可迭代对象 / `range(n)`）、`while`；
  `for ... else`（循环未被 `break` 才走 else，搜索模式标准写法）；
  `match x:`（3.10+ 结构模式匹配，可解构 dict/类）。
- **函数**：`def` 定义；docstring 是文档；默认参数、关键字参数、
  `*args`/`**kwargs` 收集与转发；`lambda` 只做单表达式（排序
  `key=lambda x: x["age"]` 场景）。
  ```python
  def greet(name, greeting="你好"):
      """向指定用户打招呼"""
      return f"{greeting}, {name}!"

  print(greet("Alice"))                # 你好, Alice!
  print(greet("Bob", greeting="Hi"))   # Hi, Bob!
  ```
- **函数是一等公民**：可传参、可赋值、可返回——这是装饰器与高阶
  函数的基础。
- **可变默认参数陷阱**：默认值在 `def` 时求值一次，
  `def f(x, acc=[])` 的 `acc` 跨调用共享——必须用 `None` 哨兵：
  `def f(x, acc=None): acc = acc or []`。
- **作用域 LEGB**：Local → Enclosing → Global → Builtin；闭包迟到
  绑定（循环里建 lambda 捕获的是变量不是值）。

### 3. 数据结构

- **list（有序可变）**：`append/insert/remove/pop`；切片
  `nums[1:4]` / `nums[::2]` / `nums[::-1]`（反转）；`sort()` 原地
  vs `sorted()` 返回新列表。
- **dict（键值对，O(1) 哈希查找）**：3.7+ 保证插入顺序；
  `student.get("email", "未设置")` 安全访问；`items()` 遍历；
  字典推导式 `{x: x**2 for x in range(5)}`；合并 `d1 | d2`（3.9+）。
- **tuple（不可变）**：解包 `x, y = point`；多返回值、字典键。
- **set（无序不重复）**：交 `a & b`、并 `a | b`、差 `a - b`；
  去重一步 `set(xs)`。
- **推导式（Pythonic 写法）**：
  ```python
  squares = [x**2 for x in range(10)]
  evens   = [x for x in range(20) if x % 2 == 0]
  ```
  嵌套两层是可读性上限，超过拆显式循环（生成器形态见第 9 章）。

### 4. 面向对象

- **类是蓝图**：`__init__` 构造、`self` 代表实例；**类变量所有
  实例共享**（`species_count`），实例变量各存各的（`self.name`）。
- **`__str__` vs `__repr__`**：前者定义 `print()` 输出（面向用户），
  后者定义调试输出（面向开发者，应可复现对象）。
- **继承与多态**：`super().__init__()` 调父类构造（按 MRO 解析，
  多继承走 C3 线性化）；方法重写后同一接口不同行为。
  ```python
  class Dog(Animal):
      def __init__(self, name, age, breed):
          super().__init__(name, age)
          self.breed = breed
      def speak(self):                      # 重写（多态）
          return f"{self.name} says: Woof!"
  ```
- **魔术方法（dunder）**：让自定义类像内置类型——`__len__`、
  `__getitem__`（支持迭代/切片/`in`）、`__eq__`/`__hash__`（相等性
  与可哈希必须一致）、`__iter__`、`__enter__/__exit__`。Python 的
  鸭子类型 = 实现协议即拥有能力。
- **三件配套**：`@classmethod` 做备选构造器、`@staticmethod` 表示
  纯组织代码、`@property` 做只读/校验属性；样板全交给
  `@dataclass`（见第 11 章）。

### 5. 模块与包

- **模块 = .py 文件，包 = 含 `__init__.py` 的目录**。导入方式：
  `import math`（整模块）、`from os.path import join, exists`
  （特定函数）、`import numpy as np`（别名）；**避免
  `from module import *`**（污染命名空间）。
- **入口分离**：`if __name__ == "__main__":` 让文件既能当模块被
  导入、又能当脚本执行；`import` 按 `sys.path` 搜索（脚本目录、
  环境变量）。
- **pip 常用命令**：`pip install requests`、
  `pip install requests==2.28.0`（锁版本）、
  `pip install -r requirements.txt`（批量）、
  `pip freeze > requirements.txt`（导出环境）。
- **最佳实践**：每项目独立虚拟环境 + 锁文件
  （requirements.txt / pyproject.toml）保证可复现。

### 6. 文件 I/O 与序列化

- **with 语句必用**：异常路径也保证文件关闭；**encoding="utf-8"
  必显式**（跨平台编码问题）：
  ```python
  with open("data.txt", "r", encoding="utf-8") as f:
      content = f.read()
  with open("output.txt", "w", encoding="utf-8") as f:
      f.write("第一行\n")
  ```
- **上下文管理器协议**：`with` 背后是 `__enter__/__exit__`——
  退出时**无论正常返回还是抛异常**都执行清理。`@contextmanager`
  把生成器变成上下文管理器：
  ```python
  from contextlib import contextmanager

  @contextmanager
  def timer(name):
      t0 = time.perf_counter()
      try:
          yield
      finally:                       # 异常也会走到这里
          print(f"[{name}] {time.perf_counter() - t0:.3f}s")
  ```
  多资源动态叠加用 `contextlib.ExitStack()`。算法侧典型：
  `torch.no_grad()` / `autocast()` 就是上下文管理器。
- **JSON**：`json.dumps/loads`（字符串）、`json.dump/load`（文件）；
  `ensure_ascii=False` 保中文可读。其他：pickle（Python 专用二进制，
  仅限自家数据）、yaml（配置文件，需 pyyaml）。

### 7. 异常处理

- **四段语义**：`try`（试探）/ `except`（捕获）/ `else`（无异常才
  执行）/ `finally`（必然执行，资源清理）。
- **最佳实践**：优先捕获**具体异常类型**；**禁裸 `except:`**（连
  `KeyboardInterrupt` 都吞）；`raise ... from e` 保留异常因果链。
  ```python
  class InsufficientFundsError(Exception):
      def __init__(self, balance, amount):
          super().__init__(f"余额不足：{balance} < {amount}")

  def withdraw(balance, amount):
      if amount > balance:
          raise InsufficientFundsError(balance, amount)
      return balance - amount
  ```
- **EAFP vs LBYL**：先做出错再处理（Easier to Ask Forgiveness）比
  先检查再动手（Look Before You Leap）更 Pythonic，且天然规避
  检查与执行之间的竞态。

### 8. 常用标准库（batteries included）

| 模块 | 用途 | 高频件 |
| --- | --- | --- |
| os / pathlib | 系统/路径 | pathlib 路径对象替代字符串拼接 |
| sys | 系统相关 | 命令行参数、模块搜索路径 |
| collections | 增强容器 | defaultdict、Counter、namedtuple、deque |
| itertools | 迭代器工具 | islice、takewhile、chain |
| functools | 函数工具 | lru_cache、partial |
| datetime | 日期时间 | 运算、格式化、时区 |
| re | 正则 | 匹配/搜索/替换 |
| logging | 日志 | DEBUG/INFO/WARNING/ERROR 分级 |
| argparse | 命令行 | 选项与参数解析 |
| json / csv | 数据格式 | 读写解析 |

```python
from pathlib import Path
from collections import Counter

p = Path("data") / "2024" / "report.csv"      # 路径拼接
freq = Counter(words).most_common(2)          # 词频 Top2
```

### 9. 推导式与生成器深入

- **生成器表达式**：`(f(x) for x in xs)`——惰性求值，**O(1) 内存**。
  处理大文件/大数据集不落中间列表：
  ```python
  with open("huge.csv") as f:                  # 流式统计
      total = sum(float(l.split(",")[2]) for l in f)
  ```
- **`yield` 生成器函数**：函数体内出现 `yield` 即生成器，调用不执行
  函数体，消费时才逐段执行；`yield from` 委托子生成器；
  `itertools.islice/takewhile/chain` 组合成数据管道——这是
  `pt-data` 里 DataLoader 流水线的语言基础。
- **选择**：需要反复迭代/索引 → list；只消费一次/数据量大 → 生成器
  （二次遍历会耗尽，需重建）。

### 10. 装饰器与元编程

- **闭包是前提**：装饰器 = 接收函数返回新函数的语法糖；**必须
  `@functools.wraps(f)`** 保留函数名/docstring，否则调试与序列化
  都受影响。
- **带参装饰器**（三层嵌套）：
  ```python
  def retry(times=3, delay=1.0):
      def deco(fn):
          @functools.wraps(fn)
          def wrapper(*args, **kwargs):
              for i in range(times):
                  try: return fn(*args, **kwargs)
                  except Exception:
                      if i == times - 1: raise
                      time.sleep(delay)
          return wrapper
      return deco
  ```
- 装饰器也可装饰类（注册式插件：路由表、hook 表的标准实现）。
- **`__getattr__` vs `__getattribute__`**：前者只在常规查找失败时
  触发（动态代理/转发），后者拦截一切访问（慎用）——读懂 nn.Module
  的参数注册需要这一对概念。元类与 ABC 日常多读少写
  （`@abstractmethod` 定义接口契约）。

### 11. 类型标注与 mypy

- **现代写法**：`def f(x: int | None = None) -> list[str]:`
  （3.10+ 联合、3.9+ 内置泛型，不再需要 `Optional/List`）；
  `Callable[[int], str]`、`TypedDict` 描述 dict 结构、`Literal`
  约束取值域。
- **Protocol 结构化类型**：有对应方法即匹配、无需继承——鸭子类型的
  静态版，mock/替换实现零成本。
- **dataclass vs pydantic**：`@dataclass(slots=True, frozen=True)`
  做内部数据结构；pydantic 做边界数据（配置、API 请求）的运行时
  校验。分界：内部信任 → dataclass，边界不信任 → pydantic。
- **mypy 价值**：类型是接口契约，重构兜底；`--strict` 是目标档位。
  标注**零运行时开销**（存 `__annotations__` 不参与执行），但运行时
  可读——FastAPI/typer 的依赖注入正建立在 `inspect.signature`
  解析标注之上。

### 12. asyncio 协程

- **本质**：事件循环上的协作式调度；`async def` 定义可暂停函数，
  `await` 让出控制权。并发来自"等 IO 时让别人跑"，不是并行。
- **并发原语**：`gather`（聚合，注意异常传播）、`TaskGroup`
  （3.11+ 结构化并发，子任务异常自动取消同组）、`Semaphore` 限流。
  ```python
  async with asyncio.TaskGroup() as tg:       # 3.11+
      for url in urls:
          tg.create_task(fetch(url))
  ```
- **适用边界**：IO 密集（批量下载/日志上报/服务调用）收益大；CPU
  密集走 `ProcessPoolExecutor` 绕开 GIL。算法工程典型：训练主循环
  同步跑，数据下载/指标上报旁路异步。
- **GIL 动向**：numpy/PyTorch 在 C 扩展里释放 GIL 是当下并行主力；
  3.13 起 free-threading（no-GIL，PEP 703）实验性落地，观察即可。

### 13. 工程化工具链

- **PEP 8 风格基线**：4 空格缩进、行宽 79、函数类间空两行、
  `snake_case` 变量函数 / `CamelCase` 类——交给格式化工具自动解决，
  评审不争论格式。
- **pyproject.toml 是唯一事实**（PEP 518/621）：依赖与工具配置
  （ruff/pytest/mypy）收敛进一个文件。
- **依赖管理**：pip+venv（手动易漂移）→ poetry（引入 lock）→
  **uv**（Rust 实现：虚拟环境+安装+锁定+多版本解释器一体，毫秒级，
  新项目事实标准）。**锁文件（uv.lock / poetry.lock）必须进版本库**，
  保证可复现。
- **ruff**：lint（替代 flake8/pyflakes/pyupgrade）+ format（对标
  black）+ import 排序三合一，单二进制毫秒级；规则集从 `E,F` 起步
  按需开 `B`（bugbear）。
- **pytest**：fixture 依赖注入、`@pytest.mark.parametrize` 参数化、
  `tmp_path` 隔离文件副作用。算法侧最小实践 = 给数据预处理和指标
  计算写参数化单测（golden value 对拍）：
  ```python
  def test_calculate_bmi():
      assert calculate_bmi(70, 1.75) == 22.857142857142858
      assert calculate_bmi(60, 1.60) == 23.4375
  ```
- **pre-commit + CI 门禁**：本地提交前自动跑 ruff/mypy/pytest，
  远端 CI 同一配置复跑——质量左移。

## 验收自测

**语法基础**：
1. 用列表推导式生成 1-100 中所有能被 3 整除但不能被 5 整除的数。
2. `def f(x, acc=[])` 连续调用两次会发生什么？怎么改？
3. `is` 与 `==` 的区别？`a = b = []` 后 `a.append(1)`，`b` 是什么？

**数据结构**：
4. `[1,2,2,3,3,3,4]` 用至少两种方法去重。
5. `student["email"]` 与 `student.get("email")` 在键不存在时的行为差异？
6. 生成器二次遍历会发生什么？需要反复迭代时应选什么？

**面向对象**：
7. 定义 Vector 类：`__add__`（加法）、`__mul__`（标量乘）、
   `__len__`（长度）。
8. 类变量与实例变量的区别（`species_count` 例子为什么用
   `Animal.species_count += 1`）？
9. `__str__` 与 `__repr__` 各在什么场景生效？

**文件与异常**：
10. `with` 块内抛异常，`__exit__` 会执行吗？为什么文件操作必用 with？
11. 为什么禁裸 `except:`？它连什么异常都会吞掉？

**生成器与装饰器**：
12. 写出流式统计 10GB 文本某列均值的骨架（不允许整文件读入）。
13. 实现带参装饰器 `@retry(times=3, delay=1)`。
14. 不加 `@functools.wraps` 会丢什么？什么场景立刻暴露？

**typing 与工程化**：
15. `Protocol` 与 ABC 的分界？为什么 Protocol 更适合做接口？
16. dataclass 与 pydantic 各自的适用边界？
17. uv.lock 为什么必须进版本库？它解决 pip 的什么问题？

**asyncio**：
18. asyncio 的"并发"与多线程"并行"本质区别（事件循环在等什么）？
19. CPU 密集任务放进 `async def` 会发生什么？正确做法？

## 学习资源

| 类型 | 名称 | 说明 |
| --- | --- | --- |
| 官方文档 | [Python 官方文档与教程](https://docs.python.org/3/) | Language Reference + 标准库 + Tutorial，最权威一手 |
| 规范 | [PEP 8](https://peps.python.org/pep-0008/) | 官方代码风格规范 |
| 书籍 | 《Python Crash Course》（Eric Matthes） | 入门书：项目驱动，语法到 Web/数据/游戏 |
| 在线书 | [Automate the Boring Stuff with Python](https://automatetheboringstuff.com/) | 实用导向：用 Python 自动化日常任务，免费在线阅读 |
| 书籍 | 《流畅的 Python》（Luciano Ramalho） | 进阶必读：数据模型/并发/元编程 |
| 书籍 | 《Python Cookbook》（David Beazley） | 食谱式技巧，15 主题数百条 |
| 教程站 | Real Python | 高质量教程，入门到进阶 | —（外网补链） |
| 课程 | CS50's Introduction to Programming with Python | 哈佛免费课（David Malan） | —（外网补链） |
| 刷题 | LeetCode 力扣 / Exercism / Codewars / Project Euler | 算法与练习平台 | —（外网补链） |
| 专栏 | [Python 工程实践指南（Tingde Liu）](https://tingdeliu.github.io/Python-Engineering-Survey/) | 研究系列 · 工程实践；已入资源台账（页面「参考资源」chip 自动挂接） |

## 学习顺序

零基础按 8 周路线（每周 10-15 小时）：

| 周次 | 主题 | 实践项目 |
| --- | --- | --- |
| 第 1-2 周 | 语法基础 + 控制流 + 函数（第 1-2 章） | 猜数字游戏、简易计算器 |
| 第 3 周 | 数据结构（第 3 章） | 通讯录管理系统、词频统计器 |
| 第 4 周 | 面向对象（第 4 章） | 学生成绩管理系统 |
| 第 5 周 | 文件 I/O + 异常处理（第 6-7 章） | CSV 分析脚本、日志解析器 |
| 第 6 周 | 模块与包 + 标准库（第 5、8 章） | 命令行 TODO 管理器 |
| 第 7 周 | 第三方库 requests + JSON API | 天气查询、GitHub API 客户端 |
| 第 8 周 | 风格 + 测试 + 综合项目（第 13 章） | 爬虫/数据分析/自动化小项目 |

已有基础者直接走核心特性层：**第 9-10 章（生成器/装饰器，看懂
框架惯用法）→ 第 11 章 typing（补类型跑 strict）→ 第 12 章 asyncio
（有真实 IO 并发需求再深入）→ 第 13 章工程化收口（uv 建项目 +
ruff + pytest + pre-commit，从"会写"到"能交付"）**。

之后沿「路线·编程与数学地基」线无缝衔接：`cpp`（底层与性能）→ pytorch
四件套（`pt-autograd` → `pt-data` → `pt-amp` → `pt-ckpt`）——那四件
套的所有工程载体都是本文的 Python 惯用法。

## 跨领域交叉

- `pytorch`（体系）：宿主语言——`nn.Module` 就是一个类（参数注册 =
  `__setattr__` 元编程）、`@torch.no_grad()` 是装饰器与上下文管理器
- `pt-data`：DataLoader 的迭代机制 = 生成器 + 迭代器协议 + 多进程
- `numpy`：数组操作与 PyTorch Tensor 高度相似；C 加速数值底座，
  Python 胶水层
- `cpp` / `cpp-perf`：互操作走 pybind11/Cython；PyTorch 底层大量
  C++，深入模型部署或自定义 CUDA 算子必备（推理部署性能对照：GIL
  vs 原生多线程）
- `docker` / `git` / `shell`：同属 L0 工程工具前置，uv 管住解释器与
  依赖后，容器层只需关心系统库

<!-- course-full-migration:d2l:lookup-api -->
## 查阅文档

**〔mxnet〕**
由于篇幅限制，本书不可能介绍每一个MXNet函数和类。
API文档、其他教程和示例提供了本书之外的大量文档。
本节提供了一些查看MXNet API的指导。

**〔pytorch〕**
由于篇幅限制，本书不可能介绍每一个PyTorch函数和类。
API文档、其他教程和示例提供了本书之外的大量文档。
本节提供了一些查看PyTorch API的指导。

**〔tensorflow〕**
由于篇幅限制，本书不可能介绍每一个TensorFlow函数和类。
API文档、其他教程和示例提供了本书之外的大量文档。
本节提供了一些查TensorFlow API的指导。

### 查找模块中的所有函数和类

为了知道模块中可以调用哪些函数和类，可以调用`dir`函数。
例如，我们可以(**查询随机数生成模块中的所有属性：**)

```python
from mxnet import np
print(dir(np.random))
```

```python
#@tab pytorch
import torch
print(dir(torch.distributions))
```

```python
#@tab tensorflow
import tensorflow as tf
print(dir(tf.random))
```

```python
#@tab paddle
import warnings
warnings.filterwarnings(action='ignore')
import paddle
print(dir(paddle.distribution))
```

通常可以忽略以“`__`”（双下划线）开始和结束的函数，它们是Python中的特殊对象，
或以单个“`_`”（单下划线）开始的函数，它们通常是内部函数。
根据剩余的函数名或属性名，我们可能会猜测这个模块提供了各种生成随机数的方法，
包括从均匀分布（`uniform`）、正态分布（`normal`）和多项分布（`multinomial`）中采样。

### 查找特定函数和类的用法

有关如何使用给定函数或类的更具体说明，可以调用`help`函数。
例如，我们来[**查看张量`ones`函数的用法。**]

```python
help(np.ones)
```

```python
#@tab pytorch
help(torch.ones)
```

```python
#@tab tensorflow
help(tf.ones)
```

```python
#@tab paddle
help(paddle.ones)
```

从文档中，我们可以看到`ones`函数创建一个具有指定形状的新张量，并将所有元素值设置为1。
下面来[**运行一个快速测试**]来确认这一解释：

```python
np.ones(4)
```

```python
#@tab pytorch
torch.ones(4)
```

```python
#@tab tensorflow
tf.ones(4)
```

```python
#@tab paddle
paddle.ones([4], dtype='float32')
```

在Jupyter记事本中，我们可以使用`?`指令在另一个浏览器窗口中显示文档。
例如，`list?`指令将创建与`help(list)`指令几乎相同的内容，并在新的浏览器窗口中显示它。
此外，如果我们使用两个问号，如`list??`，将显示实现该函数的Python代码。

### 小结

* 官方文档提供了本书之外的大量描述和示例。
* 可以通过调用`dir`和`help`函数或在Jupyter记事本中使用`?`和`??`查看API的用法文档。

### 练习

1. 在深度学习框架中查找任何函数或类的文档。请尝试在这个框架的官方网站上找到文档。

**〔mxnet〕**
[Discussions](https://discuss.d2l.ai/t/1764)

**〔pytorch〕**
[Discussions](https://discuss.d2l.ai/t/1765)

**〔tensorflow〕**
[Discussions](https://discuss.d2l.ai/t/1763)

**〔paddle〕**
[Discussions](https://discuss.d2l.ai/t/11686)

<!-- course-full-migration:d2l:jupyter -->
## 使用Jupyter Notebook

本节介绍如何使用Jupyter Notebook编辑和运行本书各章中的代码。确保你已按照 :ref:`chap_installation`中的说明安装了Jupyter并下载了代码。如果你想了解更多关于Jupyter的信息，请参阅其[文档](https://jupyter.readthedocs.io/en/latest/)中的优秀教程。 

### 在本地编辑和运行代码

假设本书代码的本地路径为`xx/yy/d2l-en/`。使用shell将目录更改为此路径（`cd xx/yy/d2l-en`）并运行命令`jupyter notebook`。如果浏览器未自动打开，请打开http://localhost:8888。此时你将看到Jupyter的界面以及包含本书代码的所有文件夹，如 下图所示

![包含本书代码的文件夹](/img/d2l/jupyter00.png)
:width:`600px`

你可以通过单击网页上显示的文件夹来访问notebook文件。它们通常有后缀“.ipynb”。为了简洁起见，我们创建了一个临时的“test.ipynb”文件。单击后显示的内容如 下图所示。此notebook包括一个标记单元格和一个代码单元格。标记单元格中的内容包括“This Is a Title”和“This is text.”。代码单元包含两行Python代码。 

![“test.ipynb”文件中的markdown和代码块](/img/d2l/jupyter01.png)
:width:`600px`

双击标记单元格以进入编辑模式。在单元格末尾添加一个新的文本字符串“Hello world.”，如 下图所示。 

![编辑markdown单元格](/img/d2l/jupyter02.png)
:width:`600px`

如 下图所示，单击菜单栏中的“Cell” $\rightarrow$ “Run Cells”以运行编辑后的单元格。 

![运行单元格](/img/d2l/jupyter03.png)
:width:`600px`

运行后，markdown单元格如 下图所示。 

![编辑后的markdown单元格](/img/d2l/jupyter04.png)
:width:`600px`

接下来，单击代码单元。将最后一行代码后的元素乘以2，如 下图所示。 

![编辑代码单元格](/img/d2l/jupyter05.png)
:width:`600px`

你还可以使用快捷键（默认情况下为Ctrl+Enter）运行单元格，并从 下图获取输出结果。 

![运行代码单元格以获得输出](/img/d2l/jupyter06.png)
:width:`600px`

当一个notebook包含更多单元格时，我们可以单击菜单栏中的“Kernel”$\rightarrow$“Restart & Run All”来运行整个notebook中的所有单元格。通过单击菜单栏中的“Help”$\rightarrow$“Edit Keyboard Shortcuts”，可以根据你的首选项编辑快捷键。 

### 高级选项

除了本地编辑，还有两件事非常重要：以markdown格式编辑notebook和远程运行Jupyter。当我们想要在更快的服务器上运行代码时，后者很重要。前者很重要，因为Jupyter原生的ipynb格式存储了大量辅助数据，这些数据实际上并不特定于notebook中的内容，主要与代码的运行方式和运行位置有关。这让git感到困惑，并且使得合并贡献非常困难。幸运的是，还有另一种选择——在markdown中进行本地编辑。 

#### Jupyter中的Markdown文件

如果你希望对本书的内容有所贡献，则需要在GitHub上修改源文件（md文件，而不是ipynb文件）。使用notedown插件，我们可以直接在Jupyter中修改md格式的notebook。 

首先，安装notedown插件，运行Jupyter Notebook并加载插件：

```
pip install d2l-notedown  # 你可能需要卸载原始notedown
jupyter notebook --NotebookApp.contents_manager_class='notedown.NotedownContentsManager'
```

要在运行Jupyter Notebook时默认打开notedown插件，请执行以下操作：首先，生成一个Jupyter Notebook配置文件（如果已经生成了，可以跳过此步骤）。

```
jupyter notebook --generate-config
```

然后，在Jupyter Notebook配置文件的末尾添加以下行（对于Linux/macOS，通常位于`~/.jupyter/jupyter_notebook_config.py`）：

```
c.NotebookApp.contents_manager_class = 'notedown.NotedownContentsManager'
```

在这之后，你只需要运行`jupyter notebook`命令就可以默认打开notedown插件。 

#### 在远程服务器上运行Jupyter Notebook

有时，你可能希望在远程服务器上运行Jupyter Notebook，并通过本地计算机上的浏览器访问它。如果本地计算机上安装了Linux或MacOS（Windows也可以通过PuTTY等第三方软件支持此功能），则可以使用端口转发：

```
ssh myserver -L 8888:localhost:8888
```

以上是远程服务器`myserver`的地址。然后我们可以使用http://localhost:8888 访问运行Jupyter Notebook的远程服务器`myserver`。下一节将详细介绍如何在AWS实例上运行Jupyter Notebook。 

#### 执行时间

我们可以使用`ExecuteTime`插件来计算Jupyter Notebook中每个代码单元的执行时间。使用以下命令安装插件：

```
pip install jupyter_contrib_nbextensions
jupyter contrib nbextension install --user
jupyter nbextension enable execute_time/ExecuteTime
```

### 小结

* 使用Jupyter Notebook工具，我们可以编辑、运行和为本书做贡献。
* 使用端口转发在远程服务器上运行Jupyter Notebook。

### 练习

1. 在本地计算机上使用Jupyter Notebook编辑并运行本书中的代码。
1. 使用Jupyter Notebook通过端口转发来远程编辑和运行本书中的代码。
1. 对于两个方矩阵，测量$\mathbf{A}^\top \mathbf{B}$与$\mathbf{A} \mathbf{B}$在$\mathbb{R}^{1024 \times 1024}$中的运行时间。哪一个更快？

[Discussions](https://discuss.d2l.ai/t/5731)

## 推荐学习资源

- [Python 官方文档](https://docs.python.org/3/)
- [cppreference](https://en.cppreference.com/)
- [Rust 官方教材](https://doc.rust-lang.org/book/)

## 关联技能点

→ `pt-data`、`cpp`、`pt-autograd`、`pt-amp`、`pt-ckpt`、`pytorch`
