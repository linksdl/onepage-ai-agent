+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Python"
skill_id = "python"
level = "基础"
status = "mastered"
date = "2026-11-25"
updated = "2026-11-25"
version = 1
description = "Python 技能讲解：从零基础到实战的系统路径——环境搭建、语法基础、数据结构、面向对象、模块与包、文件 I/O、异常处理、标准库，再到生成器/装饰器/typing/asyncio 核心特性与 uv/ruff 工程化工具链；每章附代码示例与自测。"
math = false
source = "sources/content/skills/python.md"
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

之后沿 **L0-编程基础** 序列无缝衔接：`cpp`（底层与性能）→ pytorch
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

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/40-人形机器人运动控制/第4章 人形运控常用RL算法与训练/29-1实践6：基于教师-学生蒸馏的全身运动跟踪.pdf`（sha `45e527d9f610`）· 第5页

3.3 安装uv包管理器
实践6使⽤ uv 管理Python版本与依赖。若尚未安装：
代码块
source $HOME/.local/bin/env   # 或重新打开终端
uv --version
3.4 安装依赖
实践6是独⽴Python包（依赖PyPI上的 mjlab==1.2.0 ），不使⽤实践4中的 uv sync --
extra cu128 （那是在mjlab源码仓库内安装时的写法）。
代码块
cd shenlan_humanoid_hw6
uv sync --dev
命令 含义
uv sync --dev  按 uv.lock 创建 .venv/ 并安装mjlab、PyTorch、
MuJoCo、Warp、Viser、pytest等
--dev  额外安装开发依赖（pytest、ruff）
说明：
•
Linuxx86_64下，lockfile会解析带CUDA12的PyTorchwheel，⽆需⼿动指定 --extra
cu128
•
⾸次安装约需3‒8GB下载，视⽹络情况需10‒30分钟
常⻅安装问题：
现象 处理
uv: command not found  完成§3.3，确认 $HOME/.local/bin 在 PATH 中
下载PyTorch超时 检查⽹络；可多次重试
CUDA/驱动不匹配 升级NVIDIA驱动；或联系助教确认GPU型号
磁盘空间不⾜ 清理旧 .venv ；确保≥15GB可⽤
1
2
3
1
2

### 来源：`PhyAI-shenlan/40-人形机器人运动控制/第3章 人形机器人RL奖励函数设计/21-2实践4：蹲姿行走策略，G1速度+骨盆高度MDP设计.pdf`（sha `bd68e36376e0`）· 第11页

mkdir -p ~/shenlan_hw4
cd ~/shenlan_hw4
3. 解压（将 /path/to/HW4_蹲姿⾏⾛作业.zip 替换为实际路径）：
代码块
unzip /path/to/HW4_蹲姿⾏⾛作业.zip
4. 确认解压后的⽬录结构如下：
代码块
~/shenlan_hw4/                    # 你选择的解压⽬录
└── mjlab/                        # 作业代码（所有命令在此⽬录下执⾏）
    ├── pyproject.toml            # 项⽬依赖定义
    ├── uv.lock                   # 锁定版本（保证可复现安装）
    ├── .python-version           # Python 3.13
    ├── src/mjlab/                # 源码（含 10 个 TODO）
    ├── tests/                    # 测试
    ├── scripts/                  # 辅助脚本
    └── typings/                  # 类型 stub
注意：
•
zip中没有 .venv/ 、 .git/ 、 logs/ 、 __pycache__/ ，这些会在安装或运⾏后在本机
⽣成
•
后续所有 uv run train/play 命令均在 mjlab/ ⽬录下执⾏
3.3安装uv包管理器
mjlab使⽤uv管理Python版本与依赖。若尚未安装：
代码块
安装后重新打开终端，或执⾏：
代码块
source $HOME/.local/bin/env   # 或 source ~/.bashrc
1
2
1
1
2
3
4
5
6
7
8
9
1
1

### 来源：`AI Basics/DeepLearning-master/README.md`（sha `8c4d03a537f1`）· README

# Deep Learning

《**深度学习**》是深度学习领域唯一的综合性图书，全称也叫做**深度学习 AI圣经(Deep Learning)**，由三位全球知名专家IanGoodfellow、YoshuaBengio、AaronCourville编著，全书囊括了数学及相关概念的背景知识，包括线性代数、概率论、信息论、数值优化以及机器学习中的相关内容。同时，它还介绍了工业界中实践者用到的深度学习技术，包括深度前馈网络、正则化、优化算法、卷积网络、序列建模和实践方法等，并且调研了诸如自然语言处理、语音识别、计算机视觉、在线推荐系统、生物信息学以及视频游戏方面的应用。最后，深度学习全书还提供了一些研究方向，涵盖的理论主题包括线性因子模型、自编码器、表示学习、结构化概率模型、蒙特卡罗方法、配分函数、近似推断以及深度生成模型，适用于相关专业的大学生或研究生使用。

---

《深度学习》可以说是深度学习与人工智能的入门宝典，许多算法爱好者、机器学习培训班、互联网企业的面试，很多都参考这本书。但本书晦涩，加上官方没有提供代码实现，因此某些地方较难理解。本项目**基于数学推导和产生原理重新描述了书中的概念**，并用**Python** (numpy 库为主) 复现了书本内容 ( **源码级代码实现。推导过程和代码实现均放在了下载区的 pdf 文件中**，重要部分的实现代码也放入 **code 文件夹**中 )。

然而我水平有限，但我真诚地希望这项工作可以帮助到更多人学习深度学习算法。我需要大家的建议和帮助。如果你在阅读中遇到有误或解释不清的地方，希望可以汇总你的建议，在 Issues 提出。如果你也想加入这项工作书写中或有其他问题，可以联系我的邮箱。如果你在你的工作或博客中用到了本书，还请可以注明引用链接。

写的过程中参考了较多网上优秀的工作，所有参考资源保存在了`reference.txt`文件中。

# 留言

这份工作的起因是我自身的热爱，但为完成这份工作我需要投入大量的时间精力，一般会写到凌晨两三点。推导、代码、作图都是慢慢打磨的，我会保证这份工作的质量。这份工作会一直更新完，已经上传的章节也会继续补充内容。如果你在阅读过程中遇到有想要描述的概念点或者错误点，请发邮件告知我。

真的很感谢你的认可与推广。最后，请等待下一次更新。

我是 朱明超，我的邮箱是：deityrayleigh@gmail.com

# 更新说明

2020/3/：

```python
1. 修改第五章决策树部分，补充 ID3 和 CART 的原理，代码实现以 CART 为主。
2. 第七章添加 L1 和 L2 正则化最优解的推导 (即 L1稀疏解的原理)。
3. 第七章添加集成学习方法的推导与代码实现，包括 Bagging (随机森林)、Boosting (Adaboost、GBDT、XGBoost)。
4. 第八章添加牛顿法与拟牛顿法 (DFP、BFGS、L-BFGS) 的推导。
5. 第十一章节添加贝叶斯线性回归、高斯过程回归 (GPR) 与贝叶斯优化的推导与代码实现。
```
后面每次的更新内容会统一放在 `update.txt` 文件中。

# 章节目录与文件下载

| 中文章节 | 英文章节 | 下载<br />(含推导与代码实现) |
| ------------ | ------------ | ------------ |
| 第一章 前言 | 1 Introduction |  |
| 第十章 序列建模：循环和递归网络 | 10 Sequence

### 来源：`AI Basics/动手学机器学习/机器学习-吴恩达/Coursera-ML-AndrewNg-Notes-master/markdown/week2.md`（sha `e282b2d967f2`）· 4.2 多变量梯度下降

参考视频: 4 - 2 - Gradient Descent for Multiple Variables (5 min).mkv

与单变量线性回归类似，在多变量线性回归中，我们也构建一个代价函数，则这个代价函数是所有建模误差的平方和，即：$J\left( {\theta_{0}},{\theta_{1}}...{\theta_{n}} \right)=\frac{1}{2m}\sum\limits_{i=1}^{m}{{{\left( h_{\theta} \left({x}^{\left( i \right)} \right)-{y}^{\left( i \right)} \right)}^{2}}}$ ，

其中：$h_{\theta}\left( x \right)=\theta^{T}X={\theta_{0}}+{\theta_{1}}{x_{1}}+{\theta_{2}}{x_{2}}+...+{\theta_{n}}{x_{n}}$ ，

我们的目标和单变量线性回归问题中一样，是要找出使得代价函数最小的一系列参数。
多变量线性回归的批量梯度下降算法为：

![](/onepage-ai-agent/techs/8c2f9c1b113b.png)

即：

![](/onepage-ai-agent/techs/0bc9670a90a6.png)

求导数后得到：

![](/onepage-ai-agent/techs/66d4819d697b.png)

当$n>=1$时，
${{\theta }_{0}}:={{\theta }_{0}}-a\frac{1}{m}\sum\limits_{i=1}^{m}{({{h}_{\theta }}({{x}^{(i)}})-{{y}^{(i)}})}x_{0}^{(i)}$

${{\theta }_{1}}:={{\theta }_{1}}-a\frac{1}{m}\sum\limits_{i=1}^{m}{({{h}_{\theta }}({{x}^{(i)}})-{{y}^{(i)}})}x_{1}^{(i)}$

${{\theta }_{2}}:={{\theta }_{2}}-a\frac{1}{m}\sum\limits_{i=1}^{m}{({{h}_{\theta }}({{x}^{(i)}})-{{y}^{(i)}})}x_{2}^{(i)}$

我们开始随机选择一系列的参数值，计算所有的预测结果后，再给所有的参数一个新的值，如此循环直到收敛。

代码示例：

计算代价函数
$J\left( \theta  \right)=\frac{1}{2m}\sum\limits_{i=1}^{m}{{{\left( {h_{\theta}}\left( {x^{(i)}} \right)-{y^{(i)}} \right)}^{2}}}$
其中：${h_{\theta}}\left( x \right)={\theta^{T}}X={\theta_{0}}{x_{0}}+{\theta_{1}}{x_{1}}+{\theta_{2}}{x_{2}}+...+{\theta_{n}}{x_{n}}$

**Python** 代码：

```python
def computeCost(X, y, theta):
    inner = np.power(((X * theta.T) - y), 2)
    return np.sum(

### 来源：`AI Basics/动手学机器学习/机器学习-吴恩达/Coursera-ML-AndrewNg-Notes-master/markdown/week3.md`（sha `97ba153b1455`）· 7.4 正则化的逻辑回归模型

参考视频: 7 - 4 - Regularized Logistic Regression (9 min).mkv

针对逻辑回归问题，我们在之前的课程已经学习过两种优化算法：我们首先学习了使用梯度下降法来优化代价函数$J\left( \theta  \right)$，接下来学习了更高级的优化算法，这些高级优化算法需要你自己设计代价函数$J\left( \theta  \right)$。

![](/onepage-ai-agent/techs/998dc2aefa3e.png)

自己计算导数同样对于逻辑回归，我们也给代价函数增加一个正则化的表达式，得到代价函数：

$J\left( \theta  \right)=\frac{1}{m}\sum\limits_{i=1}^{m}{[-{{y}^{(i)}}\log \left( {h_\theta}\left( {{x}^{(i)}} \right) \right)-\left( 1-{{y}^{(i)}} \right)\log \left( 1-{h_\theta}\left( {{x}^{(i)}} \right) \right)]}+\frac{\lambda }{2m}\sum\limits_{j=1}^{n}{\theta _{j}^{2}}$

**Python**代码：

```python
import numpy as np

def costReg(theta, X, y, learningRate):
    theta = np.matrix(theta)
    X = np.matrix(X)
    y = np.matrix(y)
    first = np.multiply(-y, np.log(sigmoid(X*theta.T)))
    second = np.multiply((1 - y), np.log(1 - sigmoid(X*theta.T)))
    reg = (learningRate / (2 * len(X))* np.sum(np.power(theta[:,1:theta.shape[1]],2))
    return np.sum(first - second) / (len(X)) + reg
```

要最小化该代价函数，通过求导，得出梯度下降算法为：

$Repeat$  $until$  $convergence${

​                                                   ${\theta_0}:={\theta_0}-a\frac{1}{m}\sum\limits_{i=1}^{m}{(({h_\theta}({{x}^{(i)}})-{{y}^{(i)}})x_{0}^{(i)}})$

​                                                  ${\theta_j}:={\theta_j}-a[\frac{1}{m}\sum\limits_{i=1}^{m}{({h_\theta}({{x}^{(i)}})-{{y}^{(i)}})x_{j}^{\left( i \right)}}+\frac{\lambda }{m}{\theta_j}]$

​                                                 $for$ $j=1,2,...n$

​       

