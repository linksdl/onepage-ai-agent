# Python 技能文章用户投喂草稿（2026-11-25）

> 素材记录：用户投喂的 Python 技能文章底稿（面向零基础学习者，
> 十二节：环境搭建/语法基础/数据结构/面向对象/模块与包/文件 I/O/
> 异常处理/常用标准库/代码风格与工具/推荐学习资源/学习路径建议/
> 与 PyTorch 和 C++ 的关联）。
> 提取决策：全文作为 `sources/content/skills/python.md` 正文基础，
> 与 Agent 已写的核心特性深度（生成器/上下文管理器/装饰器/typing/
> asyncio）及 uv 工程化章节合并发布；文中 URL 仅保留
> python.org / automatetheboringstuff.com（用户投喂 + 官方一手），
> 其余资源（书/课/平台）名称保留、URL 外网补链。
> 原文 HTML 实体（&lt; &amp;）已还原为字符。

Python 是当前最流行的通用编程语言之一，以简洁优雅的语法和强大的生态系统著称。本文档面向零基础学习者，系统梳理 Python 从入门到实战的核心知识路径，涵盖语法基础、数据结构、面向对象、文件操作、模块管理和工程化工具等内容。每章附有代码示例和自测题，帮助你在实践中巩固理解。

## 一、环境搭建

### Python 安装

推荐安装 Python 3.10 或更新版本。前往官网 python.org/downloads 下载对应操作系统的安装包。macOS 用户建议使用 Homebrew（brew install python），Linux 用户可通过包管理器安装（如 sudo apt install python3）。

### 包管理与虚拟环境

Python 的包管理工具是 pip，用于安装第三方库。虚拟环境用于隔离项目依赖，避免不同项目之间的版本冲突。常用方案：

- venv（内置）：python -m venv myenv 创建虚拟环境，source myenv/bin/activate 激活
- conda（Anaconda/Miniconda）：集包管理和环境管理于一体，适合数据科学场景
- pipenv / poetry：更现代的项目管理工具，自动管理依赖锁文件

### 编辑器推荐

VS Code（免费，插件丰富，Python 扩展必装）是入门首选。PyCharm Community 功能更完整，适合大型项目。Jupyter Notebook 适合交互式学习和数据分析探索。

## 二、语法基础

### 2.1 变量与数据类型

Python 是动态类型语言，变量无需声明类型，赋值即创建。核心数据类型包括：

| 类型 | 说明 | 示例 |
| --- | --- | --- |
| int | 整数 | x = 42 |
| float | 浮点数 | pi = 3.14 |
| str | 字符串 | name = "Alice" |
| bool | 布尔值 | flag = True |
| NoneType | 空值 | result = None |

```python
# 变量赋值与类型检查
age = 25
name = "Alice"
is_student = True

print(type(age))      # <class 'int'>
print(type(name))     # <class 'str'>

# 类型转换
num_str = "42"
num_int = int(num_str)  # 字符串转整数

# f-string 格式化（Python 3.6+）
print(f"{name} 今年 {age} 岁")
```

关键注意：Python 中一切皆对象，变量是对象的引用而非内存容器。is 比较对象身份（内存地址），== 比较值是否相等。

### 2.2 控制流

Python 使用缩进（通常 4 个空格）表示代码块，这是语法的一部分，不是风格选择。

```python
# if-elif-else 条件判断
score = 85
if score >= 90:
    grade = "A"
elif score >= 80:
    grade = "B"
else:
    grade = "C"

# for 循环（遍历可迭代对象）
for i in range(5):         # 0, 1, 2, 3, 4
    print(i)

fruits = ["apple", "banana", "cherry"]
for fruit in fruits:
    print(fruit)

# while 循环
count = 0
while count < 3:
    print(count)
    count += 1

# 列表推导式（Pythonic 写法）
squares = [x**2 for x in range(10)]
evens = [x for x in range(20) if x % 2 == 0]
```

自测：用列表推导式生成 1-100 中所有能被 3 整除但不能被 5 整除的数。

### 2.3 函数

函数是组织代码的基本单元，用 def 关键字定义。

```python
# 基本函数
def greet(name, greeting="你好"):
    """向指定用户打招呼（这是文档字符串 docstring）"""
    return f"{greeting}, {name}!"

# 调用
print(greet("Alice"))             # 你好, Alice!
print(greet("Bob", greeting="Hi"))  # Hi, Bob!

# *args 和 **kwargs
def flexible_func(*args, **kwargs):
    print(f"位置参数: {args}")     # 元组
    print(f"关键字参数: {kwargs}")  # 字典

flexible_func(1, 2, 3, name="test")

# Lambda 匿名函数
square = lambda x: x ** 2
sorted_list = sorted(items, key=lambda x: x["age"])
```

关键注意：Python 函数是一等公民（first-class citizen），可以作为参数传递、赋值给变量、从函数中返回。这是理解装饰器和高阶函数的基础。

## 三、数据结构

### 3.1 列表（list）

列表是 Python 中最常用的数据结构，有序、可变、允许重复元素。

```python
nums = [3, 1, 4, 1, 5, 9]

# 基本操作
nums.append(2)          # 末尾添加
nums.insert(0, 0)       # 指定位置插入
nums.remove(1)          # 删除第一个匹配值
popped = nums.pop()     # 弹出末尾元素

# 切片（slice）
print(nums[1:4])        # 索引 1 到 3
print(nums[::2])        # 每隔一个取
print(nums[::-1])       # 反转

# 排序
nums.sort()             # 原地排序
sorted_nums = sorted(nums, reverse=True)  # 返回新列表
```

### 3.2 字典（dict）

字典是键值对的无序集合（Python 3.7+ 保证插入顺序），查找效率极高（O(1) 哈希查找）。

```python
student = {
    "name": "Alice",
    "age": 20,
    "courses": ["数学", "物理"]
}

# 访问与修改
print(student["name"])           # Alice
print(student.get("email", "未设置"))  # 未设置（安全访问）
student["age"] = 21              # 修改
student["email"] = "a@b.com"     # 新增

# 遍历
for key, value in student.items():
    print(f"{key}: {value}")

# 字典推导式
squared = {x: x**2 for x in range(5)}
# {0: 0, 1: 1, 2: 4, 3: 9, 4: 16}
```

### 3.3 元组（tuple）与集合（set）

元组是不可变的有序序列，常用于函数返回多个值、字典的键、以及表示不应被修改的数据。

```python
# 元组
point = (3, 4)
x, y = point  # 解包
# point[0] = 5  # TypeError: 元组不可修改

# 集合：无序、不重复
colors = {"red", "green", "blue"}
colors.add("yellow")
colors.discard("red")

# 集合运算
a = {1, 2, 3, 4}
b = {3, 4, 5, 6}
print(a & b)   # 交集 {3, 4}
print(a | b)   # 并集 {1, 2, 3, 4, 5, 6}
print(a - b)   # 差集 {1, 2}
```

自测：给定一个列表 [1,2,2,3,3,3,4]，用至少两种不同方法去除重复元素。

## 四、面向对象编程

### 4.1 类与对象

类是创建对象的蓝图。__init__ 是构造方法，self 代表实例本身。

```python
class Animal:
    """动物基类"""
    species_count = 0  # 类变量（所有实例共享）

    def __init__(self, name, age):
        self.name = name    # 实例变量
        self.age = age
        Animal.species_count += 1

    def speak(self):
        return f"{self.name} makes a sound"

    def __str__(self):
        """定义 print() 时的输出"""
        return f"Animal({self.name}, {self.age})"

    def __repr__(self):
        """定义调试时的输出"""
        return f"Animal(name='{self.name}', age={self.age})"

# 使用
dog = Animal("Rex", 3)
print(dog.speak())  # Rex makes a sound
```

### 4.2 继承与多态

```python
class Dog(Animal):
    def __init__(self, name, age, breed):
        super().__init__(name, age)  # 调用父类构造
        self.breed = breed

    def speak(self):  # 方法重写（多态）
        return f"{self.name} says: Woof!"

class Cat(Animal):
    def speak(self):
        return f"{self.name} says: Meow!"

# 多态：同一接口，不同行为
animals = [Dog("Rex", 3, "Lab"), Cat("Whiskers", 2)]
for animal in animals:
    print(animal.speak())  # 各自调用自己的 speak
```

### 4.3 魔术方法（Dunder Methods）

Python 通过双下划线方法（如 __len__、__getitem__、__eq__）让自定义类像内置类型一样工作。常用魔术方法包括：__str__（字符串表示）、__repr__（调试表示）、__len__（长度）、__eq__（相等比较）、__iter__（迭代支持）、__enter__/__exit__（上下文管理器）。

自测：定义一个 Vector 类，支持加法（__add__）、标量乘法（__mul__）和长度计算（__len__）。

## 五、模块与包管理

### 5.1 模块与导入

模块是一个 .py 文件，包是包含 __init__.py 的目录。Python 的模块系统让代码可以被组织和复用。

```python
# 导入整个模块
import math
print(math.sqrt(16))

# 导入特定函数
from os.path import join, exists

# 别名导入
import numpy as np
from collections import defaultdict as dd

# 避免：from module import *（污染命名空间）
```

### 5.2 第三方包管理

pip 是 Python 的包管理器。常用命令：

- pip install requests — 安装指定包
- pip install requests==2.28.0 — 安装指定版本
- pip install -r requirements.txt — 从需求文件批量安装
- pip freeze > requirements.txt — 导出当前环境所有包及版本
- pip list — 查看已安装的包

最佳实践：每个项目使用独立的虚拟环境，通过 requirements.txt 或 pyproject.toml 锁定依赖版本，确保可复现性。

## 六、文件 I/O 与序列化

### 6.1 文件读写

```python
# 使用 with 语句（自动关闭文件）
with open("data.txt", "r", encoding="utf-8") as f:
    content = f.read()          # 读取全部
    # lines = f.readlines()     # 读取所有行为列表
    # line = f.readline()       # 读取一行

# 写入文件
with open("output.txt", "w", encoding="utf-8") as f:
    f.write("第一行\n")
    f.writelines(["第二行\n", "第三行\n"])

# 追加模式
with open("log.txt", "a", encoding="utf-8") as f:
    f.write("新增日志条目\n")
```

关键注意：始终使用 with 语句操作文件，它确保文件在使用后自动关闭，即使发生异常也不例外。始终指定 encoding="utf-8" 避免跨平台编码问题。

### 6.2 JSON 与序列化

```python
import json

data = {"name": "Alice", "scores": [95, 87, 92]}

# Python 对象 → JSON 字符串
json_str = json.dumps(data, ensure_ascii=False, indent=2)

# JSON 字符串 → Python 对象
parsed = json.loads(json_str)

# 写入 / 读取 JSON 文件
with open("data.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

with open("data.json", "r", encoding="utf-8") as f:
    loaded = json.load(f)
```

其他常用序列化方案：pickle（Python 专用二进制序列化，可处理任意 Python 对象）、yaml（人类可读的配置文件格式，需安装 pyyaml）。

## 七、异常处理

```python
# 基本 try-except
try:
    result = 10 / 0
except ZeroDivisionError as e:
    print(f"除零错误: {e}")
except (TypeError, ValueError) as e:
    print(f"类型或值错误: {e}")
except Exception as e:
    print(f"未知错误: {e}")
else:
    # 没有异常时执行
    print("计算成功")
finally:
    # 无论如何都执行（常用于资源清理）
    print("清理资源")

# 自定义异常
class InsufficientFundsError(Exception):
    def __init__(self, balance, amount):
        self.balance = balance
        self.amount = amount
        super().__init__(
            f"余额不足：余额 {balance}，请求 {amount}"
        )

def withdraw(balance, amount):
    if amount > balance:
        raise InsufficientFundsError(balance, amount)
    return balance - amount
```

最佳实践：不要写空的 except（裸 except: 会捕获所有异常包括 KeyboardInterrupt）；优先捕获具体异常类型；用 raise ... from e 保留异常链。

## 八、常用标准库

Python 自带"电池已装好"（batteries included）的理念，标准库覆盖了大量常见需求：

| 模块 | 用途 | 常用功能 |
| --- | --- | --- |
| os / pathlib | 操作系统交互 | 文件路径操作、环境变量、目录遍历 |
| sys | 系统相关 | 命令行参数、Python 版本、模块搜索路径 |
| collections | 增强容器类型 | defaultdict、Counter、namedtuple、deque |
| itertools | 迭代器工具 | 组合、排列、链式迭代、无限迭代器 |
| functools | 函数工具 | lru_cache、partial、reduce |
| datetime | 日期时间 | 日期运算、格式化、时区处理 |
| re | 正则表达式 | 模式匹配、搜索、替换 |
| logging | 日志 | 分级日志（DEBUG/INFO/WARNING/ERROR） |
| argparse | 命令行参数 | 解析命令行选项和参数 |
| json / csv | 数据格式 | JSON/CSV 读写与解析 |

```python
from pathlib import Path
from collections import Counter
import datetime

# pathlib：现代路径操作
p = Path("data") / "2024" / "report.csv"
if p.exists():
    content = p.read_text(encoding="utf-8")

# Counter：频率统计
words = ["apple", "banana", "apple", "cherry", "banana", "apple"]
freq = Counter(words)
print(freq.most_common(2))  # [('apple', 3), ('banana', 2)]

# datetime：日期运算
today = datetime.date.today()
deadline = today + datetime.timedelta(days=7)
print(f"截止日期: {deadline.isoformat()}")
```

## 九、代码风格与工具

PEP 8 是 Python 官方代码风格指南，核心规则包括：4 空格缩进、行宽不超过 79 字符、函数和类之间空两行、变量和函数名用 snake_case、类名用 CamelCase。

必备工具链：

- Black：自动代码格式化（"不妥协的格式化器"），pip install black && black .
- Ruff：超快的 linter（替代 flake8 + isort + pyupgrade），用 Rust 编写
- pytest：主流测试框架，比内置 unittest 更简洁
- mypy：静态类型检查（Python 的可选类型标注）

```python
# 类型标注（Type Hints）
def calculate_bmi(weight: float, height: float) -> float:
    """计算 BMI 指数"""
    return weight / (height ** 2)

# pytest 测试示例（保存为 test_bmi.py）
def test_calculate_bmi():
    assert calculate_bmi(70, 1.75) == 22.857142857142858
    assert calculate_bmi(60, 1.60) == 23.4375
```

## 十、推荐学习资源

### 10.1 书籍

- 《Python Crash Course》（Eric Matthes）— 最受欢迎的 Python 入门书，项目驱动，涵盖基础语法到 Web/数据/游戏开发
- 《Automate the Boring Stuff with Python》（Al Sweigart）— 实用导向，用 Python 自动化日常任务，免费在线阅读：automatetheboringstuff.com
- 《流畅的Python》（Luciano Ramalho）— 进阶必读，深入理解 Python 数据模型、并发、元编程等
- 《Python Cookbook》（David Beazley）— 实用食谱式，覆盖 15 个主题数百个技巧

### 10.2 在线课程

- CS50's Introduction to Programming with Python — 哈佛大学免费课程，David Malan 主讲，质量极高
- Python 官方教程（中文版） — 官方出品，系统全面
- Real Python — 高质量教程站，从入门到进阶
- B站搜索"Python 入门"：推荐"黑马程序员"和"小甲鱼"系列

### 10.3 实践平台

- LeetCode 力扣 — 算法练习，Python 是刷题最方便的语言之一
- Exercism Python Track — 带导师代码审查的练习平台
- Codewars — 游戏化的编程挑战
- Project Euler — 数学 + 编程，适合喜欢数学的读者

## 十一、学习路径建议

以下是一个 8 周的学习路线，假设每周投入 10-15 小时：

| 周次 | 主题 | 实践项目 |
| --- | --- | --- |
| 第 1-2 周 | 语法基础 + 控制流 + 函数 | 猜数字游戏、简易计算器 |
| 第 3 周 | 数据结构（列表/字典/集合/元组） | 通讯录管理系统、词频统计器 |
| 第 4 周 | 面向对象编程 | 简单的学生成绩管理系统 |
| 第 5 周 | 文件 I/O + 异常处理 | CSV 数据分析脚本、日志解析器 |
| 第 6 周 | 模块与包 + 标准库 | 命令行工具（如 TODO 管理器） |
| 第 7 周 | 第三方库（requests + JSON API） | 天气查询工具、GitHub API 客户端 |
| 第 8 周 | 代码风格 + 测试 + 综合项目 | 完整小项目（如爬虫/数据分析/自动化脚本） |

## 十二、与 PyTorch 和 C++ 的关联

Python 是 PyTorch 的主要接口语言。掌握 Python 基础后，学习 PyTorch 时你会频繁用到：NumPy 数组操作（与 PyTorch Tensor 高度相似）、面向对象编程（nn.Module 就是一个类）、装饰器（@torch.no_grad()）和生成器（DataLoader 的迭代机制）。

Python 与 C++ 的互操作主要通过 pybind11 和 Cython 实现。PyTorch 底层大量使用 C++ 编写，理解 C++ 基础有助于阅读 PyTorch 源码和编写高性能自定义算子。如果你计划深入模型部署或自定义 CUDA 算子，C++ 是必备技能。

下一步：学完本文档后，可以进入 PyTorch 深度学习框架基础，将 Python 编程能力应用到深度学习实践中。
