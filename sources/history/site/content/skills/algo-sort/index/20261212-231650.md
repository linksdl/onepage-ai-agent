+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "排序算法"
skill_id = "algo-sort"
level = "入门"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "快排/归并/堆排序对比、非比较排序（计数/基数/桶）、外部排序"
math = false
source = "sources/content/skills/algo-sort.md"
+++

# 排序算法

> **等级**：入门 ｜ **子领域**：算法与数据结构 ｜ **技能 ID**：`algo-sort`

## 技能概述

快排/归并/堆排序对比、非比较排序（计数/基数/桶）、外部排序

## 知识点拆解

- **快排/归并/堆排序对比**
- **非比较排序（计数/基数/桶）**
- **外部排序**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「快排/归并/堆排序对比」的原理与适用场景？
- 能否说清「非比较排序（计数/基数/桶）」的原理与适用场景？
- 能否说清「外部排序」的原理与适用场景？

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学计算机视觉/Hands-on-CV/第4章 模版匹配/.ipynb_checkpoints/4-match-notebook-checkpoint.ipynb`（sha `7286e73b3f64`）· 4-match-notebook-checkpoint

```python
import numpy as np

# 利用快速排序算法找到数列中第k大的值
def findKth(s, k):
    return findKth_c(s, 0, len(s) - 1, k)

def findKth_c(s, low, high, k):
    m = partition(s, low, high)
    if m == len(s) - k:
        return s[m]
    elif m < len(s) - k:
        return findKth_c(s, m + 1, high, k)
    else:
        return findKth_c(s, low, m - 1, k)

def partition(s, low, high):
    pivot, j = s[low], low
    for i in range(low + 1, high + 1):
        if s[i] <= pivot:
            j += 1
            s[i], s[j] = s[j], s[i]
    s[j], s[low] = s[low], s[j]
    return j

# 构建多目标模板匹配类
class temp_match_multi():
    def __init__(self, img, temp, k=50):
        self.img = img
        self.temp = temp
        # 定义需要匹配的个数
        self.k = k

    def match(self):
        # 输入模板图像和目标图像
        temp = cv2.cvtColor(self.temp, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)

        w, h = temp.shape[::-1]
        method = eval('cv2.TM_CCORR_NORMED')
        res = cv2.matchTemplate(img, temp, method)
        temp = list(np.array(res).flatten())

        # 寻找res中第k大的值
        threshold = findKth(temp, self.k+1)
        print('设定的阈值为：', threshold)
        loc = np.where(res >= threshold)

        # 将找到的子图框选出
        for pt in zip(*loc[::-1]):
            cv2.rectangle(self.img, pt, (pt[0] + w, pt[1] + h), (255,255,255), 1)
            plt.imshow(self.img[:, :, ::-1]), plt.xticks([]), plt.yticks([])
        plt.show()
```

