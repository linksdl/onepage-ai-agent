+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "DataLoader"
skill_id = "pt-data"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "PyTorch 数据管道：Dataset/Sampler/collate、DataLoader 多进程加载、pin_memory、预取与流水线优化、避免 CPU 瓶颈，含要点、对比表与面试追问链。"
math = false
+++

# pt-data

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`pt-data`

## 技能概述

数据管道常被忽视，却是训练速度的隐形瓶颈——GPU 再快，数据供不上也得空等。PyTorch 的 DataLoader 负责从 Dataset 取样本、Sampler 决定顺序、collate_fn 组 batch、多进程并行加载。优化数据管道的目标是：让数据供给永远快于 GPU 消费。

```mermaid
flowchart TD
    A[Dataset<br/>__getitem__] --> B[Sampler<br/>顺序/ shuffle /分布式]
    B --> C[多进程 worker 并行取数]
    C --> D[collate_fn 组 batch]
    D --> E[pin_memory 锁页]
    E --> F[预取到 GPU]
    F --> G[模型训练]
```

## 核心组件

- **Dataset**：定义单样本读取，`__len__` 和 `__getitem__`。
- **Sampler**：控制采样顺序（Random/DistributedSampler/加权采样）。
- **collate_fn**：把样本列表拼成 batch（变长数据如 NLP 需自定义 padding）。
- **num_workers**：多进程并行加载，绕过 GIL；**pin_memory**：锁页内存加速 CPU→GPU 拷贝。

## 性能优化

| 手段 | 作用 | 注意 |
|---|---|---|
| num_workers | 并行取数 | 过多反而拖累（进程切换） |
| pin_memory | 加速主机→GPU 传输 | 配合 non_blocking=True |
| prefetch_factor | 预取 batch | 平滑供给 |
| 缓存 | 小数据集常驻内存 | 大数据集需流式 |
| 合并小文件 | 减少 IO 次数 | 如 WebDataset/lmdb |

## 代码：高效 DataLoader 骨架

```python
from torch.utils.data import DataLoader
loader = DataLoader(
    dataset, batch_size=64, shuffle=True,
    num_workers=4, pin_memory=True,
    prefetch_factor=2, persistent_workers=True,
    collate_fn=custom_collate,
)
for batch in loader:
    x = batch['x'].cuda(non_blocking=True)   # 异步传输
    y = batch['y'].cuda(non_blocking=True)
    train_step(x, y)
```

## 面试追问链

- **Q：num_workers 设多少合适？** → 取决于 CPU 核数与 IO 速度；太少供不上 GPU，太多进程切换开销大；一般从 2-8 起调，实测 GPU 利用率。
- **Q：pin_memory 为什么加速？** → 锁页内存不会被换出，GPU 可直接 DMA 拷贝，比可分页内存快；配合 non_blocking 异步传输。
- **Q：什么时候自定义 collate_fn？** → 样本长度不一（变长序列/图像尺寸不同）需 padding，或样本是复杂结构需特殊拼接。
- **Q：如何诊断数据管道瓶颈？** → 看 GPU 利用率（低但不稳定说明数据在等）、测单 batch 取数时间、用 profiler 分析。
- **Q：persistent_workers 的作用？** → 避免每个 epoch 重新创建 worker 进程（有初始化开销），适合多 epoch 训练。

## 推荐学习资源

- [PyTorch DataLoader 文档](https://pytorch.org/docs/stable/data.html)
- [PyTorch 性能调优指南](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [WebDataset 大数据管道](https://github.com/webdataset/webdataset)

## 关联技能点

→ `pytorch`、`pt-autograd`、`pt-ckpt`、`pt-amp`、`python`、`numpy`

