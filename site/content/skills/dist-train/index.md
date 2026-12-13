+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "分布式训练"
skill_id = "dist-train"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "分布式训练：数据并行(DDP)、模型并行、流水线并行、FSDP/ZeRO 显存优化、混合精度与通信优化，含公式、对比表、代码与面试追问链。"
math = true
+++

# 分布式训练

> **等级**：进阶 ｜ **子领域**：工程与部署 ｜ **技能 ID**：`dist-train`

## 技能概述

大模型参数/数据大到单机单卡装不下、算不动，必须多机多卡分布式训练。核心三件事：**切数据（数据并行）、切模型（张量/流水线并行）、切状态（ZeRO/FSDP 优化器状态分片）**，再叠加混合精度、通信与显存优化。选对并行策略是"能不能训起来、训多快"的关键。

主线：**为什么需要分布 → 数据并行 DDP → 模型/流水线并行 → ZeRO/FSDP 显存优化 → 混合精度与通信 → 策略选择**。

```mermaid
flowchart TD
    A[大模型训练] --> B[数据并行 DP/DDP<br/>每卡全模型 切数据 梯度同步]
    A --> C[张量并行 TP<br/>层内切分 层内通信]
    A --> D[流水线并行 PP<br/>层间切分 微批]
    A --> E[ZeRO/FSDP<br/>切参数/梯度/优化器状态]
    B & C & D & E --> F[3D并行<br/>DP×TP×PP]
    F --> G[混合精度 AMP<br/>FP16/BF16]
    G --> H[通信优化<br/>梯度桶/NCCL/重叠]
```

## 数据并行与 DDP

**数据并行**：每张卡持有完整模型副本，把 batch 切成微批各算各的梯度，然后 **All-Reduce** 把梯度求和平均，各卡用相同梯度更新（保持模型一致）。PyTorch 的 `DistributedDataParallel`（DDP）用环形 All-Reduce + 梯度桶（bucket）把通信与反向传播重叠，比老的 `DataParallel`（单进程、GIL 瓶颈）高效得多。

关键点：启动多进程（每卡一进程，用 `torchrun`）、`init_process_group(backend="nccl")`、每个进程设 `local_rank` 绑定 GPU、用 `DistributedSampler` 切分数据避免重复。通信量约等于模型梯度大小，每步一次 All-Reduce。

## 模型并行与流水线并行

**张量并行（TP）**：把单层内部的矩阵运算切到多卡（如注意力头、MLP 列切分），每层计算都要卡间通信（All-Reduce），适合单机多卡 NVLink 高带宽场景（Megatron-LM）。

**流水线并行（PP）**：把模型按层切到不同卡，数据像流水线一样流过各 stage，用**微批（micro-batch）**填充减少气泡（bubble）。GPipe、PipeDream 是代表。气泡比例约 $\frac{p-1}{m+p-1}$（$p$ 个 stage、$m$ 个微批），微批越多气泡越小但单卡激活内存越大。

## ZeRO 与 FSDP

 optimizer 状态（Adam 的一阶/二阶动量）往往是显存大头。微软 **ZeRO** 分三阶段逐步切分：
- ZeRO-1：切优化器状态；
- ZeRO-2：再切梯度；
- ZeRO-3：再切模型参数（用时再 gather）。

PyTorch **FSDP**（Fully Sharded Data Parallel）是 ZeRO-3 的官方实现：参数/梯度/优化器状态都按卡分片，前向/反向用到时 All-Gather 临时拼回，用完释放，**用通信换显存**，让单卡能训远大于显存的模型。DeepSpeed 提供 ZeRO + Offload（把状态卸载到 CPU/NVMe）进一步省显存。

显存估算（混合精度 Adam）：每参数约 $2(\text{bf16 参数})+4(\text{fp32 主副本})+4+4(\text{动量/方差})=14$ 字节；7B 模型约 98GB，必须靠 ZeRO 分片。

## 混合精度与通信优化

**混合精度（AMP）**：用 FP16/BF16 做前向反向（快、省显存），保留 FP32 主权重与梯度累加保证精度；配合 **GradScaler**（FP16 防梯度下溢）或直接用 BF16（动态范围大、无需 scaler）。

通信优化：梯度桶化（bucket 累积后一次通信）、通信与计算重叠、`bucket_cap_mb` 调桶大小、NCCL 后端 + NVLink/InfiniBand 高带宽、梯度压缩（fp16通信）。**通信/计算比**决定扩展效率——模型越大、batch 越大，计算占比越高，扩展性越好。

| 策略 | 切什么 | 通信 | 适用 |
| --- | --- | --- | --- |
| DDP | 数据 | 每步梯度 All-Reduce | 模型能装下单卡 |
| 张量并行 | 层内权重 | 每层 All-Reduce | 单机多卡、大层 |
| 流水线并行 | 层 | stage 间激活传递 | 模型超深 |
| ZeRO/FSDP | 参数/梯度/优化器 | All-Gather/Reduce-Scatter | 显存瓶颈、超大参数 |

## 代码：DDP 骨架

```bash
# 单机 4 卡启动
torchrun --nproc_per_node=4 train.py
```

```python
import torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

dist.init_process_group("nccl")
local_rank = int(__import__("os").environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)

model = DDP(MyModel().cuda(local_rank), device_ids=[local_rank])
sampler = DistributedSampler(dataset)
loader = DataLoader(dataset, sampler=sampler, batch_size=32)

scaler = torch.cuda.amp.GradScaler()          # BF16 可省
for ep in range(epochs):
    sampler.set_epoch(ep)                      # 每轮打乱不同
    for x, y in loader:
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            loss = model(x.cuda(), y.cuda())
        scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
```

## 面试追问链

- **Q：DDP 比 DataParallel 好在哪？** → 多进程无 GIL 瓶颈、环形 All-Reduce、通信计算重叠，扩展效率高。
- **Q：为什么每张卡要完整模型（数据并行）？** → 每卡独立算梯度，靠 All-Reduce 同步后大家更新一致，保证等价单机大 batch。
- **Q：ZeRO 三个阶段各切什么？** → 1 切优化器状态、2 再切梯度、3 再切参数。
- **Q：FSDP 为什么省显存？** → 参数/梯度/优化器分片存储，用时 All-Gather 临时拼回、用完释放。
- **Q：流水线气泡是什么？怎么减？** → stage 等待数据的空转；增加微批数、1F1B 调度减小气泡。
- **Q：什么时候用张量并行 vs 流水线并行？** → 单机多卡高带宽用 TP（层内切）；跨机或模型超深用 PP（层间切）。
- **Q：混合精度为什么快又稳？** → 低精度计算快省显存，保留 FP32 主权重/累加 + scaler 保证收敛。
- **Q：多机训练卡在通信怎么排查？** → 看 NCCL 拓扑/带宽、桶大小、是否 NVLink/IB、通信计算是否重叠、batch 是否太小。

## 推荐学习资源

- [PyTorch DDP 文档](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [DeepSpeed ZeRO 文档](https://deepspeed.readthedocs.io/)
- [Megatron-LM 论文](https://arxiv.org/abs/1909.08053)

## 关联技能点

→ `cuda`（GPU 计算）、`llm-system`（系统架构）、`init`（初始化）、`dl-opt`（优化器）、`quant`（量化省显存）、`mlops`（训练平台）
