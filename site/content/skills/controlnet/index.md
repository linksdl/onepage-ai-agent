+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "可控图像生成（ControlNet 类）"
skill_id = "controlnet"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:51"
version = 1
description = "可控图像生成：ControlNet 给预训练扩散模型加空间条件控制的原理、零卷积与使用方式。"
math = true
+++

# 可控图像生成（ControlNet 类）

> **等级**：进阶 ｜ **子领域**：多模态 ｜ **技能 ID**：`controlnet`

## 概念

文生图模型只靠文字提示控制画面，难以精确指定构图、姿态或边缘。ControlNet 在冻结的预训练扩散模型旁复制一份编码器，接收额外的空间条件图（边缘、深度、姿态、分割图等），把条件特征加回原网络，实现可控生成。原模型权重不变，所以既保留原有生成能力，又能在小数据集上训练。

```mermaid
flowchart LR
    C[条件图<br/>边缘、深度、姿态] --> Z1[零卷积]
    Z1 --> E[可训练的编码器副本]
    E --> Z2[零卷积]
    N[加噪潜变量] --> F[冻结的 UNet 编码器]
    Z2 -. 特征相加 .-> F
    F --> D[冻结的 UNet 解码器<br/>输出噪声预测]
    T[文本提示] --> D
```

## 零卷积与输出

设原网络的一个模块为 $F(\cdot;\Theta)$，条件为 $c$，ControlNet 的输出为：

$$
y_c=F\left(x;\Theta\right)+Z\left(F\left(x+Z\left(c;\Theta_{z1}\right);\Theta_c\right);\Theta_{z2}\right)
$$

其中 $Z(\cdot;\cdot)$ 是**零卷积**，即 $1\times1$ 卷积，权重和偏置都初始化为 0。训练开始时条件分支的输出全为 0，整个网络等价于原模型，不会破坏预训练权重。

## 条件类型

| 条件图 | 典型提取方式 | 控制的内容 |
|---|---|---|
| 边缘图 | Canny 算子 | 轮廓与构图 |
| 深度图 | 单目深度估计模型 | 空间层次与远近 |
| 人体姿态 | 关键点模型 | 人物动作 |
| 分割图 | 语义分割模型 | 各区域的位置与类别 |
| 线稿 | 手绘 | 局部形状 |

## 代码：用 Canny 边缘做控制

```python
import torch, cv2
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
from controlnet_aux import CannyDetector

image = cv2.imread("input.jpg")
canny = CannyDetector()(cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                        low_threshold=100, high_threshold=200)
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", controlnet=controlnet, torch_dtype=torch.float16
).to("cuda")

out = pipe("a fantasy landscape, high quality", image=canny,
           num_inference_steps=30, controlnet_conditioning_scale=1.0).images[0]
```

`controlnet_conditioning_scale` 控制条件强度，取值越大越严格地贴合条件图。

## 参考来源

- [Adding Conditional Control to Text-to-Image Diffusion Models（arXiv 2302.05543）](https://arxiv.org/abs/2302.05543)
