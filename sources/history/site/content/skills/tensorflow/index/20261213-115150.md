+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "TensorFlow"
skill_id = "tensorflow"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "TensorFlow（遗留栈）：Keras 建模、tf.data 管线、SavedModel、TFLite 端侧与 TF Serving 工业部署，含代码与面试追问链。"
math = false
+++

# TensorFlow

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`tensorflow`

## 技能概述

TensorFlow 是 Google 的深度学习框架，曾是企业工业部署的主力（尤其移动端 TFLite 与 TF Serving）。虽然研究与新项目多转向 PyTorch，但大量遗留系统仍在用，理解其建模与部署范式仍有价值。核心：**Keras 高层建模 → tf.data 数据管线 → SavedModel 格式 → TFLite（端）/ TF Serving（云）部署**。XLA 编译与 JAX 同源（见 `jax`）。

主线：**张量与 Keras → tf.data → 训练 → SavedModel → TFLite/TF Serving 部署**。

```mermaid
flowchart TD
    A[tf.data 数据管线<br/>map/batch/prefetch] --> B[Keras 模型<br/>Sequential/Functional/Subclass]
    B --> C[compile + fit<br/>训练]
    C --> D[SavedModel<br/>跨平台格式]
    D --> E[TFLite<br/>端侧 量化]
    D --> F[TF Serving<br/>云端高并发]
    D --> G[TF.js 浏览器]
```

## Keras 建模

Keras 是 TF 的高层 API，三种建模方式：
- **Sequential**：层顺序堆叠，最简单；
- **Functional**：`Model(inputs, outputs)`，支持多输入/多输出、共享层、DAG；
- **Subclass**：继承 `tf.keras.Model` 重写 `call`，最灵活（研究用）。

`model.compile(optimizer, loss, metrics)` 配训练，`model.fit()` 训练，`tf.keras.layers` 提供 Dense/Conv2D/LSTM/MultiHeadAttention 等。

## tf.data 管线

高效数据管线是 TF 的强项：`Dataset.from_tensor_slices` / `TFRecordDataset` → `map`（并行 `num_parallel_calls`）→ `shuffle` → `batch` → `prefetch(tf.data.AUTOTUNE)`（流水线重叠，避免 GPU 等数据）。TFRecord 是高效的二进制存储格式。

## 训练与 SavedModel

`fit` 支持回调（ModelCheckpoint、EarlyStopping、TensorBoard、ReduceLROnPlateau）。`tf.function` 把 Python 计算图化（AutoGraph）以加速与部署。模型导出为 **SavedModel**（含计算图 + 权重 + 签名），是跨平台部署的标准格式。

## 部署：TFLite 与 TF Serving

- **TFLite**：面向移动/嵌入端的轻量运行时，支持量化（FP16/INT8，见 `quant`）大幅缩小体积、加速推理，适合 Android/iOS/微控制器（见 `jetson`）；
- **TF Serving**：云端高并发模型服务，支持模型版本管理、批处理、热更新，gRPC/REST 接口；
- **TF.js**：浏览器端推理。

| 特性 | TensorFlow | PyTorch（对比） |
| --- | --- | --- |
| 计算图 | 静态图（2.x eager + tf.function） | 动态图为主 |
| 部署 | TFLite/TF Serving 成熟 | TorchServe/导出 ONNX |
| 移动端 | TFLite 强 | 相对弱 |
| 研究生态 | 较弱 | 主流 |

## 代码：Keras 训练 + 导出

```python
import tensorflow as tf
from tensorflow import keras

# tf.data 管线
(xtr, ytr), _ = keras.datasets.mnist.load_data()
ds = tf.data.Dataset.from_tensor_slices((xtr, ytr)) \
       .map(lambda x,y: (tf.cast(x,tf.float32)/255., y),
            num_parallel_calls=tf.data.AUTOTUNE) \
       .shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)

# Functional 模型
inp = keras.Input(shape=(28,28))
h = keras.layers.Flatten()(inp)
out = keras.layers.Dense(10, activation="softmax")(h)
model = keras.Model(inp, out)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(ds, epochs=3)

model.export("saved_model")              # 导出 SavedModel

# TFLite 量化导出（端侧）
converter = tf.lite.TFLiteConverter.from_saved_model("saved_model")
converter.optimizations = [tf.lite.Optimize.DEFAULT]
open("model.tflite","wb").write(converter.convert())
```

## 面试追问链

- **Q：TensorFlow 和 PyTorch 主要区别？** → TF 静态图+部署生态强（TFLite/Serving），PyTorch 动态图+研究灵活主流。
- **Q：tf.data 的 prefetch 作用？** → 数据准备与模型训练流水线重叠，避免 GPU 空等数据。
- **Q：SavedModel 是什么？** → TF 跨平台模型格式，含计算图、权重与签名，用于 Serving/TFLite。
- **Q：TFLite 为什么适合端侧？** → 轻量运行时 + 量化缩小体积加速推理，适配移动/嵌入式。
- **Q：`tf.function` 的作用？** → 把 eager 代码转成静态计算图，加速并支持部署优化。
- **Q：Keras 三种建模方式怎么选？** → Sequential 简单堆叠、Functional 多输入共享、Subclass 最灵活。
- **Q：TF 为什么在新研究里变少？** → PyTorch 动态图调试直观、研究生态活跃；TF 更多留在工业遗留栈。
- **Q：XLA 在 TF 里做什么？** → 算子融合编译加速（与 JAX 共用底层），减少 kernel 开销。

## 推荐学习资源

- [TensorFlow 官方教程](https://www.tensorflow.org/tutorials)
- [Keras 文档](https://keras.io/)
- [TFLite 量化文档](https://www.tensorflow.org/lite/performance/post_training_quantization)

## 关联技能点

→ `jax`（XLA 同源）、`pytorch`（对比）、`quant`（量化部署）、`cuda`（GPU）、`jetson`/`simd`（端侧优化）、`mlops`（模型部署管线）
