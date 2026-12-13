+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MLOps"
skill_id = "mlops"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 2
description = "MLOps：实验追踪（MLflow/W&B）、特征与数据版本、模型注册与部署管线、CI/CD 与监控再训练，含对比表与面试追问链。"
math = false
+++

# MLOps

> **等级**：进阶 ｜ **子领域**：工程与部署 ｜ **技能 ID**：`mlops`

## 技能概述

MLOps 把软件工程的 DevOps 实践搬到机器学习全生命周期——**实验可追踪、数据/模型可复现、训练-注册-部署自动化、上线后持续监控与再训练**。它解决"模型在 notebook 里跑得好，但上线难、复现难、迭代慢"的工程病。核心工具：MLflow（实验/注册）、Weights & Biases（可视化协作）、Kubeflow/Airflow（流水线）、Docker/K8s（部署）。

主线：**实验追踪 → 数据与特征版本 → 模型注册 → CI/CD 流水线 → 部署与监控再训练**。

```mermaid
flowchart TD
    A[数据/特征版本<br/>DVC/Feast] --> B[训练实验]
    B --> C[实验追踪<br/>MLflow/W&B<br/>参数/指标/产物]
    C --> D[模型注册中心<br/>版本/staging/prod]
    D --> E[CI/CD 流水线<br/>测试/构建/验证]
    E --> F[部署<br/>Docker/K8s/端点]
    F --> G[监控<br/>漂移/性能/见 observability]
    G -->|触发| A
```

## 实验追踪

训练要记录每次实验的**超参数、指标、代码版本、数据版本、产物（模型/图）**，才能对比与复现。**MLflow** 用 `mlflow.log_param/metric/artifact` 记录，Tracking Server 集中管理；**W&B** 提供更强的可视化与团队协作（曲线、扫描、报告）。没有追踪就会出现"哪个模型最好、怎么训的"说不清。

## 数据与特征版本

代码有 Git，数据也要版本化：**DVC** 用 Git 指针 + 远程存储管理大文件数据集；**Feast** 做特征存储（离线/在线一致性）。数据版本 + 代码版本 + 参数 = 可复现实验三要素。数据验证（Great Expectations）检查分布/缺失，防止脏数据进训练。

## 模型注册与流水线

**模型注册中心**（MLflow Model Registry / W&B Registry）管理模型版本与阶段（dev→staging→prod），记录来源实验、指标、签名（输入输出 schema）。**流水线**（Airflow/Kubeflow/Prefect）把"数据摄取→验证→训练→评估→注册→部署"编排成可调度、可重试的 DAG，支持定时重训与触发式重训。

## CI/CD 与部署

- **CI**：代码提交后跑单测、数据/模型校验、训练冒烟测试；
- **CD**：验证通过后自动构建镜像（Docker）、推到 K8s/Serving（Triton/TGI/见 `llm-system`）、灰度发布、回滚；
- **部署模式**：批处理（离线预测）、在线服务（低延迟 API）、边缘（见 `jetson`）。

## 监控与再训练

上线后监控：**数据/概念漂移**（见 `distribution-shift`）、模型性能衰减、延迟/错误率/成本（见 `observability`/`anomaly-det`）。设阈值告警，触发再训练流水线。形成"数据→训练→部署→监控→再训练"闭环。

| 工具 | 职责 |
| --- | --- |
| MLflow | 实验追踪 + 模型注册 |
| W&B | 实验可视化协作 |
| DVC | 数据版本 |
| Feast | 特征存储 |
| Airflow/Kubeflow | 流水线编排 |
| Docker/K8s | 部署与弹性 |

## 代码：MLflow 记录实验

```python
import mlflow

with mlflow.start_run(run_name="gbdt-v2"):
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("learning_rate", 0.05)
    model = train(...)                  # 训练
    acc = evaluate(model)               # 评估
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(model, "model")   # 存模型产物

# 注册到模型中心
# mv = mlflow.register_model("runs:/<run_id>/model", "my-classifier")
```

## 面试追问链

- **Q：MLOps 解决什么问题？** → 模型复现难、上线慢、迭代无追踪、上线后无监控，工程化整个 ML 生命周期。
- **Q：实验追踪要记录什么？** → 参数、指标、代码/数据版本、产物，保证可对比可复现。
- **Q：MLflow 和 W&B 区别？** → MLflow 开源自托管、实验+注册齐全；W&B 可视化协作与扫描强（部分闭源）。
- **Q：为什么要数据/特征版本？** → 数据是模型输入，版本不明则实验不可复现；特征存储保证离线训练与在线推理一致。
- **Q：模型注册中心的作用？** → 管理版本与阶段流转、记录来源与 schema、支持灰度与回滚。
- **Q：CI/CD 在 ML 里特殊在哪？** → 除代码还要验证数据/模型，训练耗时，需冒烟测试与产物管理。
- **Q：上线后为什么要监控漂移？** → 数据分布变化会让模型性能衰减，需检测并触发再训练（见 `distribution-shift`）。
- **Q：MLOps 和 MLOps for LLM（LLMOps）区别？** → 传统关注结构化模型与特征；LLMOps 更关注 prompt 版本、token 成本、轨迹追踪（见 `observability`/`hf-stack`）。

## 推荐学习资源

- [MLflow 文档](https://mlflow.org/docs/latest/index.html)
- [Weights & Biases 文档](https://docs.wandb.ai/)
- [MLOps Principles](https://mlops-guide.ai/)
- [DVC 文档](https://dvc.org/doc)

## 关联技能点

→ `dist-train`、`observability`、`llm-system`、`distribution-shift`、`hf-stack`

