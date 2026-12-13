#!/usr/bin/env python3
"""把《动手学计算机视觉》第3-7章从 cv-feature 拆成独立技能点（按课程章节1:1）。

- 滤波/模板匹配/边缘检测/角点检测/特征检测是课程里平级的独立章节，也是 JD
  单独点名的传统视觉技能，之前合进 cv-feature 粒度过粗，这里按章节独立成点。
- 从 cv-feature.md 精确摘出 hcv:lesson3-7 五个原文块，连同模板正文写入新技能；
  cv-feature 保留自身理论正文与吴恩达 lesson13 块，作为总览技能。
- 同步更新 skills.md（+5 点 403→408）、course_chapters.md 第3-7章落点、
  resources.md 的 hcv 技能列表。幂等：已存在则跳过。
"""
import os
import re
import sys

SKILLS = "sources/content/skills"
META = "sources/skills.md"
COURSE = "sources/course_chapters.md"
RESOURCES = "sources/resources.md"
TODAY = "2026-12-13"
MARK = "hcv"

# (章, 新技能id, 名称, 等级, 子领域, note, desc, 正文模板, 章名)
SPLITS = [
    dict(ch=3, id="image-filter", name="图像滤波", level="基础", sub="计算机视觉",
         note="均值/高斯/中值/双边滤波、噪声模型、卷积核、频域视角",
         desc="图像滤波：线性平滑（均值/高斯）与非线性保边（中值/双边）滤波、卷积核与边界处理，抑制噪声同时保留结构。",
         title="滤波",
         body="""## 技能概述

图像滤波是图像增强与预处理的基础：用一个带权窗口（卷积核）在图像上滑动，把邻域像素加权求和作为中心输出。按核是否线性分为**线性滤波**（均值、高斯）与**非线性滤波**（中值、双边）：前者平滑效果好但会模糊边缘，后者在去噪的同时保住边缘结构。

```mermaid
flowchart LR
  A[含噪图像] --> B{噪声类型}
  B -->|高斯噪声| C[均值/高斯滤波<br/>线性平滑]
  B -->|椒盐噪声| D[中值滤波<br/>非线性保边]
  B -->|需保边缘| E[双边滤波<br/>空间+灰度距离加权]
  C --> F[平滑去噪图]
  D --> F
  E --> F
```

## 关键公式

- **均值滤波**：$g(x,y)=\\frac{1}{k\\times k}\\sum_{i,j} f(x+i,y+j)$，邻域算术平均。
- **高斯滤波**：权重取自二维高斯 $G(x,y)=\\frac{1}{2\\pi\\sigma^2}\\exp\\left(-\\frac{x^2+y^2}{2\\sigma^2}\\right)$，可分离为两个一维核加速。
- **双边滤波**：$g(x,y)=\\frac{\\sum_{(i,j)} f(i,j)w_s w_r}{\\sum_{(i,j)} w_s w_r}$，其中空间权重 $w_s=\\exp(-\\frac{(i-x)^2+(j-y)^2}{2\\sigma_s^2})$，灰度权重 $w_r=\\exp(-\\frac{(f(i,j)-f(x,y))^2}{2\\sigma_r^2})$。

## 方法与噪声对照

| 滤波 | 类型 | 擅长噪声 | 边缘 |
|---|---|---|---|
| 均值 | 线性 | 高斯噪声 | 模糊 |
| 高斯 | 线性 | 高斯噪声 | 可控模糊 |
| 中值 | 非线性 | 椒盐/脉冲噪声 | 保留 |
| 双边 | 非线性 | 通用 | 保留 |

## 关联技能点

→ `cv-feature`、`edge-detection`、`morphology`（形态学见 `cv-feature`）"""),
    dict(ch=4, id="template-matching", name="模板匹配", level="基础", sub="计算机视觉",
         note="归一化互相关、平方差匹配、滑动窗口定位、多尺度与旋转模板",
         desc="模板匹配：用归一化互相关（NCC）或平方差（SSD）在整图上滑动小模板，定位与模板最相似的位置，含多尺度与旋转扩展。",
         title="模板匹配",
         body="""## 技能概述

模板匹配（Template Matching）是在一张大图中寻找与给定小模板最相似区域的任务：把模板在图上逐像素滑动，在每个位置计算一个相似度度量，取响应最大的位置作为匹配结果。它是目标定位、字符识别、工业检测的直接手段，也是相关滤波类跟踪器的雏形。

```mermaid
flowchart LR
  A[原图 + 模板] --> B[模板在图上滑动]
  B --> C[每位置算相似度<br/>NCC / SSD]
  C --> D[生成响应图]
  D --> E[取响应峰值位置]
  E --> F[画框输出匹配结果]
```

## 关键公式

- **平方差匹配**：$R_{SSD}(x,y)=\\sum_{i,j}\\left(T(i,j)-I(x+i,y+j)\\right)^2$，越小越相似。
- **归一化互相关**：$R_{NCC}(x,y)=\\frac{\\sum_{i,j}(T(i,j)-\\bar T)(I(x+i,y+j)-\\bar I_{x,y})}{\\sqrt{\\sum_{i,j}(T-\\bar T)^2\\sum_{i,j}(I_{x,y}-\\bar I_{x,y})^2}}$，取值 $[-1,1]$，对亮度线性变化鲁棒。

## 相似度度量对照

| 度量 | 公式核心 | 特点 |
|---|---|---|
| SSD/SAD | 差平方/绝对值和 | 简单快速，对亮度敏感 |
| NCC | 归一化相关 | 抗亮度变化，最常用 |
| 金字塔/多尺度 | 缩放模板逐层匹配 | 处理尺度变化 |

## 关联技能点

→ `cv-feature`、`edge-detection`、`cv-det`"""),
    dict(ch=5, id="edge-detection", name="边缘检测", level="基础", sub="计算机视觉",
         note="梯度算子、Sobel/Prewitt/Laplacian、Canny 非极大值抑制与双阈值、LoG",
         desc="边缘检测：图像梯度与一阶算子（Sobel/Prewitt）、二阶算子（Laplacian/LoG）、Canny 多级算法（平滑-梯度-非极大值抑制-双阈值）。",
         title="边缘检测",
         body="""## 技能概述

边缘是图像中灰度发生剧烈变化的位置，对应物体边界、纹理变化与深度不连续，是特征提取与图像理解的基本结构。边缘检测通过**梯度**（一阶导数）或**拉普拉斯**（二阶导数）找响应强的像素：一阶算子简单但对噪声敏感，Canny 通过平滑、非极大值抑制与双阈值连接，成为事实标准。

```mermaid
flowchart LR
  A[图像] --> B[高斯平滑去噪]
  B --> C[计算梯度幅值与方向<br/>Sobel]
  C --> D[非极大值抑制<br/>细化边缘]
  D --> E[双阈值<br/>高/低阈值]
  E --> F[滞后连接<br/>输出二值边缘图]
```

## 关键公式

- **梯度**：$\\nabla f=\\begin{bmatrix}\\partial f/\\partial x\\\\ \\partial f/\\partial y\\end{bmatrix}$，幅值 $G=\\sqrt{G_x^2+G_y^2}$，方向 $\\theta=\\arctan(G_y/G_x)$。
- **Sobel 核**：$G_x=\\begin{bmatrix}-1&0&1\\\\-2&0&2\\\\-1&0&1\\end{bmatrix}$，$G_y$ 为其转置。
- **Laplacian**：$\\nabla^2 f=\\frac{\\partial^2 f}{\\partial x^2}+\\frac{\\partial^2 f}{\\partial y^2}$，过零点定位边缘。
- **LoG**：先高斯平滑再拉普拉斯 $\\nabla^2(G_\\sigma * f)$，抗噪的二阶边缘检测。

## 算子对照

| 算子 | 阶数 | 抗噪 | 边缘定位 |
|---|---|---|---|
| Prewitt/Sobel | 一阶 | 中 | 较宽边缘 |
| Laplacian | 二阶 | 差 | 细但双边缘 |
| Canny | 多级 | 好 | 细且连续 |

## 关联技能点

→ `cv-feature`、`image-filter`、`corner-detection`、`hough`（见 `cv-feature`）"""),
    dict(ch=6, id="corner-detection", name="角点检测", level="基础", sub="计算机视觉",
         note="Harris 角点响应、Shi-Tomasi、FAST、结构张量、角点在各方向灰度变化大",
         desc="角点检测：Harris 角点（结构张量与响应函数 R）、Shi-Tomasi 改进、FAST 快速角点，定位各方向灰度变化大的稳定关键点。",
         title="角点检测",
         body="""## 技能概述

角点是两条边缘的交汇处，在任意方向移动窗口都会引起灰度显著变化，因而比边缘更稳定、更易精确定位，是特征匹配、相机标定、三维重建的关键 precursor。Harris 角点用**结构张量**刻画窗口内梯度分布，通过响应函数区分角点/边缘/平坦区；FAST 则用圆周像素比较实现实时检测。

```mermaid
flowchart LR
  A[图像] --> B[计算梯度 Ix, Iy]
  B --> C[结构张量 M<br/>窗口内梯度外积和]
  C --> D[响应函数 R=det-k·trace²]
  D --> E[非极大值抑制]
  E --> F[角点位置]
```

## 关键公式

- **结构张量**：$M=\\sum_{x,y} w(x,y)\\begin{bmatrix}I_x^2 & I_xI_y\\\\ I_xI_y & I_y^2\\end{bmatrix}$，两个特征值 $\\lambda_1,\\lambda_2$ 反映两主方向灰度变化。
- **Harris 响应**：$R=\\det(M)-k\\,(\\mathrm{trace}(M))^2=\\lambda_1\\lambda_2-k(\\lambda_1+\\lambda_2)^2$，$R$ 大为角点，$R<0$ 为边缘，$|R|$ 小为平坦区（$k\\approx0.04$）。
- **Shi-Tomasi**：$R=\\min(\\lambda_1,\\lambda_2)$，两特征值都大才是角点。

## 三点判别

| 区域 | 特征值 | Harris R |
|---|---|---|
| 平坦 | $\\lambda_1,\\lambda_2$ 都小 | 小 |
| 边缘 | 一大一小 | 负 |
| 角点 | 都大 | 大 |

## 关联技能点

→ `cv-feature`、`feature-detect`、`edge-detection`、`camera-calib`"""),
    dict(ch=7, id="feature-detect", name="局部特征检测", level="进阶", sub="计算机视觉",
         note="SIFT 尺度空间与 DoG、SURF、ORB、HOG 描述子、关键点定位与匹配",
         desc="局部特征检测：SIFT 尺度空间（DoG 极值）、关键点定位与方向分配、SIFT/SURF/ORB/HOG 描述子，构建尺度与旋转不变的可匹配局部特征。",
         title="特征检测",
         body="""## 技能概述

局部特征是图像的稳定关键点及其描述子：在尺度空间找DoG极值点，分配主方向获得旋转不变性，再用邻域梯度直方图生成描述子。SIFT 是里程碑（尺度/旋转不变），SURF 用积分图加速，ORB 用 FAST+BRIEF 做到实时且免费，HOG 则面向行人检测等分类任务。它们是图像拼接、SfM、视觉定位与 BoVW 的底座。

```mermaid
flowchart TD
  A[图像] --> B[构建高斯金字塔]
  B --> C[DoG 差分高斯<br/>找尺度空间极值]
  C --> D[精确定位关键点<br/>去低对比度/边缘响应]
  D --> E[分配主方向<br/>梯度直方图]
  E --> F[生成描述子<br/>SIFT/SURF/ORB]
  F --> G[最近邻匹配 + RANSAC]
```

## 关键公式

- **尺度空间**：$L(x,y,\\sigma)=G(x,y,\\sigma)*I(x,y)$。
- **DoG**：$D(x,y,\\sigma)=L(x,y,k\\sigma)-L(x,y,\\sigma)$，近似尺度归一化 LoG，在其上寻找 3×3×3 邻域极值。
- **主方向**：关键点邻域梯度方向直方图峰值 $m(x,y)=\\sqrt{(L(x+1)-L(x-1))^2+(L(y+1)-L(y-1))^2}$，$\\theta=\\arctan\\frac{L(y+1)-L(y-1)}{L(x+1)-L(x-1)}$。

## 描述子对照

| 描述子 | 不变性 | 速度 | 特点 |
|---|---|---|---|
| SIFT | 尺度/旋转 | 慢 | 128维浮点，最稳健 |
| SURF | 尺度/旋转 | 中 | 积分图加速，64维 |
| ORB | 旋转 | 快 | 二进制描述，免费实时 |
| HOG | 尺度(金字塔) | 中 | 梯度方向直方图，分类用 |

## 关联技能点

→ `cv-feature`、`corner-detection`、`image-stitch`、`bovw`、`sfm-recon`"""),
]

SKILL_TMPL = ("+++\ndescription = \"{desc}\"\nversion = 1\n"
              "updated = \"{TODAY}\"\nmath = true\n+++\n\n"
              "# {name}\n\n"
              "> **等级**：{level} ｜ **子领域**：{sub} ｜ **技能 ID**：`{id}`\n\n"
              "{body}\n")


def extract_block(text, ch):
    pat = re.compile(
        rf"\n*<!-- course-full-migration:{MARK}:lesson{ch}:start -->"
        rf".*?"
        rf"<!-- course-full-migration:{MARK}:lesson{ch}:end -->\n*", re.S)
    m = pat.search(text)
    return m.group(0) if m else None


def main():
    preview = "--preview" in sys.argv
    print(f"{'[预览] ' if preview else ''}cv-feature 第3-7章拆分 - {len(SPLITS)}个新技能")
    feat_path = f"{SKILLS}/cv-feature.md"
    feat = open(feat_path, encoding="utf-8").read()

    blocks = {}
    for s in SPLITS:
        b = extract_block(feat, s["ch"])
        if not b:
            print(f"  [警告] 未找到 lesson{s['ch']} 原文块")
        blocks[s["id"]] = b
        print(f"  [{s['ch']:>2}] {s['name']:<8} -> `{s['id']:<18}` "
              f"原文块 {len(b) if b else 0} 字")

    if preview:
        print("\n预览完成，未改动任何文件")
        return

    # 1. 新建技能文档（模板正文 + 原文块）
    created = 0
    for s in SPLITS:
        path = f"{SKILLS}/{s['id']}.md"
        if os.path.exists(path):
            print(f"  [跳过] 已存在 {s['id']}")
            continue
        doc = SKILL_TMPL.format(desc=s["desc"], TODAY=TODAY, name=s["name"],
                                level=s["level"], sub=s["sub"], id=s["id"],
                                body=s["body"])
        if blocks[s["id"]]:
            doc = doc.rstrip() + "\n\n" + blocks[s["id"]].strip() + "\n"
        open(path, "w", encoding="utf-8").write(doc)
        created += 1

    # 2. 从 cv-feature 移除这5个原文块
    new_feat = feat
    removed = 0
    for s in SPLITS:
        b = extract_block(new_feat, s["ch"])
        if b:
            new_feat = new_feat.replace(b, "\n\n")
            removed += 1
    if removed:
        open(feat_path, "w", encoding="utf-8").write(new_feat)

    # 3. skills.md 新增5行（插到「基础」段末），更新计数
    meta = open(META, encoding="utf-8").read()
    lines = meta.splitlines()
    # 基础段：从「## 基础」到下一个「## 」
    idx = None
    for i, ln in enumerate(lines):
        if ln.startswith("## 基础"):
            cur = i + 1
            while cur < len(lines) and not lines[cur].startswith("## "):
                cur += 1
            idx = cur - 1
            break
    added_rows = 0
    if idx is not None:
        for s in reversed(SPLITS):
            if re.search(r"^\| `" + s["id"] + r"` \|", meta, re.M):
                continue
            row = (f"| `{s['id']}` | {s['name']} | {s['note']} | 待攻克 | — | — | "
                   f"{s['sub']} | 动手学计算机视觉 2026-12-13 |")
            lines.insert(idx + 1, row)
            added_rows += 1
        meta = "\n".join(lines) + ("\n" if open(META, encoding="utf-8").read().endswith("\n") else "")
    m = re.search(r"(?m)^## 基础（(\d+)）\s*$", meta)
    if m and added_rows:
        meta = meta[:m.start()] + f"## 基础（{int(m.group(1)) + added_rows}）" + meta[m.end():]
    m = re.search(r"当前共 \*\*(\d+)\*\* 个技能点", meta)
    if m and added_rows:
        meta = meta[:m.start()] + f"当前共 **{int(m.group(1)) + added_rows}** 个技能点" + meta[m.end():]
    open(META, "w", encoding="utf-8").write(meta)

    # 4. course_chapters.md 第3-7章落点改为新技能
    course = open(COURSE, encoding="utf-8").read()
    remap = {s["ch"]: s["id"] for s in SPLITS}
    names = {s["ch"]: s["title"] for s in SPLITS}
    out = []
    for line in course.splitlines():
        mm = re.match(r"^\| 动手学计算机视觉 \| (\d+) \| .*? \| .*? \|$", line)
        if mm and int(mm.group(1)) in remap:
            ch = int(mm.group(1))
            out.append(f"| 动手学计算机视觉 | {ch} | {names[ch]} | `{remap[ch]}` |")
        else:
            out.append(line)
    open(COURSE, "w", encoding="utf-8").write("\n".join(out) + "\n")

    # 5. resources.md 的 hcv 行技能列表补上5个新技能
    res = open(RESOURCES, encoding="utf-8").read()
    line_m = re.search(r"(^\| hcv \|.*?\|)(.*?)(\|$)", res, re.M)
    if line_m:
        skills_part = line_m.group(3).strip()
        extra = ";".join(s["id"] for s in SPLITS)
        if extra not in skills_part:
            new_line = line_m.group(1) + line_m.group(2) + skills_part + ";" + extra + " |"
            res = res[:line_m.start()] + new_line + res[line_m.end():]
            open(RESOURCES, "w", encoding="utf-8").write(res)

    print(f"\n完成：新建技能 {created}，cv-feature 移除块 {removed}，"
          f"台账新增 {added_rows} 行，课程映射更新 {len(SPLITS)} 章")


if __name__ == "__main__":
    main()
