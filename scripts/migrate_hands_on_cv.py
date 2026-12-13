#!/usr/bin/env python3
"""将《动手学计算机视觉》18 章 notebook 按主题层 1:1 迁移到技能点。

- 正文源：/Users/shengdaolin/Techs/AI Basics/动手学计算机视觉/Hands-on-CV 第2-19章 notebook。
  每章 markdown 讲解 + 代码单元完整保留；仅做站点结构适配（去顶层 H1、标题降级、
  移除图片引用、代码单元转 python 代码块），不收录执行输出。
- 粒度：JD 会单独点名的主题独立成点（图像拼接/人体姿态估计/相机标定/光流/几何三维重建），
  其余按主题归位到现有技能；修正原嵌射里 5 处明显错配。
- 正文块插入目标技能「## 推荐学习资源」前，用 hcv:lessonN 标记包裹，幂等。
"""
import glob
import json
import os
import re
import sys

SRC = "/Users/shengdaolin/Techs/AI Basics/动手学计算机视觉/Hands-on-CV"
SKILLS = "sources/content/skills"
META = "sources/skills.md"
COURSE = "sources/course_chapters.md"
RESOURCES = "sources/resources.md"
MARK = "hcv"
TODAY = "2026-12-13"

# (源文件名, 官方章号, 章名, 正文主技能, 课程映射技能标签, 是否新建)
CHAPTERS = [
    ("2-convolution-notebook.ipynb",       2,  "卷积",         "dl-cnn",       ["dl-cnn"],                 False),
    ("3-filter-notebook.ipynb",            3,  "滤波",         "cv-feature",   ["cv-feature"],             False),
    ("4-match-notebook.ipynb",             4,  "模版匹配",     "cv-feature",   ["cv-feature"],             False),
    ("5. edge-notebook.ipynb",             5,  "边缘检测",     "cv-feature",   ["cv-feature"],             False),
    ("6-corner-notebook.ipynb",            6,  "角点检测",     "cv-feature",   ["cv-feature"],             False),
    ("7-feature-notebook.ipynb",           7,  "特征检测",     "cv-feature",   ["cv-feature"],             False),
    ("8-stitch-notebook.ipynb",            8,  "图像拼接",     "image-stitch", ["image-stitch", "cv-feature"], True),
    ("9-segmentation-notebook.ipynb",      9,  "图像分割",     "cv-seg",       ["cv-seg"],                 False),
    ("10-classification.ipynb",            10, "图像分类",     "bovw",         ["bovw", "vit"],             False),
    ("11-semantic-segmentation.ipynb",     11, "语义分割",     "semantic-seg", ["semantic-seg"],                 False),
    ("12-object-detection.ipynb",          12, "目标检测",     "cv-det",       ["cv-det"],                 False),
    ("13-instance-segmentation.ipynb",     13, "实例分割",     "instance-seg", ["instance-seg", "cv-det"],       False),
    ("14-human-pose-estimation.ipynb",     14, "人体姿态估计", "human-pose",   ["human-pose"],             True),
    ("15-action-recognition.ipynb",        15, "动作识别",     "video-underst",["video-underst"],          False),
    ("16-camera-calibration.ipynb",        16, "照相机标定",   "camera-calib", ["camera-calib", "multisensor-calib"], True),
    ("17-optical-flow.ipynb",              17, "光流和运动场", "optical-flow", ["optical-flow"],           True),
    ("18-binocular-vision.ipynb",          18, "双目视觉",     "depth-est",    ["depth-est"],              False),
    ("19-3D-reconstruction.ipynb",         19, "三维重建",     "sfm-recon",    ["sfm-recon", "slam"],      True),
]

IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)\s*')
OFFICIAL_BASE = "https://github.com/boyu-ai/Hands-on-CV/blob/main/"

# ---------- 新建技能点元数据与模板正文 ----------
NEW = [
    dict(id="image-stitch", name="图像拼接与配准", level="进阶", sub="计算机视觉", status="待攻克",
         note="特征匹配+H 单应性估计、RANSAC 稳健估计、图像翘曲与融合、全景拼接",
         src="动手学计算机视觉 2026-12-13",
         desc="图像拼接：SIFT 特征匹配、单应性矩阵 H 的 DLT 求解、RANSAC 剔外点、透视翘曲与多频段融合，把多视角图像对齐成全景。",
         body="""## 技能概述

图像拼接（Image Stitching）把**同一场景、不同视角**的多张图像对齐并融合成一张大图/全景。核心是估计两张图之间的**单应性矩阵** $\\boldsymbol H$（纯旋转或平面场景成立），再用它把图像翘曲到同一坐标系叠加。它和特征匹配、RANSAC 一脉相承，是三维视觉与全景相机的入口。

```mermaid
flowchart LR
  A[输入图像对] --> B[SIFT/ORB 特征检测与匹配]
  B --> C[RANSAC + DLT 估计单应性 H<br/>剔除误匹配外点]
  C --> D[按 H 透视翘曲 WarpPerspective<br/>对齐到参考图坐标系]
  D --> E[重叠区融合: 多频段/羽化<br/>接缝与曝光补偿]
  E --> F[全景输出]
```

## 关键公式

- **单应性约束**：$\\lambda\\begin{bmatrix}u'\\\\ v'\\\\ 1\\end{bmatrix}=\\boldsymbol H\\begin{bmatrix}u\\\\ v\\\\ 1\\end{bmatrix}$，$\\boldsymbol H$ 8 个自由度，4 对对应点可解。
- **DLT**：对每对点构造两行 $A$ 矩阵，$Ah=0$ 用 SVD 求最小奇异向量得 $h$，再归一化 $h_{33}=1$。
- **RANSAC**：随机取 4 对点估 $H$，统计内点（重投影误差小于阈值）数，迭代取内点最多者重新最小二乘精估。

## 对比要点

| 变换 | 自由度 | 适用场景 |
|---|---|---|
| 平移/仿射 | 2/6 | 近似平面、小视角变化 |
| 单应性 H | 8 | 纯旋转、平面或远距离场景 |
| 基础矩阵 F | 7 | 一般双目、存在视差的非平面场景 |

## 关联技能点

→ `cv-feature`、`sfm-recon`、`depth-est`"""),
    dict(id="human-pose", name="人体姿态估计", level="进阶", sub="计算机视觉", status="待攻克",
         note="2D/3D 人体关键点检测、热力图回归、自顶向下与自底向上、HRNet/OpenPose",
         src="动手学计算机视觉 2026-12-13",
         desc="人体姿态估计：从图像定位人体关键点并连成骨架，含自顶向下/自底向上两条路线、热力图回归与 3D 姿态提升。",
         body="""## 技能概述

人体姿态估计（Human Pose Estimation）定位人体的关键关节点（头、肩、肘、腕、髋、膝、踝等）并连成骨架，是动作识别、人机交互、姿态驱动的基础。输出通常是每个关键点的坐标与置信度，2D 在图像平面、3D 在相机/世界坐标系。

```mermaid
flowchart TD
  A[输入图像] --> B{路线}
  B -->|自顶向下| C[先检测人框 → 单人关键点回归]
  B -->|自底向上| D[全图检测所有关键点 → 按亲和力分组到人]
  C --> E[热力图 Heatmap 回归每个关键点]
  D --> E
  E --> F[ argmax 得关键点坐标 → 连边成骨架]
```

## 关键公式

- **热力图监督**：对第 $k$ 个关键点，以真值位置为中心贴二维高斯 $H_k(x,y)=\\exp\\left(-\\frac{(x-x_k)^2+(y-y_k)^2}{2\\sigma^2}\\right)$，网络逐通道回归，取 argmax 得坐标。
- **评估 PCK/OKS**：$PCK@\\alpha$ 统计归一化误差小于阈值 $\\alpha$ 的关键点比例；OKS 按人体尺度与关键点权重归一化误差。

## 两条路线对比

| 路线 | 代表 | 优点 | 局限 |
|---|---|---|---|
| 自顶向下 | HRNet + SimpleBaseline | 精度高、单人问题简单 | 依赖检测框，人多时开销线性增长 |
| 自底向上 | OpenPose | 一次前向、速度稳定 | 关键点分组易错，拥挤场景难 |

## 关联技能点

→ `cv-det`、`video-underst`、`pose-6d`"""),
    dict(id="camera-calib", name="相机标定", level="进阶", sub="计算机视觉", status="待攻克",
         note="针孔成像模型、内参与畸变、张正友棋盘格标定、单应性求内参、重投影误差评估",
         src="动手学计算机视觉 2026-12-13",
         desc="相机标定：针孔相机内外参模型、径向/切向畸变、张正友棋盘格标定法（单应性→内参→外参→最小二乘优化）与重投影误差评估。",
         body="""## 技能概述

相机标定（Camera Calibration）求取相机的**内参**（焦距、主点、畸变系数）与**外参**（相对世界的旋转平移），建立三维世界到二维图像的映射。张正友棋盘格法是主流：用不同姿态拍摄标定板，由角点的世界-图像对应关系估计参数。它是双目视觉、三维重建、位姿估计与传感器融合的前置步骤。

```mermaid
flowchart LR
  A[多角度拍摄棋盘格] --> B[角点检测 findChessboardCorners]
  B --> C[每视图: 世界点 ↔ 图像点<br/>估计单应性 H]
  C --> D[由多张 H 的约束求解 B 矩阵<br/>Cholesky 分解得内参 K]
  D --> E[由 H 与 K 反解外参 R,t]
  E --> F[重投影误差 + LM 全局优化<br/>含畸变系数]
```

## 关键公式

- **针孔投影**：$s\\begin{bmatrix}u\\\\ v\\\\ 1\\end{bmatrix}=\\boldsymbol K[\\boldsymbol R|\\boldsymbol t]\\begin{bmatrix}X\\\\ Y\\\\ Z\\\\ 1\\end{bmatrix}$，$\\boldsymbol K=\\begin{bmatrix}f_x&0&c_x\\\\ 0&f_y&c_y\\\\ 0&0&1\\end{bmatrix}$。
- **畸变模型**：径向 $x_{dist}=x(1+k_1r^2+k_2r^4+k_3r^6)$，切向 $x_{dist}+=2p_1xy+p_2(r^2+2x^2)$。
- **重投影误差**：$\\sum_{i,j}\\|p_{ij}-\\hat p(\\boldsymbol K,\\boldsymbol R_j,\\boldsymbol t_j,P_i)\\|^2$，用 Levenberg-Marquardt 最小化。

## 参数速查

| 参数 | 符号 | 含义 |
|---|---|---|
| 内参 | $f_x,f_y,c_x,c_y$ | 焦距（像素）、主点 |
| 畸变 | $k_1,k_2,k_3,p_1,p_2$ | 径向、切向畸变 |
| 外参 | $R,t$ | 每视图相机姿态 |

## 关联技能点

→ `multisensor-calib`、`hand-eye-calib`、`sfm-recon`、`depth-est`"""),
    dict(id="optical-flow", name="光流估计", level="进阶", sub="计算机视觉", status="待攻克",
         note="亮度恒定假设、光流约束方程、Lucas-Kanade 稀疏法、Horn-Schunck 全局法、金字塔与运动场",
         src="动手学计算机视觉 2026-12-13",
         desc="光流估计：亮度恒定假设与光流约束方程、Lucas-Kanade 局部法与 Horn-Schunck 全局平滑法、图像金字塔处理大位移，估计像素级运动场。",
         body="""## 技能概述

光流（Optical Flow）是图像中像素表观运动的速度场 $(u,v)$，描述相邻帧间每个像素"流"到了哪里。它建立在**亮度恒定假设**上：同一物点在短时间内亮度不变。光流是视频稳像、运动分割、动作识别、视觉里程计与基于运动的深度估计的基础。

```mermaid
flowchart LR
  A[相邻两帧 I_t, I_t+1] --> B[亮度恒定假设]
  B --> C[光流约束方程: 一个方程两个未知数]
  C --> D{求解策略}
  D -->|局部窗口| E[Lucas-Kanade: 窗口内最小二乘]
  D -->|全局平滑| F[Horn-Schunck: 平滑项正则]
  E --> G[图像金字塔由粗到精处理大位移]
  F --> G
  G --> H[像素运动场 u,v]
```

## 关键公式

- **亮度恒定**：$I(x,y,t)=I(x+u\\Delta t,\\,y+v\\Delta t,\\,t+\\Delta t)$。
- **光流约束方程**：一阶泰勒展开得 $I_x u+I_y v+I_t=0$——单个方程解不出 $(u,v)$，需附加约束。
- **Lucas-Kanade**：窗口内多点联立 $A^TA$ 可逆时最小二乘解 $\\boldsymbol v=(A^TA)^{-1}A^T\\boldsymbol b$。
- **Horn-Schunck**：最小化 $\\iint (I_xu+I_yv+I_t)^2+\\alpha^2(\\|\\nabla u\\|^2+\\|\\nabla v\\|^2)$。

## 方法对比

| 方法 | 约束 | 特点 |
|---|---|---|
| Lucas-Kanade | 局部窗口常数流 | 稀疏、抗噪、适合角点 |
| Horn-Schunck | 全局平滑 | 稠密、平滑但边缘处易过度平滑 |

## 关联技能点

→ `video-underst`、`depth-est`、`cv-track`、`occ-flow`"""),
    dict(id="sfm-recon", name="几何三维重建", level="进阶", sub="计算机视觉", status="待攻克",
         note="对极几何、基础/本质矩阵、八点法、三角测量、从运动恢复结构 SfM、点云重建",
         src="动手学计算机视觉 2026-12-13",
         desc="几何三维重建：对极几何与极线约束、八点法估计基础矩阵 F、本质矩阵 E 分解相机位姿、三角测量恢复三维点，从多视图图像重建场景几何（区别于生成式三维生成）。",
         body="""## 技能概述

几何三维重建（SfM, Structure from Motion）从多张不同视角的图像恢复**相机位姿**与**场景三维结构**，是传统三维视觉的主线，与生成式三维生成（`3d-gen`）是两条完全不同的路线：前者靠几何约束精确求解，后者靠学习生成 plausible 结果。核心链路是：特征匹配 → 对极几何 → 基础/本质矩阵 → 三角测量 → 点云。

```mermaid
flowchart LR
  A[两张不同视角图像] --> B[SIFT 特征匹配得对应点]
  B --> C[八点法估计基础矩阵 F<br/>极线约束 x2ᵀFx1=0]
  C --> D[由内参得本质矩阵 E=KᵀFK<br/>SVD 分解出 R,t]
  D --> E[三角测量: 两射线交点<br/>恢复三维点坐标]
  E --> F[多视图 BA 优化 → 点云/稀疏重建]
```

## 关键公式

- **对极约束**：$\\boldsymbol x_2^\\top \\boldsymbol F \\boldsymbol x_1=0$，$\\boldsymbol F$ 7 自由度，8 对点用八点法线性求解。
- **本质矩阵**：$\\boldsymbol E=\\boldsymbol K^\\top \\boldsymbol F \\boldsymbol K$，SVD 分解 $E=U\\Sigma V^\\top$ 得旋转 $R$ 与平移 $t$（4 组解，用深度为正筛选）。
- **三角测量**：$x_1\\sim PX,\\,x_2\\sim P'X$，齐次最小二乘求交点 $X$。

## 路线对比

| 路线 | 代表 | 输入 | 输出 |
|---|---|---|---|
| 几何 SfM | COLMAP、八点法+三角测量 | 多视图图像+标定 | 精确稀疏点云+位姿 |
| 生成式重建 | LRM、Zero-1-to-3 | 单图/少图 | 视觉合理的 3D（NeRF/3DGS） |

## 关联技能点

→ `sfm` 相关见 `slam`、`camera-calib`、`depth-est`、`3d-gen`"""),
]

SKILL_TMPL = ("+++\ndescription = \"{desc}\"\nversion = 1\n"
              "updated = \"{TODAY}\"\nmath = true\n+++\n\n"
              "# {name}\n\n"
              "> **等级**：{level} ｜ **子领域**：{sub} ｜ **技能 ID**：`{id}`\n\n"
              "{body}\n")


def find_src(name):
    hits = [p for p in glob.glob(SRC + "/**/*.ipynb", recursive=True)
            if os.path.basename(p) == name and ".ipynb_checkpoints" not in p]
    return hits[0] if hits else None


def notebook_to_md(path):
    """按 cell 顺序还原 markdown 讲解与代码；不收录执行输出（含图片）。"""
    nb = json.load(open(path, encoding="utf-8"))
    parts = []
    removed_h1 = False
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", []) or [])
        if cell.get("cell_type") == "markdown":
            src = IMG_RE.sub("", src)
            src = re.sub(r"^\s*\[TOC\]\s*$", "", src, flags=re.M)
            out = []
            for ln in src.splitlines():
                if not removed_h1 and re.match(r"^#\s+", ln):
                    removed_h1 = True
                    continue
                if re.match(r"^#{1,5}\s+", ln):
                    ln = "#" + ln
                out.append(ln)
            src = "\n".join(out).strip()
            if src:
                parts.append(src)
        elif cell.get("cell_type") == "code":
            code = src.rstrip()
            if code:
                parts.append("```python\n" + code + "\n```")
    text = "\n\n".join(parts)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def block(ch, cname, body):
    tag = f"course-full-migration:{MARK}:lesson{ch}"
    return (f"\n\n<!-- {tag}:start -->\n\n"
            f"## 动手学计算机视觉 · 第{ch}章 {cname}\n\n"
            f"{body}\n\n"
            f"<!-- {tag}:end -->")


def bump_front_matter(text):
    parts = text.split("+++", 2)
    if len(parts) < 3:
        return text
    fm, body = parts[1], parts[2]
    m = re.search(r"(?m)^version\s*=\s*(\d+)\s*$", fm)
    if m:
        fm = fm[:m.start()] + f"version = {int(m.group(1)) + 1}" + fm[m.end():]
    fm = re.sub(r'(?m)^updated\s*=\s*"\d{4}-\d{2}-\d{2}"\s*$',
                f'updated = "{TODAY}"', fm, count=1)
    return "+++" + fm + "+++" + body


def ensure_new_skill_doc(n):
    path = f"{SKILLS}/{n['id']}.md"
    if os.path.exists(path):
        return False
    doc = SKILL_TMPL.format(desc=n["desc"], TODAY=TODAY, name=n["name"],
                            level=n["level"], sub=n["sub"], id=n["id"], body=n["body"])
    open(path, "w", encoding="utf-8").write(doc)
    return True


def insert_into_skill(sid, chunk, ch):
    path = f"{SKILLS}/{sid}.md"
    if not os.path.exists(path):
        print(f"  [警告] 技能文件不存在: {sid}")
        return False
    t = open(path, encoding="utf-8").read()
    tag = f"course-full-migration:{MARK}:lesson{ch}"
    if tag in t:
        return False
    m = re.search(r"^## 推荐学习资源\s*$", t, re.M)
    if m:
        t = t[:m.start()].rstrip() + chunk + "\n\n" + t[m.start():]
    else:
        t = t.rstrip() + "\n" + chunk + "\n"
    open(path, "w", encoding="utf-8").write(bump_front_matter(t))
    return True


def purge_old_blocks():
    pat = re.compile(
        r"\n*<!-- course-full-migration:" + MARK + r":lesson\d+:start -->"
        r".*?"
        r"<!-- course-full-migration:" + MARK + r":lesson\d+:end -->\n*", re.S)
    n = 0
    for path in glob.glob(f"{SKILLS}/*.md"):
        t = open(path, encoding="utf-8").read()
        if f"{MARK}:lesson" not in t:
            continue
        new = pat.sub("\n\n", t)
        if new != t:
            open(path, "w", encoding="utf-8").write(new)
            n += 1
    return n


def add_new_skills_to_meta():
    t = open(META, encoding="utf-8").read()
    existing = {n["id"] for n in NEW if re.search(r"^\| `" + n["id"] + r"` \|", t, re.M)}
    todo = [n for n in NEW if n["id"] not in existing]
    if not todo:
        return 0
    lines = t.splitlines()
    # 全部放到「进阶」段（None 表示还没识别到段）
    idx = None
    for i, ln in enumerate(lines):
        if ln.startswith("## 进阶"):
            cur = i + 1
            while cur < len(lines) and not lines[cur].startswith("## "):
                cur += 1
            idx = cur - 1  # 进阶段最后一行
            break
    if idx is None:
        print("  [警告] 未找到进阶段")
        return 0
    rows = [f"| `{n['id']}` | {n['name']} | {n['note']} | {n['status']} | — | — | "
            f"{n['sub']} | {n['src']} |" for n in todo]
    lines[idx + 1:idx + 1] = rows
    t = "\n".join(lines) + ("\n" if open(META, encoding="utf-8").read().endswith("\n") else "")
    # 段落计数 + 全局计数
    m = re.search(r"(?m)^## 进阶（(\d+)）\s*$", t)
    if m:
        t = t[:m.start()] + f"## 进阶（{int(m.group(1)) + len(todo)}）" + t[m.end():]
    m = re.search(r"当前共 \*\*(\d+)\*\* 个技能点", t)
    if m:
        t = t[:m.start()] + f"当前共 **{int(m.group(1)) + len(todo)}** 个技能点" + t[m.end():]
    open(META, "w", encoding="utf-8").write(t)
    return len(todo)


def update_course_map():
    t = open(COURSE, encoding="utf-8").read()
    by_ch = {ch: sids for _, ch, _, _, sids, _ in CHAPTERS}
    cname_by_ch = {ch: name for _, ch, name, _, _, _ in CHAPTERS}
    lines = []
    for line in t.splitlines():
        m = re.match(r"^\| 动手学计算机视觉 \| (\d+) \| .*? \| .*? \|$", line)
        if m:
            ch = int(m.group(1))
            ids = "; ".join(f"`{s}`" for s in by_ch.get(ch, []))
            lines.append(f"| 动手学计算机视觉 | {ch} | {cname_by_ch.get(ch, '')} | {ids} |")
        else:
            lines.append(line)
    open(COURSE, "w", encoding="utf-8").write("\n".join(lines) + "\n")


def ensure_resource():
    t = open(RESOURCES, encoding="utf-8").read()
    if re.search(r"^\| hcv \|", t, re.M):
        return False
    row = ("| hcv | 动手学计算机视觉 | 课程 | https://github.com/boyu-ai/Hands-on-CV "
           "| 伯禹《动手学计算机视觉》官方教程：卷积与经典特征到拼接/分割/检测/标定/光流/双目/三维重建的完整中文教材 "
           "| dl-cnn;cv-feature;image-stitch;cv-seg;bovw;cv-det;human-pose;video-underst;camera-calib;optical-flow;depth-est;sfm-recon |")
    anchor = "| hrl |"
    idx = t.find(anchor)
    if idx >= 0:
        eol = t.find("\n", idx)
        t = t[:eol + 1] + row + "\n" + t[eol + 1:]
    else:
        t = t.rstrip() + "\n" + row + "\n"
    def bump(m):
        return f"当前共 **{int(m.group(1)) + 1}** 条"
    t = re.sub(r"当前共 \*\*(\d+)\*\* 条", bump, t, count=1)
    t = re.sub(r"(\d+) 条课程平台", lambda m: f"{int(m.group(1)) + 1} 条课程平台", t, count=1)
    open(RESOURCES, "w", encoding="utf-8").write(t)
    return True


def main():
    preview = "--preview" in sys.argv
    print(f"{'[预览] ' if preview else ''}动手学计算机视觉迁移 - {len(CHAPTERS)}章")
    if not preview:
        print(f"  清除旧块：{purge_old_blocks()} 个技能文件")
        print(f"  新建技能元数据：{add_new_skills_to_meta()} 条")
        for n in NEW:
            print(f"  [新建文档] {ensure_new_skill_doc(n) and n['id'] or n['id']+' (已存在)'}")
    added = 0
    for name, ch, cname, main_sid, _, _ in CHAPTERS:
        src = find_src(name)
        if not src:
            print(f"  [{ch:>2}] 源文件不存在: {name}")
            continue
        body = notebook_to_md(src)
        print(f"  [{ch:>2}] {cname:<10} -> `{main_sid:<14}` {len(body):>6}字")
        if not preview and insert_into_skill(main_sid, block(ch, cname, body), ch):
            added += 1
    if not preview:
        update_course_map()
        new_res = ensure_resource()
        print(f"\n落盘完成：新增正文块 {added} 处，课程映射 {len(CHAPTERS)} 章，资源导航新增 {int(new_res)} 条")
    else:
        print("\n预览完成，未改动任何文件")


if __name__ == "__main__":
    main()
