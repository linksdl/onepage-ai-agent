#!/usr/bin/env python3
"""为「本地题库里有独立专题、技能库没有对应技能点」的主题新建技能点。

铁律：面试题只进面试导航，不进技能正文；技能正文只放课程原文，且不写任何自编内容。
- 因此这里新建的技能点正文只有标题头，题库内容仅通过面试题标签关联。
- 待有课程原文映射到该技能时，由课程迁移脚本补正文块。
- 台账行的「学习要点」直接取原文的小节标题，不自拟。
用法：python3 scripts/create_skills_from_topics.py [--preview]
"""
import os
import re
import sys
import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TECHS = "/Users/shengdaolin/Techs"
SKILLS_MD = os.path.join(ROOT, "sources/skills.md")
CONTENT = os.path.join(ROOT, "sources/content/skills")
TODAY = datetime.date.today().isoformat()
ALG = "AI Basics/Interview-for-Algorithm-Engineer"

# id, 名称, 等级, 子领域, [(来源文件, 块标题)]
NEW = [
    ("ml-basics", "机器学习基础概念", "基础", "机器学习",
     [(f"{ALG}/机器学习基础/机器学习基础概念知识点.md", "机器学习基础概念知识点")]),
    ("transfer-learning", "迁移学习", "基础", "机器学习",
     [("AI Basics/DeepLearning-500-questions/ch11_迁移学习/第十一章_迁移学习.md", "第十一章 迁移学习")]),
    ("image-cls", "图像分类与经典网络", "基础", "计算机视觉",
     [(f"{ALG}/经典模型/图像分类高频知识点.md", "图像分类高频知识点")]),
    ("face-recog", "人脸识别与分析", "进阶", "计算机视觉",
     [(f"{ALG}/AI绘画基础/人脸分析基础.md", "人脸分析基础"),
      (f"{ALG}/经典模型/人脸模型高频知识点.md", "人脸模型高频知识点")]),
    ("controlnet", "可控图像生成（ControlNet 类）", "进阶", "多模态",
     [(f"{ALG}/AI绘画基础/类ControlNet技术基础.md", "类ControlNet技术基础")]),
    ("video-edit", "视频编辑", "进阶", "多模态",
     [(f"{ALG}/AI视频基础/视频编辑基础知识.md", "视频编辑基础知识"),
      (f"{ALG}/AI视频基础/视频编辑典型模型与架构.md", "视频编辑典型模型与架构")]),
    ("avatar-gen", "数字人生成", "进阶", "多模态",
     [(f"{ALG}/数字人基础/2D数字人生成基础.md", "2D数字人生成基础"),
      (f"{ALG}/数字人基础/3D数字人生成基础.md", "3D数字人生成基础")]),
    ("llm-deploy", "大模型推理框架与部署", "进阶", "推理与部署",
     [(f"{ALG}/模型部署基础/推理框架知识点.md", "推理框架知识点"),
      (f"{ALG}/模型部署基础/大模型部署方案.md", "大模型部署方案"),
      ("Learning/LLMs-Interview/L5-推理与部署/13-推理框架与部署.md", "推理框架与部署")]),
    ("os", "操作系统", "基础", "计算机基础",
     [(f"{ALG}/计算机基础/操作系统高频知识点.md", "操作系统高频知识点")]),
    ("network", "计算机网络", "基础", "计算机基础",
     [(f"{ALG}/计算机基础/计算机网络高频知识点.md", "计算机网络高频知识点")]),
]
LEVEL_ORDER = ["入门", "基础", "进阶", "高阶", "资深"]
IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")


def key_of(path):
    return re.sub(r"[^a-z0-9]+", "-", os.path.splitext(os.path.basename(path))[0].lower()).strip("-")


def to_body(path):
    """原文 1:1：去掉一级标题、标题整体降一级、去图片引用、去页内目录链接与 Notion 占位。"""
    t = open(os.path.join(TECHS, path), encoding="utf-8", errors="ignore").read()
    out, in_code = [], False
    for ln in t.splitlines():
        if ln.lstrip().startswith("```"):
            in_code = not in_code
            out.append(ln)
            continue
        if in_code:
            out.append(ln)
            continue
        if re.match(r"^#\s+\S", ln) or re.match(r"^#{2,}\s*目录\s*$", ln):
            continue  # 一级标题由页面标题承担；页内目录去掉
        if re.match(r"^\s*(-|\d+\.)?\s*\[[^\]]*\]\(#", ln) or ln.strip().startswith("[[["):
            continue
        ln = IMG.sub("", ln).rstrip()
        if re.match(r"^#{2,5}\s", ln):
            ln = "#" + ln
        out.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def headings(path):
    hs = [re.sub(r"^#+\s*", "", l).strip() for l in open(os.path.join(TECHS, path), encoding="utf-8", errors="ignore")
          if re.match(r"^#{2,4}\s+\S", l) and not re.match(r"^##+\s*目录", l)]
    return [h for h in hs if h][:6]


def main():
    preview = "--preview" in sys.argv
    md = open(SKILLS_MD, encoding="utf-8").read()
    # 需要新增的子领域
    if "| 计算机基础 |" not in md:
        md = md.replace("| 编程语言 | 工具平台 |", "| 计算机基础 | 算法基础 | 操作系统、计算机网络等工程基础 |\n| 编程语言 | 工具平台 |", 1)
    for sid, name, level, sub, srcs in NEW:
        exists = re.search(rf"(?m)^\| `{re.escape(sid)}` \|", md) is not None
        parts = []
        for p, title in srcs:
            k = key_of(p)
            parts.append(f"<!-- kb-topic:{k}:start -->\n\n## {title}\n\n{to_body(p)}\n\n<!-- kb-topic:{k}:end -->")
        desc = "、".join(f"《{t}》" for _, t in srcs)
        doc = ("+++\n"
               f'description = "本地知识库专题 {desc} 的原文。"\n'
               "version = 1\n"
               f'updated = "{TODAY}"\n'
               "math = true\n+++\n\n"
               f"# {name}\n\n"
               f"> **等级**：{level} ｜ **子领域**：{sub} ｜ **技能 ID**：`{sid}`\n")
        points = "—"  # 要点只取课程原文；仅有题库来源时留空，不自拟
        src_label = "、".join(sorted({("算法工程师面试题库" if ALG in p else "深度学习500问" if "500" in p else "大模型面试题库") for p, _ in srcs}))
        print(f"{'[已存在]' if exists else '[新建]  '} {sid:<17} {name:<18} {level} / {sub} / 来源 {len(srcs)} 篇 / 正文 {len(doc)} 字")
        print(f"           要点(取自原文小节): {points}")
        if preview:
            continue
        open(os.path.join(CONTENT, f"{sid}.md"), "w", encoding="utf-8").write(doc)
        if not exists:
            row = f"| `{sid}` | {name} | {points} | 待攻克 | — | — | {sub} | {src_label} {TODAY} |\n"
            # 插到对应等级小节的最后一行表格之后
            start = md.index(f"## {level}（")
            nxt = [md.find(f"\n## {l}（", start + 1) for l in LEVEL_ORDER] + [md.find("\n## 学习序列", start + 1)]
            nxt = min(x for x in nxt if x > 0)
            sec = md[start:nxt].rstrip("\n")
            md = md[:start] + sec + "\n" + row + md[nxt:]
    if preview:
        return
    # 重新统计各段与总数
    def recount(m):
        pos = 0
        for mm in list(re.finditer(r"(?m)^## (入门|基础|进阶|高阶|资深)（\d+）", m))[::-1]:
            ends = [m.find(f"\n## {l}（", mm.end()) for l in LEVEL_ORDER] + [m.find("\n## 学习序列", mm.end())]
            seg = m[mm.start():min(x for x in ends if x > 0)]
            cnt = len(re.findall(r"(?m)^\| `[^`]+` \|", seg.split("\n", 1)[1]))
            m = m[:mm.start()] + f"## {mm.group(1)}（{cnt}）" + m[mm.end():]
        return m
    table = md[md.index("## 入门（"):md.index("## 学习序列")]
    total = len(re.findall(r"(?m)^\| `[^`]+` \|", table.split("\n", 1)[1]))
    lit = len(re.findall(r"(?m)^\| `[^`]+` \|[^|\n]*\|[^|\n]*\| 已点亮 \|", md))
    learn = len(re.findall(r"(?m)^\| `[^`]+` \|[^|\n]*\|[^|\n]*\| 学习中 \|", md))
    md = re.sub(r"当前共 \*\*\d+\*\* 个技能点（[^）]*）", f"当前共 **{total}** 个技能点（已点亮 {lit} / 学习中 {learn} / 待攻克 {total - lit - learn}）", md, count=1)
    open(SKILLS_MD, "w", encoding="utf-8").write(md)
    print(f"\n台账：当前共 {total} 个技能点")


if __name__ == "__main__":
    main()
