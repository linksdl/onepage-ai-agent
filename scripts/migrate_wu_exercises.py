#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把吴恩达课程 code/ 下 8 个 ipynb 编程作业 1:1 迁入新建技能点。

- 每个作业 → 一个技能点 wu-ex1..wu-ex8（入门级，机器学习/数学基础子领域）。
- markdown cell：原样保留；code cell：转 ```python fenced 代码块，保留源码与执行输出。
- 本地数据文件名(ex1data1.txt 等)属作业原文，保留文字；不复制二进制数据/图片进站。
- skills.md 加行、course_chapters.md 把每个作业作为一节挂到对应周。
- 幂等：重跑覆盖本脚本生成的 wu-ex* 文档与行，不碰其它。
"""
import os
import re
import json
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "/Users/shengdaolin/Techs/AI Basics/动手学机器学习/机器学习-吴恩达/Coursera-ML-AndrewNg-Notes-master"
CODE = os.path.join(BASE, "code")
SKILLS_MD = os.path.join(ROOT, "sources", "skills.md")
SKILLS_DIR = os.path.join(ROOT, "sources", "content", "skills")
CHAPTERS = os.path.join(ROOT, "sources", "course_chapters.md")
TODAY = "2026-12-13"
SRC_LABEL = "吴恩达机器学习 2026-12-13"

# (id, 目录名, 显示标题, 挂到课程第几周, 子领域)
EX = [
    ("wu-ex1", "ex1-linear regression", "编程作业1 线性回归", 1, "机器学习"),
    ("wu-ex2", "ex2-logistic regression", "编程作业2 逻辑回归", 3, "机器学习"),
    ("wu-ex3", "ex3-neural network", "编程作业3 神经网络", 4, "机器学习"),
    ("wu-ex4", "ex4-NN back propagation", "编程作业4 神经网络反向传播", 5, "机器学习"),
    ("wu-ex5", "ex5-bias vs variance", "编程作业5 偏差与方差", 6, "机器学习"),
    ("wu-ex6", "ex6-SVM", "编程作业6 支持向量机", 7, "机器学习"),
    ("wu-ex7", "ex7-kmeans and PCA", "编程作业7 K均值与PCA", 8, "机器学习"),
    ("wu-ex8", "ex8-anomaly detection and recommendation",
     "编程作业8 异常检测与推荐系统", 9, "机器学习"),
]


def cell_text(cell):
    return "".join(cell.get("source", []) or [])


def nb_to_md(path):
    nb = json.load(open(path, encoding="utf-8"))
    out = []
    for cell in nb["cells"]:
        t = cell_text(cell).rstrip("\n")
        if cell["cell_type"] == "markdown":
            if t.strip():
                out.append(t)
        elif cell["cell_type"] == "code":
            block = "```python\n" + t + "\n```"
            outs = cell.get("outputs", []) or []
            txts = []
            for o in outs:
                if "text" in o:
                    txts.append("".join(o["text"]))
                elif "data" in o and "text/plain" in o["data"]:
                    txts.append("".join(o["data"]["text/plain"]))
            if txts and any(x.strip() for x in txts):
                block += "\n\n> 输出：\n> " + "\n> ".join(
                    " ".join(x.rstrip().split("\n")) for x in txts if x.strip())
            out.append(block)
    return "\n\n".join(out).strip()


def front_matter(title, note):
    note = note.replace('"', '\\"').replace("\n", " ")
    return (f'+++\ndescription = "{note}"\nversion = 1\n'
            f'updated = "{TODAY}"\nmath = true\n+++\n\n')


def add_row(sid, title, sub):
    t = open(SKILLS_MD, encoding="utf-8").read()
    if re.search(r"^\|\s*`" + re.escape(sid) + r"`\s*\|", t, re.M):
        return False
    row = f"| `{sid}` | {title} | 吴恩达课程配套编程作业，源码与输出1:1保留 | 待攻克 | — | — | {sub} | {SRC_LABEL} |"
    m = re.search(r"(^## 入门（\d+）\s*$.*?)(^## )", t, re.M | re.S)
    seg = m.group(1).rstrip("\n")
    seg = re.sub(r"^(## 入门（)(\d+)(）)",
                 lambda x: x.group(1)+str(int(x.group(2))+1)+x.group(3),
                 seg, count=1, flags=re.M)
    t = t[:m.start(1)] + seg + "\n" + row + "\n\n" + t[m.start(2):]
    t = re.sub(r"当前共 \*\*(\d+)\*\* 个技能点", lambda x: f"当前共 **{int(x.group(1))+1}** 个技能点", t, count=1)
    t = re.sub(r"(待攻克 )(\d+)", lambda x: x.group(1)+str(int(x.group(2))+1), t, count=1)
    open(SKILLS_MD, "w", encoding="utf-8").write(t)
    return True


def add_to_map(week, sid, title):
    t = open(CHAPTERS, encoding="utf-8").read()
    # 找到该周行，在技能列表末尾追加 sid
    pat = re.compile(r"^(\|\s*吴恩达机器学习\s*\|\s*" + str(week) + r"\s*\|[^|]*\|\s*)([^|]*?)(\s*\|\s*)$", re.M)
    m = pat.search(t)
    if not m:
        return False
    if sid in m.group(2):
        return False
    skills = [x.strip() for x in re.findall(r"`[^`]+`", m.group(2))]
    skills.append(f"`{sid}`")
    newcells = "; ".join(skills)
    t = t[:m.start(2)] + newcells + t[m.end(2):]
    open(CHAPTERS, "w", encoding="utf-8").write(t)
    return True


def main():
    n_doc = n_row = 0
    for sid, dname, title, week, sub in EX:
        ip = os.path.join(CODE, dname, f"ML-Exercise{dname[3]}.ipynb")
        if not os.path.exists(ip):
            cands = glob.glob(os.path.join(CODE, dname, "*.ipynb"))
            ip = cands[0] if cands else None
        if not ip:
            print(f"[skip] {sid}: 找不到 ipynb"); continue
        md = nb_to_md(ip)
        doc = front_matter(title, f"吴恩达机器学习编程作业：{title}，含完整源码与执行输出。") + f"# {title}\n\n" + md + "\n"
        open(os.path.join(SKILLS_DIR, sid + ".md"), "w", encoding="utf-8").write(doc)
        n_doc += 1
        if add_row(sid, title, sub):
            n_row += 1
        add_to_map(week, sid, title)
        print(f"[ok] {sid:<8} {title:<24} {len(md)} 字符")
    print(f"\n完成：{n_doc} 个作业技能点文档，skills.md 新增 {n_row} 行")


if __name__ == "__main__":
    main()
