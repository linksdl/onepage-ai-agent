#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""吴恩达机器学习：按原文小节拆分技能点的公共解析库。

原文 md 的标题层级不统一：
  - week1..week10：`### N.M 标题`（N=章 M=节）为知识点小节；章标题是 setext(===) 或 #### 大节。
  - math.md：`### 高等数学/线性代数/概率论和数理统计` 为部分，`#### N.标题` 为知识点。
  - 1.CS229-LinearAlgebra.md / 2.CS229-Prob.md：`### N. 标题` 为大节，`#### N.M 标题` 为知识点。

统一约定：取最细粒度的编号标题（week 的 ### N.M、math/CS229 的 #### N.M 或 #### N.）作为
一个"原文小节知识点"，每个对应一个新技能点。跳过纯过渡性小节（欢迎/总结/致谢/接下来/
问题形式化之外无知识的占位等由白名单控制）。
"""
import os
import re

BASE = "/Users/shengdaolin/Techs/AI Basics/动手学机器学习/机器学习-吴恩达/Coursera-ML-AndrewNg-Notes-master"
MD = os.path.join(BASE, "markdown")

# 每个文件的 (章号, 文件名, 章名, 解析模式)
FILES = [
    (1,  "week1.md",  "单变量线性回归",       "week"),
    (2,  "week2.md",  "多变量线性回归与 Octave", "week"),
    (3,  "week3.md",  "逻辑回归与正则化",       "week"),
    (4,  "week4.md",  "神经网络：表述",         "week"),
    (5,  "week5.md",  "神经网络的学习",         "week"),
    (6,  "week6.md",  "应用机器学习的建议",     "week"),
    (7,  "week7.md",  "支持向量机",             "week"),
    (8,  "week8.md",  "聚类与降维",             "week"),
    (9,  "week9.md",  "异常检测与推荐系统",     "week"),
    (10, "week10.md", "大规模机器学习",         "week"),
    (11, "1.CS229-LinearAlgebra.md", "CS229 线性代数复习", "cs"),
    (12, "2.CS229-Prob.md",          "CS229 概率论复习",   "cs"),
    (13, "math.md",                  "机器学习数学基础",   "math"),
]

# 这些编号小节是过渡/占位性质，不单列技能点；其内容并入同章相邻技能点由人工决定，这里先跳过。
SKIP_TITLES = {
    "欢迎", "接下来的内容", "总结和致谢", "工作和提交的编程练习",
    "其它资源", "其他资源",
}


def slugify(ch: int, seq: int) -> str:
    """id = wu-<章号>-<文件内两位序号>，全局唯一、纯 ASCII、可 stable 复现。
    标题（中文）只写进技能名，不进 id。"""
    return f"wu-{ch}-{seq:02d}"


def clean_title(t: str) -> str:
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\*\*", "", t)
    return t


def parse_file(ch, fn, cname, mode):
    """-> list of dict(ch, num, name, id, level_start_line, end_line)"""
    path = os.path.join(MD, fn)
    if not os.path.exists(path):
        return []
    lines = open(path, encoding="utf-8").read().splitlines()
    heads = []
    for i, ln in enumerate(lines):
        if mode == "week":
            # 最细知识点小节：### N.M 标题
            m = re.match(r"^###\s+(\d+)\.(\d+)\s+(.+?)\s*$", ln)
            if m:
                num = f"{m.group(1)}.{m.group(2)}"
                name = clean_title(m.group(3))
                heads.append((i, num, name))
        elif mode == "cs":
            # 知识点小节：#### N.M 标题；若无 N.M 则取 ### N. 标题
            m = re.match(r"^####\s+(\d+)\.(\d+)\s+(.+?)\s*$", ln)
            if m:
                heads.append((i, f"{m.group(1)}.{m.group(2)}", clean_title(m.group(3))))
                continue
            m = re.match(r"^###\s+(\d+)\.?\s+(.+?)\s*$", ln)
            if m:
                heads.append((i, f"{m.group(1)}", clean_title(m.group(2))))
        elif mode == "math":
            # 知识点小节：#### N.标题（N 为中文/阿拉伯序号，部分标题如"行列式"无编号）
            m = re.match(r"^####\s+(.+?)\s*$", ln)
            if m:
                raw = clean_title(m.group(1))
                num = raw.split(".")[0].split("、")[0] if re.match(r"^\d", raw) else re.sub(r"\W+", "", raw)[:8]
                heads.append((i, num, raw))
    secs = []
    seq = 0
    for k, (ln, num, name) in enumerate(heads):
        if name in SKIP_TITLES:
            continue
        seq += 1
        end = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        secs.append({
            "ch": ch, "cname": cname, "fn": fn, "num": num, "name": name,
            "id": slugify(ch, seq), "start": ln, "end": end, "lines": lines,
        })
    return secs


def all_sections():
    out = []
    for ch, fn, cname, mode in FILES:
        out.extend(parse_file(ch, fn, cname, mode))
    return out


def section_body(sec):
    """返回小节正文（含标题行），去掉 [TOC] / typora 配置行，保留公式/图片/代码。"""
    lines = sec["lines"][sec["start"]:sec["end"]]
    body = []
    for ln in lines:
        if ln.strip() == "[TOC]":
            continue
        if re.match(r"^\s*typora-root-url\s*:", ln):
            continue
        body.append(ln)
    while body and not body[-1].strip():
        body.pop()
    return "\n".join(body).strip()


if __name__ == "__main__":
    secs = all_sections()
    print(f"共 {len(secs)} 个原文小节")
    from collections import Counter
    print("按章：", dict(sorted(Counter(s['ch'] for s in secs).items())))
    ids = [s["id"] for s in secs]
    dup = [x for x, n in Counter(ids).items() if n > 1]
    print("重复 id：", dup[:20], f"（共 {len(dup)}）")
    for s in secs:
        print(f"  wu-{s['ch']:>2}-{s['num']:<6} {s['name']:<24} id={s['id']}")
