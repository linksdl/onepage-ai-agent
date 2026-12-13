#!/usr/bin/env python3
"""盘点本地知识库（Techs）中「课程库 + 面试题库」的主题，生成 materials/本地知识库主题清单.md。

主题口径：markdown 文件 = 1 个专题（面试题按篇、课程讲义按篇）；notebook = 1 章。
输出仅用于拆分 / 映射决策，不改动任何源文件（Techs 只读）。
"""
import json
import os
import re
import collections

ROOT = "/Users/shengdaolin/Techs"
OUT_MD = "materials/本地知识库主题清单.md"
OUT_JSON = "materials/本地知识库主题清单.json"

# 来源 -> (相对路径, 分组深度, 类型)。只收课程库与面试题库，论文 / 代码仓不收。
SOURCES = [
    ("面试题库", "Deep-Learning-Interview-Book", "AI Basics/Deep-Learning-Interview-Book/docs", 0, "md"),
    ("面试题库", "DeepLearning-500-questions", "AI Basics/DeepLearning-500-questions", 1, "md"),
    ("面试题库", "Interview-for-Algorithm-Engineer", "AI Basics/Interview-for-Algorithm-Engineer", 0, "md"),
    ("面试题库", "LLMs-Interview（L1-L6）", "Learning/LLMs-Interview", 0, "md"),
    ("面试题库", "DeepLearning-Interview-Awesome-2024", "AI Basics/DeepLearing-Interview-Awesome-2024", 1, "md"),
    ("面试题库", "LLMs 面试专题（PDF）", "LLMs-Re", 0, "pdf"),
    ("面试题库", "具身 / VLA 面试题库（PDF）", "Interview", 0, "pdf"),
    ("课程库", "动手学数据结构与算法", "AI Basics/动手学数据结构与算法", 1, "ipynb"),
    ("课程库", "动手学深度学习 d2l", "AI Basics/动手学深度学习", 1, "md"),
    ("课程库", "动手学机器学习", "AI Basics/动手学机器学习", 1, "ipynb"),
    ("课程库", "花书 DeepLearning", "AI Basics/DeepLearning-master", 0, "pdf"),
    ("课程库", "具身基础 Foundation of Embodied AI", "Foundation_of_Embodied_AI-main/md", 0, "md"),
    ("课程库", "RL Books", "RL Books", 0, "pdf"),
    ("课程库", "LLM Cookbook", "LLMs/llm-cookbook", 1, "ipynb"),
]
SKIP_DIRS = {".git", ".ipynb_checkpoints", "imgs", "img", "images", "image", "assets",
             "__pycache__", "node_modules", "Translation Required", "English version"}


def walk(base, ext):
    out = []
    for r, ds, fs in os.walk(base):
        ds[:] = [d for d in ds if d not in SKIP_DIRS]
        for f in fs:
            if f.lower().endswith(ext):
                out.append(os.path.join(r, f))
    return sorted(out)


def md_meta(path):
    try:
        t = open(path, encoding="utf-8", errors="ignore").read()
    except OSError:
        return 0, []
    h2 = [re.sub(r"^##+\s*", "", ln).strip() for ln in t.splitlines() if re.match(r"^##\s+\S", ln)]
    return len(re.sub(r"\s", "", t)), h2


def nb_meta(path):
    try:
        nb = json.load(open(path, encoding="utf-8"))
    except Exception:
        return 0, []
    n = 0
    h2 = []
    for c in nb.get("cells", []):
        s = "".join(c.get("source", []))
        if c.get("cell_type") == "markdown":
            n += len(re.sub(r"\s", "", s))
            h2 += [re.sub(r"^##+\s*", "", ln).strip() for ln in s.splitlines() if re.match(r"^##\s+\S", ln)]
    return n, h2


def main():
    items = []
    for kind, src, rel, depth, ext in SOURCES:
        base = os.path.join(ROOT, rel)
        if not os.path.isdir(base):
            print("  [skip] 目录不存在:", rel)
            continue
        for p in walk(base, ext):
            rp = os.path.relpath(p, base)
            parts = rp.split(os.sep)
            group = "/".join(parts[:depth]) if len(parts) > depth + 1 else "（根）"
            chars, h2 = (md_meta(p) if ext == "md" else nb_meta(p)) if ext != "pdf" else (os.path.getsize(p), [])
            items.append({
                "kind": kind, "source": src, "group": group,
                "topic": os.path.basename(p)[: -len(ext) - 1],
                "chars": chars, "h2": h2, "path": os.path.relpath(p, ROOT),
            })

    json.dump(items, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    lines = ["# 本地知识库主题清单（课程库 + 面试题库）", "",
             "> 由 `scripts/inventory_kb_topics.py` 生成，只读扫描 `Techs/`。",
             "> 口径：markdown / notebook 文件 = 1 个专题；PDF 按文件计。用于技能点拆分与映射，不进站点。", ""]
    by = collections.OrderedDict()
    for it in items:
        by.setdefault((it["kind"], it["source"]), []).append(it)
    lines += ["## 总览", "", "| 类型 | 来源 | 专题数 | 正文字数 |", "|---|---|---|---|"]
    for (kind, src), v in by.items():
        lines.append(f"| {kind} | {src} | {len(v)} | {sum(x['chars'] for x in v)} |")
    lines.append(f"| 合计 | | {len(items)} | {sum(x['chars'] for x in items)} |")
    for (kind, src), v in by.items():
        lines += ["", f"## {kind} · {src}（{len(v)} 专题）", ""]
        g = collections.OrderedDict()
        for it in v:
            g.setdefault(it["group"], []).append(it)
        for grp, gv in g.items():
            lines.append(f"### {grp}（{len(gv)}）")
            lines.append("")
            for it in gv:
                sub = "；".join(it["h2"][:12])
                lines.append(f"- **{it['topic']}**（{it['chars']} 字）" + (f"  \n  - 小节：{sub}" if sub else ""))
            lines.append("")
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(lines))
    for (kind, src), v in by.items():
        print(f"{kind} | {src}: {len(v)} 专题 / {sum(x['chars'] for x in v)} 字")
    print("合计", len(items), "专题 ->", OUT_MD)


if __name__ == "__main__":
    main()
