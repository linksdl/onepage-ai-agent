#!/usr/bin/env python3
"""生成《已解读材料台账》materials/已解读材料台账.md。

目的（用户 2026-12-13 要求）：把"目前推送过 / 解读过"的课程、章节、文章统一标注，
后续任何解读/同步流程先查本台账，命中"已解读"的一律跳过、不再重复访问。

数据来源（均为事实标记，非人工臆造）：
  1. sources/content/skills/*.md 里的 course-full-migration:* 标记
     —— 表示该章正文已 1:1 迁移上线（含 hrl-code 官方代码块）。
  2. materials/techs/docs-reading-state.json —— 文档驱动逐篇校验已读的 md/pdf。
  3. materials/techs/foundation-of-embodied-ai/ —— Foundation of Embodied AI 归档清单。

幂等：重复运行结果一致。只读上述来源，不改动技能正文（正文内不加任何声明标记）。
"""
import glob
import json
import os
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILLS = os.path.join(ROOT, "sources/content/skills")
OUT = os.path.join(ROOT, "materials/已解读材料台账.md")
STATE = os.path.join(ROOT, "materials/techs/docs-reading-state.json")

# 迁移标记 → (课程/材料名, 源路径说明, 官方章号规则)
COURSE_META = {
    "hands-on-ml": ("动手学机器学习", "Techs/AI Basics/动手学机器学习（15 章 ipynb）"),
    "ml-books": ("西瓜书 + 吴恩达机器学习", "Techs/AI Basics/动手学机器学习（西瓜书 16 章 + 吴恩达 13 篇讲义）"),
    "wu-dl": ("吴恩达深度学习专项", "Techs/AI Basics/动手学深度学习/深度学习-吴恩达（5 门课 16 篇 week）"),
    "hrl": ("动手学强化学习 · 讲解", "Techs/AI Basics/动手学强化学习/learn-lr-master（20 章）"),
    "hrl-code": ("动手学强化学习 · 官方代码", "Techs/AI Basics/动手学强化学习/Hands-on-RL（20 章代码）"),
    "hcv": ("动手学计算机视觉", "Techs/AI Basics/动手学计算机视觉/Hands-on-CV（18 章 notebook）"),
    "hnlp": ("动手学自然语言处理", "Techs/AI Basics/动手学自然语言处理/Hands-on-NLP（12 章 notebook）"),
    "foundation-of-embodied-ai": ("具身基础模型 Foundation of Embodied AI", "materials/techs/foundation-of-embodied-ai（24 篇中文讲义）"),
}

# 标记块正则：匹配 lessonN:start 与无编号的 :start
BLOCK = re.compile(
    r"<!-- course-full-migration:([a-z0-9-]+?)(?::lesson(\d+))?:start -->\s*\n+\s*##\s+([^\n]+)")
FOUNDATION = re.compile(
    r"<!-- course-full-migration:foundation-of-embodied-ai -->\s*\n+\s*##\s+([^\n]+)")


def clean_title(t):
    t = t.strip()
    t = re.sub(r"^动手学(强化学习|计算机视觉|自然语言处理)\s*·\s*", "", t)
    t = re.sub(r"^(吴恩达(机器学习|深度学习)|机器学习（西瓜书）)\s*·\s*", "", t)
    return t.strip()


def collect_blocks():
    """课程 key -> [(章号或'', 章名, 落点技能id)]。"""
    by_course = defaultdict(list)
    for path in glob.glob(os.path.join(SKILLS, "*.md")):
        sid = os.path.basename(path)[:-3]
        text = open(path, encoding="utf-8").read()
        for m in BLOCK.finditer(text):
            key = m.group(1)
            if key == "foundation-of-embodied-ai":
                continue
            by_course[key].append((m.group(2) or "", clean_title(m.group(3)), sid))
        for m in FOUNDATION.finditer(text):
            by_course["foundation-of-embodied-ai"].append(("", clean_title(m.group(1)), sid))
    return by_course


def collect_read_state():
    if not os.path.exists(STATE):
        return {}
    d = json.load(open(STATE, encoding="utf-8"))
    by_src = defaultdict(list)
    for k, v in d.items():
        if v != "已读":
            continue
        src, _, rel = k.partition("::")
        by_src[src].append(rel)
    return by_src


def main():
    blocks = collect_blocks()
    read_state = collect_read_state()

    order = ["foundation-of-embodied-ai", "hands-on-ml", "ml-books",
             "wu-dl", "hrl", "hrl-code", "hcv", "hnlp"]
    L = []
    L.append("# 已解读材料台账\n")
    L.append("> **用途**：凡本台账标注为「已解读」的课程 / 章节 / 文档，后续解读、同步、")
    L.append("> 校验流程**一律跳过、不再重复访问**（脚本与人工同守）。生成：`python3 scripts/gen_read_manifest.py`。\n")
    L.append("> **判定口径**：正文带 `course-full-migration:*` 标记 = 已 1:1 迁移上线；")
    L.append("> `docs-reading-state.json` 标「已读」= 已逐篇校验消化。两者均为事实标记，不是声明文案。\n")

    total_blocks = sum(len(blocks.get(k, [])) for k in order)
    L.append(f"## 进度总览\n")
    L.append(f"- 正文已 1:1 上线的课程：**{len(order)} 门 / {total_blocks} 个正文块**（含官方代码块）")
    L.append(f"- 文档驱动逐篇已读：**{sum(len(v) for v in read_state.values())} 篇** / {len(read_state)} 个来源")
    L.append("- 维护规则：新增解读上线后重跑本脚本；查重时以本台账为准，命中即跳过。\n")

    L.append("## 一、正文已 1:1 迁移上线（课程 / 章节级）\n")
    for key in order:
        name, srcdesc = COURSE_META[key]
        rows = blocks.get(key, [])
        if not rows:
            continue
        L.append(f"### {key} · {name}（{len(rows)} 块）\n")
        L.append(f"- 源：`{srcdesc}` ｜ 状态：**已解读 · 已上线 · 不再访问**")
        L.append("")
        L.append("| 章 / 篇 | 主题 | 落点技能 | 状态 |")
        L.append("|---|---|---|---|")
        for ch, title, sid in sorted(rows, key=lambda x: (int(x[0]) if x[0] else 999, x[2])):
            lab = f"第{ch}章" if ch else "—"
            L.append(f"| {lab} | {title} | `{sid}` | 已解读 |")
        L.append("")

    L.append("## 二、文档驱动逐篇已读（md / pdf 级）\n")
    L.append("> 这些文档已逐篇读完并用于技能/题库校验，key 与 `docs-reading-state.json` 一致；后续不再读取。\n")
    L.append("| 来源 | 已读篇数 | 状态 |")
    L.append("|---|---:|---|")
    for src in sorted(read_state, key=lambda s: -len(read_state[s])):
        L.append(f"| {src} | {len(read_state[src])} | 已读 · 不再访问 |")
    L.append("")

    open(OUT, "w", encoding="utf-8").write("\n".join(L))
    print(f"[ok] 已解读材料台账生成：{OUT}")
    print(f"     课程 {len(order)} 门 / 正文块 {total_blocks} / 已读文档 {sum(len(v) for v in read_state.values())} 篇")


if __name__ == "__main__":
    main()
