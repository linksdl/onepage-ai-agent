#!/usr/bin/env python3
"""将《动手学自然语言处理》12 章 notebook 按主题层 1:1 迁移到技能点。

- 正文源：/Users/shengdaolin/Techs/AI Basics/动手学自然语言处理/Hands-on-NLP 第2-13章 notebook。
  每章 markdown 讲解 + 代码单元完整保留；仅做站点结构适配（去顶层 H1、标题降级、
  移除图片引用、代码单元转 python 代码块），不收录执行输出。
- 粒度：12 章对应主题在技能库里都已有独立技能点（tokenization/embedding/nlp-cls/
  ml-cluster/lm-objective/dl-rnn+mt/transformer+hf-stack/ner/syn-parse/coref），
  全部按主题归位现有技能，不新增技能点。
- 正文块插入到目标技能「## 推荐学习资源」前，用 hnlp:lessonN 标记包裹，幂等。
"""
import glob
import json
import os
import re
import sys

SRC = "/Users/shengdaolin/Techs/AI Basics/动手学自然语言处理/Hands-on-NLP"
SKILLS = "sources/content/skills"
META = "sources/skills.md"
COURSE = "sources/course_chapters.md"
RESOURCES = "sources/resources.md"
MARK = "hnlp"
TODAY = "2026-12-13"

# (源文件名, 官方章号, 章名, 正文主技能, 课程映射技能标签)
CHAPTERS = [
    ("第2章-文本规范化.ipynb",     2,  "文本规范化",   "tokenization", ["tokenization"]),
    ("第3章-文本表示.ipynb",       3,  "文本表示",     "embedding",    ["embedding"]),
    ("第4章-文本分类.ipynb",       4,  "文本分类",     "nlp-cls",      ["nlp-cls"]),
    ("第5章-文本聚类.ipynb",       5,  "文本聚类",     "ml-cluster",   ["ml-cluster"]),
    ("第6章-语言模型.ipynb",       6,  "语言模型",     "lm-objective", ["lm-objective"]),
    ("第7章-序列到序列模型.ipynb", 7,  "序列到序列模型", "dl-rnn",      ["dl-rnn", "mt"]),
    ("第8章-预训练语言模型.ipynb", 8,  "预训练语言模型", "transformer", ["transformer", "hf-stack"]),
    ("第9章-序列标注.ipynb",       9,  "序列标注",     "ner",          ["ner"]),
    ("第10章-成分句法分析.ipynb",  10, "成分句法分析", "syn-parse",    ["syn-parse"]),
    ("第11章-依存句法分析.ipynb",  11, "依存句法分析", "syn-parse",    ["syn-parse"]),
    ("第12章-语义分析.ipynb",      12, "语义分析",     "coref",        ["coref"]),
    ("第13章-篇章分析.ipynb",      13, "篇章分析",     "coref",        ["coref"]),
]

IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)\s*')
OFFICIAL = "https://github.com/boyu-ai/Hands-on-NLP"


def find_src(name):
    hits = [p for p in glob.glob(SRC + "/*.ipynb")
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
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    # 官方仓库/书稿链接裸注缀到对应章节块末尾，便于溯源（不放任何迁移声明）
    return text


def block(ch, cname, body):
    tag = f"course-full-migration:{MARK}:lesson{ch}"
    return (f"\n\n<!-- {tag}:start -->\n\n"
            f"## 动手学自然语言处理 · 第{ch}章 {cname}\n\n"
            f"{body}\n\n"
            f"<!-- {tag}:end -->")


def bump_front_matter(text, enable_math=False):
    parts = text.split("+++", 2)
    if len(parts) < 3:
        return text
    fm, body = parts[1], parts[2]
    # 用 [ \t] 而非 \s：$ 前的 \s* 会吃掉行尾换行，破坏紧邻的 +++ 分隔符
    m = re.search(r"(?m)^version[ \t]*=[ \t]*(\d+)[ \t]*$", fm)
    if m:
        fm = fm[:m.start()] + f"version = {int(m.group(1)) + 1}" + fm[m.end():]
    fm = re.sub(r'(?m)^updated[ \t]*=[ \t]*"\d{4}-\d{2}-\d{2}"[ \t]*$',
                f'updated = "{TODAY}"', fm, count=1)
    if enable_math and re.search(r"(?m)^math[ \t]*=[ \t]*false[ \t]*$", fm):
        fm = re.sub(r"(?m)^math[ \t]*=[ \t]*false[ \t]*$", "math = true", fm, count=1)
    return "+++" + fm + "+++" + body


def insert_into_skill(sid, chunk, ch, has_math=False):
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
    open(path, "w", encoding="utf-8").write(bump_front_matter(t, enable_math=has_math))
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


def update_course_map():
    t = open(COURSE, encoding="utf-8").read()
    by_ch = {ch: sids for _, ch, _, _, sids in CHAPTERS}
    cname_by_ch = {ch: name for _, ch, name, _, _ in CHAPTERS}
    lines = []
    hit = 0
    for line in t.splitlines():
        m = re.match(r"^\| 动手学自然语言处理 \| (\d+) \| .*? \| .*? \|$", line)
        if m:
            ch = int(m.group(1))
            ids = "; ".join(f"`{s}`" for s in by_ch.get(ch, []))
            lines.append(f"| 动手学自然语言处理 | {ch} | {cname_by_ch.get(ch, '')} | {ids} |")
            hit += 1
        else:
            lines.append(line)
    if hit:
        open(COURSE, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return hit


def ensure_resource():
    t = open(RESOURCES, encoding="utf-8").read()
    if re.search(r"^\| hnlp \|", t, re.M):
        return False
    row = ("| hnlp | 动手学自然语言处理 | 课程 | " + OFFICIAL + " "
           "| 伯禹《动手学自然语言处理》官方教程：文本规范化/表示/分类/聚类/语言模型/序列到序列/预训练语言模型/序列标注/句法与语义篇章分析的完整中文教材 "
           "| tokenization;embedding;nlp-cls;ml-cluster;lm-objective;dl-rnn;mt;transformer;hf-stack;ner;syn-parse;coref |")
    anchor = "| hcv |"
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
    print(f"{'[预览] ' if preview else ''}动手学自然语言处理迁移 - {len(CHAPTERS)}章")
    if not preview:
        print(f"  清除旧块：{purge_old_blocks()} 个技能文件")
    added = 0
    for name, ch, cname, main_sid, _ in CHAPTERS:
        src = find_src(name)
        if not src:
            print(f"  [{ch:>2}] 源文件不存在: {name}")
            continue
        body = notebook_to_md(src)
        has_math = bool(re.search(r'\$|\\\(|\\\[', body))
        print(f"  [{ch:>2}] {cname:<8} -> `{main_sid:<12}` {len(body):>6}字 "
              f"{'[公式]' if has_math else ''}")
        if not preview and insert_into_skill(main_sid, block(ch, cname, body), ch, has_math):
            added += 1
    if not preview:
        hit = update_course_map()
        new_res = ensure_resource()
        print(f"\n落盘完成：新增正文块 {added} 处，课程映射 {hit} 章，资源导航新增 {int(new_res)} 条")
    else:
        print("\n预览完成，未改动任何文件")


if __name__ == "__main__":
    main()
