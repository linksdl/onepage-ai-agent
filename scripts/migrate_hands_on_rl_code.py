#!/usr/bin/env python3
"""将《动手学强化学习》官方仓 Hands-on-RL 的 20 章 notebook 代码整合进技能正文。

- 与 learn-lr-master 的讲解正文（hrl:lessonN）并存，用 hrl-code:lessonN 标记，幂等。
- 只收录 code cell 源码与残留 markdown 小标题；不收录执行输出（含图片）。
- 块插在对应讲解块之后，保持「讲解 → 官方代码」的章节内顺序。
"""
import glob
import json
import os
import re
import sys

from migrate_hands_on_rl import (CHAPTERS, IMG_RE, OFFICIAL_NOTEBOOKS, SKILLS,
                                 bump_front_matter)

SRC = "/Users/shengdaolin/Techs/AI Basics/动手学强化学习/Hands-on-RL"
CODE_MARK = "hrl-code"


def notebook_code_to_md(path: str) -> str:
    nb = json.load(open(path, encoding="utf-8"))
    parts = []
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", []) or [])
        if cell.get("cell_type") == "markdown":
            src = IMG_RE.sub("", src)
            out = []
            for ln in src.splitlines():
                if re.match(r"^#\s+", ln):
                    continue  # 顶层章标题由块标题承载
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
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(parts)).strip()


def block(ch: int, cname: str, body: str) -> str:
    tag = f"course-full-migration:{CODE_MARK}:lesson{ch}"
    return (f"\n\n<!-- {tag}:start -->\n\n"
            f"## 动手学强化学习 · 第{ch}章 {cname} · 代码\n\n"
            f"{body}\n\n"
            f"<!-- {tag}:end -->")


def insert_after_hrl_block(sid: str, ch: int, chunk: str) -> bool:
    path = f"{SKILLS}/{sid}.md"
    if not os.path.exists(path):
        print(f"  [警告] 技能文件不存在: {sid}")
        return False
    t = open(path, encoding="utf-8").read()
    tag = f"course-full-migration:{CODE_MARK}:lesson{ch}"
    if tag in t:
        return False
    end_tag = f"<!-- course-full-migration:hrl:lesson{ch}:end -->"
    idx = t.find(end_tag)
    if idx >= 0:
        pos = idx + len(end_tag)
        t = t[:pos] + chunk + t[pos:]
    else:
        m = re.search(r"^## 推荐学习资源\s*$", t, re.M)
        if m:
            t = t[:m.start()].rstrip() + chunk + "\n\n" + t[m.start():]
        else:
            t = t.rstrip() + "\n" + chunk + "\n"
    open(path, "w", encoding="utf-8").write(bump_front_matter(t))
    return True


def purge_old_blocks():
    pat = re.compile(
        r"\n*<!-- course-full-migration:" + CODE_MARK + r":lesson\d+:start -->"
        r".*?"
        r"<!-- course-full-migration:" + CODE_MARK + r":lesson\d+:end -->\n*", re.S)
    n = 0
    for path in glob.glob(f"{SKILLS}/*.md"):
        t = open(path, encoding="utf-8").read()
        if f"{CODE_MARK}:lesson" not in t:
            continue
        new = pat.sub("\n\n", t)
        if new != t:
            open(path, "w", encoding="utf-8").write(new)
            n += 1
    return n


def main():
    preview = "--preview" in sys.argv
    only = None
    for a in sys.argv[1:]:
        if a.startswith("--only-ch="):
            only = int(a.split("=", 1)[1])
    print(f"{'[预览] ' if preview else ''}Hands-on-RL 官方代码整合 - {len(CHAPTERS)}章")
    if not preview and not only:
        print(f"  清除旧块：{purge_old_blocks()} 个技能文件")
    added = 0
    for rel, ch, cname, main_sid, _ in CHAPTERS:
        if only and ch != only:
            continue
        src = os.path.join(SRC, OFFICIAL_NOTEBOOKS[ch])
        if not os.path.exists(src):
            print(f"  [{ch:>2}] 源文件不存在: {OFFICIAL_NOTEBOOKS[ch]}")
            continue
        body = notebook_code_to_md(src)
        print(f"  [{ch:>2}] {cname:<16} -> `{main_sid:<14}` {len(body):>6}字")
        if not preview and insert_after_hrl_block(main_sid, ch, block(ch, cname, body)):
            added += 1
    print(f"\n{'预览完成' if preview else '落盘完成'}：代码块 {added} 处")


if __name__ == "__main__":
    main()
