#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""清除旧脚本塞进通用技能文档里的「吴恩达机器学习 · 」按章正文节。

原因：吴恩达原文现已按小节 1:1 迁入 183 个 wu-* 专属技能点，
旧块是「按章套通用技能」的产物（多课混套、映射不准的乱源），删除以消除重复。
只删 ml-books:start/end 标记块内、以 `## 吴恩达机器学习 · ` 开头的节及正文；
同块内的西瓜书节、其它正文、推荐资源节全部保留。

幂等：无吴恩达节时原样不动。
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILLS = os.path.join(ROOT, "sources", "content", "skills")
MARK_S = "<!-- course-full-migration:ml-books:start -->"
MARK_E = "<!-- course-full-migration:ml-books:end -->"
WU_HEAD = re.compile(r"^##\s+吴恩达机器学习\s*·")


def clean(text):
    if MARK_S not in text or MARK_E not in text:
        return text, 0
    a = text.index(MARK_S)
    b = text.index(MARK_E) + len(MARK_E)
    block = text[a:b]
    lines = block.splitlines()
    # 按 ## 一级节切分
    units = []          # (is_wu, lines)
    cur, is_wu = [], False
    for ln in lines:
        if ln.startswith("## "):
            if cur:
                units.append((is_wu, cur))
            cur, is_wu = [ln], bool(WU_HEAD.match(ln))
        else:
            cur.append(ln)
    if cur:
        units.append((is_wu, cur))
    kept = [u for flag, u in units if not flag]
    removed = sum(1 for flag, _ in units if flag)
    # 重建标记块
    tail_marker = text[b:]
    new_block = "\n".join("\n".join(u) for u in kept)
    return text[:a] + new_block + tail_marker, removed


def main():
    total_files = total_secs = 0
    for fn in sorted(os.listdir(SKILLS)):
        if not fn.endswith(".md"):
            continue
        p = os.path.join(SKILLS, fn)
        t = open(p, encoding="utf-8").read()
        nt, n = clean(t)
        if n:
            open(p, "w", encoding="utf-8").write(nt)
            total_files += 1
            total_secs += n
            print(f"[clean] {fn:<20} 删除 {n} 个吴恩达旧节")
    print(f"\n完成：{total_files} 个文档，共删除 {total_secs} 个吴恩达旧正文节")


if __name__ == "__main__":
    main()
