#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《动手学数据结构与算法》随书代码清单 1:1 迁入技能文档。

本地知识库中这门课只有随书代码仓库（Hands-on-DS/textcode/chapter1~11，即书中全部代码清单），
没有教材正文。按「代码全保留」原则，每章代码清单整章作为一个正文块，落到该章在
sources/course_chapters.md 中映射的首个技能点。文件内容一字不改，仅按「头文件 → 实现 → 测试程序」排序。
幂等：按 <!-- course-full-migration:hods-code:ch<N> --> 标记整节替换。
"""
import os, re, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from migrate_d2l_fulltext import apply, RES_HEADS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "/Users/shengdaolin/Techs/AI Basics/动手学数据结构与算法/Hands-on-DS/textcode"
COURSE = "动手学数据结构与算法"


def chapters():
    """从课程章节映射表读取 (章号, 章名, 首个技能 id)。"""
    out = []
    with open(os.path.join(ROOT, "sources/course_chapters.md"), encoding="utf-8") as f:
        for ln in f:
            m = re.match(r"\|\s*动手学数据结构与算法\s*\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*`([a-z0-9-]+)`", ln)
            if m:
                out.append((int(m.group(1)), m.group(2), m.group(3)))
    return out


def order(p):
    b = os.path.basename(p)
    return (0 if b.endswith(".h") else 1 if b.endswith(".cpp") and "Test" not in b else 2, b.lower())


def build(n, name):
    d = os.path.join(SRC, f"chapter{n}")
    files = sorted([p for p in glob.glob(os.path.join(d, "**", "*"), recursive=True)
                    if os.path.isfile(p) and not p.endswith("CMakeLists.txt")], key=order)
    if not files:
        return None, "章节目录为空"
    parts = [f"<!-- course-full-migration:hods-code:ch{n} -->", f"## {COURSE} · 第{n}章 {name} · 代码清单", ""]
    for p in files:
        with open(p, encoding="utf-8", errors="replace") as f:
            code = f.read().rstrip("\n")
        if "/Users/" in code or "shengdaolin" in code:
            return None, f"{os.path.basename(p)} 含本机路径"
        parts += [f"### `{os.path.relpath(p, d)}`", "", "```cpp", code, "```", ""]
    return "\n".join(parts).rstrip("\n") + "\n", None


def main():
    ok = fail = 0
    for n, name, sid in chapters():
        sec, err = build(n, name)
        if err:
            print(f"[fail] ch{n}: {err}"); fail += 1; continue
        done, msg = apply(sid, sec, f"ch{n}", course="hods-code")
        print(f"[{'ok' if done else 'fail'}] ch{n:<2} {name:<14} → {sid:<14} {msg}")
        ok += done; fail += (not done)
    print(f"\n完成：迁移 {ok} 章，失败 {fail} 章")


if __name__ == "__main__":
    main()
