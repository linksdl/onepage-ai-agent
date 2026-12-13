#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sutton & Barto《Reinforcement Learning: An Introduction》2nd ed.（RL Books/RLbook2020.pdf，CC BY-NC-ND 2.0）
全书正文 1:1 抽取迁入技能文档（英文原文，17 章）。

PDF 文本抽取的结构适配（正文一字不改）：
- 数学字体自定义字形映射回标准字符（⇡→π、\\x00→γ、↵→ff、⇤→∗、⇢→⊂、⇥→×、⌧→τ、✓→θ、\\x04→ε 等）；
- 去掉每页页眉（"4.2. Policy Improvement 79" / "78 Chapter 4: ..."）；去掉图表内部由控制字符组成的噪声行；
- 编号标题（"3.1 The Agent–Environment Interface"）→ 三级/四级标题；公式为 PDF 线性化文本，按原样保留。
幂等：按 <!-- course-full-migration:rl-book:ch<N> --> 标记整节替换。
"""
import os, re, sys, logging, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from migrate_d2l_fulltext import apply  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF = "/Users/shengdaolin/Techs/RL Books/RLbook2020.pdf"
CACHE = "/tmp/iv/rl_pages.txt"
SEP = '\n\x00PAGE\x00\n'

# (章号, 技能 id)
PLAN = [(1, "rl-mdp"), (2, "bandit"), (3, "rl-mdp"), (4, "dp-rl"), (5, "mc-td"), (6, "mc-td"), (7, "mc-td"),
        (8, "model-rl"), (9, "dqn"), (10, "dqn"), (11, "dqn"), (12, "mc-td"), (13, "rl-pg"), (14, "rl-mdp"),
        (15, "rl-mdp"), (16, "model-rl"), (17, "sparse-reward")]

TITLES = {1: "Introduction", 2: "Multi-armed Bandits", 3: "Finite Markov Decision Processes", 4: "Dynamic Programming",
          5: "Monte Carlo Methods", 6: "Temporal-Difference Learning", 7: "n-step Bootstrapping",
          8: "Planning and Learning with Tabular Methods", 9: "On-policy Prediction with Approximation",
          10: "On-policy Control with Approximation", 11: "*Off-policy Methods with Approximation", 12: "Eligibility Traces",
          13: "Policy Gradient Methods", 14: "Psychology", 15: "Neuroscience", 16: "Applications and Case Studies", 17: "Frontiers"}
GLYPH = {'\x00': 'γ', '↵': 'ff', '⇡': 'π', '⇤': '∗', '⇢': '⊂', '⇥': '×', '⇣': '(', '⌘': ')', '⇧': 'Π', '⌧': 'τ',
         '✓': 'θ', 'ð': '(', 'Þ': ')', '\x04': 'ε', '\uf8ff': '[', '⇠': '∼', 'ˆ': '^'}
HEAD = re.compile(r'^(\d+\.\d+(?:\.\d+)?)\s+([A-Z*].{2,70})$')
PAGEHEAD = re.compile(r'^(?:\d+\.\d+\.?\s+.{1,70}\s\d+|\d+\s+Chapter \d+:.{0,70})$')
CTRL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')


def pages():
    if os.path.exists(CACHE):
        with open(CACHE, encoding='utf-8') as f:
            return f.read().split(SEP)
    logging.disable(logging.CRITICAL)
    from pypdf import PdfReader
    r = PdfReader(PDF)
    ps = [unicodedata.normalize('NFKC', p.extract_text() or '') for p in r.pages]
    with open(CACHE, 'w', encoding='utf-8') as f:
        f.write(SEP.join(ps))
    return ps


def chapter_ranges(ps):
    starts = {}
    for i, p in enumerate(ps):
        m = re.match(r'^Chapter (\d+)\s*$', p.split('\n', 1)[0])
        if m and int(m.group(1)) not in starts:
            starts[int(m.group(1))] = i
    end = next((i for i, p in enumerate(ps) if i > max(starts) and re.search(r'(?m)^References\s*$', p)), len(ps))
    out = {}
    for n, i in starts.items():
        out[n] = (i, starts.get(n + 1, end))
    return out


def extract(ps, a, b):
    first = ps[a]
    lines = first.split('\n')[2:]                                  # 跳过 "Chapter N" 与章标题行
    for p in ps[a + 1:b]:
        ls = p.split('\n')
        if ls and PAGEHEAD.match(ls[0].strip()):
            ls = ls[1:]
        lines += ls
    out = []
    for ln in lines:
        for k, v in GLYPH.items():
            ln = ln.replace(k, v)
        if CTRL.search(ln) and len(CTRL.sub('', ln).strip()) < len(ln.strip()) * 0.5:
            continue                                               # 图表内部的控制字符噪声
        ln = CTRL.sub('', ln)
        m = HEAD.match(ln.strip())
        if m:
            lvl = m.group(1).count('.') + 3
            out += ['#' * lvl + f" {m.group(1)} {m.group(2)}", '']
            continue
        out.append(ln)
    t = '\n'.join(out)
    t = re.sub(r'\n{3,}', '\n\n', t).strip()
    return t


def main():
    ps = pages()
    rng = chapter_ranges(ps)
    ok = fail = 0
    for n, sid in PLAN:
        if n not in rng:
            print(f"[fail] ch{n}: 未找到章起点"); fail += 1; continue
        a, b = rng[n]
        title = TITLES[n]
        t = extract(ps, a, b)
        if len(t) < 2000:
            print(f"[fail] ch{n}: 抽取过短 {len(t)}"); fail += 1; continue
        sec = f"<!-- course-full-migration:rl-book:ch{n} -->\n## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter {n} {title}\n\n{t}\n"
        done, msg = apply(sid, sec, f"ch{n}", course="rl-book")
        print(f"[{'ok' if done else 'fail'}] ch{n:<2} {title:<42} → {sid:<12} {msg}")
        ok += done; fail += (not done)
    print(f"\n完成：迁移 {ok} 章，失败 {fail} 章")


if __name__ == '__main__':
    main()
