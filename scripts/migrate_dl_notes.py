#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《深度学习：原理与代码实现》（MingchaoZhu/DeepLearning，MIT 许可；基于花书重述并配 numpy 复现）
各章 PDF 文本 1:1 抽取迁入技能文档，并附本地 code/chapterN.py 源码。

PDF 文本抽取的结构适配（正文一字不改）：
- NFKC 归一化（康熙部首 → 标准汉字）；去掉每页页眉（页码 + "深度学习:章名 朱明超"）与首页作者/邮箱/Github 行；
- 编号标题（"2.1 梯度下降法"）→ 三级标题；"[N]: ..." 代码单元格 → python 代码块（PDF 抽取丢失缩进，按原样保留）；
- 公式为 PDF 线性化文本（如 "A⊤A"），按原样保留。
幂等：按 <!-- course-full-migration:dl-notes:ch<N> --> / ch<N>-code 标记整节替换。
"""
import os, re, sys, glob, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from migrate_d2l_fulltext import apply  # noqa: E402
from pypdf import PdfReader  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "/Users/shengdaolin/Techs/AI Basics/DeepLearning-master"
BOOK = "《深度学习：原理与代码实现》"

# (章号, 章名, 技能 id)
PLAN = [
    (2, "线性代数", "math-linear"), (3, "概率与信息论", "math-info"), (4, "数值计算", "dl-num"),
    (5, "机器学习基础", "ml-basics"), (6, "深度前馈网络", "nn-basic"), (7, "深度学习中的正则化", "dl-train"),
    (8, "深度模型中的优化", "dl-opt"), (9, "卷积网络", "dl-cnn"), (11, "实践方法论", "tuning"),
]
HEAD = re.compile(r'^(\d+(?:\.\d+)*)\s+(\S.*)$')
CELL = re.compile(r'^\[\d+\]:\s?(.*)$')
HDR = re.compile(r'^深度学习[:：].*朱明超$')


def is_prose(ln):
    s = ln.strip()
    return bool(re.match(r'^[\u4e00-\u9fff（(]', s)) and len(s) >= 8 and re.search(r'[。，；：！？]', s) and not re.search(r'[=\[\]{}]', s)


def extract(pdf):
    lines = []
    r = PdfReader(pdf)                                     # 传路径：pypdf 自行持有文件句柄
    for pg in r.pages:
        lines += unicodedata.normalize('NFKC', pg.extract_text() or '').split('\n')
    out = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if HDR.match(ln):                                   # 页眉；其前一行是页码
            if out and re.match(r'^\d+$', out[-1].strip()):
                out.pop()
            i += 1; continue
        if i < 4 and (ln.strip() in ('朱明超',) or ln.startswith('Email:') or ln.startswith('Github:') or ln.startswith('github.com')):
            i += 1; continue
        m = CELL.match(ln)
        if m:                                               # 代码单元格：直到下一个单元格/标题/页眉/正文行
            cell = [m.group(1)]
            i += 1
            while i < len(lines):
                nx = lines[i]
                if CELL.match(nx) or HEAD.match(nx) or HDR.match(nx) or is_prose(nx):
                    break
                cell.append(nx)
                i += 1
            while cell and not cell[-1].strip():
                cell.pop()
            out += ['```python', '\n'.join(cell), '```', '']
            continue
        m = HEAD.match(ln)
        if m and not re.match(r'^\d+\.$', ln.strip()) and not CELL.match(ln) and not re.search(r'[=\[\]]', ln) and len(ln) < 40:
            lvl = m.group(1).count('.') + 3                 # "2" → ###，"2.1" → ####
            out += ['#' * lvl + f" {m.group(1)} {m.group(2)}", '']
            i += 1; continue
        if ln.strip() and re.match(r'^\d+$', ln.strip()) and i + 1 < len(lines) and HDR.match(lines[i + 1]):
            i += 1; continue                                # 页眉前的页码
        out.append(ln)
        i += 1
    t = '\n'.join(out)
    t = re.sub(r'\n{3,}', '\n\n', t).strip()
    return t


def main():
    ok = fail = 0
    for n, name, sid in PLAN:
        pdf = os.path.join(SRC, f"{n} {name}.pdf")
        if not os.path.exists(pdf):
            print(f"[fail] ch{n}: PDF 不存在"); fail += 1; continue
        t = extract(pdf)
        if t.split('\n', 1)[0].strip() == name:               # 首页章名与节标题重复
            t = t.split('\n', 1)[1].lstrip('\n')
        if not t or len(t) < 500:
            print(f"[fail] ch{n}: 抽取过短"); fail += 1; continue
        sec = f"<!-- course-full-migration:dl-notes:ch{n} -->\n## {BOOK} · 第{n}章 {name}\n\n{t}\n"
        done, msg = apply(sid, sec, f"ch{n}", course="dl-notes")
        print(f"[{'ok' if done else 'fail'}] ch{n:<2} {name:<10} → {sid:<12} {msg}")
        ok += done; fail += (not done)
        code = next((c for c in (os.path.join(SRC, 'code', f'chapter{n}.py'), os.path.join(SRC, 'code', f'chapter {n}.py')) if os.path.exists(c)), None)
        if code:
            with open(code, encoding='utf-8', errors='replace') as f:
                c = f.read().rstrip('\n')
            if '/Users/' not in c:
                sec2 = f"<!-- course-full-migration:dl-notes:ch{n}-code -->\n## {BOOK} · 第{n}章 {name} · 配套源码 `code/{os.path.basename(code)}`\n\n```python\n{c}\n```\n"
                apply(sid, sec2, f"ch{n}-code", course="dl-notes")
    print(f"\n完成：迁移 {ok} 章，失败 {fail} 章")


if __name__ == '__main__':
    main()
