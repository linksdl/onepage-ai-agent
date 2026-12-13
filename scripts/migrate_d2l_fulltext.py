#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《动手学深度学习》（d2l）章节正文 1:1 完整迁移到技能文档。

保留章节全部内容：公式块、表格、代码块（含多框架 tab 代码）、推导、练习、讨论链接。
仅做结构适配（去锚点标签 / 图片改为公开站地址 / 代码围栏规范化 / 标题降级），不改正文一个字。
幂等：按 <!-- course-full-migration:d2l:<章节键> --> 标记整节替换。
用法：
  python3 scripts/migrate_d2l_fulltext.py --preview <章节键>
  python3 scripts/migrate_d2l_fulltext.py --only <章节键>
  python3 scripts/migrate_d2l_fulltext.py            # 只迁移 PLAN 中尚未迁移的章节
"""
import os, re, argparse, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D2L = "/Users/shengdaolin/Techs/AI Basics/Dive_Into_Deep_Learning-Pytorch/Version2/d2l-zh-master/d2l-zh-master"
SKILLS = os.path.join(ROOT, "sources/content/skills")
IMG_URL = "https://zh.d2l.ai/img/"
RES_HEADS = re.compile(r'(?m)^##\s+(推荐学习资源|推荐资源|参考资料|推荐阅读|公开资源|参考文献)\b')

# (章节键, 相对路径, 技能 id)
PLAN = [
    ("ndarray", "chapter_preliminaries/ndarray.md", "numpy"),
    ("pandas", "chapter_preliminaries/pandas.md", "pandas"),
    ("calculus", "chapter_preliminaries/calculus.md", "math-calc"),
    ("autograd", "chapter_preliminaries/autograd.md", "pt-autograd"),
    ("probability", "chapter_preliminaries/probability.md", "math-prob"),
    ("model-construction", "chapter_deep-learning-computation/model-construction.md", "pytorch"),
    ("read-write", "chapter_deep-learning-computation/read-write.md", "pytorch"),
    ("image-classification-dataset", "chapter_linear-networks/image-classification-dataset.md", "pt-data"),
    ("batch-norm", "chapter_convolutional-modern/batch-norm.md", "norm"),
    ("resnet", "chapter_convolutional-modern/resnet.md", "residual"),
]


def mark_of(key):
    return f"<!-- course-full-migration:d2l:{key} -->"


def adapt(raw):
    """结构适配：锚点标签 / 图片地址 / tab 指令 / 代码围栏 / 标题降级。正文一字不改。"""
    out, in_code = [], False
    for ln in raw.splitlines():
        s = ln.strip()
        if not in_code and re.match(r'^:{1,2}(label|eqlabel|cite):', s):
            continue                                      # 内部锚点，无正文含义
        m = re.match(r'^```{[^}]*\.(\w+)[^}]*}\s*$', s)   # ```{.python .input} → ```python
        if m:
            out.append('```' + m.group(1)); in_code = True; continue
        if s.startswith('```') or s.startswith('~~~'):
            in_code = not in_code
            out.append(ln); continue
        if in_code:
            out.append(ln); continue
        # 图片：相对路径 → 公开站地址；去掉 d2l 专属宽度指令
        ln = re.sub(r'(\]\()\.\./img/', lambda mm: mm.group(1) + IMG_URL, ln)
        ln = re.sub(r'\s+:width:`[^`]*`\s*$', '', ln)
        m = re.match(r'^:begin_tab:`([a-z, ]+)`\s*$', s)   # 多框架 tab → 可见的框架标识
        if m:
            out.append(f"**〔{m.group(1).strip()}〕**"); continue
        if s == ':end_tab:':
            continue
        if re.match(r'^#\s', ln):                         # 章节一级标题 → 节标题已表达
            continue
        m = re.match(r'^(#{2,5})(\s)', ln)
        if m:
            ln = '#' * (len(m.group(1)) + 1) + m.group(2) + ln[m.end():]
        out.append(ln)
    t = '\n'.join(out)
    t = re.sub(r'\n{3,}', '\n\n', t).strip()
    return t


def migrate(key, rel):
    p = os.path.join(D2L, rel)
    if not os.path.exists(p):
        return None, "章节文件不存在"
    raw = open(p, encoding='utf-8').read()
    mt = re.search(r'(?m)^#\s+(.+?)\s*$', raw)
    title = mt.group(1).strip() if mt else key
    t = adapt(raw)
    for bad in ('/Users/', 'shengdaolin', 'Techs/', '../img/', ':begin_tab:', ':end_tab:', ':label:', '{.input}'):
        if bad in t:
            return None, f"结构适配残留 {bad}，拒绝迁移"
    return f"{mark_of(key)}\n## {title}\n\n{t}\n", None


def apply(sid, sec, key):
    p = os.path.join(SKILLS, sid + '.md')
    if not os.path.exists(p):
        return False, "技能文档不存在"
    t = open(p, encoding='utf-8').read()
    start = t.find(mark_of(key))
    if start >= 0:                                       # 幂等：替换本章节已有的整节
        nxt = re.compile(r'(?m)^<!-- course-full-migration:|^## ').search(t, start + len(mark_of(key)))
        end = nxt.start() if nxt else len(t)
        new = t[:start] + sec + '\n' + t[end:].lstrip('\n')
    else:
        m = RES_HEADS.search(t)
        if m:
            new = t[:m.start()] + sec + '\n' + t[m.start():]
        else:
            new = t.rstrip('\n') + '\n\n' + sec
    new = re.sub(r'(?m)^version = \d+',
                 lambda mm: f"version = {int(mm.group().split('=')[1]) + 1}", new, count=1)
    today = datetime.date.today().isoformat()
    new = re.sub(r'(?m)^updated = "[^"]+"', f'updated = "{today}"', new, count=1)
    open(p, 'w', encoding='utf-8').write(new)
    return True, f"{len(sec)}字符"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', help='预览某章节适配后的正文')
    ap.add_argument('--only', help='只处理某章节键')
    args = ap.parse_args()
    ok = skip = fail = 0
    for key, rel, sid in PLAN:
        if (args.preview or args.only) and key not in (args.preview, args.only):
            continue
        sec, err = migrate(key, rel)
        if err:
            print(f"[fail] {key}: {err}"); fail += 1; continue
        if args.preview:
            print(sec); return
        done, msg = apply(sid, sec, key)
        print(f"[{'ok' if done else 'fail'}] {key:<28} → {sid:<12} {msg}")
        ok += done; fail += (not done)
    print(f"\n完成：迁移 {ok} 节，失败 {fail} 节")


if __name__ == '__main__':
    main()
