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


# 公开站（zh.d2l.ai）已下线的图：改用站内静态副本（随正文一起部署到 site/static/img/d2l/）
IMG_FALLBACK = {
    "blocks.svg", "cat-dog-pixels.png", "residual-block.svg", "resnet-block.svg", "resnet18.svg",
}
CITE_RE = re.compile(r':cite:`([A-Za-z0-9.]+?)(?:\*\d*)?`')


def _cite(mm):
    """文献引用键 He.Zhang.Ren.ea.2016 → He 等（2016）。"""
    parts = mm.group(1).split('.')
    year = parts[-1] if re.match(r'\d{4}', parts[-1]) else ''
    who = parts[0] + (' 等' if len(parts) > 2 else '')
    return f"{who}（{year}）" if year else who


def adapt(raw):
    """结构适配：锚点标签 / 图片地址 / tab 指令 / 交叉引用 / 代码围栏 / 标题降级。正文一字不改。"""
    out, in_code = [], False
    for ln in raw.splitlines():
        s = ln.strip()
        if in_code:
            out.append(ln)
            if s.startswith('```') or s.startswith('~~~'):
                in_code = False
            continue
        if re.match(r'^:{1,2}(label|eqlabel):', s):
            continue                                      # 内部锚点，无正文含义
        m = re.match(r'^(`{3,}|~{3,})\s*\{(.*)\}\s*$', s)   # ```{.python .input} → ```python
        if m:
            langs = [c[1:] for c in m.group(2).split() if c.startswith('.') and c[1:] not in ('input', 'numberLines')]
            out.append(m.group(1)[0] * 3 + (langs[0] if langs else 'python')); in_code = True; continue
        if s.startswith('```') or s.startswith('~~~'):
            in_code = True
            out.append(ln); continue
        # 图片：公开站地址；公开站已下线的图用站内静态副本；去掉宽度指令
        def _img(mm):
            name = mm.group(2)
            url = f"/img/d2l/{name}" if name in IMG_FALLBACK else IMG_URL + name
            return mm.group(1) + url
        ln = re.sub(r'(\]\()\.\./img/([^)\s]+)', _img, ln)
        ln = re.sub(r'\s+:width:`[^`]*`\s*$', '', ln)
        m = re.match(r'^:begin_tab:`([a-z, ]+)`\s*$', s)   # 多框架 tab → 可见的框架标识
        if m:
            out.append(f"**〔{m.group(1).strip()}〕**"); continue
        if s == ':end_tab:':
            continue
        # 交叉引用：图/表/公式指向本页对象；章节引用指向本教材其它章节
        ln = re.sub(r':eqref:`[^`]*`', '上式', ln)
        ln = re.sub(r':numref:`eq_[-\w]+`', '上式', ln)
        ln = re.sub(r':numref:`(?:fig|tab)_[-\w]+`', '下图', ln)
        ln = re.sub(r':numref:`(?:sec|subsec|chap)_[-\w]+`', '相关章节', ln)
        ln = re.sub(r':numref:`[-\w]+`', '下图', ln)
        ln = CITE_RE.sub(_cite, ln)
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
    for bad in ('/Users/', 'shengdaolin', 'Techs/', '../img/', ':begin_tab:', ':end_tab:', ':label:', '{.input}', ':numref:', ':cite:', '../img/'):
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
        head_end = t.index('\n', start) + 1          # 跳过本节自己的节标题行
        nxt = re.compile(r'(?m)^<!-- course-full-migration:|^## ').search(t, t.index('\n', head_end) + 1)
        end = nxt.start() if nxt else len(t)
        new = t[:start] + sec + '\n' + t[end:]
    else:
        m = RES_HEADS.search(t)
        if m:
            new = t[:m.start()] + sec + '\n' + t[m.start():]
        else:
            new = t.rstrip('\n') + '\n\n' + sec
    if new == t:                                         # 内容未变：不动版本号
        return True, "内容一致，跳过"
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
