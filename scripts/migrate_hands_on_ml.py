#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1:1 迁移《动手学机器学习》(Hands-on-ML) 15 章 ipynb 正文到技能文档。
保留每章全部代码 cell 与中文注释（1:1）；运行输出仅过滤纯噪音
（tqdm 进度条 / pip 安装日志 / UserWarning 堆栈 / <Figure> 图像对象占位），
有信息量的输出（精度、结果、数据维度等）原样保留。图片是运行产物，不迁入正文。
按 course_chapters.md 的「动手学机器学习」映射把章聚合到技能点。
幂等：用 start/end 不可见注释包裹整节，重复运行覆盖该节。
标题用章名（讲义自带目录名），不注入任何自述声明/署名/迁移标注。
用法：
  python3 scripts/migrate_hands_on_ml.py --preview <sid>
  python3 scripts/migrate_hands_on_ml.py --only <sid>
  python3 scripts/migrate_hands_on_ml.py
"""
import os, re, json, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COURSE = "/Users/shengdaolin/Techs/AI Basics/动手学机器学习/Hands-on-ML"
SKILLS = os.path.join(ROOT, "sources/content/skills")
CHAPTERS_SRC = os.path.join(ROOT, "sources/course_chapters.md")
MARK_S = "<!-- course-full-migration:hands-on-ml:start -->"
MARK_E = "<!-- course-full-migration:hands-on-ml:end -->"

# 章名（用于正文标题，取自课程目录名）
CH_NAME = {
    3: "k 近邻算法", 4: "线性回归", 6: "逻辑斯谛回归", 7: "双线性模型",
    8: "神经网络与多层感知机", 9: "卷积神经网络", 10: "循环神经网络",
    11: "支持向量机", 12: "决策树", 13: "集成学习与梯度提升决策树",
    14: "k 均值聚类", 15: "主成分分析", 16: "概率图模型", 17: "EM 算法",
    18: "自动编码器",
}

# 注意：中文标题后不能用 \b（中文非单词字符，词边界不成立），用行尾/换行锚定
RES_HEADS = re.compile(
    r'^##\s+(推荐学习资源|推荐资源|参考资料|推荐阅读|公开资源|参考文献|关联技能点|相关技能)\s*$',
    re.M)
EMBODY_MARK = "<!-- course-full-migration:foundation-of-embodied-ai -->"

# 噪音行：tqdm 进度条 / pip 日志 / UserWarning / 图像对象占位 / 反斜杠续行
NOISE = [
    re.compile(r'█'), re.compile(r'\bit/s\b'), re.compile(r'\[\d+:\d+<'),
    re.compile(r'Requirement already satisfied'), re.compile(r'Collecting '),
    re.compile(r'Downloading '), re.compile(r'Successfully installed'),
    re.compile(r'UserWarning'), re.compile(r'warnings\.warn'),
    re.compile(r'^\s*F:\\'), re.compile(r'^\s*f:\\'),
    re.compile(r'^<Figure size'), re.compile(r'^\s*<Figure'),
]


def load_map():
    """从 course_chapters.md 解析 章->技能点列表。"""
    by_ch = {}
    for ln in open(CHAPTERS_SRC, encoding='utf-8'):
        if not ln.startswith('| 动手学机器学习'):
            continue
        cols = [c.strip() for c in ln.strip().strip('|').split('|')]
        ch = int(cols[1])
        sids = re.findall(r'`([^`]+)`', cols[3])
        by_ch.setdefault(ch, sids)
    return by_ch


def find_nb(ch):
    """按章号定位 ipynb（os.walk 绕过中文 glob 问题）。"""
    for dp, dn, fn in os.walk(COURSE):
        if '.ipynb_checkpoints' in dp or '.git' in dp:
            continue
        base = os.path.basename(dp)
        m = re.match(r'第%d章' % ch, base)
        if m:
            for f in fn:
                if f.endswith('.ipynb'):
                    return os.path.join(dp, f)
    return None


def clean_stream(text):
    """保留有信息量的运行输出，滤掉噪音行。"""
    out = []
    for ln in text.splitlines():
        if any(p.search(ln) for p in NOISE):
            continue
        # 进度条续行常见的裸 \r 残留
        if '\r' in ln:
            ln = ln.replace('\r', '')
        out.append(ln)
    # 去掉首尾空行
    while out and not out[0].strip():
        out.pop(0)
    while out and not out[-1].strip():
        out.pop()
    return '\n'.join(out).strip()


def nb_to_md(path, ch):
    """把一章 ipynb 转成 markdown 正文（代码 1:1；输出滤噪音）。"""
    d = json.load(open(path, encoding='utf-8'))
    blocks = [f"## 第{ch}章 {CH_NAME.get(ch, '')}", ""]
    kept_out = 0
    for c in d.get('cells', []):
        if c.get('cell_type') != 'code':
            continue
        src = ''.join(c.get('source', [])).rstrip('\n')
        if not src.strip():
            continue
        blocks += ["```python", src, "```", ""]
        for o in c.get('outputs', []):
            ot = o.get('output_type', '')
            txt = ''
            if ot == 'stream':
                txt = clean_stream(''.join(o.get('text', [])))
            elif ot in ('execute_result', 'display_data'):
                tp = o.get('data', {}).get('text/plain', [])
                if tp:
                    txt = clean_stream(''.join(tp))
            if txt:
                blocks += ["```text", txt, "```", ""]
                kept_out += 1
    return '\n'.join(blocks).rstrip() + '\n', kept_out


def build_section(sid, by_ch):
    """把映射到该技能点的所有章拼成一节。"""
    chs = sorted(ch for ch, sids in by_ch.items() if sid in sids)
    if not chs:
        return None, []
    parts, kept = [], []
    for ch in chs:
        p = find_nb(ch)
        if not p:
            return None, [f"第{ch}章 ipynb 未找到"]
        md, k = nb_to_md(p, ch)
        for bad in ('/Users/shengdaolin', '/Users/', 'shengdaolin', 'Techs/'):
            if bad in md:
                return None, [f"第{ch}章检测到本地痕迹 {bad}，拒绝迁移"]
        parts.append(md)
        kept.append(f"第{ch}章({k}处输出)")
    sec = MARK_S + "\n" + "\n".join(parts) + "\n" + MARK_E + "\n"
    return sec, kept


def apply(sid, sec):
    p = os.path.join(SKILLS, sid + '.md')
    if not os.path.exists(p):
        return False, "技能文档不存在"
    t = open(p, encoding='utf-8').read()
    # 幂等：先移除已存在的旧节（含其后空行），再按正确位置重插，便于纠偏
    if MARK_S in t and MARK_E in t:
        a = t.index(MARK_S)
        b = t.index(MARK_E) + len(MARK_E)
        while b < len(t) and t[b] == '\n':
            b += 1
        t = t[:a] + t[b:]
    # 插入点：资源节之前；无资源节但有具身迁移节则插在其前；否则文末
    m = RES_HEADS.search(t)
    if m:
        ins = m.start()
    elif EMBODY_MARK in t:
        ins = t.index(EMBODY_MARK)
    else:
        ins = len(t)
    new = t[:ins] + sec + '\n' + t[ins:]
    new = re.sub(r'(?m)^version = \d+',
                 lambda mm: f"version = {int(mm.group().split('=')[1]) + 1}", new, count=1)
    new = re.sub(r'(?m)^updated = "[^"]+"', 'updated = "2026-12-13"', new, count=1)
    open(p, 'w', encoding='utf-8').write(new)
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', help='预览某技能点的迁移节')
    ap.add_argument('--only', help='只处理某技能点')
    args = ap.parse_args()
    by_ch = load_map()
    sids = sorted({s for ss in by_ch.values() for s in ss})
    if args.preview:
        sec, msg = build_section(args.preview, by_ch)
        print('\n'.join(msg) if sec is None else sec)
        return
    ok = fail = 0
    for sid in sids:
        if args.only and sid != args.only:
            continue
        sec, msg = build_section(sid, by_ch)
        if sec is None:
            print(f"[skip] {sid}: {msg}"); fail += 1; continue
        done, err = apply(sid, sec)
        chs = sorted(ch for ch, ss in by_ch.items() if sid in ss)
        print(f"[{'ok' if done else 'fail'}] {sid:<14} 章{chs} {'; '.join(msg)}")
        ok += done; fail += (not done)
    print(f"\n完成：迁移 {ok} 个技能点，失败/跳过 {fail} 个")


if __name__ == '__main__':
    main()
