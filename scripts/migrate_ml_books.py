#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1:1 迁移《机器学习（西瓜书）》16 章 + 《吴恩达机器学习》13 篇讲义正文到技能文档。
西瓜书：## N.M 小节 + $$ 公式块，无图片 → 标题降级、公式/推导原样保留。
吴恩达：setext 标题 + 行内公式 + 独占行图片引用 → 标题转 ATX 并降级，
        删除纯图片行（本地相对路径网站不可访问）与 [TOC]，公式/正文原样保留。
按 course_chapters.md 的两门课映射把章聚合到技能点。
幂等：start/end 不可见注释包裹整节；已有节先移除再按正确位置重插。
标题用章名，不注入任何自述声明/署名/迁移标注。
用法：
  python3 scripts/migrate_ml_books.py --preview <sid>
  python3 scripts/migrate_ml_books.py --only <sid>
  python3 scripts/migrate_ml_books.py
"""
import os, re, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "/Users/shengdaolin/Techs/AI Basics/动手学机器学习"
XI = os.path.join(BASE, "机器学习（西瓜书）/pumpkin-book-master/docs")
WU = os.path.join(BASE, "机器学习-吴恩达/Coursera-ML-AndrewNg-Notes-master/markdown")
SKILLS = os.path.join(ROOT, "sources/content/skills")
CHAPTERS_SRC = os.path.join(ROOT, "sources/course_chapters.md")
MARK_S = "<!-- course-full-migration:ml-books:start -->"
MARK_E = "<!-- course-full-migration:ml-books:end -->"

XI_NAME, WU_NAME = "机器学习（西瓜书）", "吴恩达机器学习"

# 吴恩达章号 -> (文件, 章名)
WU_FILE = {
    1: ("week1.md", "第1周 单变量线性回归"),
    2: ("week2.md", "第2周 多变量线性回归与 Octave"),
    3: ("week3.md", "第3周 逻辑回归与正则化"),
    4: ("week4.md", "第4周 神经网络：表述"),
    5: ("week5.md", "第5周 神经网络的学习"),
    6: ("week6.md", "第6周 应用机器学习的建议"),
    7: ("week7.md", "第7周 支持向量机"),
    8: ("week8.md", "第8周 聚类与降维"),
    9: ("week9.md", "第9周 异常检测与推荐系统"),
    10: ("week10.md", "第10周 大规模机器学习"),
    11: ("1.CS229-LinearAlgebra.md", "CS229 线性代数复习"),
    12: ("2.CS229-Prob.md", "CS229 概率论复习"),
    13: ("math.md", "机器学习数学基础"),
}
XI_NAME_CH = {
    1: "绪论", 2: "模型评估与选择", 3: "线性模型", 4: "决策树", 5: "神经网络",
    6: "支持向量机", 7: "贝叶斯分类器", 8: "集成学习", 9: "聚类", 10: "降维与度量学习",
    11: "特征选择与稀疏学习", 12: "计算学习理论", 13: "半监督学习", 14: "概率图模型",
    15: "规则学习", 16: "强化学习",
}

# 中文标题后不能用 \b（中文非单词字符，词边界不成立），用行尾锚定
RES_HEADS = re.compile(
    r'^##\s+(推荐学习资源|推荐资源|参考资料|推荐阅读|公开资源|参考文献|关联技能点|相关技能)\s*$',
    re.M)
MARKS_OTHER = [
    "<!-- course-full-migration:foundation-of-embodied-ai -->",
    "<!-- course-full-migration:hands-on-ml:start -->",
]


def load_map():
    """-> list of (course, ch, title, [sids])"""
    rows = []
    body = open(CHAPTERS_SRC, encoding='utf-8').read()
    if "## 映射表" in body:
        body = body.split("## 映射表", 1)[1]
    for ln in body.splitlines():
        if not ln.startswith('|'):
            continue
        cols = [c.strip() for c in ln.strip().strip('|').split('|')]
        if len(cols) < 4 or cols[0] in (XI_NAME, WU_NAME):
            pass
        if len(cols) < 4 or cols[0] not in (XI_NAME, WU_NAME):
            continue
        sids = re.findall(r'`([^`]+)`', cols[3])
        rows.append((cols[0], int(cols[1]), cols[2], sids))
    return rows


def demote_md(t):
    """西瓜书：## 及更深标题降一级嵌入；代码块内 # 不动；去掉文章一级标题。"""
    out, in_code, fence = [], False, ''
    for ln in t.splitlines():
        m = re.match(r'^\s*(`{3,}|~{3,})', ln)
        if m:
            mk = m.group(1)[0]
            if not in_code:
                in_code, fence = True, mk
            elif mk == fence:
                in_code, fence = False, ''
            out.append(ln)
            continue
        if not in_code and not re.match(r'^#\s', ln):
            m = re.match(r'^(#{1,5})(\s)', ln)
            if m:
                ln = '#' * (len(m.group(1)) + 1) + m.group(2) + ln[m.end():]
        elif not in_code and re.match(r'^#\s', ln):
            continue
        out.append(ln)
    return '\n'.join(out)


def convert_wu(t):
    """吴恩达：setext 标题→ATX 并降级；删纯图片行与 [TOC]；正文/公式原样。"""
    lines = t.splitlines()
    out = []
    i = 0
    in_code = False
    while i < len(lines):
        ln = lines[i]
        if re.match(r'^\s*(```|~~~)', ln):
            in_code = not in_code
            out.append(ln); i += 1; continue
        if not in_code and i + 1 < len(lines) and re.match(r'^=+\s*$', lines[i + 1]):
            if re.match(r'^\s*typora-root-url\s*:', ln):
                i += 2; continue  # typora 配置被 setext 当作标题，整块跳过
            out.append('## ' + ln.strip()); i += 2; continue
        if not in_code and i + 1 < len(lines) and re.match(r'^-{3,}\s*$', lines[i + 1]):
            if re.match(r'^\s*typora-root-url\s*:', ln):
                i += 2; continue  # front matter 内的 typora 配置行 + 闭合 ---
            out.append('### ' + ln.strip()); i += 2; continue
        if not in_code:
            if ln.strip() == '[TOC]':
                i += 1; continue
            if re.match(r'^\s*#{0,6}\s*typora-root-url\s*:', ln):
                i += 1; continue  # typora 本地图片根路径配置，非讲义内容
            if re.match(r'^\s*---+\s*$', ln):
                i += 1; continue  # setext 残留分隔线
            if re.match(r'^\s*!\[[^\]]*\]\([^)]*\)\s*$', ln):
                i += 1; continue  # 独占行图片，本地路径网站不可访问
            # 图文混排：删掉行内图片引用，保留其周围正文
            if '![' in ln:
                ln = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', ln)
        out.append(ln)
        i += 1
    # 降级已有的 ### 小节 → ####（避免与转换出的 ### 冲突）
    final, in_code = [], False
    for ln in out:
        if re.match(r'^\s*(```|~~~)', ln):
            in_code = not in_code
            final.append(ln); continue
        if not in_code:
            m = re.match(r'^(#{2,4})(\s)', ln)
            if m:
                ln = '#' * (len(m.group(1)) + 1) + m.group(2) + ln[m.end():]
        final.append(ln)
    return '\n'.join(final)


def read_chapter(course, ch):
    if course == XI_NAME:
        p = os.path.join(XI, f"chapter{ch}/chapter{ch}.md")
        if not os.path.exists(p):
            return None, f"西瓜书 chapter{ch}.md 不存在"
        t = open(p, encoding='utf-8').read()
        return demote_md(t).strip(), None
    else:
        fn, name = WU_FILE[ch]
        p = os.path.join(WU, fn)
        if not os.path.exists(p):
            return None, f"吴恩达 {fn} 不存在"
        t = open(p, encoding='utf-8').read()
        return convert_wu(t).strip(), None


def build_section(sid, rows):
    mine = [r for r in rows if sid in r[3]]
    if not mine:
        return None, []
    parts, kept = [], []
    for course, ch, title, _ in mine:
        body, err = read_chapter(course, ch)
        if err:
            return None, [err]
        for bad in ('/Users/shengdaolin', '/Users/', 'shengdaolin', 'Techs/'):
            if bad in body:
                return None, [f"{course} 第{ch}章检测到本地痕迹 {bad}"]
        parts.append(f"## {course} · {title}\n\n{body}")
        kept.append(f"{course[:4]}第{ch}章")
    sec = MARK_S + "\n" + "\n\n".join(parts) + "\n" + MARK_E + "\n"
    return sec, kept


def apply(sid, sec):
    p = os.path.join(SKILLS, sid + '.md')
    if not os.path.exists(p):
        return False, "技能文档不存在"
    t = open(p, encoding='utf-8').read()
    if MARK_S in t and MARK_E in t:
        a = t.index(MARK_S)
        b = t.index(MARK_E) + len(MARK_E)
        while b < len(t) and t[b] == '\n':
            b += 1
        t = t[:a] + t[b:]
    m = RES_HEADS.search(t)
    if m:
        ins = m.start()
    else:
        ins = len(t)
        for mk in MARKS_OTHER:
            if mk in t:
                ins = min(ins, t.index(mk))
    new = t[:ins] + sec + '\n' + t[ins:]
    # version/updated 由最终一次性统一设置（避免幂等重跑时版本号无限累加）
    open(p, 'w', encoding='utf-8').write(new)
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', help='预览某技能点的迁移节')
    ap.add_argument('--only', help='只处理某技能点')
    args = ap.parse_args()
    rows = load_map()
    sids = sorted({s for _, _, _, ss in rows for s in ss})
    if args.preview:
        sec, msg = build_section(args.preview, rows)
        print('\n'.join(msg) if sec is None else sec)
        return
    ok = fail = 0
    for sid in sids:
        if args.only and sid != args.only:
            continue
        sec, msg = build_section(sid, rows)
        if sec is None:
            print(f"[skip] {sid}: {msg}"); fail += 1; continue
        done, err = apply(sid, sec)
        print(f"[{'ok' if done else 'fail'}] {sid:<16} {'; '.join(msg)}")
        ok += done; fail += (not done)
    print(f"\n完成：迁移 {ok} 个技能点，失败/跳过 {fail} 个")


if __name__ == '__main__':
    main()
