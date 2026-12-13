#!/usr/bin/env python3
"""将吴恩达《深度学习专项》(deeplearning.ai) 16篇week正文按主题层1:1迁移到技能点。

- 与已有「吴恩达机器学习」(Coursera ML) 是不同课程，独立课程名「吴恩达深度学习」。
- 每篇 week 正文完整保留（公式/文字/代码/表格），去除本地图片引用（与现有正文惯例一致）。
- 正文块插入目标技能「## 推荐学习资源」前，用 wu-dl:start/end 标记包裹，幂等。
- 重建 course_chapters.md 中「吴恩达深度学习」的16章映射。
"""
import re, os, sys

SRC = "/Users/shengdaolin/Techs/AI Basics/动手学深度学习/深度学习-吴恩达/deeplearning_ai_books-master/markdown"
SKILLS = "sources/content/skills"
COURSE = "sources/course_chapters.md"
MARK = "wu-dl"

# 16 篇 week -> (章号, 章名, 正文归位主技能, [映射导航技能...])
# 正文只进主技能(1:1不重复)，其余技能仅作课程映射导航标签。
WEEKS = [
    ("lesson1-week1.md",  1,  "深度学习引言", "dl-tensor", ["dl-tensor"]),
    ("lesson1-week2.md",  2,  "神经网络的编程基础", "ml-linear", ["ml-linear", "loss-func"]),
    ("lesson1-week3.md",  3,  "浅层神经网络", "dl-tensor", ["dl-tensor", "activation"]),
    ("lesson1-week4.md",  4,  "深层神经网络", "dl-tensor", ["dl-tensor"]),
    ("lesson2-week1.md",  5,  "深度学习的实践层面", "dl-train", ["dl-train", "norm"]),
    ("lesson2-week2.md",  6,  "优化算法", "dl-opt", ["dl-opt"]),
    ("lesson2-week3.md",  7,  "超参数调试与Batch Norm", "tuning", ["tuning", "norm"]),
    ("lesson3-week1.md",  8,  "机器学习策略（1）", "eval-ml", ["eval-ml", "metrics"]),
    ("lesson3-week2.md",  9,  "机器学习策略（2）", "eval-ml", ["eval-ml"]),
    ("lesson4-week1.md",  10, "卷积神经网络基础", "dl-cnn", ["dl-cnn"]),
    ("lesson4-week2.md",  11, "深度卷积网络实例探究", "dl-cnn", ["dl-cnn"]),
    ("lesson4-week3.md",  12, "目标检测", "cv-det", ["cv-det"]),
    ("lesson4-week4.md",  13, "人脸识别与神经风格转换", "cv-feature", ["cv-feature"]),
    ("lesson5-week1.md",  14, "循环序列模型", "dl-rnn", ["dl-rnn"]),
    ("lesson5-week2.md",  15, "自然语言处理与词嵌入", "embedding", ["embedding"]),
    ("lesson5-week3.md",  16, "序列模型与注意力机制", "tf-attention", ["tf-attention"]),
]

IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)\s*')


def clean_body(text: str) -> str:
    """去图片引用与 [TOC]，其余正文（含公式/代码/表格）原样保留。"""
    text = IMG_RE.sub('', text)
    text = re.sub(r'^\s*\[TOC\]\s*$', '', text, flags=re.M)
    # 去掉文件顶部的 setext 标题(门课名+====、周名+----)与纯分隔线
    lines = text.splitlines()
    out = []
    for ln in lines:
        if re.match(r'^=+\s*$', ln) or re.match(r'^-{3,}\s*$', ln):
            continue
        out.append(ln)
    text = '\n'.join(out)
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    return text


def block(fn, ch, cname, body):
    tag = f"course-full-migration:{MARK}:lesson{ch}"
    return (f"\n\n<!-- {tag}:start -->\n\n"
            f"## 吴恩达深度学习 · 第{ch}章 {cname}\n\n"
            f"{body}\n\n"
            f"<!-- {tag}:end -->")


def insert_into_skill(sid, chunk, ch):
    path = f"{SKILLS}/{sid}.md"
    if not os.path.exists(path):
        print(f"  [警告] 技能文件不存在: {sid}")
        return False
    t = open(path, encoding='utf-8').read()
    tag = f"course-full-migration:{MARK}:lesson{ch}"
    if tag in t:  # 幂等
        return False
    # 插到「推荐学习资源」前，否则文末
    m = re.search(r'^## 推荐学习资源\s*$', t, re.M)
    if m:
        t = t[:m.start()].rstrip() + chunk + '\n\n' + t[m.start():]
    else:
        t = t.rstrip() + '\n' + chunk + '\n'
    open(path, 'w', encoding='utf-8').write(t)
    return True


def purge_old_blocks():
    """全量迁移前，清除本脚本此前插入的所有正文块（保证修正后可重跑）。"""
    import glob
    pat = re.compile(
        r'\n*<!-- course-full-migration:' + MARK + r':lesson\d+:start -->'
        r'.*?'
        r'<!-- course-full-migration:' + MARK + r':lesson\d+:end -->\n*', re.S)
    n = 0
    for path in glob.glob(f"{SKILLS}/*.md"):
        t = open(path, encoding='utf-8').read()
        if f'{MARK}:lesson' not in t:
            continue
        new = pat.sub('\n\n', t)
        if new != t:
            open(path, 'w', encoding='utf-8').write(new)
            n += 1
    return n


def rebuild_course_map():
    t = open(COURSE, encoding='utf-8').read()
    # 移除旧的「吴恩达深度学习」映射行
    t = re.sub(r'^\| 吴恩达深度学习 \| .*$\n?', '', t, flags=re.M)
    rows = []
    for fn, ch, cname, main_sid, sids in WEEKS:
        ids = '; '.join(f'`{s}`' for s in sids)
        rows.append(f"| 吴恩达深度学习 | {ch} | {cname} | {ids} |")
    # 追加到映射表末尾
    if not t.endswith('\n'):
        t += '\n'
    t += '\n'.join(rows) + '\n'
    open(COURSE, 'w', encoding='utf-8').write(t)
    return len(rows)


def main():
    preview = '--preview' in sys.argv
    only = None
    for a in sys.argv[1:]:
        if a.startswith('--only-ch='):
            only = int(a.split('=', 1)[1])

    print(f"{'[预览] ' if preview else ''}吴恩达深度学习专项迁移 - {len(WEEKS)}篇week")
    purged = 0
    if not preview and not only:  # 全量重跑前先清旧块，保证幂等
        purged = purge_old_blocks()
        print(f"  清除旧块：{purged} 个技能文件")
    total_added = 0
    for fn, ch, cname, main_sid, sids in WEEKS:
        if only and ch != only:
            continue
        src = f"{SRC}/{fn}"
        if not os.path.exists(src):
            print(f"  [{ch}] 源文件不存在: {fn}")
            continue
        body = clean_body(open(src, encoding='utf-8').read())
        chunk = block(fn, ch, cname, body)
        print(f"  [{ch:>2}] {cname:<18} -> 正文主技能 `{main_sid}`  映射: {', '.join(sids):<24} {len(body)}字")
        if not preview:
            if insert_into_skill(main_sid, chunk, ch):
                total_added += 1
    if not preview:
        n = rebuild_course_map()
        print(f"\n落盘完成：新增正文块 {total_added} 处，课程映射 {n} 章")
    else:
        print("\n预览完成，未改动任何文件")


if __name__ == '__main__':
    main()
