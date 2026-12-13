#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Datawhale《Happy-LLM：从零开始构建大模型》章节正文 1:1 完整迁移到技能文档。

保留章节全部内容：公式块、表格、代码块、推导、案例、参考链接。
仅做结构适配（去章标题 / <img> 改为站内静态副本的 Markdown 图片 / 仓库内相对链接改为公开仓库
地址 / 标题降级），不改正文一个字。
第 6、7、8 章按二级小节拆到多个技能点（小节 → 技能 id 见 SPLIT）。
幂等：按 <!-- course-full-migration:happy-llm:<节键> --> 标记整节替换。
用法：
  python3 scripts/migrate_happy_llm.py --preview <节键>
  python3 scripts/migrate_happy_llm.py --only <节键>
  python3 scripts/migrate_happy_llm.py            # 只迁移 PLAN 中尚未迁移的节
"""
import os, re, shutil, argparse, urllib.parse

from migrate_d2l_fulltext import apply

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "/Users/shengdaolin/Techs/Learning/LLMs-Git/happy-llm-main/docs"
SKILLS = os.path.join(ROOT, "sources/content/skills")
IMG_DST = os.path.join(ROOT, "site/static/img/happy-llm")
REPO_BLOB = "https://github.com/datawhalechina/happy-llm/blob/main/docs/"
COURSE = "happy-llm"

# (节键, 相对 docs 的路径, [(二级小节标题前缀, 技能 id)]；整章一个技能点时前缀为 None)
PLAN = [
    ("ch1", "chapter1/第一章 NLP基础概念.md", [(None, "embedding")]),
    ("ch2", "chapter2/第二章 Transformer架构.md", [(None, "transformer")]),
    ("ch3", "chapter3/第三章 预训练语言模型.md", [(None, "lm-objective")]),
    ("ch4", "chapter4/第四章 大语言模型.md", [(None, "llm")]),
    ("ch5", "chapter5/第五章 动手搭建大模型.md", [(None, "llm")]),
    ("ch6-readme", "chapter6/readme.md", [(None, "sft")]),
    ("ch6-pref", "chapter6/6.4[WIP] 偏好对齐.md", [(None, "rlhf")]),
    ("ch6", "chapter6/第六章 大模型训练流程实践.md",
     [("6.1", "dist-train"), ("6.2", "sft"), ("6.3", "lora"), ("6.4", "rlhf")]),
    ("ch7", "chapter7/第七章 大模型应用.md",
     [("7.1", "llm-eval"), ("7.2", "rag"), ("7.3", "agent-framework")]),
    ("ch8", "chapter8/第八章 大模型强化学习.md",
     [("8.1", "grpo"), ("8.2", "distill"), ("8.3", "rlvr"), ("8.4", "rl-agent")]),
]

copied = set()


def _copy_image(src):
    """图片落到 site/static/img/happy-llm/<子目录>/<文件名>，返回站内地址。"""
    rel = urllib.parse.unquote(src.split("/main/docs/", 1)[1])        # images/2-figures/1-0.png
    sub, name = os.path.split(os.path.dirname(rel))[1], os.path.basename(rel)
    name = re.sub(r'\s+', '-', name)                        # 文件名里的空格 → 连字符
    os.makedirs(os.path.join(IMG_DST, sub), exist_ok=True)
    shutil.copyfile(os.path.join(SRC, rel), os.path.join(IMG_DST, sub, name))
    copied.add(os.path.join(sub, name))
    return f"/img/happy-llm/{sub}/{name}"


def _copy_local_image(rel_dir, target):
    """章节目录内的相对图片（./images/x.png）。"""
    rel = os.path.normpath(os.path.join(rel_dir, urllib.parse.unquote(target)))
    if not os.path.exists(os.path.join(SRC, rel)):            # 章内相对路径失效 → 仓库图片总目录 images/<章号>-images/
        num = re.match(r'chapter(\d+)', rel_dir)
        alt = f"images/{num.group(1)}-images/{os.path.basename(rel)}" if num else None
        if not alt or not os.path.exists(os.path.join(SRC, alt)):
            raise FileNotFoundError(rel)
        rel = alt
    sub = os.path.basename(os.path.dirname(rel)) or "misc"
    name = os.path.basename(rel)
    os.makedirs(os.path.join(IMG_DST, sub), exist_ok=True)
    shutil.copyfile(os.path.join(SRC, rel), os.path.join(IMG_DST, sub, name))
    copied.add(os.path.join(sub, name))
    return f"/img/happy-llm/{sub}/{name}"


def adapt(raw, rel_dir):
    """结构适配，正文一字不改。"""
    out, in_code = [], False
    for ln in raw.splitlines():
        s = ln.strip()
        if in_code:
            out.append(ln)
            if s.startswith('```') or s.startswith('~~~'):
                in_code = False
            continue
        if s.startswith('```') or s.startswith('~~~'):
            in_code = True
            out.append(ln)
            continue
        m = re.match(r'^\s*<p>\s*<img\s+src="([^"]+)"(?:\s+alt="([^"]*)")?[^>]*>', ln)
        if m:
            url = _copy_image(m.group(1)) if '/main/docs/' in m.group(1) else None
            if url is None:
                out.append(ln)
                continue
            alt = m.group(2) or ''
            rest = ln[m.end():]
            out.append(f"![{alt}]({url})" + ('' if re.match(r'^(?:\s+width="[^"]*")?\s*/?>\s*</p>\s*$', rest) else rest))
            continue
        if re.match(r'^\s*<div\b[^>]*>\s*$', ln) or s == '</div>':   # 仅作居中版式的 div 包裹
            continue
        if re.match(r'^\s*<div\b[^>]*>\s*$', ln) or s == '</div>':   # 仅作居中版式的 div 包裹
            continue
        if re.match(r'^\s*(</?p>|<img)\b', ln) or re.match(r'^\s*<img\s', ln):
            if '<img' in ln:                                # 单独一行的 <img ...>
                m = re.search(r'<img\s+src="([^"]+)"(?:\s+alt="([^"]*)")?', ln)
                if m and '/main/docs/' in m.group(1):
                    out.append(f"![{m.group(2) or ''}]({_copy_image(m.group(1))})")
                    continue
            continue                                        # <p> / </p> 版式标签
        # 仓库内相对链接 → 公开仓库地址
        def _rel(mm):
            target = mm.group(2)
            if target.startswith('./images/') or target.startswith('../'):
                if re.search(r'\.(png|jpe?g|gif|svg)$', target):
                    return f"]({_copy_local_image(rel_dir, target)})"
            if target.startswith(('./', '../')) and not re.search(r'\.(png|jpe?g|gif|svg)$', target):
                p = urllib.parse.unquote(target)
                return '](' + REPO_BLOB + urllib.parse.quote(os.path.normpath(os.path.join(rel_dir, p))) + ')'
            return mm.group(0)
        ln = re.sub(r'(\]\()((?:\./|\.\./)[^)\s]+)\)', lambda mm: _rel(mm).rstrip(')') + ')' if _rel(mm) != mm.group(0) else mm.group(0), ln)
        if re.match(r'^#\s', ln):                          # 章标题 → 节标题已表达
            continue
        out.append(ln)
    t = '\n'.join(out)
    t = re.sub(r'\n{3,}', '\n\n', t).strip()
    return t


def split_sections(t):
    """按二级标题切分：返回 [(小节标题, 正文含标题)]，章首引言并入第一段。"""
    parts, cur_title, cur = [], None, []
    for ln in t.splitlines():
        m = re.match(r'^##\s+(.+?)\s*$', ln)
        if m and cur_title is not None:
            parts.append((cur_title, '\n'.join(cur)))
            cur = []
        if m:
            cur_title = m.group(1)
        cur.append(ln)
    if cur_title is not None:
        parts.append((cur_title, '\n'.join(cur)))
    return parts


def build(key, rel, secs):
    """返回 [(技能 id, 节文本, 节标题)]。"""
    p = os.path.join(SRC, rel)
    if not os.path.exists(p):
        return None, f"章节文件不存在：{rel}"
    raw = open(p, encoding='utf-8').read()
    mt = re.search(r'(?m)^#\s+(.+?)\s*$', raw)
    title = mt.group(1).strip() if mt else key
    t = adapt(raw, os.path.dirname(rel))
    prose = re.sub(r'(?ms)^(`{3,}|~{3,}).*?^\1\s*$', '', t)
    for bad in ('/Users/', 'shengdaolin', 'Techs/', '](./', '](../', '<img', 'raw.githubusercontent.com'):
        if bad in prose:
            i = prose.index(bad)
            return None, f"结构适配残留 {bad}，拒绝迁移：{prose[max(0, i - 40):i + 60]!r}"
    demote = lambda b: re.sub(r'(?m)^(#{2,5})(\s)', lambda m: '#' * (len(m.group(1)) + 1) + m.group(2), b)
    out = []
    if secs[0][0] is None:
        out.append((secs[0][1], demote(t), title))
    else:
        chunks = split_sections(t)
        # 未在映射中的收尾小节（本章小结 / 参考资料）并入上一小节，内容不丢
        merged, acc = [], None
        for h2, body in chunks:
            if any(h2.startswith(prefix) for prefix, _ in secs):
                if acc:
                    merged.append(acc)
                acc = [h2, body]
            else:
                acc[1] += '\n\n' + body
        if acc:
            merged.append(acc)
        chunks = merged
        if len(chunks) != len(secs) or any(not c[0].startswith(p) for c, (p, _) in zip(chunks, secs)):
            return None, f"{key} 二级小节与映射不一致：{[c[0] for c in chunks]}"
        for (prefix, sid), (h2, body) in zip(secs, chunks):
            body = re.sub(r'(?m)^##\s+', '### ', body, count=1)
            body = re.sub(r'(?m)^(#{3,5})(\s)', lambda m: '#' * (len(m.group(1)) + 1) + m.group(2), body)
            h2t = re.sub(r'\s+', ' ', h2).strip()
            out.append((sid, body.strip(), f"{title}：{h2t}"))
    # 节键：整章一个技能点 = 章键；拆分章 = 章键-小节号（如 ch7-7.2）
    pre = {sid: prefix for prefix, sid in secs if prefix}
    return [(sid, key if len(out) == 1 else f"{key}-{pre[sid]}", body, sec_title)
            for sid, body, sec_title in out], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', help='预览某节完整迁移文本')
    ap.add_argument('--only', help='只处理某个节键（章文件）')
    a = ap.parse_args()
    for key, rel, secs in PLAN:
        if (a.preview or a.only) and key not in (a.preview, a.only):
            continue
        items, err = build(key, rel, secs)
        if err:
            print(f"[跳过] {key}: {err}")
            continue
        if a.preview:
            for sid, skey, body, st in items:
                print(f"===== {skey} → {sid}  「{st}」 {len(body)} 字符")
                print(body[:3000])
            continue
        for sid, skey, body, st in items:
            sec = f"<!-- course-full-migration:{COURSE}:{skey} -->\n## {st}\n\n{body}\n"
            ok, msg = apply(sid, sec, skey, course=COURSE)
            print(f"[{'完成' if ok else '失败'}] {skey} → {sid}（{st}）：{msg}")
    if copied and not a.preview:
        print(f"图片 {len(copied)} 张 → site/static/img/happy-llm/")


if __name__ == '__main__':
    main()
