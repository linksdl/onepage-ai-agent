#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把《吴恩达机器学习》原文按小节 1:1 迁入新建技能点（小节级粒度）。

- 每个原文小节（### N.M 标题 / #### N.M 标题）→ 一个新技能点 wu-<ch>-<seq>。
- 正文 1:1：公式($...$)、表格、代码、案例、参考视频行全保留；仅把
  `![](../images/xxx.png)` 改写为站点可访问路径并复制图片到 site/static/images/wu/。
- 技能名 = 原文小节标题（如「代价函数」），前缀「吴恩达·」便于在技能墙辨识来源。
- skills.md：在「入门」段追加技能点行（吴恩达为入门课），来源标「吴恩达机器学习 2026-12-13」。
- course_chapters.md：吴恩达 13 章映射重建为「章→该章各小节技能点」。
- 幂等：重跑只覆盖本脚本生成的 wu-* 技能文档与映射，不动其它技能点。
- remark：不注入任何迁移声明/署名/1:1 说明，正文标题用原文小节标题。

用法：
  python3 scripts/migrate_wu_sections.py --preview            # 仅打印将生成的技能点清单
  python3 scripts/migrate_wu_sections.py --only-ch 1          # 只迁第 1 章（样板验证）
  python3 scripts/migrate_wu_sections.py                      # 全量
"""
import os
import re
import shutil
import argparse

from wu_sections_lib import BASE, MD, FILES, all_sections, section_body

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILLS_MD = os.path.join(ROOT, "sources", "skills.md")
SKILLS_DIR = os.path.join(ROOT, "sources", "content", "skills")
CHAPTERS = os.path.join(ROOT, "sources", "course_chapters.md")
IMG_SRC = os.path.join(BASE, "images")
IMG_DST = os.path.join(ROOT, "site", "static", "images", "wu")
IMG_URL = "/images/wu"

COURSE = "吴恩达机器学习"
TODAY = "2026-12-13"
SRC_LABEL = "吴恩达机器学习 2026-12-13"

# 子领域判定（按原文标题关键词；吴恩达主线→机器学习，数学复习→数学基础）
def subdomain(sec):
    name = sec["name"]
    ch = sec["ch"]
    if ch in (11, 12, 13):
        return "数学基础"
    if any(k in name for k in ("决策", "误差", "评估", "学习曲线", "偏差", "方差", "交叉验证")):
        return "机器学习"
    return "机器学习"

# 学习要点：取正文首段一句（去公式/图片/标题），作为 skills.md note
def note_of(sec):
    body = section_body(sec)
    for ln in body.splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("![") or s == "[TOC]":
            continue
        s = re.sub(r"\$[^$]*\$", "", s)
        s = re.sub(r"\*\*|__", "", s)
        s = re.sub(r"^参考视频.*$", "", s).strip()
        if len(s) >= 8:
            return s[:60]
    return f"吴恩达机器学习 {sec['num']} {sec['name']}"

def doc_title(sec):
    return f"吴恩达·{sec['name']}"

def convert_body(sec):
    """正文 1:1 + 图片路径改写；返回 (markdown_text, [img_files_used])."""
    body = section_body(sec)
    # 原文小节标题行 `### N.M 名字` → 保留为文档内一级标题（正文用原文标题）
    # 去掉前导的章/节 setext 残留行
    lines = body.splitlines()
    # 找到标题行并降级为 # （正文首行就是原文小节标题）
    out, used = [], []
    for ln in lines:
        m = re.match(r"^(#{3,6})\s+(\d+(?:\.\d+)?\.?\s*)(.+?)\s*$", ln)
        if m and not out and not ln.lstrip().startswith("参考视频"):
            out.append(f"# {m.group(3).strip()}")
            continue
        # 图片：../images/xxx.png 或 images/xxx.png → /images/wu/xxx.png
        def rep(mm):
            alt, path = mm.group(1), mm.group(2)
            fn = os.path.basename(path)
            used.append(fn)
            return f"![{alt}]({IMG_URL}/{fn})"
        ln = re.sub(r"!\[([^\]]*)\]\(([^)]*images/[^)]+)\)", rep, ln)
        out.append(ln)
    text = "\n".join(out).strip()
    return text, used

def front_matter(sec):
    note = note_of(sec).replace('"', '\\"').replace("\n", " ")
    return (f'+++\ndescription = "{note}"\nversion = 1\n'
            f'updated = "{TODAY}"\nmath = true\n+++\n\n')

def build_doc(sec):
    body, imgs = convert_body(sec)
    return front_matter(sec) + body + "\n", imgs

def ensure_skill_row(sec):
    """在 skills.md「入门」段末追加一行；幂等。返回 True=新增。"""
    t = open(SKILLS_MD, encoding="utf-8").read()
    if re.search(r"^\|\s*`" + re.escape(sec["id"]) + r"`\s*\|", t, re.M):
        return False
    row = (f"| `{sec['id']}` | {doc_title(sec)} | {note_of(sec)} | 待攻克 | — | — | "
           f"{subdomain(sec)} | {SRC_LABEL} |")
    # 入门段：从「## 入门」到下一个「## 」，插到该段表格末尾
    m = re.search(r"(^## 入门（\d+）\s*$.*?)(^## )", t, re.M | re.S)
    if not m:
        raise RuntimeError("skills.md 未找到入门段")
    seg = m.group(1).rstrip("\n")
    # 把计数 +1
    seg2 = re.sub(r"^(## 入门（)(\d+)(）)", lambda x: x.group(1)+str(int(x.group(2))+1)+x.group(3), seg, count=1, flags=re.M)
    new_seg = seg2 + "\n" + row + "\n\n"
    t = t[:m.start(1)] + new_seg + t[m.start(2):]
    # 总计数 394 -> +1
    t = re.sub(r"当前共 \*\*(\d+)\*\* 个技能点", lambda x: f"当前共 **{int(x.group(1))+1}** 个技能点", t, count=1)
    open(SKILLS_MD, "w", encoding="utf-8").write(t)
    return True

def rebuild_wu_map(new_ids_by_ch):
    """course_chapters.md：删除吴恩达旧 13 行，按章重建为小节级映射。"""
    t = open(CHAPTERS, encoding="utf-8").read()
    kept = [ln for ln in t.splitlines()
            if not re.match(r"^\|\s*" + re.escape(COURSE) + r"\s*\|", ln)]
    # 找插入锚点：西瓜书段之前（吴恩达原在西瓜书之后，这里统一放到文末表尾）
    rows = []
    for ch in sorted(new_ids_by_ch):
        cname = next((f"第{ch}周 {fn[2]}" for fn in FILES if fn[0] == ch), "")
        ids = new_ids_by_ch[ch]
        cells = "; ".join(f"`{i}`" for i in ids)
        rows.append(f"| {COURSE} | {ch} | {cname} | {cells} |")
    block = "\n".join(rows)
    # 插到映射表最后一行之后
    t2 = "\n".join(kept).rstrip("\n") + "\n" + block + "\n"
    open(CHAPTERS, "w", encoding="utf-8").write(t2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--only-ch", type=int)
    args = ap.parse_args()

    secs = all_sections()
    if args.only_ch:
        secs = [s for s in secs if s["ch"] == args.only_ch]

    if args.preview:
        print(f"将生成 {len(secs)} 个小节技能点")
        for s in secs:
            print(f"  {s['id']:<10} {doc_title(s):<28} ch{s['ch']} {s['num']} {s['name']}")
        return

    os.makedirs(IMG_DST, exist_ok=True)
    os.makedirs(SKILLS_DIR, exist_ok=True)
    n_doc = n_row = n_img = 0
    by_ch = {}
    for s in secs:
        doc, imgs = build_doc(s)
        p = os.path.join(SKILLS_DIR, s["id"] + ".md")
        open(p, "w", encoding="utf-8").write(doc)
        n_doc += 1
        for fn in imgs:
            src = os.path.join(IMG_SRC, fn)
            dst = os.path.join(IMG_DST, fn)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
                n_img += 1
        if ensure_skill_row(s):
            n_row += 1
        by_ch.setdefault(s["ch"], []).append(s["id"])

    # 仅全量（非 --only-ch）时重建映射，避免样板阶段破坏映射表
    if not args.only_ch:
        rebuild_wu_map(by_ch)

    print(f"[ok] 正文文档 {n_doc} 篇、skills.md 新增行 {n_row}、复制图片 {n_img} 张"
          + ("；映射已重建" if not args.only_ch else "；[样板]映射未改"))

if __name__ == "__main__":
    main()
