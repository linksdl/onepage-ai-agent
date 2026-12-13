#!/usr/bin/env python3
"""把 scripts/embodied_answers/chNN.py 的参考答案写入具身题库（450 题）。

- 每题 (tags, 答案, 依据)：tags 必须是 sources/skills.md 中现存技能点；
- 题干取自 index.tsv（PDF 题目原文，康熙部首归一化），章节名用于题库导航；
- 正文中的 {KEY} 展开为一手来源链接（论文 → arXiv 原文，书籍/文档/标准 → 官方页）；
- 用到的论文登记到 sources/papers.md，书籍/文档登记到 sources/resources.md（已登记则跳过）。
用法：python3 scripts/apply_embodied_answers.py [--dry-run]
"""
import argparse
import glob
import importlib.util
import json
import os
import re
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "scripts", "embodied_answers")
sys.path.insert(0, HERE)
from refs import ARXIV, DOC  # noqa: E402

IV_DIR = os.path.join(ROOT, "sources", "content", "interview")
POSITION = "具身智能算法工程师"
SERIES = "具身智能算法工程师面试题库"
DATE = "2026-12-08"


def load_answers():
    answers = {}
    for f in sorted(glob.glob(os.path.join(HERE, "ch[0-9][0-9].py"))):
        spec = importlib.util.spec_from_file_location(os.path.basename(f)[:-3], f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        answers.update(mod.A)
    return answers


def load_index():
    """题号 → (题干, 章节名)。题干做 NFKC 归一化（PDF 里的康熙部首 → 普通汉字）。"""
    stems, sections = {}, {}
    for line in open(os.path.join(HERE, "index.tsv"), encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2:
            continue
        num, text = parts[0].strip(), unicodedata.normalize("NFKC", parts[1].strip())
        if re.fullmatch(r"\d+\.\d+", num):
            sections[num] = text
        elif re.fullmatch(r"\d+\.\d+\.\d+", num):
            stems[num] = text
    return stems, {k: sections.get(k.rsplit(".", 1)[0], "") for k in stems}


def skill_ids():
    ids = set()
    for line in open(os.path.join(ROOT, "sources", "skills.md"), encoding="utf-8"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) >= 8 and re.fullmatch(r"`[a-z0-9][a-z0-9-]*`", c[0]):
            ids.add(c[0].strip("`"))
    return ids


def expand(text, used):
    """{KEY} → [名称](链接)；KEY 只匹配大写引用键（LaTeX 下标如 {MPC} 不受影响）。"""
    def sub(m):
        k = m.group(1)
        if k in ARXIV:
            ab, _, aid, _ = ARXIV[k]
            used["arxiv"].add(k)
            return "[%s](https://arxiv.org/abs/%s)" % (ab, aid)
        if k in DOC:
            used["doc"].add(k)
            return "[%s](%s)" % (DOC[k][1], DOC[k][3])
        return m.group(0)

    return re.sub(r"\{([A-Z][A-Z0-9_]+)\}", sub, text)


def toml_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def write_question(q, tags, body, basis, stem, chapter, old_version, dry):
    tags_line = "、".join("`%s`" % t for t in tags)
    content = "\n".join([
        "+++",
        'title = %s' % toml_str("具身智能面试题库 · %s %s" % (q, stem)),
        'date = "%s"' % DATE,
        'description = %s' % toml_str(
            "具身智能算法工程师面试题库第 %s 题：%s（%s）" % (q, stem, chapter)),
        "version = %d" % (old_version + 1),
        'categories = ["具身智能"]',
        'levels = ["进阶"]',
        'topics = ["面试题库"]',
        "tags = [%s]" % ", ".join('"%s"' % t for t in tags),
        "math = true",
        'position = "%s"' % POSITION,
        'series = ["%s"]' % SERIES,
        "+++",
        "> **岗位** → %s ｜ **关联技能点** → %s" % (POSITION, tags_line),
        "",
        "**题目**：%s" % stem,
        "",
        "**参考答案**",
        "",
        body.strip(),
        "",
        "---",
        "",
        "**依据**：%s" % basis.strip(),
        "",
    ])
    path = os.path.join(IV_DIR, "2026-12-08-embodied-%s.md" % q.replace(".", "-"))
    if not dry:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
    return path


def register_papers(used, meta, dry):
    path = os.path.join(ROOT, "sources", "papers.md")
    lines = open(path, encoding="utf-8").read().split("\n")
    have = {m.group(1) for l in lines for m in [re.match(r"\| arxiv:([0-9.]+) \|", l)] if m}
    added = []
    for k in sorted(used, key=lambda x: meta.get(ARXIV[x][2], {}).get("date", "0000")):
        ab, zh, aid, tags = ARXIV[k]
        if aid in have:
            continue
        m = meta.get(aid)
        if not m:
            raise SystemExit("缺少 arXiv 元数据：%s %s（先经 API 核实并写入 arxiv_meta.json）" % (k, aid))
        au = m["authors"]
        authors = "、".join(au[:3]) + (" 等" if len(au) > 3 else "")
        row = "| arxiv:%s | %s | %s | %s | 面试题引用 | %s | — | https://arxiv.org/abs/%s | — | — | %s | %s |" % (
            aid, m["title"].replace("|", "/"), zh, m["date"], authors, aid,
            "具身智能面试题库参考答案引用：%s。" % zh, tags)
        # 按日期新→旧插入：放到第一条日期更早的论文行之前
        idx = next((i for i, l in enumerate(lines)
                    if (mm := re.match(r"\| (?:arxiv:|`)", l)) and l.split("|")[4].strip() < m["date"]), None)
        if idx is None:
            idx = len(lines)
            while idx > 0 and not lines[idx - 1].startswith("|"):
                idx -= 1
        lines.insert(idx, row)
        added.append(aid)
    if not dry and added:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    return added


def register_resources(used, dry):
    path = os.path.join(ROOT, "sources", "resources.md")
    text = open(path, encoding="utf-8").read()
    lines = text.split("\n")
    have = {m.group(1) for l in lines for m in [re.match(r"\| ([a-z0-9-]+) \|", l)] if m}
    added = []
    for k in used:
        rid, name, typ, link, desc, tags = DOC[k]
        if rid in have:
            continue
        lines.append("| %s | %s | %s | %s | %s | %s |" % (rid, name, typ, link, desc, tags))
        added.append(rid)
    if not dry and added:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    answers = load_answers()
    stems, chapters = load_index()
    ids = skill_ids()
    meta = json.load(open(os.path.join(HERE, "arxiv_meta.json"), encoding="utf-8"))
    used = {"arxiv": set(), "doc": set()}
    problems = []
    if set(answers) != set(stems):
        problems.append("题号不一致：缺 %s；多 %s" % (sorted(set(stems) - set(answers)), sorted(set(answers) - set(stems))))
    total = 0
    for q in sorted(answers, key=lambda x: tuple(int(i) for i in x.split("."))):
        tags, body, basis = answers[q]
        bad = [t for t in tags if t not in ids]
        if bad or not tags:
            problems.append("%s 标签无效：%s" % (q, bad))
        b2 = expand(body, used)
        chk = re.sub(r"\\(?:text|mathrm|mathbf|mathcal|textbf)\{[^}]*\}", "", b2)
        left = sorted(set(re.findall(r"(?<![_^A-Za-z])\{[A-Z][A-Z0-9_]+\}", chk)))
        if left:
            problems.append("%s 存在未登记引用：%s" % (q, left))
        path = os.path.join(IV_DIR, "2026-12-08-embodied-%s.md" % q.replace(".", "-"))
        old = 1
        if os.path.exists(path):
            mm = re.search(r"^version = (\d+)", open(path, encoding="utf-8").read(), re.M)
            old = int(mm.group(1)) if mm else 1
        write_question(q, tags, b2, expand(basis, used), stems[q], chapters[q], old, args.dry_run)
        total += 1
    if problems:
        print("\n".join(problems))
        raise SystemExit("校验失败，未写入")
    pa = register_papers(used["arxiv"], meta, args.dry_run)
    ra = register_resources(used["doc"], args.dry_run)
    print(("DRY " if args.dry_run else "") + "写入 %d 题；新登记论文 %d 篇 %s；新登记资源 %d 条 %s" % (
        total, len(pa), pa, len(ra), ra))


if __name__ == "__main__":
    main()
