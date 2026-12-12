#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把本地知识库 /Users/shengdaolin/Techs 的第一手资料同步到网站。

  python3 scripts/sync_techs.py interview   面试题 -> sources/content/interview/*.md
  python3 scripts/sync_techs.py knowledge   知识点 -> sources/content/skills/<id>.md
  python3 scripts/sync_techs.py inventory   仅盘点，不写入

原则：按 Techs 顶层目录顺序逐个处理；只搬运原文（保留公式/代码/图片引用）；
      题干去重；技能 ID 只使用站内已有 ID；不新建独立页面。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TECHS = Path("/Users/shengdaolin/Techs")
SRC_INT = ROOT / "sources" / "content" / "interview"
SRC_SKILL = ROOT / "sources" / "content" / "skills"
STATIC_TECHS = ROOT / "site" / "static" / "techs"
MAP_FILE = ROOT / "materials" / "techs" / "skill_source_map.json"
TODAY = "2026-12-12"

DOC_EXTS = {".md", ".pdf", ".ipynb", ".txt", ".docx"}
SKIP_PARTS = {"imgs", "img", "images", "assets", "figures", ".git", "__pycache__"}

# 目录名/文件名含这些词 -> 面试题资料
INTERVIEW_HINTS = (
    "interview", "面试", "面经", "题库", "question", "500问", "八股", "手撕",
)
# 明确的非题目章节标题
NOT_QUESTION = (
    "学习目标", "知识框架", "题库原文", "外部补充", "参考文献", "参考资料",
    "推荐读物", "资料索引", "目录", "说明", "总览", "概述", "附录", "前言",
    "特点与优势", "优缺点", "应用场景", "小结", "总结", "实践", "作业",
)
QUESTION_START = (
    "请", "如何", "什么", "为什么", "哪些", "介绍", "简述", "谈谈", "说说",
    "解释", "列举", "说明", "有没有", "能否", "是否", "讲讲", "聊聊", "描述",
    "对比", "比较", "简述一下", "你是怎么", "你觉得",
)
QUESTION_WORDS = (
    "？", "?", "如何", "什么", "为什么", "哪些", "是否", "怎么", "怎样",
    "介绍", "简述", "谈谈", "说说", "解释", "区别", "原理", "作用", "意义",
    "流程", "方法", "特点", "应用", "问题", "吗", "呢",
)

# 资料源 -> (岗位, 系列, 领域, 等级, slug)
SOURCE_JOB = {
    "LLMs-Interview": ("大模型算法工程师", "大模型面试题库", "人工智能", "进阶", "llm"),
    "Interview-for-Algorithm-Engineer": ("算法工程师", "算法工程师面试题库", "人工智能", "基础", "alg"),
    "DeepLearning-500-questions": ("机器学习算法工程师", "深度学习500问", "人工智能", "基础", "dl500"),
    "Deep-Learning-Interview-Book": ("深度学习算法工程师", "深度学习面试宝典", "人工智能", "进阶", "dlbook"),
    "DeepLearing-Interview-Awesome-2024": ("深度学习算法工程师", "深度学习面试宝典", "人工智能", "进阶", "dlbook"),
    "LLMs-Re": ("大模型算法工程师", "大模型面试题库", "人工智能", "进阶", "llm"),
}

AD_PAT = re.compile(
    r"https?://\S+|扫码|关注公众号|加微信|QQ群|微信群|B站|bilibili|版权归|转载请|获取更多|限时|优惠券"
)


def log(*a):
    print(*a, flush=True)


def esc(s: str) -> str:
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(s))
    return s.replace("\\", "\\\\").replace('"', '\\"')


def sha(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="replace")).hexdigest()[:12]


def clean_lines(text: str) -> str:
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    out = []
    for ln in text.splitlines():
        if AD_PAT.search(ln):
            continue
        if not ln.strip() and out and not out[-1].strip():
            continue
        out.append(ln.rstrip())
    return "\n".join(out).strip()


def strip_qnum(title: str) -> str:
    """剥掉题干自带的编号，并清理中文间多余空格。"""
    s = re.sub(r"^#{1,6}\s*", "", title)
    s = re.sub(r"^[A-Za-z]?\d+(?:[.、)）]\d+)*[.、)）]?\s*", "", s)
    s = re.sub(r"^[一二三四五六七八九十]+[、.]\s*", "", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)
    return s.strip()


def norm_q(title: str) -> str:
    """题干归一化，用于去重。"""
    s = re.sub(r"^#{1,6}\s*", "", title)
    s = re.sub(r"^[A-Za-z]?\d+(?:[.、)）]\d+)*[.、)）]?\s*", "", s)
    s = re.sub(r"^[一二三四五六七八九十]+[、.]\s*", "", s)
    s = re.sub(r"[\s，,。.？?！!：:、\-_（）()【】\[\]]", "", s)
    return s.lower()


def is_question(title: str) -> bool:
    s = title.strip().rstrip("：:")
    if len(s) < 6 or any(k in s for k in NOT_QUESTION):
        return False
    s2 = re.sub(r"^#{1,6}\s*", "", s)
    s2 = re.sub(r"^[A-Za-z]?\d+(?:[.、)）]\d+)*[.、)）]?\s*", "", s2)
    s2 = re.sub(r"^[一二三四五六七八九十]+[、.]\s*", "", s2)
    if len(s2) < 6:
        return False
    if "？" in s2 or "?" in s2:
        return True
    if s2.startswith(QUESTION_START):
        return True
    # 陈述式题目标题："...的原理 / 区别 / 流程 / 方法"
    if any(s2.endswith(k) for k in ("原理", "区别", "流程", "方法", "作用", "意义", "机制")):
        return True
    return False


def load_skills():
    """从 skilltree 与映射索引构建技能关键词索引。"""
    skills = {}
    with (ROOT / "site" / "data" / "skilltree.toml").open("rb") as f:
        data = tomllib.load(f)
    for sk in data.get("skill", []):
        skills[sk["id"]] = {
            "name": sk.get("name", ""),
            "note": sk.get("note", ""),
            "query": [],
        }
    if MAP_FILE.exists():
        mp = json.loads(MAP_FILE.read_text(encoding="utf-8"))
        for sid, rec in mp.items():
            if sid in skills:
                skills[sid]["query"] = rec.get("query", [])
    return skills


STOP_WORDS = {
    "模型", "方法", "应用", "问题", "数据", "训练", "学习", "系统", "技术",
    "算法", "网络", "结构", "机制", "过程", "效果", "性能", "实现", "设计",
    "优化", "分析", "研究", "使用", "基于", "通过", "可以", "如何", "什么",
    "哪些", "为什么", "特点", "优势", "作用", "意义", "框架", "工具", "平台",
    "策略", "流程", "方式", "模型", "说明", "介绍", "一种", "这个", "以及",
}

DEFAULT_TAGS = {
    "LLMs-Interview": ["llm", "transformer", "sft"],
    "Interview-for-Algorithm-Engineer": ["pytorch", "cpp", "onnx-trt"],
    "DeepLearning-500-questions": ["pytorch", "dl-tensor", "math-opt"],
    "Deep-Learning-Interview-Book": ["pytorch", "cv-feature", "slam"],
    "DeepLearing-Interview-Awesome-2024": ["pytorch", "cv-feature", "slam"],
    "LLMs-Re": ["llm", "transformer"],
}


def skill_scores(text: str, skills: dict):
    """按第一手正文匹配站内技能 ID，避免泛词误命中。"""
    scores = defaultdict(float)
    for sid, sk in skills.items():
        name = sk["name"]
        if len(name) >= 2 and name not in STOP_WORDS and name in text:
            scores[sid] += 5.0
        for part in re.split(r"[、，,；;（）()\s]+", sk["note"]):
            if len(part) >= 4 and part not in STOP_WORDS and part in text:
                scores[sid] += 1.0
        for q in sk["query"][:18]:
            if len(q) >= 4 and q not in STOP_WORDS and q in text:
                scores[sid] += 0.8
    return scores


def bind_skills(text: str, skills: dict, limit: int = 5):
    scores = skill_scores(text, skills)
    top = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return [sid for sid, sc in top[:limit] if sc >= 2.0]


def md_questions(path: Path):
    """从 Markdown 抽取 (标题, 正文)。正文截止到下一个标题。"""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    lines = text.splitlines()
    heads = []
    for i, ln in enumerate(lines):
        m = re.match(r"^(#{2,6})\s+(.+?)\s*$", ln)
        if m:
            heads.append((i, len(m.group(1)), m.group(2).strip()))
    out = []
    for idx, (i, lvl, title) in enumerate(heads):
        if not is_question(title):
            continue
        j = heads[idx + 1][0] if idx + 1 < len(heads) else len(lines)
        body = clean_lines("\n".join(lines[i + 1:j]))
        if len(body) < 20:
            continue
        out.append((strip_qnum(title), body))
    return out


def pdf_questions(path: Path, max_n: int = 80):
    """从 PDF 抽取编号问答题。只取文本层清晰的 PDF。"""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages = []
        for pg in reader.pages[:60]:
            try:
                pages.append(pg.extract_text() or "")
            except Exception:
                continue
        text = "\n".join(pages)
    except Exception:
        return []
    if len(text) < 300:
        return []
    lines = text.splitlines()
    marks = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        m = re.match(r"^(\d{1,3})[.、)）]\s*(.{6,})$", s)
        if not m:
            continue
        body = m.group(2)
        if ("？" in body or "?" in body or body.startswith(QUESTION_START)
                or any(body.endswith(k) for k in ("原理", "区别", "方法", "作用"))):
            marks.append((i, body))
    out = []
    for k, (i, title) in enumerate(marks[:max_n]):
        j = marks[k + 1][0] if k + 1 < len(marks) else min(len(lines), i + 45)
        body = clean_lines("\n".join(lines[i + 1:j]))
        if len(body) < 30:
            continue
        out.append((strip_qnum(title), body))
    return out


def iter_doc_dirs():
    """按 Techs 顶层目录顺序返回 (源标识, 路径)。"""
    tops = sorted([p for p in TECHS.iterdir() if p.is_dir() and not p.name.startswith(".")],
                  key=lambda p: p.name.lower())
    for top in tops:
        for sub in sorted([p for p in top.iterdir() if p.is_dir() and not p.name.startswith(".")],
                          key=lambda p: p.name.lower()):
            yield sub.name, sub
        yield top.name, top


def is_interview_source(name: str, path: Path) -> bool:
    low = name.lower()
    if any(h.lower() in low for h in INTERVIEW_HINTS):
        return True
    # 目录下文件名含面试/题库特征
    for p in path.rglob("*"):
        if p.is_file() and any(h.lower() in p.name.lower() for h in INTERVIEW_HINTS):
            if p.suffix.lower() in DOC_EXTS:
                return True
    return False


def find_source_key(name: str, path: Path):
    """取最具体的资料源标识。"""
    parts = [p.lower() for p in path.parts]
    for key in SOURCE_JOB:
        if key.lower() in parts or key.lower() in name.lower():
            return key
    return name


def doc_files(path: Path):
    for p in sorted(path.rglob("*"), key=lambda x: str(x).lower()):
        if not p.is_file() or p.suffix.lower() not in DOC_EXTS:
            continue
        if any(part in SKIP_PARTS for part in p.parts):
            continue
        if p.stat().st_size < 500:
            continue
        yield p


def file_sha(path: Path) -> str:
    """源文件内容指纹（sha256 前 12 位），用于判断源文件是否变化。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def write_interview_page(slug, pos, series, domain, level, chapter, num, title, body, tags,
                         source=None):
    """source = (相对路径, 文件sha, 原文定位)；写入 front matter 便于溯源与增量重建。"""
    fname = f"{TODAY}-{slug}-{chapter[0]}-{num.replace('.', '-')}-{sha(title)[:6]}.md"
    out = SRC_INT / fname
    desc = f"{series}第 {num} 题：{title[:70]}（{chapter[1]}）"
    tagtxt = "、".join(f"`{t}`" for t in tags) or "—"
    front = "\n".join([
        "+++",
        f'title = "{esc(series)} · {num} {esc(title[:80])}"',
        f'date = "{TODAY}"',
        f'description = "{esc(desc)}"',
        "version = 1",
        f'categories = ["{esc(domain)}"]',
        f'levels = ["{esc(level)}"]',
        'topics = ["面试题库"]',
        "tags = [" + ", ".join(f'"{t}"' for t in tags) + "]",
        f'position = "{esc(pos)}"',
        f'series = ["{esc(series)}"]',
    ] + ([
        f'source_file = "{esc(source[0])}"',
        f'source_sha = "{source[1]}"',
        f'source_loc = "{esc(source[2])}"',
    ] if source else []) + [
        "+++",
        "",
        f"> **岗位** → {pos} ｜ **关联技能点** → {tagtxt}",
        "",
        f"##### 题目：{title}",
        "",
        body,
        "",
    ])
    out.write_text(front, encoding="utf-8")
    return fname


def cmd_interview(probe=False, only_source=None):
    skills = load_skills()
    seen = set()
    counters = defaultdict(int)  # (series, chapter) -> 题目序号
    chap_ids = {}               # (series, chapter) -> 章节序号
    stats = defaultdict(int)
    sha_cache = {}
    index = load_index()
    for name, path in iter_doc_dirs():
        if not is_interview_source(name, path):
            continue
        key = find_source_key(name, path)
        if key not in SOURCE_JOB:
            continue
        pos, series, domain, level, slug = SOURCE_JOB[key]
        qs = []
        for f in doc_files(path):
            if only_source and only_source not in str(f.relative_to(TECHS)):
                continue
            if f.suffix.lower() == ".md":
                qs.extend((f, t, b) for t, b in md_questions(f))
            elif f.suffix.lower() == ".pdf":
                qs.extend((f, t, b) for t, b in pdf_questions(f))
        log(f"[题库] {path.relative_to(TECHS)}  抽到 {len(qs)} 题")
        stats[key] += len(qs)
        if probe:
            continue
        for f, title, body in qs:
            k = norm_q(title)
            if not k or k in seen:
                continue
            seen.add(k)
            chapter_no = f.parent.name if f.parent != path else "综合"
            ck = (series, chapter_no)
            if ck not in chap_ids:
                chap_ids[ck] = sum(1 for k in chap_ids if k[0] == series) + 1
            counters[ck] += 1
            chapter = (str(chap_ids[ck]), chapter_no)
            num = f"{chap_ids[ck]}.1.{counters[ck]}"
            tags = bind_skills(title + "\n" + body[:1200], skills)
            if not tags:
                tags = DEFAULT_TAGS.get(key, ["pytorch"])
            rel = str(f.relative_to(TECHS))
            if rel not in sha_cache:
                sha_cache[rel] = file_sha(f)
            src = (rel, sha_cache[rel], f"{chapter_no} / 题 {title[:40]}")
            fname = write_interview_page(slug, pos, series, domain, level, chapter,
                                         num, title, body, tags, source=src)
            index["interview"][fname] = {
                "source_file": rel, "source_sha": sha_cache[rel],
                "source_loc": src[2], "position": pos, "series": series,
                "title": title, "tags": tags,
            }
    if not probe:
        rebuild_by_source(index)
        save_index(index)
    log("[题库] 各源题目：" + ", ".join(f"{k}={v}" for k, v in stats.items()))
    log(f"[题库] 去重后写入 {len(seen)} 题")


INDEX_FILE = ROOT / "materials" / "techs" / "sync_index.json"


def load_index():
    if INDEX_FILE.exists():
        try:
            idx = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
            idx.setdefault("interview", {})
            idx.setdefault("knowledge", {})
            idx.setdefault("by_source", {})
            return idx
        except (ValueError, OSError):
            pass
    return {"version": 1, "generated": TODAY,
            "interview": {}, "knowledge": {}, "by_source": {}}


def rebuild_by_source(index):
    """从 interview/knowledge 明细生成源文件 -> 站点落点的反向索引。"""
    by = defaultdict(lambda: {"sha": "", "interview": [], "skills": []})
    for fname, rec in index["interview"].items():
        b = by[rec["source_file"]]
        b["sha"] = rec["source_sha"]
        b["interview"].append(fname)
    for sid, recs in index["knowledge"].items():
        for rec in recs:
            b = by[rec["source_file"]]
            b["sha"] = rec["source_sha"]
            if sid not in b["skills"]:
                b["skills"].append(sid)
    index["by_source"] = dict(sorted(by.items()))
    index["generated"] = TODAY
    index["stats"] = {
        "interview_questions": len(index["interview"]),
        "knowledge_blocks": sum(len(v) for v in index["knowledge"].values()),
        "skills_touched": len(index["knowledge"]),
        "source_files": len(by),
    }


def save_index(index):
    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    INDEX_FILE.write_text(json.dumps(index, ensure_ascii=False, indent=1, sort_keys=True),
                          encoding="utf-8")
    log(f"[索引] 已写入 {INDEX_FILE.relative_to(ROOT)}："
        f"{index.get('stats', {})}")


def report_source(index, needle):
    """查询某源文件影响了哪些站点页面，便于精准重建。"""
    hits = [(p, r) for p, r in index["by_source"].items() if needle in p]
    if not hits:
        log(f"[查询] 索引中未找到匹配 “{needle}” 的源文件")
        return
    for p, r in hits:
        log(f"[查询] {p}  sha={r['sha']}")
        log(f"        题目 {len(r['interview'])} 篇 / 技能页 {len(r['skills'])} 个："
            f"{', '.join(r['skills'][:12])}")


SECTION_MARK = "## 来自本地知识库（第一手资料）"
IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
IMG_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


def md_blocks(path: Path):
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    lines = text.splitlines()
    heads = [(i, m.group(2).strip())
             for i, ln in enumerate(lines)
             if (m := re.match(r"^(#{2,4})\s+(.+?)\s*$", ln))]
    blocks = []
    for k, (i, title) in enumerate(heads):
        j = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        body = clean_lines("\n".join(lines[i + 1:j]))
        if 120 <= len(body) <= 4000:
            blocks.append((title, body))
    if not heads:
        body = clean_lines(text)
        if 120 <= len(body) <= 4000:
            blocks.append((path.stem, body))
    return blocks[:14]


def ipynb_blocks(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError):
        return []
    blocks = []
    for cell in data.get("cells", [])[:80]:
        src = "".join(cell.get("source", []))
        if cell.get("cell_type") == "code":
            src = "```python\n" + src.rstrip() + "\n```"
        body = clean_lines(src)
        if 120 <= len(body) <= 4000:
            blocks.append((path.stem, body))
    return blocks[:10]


def pdf_blocks(path: Path, max_pages: int = 40):
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        blocks = []
        for pi, pg in enumerate(reader.pages[:max_pages]):
            try:
                text = pg.extract_text() or ""
            except Exception:
                continue
            for para in re.split(r"\n\s*\n", clean_lines(text)):
                para = para.strip()
                if 120 <= len(para) <= 2500:
                    blocks.append((f"第{pi + 1}页", para))
            if len(blocks) >= 14:
                break
        return blocks
    except Exception:
        return []


def txt_blocks(path: Path):
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    return [(path.stem, p.strip()) for p in re.split(r"\n\s*\n", clean_lines(text))
            if 120 <= len(p.strip()) <= 3000][:10]


def docx_blocks(path: Path):
    try:
        from docx import Document
        doc = Document(str(path))
        text = "\n".join(p.text for p in doc.paragraphs)
    except Exception:
        return []
    return [(path.stem, p.strip()) for p in re.split(r"\n\s*\n", clean_lines(text))
            if 120 <= len(p.strip()) <= 3000][:10]


def localize_images(body: str, src: Path) -> str:
    def rep(m):
        alt, url = m.group(1), m.group(2)
        if url.startswith(("http://", "https://", "/")):
            return m.group(0)
        p = (src.parent / url.split("#")[0]).resolve()
        if not p.exists() or p.suffix.lower() not in IMG_EXTS:
            return m.group(0)
        STATIC_TECHS.mkdir(parents=True, exist_ok=True)
        name = sha(str(p)) + p.suffix.lower()
        dest = STATIC_TECHS / name
        if not dest.exists():
            try:
                shutil.copy2(p, dest)
            except OSError:
                return m.group(0)
        return f"![{alt}](/onepage-ai-agent/techs/{name})"
    return IMG_RE.sub(rep, body)


def cmd_knowledge(probe=False, limit_dirs=0, only_source=None):
    skills = load_skills()
    buckets = defaultdict(list)
    seen = defaultdict(set)
    sha_cache = {}
    n_files = n_blocks = n_dirs = 0
    for name, path in iter_doc_dirs():
        if limit_dirs and n_dirs >= limit_dirs:
            break
        if is_interview_source(name, path):
            continue  # 面试题正文已进题库
        n_dirs += 1
        dir_files = 0
        for f in doc_files(path):
            if only_source and only_source not in str(f.relative_to(TECHS)):
                continue
            ext = f.suffix.lower()
            if ext == ".md":
                blocks = md_blocks(f)
            elif ext == ".ipynb":
                blocks = ipynb_blocks(f)
            elif ext == ".pdf":
                blocks = pdf_blocks(f)
            elif ext == ".docx":
                blocks = docx_blocks(f)
            else:
                blocks = txt_blocks(f)
            for sec, body in blocks:
                n_blocks += 1
                scores = skill_scores(body[:2500], skills)
                top = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:3]
                for sid, score in top:
                    if score < 3.0:
                        continue
                    h = sha(body[:600])
                    if h in seen[sid]:
                        continue
                    seen[sid].add(h)
                    buckets[sid].append((score, sec, body, str(f.relative_to(TECHS)), f))
            dir_files += 1
            n_files += 1
        log(f"[知识] {path.relative_to(TECHS)}  文档 {dir_files}  块 {n_blocks}  已命中技能 {len(buckets)}")
    if probe:
        log(f"[知识] 探测：{n_files} 文档 / {n_blocks} 块 / {len(buckets)} 技能有命中")
        for sid, items in sorted(buckets.items(), key=lambda x: -len(x[1]))[:15]:
            log(f"   {sid}: {len(items)} 块")
        return
    index = load_index()
    if only_source:
        # 增量：先从索引中移除该源文件在技能页的旧记录
        for sid in list(index["knowledge"]):
            index["knowledge"][sid] = [
                r for r in index["knowledge"][sid] if r["source_file"] != only_source]
    updated = 0
    for sid, items in buckets.items():
        page = SRC_SKILL / f"{sid}.md"
        if not page.exists():
            continue
        items.sort(key=lambda x: -x[0])
        if only_source:
            # 保留其他来源的片段，仅重建本源
            text = page.read_text(encoding="utf-8")
            keep = []
            for line in re.split(r"(?=^### 来源：)", text, flags=re.M):
                if line.startswith(SECTION_MARK) or line.startswith("> 以下内容按原文摘录"):
                    continue
                if line.startswith("### 来源：") and f"`{only_source}`" not in line:
                    continue
                keep.append(line)
            text = "\n".join(keep).rstrip()
        else:
            text = page.read_text(encoding="utf-8")
            text = re.sub(r"\n" + re.escape(SECTION_MARK) + r".*$", "", text, flags=re.S).rstrip()
        L = [text, "", SECTION_MARK, "",
             "> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。", ""]
        recs = []
        for score, sec, body, rel, f in items[:5]:
            if rel not in sha_cache:
                sha_cache[rel] = file_sha(f)
            fsha = sha_cache[rel]
            body2 = localize_images(body[:1500], f)
            L += [f"### 来源：`{rel}`（sha `{fsha}`）· {sec[:60]}", "", body2, ""]
            recs.append({"source_file": rel, "source_sha": fsha,
                         "section": sec[:80], "block_sha": sha(body[:600])})
        page.write_text("\n".join(L) + "\n", encoding="utf-8")
        if only_source:
            existing = index["knowledge"].setdefault(sid, [])
            existing.extend(recs)
        else:
            index["knowledge"][sid] = recs
        updated += 1
    rebuild_by_source(index)
    save_index(index)
    log(f"[知识] 已更新 {updated} 个技能页，抽取 {n_blocks} 块原文")


def cmd_inventory():
    total = 0
    for name, path in iter_doc_dirs():
        files = list(doc_files(path))
        total += len(files)
        if files:
            log(f"{name}: {len(files)}")
    log(f"共 {total} 份文档")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["interview", "knowledge", "inventory", "query"])
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--limit-dirs", type=int, default=0)
    ap.add_argument("--source", default="", help="源文件相对路径/关键词：仅重建该源的内容（增量）")
    args = ap.parse_args()
    if args.mode == "inventory":
        cmd_inventory()
    elif args.mode == "query":
        report_source(load_index(), args.source)
    elif args.mode == "interview":
        cmd_interview(probe=args.probe, only_source=args.source or None)
    else:
        cmd_knowledge(probe=args.probe, limit_dirs=args.limit_dirs,
                      only_source=args.source or None)


if __name__ == "__main__":
    main()
