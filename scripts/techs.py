#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Techs 本地知识库 → 网站内容 的通用增量同步工具。

设计目标（用户 2026-12-12 定）：长期、通用、小步、可追溯。
  - 配置驱动：材料根、分类规则、输出位置全在 materials/techs/config.json
  - 一次一份：next / process 按目录顺序一次处理一个文档
  - 状态可查：每份文档的 sha / 类型 / 落点记在 state.json
  - 变更可测：源文件变化后 status 显示 changed，可单份重建
  - 幂等：重复 process 同一文档不产生重复内容

用法：
  python3 scripts/techs.py config               查看生效配置
  python3 scripts/techs.py scan --limit 20       扫描文档登记状态（不写内容）
  python3 scripts/techs.py status                统计 pending/done/changed/skipped
  python3 scripts/techs.py next [--type knowledge|interview]   输出下一个待处理文档
  python3 scripts/techs.py process <路径或关键词> [--dry-run]   处理单个文档
  python3 scripts/techs.py changed               列出源文件已变更的文档
  python3 scripts/techs.py trace <路径关键词>    反查某源影响哪些站点页面
  python3 scripts/techs.py publish              调用 sync.py 生成站点（最后一步）
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_techs as core  # 复用已验证的抽取/匹配函数

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "materials" / "techs" / "config.json"


def load_cfg():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def state_path(cfg):
    return ROOT / cfg["state_file"]


def load_state(cfg):
    p = state_path(cfg)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    return {"version": 1, "updated": "", "docs": {}}


def save_state(cfg, state):
    state["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    p = state_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")


def iter_docs(cfg):
    """按顶层/二级目录顺序产出 (相对路径, 绝对路径)。"""
    techs = Path(cfg["techs_root"])
    skip = set(cfg["skip_dir_parts"])
    exts = set(cfg["doc_exts"])
    tops = sorted([p for p in techs.iterdir() if p.is_dir() and not p.name.startswith(".")],
                  key=lambda p: p.name.lower())
    for top in tops:
        subs = sorted([p for p in top.iterdir() if p.is_dir() and not p.name.startswith(".")],
                      key=lambda p: p.name.lower())
        for d in subs + [top]:
            if d != top and any(x in skip for x in d.parts):
                continue
            for f in sorted(d.glob("*"), key=lambda x: x.name.lower()):
                if not f.is_file() or f.suffix.lower() not in exts:
                    continue
                if any(x in skip for x in f.parts):
                    continue
                if f.stat().st_size < cfg["min_doc_bytes"]:
                    continue
                yield str(f.relative_to(techs)), f


def classify(cfg, rel: str) -> str:
    low = rel.lower()
    c = cfg["classify"]
    if any(k in low for k in c["skip_dir_keywords"]):
        return "skipped"
    if any(k in low for k in c["interview_dir_keywords"]):
        return "interview"
    return c["default_type"]


def cmd_config(cfg, args):
    print(f"配置：{CONFIG.relative_to(ROOT)}")
    print(json.dumps(cfg, ensure_ascii=False, indent=2))


def cmd_scan(cfg, args):
    state = load_state(cfg)
    docs = state["docs"]
    seen = set()
    added = changed = same = 0
    for i, (rel, path) in enumerate(iter_docs(cfg)):
        if args.limit and i >= args.limit:
            break
        seen.add(rel)
        sha = core.file_sha(path)
        typ = classify(cfg, rel)
        if rel not in docs:
            docs[rel] = {"sha": sha, "type": typ, "status": "pending",
                         "targets": [], "last": ""}
            added += 1
        else:
            rec = docs[rel]
            rec["type"] = typ
            if rec["sha"] != sha:
                rec["sha"] = sha
                if rec.get("status") == "done":
                    rec["status"] = "changed"  # 源变了，待重建
                changed += 1
            else:
                same += 1
    # 源已删除的标记 missing
    missing = 0
    for rel, rec in docs.items():
        if rel not in seen and rec.get("status") != "missing":
            rec["status"] = "missing"
            missing += 1
    save_state(cfg, state)
    print(f"[扫描] 新增 {added} / 变更 {changed} / 未变 {same} / 源已删除 {missing}；"
          f"状态库共 {len(docs)} 份")


def cmd_status(cfg, args):
    state = load_state(cfg)
    counts = {}
    by_type = {}
    for rel, rec in state["docs"].items():
        s = rec.get("status", "pending")
        counts[s] = counts.get(s, 0) + 1
        t = rec.get("type", "?")
        by_type.setdefault(t, 0)
        by_type[t] += 1
    print(f"[状态] 更新于 {state.get('updated', '—')}  共 {len(state['docs'])} 份")
    for s in ("pending", "changed", "done", "skipped", "missing"):
        if counts.get(s):
            print(f"  {s:8} {counts[s]}")
    print("  类型分布：" + ", ".join(f"{k}={v}" for k, v in sorted(by_type.items())))


def cmd_next(cfg, args):
    state = load_state(cfg)
    order = [rel for rel, _ in iter_docs(cfg)]
    idx = {r: i for i, r in enumerate(order)}
    cand = [(idx.get(rel, 10**9), rel, rec) for rel, rec in state["docs"].items()
            if rec.get("status") in ("pending", "changed")]
    if args.type:
        cand = [c for c in cand if c[2].get("type") == args.type]
    if not cand:
        print("[下一步] 没有待处理文档（先跑 scan，或全部已完成）")
        return
    cand.sort()
    for _, rel, rec in cand[:args.n]:
        print(f"{rec['status']:8} {rec.get('type', '?'):10} {rel}")


def find_doc(state, needle):
    hits = [r for r in state["docs"] if needle in r]
    if not hits:
        return None
    hits.sort(key=len)
    return hits[0]


def cmd_process(cfg, args):
    state = load_state(cfg)
    rel = find_doc(state, args.doc)
    if not rel:
        print(f"[处理] 状态库无匹配 “{args.doc}”；先跑 scan")
        return
    rec = state["docs"][rel]
    techs = Path(cfg["techs_root"])
    path = techs / rel
    if not path.exists():
        print(f"[处理] 源文件不存在：{path}")
        rec["status"] = "missing"
        save_state(cfg, state)
        return
    typ = rec.get("type") or classify(cfg, rel)
    if typ == "skipped":
        rec["status"] = "skipped"
        save_state(cfg, state)
        print(f"[处理] {rel} 规则标记为跳过，不写入内容")
        return
    sha = core.file_sha(path)
    targets = []
    if args.dry_run:
        blocks = extract(cfg, rel, path, typ)
        print(f"[试运行] {rel}  type={typ}  sha={sha}")
        print(f"          将产出 {len(blocks)} 个内容块 → {[b[0] for b in blocks][:8]}")
        return
    targets = apply(cfg, rel, path, typ, old_targets=rec.get("targets", []))
    rec.update({"status": "done", "sha": sha, "last": datetime.now().strftime("%Y-%m-%d"),
                "targets": targets, "type": typ})
    save_state(cfg, state)
    print(f"[处理] {rel}")
    print(f"        类型 {typ} → 落点 {len(targets)} 处：")
    for t in targets[:12]:
        print(f"          - {t}")
    if len(targets) > 12:
        print(f"          ... 另 {len(targets) - 12} 处")


def extract(cfg, rel, path, typ):
    """返回 [(目标标识, 内容)]，不写盘。"""
    ext = path.suffix.lower()
    if typ == "interview":
        if ext == ".md":
            pairs = core.md_questions(path)
        elif ext == ".pdf":
            pairs = core.pdf_questions(path)
        else:
            pairs = []
        return [("interview:" + core.strip_qnum(t), b) for t, b in pairs]
    # knowledge
    if ext == ".md":
        pairs = core.md_blocks(path)
    elif ext == ".ipynb":
        pairs = core.ipynb_blocks(path)
    elif ext == ".pdf":
        pairs = core.pdf_blocks(path)
    elif ext == ".docx":
        pairs = core.docx_blocks(path)
    else:
        pairs = core.txt_blocks(path)
    return [("knowledge:" + s, b) for s, b in pairs]


SRC_HEAD = "### 来源："


def split_skill_page(text, section):
    """拆成 (正文, 章节说明行列表, {源相对路径: 源块文本})，便于按源精细替换。"""
    m = re.search(r"\n?" + re.escape(section) + r"\s*\n", text)
    if not m:
        return text.rstrip(), [], {}
    body = text[:m.start()].rstrip()
    rest = text[m.end():]
    parts = re.split(r"(?=^" + re.escape(SRC_HEAD) + r")", rest, flags=re.M)
    intro, blocks = [], {}
    for p in parts:
        if p.startswith(SRC_HEAD):
            head = p.splitlines()[0]
            mm = re.search(r"`([^`]+)`", head)
            key = mm.group(1) if mm else head
            blocks[key] = p.rstrip()
        elif p.strip():
            intro.append(p.strip())
    return body, intro, blocks


def join_skill_page(body, intro, blocks, section="## 来自本地知识库（第一手资料）"):
    L = [body, "", section, ""]
    L += intro or ["> 以下内容按原文摘录自本地知识库，按目录顺序同步并去重；公式、代码与图片引用均保留。"]
    L.append("")
    for b in blocks.values():
        L += [b, ""]
    return "\n".join(L).rstrip() + "\n"


def remove_source_blocks(page, section, rel):
    """从技能页移除指定源的所有片段；幂等。"""
    if not page.exists():
        return
    body, intro, blocks = split_skill_page(page.read_text(encoding="utf-8"), section)
    if rel not in blocks:
        return
    del blocks[rel]
    page.write_text(join_skill_page(body, intro, blocks, section), encoding="utf-8")


def apply(cfg, rel, path, typ, old_targets=None):
    """真正写入站点内容源，返回落点列表。按源精细替换，不误伤其他来源。"""
    skills = core.load_skills()
    fs = core.file_sha(path)
    targets = []
    if typ == "interview":
        smap = cfg["interview"]["source_map"]
        key = core.find_source_key(Path(rel).name, path)
        if key not in smap:
            key = Path(rel).parts[0] if Path(rel).parts[0] in smap else None
        if not key:
            raise SystemExit(f"[处理] 无岗位映射：{rel}（请在 config.json 的 interview.source_map 增加）")
        pos = smap[key]
        slug = pos["slug"]
        chapter = Path(rel).parent.name or "综合"
        pairs = extract(cfg, rel, path, typ)
        seq = 0
        for ident, body in pairs:
            title = ident.split(":", 1)[1]
            seq += 1
            tags = core.bind_skills(title + "\n" + body[:1200], skills)
            if not tags:
                tags = cfg["interview"]["default_tags"].get(slug, ["pytorch"])
            src = (rel, fs, chapter + " / " + title[:40])
            fname = core.write_interview_page(
                slug, pos["position"], pos["series"], pos["domain"], pos["level"],
                ("1", chapter), f"1.1.{seq}", title, body, tags, source=src)
            targets.append(str((ROOT / cfg["interview"]["output_dir"] / fname).relative_to(ROOT)))
        # 重建时删除本源旧题目（source_file 精确匹配）
        for old in old_targets or []:
            if old in targets or not old.endswith(".md"):
                continue
            op = ROOT / old
            if op.exists() and f'source_file = "{rel}"' in op.read_text(encoding="utf-8"):
                op.unlink()
    else:
        kcfg = cfg["knowledge"]
        section = kcfg["section_mark"]
        buckets = {}
        for _ident, body in extract(cfg, rel, path, typ):
            scores = core.skill_scores(body[:2500], skills)
            top = sorted(scores.items(), key=lambda x: -x[1])[:3]
            for sid, score in top:
                if score < kcfg["min_match_score"]:
                    continue
                buckets.setdefault(sid, []).append((score, body))
        out_root = ROOT / kcfg["output_root"]
        # 先清掉本源旧片段（含已不再命中的技能页）
        for old in old_targets or []:
            remove_source_blocks(ROOT / old, section, rel)
        for sid, items in buckets.items():
            page = out_root / f"{sid}.md"
            if not page.exists():
                continue
            items.sort(key=lambda x: -x[0])
            body, intro, blocks = split_skill_page(page.read_text(encoding="utf-8"), section)
            new_blocks = []
            for _score, b in items[:kcfg["max_blocks_per_skill"]]:
                b = core.localize_images(b[:kcfg["max_block_chars"]], path)
                new_blocks.append(f"{SRC_HEAD}`{rel}`（sha `{fs}`）\n\n{b}".rstrip())
            blocks[rel] = "\n\n".join(new_blocks)
            page.write_text(join_skill_page(body, intro, blocks, section), encoding="utf-8")
            targets.append(str(page.relative_to(ROOT)))
    return targets


def cmd_changed(cfg, args):
    state = load_state(cfg)
    rows = [(rel, r) for rel, r in state["docs"].items() if r.get("status") in ("pending", "changed")]
    if not rows:
        print("[变更] 无待处理/已变更文档")
        return
    for rel, r in rows[:50]:
        print(f"  {r['status']:8} {rel}")


def cmd_trace(cfg, args):
    state = load_state(cfg)
    hits = [(rel, r) for rel, r in state["docs"].items() if args.doc in rel]
    if not hits:
        print(f"[反查] 状态库无匹配 “{args.doc}”")
        return
    for rel, r in hits:
        print(f"[反查] {rel}  sha={r.get('sha', '—')}  status={r.get('status')}")
        for t in r.get("targets", []):
            print(f"          → {t}")


def cmd_publish(cfg, args):
    print("[发布] 运行 sync.py 校验并生成站点…")
    r = subprocess.run([sys.executable, "scripts/sync.py"], cwd=ROOT,
                       capture_output=True, text=True)
    print((r.stdout or "")[-2000:])
    if r.returncode != 0:
        print((r.stderr or "")[-1000:])
        print("[发布] sync.py 未成功，未推进")
        return
    print("[发布] 站点内容已生成（Hugo 由 GitHub Actions 构建；commit/push 由人确认后执行）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["config", "scan", "status", "next", "process",
                                    "changed", "trace", "publish"])
    ap.add_argument("doc", nargs="?", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--type", choices=["knowledge", "interview"])
    ap.add_argument("-n", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    {
        "config": cmd_config, "scan": cmd_scan, "status": cmd_status,
        "next": cmd_next, "process": cmd_process, "changed": cmd_changed,
        "trace": cmd_trace, "publish": cmd_publish,
    }[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
