#!/usr/bin/env python3
"""内容源同步：sources/*.md（markdown 源表）→ site/data/*.toml（渲染数据）

仓库三层结构（2026-11-25 用户定）：
  sources/     ★ 内容源层——全 markdown，本仓库一切内容的唯一源头
  materials/   ★ 原始素材层——用户投喂的素材原文留档（不进 site）
  site/        ★ 网站层——Hugo 站点（hugo.toml/content/data/themes/archetypes）
  scripts/     工具层（本脚本）；agents/ Agent 技能；.github/ 部署

链路（纯文本，避开内网加密软件）：
  sources/skills.md         技能库台账 → site/data/skilltree.toml
  sources/positions.md      岗位清单   → site/data/positions.toml
  sources/research.md       文献学习记录 → site/data/research.toml
  sources/papers.md         前沿论文台账 → site/data/papers.toml
  sources/resources.md      外部资源导航 → site/data/resources.toml
  sources/content/          内容库（唯一原始内容源头：skills 技能讲解/
                            paper-notes 论文精读/posts 博客/research 研究，
                            sync 自动发布为 site/content/ 对应板块文章，勿手改）
  （sources 层 markdown = 唯一数据源，VSCode 直接编辑）
    → python3 scripts/sync.py（校验 + 生成 + 自动快照）
    → cd site && hugo 构建验证

版本追溯（快照归档，用户 2026-11-25 定，不用 git）：
  每次 sync 成功后，与上次快照不同的源文档（sources/ 全部 md，含
  content/interview 子目录 + site/content/**/*.md 页面）自动存副本到
    sources/history/<名称>/<YYYYMMDD-HHMMSS>.md
  哈希台账 sources/history/.ledger.json——历史任何版本都可找回、可对比。

背景：内网电脑的加密软件会破坏被 Excel/WPS 等打开过的二进制文件
（xlsx 两次被破坏），故全部内容用纯文本 markdown 维护。

用法：
  python3 scripts/sync.py            # 日常：md → toml + 快照（校验失败不写任何文件）
  python3 scripts/sync.py --init-md  # 恢复：从 skilltree.toml 重建 skills.md
                                     # （md 误删/损坏时用，会丢失 md 中未同步的编辑）
  python3 scripts/sync.py --archive-only  # 只做快照归档（不改数据）
"""
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tomllib
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_SKILLS = ROOT / "sources" / "skills.md"
SRC_POSITIONS = ROOT / "sources" / "positions.md"
SRC_RESEARCH = ROOT / "sources" / "research.md"
SRC_PAPERS = ROOT / "sources" / "papers.md"
SRC_RESOURCES = ROOT / "sources" / "resources.md"
SITE = ROOT / "site"
TOML_SKILLS = SITE / "data" / "skilltree.toml"
TOML_POSITIONS = SITE / "data" / "positions.toml"
TOML_RESEARCH = SITE / "data" / "research.toml"
TOML_PAPERS = SITE / "data" / "papers.toml"
TOML_RESOURCES = SITE / "data" / "resources.toml"
SRC_CONTENT = ROOT / "sources" / "content"
HIST = ROOT / "sources" / "history"
LEDGER = HIST / ".ledger.json"

LEVELS = ["入门", "基础", "进阶", "高阶", "资深"]
STATUS_CN2EN = {"待攻克": "planned", "学习中": "learning", "已点亮": "mastered"}
STATUS_EN2CN = {v: k for k, v in STATUS_CN2EN.items()}
SPLIT = ";"       # 单元格内多值分隔符
SEQ_SEP = "→"     # 学习序列表内技能分隔符

TOML_SKILLS_HEADER = """\
# ============================================================
# 技能图谱数据 —— 本文件由 scripts/sync.py 从 sources/skills.md 生成
# 【勿手改】编辑/新增/删除技能请改 sources/skills.md（markdown 表格，
# VSCode 直接编辑），然后：python3 scripts/sync.py && cd site && hugo
# 知识体系四层粒度：
#   [[domain]] 领域（8 大，skills 由子领域聚合反查生成）
#   [[subdomain]] 子领域（areas = 所属领域，可跨领域）
#   [[skill]] 技能点（level 入门/基础/进阶/高阶/资深，status planned/learning/
#     mastered；带 subskills 的复合技能 = 技能体系；subdomains = 所属子领域）
#   [[module]] 学习序列（有序）
# ============================================================

"""

TOML_POSITIONS_HEADER = """\
# 岗位/职位清单 —— 本文件由 scripts/sync.py 从 sources/positions.md 生成
# 【勿手改】增删岗位请改 sources/positions.md，然后：python3 scripts/sync.py
# 结构：domain = 领域名；note = 一句话说明；skills = 关联技能点 id；
#   salary_min/salary_max = 参考年薪（万/年，可选：positions.md 第 5 列
#   「参考年薪（万）」，格式 数字 或 数字-数字，支持小数（如 37.5）；— = 未录不输出）
# 渲染：首页「学习路线 · A 岗位领域路线」卡（前 3 + 溢出计数）；
#   首页「薪资 · 技能」模块（有 salary 的岗位进散点，横轴 = 技能栈规模）

"""

TOML_RESEARCH_HEADER = """\
# 文献学习记录 —— 本文件由 scripts/sync.py 从 sources/research.md 生成
# 【勿手改】增删条目请改 sources/research.md，然后：python3 scripts/sync.py
# 结构：[[direction]] 方向（name/note）→ [[direction.series]] 系列（name/link，
#   link 可省 = 原始出处未定；=tingdeliu 等一手综述/精读系列页）→
#   [[direction.item]] title/date/minutes（minutes 可省 = 未计时；
#   方向顺序 = 方向说明表顺序；系列顺序 = 系列清单表顺序；条目按日期倒序）
# 渲染：/research 研究页（方向 tab + 系列外链胶囊）+ 首页 teaser 统计

"""

TOML_PAPERS_HEADER = """\
# 前沿论文台账 —— 本文件由 scripts/sync.py 从 sources/papers.md 生成
# 【勿手改】增删论文请改 sources/papers.md，然后：python3 scripts/sync.py
# 结构：[[paper]] abbr/title/title_zh/date/source/authors/org/
#   link/github/project/summary/tags（date 与空链接可省 = 未知；tags = 技能点 id
#   数组，命中 skilltree 才生成技能直达链接；行序 = md 表顺序，日期新→旧）
# 渲染：/papers 前沿导航页（按领域标签分组，标签直达 /skills 技能墙锚点）

"""

TOML_RESOURCES_HEADER = """\
# 外部资源导航 —— 本文件由 scripts/sync.py 从 sources/resources.md 生成
# 【勿手改】增删资源请改 sources/resources.md，然后：python3 scripts/sync.py
# 结构：[[resource]] id/name/type/link/note + [[resource.skill]]（id/name/level/
#   domain/color 可省 = 关联技能点预计算，直达 /skills 技能墙锚点）
# 维护铁律：链接一律最原始一手出处，没有就填 —，不编造；
#   论文类不在此表维护（走 sources/papers.md，页面「论文」组聚合 papers.toml）
# 渲染：/resources 资源导航页（按类型分组 + 论文组联动 /papers）

"""


def esc(t):
    return t.replace("\\", "\\\\").replace('"', '\\"')


# ---------------------------------------------------------------- 通用：md 表格解析

def _cells(line):
    """| a | b | c | → ['a','b','c']；非表格行/分隔行返回 None。"""
    s = line.strip()
    if not (s.startswith("|") and s.endswith("|")):
        return None
    cells = [c.strip() for c in s[1:-1].split("|")]
    if all(re.fullmatch(r":?-+:?", c) for c in cells if c):  # 分隔行
        return None
    return cells


def _ids(text):
    return [x.strip() for x in text.split(SPLIT) if x.strip() and x.strip() != "—"]


def _plain(text):
    return text.replace("\\|", "|")


def parse_table(text, section_title, n_cols):
    """取 md 里「## <section_title>」小节内的表格行（去表头）。
    返回 (rows, header_seen)；小节不存在 → (None, False)。"""
    rows, section, seen = [], None, False
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if section != section_title:
            continue
        cells = _cells(line)
        if cells is None or not cells:
            continue
        if not seen and len(cells) >= 2 and cells[0] in (
                "id", "领域", "日期", "方向", "序列名", "子领域", "领域名", "简写"):
            seen = True
            continue
        if len(cells) < n_cols:
            raise ValueError(
                f"「## {section_title}」表格行列数不足（应 {n_cols} 列）：{line[:60]}")
        rows.append([c.strip() for c in cells[:n_cols]])
    return rows, seen


# ================================================================ 技能库（skills.md）

def parse_skills():
    text = SRC_SKILLS.read_text(encoding="utf-8")
    skills, modules, subdomains, domains = [], [], [], []
    section = None  # ('skill', 等级) | 'module' | 'subdomain' | 'domain' | None
    for line in text.splitlines():
        if line.startswith("## "):
            h = line[3:].strip()
            if h.split("（")[0].strip() in LEVELS:
                section = ("skill", h.split("（")[0].strip())
            elif h.startswith("学习序列"):
                section = "module"
            elif h.startswith("子领域"):
                section = "subdomain"
            elif h.startswith("领域"):
                section = "domain"
            else:
                section = None
            continue
        cells = _cells(line)
        if cells is None or not cells or len(cells) < 3:
            continue
        head = cells[0].strip("`").strip()
        if head in ("id", "序列名", "子领域", "领域名"):  # 表头行
            continue
        if section and section[0] == "skill":
            if len(cells) < 8:
                raise ValueError(f"技能点行列数不足（应 8 列）：{line[:60]}")
            skills.append({
                "id": head,
                "name": _plain(cells[1]),
                "note": _plain(cells[2]),
                "level": section[1],
                "status": cells[3],
                "parents": _ids(cells[4]),
                "children": _ids(cells[5]),
                "subdomains": _ids(cells[6]),
                "source": cells[7] or "建库",
            })
        elif section == "module":
            seq = [x.strip().strip("`").strip() for x in cells[2].split(SEQ_SEP) if x.strip()]
            modules.append({"name": cells[0], "note": _plain(cells[1]), "skills": seq})
        elif section == "subdomain":
            if len(cells) < 3:
                raise ValueError(f"子领域行列数不足（应 3 列）：{line[:60]}")
            subdomains.append({
                "name": cells[0],
                "areas": _ids(cells[1]),
                "note": _plain(cells[2]),
            })
        elif section == "domain":
            domains.append({"name": cells[0], "prefix": cells[1],
                            "note": _plain(cells[2]),
                            "color": (cells[3].strip() if len(cells) > 3 else "")})
    if not skills:
        raise ValueError("未解析到任何技能点行——skills.md 格式可能被破坏")
    if not domains:
        raise ValueError("未解析到领域表——skills.md 缺少「## 领域」小节")
    return skills, modules, subdomains, domains


def merge_subskills(skills):
    """体系组合边 = 子节点声明 ∪ 父节点声明（两方向并集）。"""
    sub = {}
    for s in skills:
        if s["children"]:
            sub[s["id"]] = list(s["children"])
    for s in skills:
        for p in s["parents"]:
            sub.setdefault(p, [])
            if s["id"] not in sub[p]:
                sub[p].append(s["id"])
    return sub


def validate_skills(skills, modules, subdomains, domains, sub):
    errs, warns = [], []
    ids = [s["id"] for s in skills]
    idset = set(ids)
    if len(ids) != len(idset):
        dup = [i for i in ids if ids.count(i) > 1]
        errs.append(f"id 重复：{sorted(set(dup))}")
    dom_names = [d["name"] for d in domains]
    sd_names = [sd["name"] for sd in subdomains]
    for s in skills:
        sid = s["id"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", sid):
            errs.append(f"[{sid}] id 应为小写英文/数字/连字符")
        if s["level"] not in LEVELS:
            errs.append(f"[{sid}] 等级非法：{s['level']!r}")
        if s["status"] not in STATUS_CN2EN:
            errs.append(f"[{sid}] 状态非法：{s['status']!r}（应为 待攻克/学习中/已点亮）")
        for sd in s["subdomains"]:
            if sd not in sd_names:
                errs.append(f"[{sid}] 所属子领域不存在：{sd}")
        for p in s["parents"]:
            if p == sid:
                errs.append(f"[{sid}] 父节点不能是自己")
            elif p not in idset:
                errs.append(f"[{sid}] 父节点不存在：{p}")
        for c in s["children"]:
            if c == sid:
                errs.append(f"[{sid}] 子节点不能是自己")
            elif c not in idset:
                errs.append(f"[{sid}] 子节点不存在：{c}")

    def has_cycle(start):
        seen, stack = set(), [start]
        while stack:
            cur = stack.pop()
            for nxt in sub.get(cur, []):
                if nxt == start:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False
    for sid in sub:
        if has_cycle(sid):
            errs.append(f"[{sid}] 父子关系成环")
    mnames = [m["name"] for m in modules]
    if len(mnames) != len(set(mnames)):
        errs.append(f"学习序列重名：{[n for n in mnames if mnames.count(n) > 1]}")
    for m in modules:
        for sid in m["skills"]:
            if sid not in idset:
                errs.append(f"[序列 {m['name']}] 引用不存在的技能点：{sid}")
    if len(sd_names) != len(set(sd_names)):
        errs.append(f"子领域重名：{[n for n in sd_names if sd_names.count(n) > 1]}")
    for sd in subdomains:
        if not sd["areas"]:
            errs.append(f"[子领域 {sd['name']}] 所属领域为空")
        for a in sd["areas"]:
            if a not in dom_names:
                errs.append(f"[子领域 {sd['name']}] 所属领域不存在：{a}")
    if len(dom_names) != len(set(dom_names)):
        errs.append(f"领域重名：{[n for n in dom_names if dom_names.count(n) > 1]}")
    for dn in dom_names:
        members = domain_members(skills, subdomains, dn)
        if not members:
            warns.append(f"领域「{dn}」当前没有任何技能点（子领域聚合为空）")
    related = set(sub) | {c for v in sub.values() for c in v} | {p for s in skills for p in s["parents"]}
    orphans = [s["id"] for s in skills if not s["subdomains"] and s["id"] not in related]
    if orphans:
        warns.append(f"未挂子领域且无父子关系的技能点 {len(orphans)} 个：{'; '.join(orphans[:20])}")
    return errs, warns


def domain_members(skills, subdomains, dom_name):
    """领域技能成员 = 所属子领域挂到该领域的全部技能点（按技能点表顺序）。"""
    sd_areas = {sd["name"]: sd["areas"] for sd in subdomains}
    return [s["id"] for s in skills
            if any(dom_name in sd_areas.get(sd, []) for sd in s["subdomains"])]


def emit_skilltree(skills, modules, subdomains, domains, sub):
    L = [TOML_SKILLS_HEADER]
    L.append("# ---------- 技能点 ----------\n")
    for s in skills:
        L.append("[[skill]]")
        L.append(f'id = "{s["id"]}"')
        L.append(f'name = "{esc(s["name"])}"')
        L.append(f'note = "{esc(s["note"])}"')
        L.append(f'level = "{s["level"]}"')
        L.append(f'status = "{STATUS_CN2EN[s["status"]]}"')
        if sub.get(s["id"]):
            L.append("subskills = [" + ", ".join(f'"{x}"' for x in sub[s["id"]]) + "]")
        if s["subdomains"]:
            L.append("subdomains = [" + ", ".join(f'"{x}"' for x in s["subdomains"]) + "]")
        L.append("")
    L.append("# ---------- 学习序列 ----------\n")
    for m in modules:
        L.append("[[module]]")
        L.append(f'name = "{esc(m["name"])}"')
        L.append(f'note = "{esc(m["note"])}"')
        L.append("skills = [" + ", ".join(f'"{x}"' for x in m["skills"]) + "]")
        L.append("")
    L.append("# ---------- 子领域 ----------\n")
    for sd in subdomains:
        L.append("[[subdomain]]")
        L.append(f'name = "{esc(sd["name"])}"')
        L.append("areas = [" + ", ".join(f'"{x}"' for x in sd["areas"]) + "]")
        L.append(f'note = "{esc(sd["note"])}"')
        L.append("")
    L.append("# ---------- 领域 ----------\n")
    for d in domains:
        members = domain_members(skills, subdomains, d["name"])
        L.append("[[domain]]")
        L.append(f'name = "{esc(d["name"])}"')
        L.append(f'prefix = "{esc(d["prefix"])}"')
        L.append(f'note = "{esc(d["note"])}"')
        if d.get("color"):
            L.append(f'color = "{esc(d["color"])}"')
        L.append("skills = [" + ", ".join(f'"{x}"' for x in members) + "]")
        L.append("")
    TOML_SKILLS.write_text("\n".join(L), encoding="utf-8")


# ================================================================ 岗位清单（positions.md）

def parse_positions(dom_names, idset):
    """positions.md 全文一张表（领域/岗位/说明/技能点/参考年薪），直接扫描。

    第 5 列「参考年薪（万）」可选：格式 `数字` 或 `数字-数字`；— = 未录
    （首页「薪资 × 技能」模块：有薪资样本的岗位才进散点，无样本显示空态）。
    """
    text = SRC_POSITIONS.read_text(encoding="utf-8")
    positions = []
    for line in text.splitlines():
        cells = _cells(line)
        if cells is None or len(cells) < 4:
            continue
        if cells[0] == "领域":  # 表头
            continue
        positions.append({
            "domain": cells[0].strip(),
            "name": _plain(cells[1]),
            "note": _plain(cells[2]),
            "skills": _ids(cells[3]),
            "salary": None,
        })
        if len(cells) >= 5:
            raw = cells[4].strip()
            if raw and raw != "—":
                m = re.fullmatch(r"(\d+(?:\.\d+)?)(?:\s*[-~]\s*(\d+(?:\.\d+)?))?", raw)
                if m:
                    def _sal(s):
                        v = float(s)
                        return int(v) if v == int(v) else v  # 整数保持 int（75 而非 75.0）
                    positions[-1]["salary"] = [_sal(m.group(1)), _sal(m.group(2) or m.group(1))]
                else:
                    positions[-1]["salary"] = raw  # 非法格式原样留存，下面报错
    errs = []
    if not positions:
        errs.append("positions.md 未解析到任何岗位行")
    for p in positions:
        if p["domain"] not in dom_names:
            errs.append(f"[岗位 {p['name']}] 领域不存在：{p['domain']}")
        for sid in p["skills"]:
            if sid not in idset:
                errs.append(f"[岗位 {p['name']}] 技能点不存在：{sid}")
        if isinstance(p["salary"], str):
            errs.append(f"[岗位 {p['name']}] 参考年薪格式应为 数字 或 数字-数字（万，支持小数如 37.5）："
                        f"{p['salary']}")
            p["salary"] = None
    return positions, errs


def emit_positions(positions):
    L = [TOML_POSITIONS_HEADER]
    for p in positions:
        L.append("[[position]]")
        L.append(f'domain = "{esc(p["domain"])}"')
        L.append(f'name = "{esc(p["name"])}"')
        L.append(f'note = "{esc(p["note"])}"')
        L.append("skills = [" + ", ".join(f'"{x}"' for x in p["skills"]) + "]")
        if p.get("salary"):
            L.append(f'salary_min = {p["salary"][0]}')
            L.append(f'salary_max = {p["salary"][1]}')
        L.append("")
    TOML_POSITIONS.write_text("\n".join(L), encoding="utf-8")


# ================================================================ 文献学习记录（research.md）

def parse_research():
    text = SRC_RESEARCH.read_text(encoding="utf-8")
    item_rows, _ = parse_table(text, "学习记录", 4)
    ser_rows, _ = parse_table(text, "系列清单", 3)
    dir_rows, _ = parse_table(text, "方向说明", 2)
    if item_rows is None:
        raise ValueError("research.md 缺少「## 学习记录」小节")
    if ser_rows is None:
        raise ValueError("research.md 缺少「## 系列清单」小节")
    if dir_rows is None:
        raise ValueError("research.md 缺少「## 方向说明」小节")
    errs = []
    directions = [{"name": r[0], "note": _plain(r[1]), "series": []} for r in dir_rows]
    dir_names = [d["name"] for d in directions]
    if len(dir_names) != len(set(dir_names)):
        errs.append(f"方向重名：{[n for n in dir_names if dir_names.count(n) > 1]}")
    for r in ser_rows:
        dirname, sname, link = [c.strip() for c in r]
        if dirname not in dir_names:
            errs.append(f"[系列 {sname}] 方向不在「方向说明」表：{dirname}")
            continue
        if not sname or sname == "—":
            errs.append(f"[方向 {dirname}] 系列名为空")
            continue
        if link and link != "—":
            if not re.fullmatch(r"https?://\S+", link):
                errs.append(f"[系列 {sname}] 链接应为 http(s) URL：{link}")
        else:
            link = ""
        next(d for d in directions if d["name"] == dirname)["series"].append(
            {"name": _plain(sname), "link": link})
    ser_pairs = [(d["name"], s["name"]) for d in directions for s in d["series"]]
    if len(ser_pairs) != len(set(ser_pairs)):
        errs.append(f"同方向系列重名：{[p for p in ser_pairs if ser_pairs.count(p) > 1]}")
    items = []
    seen = set()
    for r in item_rows:
        date, dirname, title, minutes = r
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            errs.append(f"[{title}] 日期格式应为 YYYY-MM-DD：{date}")
        if dirname not in dir_names:
            errs.append(f"[{title}] 方向不在「方向说明」表：{dirname}")
        if (dirname, title) in seen:
            errs.append(f"重复条目：{dirname} / {title}")
        seen.add((dirname, title))
        item = {"date": date, "direction": dirname, "title": _plain(title)}
        if minutes and minutes != "—":
            if not re.fullmatch(r"\d+", minutes):
                errs.append(f"[{title}] 分钟应为整数或 —：{minutes}")
            else:
                item["minutes"] = int(minutes)
        items.append(item)
    by_dir = {}
    for it in items:
        by_dir.setdefault(it["direction"], []).append(it)
    for dn in dir_names:
        if not by_dir.get(dn):
            print(f"[警告] 方向「{dn}」暂无学习记录条目")
    return directions, by_dir, errs


def _skill_lines(sid, skmap, sub2dom, domcolor):
    """技能点预计算行（id/name/level/domain/color，未命中返回 None）。"""
    sk = skmap.get(sid)
    if not sk:
        return None
    L = [f'id = "{sid}"', f'name = "{esc(sk["name"])}"', f'level = "{sk["level"]}"']
    subs = sk["subdomains"]
    if subs:
        dom = sub2dom.get(subs[0], "")
        if dom:
            L.append(f'domain = "{esc(dom)}"')
            if domcolor.get(dom):
                L.append(f'color = "{domcolor[dom]}"')
    return L


def _skill_maps(skills, subdomains, domains):
    skmap = {s["id"]: s for s in skills}
    sub2dom = {sd["name"]: (sd["areas"][0] if sd["areas"] else "")
               for sd in subdomains}
    domcolor = {d["name"]: d["color"] for d in domains if d["color"]}
    return skmap, sub2dom, domcolor


def emit_research(directions, by_dir):
    L = [TOML_RESEARCH_HEADER]
    for d in directions:
        L.append("[[direction]]")
        L.append(f'name = "{esc(d["name"])}"')
        L.append(f'note = "{esc(d["note"])}"')
        L.append("")
        for s in d["series"]:
            L.append("[[direction.series]]")
            L.append(f'name = "{esc(s["name"])}"')
            if s["link"]:
                L.append(f'link = "{s["link"]}"')
            L.append("")
        for it in sorted(by_dir.get(d["name"], []), key=lambda i: i["date"], reverse=True):
            L.append("[[direction.item]]")
            L.append(f'title = "{esc(it["title"])}"')
            L.append(f'date = "{it["date"]}"')
            if "minutes" in it:
                L.append(f'minutes = {it["minutes"]}')
            L.append("")
    TOML_RESEARCH.write_text("\n".join(L), encoding="utf-8")


# ================================================================ 前沿论文（papers.md）

PAPERS_COLS = ["abbr", "title", "title_zh", "date", "source", "authors", "org",
               "link", "github", "project", "summary", "tags"]


def parse_papers(idset):
    """papers.md「## 论文清单」12 列表；校验简写唯一/日期/URL/标签映射。"""
    if not SRC_PAPERS.exists():
        sys.exit(f"[错误] 找不到 {SRC_PAPERS}（前沿论文台账）")
    text = SRC_PAPERS.read_text(encoding="utf-8")
    rows, _ = parse_table(text, "论文清单", 12)
    if rows is None:
        raise ValueError("papers.md 缺少「## 论文清单」小节")
    errs, warns = [], []
    papers, seen_abbr = [], set()
    for r in rows:
        d = dict(zip(PAPERS_COLS, r))
        if not d["abbr"] or d["abbr"] == "—":
            errs.append(f"论文简写不能为空：{r[1][:40] if len(r) > 1 else r}")
            continue
        if d["abbr"] in seen_abbr:
            errs.append(f"论文简写重复：{d['abbr']}")
        seen_abbr.add(d["abbr"])
        if not d["title"] or d["title"] == "—":
            errs.append(f"[{d['abbr']}] 英文标题为空")
        if d["date"] and d["date"] != "—":
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d["date"]):
                errs.append(f"[{d['abbr']}] 日期格式应为 YYYY-MM-DD：{d['date']}")
        else:
            d["date"] = ""
        for k in ("link", "github", "project"):
            if d[k] and d[k] != "—":
                if not re.fullmatch(r"https?://\S+", d[k]):
                    errs.append(f"[{d['abbr']}] {k} 应为 http(s) URL：{d[k]}")
            else:
                d[k] = ""
        tags = _ids(d["tags"])
        if not tags:
            warns.append(f"[{d['abbr']}] 领域标签为空（无法分组导航）")
        for t in tags:
            if t not in idset:
                warns.append(f"[{d['abbr']}] 标签「{t}」非现有技能点 id —— 自由标签，"
                             f"页面不生成技能直达链接")
        d["tags"] = tags
        papers.append(d)
    if not papers:
        errs.append("papers.md 未解析到任何论文行")
    dates = [p["date"] for p in papers if p["date"]]
    if dates != sorted(dates, reverse=True):
        warns.append("papers.md 未按日期新→旧排序（建议调整行序）")
    return papers, errs, warns


def emit_papers(papers, skills, subdomains, domains):
    # 标签分组预计算：命中技能点的标签带技能名/等级/所属领域/领域色
    skmap = {s["id"]: s for s in skills}
    sub2dom = {sd["name"]: (sd["areas"][0] if sd["areas"] else "")
               for sd in subdomains}
    domcolor = {d["name"]: d["color"] for d in domains if d["color"]}
    groups = {}
    for p in papers:
        for t in p["tags"]:
            groups.setdefault(t, []).append(p["abbr"])
    tag_rows = []
    for t, abbrs in groups.items():
        sk = skmap.get(t)
        row = {"id": t, "count": len(abbrs), "papers": abbrs}
        if sk:
            row["skill"] = sk["name"]
            row["level"] = sk["level"]
            subs = sk["subdomains"]
            if subs:
                dom = sub2dom.get(subs[0], "")
                if dom:
                    row["domain"] = dom
                    if domcolor.get(dom):
                        row["color"] = domcolor[dom]
        tag_rows.append(row)
    tag_rows.sort(key=lambda r: (-r["count"], r["id"]))
    L = [TOML_PAPERS_HEADER]
    for p in papers:
        L.append("[[paper]]")
        L.append(f'abbr = "{esc(p["abbr"])}"')
        L.append(f'title = "{esc(_plain(p["title"]))}"')
        L.append(f'title_zh = "{esc(_plain(p["title_zh"]))}"')
        if p["date"]:
            L.append(f'date = "{p["date"]}"')
        L.append(f'source = "{esc(p["source"])}"')
        L.append(f'authors = "{esc(_plain(p["authors"]))}"')
        L.append(f'org = "{esc(_plain(p["org"]))}"')
        if p["link"]:
            L.append(f'link = "{p["link"]}"')
        if p["github"]:
            L.append(f'github = "{p["github"]}"')
        if p["project"]:
            L.append(f'project = "{p["project"]}"')
        L.append(f'summary = "{esc(_plain(p["summary"]))}"')
        if p["tags"]:
            L.append("tags = [" + ", ".join(f'"{t}"' for t in p["tags"]) + "]")
        L.append("")
    L.append("# ---- 标签分组（预计算）：id = 技能点 id 或自由标签；命中技能点时带")
    L.append("#      skill=技能名/level=等级/domain=首领域/color=领域主题色（可省）；")
    L.append("#      papers = 组内论文简写（=上方 [[paper]].abbr）；组序 = 篇数降序→id 字典序")
    for tr in tag_rows:
        L.append("[[tag]]")
        L.append(f'id = "{esc(tr["id"])}"')
        if "skill" in tr:
            L.append(f'skill = "{esc(tr["skill"])}"')
            L.append(f'level = "{tr["level"]}"')
            if "domain" in tr:
                L.append(f'domain = "{esc(tr["domain"])}"')
            if "color" in tr:
                L.append(f'color = "{tr["color"]}"')
        L.append(f'count = {tr["count"]}')
        L.append("papers = [" + ", ".join(f'"{a}"' for a in tr["papers"]) + "]")
        L.append("")
    TOML_PAPERS.write_text("\n".join(L), encoding="utf-8")


# ================================================================ 外部资源导航（resources.md）

RES_TYPES = ["博客", "专栏", "学术", "公号", "视频", "开源项目", "文档", "社区", "课程"]


def parse_resources(idset):
    """resources.md「## 资源清单」6 列表；校验 id/类型/链接/技能点映射。"""
    if not SRC_RESOURCES.exists():
        sys.exit(f"[错误] 找不到 {SRC_RESOURCES}（外部资源导航台账）")
    text = SRC_RESOURCES.read_text(encoding="utf-8")
    rows, _ = parse_table(text, "资源清单", 6)
    if rows is None:
        raise ValueError("resources.md 缺少「## 资源清单」小节")
    errs, warns = [], []
    resources, seen_ids = [], set()
    for r in rows:
        rid, name, rtype, link, note, tags = [c.strip() for c in r]
        if not rid or rid == "—":
            errs.append(f"资源 id 不能为空：{name[:30]}")
            continue
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", rid):
            errs.append(f"[{rid}] id 应为小写英文/数字/连字符")
        if rid in seen_ids:
            errs.append(f"资源 id 重复：{rid}")
        seen_ids.add(rid)
        if not name or name == "—":
            errs.append(f"[{rid}] 名称为空")
        if rtype == "论文":
            errs.append(f"[{rid}] 论文类请走 sources/papers.md，不在此表维护")
        elif rtype not in RES_TYPES:
            errs.append(f"[{rid}] 类型非法：{rtype}（应为 {'/'.join(RES_TYPES)}）")
        if link and link != "—":
            if not re.fullmatch(r"https?://\S+", link):
                errs.append(f"[{rid}] 链接应为 http(s) URL：{link}")
        else:
            link = ""
        skills = _ids(tags)
        if not skills:
            warns.append(f"[{rid}] 未关联技能点（建议补充，页面将不渲染技能 chip）")
        for sid in skills:
            if sid not in idset:
                errs.append(f"[{rid}] 关联技能点不存在：{sid}")
        resources.append({"id": rid, "name": _plain(name), "type": rtype,
                          "link": link, "note": _plain(note), "skills": skills})
    if not resources:
        errs.append("resources.md 未解析到任何资源行")
    return resources, errs, warns


def emit_resources(resources, skills, subdomains, domains, papers):
    skmap, sub2dom, domcolor = _skill_maps(skills, subdomains, domains)
    L = [TOML_RESOURCES_HEADER]
    for r in resources:
        L.append("[[resource]]")
        L.append(f'id = "{r["id"]}"')
        L.append(f'name = "{esc(r["name"])}"')
        L.append(f'type = "{r["type"]}"')
        if r["link"]:
            L.append(f'link = "{r["link"]}"')
        L.append(f'note = "{esc(r["note"])}"')
        for sid in r["skills"]:
            lines = _skill_lines(sid, skmap, sub2dom, domcolor)
            if lines:
                L.append("[[resource.skill]]")
                L.extend(lines)
                L.append("")
        L.append("")
    # ---- 技能 ↔ 资源反向索引（用户 2026-11-25 要求：技能文章页自动展示参考资源）
    # 唯一手工源 = resources.md「关联技能点」列 + papers.md「标签」列，零双份维护；
    # [[skill_resource]] id = 技能点 id；paper = 关联论文 abbr 数组（须先于子表）；
    # [[skill_resource.res]] name/type/link（无一手链接则省 link，页面渲染虚线）；
    # 渲染：技能讲解文章页（/skills/<id>/）「参考资源」chips
    s2r = {}
    for r in resources:
        for sid in r["skills"]:
            s2r.setdefault(sid, {"res": [], "paper": []})["res"].append(
                {"name": r["name"], "type": r["type"], "link": r["link"]})
    for p in papers:
        for t in p["tags"]:
            if t in skmap:
                s2r.setdefault(t, {"res": [], "paper": []})["paper"].append(p["abbr"])
    for sid in sorted(s2r):
        row = s2r[sid]
        L.append("[[skill_resource]]")
        L.append(f'id = "{sid}"')
        if row["paper"]:
            L.append("paper = [" + ", ".join(f'"{a}"' for a in row["paper"]) + "]")
        for res in row["res"]:
            L.append("[[skill_resource.res]]")
            L.append(f'name = "{esc(res["name"])}"')
            L.append(f'type = "{res["type"]}"')
            if res["link"]:
                L.append(f'link = "{res["link"]}"')
        L.append("")
    TOML_RESOURCES.write_text("\n".join(L), encoding="utf-8")


# ================================================================ 内容库（sources/content/）

LIB_SECTIONS = ("skills", "paper-notes", "posts", "research", "interview")
POSTS_TOPICS = ["前沿研究", "工程优化", "行业跟踪", "面试题库"]
PUBLISH_TAG = "# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】"


def ensure_skill_docs(skills):
    """技能点骨架补齐（2026-11-26 用户定标准流程）。

    skilltree 每个技能点在 sources/content/skills/ 都要有一篇文档；入库尚无
    源文件时自动生成空正文骨架（front matter 完整：description 取 note 真实
    数据、v1、当天日期），后续 parse_library → emit_library 照常发布——
    技能墙标签即时可点，正文由后续撰写（手改即正常版本流转）。
    幂等：源文件已存在一律不覆盖。
    """
    root = SRC_CONTENT / "skills"
    root.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    made = []
    for s in skills:
        f = root / f"{s['id']}.md"
        if f.exists():
            continue
        note = str(s.get("note", "")).replace('"', '\\"').replace("\n", " ")
        desc = note or f"{s['name']}（{s['level']}）技能点讲解，正文待撰写。"
        f.write_text(
            f'+++\ndescription = "{desc}"\nversion = 1\n'
            f'updated = "{today}"\nmath = false\n+++\n',
            encoding="utf-8")
        made.append(s["id"])
    if made:
        print(f"[ok] 骨架补齐：{len(made)} 个技能点自动生成空正文文档"
              f"（sources/content/skills/，正文待撰写）")


def parse_library(idset, dom_names, dir_names, paper_abbrs, item_titles):
    """sources/content/ 内容库校验：命名规范 / front matter / 版本 / 引用存在性。

    四板块（子目录名 = 站内 section）：skills/（<id>.md，每技能一篇讲解）、
    paper-notes|posts|research/（yyyy-mm-dd-<slug>.md）。约定详见
    sources/content/README.md。
    """
    errs, warns = [], []
    lib = {sec: [] for sec in LIB_SECTIONS}
    seen_names = set()
    for sec in LIB_SECTIONS:
        d = SRC_CONTENT / sec
        if not d.exists():
            errs.append(f"内容库缺少目录：sources/content/{sec}/")
            continue
        for f in sorted(d.glob("*.md")):
            fname = f.stem
            rel = f"sources/content/{sec}/{fname}.md"
            if fname == "_index":
                warns.append(f"[{rel}] 内容库不放 _index.md（板块页手写在"
                             f" site/content/{sec}/_index.md）")
                continue
            if fname in seen_names:
                errs.append(f"[{rel}] 文件名与库内其它文章重复（全库 slug 唯一）")
            seen_names.add(fname)
            text = f.read_text(encoding="utf-8")
            if sec == "skills":
                if fname not in idset:
                    errs.append(f"[{rel}] 文件名应为技能库现有技能点 id：{fname}")
                    continue
            else:
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*", fname):
                    errs.append(f"[{rel}] 文件名应为 yyyy-mm-dd-<slug>.md"
                                f"（slug 小写英文连字符，与 front matter date 一致）")
                    continue
            if not text.startswith("+++"):
                errs.append(f"[{rel}] 缺少 +++ TOML front matter")
                continue
            parts = text.split("+++", 2)
            if len(parts) < 3 or not parts[1].strip():
                errs.append(f"[{rel}] front matter 块不完整（+++ … +++）")
                continue
            fm_text, body = parts[1].strip("\n"), parts[2].lstrip("\n")
            try:
                fm = tomllib.loads(fm_text)
            except tomllib.TOMLDecodeError as e:
                errs.append(f"[{rel}] front matter TOML 解析失败：{e}")
                continue
            rec = {"rel": rel, "fname": fname, "sec": sec, "fm": fm,
                   "fm_text": fm_text, "body": body}
            # ---- 通用字段
            if "source" in fm:
                errs.append(f"[{rel}] source 字段由发布链自动注入，请勿手填")
            if not str(fm.get("description", "") or "").strip():
                warns.append(f"[{rel}] 未填 description（建议一句话导读）")
            if not isinstance(fm.get("draft", False), bool):
                errs.append(f"[{rel}] draft 应为 true/false")
            if "math" in fm and not isinstance(fm["math"], bool):
                errs.append(f"[{rel}] math 应为 true/false")
            ver = fm.get("version", 1)
            if not isinstance(ver, int) or ver < 1:
                errs.append(f"[{rel}] version 应为 ≥1 的整数：{ver!r}")
            else:
                rec["version"] = ver
            if sec == "skills":
                for k in ("title", "skill_id", "level", "status"):
                    if k in fm:
                        errs.append(f"[{rel}] skills/ 禁填 {k}"
                                    f"（由技能库台账注入，改 sources/skills.md）")
                upd = str(fm.get("updated", "") or "")
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", upd):
                    errs.append(f"[{rel}] skills/ 必填 updated（YYYY-MM-DD，修订时同步改）")
                else:
                    rec["updated"] = upd
            else:
                if not str(fm.get("title", "") or "").strip():
                    errs.append(f"[{rel}] 缺少 title")
                dstr = str(fm.get("date", "") or "")
                if not dstr:
                    errs.append(f"[{rel}] 缺少 date（应与文件名日期一致）")
                elif dstr != fname[:10]:
                    errs.append(f"[{rel}] date({dstr}) 与文件名日期({fname[:10]})不一致")
                upd = str(fm.get("updated", "") or "")
                if not upd:
                    upd = dstr
                if upd and dstr and upd < dstr:
                    errs.append(f"[{rel}] updated({upd}) 早于 date({dstr})")
                if upd:
                    rec["updated"] = upd
            # ---- 板块特有
            if sec == "paper-notes":
                if "paper" in fm:
                    ab = str(fm["paper"])
                    if ab not in paper_abbrs:
                        errs.append(f"[{rel}] paper 不在论文台账（sources/papers.md）：{ab}")
                    else:
                        rec["paper"] = ab
            elif sec in ("posts", "interview"):
                for key, allowed, label in (
                        ("categories", dom_names, "八大领域名"),
                        ("levels", LEVELS, "五级"),
                        ("topics", POSTS_TOPICS, "四专题")):
                    vals = fm.get(key, [])
                    if not isinstance(vals, list):
                        vals = [vals]
                    for v in vals:
                        if str(v) not in allowed:
                            errs.append(f"[{rel}] {key} 应为{label}之一：{v}")
                    if key == "categories" and not vals:
                        warns.append(f"[{rel}] 未填 categories（建议五维分类至少挂领域）")
            elif sec == "research":
                dr = str(fm.get("direction", "") or "")
                if not dr:
                    errs.append(f"[{rel}] research/ 必填 direction（九大研究方向）")
                elif dr not in dir_names:
                    errs.append(f"[{rel}] direction 不在 research.md 方向说明表：{dr}")
                else:
                    rec["direction"] = dr
                if "minutes" in fm:
                    mn = fm["minutes"]
                    if not isinstance(mn, int) or mn <= 0:
                        errs.append(f"[{rel}] minutes 应为正整数：{mn!r}")
                ttl = str(fm.get("title", "") or "")
                if ttl and ttl not in item_titles:
                    warns.append(f"[{rel}] title 未在 sources/research.md 学习记录登记"
                                 f"（研究页 tab 不会链接本文）")
            lib[sec].append(rec)
    return lib, errs, warns


def skill_update_times():
    """技能最后修订时间（精确到分钟，YYYY-MM-DD HH:MM）——首页「最近更新」排序依据。

    updated 只有日期粒度，392 个技能里 386 个同为 2026-12-13，
    直接按 updated/version 排序会退化成标题字典序（2D 目标检测排第一）。
    规则：工作区有未提交改动的技能 → 当前时间；否则 → 该技能最后一次 git 提交时间。
    这样刚改完还没提交的技能也能立刻排到最前，提交后结果稳定可复现。
    """
    def fmt(s):
        try:
            return datetime.fromisoformat(str(s)).strftime("%Y-%m-%d %H:%M")
        except Exception:
            return str(s)[:16]

    times, changed = {}, set()
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--", "sources/content/skills/"],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        ).stdout
        for line in out.splitlines():
            p = line[3:].strip().split(" -> ")[-1]
            if p.endswith(".md"):
                changed.add(Path(p).stem)
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["git", "log", "--format=%cI", "--name-only", "--", "sources/content/skills/"],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        ).stdout
        cur = ""
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            if re.match(r"^\d{4}-\d{2}-\d{2}T", line):
                cur = line
                continue
            if line.startswith("sources/content/skills/") and line.endswith(".md"):
                sid = Path(line).stem
                if sid not in times:
                    times[sid] = fmt(cur)
    except Exception:
        pass
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    for sid in changed:
        times[sid] = now
    return times


def emit_library(lib, skills):
    """发布内容库 → site/content/ 对应板块（发布副本勿手改；幂等）。

    - skills/<id>.md → site/content/skills/<id>/index.md：front matter 由
      skilltree 注入（title/skill_id/level/status/date=updated）
    - 其余三板块：同名复制，front matter 原文 + 注入 source；生成注释打标
    - 僵尸清理：带 PUBLISH_TAG 的站内副本若源头已删 → 删除；无标记手写页保留并警告
    - draft 不发布；内容一致跳过（幂等）
    """
    skmap = {s["id"]: s for s in skills}
    stamps = skill_update_times()
    pub_root = SITE / "content"
    expect = {sec: {} for sec in LIB_SECTIONS}
    n_draft = 0
    for sec in LIB_SECTIONS:
        for rec in lib[sec]:
            if rec["fm"].get("draft"):
                n_draft += 1
                continue
            fname, body = rec["fname"], rec["body"]
            if sec == "skills":
                sk = skmap.get(fname)
                if not sk:
                    continue
                # date 封顶到 UTC 今天：作者在 UTC+8 写的"今天"在 Actions 的
                # UTC 环境里可能是"明天"，Hugo 默认跳过未来日期页面导致 404。
                # 排序用 date、真实修订时间仍保留在 updated，故封顶无副作用。
                upd_raw = rec.get("updated", "2026-11-25")
                utc_today = datetime.utcnow().date().isoformat()
                pub_date = upd_raw if upd_raw <= utc_today else utc_today
                fm_out = [
                    PUBLISH_TAG,
                    f'title = "{esc(sk["name"])}"',
                    f'skill_id = "{fname}"',
                    f'level = "{sk["level"]}"',
                    f'status = "{STATUS_CN2EN.get(sk.get("status", ""), "planned")}"',
                    f'date = "{pub_date}"',
                    f'updated = "{upd_raw}"',
                    f'updated_at = "{stamps.get(fname, upd_raw + " 00:00")}"',
                    f"version = {rec.get('version', 1)}",
                ]
                desc = str(rec["fm"].get("description", "") or "")
                if desc:
                    fm_out.append(f'description = "{esc(desc)}"')
                if "math" in rec["fm"]:
                    fm_out.append(f"math = {'true' if rec['fm']['math'] else 'false'}")
                # 公开站点不暴露任何源文件路径（含仓库内相对路径）
                text = "+++\n" + "\n".join(fm_out) + "\n+++\n\n" + body
                dest = pub_root / "skills" / fname / "index.md"
            else:
                inject = f'source = "sources/content/{sec}/{fname}.md"'
                text = ("+++\n" + PUBLISH_TAG + "\n" + rec["fm_text"] + "\n"
                        + inject + "\n+++\n\n" + body)
                dest = pub_root / sec / f"{fname}.md"
            expect[sec][dest] = text
    n_pub, n_skip, removed = 0, 0, []
    for sec in LIB_SECTIONS:
        dests = expect[sec]
        if sec == "skills":
            root = pub_root / "skills"
            existing = list(root.glob("*/index.md")) if root.exists() else []
        else:
            root = pub_root / sec
            existing = list(root.glob("*.md")) if root.exists() else []
        for old in existing:
            if old.stem == "_index":
                continue
            try:
                head = old.read_text(encoding="utf-8")[:600]
            except OSError:
                continue
            if PUBLISH_TAG in head:
                if old not in dests:
                    old.unlink()
                    removed.append(str(old.relative_to(ROOT)))
                    if sec == "skills" and old.parent.exists() \
                            and not any(old.parent.iterdir()):
                        old.parent.rmdir()
            else:
                print(f"[警告] {old.relative_to(ROOT)} 疑似手写页面（无发布标记，保留）"
                      f"——正式内容请迁入 sources/content/{sec}/")
        for dest, text in sorted(dests.items()):
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.read_text(encoding="utf-8") == text:
                n_skip += 1
                continue
            dest.write_text(text, encoding="utf-8")
            n_pub += 1
    total = sum(len(v) for v in lib.values())
    print(f"[ok] 内容库 {total} 篇：发布 {n_pub} 新增 / {n_skip} 未变"
          f"（draft {n_draft} 篇未发布）")
    if removed:
        print(f"[ok] 清理失效发布副本 {len(removed)} 个：")
        for r in removed:
            print(f"      {r}")


# ---------------------------------------------------------------- 生成 md（--init-md 恢复用）

MD_HEADER = """\
# 技能点台账（技能库文档 / Skills Table）—— 唯一数据源，VSCode 直接编辑

> **本表是技能库的唯一数据源**：手动调整直接改本表（markdown 表格），
> Agent 之后的更新与优化均以本表为准。改完运行
> `python3 scripts/sync.py && cd site && hugo`，`site/data/skilltree.toml`
> 与站点自动刷新；改动版本自动快照到 `sources/history/`。
>
> ⚠ 内网加密软件会破坏被 Excel/WPS 等打开过的二进制文件，
> 技能库一律用本 markdown 表维护（纯文本，VSCode 编辑不触发加密），
> 不要转存 xlsx。表坏了用 `python3 scripts/sync.py --init-md` 从 toml 重建。

## 知识体系结构（四层）

**领域**（人工智能 / 大小模型 / 自动驾驶 / 具身智能 / AI Agent / 工具平台）
→ **子领域**（如 机器学习 / 感知 / 大脑 / 工具调用…，可跨领域）
→ **技能体系**（= 复合技能，用「子节点」组合原子技能，如 数据结构与算法）
→ **原子技能**（拆到最基本，如 linux / git / docker）。
每个技能点另有等级（入门/基础/进阶/高阶/资深，入门=原子级知识点）与状态（待攻克/学习中/已点亮）。

## 手动调整方法

- **改状态**：把「待攻克」改成「学习中」或「已点亮」
- **改名称/要点**：直接改单元格文字；等级 = 移动到对应小节（入门/基础/进阶/高阶/资深）
- **新增技能点**：在对应等级小节表末加一行，id 用小写英文连字符（如 `my-skill`），
  「所属子领域」填子领域名（分号分隔可多个；不确定时留「—」由 Agent 判断）
- **删除技能点**：整行删除（被序列/体系引用时同步脚本会提示清理）
- **技能体系（组合）**：在体系行「子节点」填成员 id，或在成员行「父节点」填体系 id
  （分号分隔，两方向任填其一，同步取并集）
- **调归属/子领域/领域**：技能点归属改「所属子领域」列；子领域定义与跨领域
  归属改文末「子领域」表；领域本身改「领域」表（领域技能成员自动聚合，无需手填）

当前共 **{total}** 个技能点（已点亮 {done} / 学习中 {learning} / 待攻克 {planned}）。
"""


def emit_md(skills, modules, subdomains, domains, sub):
    parents_of = {}
    for pid, ch in sub.items():
        for c in ch:
            parents_of.setdefault(c, []).append(pid)

    def cell(text):
        return text.replace("|", "\\|") or "—"

    L = [MD_HEADER.format(
        total=len(skills),
        done=sum(1 for s in skills if s["status"] == "已点亮"),
        learning=sum(1 for s in skills if s["status"] == "学习中"),
        planned=sum(1 for s in skills if s["status"] == "待攻克"),
    )]
    for lv in LEVELS:
        rows = [s for s in skills if s["level"] == lv]
        L.append(f"## {lv}（{len(rows)}）")
        L.append("")
        L.append("| id | 技能 | 学习要点 | 状态 | 父节点 | 子节点 | 所属子领域 | 来源 |")
        L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for s in rows:
            L.append(f"| `{s['id']}` | {cell(s['name'])} | {cell(s['note'])} | {s['status']} | "
                     f"{cell(SPLIT.join(parents_of.get(s['id'], [])))} | "
                     f"{cell(SPLIT.join(sub.get(s['id'], [])))} | "
                     f"{cell(SPLIT.join(s['subdomains']))} | {cell(s['source'])} |")
        L.append("")
    L.append("## 学习序列（module，技能序列按学习顺序用 → 分隔）")
    L.append("")
    L.append("| 序列名 | 说明 | 技能序列 |")
    L.append("| --- | --- | --- |")
    for m in modules:
        L.append(f"| {cell(m['name'])} | {cell(m['note'])} | "
                 f"{' → '.join(m['skills'])} |")
    L.append("")
    L.append("## 子领域（subdomain，技能归属在技能点表「所属子领域」列维护）")
    L.append("")
    L.append("| 子领域 | 所属领域 | 说明 |")
    L.append("| --- | --- | --- |")
    for sd in subdomains:
        L.append(f"| {cell(sd['name'])} | {cell(SPLIT.join(sd['areas']))} | {cell(sd['note'])} |")
    L.append("")
    L.append("## 领域（domain，技能成员由子领域聚合反查生成；色 = 主题领域色，可省略由前端色板轮转）")
    L.append("")
    L.append("| 领域名 | 前缀 | 说明 | 色 |")
    L.append("| --- | --- | --- | --- |")
    for d in domains:
        L.append(f"| {cell(d['name'])} | {cell(d['prefix'])} | {cell(d['note'])} | {cell(d.get('color', ''))} |")
    L.append("")
    SRC_SKILLS.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- init-md：从 toml 重建

def init_md():
    tree = tomllib.loads(TOML_SKILLS.read_text(encoding="utf-8"))
    skills_t = tree["skill"]
    modules_t = tree.get("module", [])
    subdomains_t = tree.get("subdomain", [])
    domains_t = tree["domain"]
    children_of = {s["id"]: s.get("subskills", []) for s in skills_t}
    parents_of = {}
    for pid, ch in children_of.items():
        for c in ch:
            parents_of.setdefault(c, []).append(pid)
    # 来源列：从现有 md 提取（若有）
    src_of = {}
    if SRC_SKILLS.exists():
        for m in re.finditer(r"^\| `([a-z0-9-]+)` \|.*\| ([^|]+) \|$", SRC_SKILLS.read_text(encoding="utf-8"), re.M):
            src_of[m.group(1)] = m.group(2).strip()
    skills = [{
        "id": s["id"], "name": s["name"], "note": s["note"], "level": s["level"],
        "status": STATUS_EN2CN[s["status"]], "subdomains": s.get("subdomains", []),
        "parents": parents_of.get(s["id"], []), "children": children_of.get(s["id"], []),
        "source": src_of.get(s["id"], "建库"),
    } for s in skills_t]
    modules = [{"name": m["name"], "note": m["note"], "skills": m["skills"]} for m in modules_t]
    subdomains = [{"name": sd["name"], "areas": sd["areas"], "note": sd["note"]} for sd in subdomains_t]
    domains = [{"name": d["name"], "prefix": d["prefix"], "note": d["note"],
                "color": d.get("color", "")} for d in domains_t]
    sub = merge_subskills(skills)
    emit_md(skills, modules, subdomains, domains, sub)
    print(f"[ok] 已从 toml 重建 {SRC_SKILLS.relative_to(ROOT)}（{len(skills)} 技能点）。"
          f"后续日常同步：python3 scripts/sync.py")


# ---------------------------------------------------------------- 快照归档（版本追溯）

def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracked_files():
    """追踪范围：sources/ 全部 md（含 content/、interview/ 等子目录，
    history/ 本身除外）+ site/content/**/*.md。"""
    files = [SRC_SKILLS, SRC_POSITIONS, SRC_RESEARCH]
    src = ROOT / "sources"
    if src.is_dir():
        for f in sorted(src.rglob("*.md")):
            if "history" in f.relative_to(src).parts:
                continue  # 快照本体不参与快照
            if f not in files:
                files.append(f)
    content = SITE / "content"
    if content.is_dir():
        files += sorted(content.rglob("*.md"))
    return [f for f in files if f.is_file()]


def archive(only=False):
    """与上次快照不同的受跟踪 md 存副本到 sources/history/，更新台账。"""
    HIST.mkdir(parents=True, exist_ok=True)
    ledger = {}
    if LEDGER.exists():
        try:
            ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            ledger = {}
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    saved = []
    for f in tracked_files():
        rel = f.relative_to(ROOT)
        key = str(rel)
        h = _sha256(f)
        if ledger.get(key) == h:
            continue
        parts = list(rel.parts)
        if parts[0] == "sources":
            parts = parts[1:]
        stem = parts[-1][:-3] if parts[-1].endswith(".md") else parts[-1]
        dest_dir = HIST.joinpath(*parts[:-1], stem)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{ts}.md"
        n = 1
        while dest.exists():  # 同秒防撞
            n += 1
            dest = dest_dir / f"{ts}-{n}.md"
        shutil.copy2(f, dest)
        ledger[key] = h
        saved.append(f"{key} → {dest.relative_to(ROOT)}")
    LEDGER.write_text(json.dumps(ledger, ensure_ascii=False, indent=1, sort_keys=True),
                      encoding="utf-8")
    if saved:
        print(f"[ok] 快照归档 {len(saved)} 个文件（sources/history/）：")
        for s in saved:
            print(f"      {s}")
    else:
        print("[ok] 无内容变化，未产生新快照")
    return len(saved)


# ---------------------------------------------------------------- main

# ============================================================ 题库导航数据（interview_nav.toml）
def emit_interview_nav():
    """从 sources/content/interview/*.md 生成题库左侧导航数据：
       岗位 → 章节（description 括号内章节名）→ 题目（题号/题干/slug/技能点）。
       供 layouts/interview/single.html 左侧导航栏使用。生成物勿手改。"""
    import re as _re
    src = ROOT / "sources" / "content" / "interview"
    out = SITE / "data" / "interview_nav.toml"
    if not src.is_dir():
        return
    job_order = ["VLA 算法工程师", "具身智能算法工程师"]  # 题库既定顺序
    groups = {}  # position -> chapter -> [question]
    for f in sorted(src.glob("*.md")):
        text = f.read_text(encoding="utf-8")
        fm = _re.match(r"\+\+\+(.*?)\+\+\+", text, _re.S)
        if not fm:
            continue
        head = fm.group(1)

        def gv(key):
            m = _re.search(r'^%s\s*=\s*"(.*?)"\s*$' % _re.escape(key), head, _re.M)
            return m.group(1) if m else ""

        title, desc = gv("title"), gv("description")
        pos = gv("position") or "其他"
        tm = _re.search(r"·\s*(\d+(?:\.\d+)*)\s", title)
        num = tm.group(1) if tm else ""
        cm = _re.search(r"（([^（）]+)）\s*$", desc)
        chapter = cm.group(1) if cm else "其他"
        qtext = _re.sub(r"^.*?·\s*\d+(?:\.\d+)*\s*", "", title).strip()[:34]
        tags = []
        mm = _re.search(r"^tags\s*=\s*\[(.*?)\]", head, _re.M)
        if mm:
            tags = [x.strip().strip('"') for x in mm.group(1).split(",") if x.strip()]
        groups.setdefault(pos, {}).setdefault(chapter, []).append(
            {"num": num, "title": qtext, "slug": f.stem, "tags": tags})

    def nkey(q):
        try:
            return tuple(int(x) for x in q["num"].split("."))
        except ValueError:
            return (999,)

    def esc(x):
        return str(x).replace("\\", "\\\\").replace('"', '\\"')

    L = [
        "# 题库左侧导航数据 —— 本文件由 scripts/sync.py 从 sources/content/interview/ 生成",
        "# 【勿手改】增删题目请改 sources/content/interview/*.md 后运行 python3 scripts/sync.py",
        "# 结构：position(岗位) → chapter(章节) → question(num 题号/title 题干/slug URL/tags 技能点)",
        "",
    ]
    positions = [p for p in job_order if p in groups] + [p for p in sorted(groups) if p not in job_order]
    for pos in positions:
        chapters = groups[pos]
        total = sum(len(v) for v in chapters.values())
        L += ["[[position]]", 'name = "%s"' % esc(pos), "count = %d" % total, ""]
        for ch, qs in chapters.items():
            qs.sort(key=nkey)
            L += ["  [[position.chapter]]", '  name = "%s"' % esc(ch),
                  "  count = %d" % len(qs), ""]
            for q in qs:
                L += ["    [[position.chapter.question]]",
                      '    num = "%s"' % esc(q["num"]),
                      '    title = "%s"' % esc(q["title"]),
                      '    slug = "%s"' % esc(q["slug"]),
                      "    tags = [%s]" % ", ".join('"%s"' % esc(t) for t in q["tags"]),
                      ""]
    out.write_text("\n".join(L), encoding="utf-8")
    print("[ok] 题库导航：%d 岗位 / %d 章节 → %s" % (
        len(positions), sum(len(v) for v in groups.values()), out.relative_to(ROOT)))


def main():
    if "--init-md" in sys.argv:
        init_md()
        archive()
        return
    if "--archive-only" in sys.argv:
        archive(only=True)
        return
    if not SRC_SKILLS.exists():
        sys.exit(f"[错误] 找不到 {SRC_SKILLS}。恢复方式：python3 scripts/sync.py --init-md")
    try:
        skills, modules, subdomains, domains = parse_skills()
    except ValueError as e:
        sys.exit(f"[错误] skills.md 解析失败：{e}\n"
                 f"若表格被改坏无法修复，可从 toml 重建（会丢失未同步的编辑）：\n"
                 f"    python3 scripts/sync.py --init-md")
    sub = merge_subskills(skills)
    errs, warns = validate_skills(skills, modules, subdomains, domains, sub)
    for w in warns:
        print(f"[警告] {w}")
    idset = {s["id"] for s in skills}
    dom_names = [d["name"] for d in domains]

    positions, p_errs = parse_positions(dom_names, idset)
    errs += p_errs
    directions, by_dir, r_errs = parse_research()
    errs += r_errs
    papers, pp_errs, pp_warns = parse_papers(idset)
    errs += pp_errs
    for w in pp_warns:
        print(f"[警告] {w}")
    resources, res_errs, res_warns = parse_resources(idset)
    errs += res_errs
    for w in res_warns:
        print(f"[警告] {w}")
    # 用户铁律（2026-11-25）：任何被引用的外部资源都要登记到 resources.md——
    # 研究系列清单里出现的链接必须能在资源表找到同链接行，防两表漂移
    res_links = {r["link"] for r in resources if r["link"]}
    for d in directions:
        for s in d["series"]:
            if s["link"] and s["link"] not in res_links:
                errs.append(f"[系列 {s['name']}] 链接未登记到 resources.md：{s['link']}"
                            f"（任何被引用的外部资源都要记录到 sources/resources.md）")
    if errs:
        for e in errs:
            print(f"[错误] {e}")
        sys.exit(f"校验未通过，共 {len(errs)} 处错误——未生成任何文件")

    ensure_skill_docs(skills)
    lib, lib_errs, lib_warns = parse_library(
        idset, dom_names, [d["name"] for d in directions],
        {p["abbr"] for p in papers},
        {it["title"] for its in by_dir.values() for it in its})
    if lib_errs:
        for e in lib_errs:
            print(f"[错误] {e}")
        sys.exit(f"校验未通过，共 {len(lib_errs)} 处错误——未生成任何文件")
    for w in lib_warns:
        print(f"[警告] {w}")

    print(f"[ok] 校验通过：技能 {len(skills)} 点（体系 {len(sub)} 个）/ {len(modules)} 序列 / "
          f"{len(subdomains)} 子领域 / {len(domains)} 领域 / 岗位 {len(positions)} 个 / "
          f"研究 {sum(len(v) for v in by_dir.values())} 条 / 前沿论文 {len(papers)} 篇 / "
          f"外部资源 {len(resources)} 条 / 内容库 {sum(len(v) for v in lib.values())} 篇")
    emit_skilltree(skills, modules, subdomains, domains, sub)
    emit_positions(positions)
    emit_research(directions, by_dir)
    emit_papers(papers, skills, subdomains, domains)
    emit_resources(resources, skills, subdomains, domains, papers)
    emit_library(lib, skills)
    emit_interview_nav()
    # 技能知识图谱关联数据（岗位/面试题/邻近技能），供技能页关联区块读取
    try:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" / "emit_skill_links.py")], check=True)
    except Exception as _e:
        print(f"[warn] skill_links.toml 生成失败：{_e}")
    # 课程章节↔技能映射（sources/course_chapters.md → site/data/course_chapters.toml）
    try:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_course_chapters.py")], check=True)
    except Exception as _e:
        print(f"[warn] course_chapters.toml 生成失败：{_e}")
    print(f"[ok] 已生成 skilltree / positions / research / papers / resources / interview_nav / skill_links / course_chapters 八个 toml"
          f"+ 内容库发布副本（site/content/），请构建验证：cd site && hugo")
    archive()


if __name__ == "__main__":
    main()
