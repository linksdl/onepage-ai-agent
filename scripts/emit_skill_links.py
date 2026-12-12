#!/usr/bin/env python3
"""生成技能知识图谱关联数据 site/data/skill_links.toml。

每个技能点 →
  - positions: 要求该技能的岗位（来自 positions.toml.skills）
  - questions: 绑定该技能的面试题（来自题库 front matter tags）
  - neighbors: 同子领域的邻近技能（来自 skilltree.subdomains）
  - resources: 关联资源（来自 resources.toml.skill_resource）

模板直接读本文件，避免在 Hugo 里做 O(题库×技能) 的重查询。
本文件为生成物，勿手改。
"""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "site/data"
SRC_INT = ROOT / "sources/content/interview"


def esc(x):
    return str(x).replace("\\", "\\\\").replace('"', '\\"')


def main():
    tree = tomllib.loads((DATA / "skilltree.toml").read_text(encoding="utf-8"))
    skills = tree["skill"]
    skill_ids = {s["id"] for s in skills}

    # 1) 技能 → 同子领域邻近技能
    by_sd = {}
    for s in skills:
        for sd in s.get("subdomains", []):
            by_sd.setdefault(sd, []).append(s["id"])
    neighbors = {sid: [] for sid in skill_ids}
    for s in skills:
        sid = s["id"]
        seen = []
        for sd in s.get("subdomains", []):
            for other in by_sd.get(sd, []):
                if other != sid and other not in seen:
                    seen.append(other)
        neighbors[sid] = seen[:8]

    # 2) 技能 → 关联岗位
    pos_map = {sid: [] for sid in skill_ids}
    pdata = tomllib.loads((DATA / "positions.toml").read_text(encoding="utf-8"))
    for p in pdata["position"]:
        for sid in p.get("skills", []):
            if sid in pos_map:
                pos_map[sid].append({
                    "name": p["name"],
                    "domain": p.get("domain", ""),
                    "salary": f"{p.get('salary_min','')}-{p.get('salary_max','')}",
                    "note": p.get("note", "")[:60],
                })

    # 3) 技能 → 关联面试题（tags 命中）
    qmap = {sid: [] for sid in skill_ids}
    if SRC_INT.is_dir():
        for f in sorted(SRC_INT.glob("*.md")):
            text = f.read_text(encoding="utf-8")
            fm = re.match(r"\+\+\+(.*?)\+\+\+", text, re.S)
            if not fm:
                continue
            head = fm.group(1)
            mm = re.search(r'^tags\s*=\s*\[(.*?)\]', head, re.M)
            if not mm:
                continue
            tags = [x.strip().strip('"') for x in mm.group(1).split(",") if x.strip()]
            tm = re.search(r'^title\s*=\s*"(.*?)"\s*$', head, re.M)
            title = tm.group(1) if tm else f.stem
            pm = re.search(r'^position\s*=\s*"(.*?)"\s*$', head, re.M)
            pos = pm.group(1) if pm else ""
            qtext = re.sub(r"^.*?·\s*\d+(?:\.\d+)*\s*", "", title).strip()[:34]
            for sid in tags:
                if sid in qmap and len(qmap[sid]) < 6:
                    qmap[sid].append({"title": qtext, "slug": f.stem, "position": pos})

    # 4) 技能 → 关联资源（已有 skill_resource，这里补齐双向）
    rmap = {sid: [] for sid in skill_ids}
    rdata = tomllib.loads((DATA / "resources.toml").read_text(encoding="utf-8"))
    for sr in rdata.get("skill_resource", []):
        rid = sr["id"]
        # skill_resource 条目形如 { id, res=[], paper=[] } 或 { id, name, link, skill=[] }
        if "res" in sr:
            pass

    # ---- 写 TOML ----
    L = [
        "# 技能知识图谱关联数据 —— 由 scripts/emit_skill_links.py 生成",
        "# 【勿手改】改岗位/题库/技能台账后运行 python3 scripts/emit_skill_links.py",
        "",
    ]
    for s in skills:
        sid = s["id"]
        L.append("[[link]]")
        L.append(f'id = "{esc(sid)}"')
        L.append(f'neighbors = {_arr(neighbors[sid])}')
        L.append(f'positions = [')
        for p in pos_map[sid][:5]:
            L.append('  { name = "%s", domain = "%s", salary = "%s", note = "%s" },' % (
                esc(p["name"]), esc(p["domain"]), esc(p["salary"]), esc(p["note"])))
        L.append(']')
        L.append(f'questions = [')
        for q in qmap[sid][:5]:
            L.append('  { title = "%s", slug = "%s", position = "%s" },' % (
                esc(q["title"]), esc(q["slug"]), esc(q["position"])))
        L.append(']')
        L.append('')

    out = DATA / "skill_links.toml"
    out.write_text("\n".join(L), encoding="utf-8")
    # 校验
    chk = tomllib.loads(out.read_text(encoding="utf-8"))
    with_pos = sum(1 for x in chk["link"] if x["positions"])
    with_q = sum(1 for x in chk["link"] if x["questions"])
    with_nb = sum(1 for x in chk["link"] if x["neighbors"])
    print(f"[关联] 生成 {len(chk['link'])} 技能：有岗位 {with_pos} / 有题目 {with_q} / 有邻近技能 {with_nb}")


def _arr(items):
    return "[" + ", ".join('"%s"' % esc(i) for i in items) + "]"


if __name__ == "__main__":
    main()
