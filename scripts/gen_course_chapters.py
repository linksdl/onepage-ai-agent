#!/usr/bin/env python3
"""生成课程章节↔技能点映射数据。

源：sources/course_chapters.md（唯一数据源，人工维护章节→技能映射）
出：site/data/course_chapters.toml（供技能库「按教材」视图读取）

校验：每个技能 id 必须在 sources/skills.md 存在；课程内章号唯一、按章号升序。
Techs 铁律：源表只登记映射关系，不含本地路径/文件名/原文，公开站零本地痕迹。
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "sources" / "course_chapters.md"
SKILLS_MD = ROOT / "sources" / "skills.md"
OUT = ROOT / "site" / "data" / "course_chapters.toml"

HEADER = """\
# 课程章节 ↔ 技能点映射（由 scripts/gen_course_chapters.py 从 sources/course_chapters.md 生成【勿手改】）
# 忠实呈现本地课程知识库的系统化章节顺序；只含课程/章号/章名/技能 id，无本地痕迹。

"""


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def main():
    if not SRC.exists():
        raise SystemExit(f"[错误] 找不到 {SRC}")
    # 现有技能 id（校验引用）
    skill_ids: set[str] = set()
    for line in SKILLS_MD.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*`([a-z0-9-]+)`\s*\|", line)
        if m:
            skill_ids.add(m.group(1))

    text = SRC.read_text(encoding="utf-8")
    body = text.split("## 映射表", 1)[1] if "## 映射表" in text else text
    rows: list[tuple[str, str | int, str, list[str]]] = []
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 4 or cells[0] in ("课程", "---") or set(cells[0]) <= set("-: "):
            continue
        course, ch, title, skills_cell = cells[0], cells[1], cells[2], cells[3]
        if not re.fullmatch(r"\d+(?:\.\d+)?", ch):   # 整数章号或「章.节」编号（如 2.5）
            continue
        ch_no: str | int = int(ch) if "." not in ch else ch
        skills = [m.group(1) for m in re.finditer(r"`([a-z0-9-]+)`", skills_cell)]
        rows.append((course, ch_no, title, skills))

    errs: list[str] = []
    for course, ch_no, title, skills in rows:
        if not skills:
            errs.append(f"[{course} 第{ch_no}章 {title}] 未映射任何技能点")
        for sid in skills:
            if sid not in skill_ids:
                errs.append(f"[{course} 第{ch_no}章] 引用不存在的技能点：{sid}")
    seen: set[tuple[str, str | int]] = set()
    for course, ch_no, _, _ in sorted(rows, key=lambda r: (r[0], [int(x) for x in str(r[1]).split('.')])):
        if (course, ch_no) in seen:
            errs.append(f"课程「{course}」章号重复：第{ch_no}章")
        seen.add((course, ch_no))
    if errs:
        for e in errs:
            print(f"[错误] {e}")
        raise SystemExit(f"校验未通过，共 {len(errs)} 处错误——未生成 {OUT}")

    # 按课程分组，课程内按章号升序
    courses: dict[str, list[tuple[str | int, str, list[str]]]] = {}
    for course, ch_no, title, skills in rows:
        courses.setdefault(course, []).append((ch_no, title, skills))

    L = [HEADER]
    for course, chs in courses.items():
        L.append("[[course]]")
        L.append(f'name = "{esc(course)}"')
        L.append(f'chapter_count = {len(chs)}')
        L.append("")
        for ch_no, title, skills in sorted(chs):
            L.append("[[course.chapters]]")
            L.append(f"no = {ch_no}" if isinstance(ch_no, int) else f"no = \"{ch_no}\"")
            L.append(f'title = "{esc(title)}"')
            arr = ", ".join(f'"{s}"' for s in skills)
            L.append(f"skills = [{arr}]")
            L.append("")

    OUT.write_text("\n".join(L).rstrip() + "\n", encoding="utf-8")
    print(f"[ok] 课程章节映射：{len(courses)} 门课 / {len(rows)} 章 / "
          f"{len({s for _,_,_,ss in rows for s in ss})} 技能 → {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
