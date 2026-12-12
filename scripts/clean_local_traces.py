#!/usr/bin/env python3
"""从公开发布内容中清除本地知识库痕迹。

www 站点是公开网站，不应出现：
  - 本地绝对路径 /Users/shengdaolin/Techs/
  - 本地文件名表格（「本地知识库资料」「核心技术点（本地资料摘录）」等）
  - 原文摘录章节（「来自本地知识库（第一手资料）」）
  - 题库 front matter 的 source_file / source_sha / source_loc 溯源字段
  - 作者私人邮箱

保留：技能正文、技能的公开学习资源、面试题目与答案。
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILLS = ROOT / "sources/content/skills"
INTERVIEW = ROOT / "sources/content/interview"

# 需要整段删除的技能页本地章节标题（按出现的二级标题边界切除）
LOCAL_SECTIONS = [
    r"本地知识库资料",
    r"核心知识点[（(]本地资料摘录[）)]",
    r"来自本地知识库[（(]第一手资料[）)]",
    r"来自本地知识库",
]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def strip_sections(text: str) -> str:
    """按二级标题边界删除本地章节（含其下所有子内容直到下一个同级或更高级标题）。"""
    for title in LOCAL_SECTIONS:
        # 匹配 "## 标题\n ... " 直到下一个 "^## " 或文件结尾
        pat = re.compile(
            r"^##\s+" + title + r"\s*$.*?(?=^##\s|\Z)",
            re.M | re.S,
        )
        text = pat.sub("", text)
    return text


def clean_skill(path: Path):
    t = path.read_text(encoding="utf-8")
    orig = t
    t = strip_sections(t)
    # 删除任何残留的本地路径引用行（引用块/说明行）
    t = re.sub(r"^>.*本地知识库.*$\n?", "", t, flags=re.M)
    t = re.sub(r"^[^\n]*结合上表本地课程[^\n]*$\n?", "", t, flags=re.M)
    # 删除残留的本地绝对路径（整行）
    t = re.sub(r"^[^\n]*/Users/shengdaolin[^\n]*$\n?", "", t, flags=re.M)
    # 删除作者私人邮箱所在行（仅当该行是资源/署名行，避免误伤正文公式）
    t = "\n".join(
        line for line in t.split("\n")
        if not (EMAIL_RE.search(line) and ("@" in line and "http" not in line))
    )
    # 折叠 >2 连续空行
    t = re.sub(r"\n{3,}", "\n\n", t).rstrip() + "\n"
    if t != orig:
        path.write_text(t, encoding="utf-8")
        return True
    return False


def clean_interview(path: Path):
    t = path.read_text(encoding="utf-8")
    orig = t
    # 删除 front matter 中的溯源字段
    t = re.sub(r"^source_(file|sha|loc)\s*=.*$\n?", "", t, flags=re.M)
    if t != orig:
        path.write_text(t, encoding="utf-8")
        return True
    return False


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    nskill = ninter = 0
    if mode in ("all", "skills"):
        for p in SKILLS.glob("*.md"):
            nskill += clean_skill(p)
    if mode in ("all", "interview"):
        for p in INTERVIEW.glob("*.md"):
            ninter += clean_interview(p)
    print(f"已清理技能页 {nskill} 个，题目 {ninter} 篇")


if __name__ == "__main__":
    main()
