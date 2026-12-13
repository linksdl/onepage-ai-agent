#!/usr/bin/env python3
"""生成 materials/执行清单.md —— 四条通道的执行状态总表。

通道（用户定，不得混放）：
  A 课程原文 → 技能正文
  B 面试题   → 面试导航
  C 论文     → 论文导航
  D 资源     → 资源导航
规则：清单里标「已完成」的项不再执行；重跑只做校验式更新或联网校正。
本脚本只读扫描，可重复运行。
"""
import collections
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "materials/执行清单.md")
SKILLS = os.path.join(ROOT, "sources/content/skills")


def course_rows():
    rows = []
    for ln in open(os.path.join(ROOT, "sources/course_chapters.md"), encoding="utf-8"):
        m = re.match(r"^\| ([^|]+) \| (\d+) \| ([^|]+) \| (.*?) \|\s*$", ln)
        if m and m.group(1).strip() != "课程":
            rows.append((m.group(1).strip(), int(m.group(2)), m.group(3).strip(), re.findall(r"`([^`]+)`", m.group(4))))
    return rows


def markers():
    c = collections.Counter()
    for f in glob.glob(os.path.join(SKILLS, "*.md")):
        for k in re.findall(r"<!-- course-full-migration:([a-z0-9-]+)", open(f, encoding="utf-8").read()):
            c[k] += 1
    return c


def interview_stats():
    st = collections.OrderedDict()
    for f in glob.glob(os.path.join(ROOT, "sources/content/interview/*.md")):
        t = open(f, encoding="utf-8").read()
        s = re.search(r'(?m)^series = \["([^"]+)"\]', t)
        g = re.search(r'(?m)^tags = \[(.*?)\]', t)
        ser = s.group(1) if s else "?"
        d = st.setdefault(ser, {"n": 0, "tagged": 0, "placeholder": 0})
        d["n"] += 1
        if g and g.group(1).strip():
            d["tagged"] += 1
        if "待归类" in t or "- [ ] TO" in t:
            d["placeholder"] += 1
    return st


def table_rows(path, section):
    """数据节内的表格行数（去掉表头与分隔行）。"""
    n, on = 0, False
    for ln in open(path, encoding="utf-8"):
        if ln.startswith("## "):
            on = ln.strip() == f"## {section}"
        elif on and ln.startswith("| "):
            n += 1
    return max(n - 2, 0)


def main():
    mk = markers()
    courses = collections.OrderedDict()
    for c, ch, name, ids in course_rows():
        courses.setdefault(c, []).append((ch, name, ids))
    # 课程 → 迁移标记
    cm = {"具身智能基础（Foundation of Embodied AI）": ["foundation-of-embodied-ai"], "动手学机器学习": ["hands-on-ml"],
          "机器学习（西瓜书）": ["ml-books"], "吴恩达机器学习": ["ml-books"], "吴恩达深度学习": ["wu-dl"],
          "动手学强化学习": ["hrl", "hrl-code"], "动手学计算机视觉": ["hcv"], "动手学自然语言处理": ["hnlp"],
          "动手学深度学习": ["wu-dl"], "Happy-LLM：从零开始构建大语言模型（Datawhale）": ["happy-llm"], "动手学数据结构与算法": ["hods-code"]}
    pending_courses = [
    ]
    iv = interview_stats()
    n_skills = len(glob.glob(os.path.join(SKILLS, "*.md")))
    n_with = sum(1 for f in glob.glob(os.path.join(SKILLS, "*.md")) if "course-full-migration:" in open(f, encoding="utf-8").read())
    n_papers = table_rows(os.path.join(ROOT, "sources/papers.md"), "论文清单")
    n_res = table_rows(os.path.join(ROOT, "sources/resources.md"), "资源清单")
    n_self = 0  # 正文是自编内容、没有课程原文支撑的技能点
    for f in glob.glob(os.path.join(SKILLS, "*.md")):
        s = open(f, encoding="utf-8").read()
        if "course-full-migration:" not in s and len(re.sub(r"\A\+\+\+.*?\+\+\+", "", s, flags=re.S).strip()) > 200:
            n_self += 1
    n_empty = n_skills - n_with - n_self

    L = ["# 执行清单（四条通道）", "",
         "> 由 `python3 scripts/gen_execution_checklist.py` 生成，只读扫描。",
         "> **执行规则**：标「已完成」的项**不再执行**；重跑只做校验式更新（核对落点、补漏、纠错）或联网校正，不重复搬运。",
         "> **四条通道不得混放**：课程原文进技能正文，面试题进面试导航，论文进论文导航，资源进资源导航。", "",
         "## 总览", "",
         "| 通道 | 目标位置 | 规模 | 状态 |", "|---|---|---|---|",
         f"| A 课程原文 | 技能正文 | {n_skills} 个技能点，其中 {n_with} 个已有课程原文块 | 进行中：另有 {n_self} 个技能点正文是自编内容、没有课程原文支撑，需逐步用课程原文或经核对的权威内容替换；{n_empty} 个正文为空 |",
         f"| B 面试题 | 面试导航 | {sum(v['n'] for v in iv.values())} 道题 / {len(iv)} 套 | 进行中：见下表 |",
         f"| C 论文 | 论文导航 | 已登记 {n_papers} 篇 | 进行中：本地 PDF 未逐篇接入 |",
         f"| D 资源 | 资源导航 | 已登记 {n_res} 条 | 已完成链接核查；重跑只做校正 |", ""]
    L += ["## A · 课程原文 → 技能正文", "", "| 课程 | 章数 | 状态 | 说明 |", "|---|---|---|---|"]
    for c, v in courses.items():
        keys = [k for k in cm.get(c, []) if k in mk]
        if keys:
            extra = "；本地知识库只有随书代码仓库、无教材正文，故迁入的是各章代码清单" if c == "动手学数据结构与算法" else "；重跑只校验落点"
            L.append(f"| {c} | {len(v)} | 已完成 | 正文块 {sum(mk[k] for k in keys)} 个{extra} |")
        else:
            L.append(f"| {c} | {len(v)} | 未完成 | 只有课程映射，正文未迁移 |")
    # 李沐《动手学深度学习》：按正文里的 d2l 小节标记计进度（分母 = 课程小节 md 数，不含 index/_origin）
    # 分母不含前言/安装/符号/参考文献，以及附录中的 AWS/SageMaker/贡献指南/本项目说明（非课程知识）
    SKIP_CH = ("chapter_preface", "chapter_installation", "chapter_notation", "chapter_references")
    SKIP_F = ("aws", "sagemaker", "contributing", "d2l")
    d2l_total = 0
    for dp, dn, fn in os.walk(os.path.join("/Users/shengdaolin/Techs", "AI Basics/Dive_Into_Deep_Learning-Pytorch/Version2/d2l-zh-master/d2l-zh-master")):
        base = os.path.basename(dp)
        is_ch = base.startswith("chapter_") and base not in SKIP_CH
        is_rec = base == "chapter_recommender-systems" and dp.endswith(os.path.join("contrib", base))
        if "to-rm-mx-contrib-text" in dp or not (is_ch or is_rec):   # 仓库中待删除的旧版 contrib 文本，不是课程内容
            continue
        d2l_total += sum(1 for f in fn if f.endswith(".md") and not f.startswith("index") and not f.endswith("_origin.md")
                         and not (dp.endswith("chapter_appendix-tools-for-deep-learning") and f.split(".")[0] in SKIP_F))
    d2l_done = sum(v for k, v in mk.items() if k == "d2l")
    d2l_st = "已完成" if d2l_done >= d2l_total else "进行中"
    d2l_note = f"正文块 {d2l_done} 个；重跑只校验落点 |" if d2l_done >= d2l_total else f"正文块 {d2l_done} 个（已迁移 {d2l_done}/{d2l_total} 节，其余待后续批次） |"
    L.append(f"| 《动手学深度学习》李沐版 | {d2l_total} | {d2l_st} | {d2l_note}")
    # 吴恩达 LLM 系列课程（Datawhale llm-cookbook 中文版）：按课时 notebook 计进度
    llm_total = len([1 for _ in glob.glob(os.path.join("/Users/shengdaolin/Techs/Learning/LLMs/llm-cookbook/content/*/*.ipynb"))])
    llm_done = mk.get("llm-cookbook", 0)
    llm_st = "已完成" if llm_done >= llm_total else "进行中"
    llm_note = f"正文块 {llm_done} 个；重跑只校验落点 |" if llm_done >= llm_total else f"正文块 {llm_done} 个（已迁移 {llm_done}/{llm_total} 课时，其余待后续批次） |"
    L.append(f"| 吴恩达 LLM 系列课程（llm-cookbook） | {llm_total} | {llm_st} | {llm_note}")
    # 《深度学习：原理与代码实现》（MingchaoZhu/DeepLearning，基于花书重述 + numpy 复现；本地为分章 PDF）
    dl_total = len(glob.glob(os.path.join("/Users/shengdaolin/Techs/AI Basics/DeepLearning-master/[0-9]*.pdf")))
    dl_done = sum(len(re.findall(r"<!-- course-full-migration:dl-notes:ch\d+ -->", open(f, encoding="utf-8").read()))
                  for f in glob.glob(os.path.join(SKILLS, "*.md")))   # 只数章节正文块（配套源码块另计）
    dl_st = "已完成" if dl_done >= dl_total else "进行中"
    dl_note = f"正文块 {mk.get('dl-notes', 0)} 个（{dl_done}/{dl_total} 章，PDF 文本抽取，公式为线性化文本）；重跑只校验落点 |" if dl_done >= dl_total else f"正文块 {mk.get('dl-notes', 0)} 个（已迁移 {dl_done}/{dl_total} 章） |"
    L.append(f"| 《深度学习》花书（原理与代码实现） | {dl_total} | {dl_st} | {dl_note}")
    # Sutton & Barto《Reinforcement Learning: An Introduction》2nd ed.（本地 RL Books/RLbook2020.pdf，17 章）
    rl_done = mk.get("rl-book", 0)
    rl_st = "已完成" if rl_done >= 17 else "进行中"
    rl_note = f"正文块 {rl_done} 个（{rl_done}/17 章，英文全文 PDF 抽取，数学字形已映射、公式为线性化文本）；重跑只校验落点 |" if rl_done >= 17 else f"正文块 {rl_done} 个（已迁移 {rl_done}/17 章） |"
    L.append(f"| 《强化学习》Sutton & Barto 第二版 | 17 | {rl_st} | {rl_note}")
    # 自动驾驶课程库（AutoDrive/*）：深蓝学院 / 自动驾驶之心讲义，按去重后 ≥20 页的讲义计进度
    try:
        with open(os.path.join(ROOT, "materials/课程库盘点.json"), encoding="utf-8") as f:
            inv = json.load(f)
        ad_total, ad_done = inv.get("autodrive_decks_total", 0), mk.get("autodrive", 0)
    except (OSError, ValueError):
        ad_total, ad_done = 0, 0
    ad_st = "已完成" if ad_total and ad_done >= ad_total else "进行中"
    ad_note = f"讲义正文块 {ad_done} 个（{ad_done}/{ad_total} 份去重后 ≥20 页的讲义，逐页抽取文本）；重跑只校验落点 |" if ad_total and ad_done >= ad_total else f"讲义正文块 {ad_done}/{ad_total} |"
    L.append(f"| 自动驾驶课程库（深蓝学院 / 自动驾驶之心） | {ad_total} | {ad_st} | {ad_note}")
    # 深蓝学院 / 自动驾驶之心具身课程讲义（PhyAI-shenlan、PhyAIs）
    pa_total, pa_done = inv.get("phyai_decks_total", 0), mk.get("phyai", 0)
    pa_st = "已完成" if pa_total and pa_done >= pa_total else "进行中"
    pa_note = f"讲义正文块 {pa_done} 个（{pa_done}/{pa_total} 份去重后 ≥20 页的讲义）；其余 {pa_total - pa_done} 份为扫描版无文本层（含整门「人形机器人运动控制」），需 OCR 后再迁；重跑只校验落点 |" if pa_total else "讲义正文块 0 |"
    L.append(f"| 具身课程讲义（深蓝学院 / 自动驾驶之心） | {pa_total} | {pa_st} | {pa_note}")
    for name, path, note in pending_courses:
        L.append(f"| {name} | — | 未完成 | {note}（`{path}`） |")
    L += ["", "## B · 面试题 → 面试导航", "", "| 题库 | 题数 | 已挂技能点 | 状态 |", "|---|---|---|---|"]
    for s, d in iv.items():
        if s in ("具身智能算法工程师面试题库", "VLA算法工程师面试题库"):
            L.append(f"| {s} | {d['n']} | {d['tagged']} | 已按题目内容逐题重挂技能点；重跑只校正 |")
            continue
        else:
            st = "已完成内容映射；重跑只校正" if d["n"] - d["tagged"] <= 15 else "进行中"
        L.append(f"| {s} | {d['n']} | {d['tagged']} | {st} |")
    L += ["", f"## C · 论文 → 论文导航", "", f"- 已登记 {n_papers} 篇；本地知识库中的 PDF 尚未逐篇核对登记，属于未完成项。", "",
          f"## D · 资源 → 资源导航", "", f"- 已登记 {n_res} 条；死链核查已完成一次（只删 404/410 真死链），后续重跑仅校正。", ""]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L[:16]))


if __name__ == "__main__":
    main()
