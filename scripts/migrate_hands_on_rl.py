#!/usr/bin/env python3
"""将《动手学强化学习》20 章正文按主题层 1:1 迁移到技能点。

- 理论正文源：learn-lr-master（分基础/进阶/前沿三篇，含 markdown 讲解与代码）。
  同目录 Hands-on-RL 官方仓只有纯代码 notebook，故不作为正文源。
- 官方书章号 = learn-lr-master 序号 + 1（第1章为概述，无 notebook 文件）。
- 每个 notebook 的 markdown 原文与代码单元完整保留；仅做站点结构适配：
  去掉重复的顶层 H1、其余标题降一级、移除图片引用、代码单元转 python 代码块。
- 正文块插入目标技能「## 推荐学习资源」前，用 hrl:lessonN 标记包裹，幂等。
- 同步修正课程映射的副技能标签、资源导航中的课程条目。
"""
import glob
import json
import os
import re
import sys

SRC = "/Users/shengdaolin/Techs/AI Basics/动手学强化学习/learn-lr-master"
SKILLS = "sources/content/skills"
COURSE = "sources/course_chapters.md"
RESOURCES = "sources/resources.md"
MARK = "hrl"
TODAY = "2026-12-13"

# (源文件相对路径, 官方章号, 章名, 正文主技能, 课程映射技能标签)
CHAPTERS = [
    ("1.基础篇/01.多臂老虎机.ipynb",        2,  "多臂老虎机问题",       "bandit",       ["bandit", "rl-pg"]),
    ("1.基础篇/02.马尔可夫决策过程.ipynb",  3,  "马尔可夫决策过程",     "rl-mdp",       ["rl-mdp", "mc-td"]),
    ("1.基础篇/03.动态规划算法.ipynb",      4,  "动态规划算法",         "dp-rl",        ["dp-rl"]),
    ("1.基础篇/04.时序差分算法.ipynb",      5,  "时序差分算法",         "mc-td",        ["mc-td"]),
    ("1.基础篇/05.Dyna-Q 算法.ipynb",       6,  "Dyna-Q 算法",          "mc-td",        ["mc-td"]),
    ("2.进阶篇/06.DQN 算法.ipynb",          7,  "DQN 算法",             "dqn",          ["dqn"]),
    ("2.进阶篇/07.DQN 改进算法.ipynb",      8,  "DQN 改进算法",         "dqn",          ["dqn"]),
    ("2.进阶篇/08.策略梯度算法.ipynb",      9,  "策略梯度算法",         "rl-pg",        ["rl-pg"]),
    ("2.进阶篇/09.Actor-Critic 算法.ipynb", 10, "Actor-Critic 算法",    "a2c",          ["a2c"]),
    ("2.进阶篇/10.TRPO 算法.ipynb",         11, "TRPO 算法",            "rl-ppo",       ["rl-ppo"]),
    ("2.进阶篇/11.PPO 算法.ipynb",          12, "PPO 算法",             "rl-ppo",       ["rl-ppo"]),
    ("2.进阶篇/12.DDPG 算法.ipynb",         13, "DDPG 算法",            "ddpg",         ["ddpg"]),
    ("2.进阶篇/13.SAC 算法.ipynb",          14, "SAC 算法",             "sac",          ["sac"]),
    ("3.前沿篇/14.模仿学习.ipynb",          15, "模仿学习",             "il",           ["il", "gail"]),
    ("3.前沿篇/15.模型预测控制.ipynb",      16, "模型预测控制",         "mpc",          ["mpc", "model-rl"]),
    ("3.前沿篇/16.基于模型的策略优化.ipynb",17, "基于模型的策略优化",   "model-rl",     ["model-rl"]),
    ("3.前沿篇/17.离线强化学习.ipynb",      18, "离线强化学习",         "offline-rl",   ["offline-rl"]),
    ("3.前沿篇/18.目标导向的强化学习.ipynb",19, "目标导向的强化学习",   "sparse-reward",["sparse-reward"]),
    ("3.前沿篇/19.多智能体强化学习入门.ipynb",20, "多智能体强化学习入门", "marl",       ["marl"]),
    ("3.前沿篇/20.多智能体强化学习进阶.ipynb",21, "多智能体强化学习进阶", "marl",       ["marl"]),
]

IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)\s*')

# 原站 hrl.boyuai.com 已失效（OSS NoSuchKey），改用官方仓库对应 notebook。
OFFICIAL_NOTEBOOKS = {
    2: "第2章-多臂老虎机问题.ipynb",
    3: "第3章-马尔可夫决策过程.ipynb",
    4: "第4章-动态规划算法.ipynb",
    5: "第5章-时序差分算法.ipynb",
    6: "第6章-Dyna-Q算法.ipynb",
    7: "第7章-DQN算法.ipynb",
    8: "第8章-DQN改进算法.ipynb",
    9: "第9章-策略梯度算法.ipynb",
    10: "第10章-Actor-Critic算法.ipynb",
    11: "第11章-TRPO算法.ipynb",
    12: "第12章-PPO算法.ipynb",
    13: "第13章-DDPG算法.ipynb",
    14: "第14章-SAC算法.ipynb",
    15: "第15章-模仿学习.ipynb",
    16: "第16章-模型预测控制.ipynb",
    17: "第17章-基于模型的策略优化.ipynb",
    18: "第18章-离线强化学习.ipynb",
    19: "第19章-目标导向的强化学习.ipynb",
    20: "第20章-多智能体强化学习入门.ipynb",
    21: "第21章-多智能体强化学习进阶.ipynb",
}
OFFICIAL_BASE = "https://github.com/boyu-ai/Hands-on-RL/blob/main/"


def notebook_to_md(path: str, ch: int) -> str:
    """按 cell 顺序还原 markdown 原文与代码；不收录执行输出（含图片）。"""
    nb = json.load(open(path, encoding="utf-8"))
    parts = []
    removed_h1 = False
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", []) or [])
        if cell.get("cell_type") == "markdown":
            src = IMG_RE.sub("", src)
            src = re.sub(r"https://hrl\.boyuai\.com/chapter/[^)\s]+",
                         OFFICIAL_BASE + OFFICIAL_NOTEBOOKS[ch], src)
            src = re.sub(r"^\s*\[TOC\]\s*$", "", src, flags=re.M)
            out = []
            for ln in src.splitlines():
                if not removed_h1 and re.match(r"^#\s+", ln):
                    removed_h1 = True  # 顶层标题由块标题承载，避免页内 H1
                    continue
                if re.match(r"^#{1,5}\s+", ln):
                    ln = "#" + ln  # 站点内正文统一降一级
                out.append(ln)
            src = "\n".join(out).strip()
            if src:
                parts.append(src)
        elif cell.get("cell_type") == "code":
            code = src.rstrip()
            if code:
                parts.append("```python\n" + code + "\n```")
    text = "\n\n".join(parts)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def block(ch: int, cname: str, body: str) -> str:
    tag = f"course-full-migration:{MARK}:lesson{ch}"
    return (f"\n\n<!-- {tag}:start -->\n\n"
            f"## 动手学强化学习 · 第{ch}章 {cname}\n\n"
            f"{body}\n\n"
            f"<!-- {tag}:end -->")


def bump_front_matter(text: str) -> str:
    parts = text.split("+++", 2)
    if len(parts) < 3:
        return text
    fm, body = parts[1], parts[2]
    m = re.search(r"(?m)^version\s*=\s*(\d+)\s*$", fm)
    if m:
        fm = fm[:m.start()] + f"version = {int(m.group(1)) + 1}" + fm[m.end():]
    fm = re.sub(r'(?m)^updated\s*=\s*"\d{4}-\d{2}-\d{2}"\s*$',
                f'updated = "{TODAY}"', fm, count=1)
    return "+++" + fm + "+++" + body


def insert_into_skill(sid: str, chunk: str, ch: int) -> bool:
    path = f"{SKILLS}/{sid}.md"
    if not os.path.exists(path):
        print(f"  [警告] 技能文件不存在: {sid}")
        return False
    t = open(path, encoding="utf-8").read()
    tag = f"course-full-migration:{MARK}:lesson{ch}"
    if tag in t:
        return False
    m = re.search(r"^## 推荐学习资源\s*$", t, re.M)
    if m:
        t = t[:m.start()].rstrip() + chunk + "\n\n" + t[m.start():]
    else:
        t = t.rstrip() + "\n" + chunk + "\n"
    open(path, "w", encoding="utf-8").write(bump_front_matter(t))
    return True


def purge_old_blocks():
    pat = re.compile(
        r"\n*<!-- course-full-migration:" + MARK + r":lesson\d+:start -->"
        r".*?"
        r"<!-- course-full-migration:" + MARK + r":lesson\d+:end -->\n*", re.S)
    n = 0
    for path in glob.glob(f"{SKILLS}/*.md"):
        t = open(path, encoding="utf-8").read()
        if f"{MARK}:lesson" not in t:
            continue
        new = pat.sub("\n\n", t)
        if new != t:
            open(path, "w", encoding="utf-8").write(new)
            n += 1
    return n


def update_course_map():
    t = open(COURSE, encoding="utf-8").read()
    by_ch = {ch: sids for _, ch, _, _, sids in CHAPTERS}
    cname_by_ch = {ch: name for _, ch, name, _, _ in CHAPTERS}
    lines = []
    for line in t.splitlines():
        m = re.match(r"^\| 动手学强化学习 \| (\d+) \| .*? \| .*? \|$", line)
        if m:
            ch = int(m.group(1))
            ids = "; ".join(f"`{s}`" for s in by_ch.get(ch, []))
            lines.append(f"| 动手学强化学习 | {ch} | {cname_by_ch.get(ch, '')} | {ids} |")
        else:
            lines.append(line)
    t = "\n".join(lines) + ("\n" if t.endswith("\n") else "")
    t = re.sub(r"动手学系列 6 门 \+ 具身智能基础 1 门，共 7 门",
               "动手学系列 6 门 + 具身智能基础 1 门 + 西瓜书/吴恩达机器学习/吴恩达深度学习 3 门，共 10 门",
               t)
    open(COURSE, "w", encoding="utf-8").write(t)


def ensure_resource():
    t = open(RESOURCES, encoding="utf-8").read()
    if re.search(r"^\| hrl \|", t, re.M):
        return False
    row = ("| hrl | 动手学强化学习 | 课程 | https://github.com/boyu-ai/Hands-on-RL "
           "| 伯禹《动手学强化学习》官方教程：从多臂老虎机到多智能体的完整中文强化学习教材 "
           "| rl-mdp;mc-td;dqn;rl-pg;a2c;rl-ppo;sac;il;mpc;model-rl;offline-rl;sparse-reward;marl;gail |")
    anchor = "| rl-survey |"
    idx = t.find(anchor)
    if idx >= 0:
        eol = t.find("\n", idx)
        t = t[:eol + 1] + row + "\n" + t[eol + 1:]
    else:
        t = t.rstrip() + "\n" + row + "\n"
    def bump(m):
        return f"当前共 **{int(m.group(1)) + 1}** 条"
    t = re.sub(r"当前共 \*\*(\d+)\*\* 条", bump, t, count=1)
    t = t.replace("2 条课程平台", "3 条课程平台", 1)
    open(RESOURCES, "w", encoding="utf-8").write(t)
    return True


def main():
    preview = "--preview" in sys.argv
    only = None
    for a in sys.argv[1:]:
        if a.startswith("--only-ch="):
            only = int(a.split("=", 1)[1])
    print(f"{'[预览] ' if preview else ''}动手学强化学习迁移 - {len(CHAPTERS)}章")
    if not preview and not only:
        print(f"  清除旧块：{purge_old_blocks()} 个技能文件")
    added = 0
    for rel, ch, cname, main_sid, _ in CHAPTERS:
        if only and ch != only:
            continue
        src = os.path.join(SRC, rel)
        if not os.path.exists(src):
            print(f"  [{ch:>2}] 源文件不存在: {rel}")
            continue
        body = notebook_to_md(src, ch)
        print(f"  [{ch:>2}] {cname:<16} -> `{main_sid:<14}` {len(body):>6}字")
        if not preview and insert_into_skill(main_sid, block(ch, cname, body), ch):
            added += 1
    if not preview:
        update_course_map()
        new_res = ensure_resource()
        print(f"\n落盘完成：新增正文块 {added} 处，课程映射 {len(CHAPTERS)} 章，资源导航新增 {int(new_res)} 条")
    else:
        print("\n预览完成，未改动任何文件")


if __name__ == "__main__":
    main()
