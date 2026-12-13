#!/usr/bin/env python3
"""把公开课程《具身智能基础》的各主题独有讲解，整合进对应技能文档。

整合原则（用户 2026-12-13 定）：
- 同一技能点已有网站文档 = 保留全部原有内容，追加「课程拓展」节吸收课程独到的讲解结构/角度；
- 不是替换、不是原文照搬：只提炼课程的知识骨架（章节脉络 + 核心判断 + 自测题方向），
  消化成网站风格的精炼段落；公开来源链接标注到资源区。
- 幂等：已整合过的技能（含标记）跳过；--only 可指定单个技能 id。

源（只读）：/Users/shengdaolin/Techs/Foundation_of_Embodied_AI-main/md/ 公开课程讲义
目标：sources/content/skills/<id>.md（version+1、updated 当天）
"""
from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COURSE_MD = Path("/Users/shengdaolin/Techs/Foundation_of_Embodied_AI-main/md")
SKILLS = ROOT / "sources" / "content" / "skills"
COURSE_HOME = "https://github.com/zengxiong111/Foundation_of_Embodied_AI"
MARK = "<!-- course-integrated:foundation-of-embodied-ai -->"
TODAY = date.today().isoformat()

# 主题号 → (技能id, 课程md文件, 课程主题中文名)
PLAN = [
    (1, "dl-tensor", "Deep_Learning_Foundations_ZH.md", "深度学习基础"),
    (2, "vit", "Visual_State_Estimation_ZH.md", "视觉基础模型"),
    (3, "ro-dyn", "Robot_Dynamics_Embodied_CN.md", "机器人动力学"),
    (4, "ro-control", "Robot_Low_Level_Control_ZH.md", "底层控制"),
    (5, "rl-ppo", "PPO_完整推导与设计动机_中文.md", "PPO / 行动者–评论家"),
    (6, "sac", "SAC_Complete_Derivation_CN.md", "Q 学习 / SAC"),
    (7, "model-rl", "Model_Based_RL_Differentiable_World_Models_ZH.md", "基于模型的强化学习"),
    (8, "il", "Data_Imitation_Learning_ZH.md", "模仿学习和 VLA"),
    (9, "flow-match", "Flow_Matching_详细推导_精简版.md", "流匹配"),
    (10, "vla", "System1_System0_GR00T_SONIC_CN.md", "GR00T 与 SONIC"),
    (11, "embodied-world-model", "World_Action_Models_ZH.md", "世界动作模型"),
    (12, "vla-rl", "Embodied_Post_Training_ZH.md", "VLA 和 WAM 的后训练"),
    (13, "git", "Git_使用教程_中文版.md", "Git 基础"),
    (14, "ros2", "ROS2_Robot_Learning_Tutorial_ZH.md", "ROS 2 基础"),
    (15, "hand-eye-calib", "Robot_Camera_Calibration_Tutorial_ZH.md", "相机标定"),
    (16, "isaac", "Isaac_MuJoCo_RL_完整教程_中文.md", "仿真与强化学习"),
    (17, "quadruped-rl", "Embodied_Motion_Control_RL_Tutorial_ZH.md", "运动控制强化学习"),
    (18, "vla-efficient", "Efficient_Training_Real_Time_Inference_ZH.md", "高效训练与实时推理"),
    (19, "ethercat", "Robot_Communication_Real_Time_Systems_ZH.md", "通信与实时系统"),
    (20, "agent-framework", "Embodied_AI_Agents_Part_01_ZH.md", "通用 Agent：原理与实现"),
    (21, "sft", "Embodied_AI_Agents_Part_02_ZH.md", "通用 Agent：训练原理与系统"),
    (22, "robot-overview", "Embodied_AI_Agents_Part_03_ZH.md", "具身 Agent：统一机器人架构"),
    (23, "rlhf-robot", "Embodied_AI_Agents_Part_04_ZH.md", "具身 Agent：后训练"),
    (24, "spec-decode", "Embodied_AI_Agents_Part_05_ZH.md", "推理与部署"),
]


def clean(s: str) -> str:
    s = re.sub(r"\*\*|`|<a id=.*?</a>|\[.*?\]\(.*?\)", "", s)
    return s.strip()


def extract(fn: str) -> dict:
    """从课程讲义提炼：章节脉络、核心判断、自测方向。"""
    p = COURSE_MD / fn
    text = p.read_text(encoding="utf-8") if p.exists() else ""
    lines = text.splitlines()
    # 章节标题：兼容 # / ## / 第一部分 / 一、 等，跳过目录行与纯英文锚点
    heads = []
    for ln in lines:
        s = ln.strip()
        if not s.startswith("#"):
            continue
        t = clean(s.lstrip("#").strip())
        if not t or len(t) > 60:
            continue
        if t in ("目录", "参考源码与资料", "参考资料", "官方参考资料", "参考文献与课程资源", "总结与参考资料"):
            continue
        if t.startswith("第") and "部分" in t and len(t) < 30:
            heads.append(t)
        elif re.match(r"^\d+[\.\、]", t) or re.match(r"^[一二三四五六七八九十]+[、.]", t):
            heads.append(t)
        elif len(t) >= 4 and not t[0].isdigit():
            heads.append(t)
    # 去重保序
    heads = list(dict.fromkeys(heads))
    # 核心判断句：三类高价值浓缩论断
    # 1) 含"核心问题/判断/思想/前提/要点/关键"的整句（去 markdown 标记）
    # 2) 引用块里的"原则/事实"论断
    # 3) 带加粗论断的完整句（长度适中，剔除纯导航/目录）
    pts = []
    keytags = ("核心问题", "核心判断", "核心思想", "核心前提", "本章要点", "关键区分", "最小充分", "原则", "核心事实")
    for ln in lines:
        s = ln.strip()
        if s.startswith("#") or s.startswith("|") or s.startswith("<a"):
            continue
        hit = any(k in s for k in keytags)
        quote = s.startswith("> ")
        if not (hit or quote):
            continue
        c = clean(s.lstrip("> "))
        # 去掉行首标签词
        c = re.sub(r"^(核心问题|核心判断|核心思想|核心前提|本章要点|关键区分|最小充分模型原则|原则|核心事实)\s*[:：]?\s*", "", c)
        if 20 < len(c) < 320 and not c.startswith(("-", "[", "http")):
            pts.append(c)
    pts = list(dict.fromkeys(pts))[:8]
    # 自测/小结标题
    quizzes = [clean(l.lstrip("# ").strip()) for l in lines
               if re.match(r"^#{3,4}\s*(自测|.*自测题|.*小结|.*关键结论)", l.strip())]
    quizzes = list(dict.fromkeys(quizzes))[:4]
    return {"heads": heads[:24], "pts": pts, "quizzes": quizzes}


def integrate(sid: str, fn: str, title: str, no: int, dry: bool = False) -> str:
    sp = SKILLS / f"{sid}.md"
    if not sp.exists():
        return f"[跳过] 技能文档不存在：{sid}"
    t = sp.read_text(encoding="utf-8")
    if MARK in t:
        return f"[跳过] 已整合：{sid}"
    d = extract(fn)
    if not d["heads"] and not d["pts"]:
        return f"[跳过] 课程讲义无有效结构：{fn}"

    parts = [f"\n{MARK}", f"\n## 课程拓展：{title}（整合自《具身智能基础》）\n"]
    parts.append(f"> 本节整合公开课程《具身智能基础》主题 {no}「{title}」的独到讲解脉络，"
                 f"与上文基础讲解互补；来源见文末资源。\n")
    if d["heads"]:
        parts.append("**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：\n")
        parts.append("、".join(f"`{h}`" for h in d["heads"]) + "\n")
    if d["pts"]:
        parts.append("\n**讲义核心判断**：\n")
        for pnt in d["pts"]:
            parts.append(f"- {pnt}\n")
    if d["quizzes"]:
        parts.append("\n**讲义自测方向**：" + "；".join(d["quizzes"]) + "。\n")
    parts.append(f"\n完整推导、公式与案例见课程原文：[{title} · 课程主页]({COURSE_HOME})"
                 "（CC BY 4.0 · Xiong Zeng and contributors）。\n")
    block = "".join(parts)

    # 插到「## 推荐学习资源」之前；无则末尾
    idx = t.find("\n## 推荐学习资源")
    if idx < 0:
        idx = t.find("\n## 推荐资源")
    if idx < 0:
        new = t.rstrip() + "\n" + block
    else:
        new = t[:idx] + "\n" + block + t[idx:]

    # 资源区补课程链接（幂等按 URL 判断）
    if COURSE_HOME not in new:
        line = f"- [《具身智能基础》{title}讲义（课程主页）]({COURSE_HOME})（CC BY 4.0，本节课程拓展整合自此）\n"
        ridx = new.find("\n## 推荐学习资源")
        if ridx < 0:
            ridx = new.find("\n## 推荐资源")
        if ridx >= 0:
            # 插到该节末尾（下一个 ## 之前）
            nxt = new.find("\n## ", ridx + 3)
            if nxt < 0:
                nxt = len(new)
            new = new[:nxt] + "\n" + line + new[nxt:]

    # version +1
    m = re.search(r"(?m)^version = (\d+)", new)
    if m:
        new = new[:m.start(1)] + str(int(m.group(1)) + 1) + new[m.end(1):]
    new = re.sub(r'(?m)^updated = "[^"]*"', f'updated = "{TODAY}"', new)

    if dry:
        return f"[预览] {sid}：整合 {len(d['heads'])} 节脉络 / {len(d['pts'])} 核心判断 / {len(d['quizzes'])} 自测 → {len(block)} 字符"
    sp.write_text(new.rstrip() + "\n", encoding="utf-8")
    return f"[完成] {sid} ← {fn}（{len(d['heads'])} 节脉络 / {len(d['pts'])} 判断）version+1"


def main():
    args = sys.argv[1:]
    dry = "--dry" in args
    only = set(a for a in args if not a.startswith("--"))
    done = 0
    for no, sid, fn, title in PLAN:
        if only and sid not in only:
            continue
        # flow-match 已手工做高质量整合（无 MARK，用 id 跳过避免重复）
        if sid == "flow-match" and not only:
            continue
        print(integrate(sid, fn, title, no, dry))
        if not dry:
            done += 1
    print(f"\n{'预览' if dry else '整合'}完成：{done} 篇")


if __name__ == "__main__":
    main()
