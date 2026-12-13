#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1:1 完整迁移《具身智能基础》讲义正文到技能文档。
保留讲义全部内容：公式块、表格、代码块、推导、案例、引用、列表。
仅做结构适配（去 front matter / 目录 / 内部导航；标题降级以嵌入技能文档），不改正文一个字。
幂等：替换 <!-- course-full-migration:... --> 起的整节。
用法：
  python3 scripts/migrate_course_fulltext.py --preview <id>
  python3 scripts/migrate_course_fulltext.py --only <id>
  python3 scripts/migrate_course_fulltext.py
"""
import os, re, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COURSE_MD = "/Users/shengdaolin/Techs/Foundation_of_Embodied_AI-main/md"
SKILLS = os.path.join(ROOT, "sources/content/skills")
MARK = "<!-- course-full-migration:foundation-of-embodied-ai -->"
OLD_MARK = "<!-- course-integrated:foundation-of-embodied-ai -->"
COURSE_URL = "https://github.com/zengxiong111/Foundation_of_Embodied_AI"

PLAN = [
    (1, "深度学习基础", "Deep_Learning_Foundations_ZH.md", "dl-tensor"),
    (2, "视觉基础模型", "Visual_State_Estimation_ZH.md", "vit"),
    (3, "机器人动力学", "Robot_Dynamics_Embodied_CN.md", "ro-dyn"),
    (4, "底层控制", "Robot_Low_Level_Control_ZH.md", "ro-control"),
    (5, "PPO / 行动者–评论家", "PPO_完整推导与设计动机_中文.md", "rl-ppo"),
    (6, "Q 学习 / SAC", "SAC_Complete_Derivation_CN.md", "sac"),
    (7, "基于模型的强化学习", "Model_Based_RL_Differentiable_World_Models_ZH.md", "model-rl"),
    (8, "模仿学习和 VLA", "Data_Imitation_Learning_ZH.md", "il"),
    (9, "流匹配", "Flow_Matching_详细推导_精简版.md", "flow-match"),
    (10, "GR00T 与 SONIC", "System1_System0_GR00T_SONIC_CN.md", "vla"),
    (11, "世界动作模型", "World_Action_Models_ZH.md", "embodied-world-model"),
    (12, "VLA 和 WAM 的后训练", "Embodied_Post_Training_ZH.md", "vla-rl"),
    (13, "Git 基础", "Git_使用教程_中文版.md", "git"),
    (14, "ROS 2 基础", "ROS2_Robot_Learning_Tutorial_ZH.md", "ros2"),
    (15, "相机标定", "Robot_Camera_Calibration_Tutorial_ZH.md", "hand-eye-calib"),
    (16, "仿真与强化学习", "Isaac_MuJoCo_RL_完整教程_中文.md", "isaac"),
    (17, "运动控制强化学习", "Embodied_Motion_Control_RL_Tutorial_ZH.md", "quadruped-rl"),
    (18, "高效训练与实时推理", "Efficient_Training_Real_Time_Inference_ZH.md", "vla-efficient"),
    (19, "通信与实时系统", "Robot_Communication_Real_Time_Systems_ZH.md", "ethercat"),
    (20, "通用 Agent：原理与实现", "Embodied_AI_Agents_Part_01_ZH.md", "agent-framework"),
    (21, "通用 Agent：训练原理与系统", "Embodied_AI_Agents_Part_02_ZH.md", "sft"),
    (22, "具身 Agent：统一机器人架构", "Embodied_AI_Agents_Part_03_ZH.md", "robot-overview"),
    (23, "具身 Agent：后训练", "Embodied_AI_Agents_Part_04_ZH.md", "rlhf-robot"),
    (24, "推理与部署", "Embodied_AI_Agents_Part_05_ZH.md", "spec-decode"),
]

RES_HEADS = re.compile(r'^##\s+(推荐学习资源|推荐资源|参考资料|推荐阅读|公开资源|参考文献)\b')


def strip_frontmatter(t):
    # 讲义开头可能有空行，先去掉前导空白再匹配 front matter
    stripped = t.lstrip('\n')
    if stripped.startswith('---'):
        m = re.match(r'\A---\s*\n.*?\n---\s*\n', stripped, re.S)
        if m:
            return stripped[m.end():]
    return t


def strip_toc_nav(t):
    """去掉「目录」节（锚点 TOC）与课程首页导航行；正文一字不动。"""
    lines = t.splitlines()
    out, in_toc = [], False
    for ln in lines:
        s = ln.strip()
        if re.match(r'^##\s+目录\s*$', s):
            in_toc = True
            continue
        if in_toc:
            if re.match(r'^#{1,2}\s', s):   # 遇到下一个同级/更高级标题，目录结束
                in_toc = False
            else:
                continue
        # 课程首页 · English · PDF 导航行
        if s.startswith('[课程首页]') and ('English' in s or 'PDF' in s):
            continue
        out.append(ln)
    return '\n'.join(out)


def demote_headings(t):
    """标题降一级嵌入技能文档（##→### 等）；代码块内的 # 不动；去掉文章一级标题。"""
    out = []
    in_code = False
    fence = ''
    for ln in t.splitlines():
        m = re.match(r'^\s*(`{3,}|~{3,})', ln)
        if m:
            mark = m.group(1)[0]
            if not in_code:
                in_code, fence = True, mark
            elif mark == fence:
                in_code, fence = False, ''
            out.append(ln)
            continue
        if not in_code:
            if re.match(r'^#\s', ln):        # 文章级一级标题 → 去掉（节标题已表达）
                continue
            m = re.match(r'^(#{2,5})(\s)', ln)
            if m:
                ln = '#' * (len(m.group(1)) + 1) + m.group(2) + ln[m.end():]
        out.append(ln)
    return '\n'.join(out)


def migrate(no, name, fn):
    p = os.path.join(COURSE_MD, fn)
    if not os.path.exists(p):
        return None, "讲义不存在"
    t = open(p, encoding='utf-8').read()
    t = strip_frontmatter(t)
    t = strip_toc_nav(t)
    t = demote_headings(t).strip()
    # 清洁度：只拦截真实本地用户路径；/tmp/ 是教程里的通用系统路径（如 ROS2 安装命令），属正常技术内容
    for bad in ('/Users/shengdaolin', '/Users/', 'shengdaolin', 'Techs/'):
        if bad in t:
            return None, f"检测到本地痕迹 {bad}，拒绝迁移"
    sec = (
        f"{MARK}\n"
        f"## 课程完整讲义：{name}（1:1 迁移自《具身智能基础》主题 {no}）\n\n"
        f"> 本节为公开课程《具身智能基础》主题 {no}「{name}」讲义的**完整迁移**，"
        f"公式、表格、推导、代码与案例全部原样保留，与上文本站基础讲解互补。"
        f"课程原文与许可见文末资源。\n\n"
        f"{t}\n\n"
        f"完整原文与许可：[{name} · 课程仓库]({COURSE_URL})"
        f"（CC BY-NC-SA 4.0 · Xiong Zeng and contributors）。\n"
    )
    return sec, None


def apply(sid, sec):
    p = os.path.join(SKILLS, sid + '.md')
    if not os.path.exists(p):
        return False, "技能文档不存在"
    t = open(p, encoding='utf-8').read()
    # 起点：已有完整迁移节 或 旧精讲节；都没有则在资源节前插入
    start = None
    for mk in (MARK, OLD_MARK):
        if mk in t:
            start = t.index(mk)
            break
    if start is None:
        # flow-match 手工深度节：以「## 完整数学推导链」「## π0.5 实现细节」为起点
        for head in ('## 完整数学推导链', '## π0.5 实现细节'):
            idx = t.find('\n' + head)
            if idx >= 0:
                start = idx + 1
                break
    if start is not None:
        m = RES_HEADS.search(t[start:])
        end = start + m.start() + 1 if m else len(t)
        new = t[:start] + sec + '\n' + t[end:]
    else:
        m = RES_HEADS.search(t)
        if not m:
            return False, "找不到资源节边界"
        ins = m.start() + 1
        new = t[:ins] + sec + '\n' + t[ins:]
    # version +1, updated 今天
    new = re.sub(r'(?m)^version = \d+',
                 lambda mm: f"version = {int(mm.group().split('=')[1]) + 1}", new, count=1)
    new = re.sub(r'(?m)^updated = "[^"]+"', 'updated = "2026-12-13"', new, count=1)
    open(p, 'w', encoding='utf-8').write(new)
    return True, f"{len(sec)}字"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', help='预览某篇完整迁移节')
    ap.add_argument('--only', help='只处理某篇')
    args = ap.parse_args()
    if args.preview:
        for no, name, fn, sid in PLAN:
            if sid == args.preview:
                sec, err = migrate(no, name, fn)
                print(err or sec)
                return
        print('未找到'); return
    ok = fail = 0
    for no, name, fn, sid in PLAN:
        if args.only and sid != args.only:
            continue
        sec, err = migrate(no, name, fn)
        if err:
            print(f"[skip] {sid}: {err}"); fail += 1; continue
        done, msg = apply(sid, sec)
        print(f"[{'ok' if done else 'fail'}] {sid:<22} {name} {msg if done else msg}")
        ok += done; fail += (not done)
    print(f"\n完成：迁移 {ok} 篇，失败/跳过 {fail} 篇")


if __name__ == '__main__':
    main()
