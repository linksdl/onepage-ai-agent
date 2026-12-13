#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深度整合《具身智能基础》课程讲义的实质内容到技能文档。
- 逐知识节提取：引用块(核心问题/关键)、加粗论断、实质正文段（消化后的讲义精要）
- 幂等：替换 <!-- course-integrated:foundation-of-embodied-ai --> ... 到资源节之间的旧整合节
- 保留技能文档原有全部内容（概述/推导/面试链/资源），只在整合节内升级
- 只写 sources/content/skills/<id>.md，公开站零本地痕迹
用法：
  python3 scripts/merge_course_deep.py --preview <id>   预览某篇整合节
  python3 scripts/merge_course_deep.py                   应用到全部
"""
import os, re, argparse, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COURSE_MD = "/Users/shengdaolin/Techs/Foundation_of_Embodied_AI-main/md"
SKILLS = os.path.join(ROOT, "sources/content/skills")
MARK = "<!-- course-integrated:foundation-of-embodied-ai -->"
COURSE_URL = "https://github.com/zengxiong111/Foundation_of_Embodied_AI"

# 主题 -> (中文主题名, 讲义文件, 主技能id)  全部24主题，flow-match 已手工深度整合跳过
PLAN = [
    (1, "深度学习基础", "Deep_Learning_Foundations_ZH.md", "dl-tensor"),
    (2, "视觉基础模型", "Visual_State_Estimation_ZH.md", "vit"),
    (3, "机器人动力学", "Robot_Dynamics_Embodied_CN.md", "ro-dyn"),
    (4, "底层控制", "Robot_Low_Level_Control_ZH.md", "ro-control"),
    (5, "PPO / 行动者–评论家", "PPO_完整推导与设计动机_中文.md", "rl-ppo"),
    (6, "Q 学习 / SAC", "SAC_Complete_Derivation_CN.md", "sac"),
    (7, "基于模型的强化学习", "Model_Based_RL_Differentiable_World_Models_ZH.md", "model-rl"),
    (8, "模仿学习和 VLA", "Data_Imitation_Learning_ZH.md", "il"),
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

NOISE_PREFIX = ('|', '<a id', '```', '![', '---', '***')
REF_HEADS = ('参考', '参考资料', '推荐学习资源', '延伸阅读', '参考文献', '附录', 'citation', 'reference')


def is_noise(s):
    if s.startswith(NOISE_PREFIX):
        return True
    # 纯公式：含反斜杠命令且几乎无中文
    han = len(re.findall(r'[\u4e00-\u9fff]', s))
    if s.count('\\') >= 2 and han < 6:
        return True
    if re.match(r'^[\$\\\^{}\_\-=+()\[\]|,.\s0-9a-zA-Z]+$', s) and ('\\' in s or '=' in s):
        return True
    return False


def clean_inline(s):
    s = re.sub(r'<a id="[^"]+"></a>', '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def extract(fn, max_paras_per_sec=4, max_secs=30):
    """返回 [(节标题, [实质段落...]), ...] 以及开头主线"""
    p = os.path.join(COURSE_MD, fn)
    if not os.path.exists(p):
        return [], ""
    lines = open(p, encoding='utf-8').read().splitlines()
    sections = []
    cur_title = None
    cur_paras = []
    lead = ""

    def flush():
        nonlocal cur_title, cur_paras
        if cur_title and cur_paras:
            sections.append((cur_title, cur_paras[:max_paras_per_sec]))
        cur_paras = []

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        # 标题
        m = re.match(r'^(#{1,4})\s+(.+)$', s)
        if m:
            flush()
            title = clean_inline(m.group(2))
            # 跳过目录/参考/纯元节
            if any(title.startswith(r) for r in REF_HEADS) or title in ('目录', '目录 ', 'TOC'):
                cur_title = None
            else:
                cur_title = title
            continue
        if cur_title is None:
            # 抓开头主线/贯穿问题
            if ('主线' in s or '贯穿' in s or '核心问题' in s) and len(s) > 40 and not lead:
                lead = clean_inline(s)[:400]
            continue
        if is_noise(s):
            continue
        # 引用块：核心问题/关键/重要/原则 —— 最高价值
        if s.startswith('>'):
            c = clean_inline(s.lstrip('> ').strip())
            if 18 < len(c) < 500 and ('**' in c or '核心' in c or '关键' in c or '原则' in c or '为什么' in c or '注意' in c):
                cur_paras.append(('判断', c))
            continue
        # 加粗论断起首
        if s.startswith('**') and '**' in s[2:]:
            c = clean_inline(s)
            if 20 < len(c) < 500:
                cur_paras.append(('判断', c))
            continue
        # 实质正文段（过滤悬空的公式引导句：以"其中/代入得/于是/因此得到/即"开头但无实质论断）
        han = len(re.findall(r'[\u4e00-\u9fff]', s))
        if han >= 25 and len(s) > 60 and len(s) < 700:
            leadin = s.startswith(('其中 ', '代入得', '于是', '因此得到', '由此得到', '即 ', '故 ', '也即'))
            # 含公式符号且很短的引导句优先过滤
            if leadin and ('$' in s or '\\' in s) and han < 80:
                continue
            cur_paras.append(('论述', clean_inline(s)))
    flush()
    return sections[:max_secs], lead


def build_section(no, title, fn, sid):
    secs, lead = extract(fn)
    if not secs:
        return None
    out = []
    out.append(MARK)
    out.append(f"## 课程精讲整合：{title}（整合自《具身智能基础》主题 {no}，与上文基础讲解互补）")
    out.append("")
    out.append(f"> 本节把公开课程《具身智能基础》主题 {no}「{title}」的讲义实质内容消化整理后整合进来，"
               f"与上文的知识体系互补（保留原文全部内容）。完整推导与案例见文末课程链接。")
    out.append("")
    if lead:
        out.append(f"**讲义主线**：{lead}")
        out.append("")
    for st, paras in secs:
        out.append(f"### {st}")
        texts = [p for _, p in paras]
        # 去重
        seen = set(); uniq = []
        for t in texts:
            if t not in seen:
                seen.add(t); uniq.append(t)
        for t in uniq:
            out.append(f"- {t}")
        out.append("")
    out.append(f"完整推导、公式与配套实验见课程原文：[{title} · 课程主页]({COURSE_URL})"
               f"（CC BY 4.0 · Xiong Zeng and contributors）。")
    out.append("")
    return "\n".join(out)


def apply(sid, section):
    p = os.path.join(SKILLS, sid + ".md")
    if not os.path.exists(p):
        return False, "文件不存在"
    t = open(p, encoding='utf-8').read()
    if MARK not in t:
        return False, "无整合标记"
    # 找整合节结束：资源节标题
    start = t.index(MARK)
    m = re.search(r'\n## (推荐学习资源|推荐资源|参考资料|推荐阅读|公开资源)\b', t[start:])
    if m:
        end = start + m.start() + 1  # 指向 '\n##'
    else:
        end = len(t)  # 整合节在文件末尾（il 等），替换到结尾；section 自带课程链接
    new = t[:start] + section + "\n" + t[end:]
    # version +1, updated 今天
    new = re.sub(r'(?m)^version = \d+', lambda mm: f"version = {int(mm.group().split('=')[1]) + 1}", new, count=1)
    new = re.sub(r'(?m)^updated = "[^"]+"', 'updated = "2026-12-13"', new, count=1)
    open(p, 'w', encoding='utf-8').write(new)
    return True, f"{len(section)}字"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', help='预览某篇整合节')
    ap.add_argument('--only', help='只处理某篇（避免重复升级 version）')
    args = ap.parse_args()
    if args.preview:
        for no, title, fn, sid in PLAN:
            if sid == args.preview:
                sec = build_section(no, title, fn, sid)
                print(sec if sec else "（无内容）")
                return
        print("未找到该 id")
        return
    ok = fail = 0
    for no, title, fn, sid in PLAN:
        if args.only and sid != args.only:
            continue
        sec = build_section(no, title, fn, sid)
        if not sec:
            print(f"[skip] {sid}: 讲义无内容"); fail += 1; continue
        done, msg = apply(sid, sec)
        if done:
            print(f"[ok]   {sid:<22} {title} +{msg}"); ok += 1
        else:
            print(f"[fail] {sid}: {msg}"); fail += 1
    print(f"\n完成：升级 {ok} 篇，失败/跳过 {fail} 篇")


if __name__ == '__main__':
    main()
