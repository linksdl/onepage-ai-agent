#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深蓝学院 / 自动驾驶之心 具身课程讲义（/Users/shengdaolin/Techs/PhyAI-shenlan、PhyAIs）1:1 迁入技能文档。
规则与 migrate_autodrive.py 相同：≥20 页讲义 PDF、去重、排除「预习资料」「综述」论文、逐页抽取文本、幂等整节替换。
17-吴恩达机器人学习课件 下的 ipynb 为吴恩达深度学习课的编程作业答案（课程正文已迁），不属讲义，不迁。
"""
import os, re, sys, hashlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from migrate_d2l_fulltext import apply  # noqa: E402
import migrate_autodrive as A  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRCS = ["/Users/shengdaolin/Techs/PhyAI-shenlan", "/Users/shengdaolin/Techs/PhyAIs"]
LABEL = "深蓝学院 / 自动驾驶之心课程讲义"

# 课程目录名关键字 → 技能 id（按顺序首个命中；None 表示按章细分）
COURSE_SKILL = [
    ("工业机器人控制课程", None), ("CUDA入门", None), ("人形机器人系统", None), ("大模型微调与部署", None),
    ("机器人学中的状态估计", "ad-filter"), ("数值优化", "robot-numopt"), ("移动机器人运动规划", "mobile-robots"),
    ("机器人抓取与操作", "manipulation"), ("四足机器人", "quadruped-rl"), ("人形机器人运动控制", "humanoid-wholebody"),
    ("RAG系统", "rag"), ("具身智能算法与实战", "robot-overview"), ("VLA算法与实战", "vla"), ("VLN", "vln"),
    ("Diffusion", "dp"), ("足式机器人", "quadruped-rl"), ("MuJoCo", "mujoco"), ("目标导航", "nav-manip"),
    ("具身大脑", "hier-policy"), ("数采与遥操", "teleop"), ("VLA+RL", "vla-rl"), ("产品经理", "production"),
    ("具身世界模型", "embodied-world-model"),
]


def file_skill(course, fname):
    both = course + " " + fname
    if "工业机器人控制课程" in course:
        m = re.search(r'第([一二三四五六七八九十]+)章', fname)
        if m and m.group(1) in ("八",): return "ro-dyn"
        if m and m.group(1) in ("九", "十", "十一"): return "ro-control"
        if m and m.group(1) in ("三", "四", "五", "六", "七"): return "kinematics"
        return "manipulation"
    if "CUDA入门" in course:
        return "onnx-trt" if re.search(r'TensorRT', fname) else "cuda"
    if "人形机器人系统" in course:
        if re.search(r'第2章|行走', fname): return "humanoid-wholebody"
        if re.search(r'第3章|建图|定位', fname): return "slam"
        if re.search(r'第4章|第5章', fname): return "mobile-robots"
        if re.search(r'第6章|感知', fname): return "pointcloud"
        return "humanoid"
    if "大模型微调与部署" in course:
        return "llm-deploy" if re.search(r'部署|量化|vLLM|推理', fname) else "sft"
    if "MuJoCo" in course:
        return "sim2real" if re.search(r'Sim2Real|sim2real', fname) else "mujoco"
    for kw, sid in COURSE_SKILL:
        if sid and kw in course:
            return sid
    return None


def course_of(rel):
    parts = rel.split(os.sep)
    return next((p for p in parts if re.match(r'^(\d{2,8}-?\s?|深蓝)', p)), parts[0])


def main():
    decks = []
    for src in SRCS:
        A.SRC = src
        decks += [(src, rel, r) for rel, r in A.collect()]
    stat, ok, fail = {}, 0, 0
    unmapped = []
    for src, rel, r in decks:
        course = course_of(rel)
        sid = file_skill(course, rel)
        if not sid:
            unmapped.append(rel); fail += 1; continue
        t = A.extract(r)
        if len(t) < 300:
            fail += 1; continue
        ch = A.chapter_name(rel)
        key = f"{A.slug(course)}-{hashlib.md5(rel.encode()).hexdigest()[:8]}"
        sec = f"<!-- course-full-migration:phyai:{key} -->\n## {LABEL} · {re.sub(r'^\\d+-', '', course)} · {ch}\n\n{t}\n"
        done, msg = apply(sid, sec, key, course="phyai")
        stat[sid] = stat.get(sid, 0) + 1
        ok += done; fail += (not done)
    with open(os.path.join(ROOT, "materials/课程库盘点.json"), encoding="utf-8") as f:
        inv = json.load(f)
    inv["phyai_decks_total"] = len(decks); inv["phyai_decks_done"] = ok
    with open(os.path.join(ROOT, "materials/课程库盘点.json"), "w", encoding="utf-8") as f:
        json.dump(inv, f, ensure_ascii=False)
    for u in unmapped:
        print("[skip] 无映射", u)
    print(f"完成：迁移 {ok} 份讲义，失败 {fail} 份；落点分布：" + ", ".join(f"{k}×{v}" for k, v in sorted(stat.items())))


if __name__ == '__main__':
    main()
