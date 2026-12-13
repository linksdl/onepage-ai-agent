#!/usr/bin/env python3
"""合并过细技能点（2026-12-13 用户授权「合并还没做，那就继续合并」）。

判据（与《技能库诊断报告》一致）：同义或属于另一技能点的子步骤；本地课程/题库里没有独立成章；
真实招聘 JD 不单独点名。合并时被并技能点的正文整篇附入主技能（1:1 保留，标题降一级），
全库对被并 id 的引用（技能表父子列 / 面试题 tags / 岗位 / 论文 / 资源 / 课程映射）改指主技能点。

幂等：重复运行不会叠加。用法：python3 scripts/merge_fine_skills.py [--preview]
"""
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SK = os.path.join(ROOT, "sources/skills.md")
CONTENT = os.path.join(ROOT, "sources/content/skills")
TODAY = "2026-12-13"
LEVELS = ["入门", "基础", "进阶", "高阶", "资深"]

# (被并 id, 主 id, 主技能点新名称或 None=不改名, 主技能点学习要点追加或 None=不追加)
MERGES = [
    # ---- AI Agent ----
    ("parallel-call", "func-call", None, "并行工具调用（单轮多工具并发、结果汇聚与依赖排序）"),
    ("orchestrator", "multi-agent", None, "主从编排 Orchestrator-Worker（任务拆解、分派策略、结果汇总、Worker 生命周期）"),
    ("subagent-dispatch", "multi-agent", None, "子 Agent 派发（上下文隔离、生命周期管理、结果校验）"),
    ("pipeline-orch", "multi-agent", None, "流水线编排（阶段串行、Artifact 传递、并行扇出/汇聚）"),
    ("consensus", "multi-agent", None, "一致性裁决（多源投票、可信度加权、冲突消解）"),
    ("tracing", "observability", None, "全链路追踪（trace/span、LangSmith/Langfuse/W&B 追踪）"),
    ("model-routing", "cascade", None, "模型分级路由（难度预估、小模型先行、失败升级）"),
    ("lt-memory", "memory", None, "跨会话持久记忆（长期记忆的存储、检索与遗忘）"),
    ("ctx-window", "memory", None, "上下文窗口管理（裁剪、摘要、装载优先级）"),
    ("think-budget", "cost-ctrl", None, "推理预算控制（难度估计、分级思考、预算上限止损）"),
    ("fault-recovery", "fault-tolerance", None, "异常检测-降级-恢复策略链（重试/熔断/降级/回切）"),
    # ---- 机器人 / 具身 / 自驾 ----
    ("ro-kin", "kinematics", None, "POE 指数积公式、雅可比与奇异值"),
    ("ad-control", "ro-control", "控制理论", "车辆纵向/横向控制中的应用（PID、LQR、纯跟踪）"),
    ("ro-diffgeo", "ad-geo", None, "流形与切空间、黎曼度量、完整/非完整约束"),
    ("ro-probopt", "robot-numopt", "概率与数值优化", "位姿图优化、采样规划、轨迹优化、高斯过程与贝叶斯优化、最优传输"),
    ("s2r-gap", "sim2real", None, "仿真-现实差距度量与定位"),
    ("ad-guardrail", "safety-layer", None, "驾驶安全护栏（规则兜底、MRM 最小风险策略）"),
    ("eval-protocol", "bench-embodied", None, "评测协议设计（任务集、rollout 次数、统计口径）"),
    ("physics-eval", "bench-embodied", None, "物理理解评测"),
    ("fast-token", "unified-action", None, "FAST 动作词元化（DCT+BPE）"),
    ("policy-iface", "rt-loop", None, "策略-控制接口设计（动作分段下发、插值、阻抗/位置模式切换）"),
    ("ttc-action", "vla-efficient", None, "动作推理时扩展（测试时搜索/多候选择优）"),
    ("data-quality", "embodied-data", None, "具身数据质量评估"),
    ("ego-data", "embodied-data", None, "第一人称数据管线"),
    ("wfm-native-pretrain", "wfm", None, "世界模型原生预训练"),
    ("wfm-posttrain", "wfm", None, "WFM 下游定制"),
    ("unified-ugp", "wfm", None, "理解-生成-预测统一架构（Mixture-of-Transformers）"),
    ("long-horizon-state", "world-model", None, "长时程世界状态保持（物体恒存、延迟效应）"),
    ("wm-rollout-drift", "world-model", None, "世界模型 rollout 漂移与一致性校准"),
    ("interactive-sim", "world-model", None, "交互式世界仿真（动作条件预测、闭环一致性）"),
    ("embodied-roadmap", "algo-arch", None, "机器人技术路线规划"),
    ("occ-flow", "occupancy", None, "占用流预测（联合时空占用预测）"),
]
MAP = {d: k for d, k, _, _ in MERGES}


def sub_of(row):
    return [s.strip() for s in row.split("|")[7].split(";") if s.strip()]


def process_skills(preview):
    text = open(SK, encoding="utf-8").read()
    if all(f"| `{d}` |" not in text for d in MAP) and all(
            note is None or note not in text for _, _, _, note in MERGES):
        print("[skip] skills.md 已合并")
        return text
    lines = text.splitlines()
    drop_rows = {re.match(r"^\| `([a-z0-9-]+)` \|", l).group(1): l
                 for l in lines if l.startswith("| `") and re.match(r"^\| `([a-z0-9-]+)` \|", l).group(1) in MAP}
    out, rename = [], {}
    for ln in lines:
        m = re.match(r"^\| `([a-z0-9-]+)` \|(.*)\|$", ln)
        if not m:
            out.append(ln)
            continue
        sid = m.group(1)
        if sid in MAP:
            continue
        parts = [p.strip() for p in m.group(2).split("|")]
        # parts: 名称, 要点, 状态, 父, 子, 子领域, 来源
        for d, k, name, note in MERGES:
            if k != sid or d not in drop_rows:
                continue
            if name:
                if parts[0] != name:
                    rename[sid] = (parts[0], name)
                parts[0] = name
            if note and note not in parts[1]:
                parts[1] = parts[1] + "、" + note
            dp = [p.strip() for p in drop_rows[d].split("|")[2:-1]]
            for s_ in [x for x in dp[5].split(";") if x]:
                if s_ not in parts[5].split(";"):
                    parts[5] = (parts[5] + ";" + s_) if parts[5] else s_
            if dp[6] and dp[6] != "—" and dp[6] not in parts[6]:
                parts[6] = parts[6] + "；" + dp[6]
        out.append("| `" + sid + "` | " + " | ".join(parts) + " |")
    text = "\n".join(out) + "\n"
    # 父子列 / 学习序列里的被并 id → 主 id（去重）
    def fix_ids(mo):
        ids = []
        for x in re.split(r"[;\s]+", mo.group(2)):
            x = x.strip("`")
            if not x:
                continue
            x = MAP.get(x, x)
            if x not in ids:
                ids.append(x)
        return mo.group(1) + ";".join(f"`{x}`" for x in ids) + mo.group(3)
    text = re.sub(r"(\| )((?:`[a-z0-9-]+`(?:; )?)+)( \|)", fix_ids, text)
    # 段计数与总数
    for lv in LEVELS:
        seg = re.search(rf"(^## {lv}（)(\d+)(）.*)$", text, re.M)
        if not seg:
            continue
        block = re.search(rf"^## {lv}（\d+）.*?(?=^## |\Z)", text, re.M | re.S).group(0)
        cnt = len(re.findall(r"^\| `[a-z0-9-]+` \|", block, re.M))
        text = text.replace(seg.group(0), f"{seg.group(1)}{cnt}{seg.group(3)}", 1)
    total = sum(len(re.findall(r"^\| `[a-z0-9-]+` \|",
                               re.search(rf"^## {lv}（\d+）.*?(?=^## |\Z)", text, re.M | re.S).group(0), re.M))
                for lv in LEVELS if re.search(rf"^## {lv}（\d+）", text, re.M))
    text = re.sub(r"当前共 \*\*\d+\*\* 个技能点", f"当前共 **{total}** 个技能点", text, count=1)
    print(f"{'[preview]' if preview else '[ok]'} skills.md 合并 {len(MAP)} 点，总数 → {total}；改名 {rename}")
    if not preview:
        with open(SK, "w", encoding="utf-8") as f:
            f.write(text)
    return text


def body_of(text):
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip() == "## 技能概述":
            return lines[:i], lines[i:]
    return lines[:min(6, len(lines))], lines[min(6, len(lines)):]


def merge_bodies(preview):
    for d, k, _, _ in MERGES:
        kp, dp = os.path.join(CONTENT, f"{k}.md"), os.path.join(CONTENT, f"{d}.md")
        if not os.path.exists(dp):
            print(f"[skip] {d} 已并入 {k}")
            continue
        kt = open(kp, encoding="utf-8").read()
        dt = open(dp, encoding="utf-8").read()
        head, body = body_of(dt)
        h1 = next((l for l in head if l.startswith("# ")), f"# {d}")
        title = h1[2:].strip()
        demoted = []
        for ln in body:
            if re.match(r"^#{2,5} ", ln):
                ln = "#" + ln
            ln = re.sub(rf"`{re.escape(d)}`", f"`{k}`", ln)
            demoted.append(ln)
        app = f"\n\n<!-- merge:{d} -->\n\n## 并入：{title}\n\n" + "\n".join(demoted).strip() + "\n"
        nt = re.sub(r"(?m)^version = (\d+)", lambda m: f"version = {int(m.group(1)) + 1}", kt, count=1)
        nt = re.sub(r'(?m)^updated = "[^"]+"', f'updated = "{TODAY}"', nt, count=1)
        if f"<!-- merge:{d} -->" in kt:
            s = kt.index(f"<!-- merge:{d} -->")
            e = re.compile(r"(?m)^<!-- merge:|^<!-- course-full-migration:").search(kt, s + 20)
            nt = kt[:s] + app.lstrip("\n") + ("\n" + kt[e.start():].lstrip("\n") if e else "")
            nt = re.sub(r"(?m)^version = (\d+)", lambda m: f"version = {int(m.group(1))}", nt, count=1)
        else:
            nt = nt.rstrip("\n") + app
        print(f"{'[preview]' if preview else '[ok]'} {d} → {k}：附入正文 {len(dt)} 字符")
        if not preview:
            with open(kp, "w", encoding="utf-8") as f:
                f.write(nt.rstrip("\n") + "\n")
            os.remove(dp)


def fix_refs(preview):
    files = [SK]
    for sub in ("interview", "paper-notes", "posts", "research"):
        files += glob.glob(os.path.join(ROOT, f"sources/content/{sub}/*.md"))
    files += glob.glob(os.path.join(CONTENT, "*.md"))
    files += [os.path.join(ROOT, "sources", f) for f in
              ("positions.md", "papers.md", "resources.md", "course_chapters.md", "research.md")]
    changed = 0
    for p in files:
        if not os.path.exists(p):
            continue
        t = open(p, encoding="utf-8").read()
        if not any(re.search(rf"(?<![a-z0-9-]){re.escape(d)}(?![a-z0-9-])", t) for d in MAP):
            continue
        nt = t
        for d, k in MAP.items():
            nt = re.sub(rf"(?<![a-z0-9-]){re.escape(d)}(?![a-z0-9-])", k, nt)
        # 列表去重：a;k;k → a;k ；["k","k"] → ["k"]
        nt = re.sub(r"(?m)^tags = \[(.*?)\]",
                    lambda m: "tags = [" + ", ".join(dict.fromkeys(re.findall(r'"[^"]+"', m.group(1)))) + "]", nt)
        nt = re.sub(r"关联技能点\*\* → [^\n]*",
                    lambda m: "关联技能点** → " + "、".join(dict.fromkeys(re.findall(r"`[^`]+`", m.group(0)))), nt)
        nt = re.sub(r"(?<![a-z0-9`-])((?:[a-z0-9-]+;)+[a-z0-9-]+)(?![a-z0-9-`])",
                    lambda m: ";".join(dict.fromkeys(m.group(1).split(";"))), nt)
        if nt != t:
            changed += 1
            if not preview:
                with open(p, "w", encoding="utf-8") as f:
                    f.write(nt)
    print(f"{'[preview]' if preview else '[ok]'} 引用改指主技能点：{changed} 个文件")


if __name__ == "__main__":
    pv = "--preview" in sys.argv
    process_skills(pv)
    merge_bodies(pv)
    fix_refs(pv)
    print("预览完成，未写盘" if pv else "写盘完成")
