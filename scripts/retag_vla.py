#!/usr/bin/env python3
"""VLA 面试题库（160 题）按题目内容重挂技能标签。

逐题人工指定标签（每题都含 `vla` 或 `vla-rl` 作为主题锚点，再按题干挂 1~2 个具体技能点），
同步更新 front matter 的 tags、首行「关联技能点」与 version。标签必须是 sources/skills.md 现存技能点。
用法：python3 scripts/retag_vla.py [--dry-run]
"""
import argparse
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IV_DIR = os.path.join(ROOT, "sources", "content", "interview")

T = {
    # 第 1 章 VLA 核心概念、模块与评估
    "1.1.1": ["vla", "vlm", "humanoid"], "1.1.2": ["vla", "vlm", "vis-token"],
    "1.1.3": ["vla", "mm-fusion", "contrastive"], "1.1.4": ["vla", "unified-action", "tokenization"],
    "1.1.5": ["vla", "sft", "embodied-scaling"], "1.2.1": ["vla", "vit", "cv-feature"],
    "1.2.2": ["vla", "llm", "transformer"], "1.2.3": ["vla", "mm-fusion", "vit"],
    "1.2.4": ["vla", "unified-action", "dp"], "1.2.5": ["vla", "vla-efficient", "flow-match"],
    "1.2.6": ["vla", "dl-train", "algo-arch"], "1.2.7": ["vla", "loss-func", "sft"],
    "1.2.8": ["vla", "transformer", "tf-attention"], "1.2.9": ["vla", "generalist-policy", "scaling-law"],
    "1.2.10": ["vla", "mm-fusion", "distribution-shift"],
    "1.3.1": ["vla", "bench-embodied", "metrics"], "1.3.2": ["vla", "bench-embodied", "closed-loop-eval"],
    "1.3.3": ["vla", "closed-loop-eval", "distribution-shift"], "1.3.4": ["vla", "bench-embodied", "model-monitor"],
    "1.3.5": ["vla", "bench-embodied", "metrics"], "1.3.6": ["vla", "bench-embodied", "metrics"],
    "1.3.7": ["vla", "bench-embodied", "anomaly-det"], "1.3.8": ["vla", "bench-embodied", "data-pipeline"],
    "1.3.9": ["vla", "bench-embodied", "closed-loop-eval"], "1.3.10": ["vla", "bench-embodied", "agent-eval"],
    # 第 2 章 强化学习与 VLA
    "2.1.1": ["vla-rl", "rl-mdp"], "2.1.2": ["vla-rl", "rl-robot"], "2.1.3": ["vla-rl", "rl-robot"],
    "2.1.4": ["vla-rl", "sparse-reward"], "2.1.5": ["vla-rl", "dqn", "rl-ppo"], "2.1.6": ["vla-rl", "rl-lib"],
    "2.1.7": ["vla-rl", "bandit"], "2.1.8": ["vla-rl", "sft"], "2.1.9": ["vla-rl", "transfer-learning"],
    "2.1.10": ["vla-rl", "unified-action"],
    "2.2.1": ["vla-rl", "a2c"], "2.2.2": ["vla-rl", "ddpg"], "2.2.3": ["vla-rl", "dl-train"],
    "2.2.4": ["vla-rl", "distribution-shift"], "2.2.5": ["vla-rl", "generalist-policy"], "2.2.6": ["vla-rl", "sac"],
    "2.2.7": ["vla-rl", "embodied-data"], "2.2.8": ["vla-rl", "sparse-reward"], "2.2.9": ["vla-rl", "mm-fusion"],
    "2.2.10": ["vla-rl", "meta-learn"],
    "2.3.1": ["vla-rl", "production"], "2.3.2": ["vla-rl", "edge-infer"], "2.3.3": ["vla-rl", "rt-loop"],
    "2.3.4": ["vla-rl", "latency-tuning"], "2.3.5": ["vla-rl", "fault-tolerance"], "2.3.6": ["vla-rl", "cloud-edge"],
    "2.3.7": ["vla-rl", "model-monitor"], "2.3.8": ["vla-rl", "mpc"], "2.3.9": ["vla-rl", "safety-layer"],
    "2.3.10": ["vla-rl", "data-loop"],
    # 第 3 章 动作生成
    "3.1.1": ["vla", "unified-action"], "3.1.2": ["vla", "unified-action", "il"], "3.1.3": ["vla", "mm-fusion"],
    "3.1.4": ["vla", "unified-action", "tokenization"], "3.1.5": ["vla", "vla-efficient"], "3.1.6": ["vla", "mamba"],
    "3.1.7": ["vla", "vla-efficient"], "3.1.8": ["vla", "rt-loop"], "3.1.9": ["vla", "unified-action", "tokenization"],
    "3.1.10": ["vla", "mm-fusion"],
    "3.2.1": ["vla", "vla-efficient"], "3.2.2": ["vla", "distribution-shift"], "3.2.3": ["vla", "vla-rl"],
    "3.2.4": ["vla", "mm-fusion"], "3.2.5": ["vla", "mamba"], "3.2.6": ["vla", "safety-layer"],
    "3.2.7": ["vla", "vla-efficient", "quant"], "3.2.8": ["vla", "dp"], "3.2.9": ["vla", "multi-agent"],
    "3.2.10": ["vla", "llm", "guardrails"], "3.2.11": ["vla", "generalist-policy"], "3.2.12": ["vla", "safety-layer"],
    # 第 4 章 部署与工程化、性能优化、部署实战
    "4.1.1": ["vla", "production"], "4.1.2": ["vla", "edge-infer"], "4.1.3": ["vla", "onnx-trt"],
    "4.1.8": ["vla", "edge-infer", "jetson"], "4.1.15": ["vla", "edge-infer", "ad-hw"], "4.1.16": ["vla", "production"],
    "4.1.17": ["vla", "quant"], "4.1.18": ["vla", "docker"], "4.1.19": ["vla", "data-pipeline", "rt-loop"],
    "4.1.20": ["vla", "vllm", "latency-tuning"], "4.1.21": ["vla", "sensors", "mm-fusion"], "4.1.22": ["vla", "mlops"],
    "4.1.23": ["vla", "quant", "jetson"], "4.1.24": ["vla", "data-system"], "4.1.25": ["vla", "perm-tiers", "observability"],
    "4.1.26": ["vla", "model-monitor"], "4.1.27": ["vla", "cloud-edge", "robot-sdk"], "4.1.28": ["vla", "cuda", "onnx-trt"],
    "4.2.1": ["vla", "latency-tuning"], "4.2.2": ["vla", "slm"], "4.2.3": ["vla", "dl-train", "data-aug"],
    "4.2.4": ["vla", "tuning"], "4.2.5": ["vla", "infer-kv"], "4.2.6": ["vla", "vllm"], "4.2.7": ["vla", "dist-train"],
    "4.2.8": ["vla", "generalist-policy"], "4.2.9": ["vla", "edge-infer"], "4.2.10": ["vla", "quant"],
    "4.2.11": ["vla", "prune"], "4.2.12": ["vla", "distill"], "4.2.13": ["vla", "distribution-shift"],
    "4.2.14": ["vla", "latency-tuning"], "4.2.15": ["vla", "dl-train"], "4.2.16": ["vla", "dist-train"],
    "4.2.17": ["vla", "edge-infer"], "4.2.18": ["vla", "sft", "model-monitor"], "4.2.19": ["vla", "imbalanced"],
    "4.2.20": ["vla", "rt-loop"], "4.2.21": ["vla", "vla-efficient"], "4.2.22": ["vla", "production"],
    "4.2.23": ["vla", "quant", "onnx-trt"], "4.2.24": ["vla", "data-pipeline"],
    "4.2.25": ["vla", "distribution-shift", "peft-adapter"],
    "4.3.1": ["vla", "production"], "4.3.2": ["vla", "cloud-edge"], "4.3.3": ["vla", "data-pipeline", "mm-fusion"],
    "4.3.4": ["vla", "docker"], "4.3.5": ["vla", "onnx-trt"], "4.3.6": ["vla", "edge-infer", "ad-hw"],
    "4.3.7": ["vla", "production"], "4.3.8": ["vla", "model-monitor", "observability"], "4.3.9": ["vla", "quant", "prune"],
    "4.3.10": ["vla", "k8s"], "4.3.11": ["vla", "onnx-trt"], "4.3.12": ["vla", "edge-infer", "quant"],
    "4.3.13": ["vla", "data-pipeline"], "4.3.14": ["vla", "distribution-shift"],
    "4.3.15": ["vla", "model-monitor", "anomaly-det"], "4.3.16": ["vla", "robot-sdk", "ethercat"],
    "4.3.17": ["vla", "cloud-edge"], "4.3.18": ["vla", "quant", "slm"], "4.3.19": ["vla", "safety-layer"],
    "4.3.20": ["vla", "injection-defense", "safety-layer"], "4.3.21": ["vla", "pt-ckpt", "mlops"],
    "4.3.22": ["vla", "onnx-trt"], "4.3.23": ["vla", "latency-tuning"], "4.3.24": ["vla", "vllm"],
    "4.3.25": ["vla", "peft-adapter"], "4.3.26": ["vla", "mcp", "tool-routing"], "4.3.27": ["vla", "observability"],
    "4.3.28": ["vla", "cost-ctrl"], "4.3.29": ["vla", "responsible-ai", "fed-learn"], "4.3.30": ["vla", "mlops"],
    # 第 5 章 综合应用
    "5.1": ["vla", "algo-arch"], "5.2": ["vla", "vlm", "mm-fusion"], "5.3": ["vla", "hri-safety", "manipulation"],
    "5.4": ["vla", "mm-fusion"], "5.5": ["vla", "edge-infer", "ad-hw"], "5.6": ["vla", "bench-embodied"],
    "5.7": ["vla", "llm", "vlm"], "5.8": ["vla", "production", "mlops"], "5.9": ["vla", "anomaly-det", "cv-det"],
    "5.10": ["vla", "vla-frontier", "embodied-scaling"],
}


def skill_ids():
    ids = set()
    for line in open(os.path.join(ROOT, "sources", "skills.md"), encoding="utf-8"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) >= 8 and re.fullmatch(r"`[a-z0-9][a-z0-9-]*`", c[0]):
            ids.add(c[0].strip("`"))
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ids = skill_ids()
    bad = {q: [t for t in ts if t not in ids] for q, ts in T.items() if any(t not in ids for t in ts)}
    if bad:
        sys.exit("无效标签：%s" % bad)
    files = {}
    for f in glob.glob(os.path.join(IV_DIR, "2026-12-08-vla-*.md")):
        m = re.search(r"vla-(\d+)-(\d+)(?:-(\d+))?\.md$", f)
        files[".".join(x for x in m.groups() if x)] = f
    if set(files) != set(T):
        sys.exit("题号不一致：缺 %s；多 %s" % (sorted(set(files) - set(T)), sorted(set(T) - set(files))))
    n = 0
    for q, f in files.items():
        s = open(f, encoding="utf-8").read()
        tags = T[q]
        s2 = re.sub(r"^tags = \[.*?\]$", "tags = [%s]" % ", ".join('"%s"' % t for t in tags), s, count=1, flags=re.M)
        s2 = re.sub(r"(\*\*关联技能点\*\* → ).*$", lambda m: m.group(1) + "、".join("`%s`" % t for t in tags),
                    s2, count=1, flags=re.M)
        mm = re.search(r"^version = (\d+)", s2, re.M)
        s2 = s2[:mm.start()] + "version = %d" % (int(mm.group(1)) + 1) + s2[mm.end():]
        if s2 != s and not args.dry_run:
            with open(f, "w", encoding="utf-8") as fh:
                fh.write(s2)
        n += s2 != s
    print(("DRY " if args.dry_run else "") + "VLA 题库 %d 题，更新 %d 题" % (len(files), n))


if __name__ == "__main__":
    main()
