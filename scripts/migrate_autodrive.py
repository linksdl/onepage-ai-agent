#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动驾驶课程库（/Users/shengdaolin/Techs/AutoDrive/*，深蓝学院 / 自动驾驶之心等课程讲义）1:1 迁入技能文档。

- 只处理 ≥20 页的讲义 PDF；课程大纲（几页）不迁；「预习资料」「综述」目录下的论文属于论文通道，不混入课程正文；
- 同一讲义在库中常有多个副本（001.xxx.pdf / 【文档】xxx.pdf / x.xxx.pdf）：按文件 md5 与 (页数, 第2页文本) 去重；
- 每份讲义为一个正文块：逐页抽取文本（NFKC 归一化），页间以空行分隔，正文一字不改；幻灯片中的图不抽取。
- 幂等：按 <!-- course-full-migration:autodrive:<讲义键> --> 标记整节替换，讲义键 = 课程目录与文件名清洗后的 slug。
"""
import os, re, sys, glob, hashlib, logging, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from migrate_d2l_fulltext import apply  # noqa: E402
from pypdf import PdfReader  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "/Users/shengdaolin/Techs/AutoDrive"
logging.disable(logging.CRITICAL)

# 课程目录名关键字 → 技能 id（按顺序首个命中）
COURSE_SKILL = [
    ("CUDA与TensorRT", None),                      # 按章细分，见 file_skill
    ("深蓝学院-规划控制实战", None),                  # 按章细分
    ("规划控制理论&实战", None),                     # 按章细分
    ("Transformer的分割检测", None),                # 按章细分
    ("自动驾驶产品经理", "production"), ("面向自动驾驶的C++", "cpp"),
    ("BEV感知全栈", "bev"), ("单目3D与单目BEV", "bev"), ("BEV模型部署", "onnx-trt"),
    ("多模态融合3D目标检测", "mm-fusion"), ("毫米波雷达和视觉融合", "mm-fusion"),
    ("毫米波&4D毫米波雷达", "radar"), ("多传感器融合跟踪", "mot"), ("车道线", "lane-det"),
    ("Occupancy", "occupancy"), ("Carla", "carla"), ("世界模型", "world-model"), ("在线高精地图", "hd-map"),
    ("3DGS", "gs"), ("4D标注", "auto-labeling"), ("轨迹预测", "traj-pred"),
]
COURSE_LABEL = "深蓝学院 / 自动驾驶之心课程讲义"


def file_skill(course, fname):
    if "CUDA与TensorRT" in course:
        return "cuda" if re.search(r'第[一二12]章', fname) else "onnx-trt"
    if "深蓝学院-规划控制实战" in course:
        m = re.search(r'第([一二三四五六七八])章', fname)
        return {"一": "ad-overview", "二": "motion-control", "三": "motion-control", "四": "ilqr", "五": "mpc",
                "六": "path-planning", "七": "decision", "八": "path-planning"}.get(m.group(1), "path-planning") if m else "path-planning"
    if "规划控制理论&实战" in course:
        if re.search(r'第1章|导论', fname):
            return "ad-overview"
        return "decision" if re.search(r'第3章|决策规划', fname) else ("ro-control" if re.search(r'第4章|控制算法', fname) else "path-planning")
    if "Transformer的分割检测" in course:
        if "分割" in fname:
            return "cv-seg"
        return "open-vocab" if re.search(r'开放场景|大模型', fname) else ("cv-det" if "检测" in fname else "transformer")
    for kw, sid in COURSE_SKILL:
        if sid and kw in course:
            return sid
    return None


def slug(s):
    s = re.sub(r'^\d{8}-', '', s)
    s = re.sub(r'-ok$', '', s, flags=re.I).replace('（视频+答疑）', '').replace('（视频 答疑）', '').strip()
    s = re.sub(r'[\s/\\:*?"<>|（）()&，,、．.]+', '-', s).strip('-')
    return s[:60] or "x"


def chapter_name(fname):
    s = os.path.splitext(os.path.basename(fname))[0]
    s = re.sub(r'^(\d+[_.\s-]*|【文档】|x\d*_?)', '', s)
    s = re.sub(r'(?i)ppt|课件|文档', '', s)
    return re.sub(r'\s+', ' ', s).strip(' -_') or os.path.splitext(os.path.basename(fname))[0]


def course_of(rel):
    parts = rel.split(os.sep)
    return next((p for p in parts[1:] if re.match(r'^(\d{8}-|深蓝学院-)', p)), parts[1])


def collect():
    seen, decks = set(), []
    for p in sorted(glob.glob(os.path.join(SRC, "**", "*.pdf"), recursive=True)):
        rel = os.path.relpath(p, SRC)
        if "预习资料" in rel or "综述" in rel:
            continue
        with open(p, 'rb') as f:
            h = hashlib.md5(f.read()).hexdigest()
        if h in seen:
            continue
        try:
            r = PdfReader(p)
            n = len(r.pages)
            if n < 20:
                continue
            k = (n, (r.pages[min(1, n - 1)].extract_text() or '')[:200])
            if k in seen:
                continue
            seen.add(h); seen.add(k)
            decks.append((rel, r))
        except Exception:
            continue
    return decks


def extract(r):
    pages = []
    for pg in r.pages:
        t = unicodedata.normalize('NFKC', pg.extract_text() or '')
        ls = [ln.strip() for ln in t.split('\n')]
        ls = [ln for ln in ls if ln]
        if ls:
            pages.append('\n'.join(ls))
    t = '\n\n'.join(pages)
    try:                                                    # 数学字母数字抽取成孤立代理对：合并，无法合并的替换
        t = t.encode('utf-16', 'surrogatepass').decode('utf-16', 'replace')
    except UnicodeDecodeError:
        t = t.encode('utf-8', 'replace').decode('utf-8')
    return t


def main():
    decks = collect()
    stat = {}
    ok = fail = 0
    for rel, r in decks:
        course = course_of(rel)
        sid = file_skill(course, rel)
        if not sid:
            print(f"[skip] 无映射 {rel}"); fail += 1; continue
        t = extract(r)
        if len(t) < 300:
            fail += 1; continue
        ch = chapter_name(rel)
        key = f"{slug(course)}-{hashlib.md5(rel.encode()).hexdigest()[:8]}"
        sec = f"<!-- course-full-migration:autodrive:{key} -->\n## {COURSE_LABEL} · {re.sub(r'^\\d{8}-', '', course)} · {ch}\n\n{t}\n"
        done, msg = apply(sid, sec, key, course="autodrive")
        stat[sid] = stat.get(sid, 0) + 1
        ok += done; fail += (not done)
    import json
    with open(os.path.join(ROOT, "materials/课程库盘点.json"), "w", encoding="utf-8") as f:   # 供执行清单读取分母
        json.dump({"autodrive_decks_total": len(decks), "autodrive_decks_done": ok}, f, ensure_ascii=False)
    print(f"完成：迁移 {ok} 份讲义，失败 {fail} 份；落点分布：" + ", ".join(f"{k}×{v}" for k, v in sorted(stat.items())))


if __name__ == '__main__':
    main()
