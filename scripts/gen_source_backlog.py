#!/usr/bin/env python3
"""生成「全库文档驱动」阅读清单 materials/techs/source-backlog.md。

覆盖 Techs 下全部有效课程/书籍文档（md + pdf），按课程主题分组。
原有 7 个源的源名与相对路径保持不变，兼容 docs-reading-state.json 已读记录。
跨目录重复课程（Learning 下的镜像）已去重，只保留权威源。
"""
import os, json, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = '/Users/shengdaolin/Techs'
STATE_P = os.path.join(ROOT, 'materials/techs/docs-reading-state.json')
OUT_P = os.path.join(ROOT, 'materials/techs/source-backlog.md')

# (源名, 相对 Techs 根路径, 类型 md/pdf/both)
SOURCES = [
    ('动手学深度学习 d2l', 'AI Basics/动手学深度学习/Dive_Into_Deep_Learning-Pytorch/Version2/d2l-zh-master/d2l-zh-master', 'md'),
    ('深度学习500问', 'AI Basics/DeepLearning-500-questions', 'md'),
    ('算法岗面试宝典', 'AI Basics/Interview-for-Algorithm-Engineer', 'md'),
    ('深度学习面试宝典', 'AI Basics/Deep-Learning-Interview-Book', 'md'),
    ('动手学机器学习', 'AI Basics/动手学机器学习', 'md'),
    ('花书 DeepLearning', 'AI Basics/DeepLearning-master', 'pdf'),
    ('动手学强化学习', 'AI Basics/动手学强化学习', 'pdf'),
    ('具身·大脑+小脑全栈', 'PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok', 'both'),
    ('LLM Cookbook', 'LLMs/llm-cookbook', 'both'),
    ('大模型专题与面试题', 'LLMs/LLMs', 'both'),
    ('LLM 面试题库', 'Learning/LLMs-Interview', 'both'),
    ('大模型微调与部署', 'PhyAI-shenlan/深蓝大模型微调与部署-ok', 'both'),
    ('工业级 RAG 与 Agent', 'PhyAI-shenlan/41-工业级 RAG系统与Agent应用开发实践', 'both'),
    ('自驾·规划控制与预测', 'AutoDrive/03-规划控制与预测', 'both'),
    ('自驾·感知与融合', 'AutoDrive/01-感知与融合', 'both'),
    ('自驾·传感器标定与融合', 'AutoDrive/02-传感器标定与融合', 'both'),
    ('自驾·3D场景重建', 'AutoDrive/08-3D场景重建', 'both'),
    ('自驾·仿真开发', 'AutoDrive/05-仿真开发', 'both'),
    ('自驾·4D标注与数据闭环', 'AutoDrive/09-4D标注', 'both'),
    ('自驾·产品与开发', 'AutoDrive/00-产品与开发', 'both'),
    ('自驾·论文带读', 'AutoDrive/07-论文带读', 'both'),
    ('端到端与 VLA 自驾', 'AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）', 'both'),
    ('具身·算法与实战', 'PhyAIs/20241101-具身智能算法与实战课程-ok', 'both'),
    ('具身·VLA 教程', 'PhyAIs/20250120-具身智能VLA算法与实战教程（视频+答疑）-ok', 'both'),
    ('具身·VLA+RL', 'PhyAIs/20260310-VLA+RL算法与实战课程-ok', 'both'),
    ('具身·Diffusion Policy', 'PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok', 'both'),
    ('具身·视觉语言导航 VLN', 'PhyAIs/20250215-视觉语言导航！VLN算法与实战课程（视频+答疑）', 'both'),
    ('具身·数采与遥操', 'PhyAIs/20260130-具身数采与遥操算法全栈课程（课程+答疑）', 'both'),
    ('具身·世界模型', 'PhyAIs/20260320-具身世界模型算法与实战教程', 'both'),
    ('机器人·抓取与操作', 'PhyAI-shenlan/34-深蓝-机器人抓取与操作', 'both'),
    ('机器人·四足强化学习', 'PhyAI-shenlan/39-四足机器人从动力学建模到强化学习', 'both'),
    ('机器人·人形运动控制', 'PhyAI-shenlan/40-人形机器人运动控制', 'both'),
    ('机器人·人形系统', 'PhyAI-shenlan/38-人形机器人系统：理论与实践第五期', 'both'),
    ('机器人·数值优化', 'PhyAI-shenlan/11-机器人中的数值优化 最新课程', 'both'),
    ('机器人·状态估计', 'PhyAI-shenlan/09-机器人学中的状态估计', 'both'),
    ('机器人·移动运动规划', 'PhyAI-shenlan/18-移动机器人运动规划新版', 'both'),
    ('机器人·工业控制', 'PhyAI-shenlan/15-工业机器人控制课程', 'both'),
    ('吴恩达机器人学习', 'PhyAI-shenlan/17-吴恩达机器人学习课件', 'both'),
    ('CUDA 与网络加速', 'PhyAI-shenlan/21-CUDA入门与深度神经网络加速', 'both'),
    ('具身与 VLA 面试题库', 'Interview', 'pdf'),
    ('LLM 面试专题', 'LLMs-Re', 'pdf'),
    ('强化学习经典教材', 'RL Books', 'pdf'),
]

def title_of_md(p):
    try:
        with open(p, encoding='utf-8', errors='ignore') as f:
            for line in f:
                m = re.match(r'^#\s+(.+)', line)
                if m: return m.group(1).strip()[:40]
    except Exception:
        pass
    return ''

D2L_ORDER = [
    'chapter_preliminaries','chapter_linear-networks','chapter_multilayer-perceptrons',
    'chapter_deep-learning-computation','chapter_convolutional-neural-networks',
    'chapter_convolutional-modern','chapter_recurrent-neural-networks','chapter_recurrent-modern',
    'chapter_attention-mechanisms','chapter_optimization','chapter_computational-performance',
    'chapter_computer-vision','chapter_natural-language-processing-pretraining',
    'chapter_natural-language-processing-applications','chapter_appendix-tools-for-deep-learning',
]
SKIP_FILES = {'INFO.md','STYLE_GUIDE.md','TERMINOLOGY.md','CONTRIBUTING.md','LICENSE','README.md','readme.md','readme_en.md','.DS_Store'}
SKIP_DIRS = {'imgs','img','images','image','assert','assets','figures','figure','code','.git','node_modules','__pycache__'}
SKIP_EXT = {'.png','.jpg','.jpeg','.gif','.mp4','.rar','.zip','.pyc','.pkl','.msg','.xml','.sample','.sh','.yaml','.yml','.ipynb','.py','.ttf','.woff'}

def collect():
    docs = []
    for src_name, rel, typ in SOURCES:
        d = os.path.join(BASE, rel)
        if not os.path.isdir(d):
            continue
        for cur, dirs, files in os.walk(d):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith('.')]
            for f in sorted(files):
                ext = os.path.splitext(f)[1].lower()
                if ext in SKIP_EXT or f in SKIP_FILES or f.startswith('.'):
                    continue
                is_md, is_pdf = ext == '.md', ext == '.pdf'
                if typ == 'md' and not is_md: continue
                if typ == 'pdf' and not is_pdf: continue
                if typ == 'both' and not (is_md or is_pdf): continue
                if is_md and f.endswith('_origin.md'): continue
                fp = os.path.join(cur, f)
                relpath = os.path.relpath(fp, d)
                parts = relpath.split(os.sep)
                group = parts[0] if len(parts) > 1 else '(根目录)'
                if src_name == '动手学深度学习 d2l' and group in {'chapter_installation','chapter_introduction','chapter_notation','chapter_preface','chapter_references'}:
                    continue
                title = title_of_md(fp) if is_md else os.path.splitext(f)[0]
                docs.append({'src':src_name,'group':group,'file':f,'relpath':relpath,'title':title,'size':os.path.getsize(fp)})
    return docs

def main():
    docs = collect()
    state = json.load(open(STATE_P)) if os.path.exists(STATE_P) else {}
    src_order = {s[0]:i for i,s in enumerate(SOURCES)}
    def group_key(x):
        g = x['group']
        if x['src'].startswith('动手学深度学习'):
            return D2L_ORDER.index(g) if g in D2L_ORDER else 99
        return 0
    docs.sort(key=lambda x:(src_order.get(x['src'],99), group_key(x), x['relpath']))
    for d in docs:
        d['key'] = f"{d['src']}::{d['relpath']}"
        d['status'] = state.get(d['key'], '待读')

    out = ['# 全库文档驱动阅读清单（脚本生成 · `python3 scripts/gen_source_backlog.py`）\n',
           '> **以本地课程/书籍文档为准**：逐篇逐节读内容 → 反推并校验它该映射到哪些技能 → 填充或纠正技能 md / 补面试题。',
           '> 清单覆盖 Techs 全部有效课程（md + pdf），原有 7 源 key 兼容旧已读记录；跨目录重复课程已去重。\n',
           '## 每轮流程（取 1 篇文档）',
           '1. 取下表第一个「待读」文档。md 直接读全文；pdf 用 `python3` + `pypdf` 抽文本。Techs 目录**只读**。',
           '2. 逐章/逐节理解内容，列出它实际讲的知识点（不要依赖预置映射）。',
           '3. 反推每个知识点对应哪些现有技能 ID；缺失/错误则补进该技能 md；全新领域则新增技能点。',
           '4. 文档里若是题目/例题，按 `sources/content/interview/` 规范补题。',
           '5. `python3 scripts/sync.py` → `~/.local/bin/hugo --minify --source site` → 清洁度校验（本地痕迹必须为 0）。',
           '6. 把该文档 key 写入 `docs-reading-state.json` 值为 `已读`，刷新本清单。',
           '7. 按课程主题批量推进；每 10 个技能一批校验、构建、提交、推送。\n']

    total = len(docs); done = sum(1 for d in docs if d['status'] == '已读')
    out.append(f'## 进度：{done}/{total} 篇文档已读\n')
    cur_src = cur_grp = None
    for d in docs:
        if d['src'] != cur_src:
            cur_src = d['src']; cur_grp = None
            sd = sum(1 for x in docs if x['src'] == cur_src and x['status'] == '已读')
            st = sum(1 for x in docs if x['src'] == cur_src)
            out.append(f'\n## {cur_src}（{sd}/{st}）\n')
        if d['group'] != cur_grp:
            cur_grp = d['group']
            out.append(f'\n### {cur_grp}\n')
            out.append('| 文档 | 标题/主题 | 状态 |')
            out.append('|---|---|---|')
        mark = '✅ 已读' if d['status'] == '已读' else '⬜ 待读'
        out.append(f"| `{d['file']}` | {d['title']} | {mark} |")

    open(OUT_P,'w').write('\n'.join(out) + '\n')
    print(f'全库清单已生成: {total} 篇, 已读 {done}, 待读 {total-done}')
    for s in SOURCES:
        n = sum(1 for x in docs if x['src'] == s[0])
        if n: print(f'  {n:5d}  {s[0]}')

if __name__ == '__main__':
    main()
