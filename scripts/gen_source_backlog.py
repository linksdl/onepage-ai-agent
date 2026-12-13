#!/usr/bin/env python3
"""生成「文档驱动」阅读清单 materials/techs/source-backlog.md。

与 gen_backlog.py（技能驱动）相反：这里以本地课程/书籍文档为工作单元，
每轮取一个「待读」文档，逐章逐节读内容，反推并校验它该映射到哪些技能，
再填充或纠正技能 md / 补面试题。状态由 docs-reading-state.json 记录（可断点）。
"""
import os, json, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = '/Users/shengdaolin/Techs/AI Basics'
STATE_P = os.path.join(ROOT, 'materials/techs/docs-reading-state.json')
OUT_P = os.path.join(ROOT, 'materials/techs/source-backlog.md')

# 要扫描的文档源（名称, 相对AI Basics路径, 类型）
SOURCES = [
    ('动手学深度学习 d2l', '动手学深度学习/Dive_Into_Deep_Learning-Pytorch/Version2/d2l-zh-master/d2l-zh-master', 'md'),
    ('深度学习500问', 'DeepLearning-500-questions', 'md'),
    ('算法岗面试宝典', 'Interview-for-Algorithm-Engineer', 'md'),
    ('深度学习面试宝典', 'Deep-Learning-Interview-Book', 'md'),
    ('动手学机器学习', '动手学机器学习', 'md'),
    ('花书 DeepLearning', 'DeepLearning-master', 'pdf'),
    ('动手学强化学习', '动手学强化学习', 'pdf'),
]

def title_of_md(p):
    try:
        with open(p, encoding='utf-8', errors='ignore') as f:
            for line in f:
                m = re.match(r'^#\s+(.+)', line)
                if m: return m.group(1).strip()[:40]
    except: pass
    return ''

# d2l 教材自然教学顺序（基础→进阶），其它源按目录名给个合理序
D2L_ORDER = [
    'chapter_preliminaries','chapter_linear-networks','chapter_multilayer-perceptrons',
    'chapter_deep-learning-computation','chapter_convolutional-neural-networks',
    'chapter_convolutional-modern','chapter_recurrent-neural-networks','chapter_recurrent-modern',
    'chapter_attention-mechanisms','chapter_optimization','chapter_computational-performance',
    'chapter_computer-vision','chapter_natural-language-processing-pretraining',
    'chapter_natural-language-processing-applications','chapter_appendix-tools-for-deep-learning',
]
# 非知识文档（元信息/Readme/工具安装），不作为阅读单元
SKIP_FILES = {'INFO.md','STYLE_GUIDE.md','TERMINOLOGY.md','CONTRIBUTING.md','LICENSE','README.md','readme.md'}
SKIP_GROUPS = {'chapter_installation','chapter_introduction','chapter_notation','chapter_preface','chapter_references'}

def collect():
    docs=[]
    for src_name, rel, typ in SOURCES:
        d=os.path.join(BASE, rel)
        if not os.path.isdir(d): continue
        for root, dirs, files in os.walk(d):
            dirs[:] = [x for x in dirs if not x.startswith('.') and x not in ('imgs','img','assert','assets','code','figures')]
            for f in sorted(files):
                if typ=='md' and (not f.endswith('.md') or f.endswith('_origin.md') or f in ('index.md','readme.md','README.md','summary.md')):
                    continue
                if typ=='pdf' and not f.endswith('.pdf'): continue
                fp=os.path.join(root,f)
                relpath=os.path.relpath(fp, d)
                # 章节分组：d2l 用一级章目录，其余用相对目录
                parts=relpath.split(os.sep)
                group=parts[0] if len(parts)>1 else '(根目录)'
                if f in SKIP_FILES or group in SKIP_GROUPS:
                    continue
                title=title_of_md(fp) if typ=='md' else f[:-4]
                sz=os.path.getsize(fp)
                docs.append({'src':src_name,'group':group,'file':f,'relpath':relpath,'abspath':fp,'title':title,'size':sz,'type':typ})
    return docs

def main():
    docs=collect()
    state=json.load(open(STATE_P)) if os.path.exists(STATE_P) else {}
    # 排序：源顺序→分组(教材自然序)→路径
    src_order={s[0]:i for i,s in enumerate(SOURCES)}
    def group_key(x):
        g=x['group']
        if x['src'].startswith('动手学深度学习'):
            return D2L_ORDER.index(g) if g in D2L_ORDER else 99
        return 0
    docs.sort(key=lambda x:(src_order.get(x['src'],99), group_key(x), x['relpath']))
    for i,d in enumerate(docs):
        d['key']=f"{d['src']}::{d['relpath']}"
        d['status']=state.get(d['key'],'待读')

    out=['# 文档驱动阅读清单（脚本生成 · `python3 scripts/gen_source_backlog.py`）\n',
         '> **以本地课程/书籍文档为准**：逐篇逐节读内容 → 反推并校验它该映射到哪些技能 → 填充或纠正技能 md / 补面试题。',
         '> 关键词自动映射（`skill_source_map.json`）不可信，须以文档实际内容为准，改过的映射记入 `source-skill-verified.json`。\n',
         '## 每轮流程（取 1 篇文档）',
         '1. 取下表第一个「待读」文档。md 直接读全文；pdf 用 `python3` + `pypdf` 抽文本。Techs 目录**只读**。',
         '2. 逐章/逐节理解内容，列出它实际讲的知识点（不要依赖预置映射）。',
         '3. 反推每个知识点对应哪些现有技能 ID（读 `sources/content/skills/` 下技能的 description 判断）；',
         '   - 若某技能现有内容**缺失/错误/与文档不符**，用自己的话纠正、补全进该技能 md；',
         '   - 若某技能现有内容已正确且更全，跳过，不要重复堆砌；',
         '   - 映射关系与旧 `skill_source_map.json` 不一致时，以文档为准，记入 `materials/techs/source-skill-verified.json`。',
         '4. 文档里若是题目/例题，按 `sources/content/interview/` 规范补题（tags=[技能ID]、正文标关联技能点）。',
         '5. `python3 scripts/sync.py` → `cd site && ~/.local/bin/hugo --minify` 构建 → 清洁度校验（本地痕迹必须为 0）。',
         '6. 把该文档 key 写入 `docs-reading-state.json` 值为 `已读`，刷新本清单；当天 memory 日志追加一行。',
         '7. **一轮只处理 1 篇文档**；不 commit/push。\n']

    total=len(docs); done=sum(1 for d in docs if d['status']=='已读')
    out.append(f'## 进度：{done}/{total} 篇文档已读\n')
    cur_src=None; cur_grp=None
    for d in docs:
        if d['src']!=cur_src:
            cur_src=d['src']; cur_grp=None
            sdone=sum(1 for x in docs if x['src']==cur_src and x['status']=='已读')
            stot=sum(1 for x in docs if x['src']==cur_src)
            out.append(f'\n## {cur_src}（{sdone}/{stot}）\n')
        if d['group']!=cur_grp:
            cur_grp=d['group']
            out.append(f'\n### {cur_grp}\n')
            out.append('| 文档 | 标题/主题 | 状态 |')
            out.append('|---|---|---|')
        mark='✅ 已读' if d['status']=='已读' else '⬜ 待读'
        out.append(f"| `{d['file']}` | {d['title']} | {mark} |")

    open(OUT_P,'w').write('\n'.join(out)+'\n')
    print(f'文档清单已生成: {total} 篇, 已读 {done}, 待读 {total-done}')

if __name__=='__main__':
    main()
