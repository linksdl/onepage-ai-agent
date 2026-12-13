#!/usr/bin/env python3
"""生成/刷新技能栈补全清单 materials/techs/skill-backlog.md。
状态由技能 md 实际字节数判定（>=3000 视为完成），故可反复运行刷新进度。
"""
import json, os, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
m = json.load(open(os.path.join(ROOT, 'materials/techs/skill_source_map.json')))

# 用户 2026-12-13 点名：先做「动手学深度学习 / DeepLearning-master(花书)」这条深度学习主线
PRIO = {
    '深度学习': 0, '数学基础': 1, '机器学习': 2, '强化学习': 3,
    '计算机视觉': 4, '数据与训练基建': 5, '模型与推理': 6, '模型与学习范式': 7,
    '预训练': 8, '多模态': 9, '感知': 10, '感知与表征': 11, '评测与安全': 12,
    '工具与协议': 13, '工具使用': 14, '算法与数据结构': 15, '动作空间与控制': 16,
    '机器人数学': 17, '世界基座模型': 18, '多智能体编排': 19,
}

def status(k):
    p = os.path.join(ROOT, f'sources/content/skills/{k}.md')
    sz = os.path.getsize(p) if os.path.exists(p) else 0
    return '完成' if sz >= 3000 else '待补'

def src_hint(v):
    tags = set()
    for d in v.get('docs', []):
        rel = d.get('rel', '')
        if '动手学深度学习' in rel or 'd2l' in rel.lower(): tags.add('动手学深度学习')
        if 'DeepLearning-master' in rel or 'DL中文' in rel: tags.add('花书')
        if '500问' in rel or '500-questions' in rel: tags.add('DL500问')
        if '吴恩达' in rel: tags.add('吴恩达')
        if '动手学机器学习' in rel or '西瓜书' in rel: tags.add('西瓜书')
        if '动手学强化学习' in rel or 'Hands-on-RL' in rel: tags.add('动手学RL')
        if 'Interview-for-Algorithm' in rel: tags.add('算法岗面试宝典')
    return '/'.join(sorted(tags)) if tags else '联网补充'

rows = []
for k, v in m.items():
    sd = v.get('subdomain', '?')
    rows.append((PRIO.get(sd, 99), sd, k, v.get('name', ''), src_hint(v), status(k)))
rows.sort(key=lambda r: (r[0], r[1], r[2]))

today = datetime.date.today().isoformat()
out = [
    '# 技能栈补全清单（脚本生成 · 刷新用 `python3 scripts/gen_backlog.py`）\n',
    f'> 更新于 {today}。本地知识库 `/Users/shengdaolin/Techs/AI Basics/` 是信息源，**只读**。',
    '> 定时任务每隔约 2 小时取一个「待补」技能，按下面流程做完并改为「完成」。\n',
    '## 执行流程（每轮只做 1 个技能）',
    '1. 从下表取**第一个 `待补`**技能（从上往下）；若其 md 已 ≥3000 字节则跳过取下一个。',
    '2. 读它的资料源（优先本地 Techs 对应课程讲义 md / PDF，用 pypdf 抽文本；不足再联网查权威公开资料）。',
    '3. **用自己的话消化整理**，写进 `sources/content/skills/<id>.md`：结构 = 概念/原理 + 公式(KaTeX) + 流程图(Mermaid) + 对比表 + 代码 + 面试追问链 + 公开资源链接。front matter 升 `version` / `updated=今天` / `math=true`。',
    '4. 面试题：若资料里是题目，同步到 `sources/content/interview/`，按现有命名与 front matter 规范，`tags=[<id>]`、正文首行标 `关联技能点` → `<id>`。',
    '5. 跑 `python3 scripts/sync.py` 同步；构建验证 `~/.local/bin/hugo --minify`（在 site/ 下）。',
    '6. 清洁度校验：`grep -rl \'/Users/shengdaolin\' site/content/ | wc -l` 必须为 0；不得出现本地文件名/邮箱/原文照搬。',
    '7. 把本表该行 `待补` 改 `完成`，并在 `.workbuddy/memory/当天.md` 追加一行日志。',
    '8. **一轮只推 1 篇**，不做批量 commit/push（等用户外网确认）。\n',
    '## 进度',
]
done = sum(1 for r in rows if r[5] == '完成')
total = len(rows)
out.append(f'- 总计 {total} 个技能｜已完成 {done}｜待补 {total - done}\n')

cur = None
for prio, sd, k, name, hint, st in rows:
    if sd != cur:
        cur = sd
        cnt = sum(1 for r in rows if r[1] == sd)
        dn = sum(1 for r in rows if r[1] == sd and r[5] == '完成')
        out += [f'\n### {sd}（{dn}/{cnt}）\n', '| 技能ID | 名称 | 资料源 | 状态 |', '|---|---|---|---|']
    mark = '✅ 完成' if st == '完成' else '⬜ 待补'
    out.append(f'| `{k}` | {name} | {hint} | {mark} |')

with open(os.path.join(ROOT, 'materials/techs/skill-backlog.md'), 'w') as f:
    f.write('\n'.join(out) + '\n')
print(f'清单已刷新: 总计 {total} 完成 {done} 待补 {total - done}')
