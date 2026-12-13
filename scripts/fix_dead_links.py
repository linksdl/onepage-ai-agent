#!/usr/bin/env python3
"""按链接检查结果清理正文/源表中的失效链接。

原则（用户 2026-12-13）：能访问的保留，访问不到的（真404/410）不加。
- 明确能找到官方新地址的 -> 替换 URL（资源本身有效）。
- 其余真 404/410 -> 删除该资源行。
- 403/timeout/conn（访问受限/国内直连问题）-> 不动。
- papers.md VGGT 项目主页 404 -> 改为 —。
"""
import json, re, glob, os, sys

CHECK = 'materials/resource_links_check.json'
SRC_CHECK = 'materials/source_links_check.json'
SKILLS = 'sources/content/skills'

# 确认有效的新地址（已实测 200）替换旧失效地址
REPLACE = {
    'https://visualgo.net/en/linkedlist': 'https://visualgo.net/en/list',
    'https://docs.llamaindex.ai/en/stable/module_guides/delegating/': 'https://docs.llamaindex.ai/en/stable/',
    'https://docs.vllm.ai/en/latest/serving/optimization.html': 'https://docs.vllm.ai/en/latest/',
    'https://moveit.picknik.ai/main/doc/index.html': 'https://moveit.ai/',
    'https://google.github.io/A2A/': 'https://a2a-protocol.org/',
}

PREVIEW = '--preview' in sys.argv


def dead_urls():
    r = json.load(open(CHECK, encoding='utf-8'))
    return {x['url'] for x in r if x['status'] in (404, 410)}


def clean_skills(dead):
    n_del = n_rep = 0
    for f in glob.glob(f'{SKILLS}/*.md'):
        t = open(f, encoding='utf-8').read()
        lines = t.splitlines(keepends=True)
        out = []
        changed = False
        for line in lines:
            hit = None
            for u in dead:
                if u in line:
                    hit = u
                    break
            if not hit:
                out.append(line)
                continue
            # 能替换的先替换
            if hit in REPLACE:
                out.append(line.replace(hit, REPLACE[hit]))
                n_rep += 1
            else:
                # 删除含死链的资源行（"- [..](..)" 或 "- 描述：<url>"），其它形式保守保留
                if re.match(r'^\s*-\s*', line):
                    n_del += 1
                else:
                    out.append(line)
                    continue
            changed = True
        if changed and not PREVIEW:
            open(f, 'w', encoding='utf-8').write(''.join(out))
    return n_del, n_rep


def clean_papers():
    """VGGT 项目主页 404 -> —"""
    p = 'sources/papers.md'
    t = open(p, encoding='utf-8').read()
    old = 'https://vggt.github.io/'
    if old not in t:
        return 0
    # 只替换该 URL，不整行删（论文链接/github 保留）
    n = t.count(old)
    if not PREVIEW:
        t = t.replace(old, '—')
        open(p, 'w', encoding='utf-8').write(t)
    return n


def main():
    dead = dead_urls()
    # 已被 REPLACE 覆盖的不算删除
    print(f'真死链 {len(dead)} 个；其中 {len(REPLACE)} 个替换为新地址')
    nd, nr = clean_skills(dead)
    np = clean_papers()
    print(f'{"[预览] " if PREVIEW else ""}正文：删除死链行 {nd} 处，替换新地址 {nr} 处')
    print(f'{"[预览] " if PREVIEW else ""}论文表：失效项目主页置— {np} 处')


if __name__ == '__main__':
    main()
