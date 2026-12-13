#!/usr/bin/env python3
"""检查每个技能正文「推荐学习资源」小节里的 URL 是否可正常访问。

- 从 sources/content/skills/*.md 资源小节提取 URL，记录出现的技能。
- 按域名分组：同域名内串行 + 间隔（避免 arxiv 等限流），不同域名间并发。
- HEAD 不支持(405/403)降级 GET(stream)。输出 JSON 明细 + Markdown 报告。
"""
import re, glob, json, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse
import requests

SKILLS_DIR = 'sources/content/skills'
OUT_JSON = 'materials/resource_links_check.json'
OUT_MD = 'materials/资源链接检查报告.md'

URL_RE = re.compile(r'\]\((https?://[^)\s]+)\)')
RES_HEAD = re.compile(
    r'^#{2,4}\s*(推荐学习资源|参考资料|推荐资源|公开资源|参考与资源|延伸阅读|参考文献|拓展资源|参考链接|相关资源)', re.M)
UA = ('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/124.0 Safari/537.36')
HEADERS = {'User-Agent': UA, 'Accept': '*/*'}
SLOW_DOMAINS = ('arxiv.org', 'huggingface.co')
# VPN 已关：忽略残留的代理环境变量，按真实直连网络判断可达性
SESSION = requests.Session()
SESSION.trust_env = False


def collect():
    url2skills = defaultdict(list)
    for f in sorted(glob.glob(f'{SKILLS_DIR}/*.md')):
        sid = f.rsplit('/', 1)[-1][:-3]
        t = open(f, encoding='utf-8').read()
        m = RES_HEAD.search(t)
        if not m:
            continue
        seen = set()
        for u in URL_RE.findall(t[m.start():]):
            u = u.rstrip('.,;，。）')
            if u not in seen:
                seen.add(u)
                url2skills[u].append(sid)
    return dict(url2skills)


def check_one(url, delay):
    result = {'url': url, 'status': None, 'final': None, 'ok': False, 'note': ''}
    time.sleep(delay)
    for method in ('HEAD', 'GET'):
        try:
            kw = dict(timeout=25, allow_redirects=True, headers=HEADERS)
            if method == 'GET':
                kw['stream'] = True
            r = SESSION.request(method, url, **kw)
            result['status'] = r.status_code
            result['final'] = r.url
            if r.status_code in (403, 405) and method == 'HEAD':
                continue  # HEAD 被拒/不支持，降级 GET 再判
            if 200 <= r.status_code < 400:
                result['ok'] = True
                result['note'] = 'HEAD被拒但GET可达' if method == 'GET' and r.status_code in (403, 405) else ''
            else:
                result['note'] = f'HTTP {r.status_code}'
            if method == 'GET':
                r.close()
            return result
        except requests.exceptions.Timeout:
            result['note'] = 'timeout'; return result
        except requests.exceptions.SSLError as e:
            result['note'] = f'SSL: {str(e)[:50]}'; return result
        except requests.exceptions.ConnectionError as e:
            result['note'] = f'conn: {str(e)[:50]}'; return result
        except Exception as e:
            result['note'] = f'{type(e).__name__}: {str(e)[:50]}'; return result
    return result


def check_domain(domain, urls):
    """同域名串行，间隔递增避免限流"""
    delay = 0.6 if any(s in domain for s in SLOW_DOMAINS) else 0.12
    out = []
    for u in urls:
        out.append(check_one(u, delay))
    return out


def main():
    url2skills = collect()
    by_domain = defaultdict(list)
    for u in url2skills:
        by_domain[urlparse(u).netloc].append(u)
    total = len(url2skills)
    print(f'待检查 {total} 个 URL / {len(by_domain)} 个域名（VPN已关，按域名限速重跑）', flush=True)

    results = []
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(check_domain, d, us): d for d, us in by_domain.items()}
        for fut in as_completed(futs):
            results.extend(fut.result())
            done += 1
            if done % 20 == 0:
                print(f'  域名进度 {done}/{len(by_domain)}', flush=True)

    for r in results:
        r['skills'] = url2skills[r['url']]
    results.sort(key=lambda x: x['url'])
    ok = [r for r in results if r['ok']]
    bad = [r for r in results if not r['ok']]
    json.dump(results, open(OUT_JSON, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    from collections import Counter
    reasons = Counter()
    for r in bad:
        if r['status'] and r['status'] >= 400:
            reasons[f'HTTP {r["status"]}'] += 1
        else:
            reasons[r['note'].split(':')[0]] += 1

    lines = ['# 技能正文「推荐学习资源」链接可达性检查', '']
    lines.append(f'- 检查时间：{time.strftime("%Y-%m-%d %H:%M")}（VPN 关闭状态全量重跑）')
    lines.append(f'- 唯一 URL：**{total}** 个，来自资源小节')
    lines.append(f'- 可正常访问：**{len(ok)}** 个（{len(ok)/total*100:.1f}%）')
    lines.append(f'- 异常：**{len(bad)}** 个（{len(bad)/total*100:.1f}%）')
    lines.append('')
    lines.append('> 说明：同域名串行+限速以避免限流误报；HTTP 403 若 GET 可达则判为正常。')
    lines.append('')
    lines.append('## 异常原因分布')
    lines.append('')
    for k, v in reasons.most_common():
        lines.append(f'- {k}: {v}')
    lines.append('')
    lines.append('## 异常链接明细（需修复）')
    lines.append('')
    lines.append('| URL | 状态 | 关联技能 |')
    lines.append('|---|---|---|')
    for r in bad:
        stat = f'{r["status"]}' if r['status'] else r['note']
        sks = ', '.join(f'`{s}`' for s in r['skills'][:6])
        if len(r['skills']) > 6:
            sks += f' …(+{len(r["skills"])-6})'
        lines.append(f'| {r["url"]} | {stat} | {sks} |')
    open(OUT_MD, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

    print(f'\n完成：正常 {len(ok)} / 异常 {len(bad)}')
    for k, v in reasons.most_common():
        print(f'  {k}: {v}')
    print(f'报告：{OUT_MD}')


if __name__ == '__main__':
    main()
