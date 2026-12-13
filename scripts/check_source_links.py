#!/usr/bin/env python3
"""检查 papers.md / resources.md / research.md 表内的一手链接可达性。VPN关闭直连。"""
import re, json, time, sys
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse
import requests

FILES = ['sources/papers.md', 'sources/resources.md', 'sources/research.md']
OUT_JSON = 'materials/source_links_check.json'
OUT_MD = 'materials/源表链接检查报告.md'
UA = ('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/124.0 Safari/537.36')
HEADERS = {'User-Agent': UA, 'Accept': '*/*'}
SLOW = ('arxiv.org', 'huggingface.co')
SESSION = requests.Session(); SESSION.trust_env = False
URL_RE = re.compile(r'https?://[^\s|)\]）]+')


def collect():
    url2src = defaultdict(list)
    for f in FILES:
        for ln, line in enumerate(open(f, encoding='utf-8'), 1):
            for u in URL_RE.findall(line):
                u = u.rstrip('.,;，。')
                # 记录所在行的第一列(简写/id)作为定位
                first = line.strip().strip('|').split('|')[0].strip()[:40]
                url2src[u].append(f'{f.split("/")[-1]}:L{ln} [{first}]')
    return dict(url2src)


def check_one(url, delay):
    r = {'url': url, 'status': None, 'final': None, 'ok': False, 'note': ''}
    time.sleep(delay)
    for method in ('HEAD', 'GET'):
        try:
            kw = dict(timeout=25, allow_redirects=True, headers=HEADERS)
            if method == 'GET': kw['stream'] = True
            resp = SESSION.request(method, url, **kw)
            r['status'] = resp.status_code; r['final'] = resp.url
            if resp.status_code in (403, 405) and method == 'HEAD':
                continue
            r['ok'] = 200 <= resp.status_code < 400
            if not r['ok']: r['note'] = f'HTTP {resp.status_code}'
            if method == 'GET': resp.close()
            return r
        except requests.exceptions.Timeout:
            r['note'] = 'timeout'; return r
        except requests.exceptions.SSLError as e:
            r['note'] = f'SSL: {str(e)[:50]}'; return r
        except requests.exceptions.ConnectionError as e:
            r['note'] = f'conn: {str(e)[:50]}'; return r
        except Exception as e:
            r['note'] = f'{type(e).__name__}: {str(e)[:50]}'; return r
    return r


def check_domain(domain, urls):
    delay = 0.6 if any(s in domain for s in SLOW) else 0.12
    return [check_one(u, delay) for u in urls]


def main():
    url2src = collect()
    by_dom = defaultdict(list)
    for u in url2src: by_dom[urlparse(u).netloc].append(u)
    total = len(url2src)
    print(f'源表待检查 {total} 个URL / {len(by_dom)}域名（直连+限速）', flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(check_domain, d, us): d for d, us in by_dom.items()}
        for fut in as_completed(futs): results.extend(fut.result())
    for r in results: r['sources'] = url2src[r['url']]
    results.sort(key=lambda x: x['url'])
    ok = [r for r in results if r['ok']]; bad = [r for r in results if not r['ok']]
    json.dump(results, open(OUT_JSON,'w',encoding='utf-8'), ensure_ascii=False, indent=2)

    reasons = Counter()
    for r in bad:
        reasons[f'HTTP {r["status"]}' if r['status'] and r['status']>=400 else r['note'].split(':')[0]] += 1
    lines = [f'# 源表（论文/资源/研究）链接可达性检查','',
             f'- 检查时间：{time.strftime("%Y-%m-%d %H:%M")}（VPN关闭直连）',
             f'- 唯一URL：**{total}**，正常 **{len(ok)}**，异常 **{len(bad)}**','',
             '## 异常原因分布','']
    for k,v in reasons.most_common(): lines.append(f'- {k}: {v}')
    lines += ['','## 失效链接明细（应从源表移除或修正）','',
              '| URL | 状态 | 位置 |','|---|---|---|']
    for r in bad:
        stat = f'{r["status"]}' if r['status'] else r['note']
        src = '; '.join(r['sources'][:4])
        lines.append(f'| {r["url"]} | {stat} | {src} |')
    open(OUT_MD,'w',encoding='utf-8').write('\n'.join(lines)+'\n')
    print(f'完成：正常 {len(ok)} / 异常 {len(bad)}')
    for k,v in reasons.most_common(): print(f'  {k}: {v}')
    print(f'报告：{OUT_MD}')


if __name__ == '__main__': main()
