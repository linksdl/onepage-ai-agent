#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
吴恩达 LLM 系列课程（Datawhale llm-cookbook 中文版）课时正文 1:1 迁入技能文档。

每个 notebook 是一课：markdown 单元格原样保留（含公式/表格/列表），代码单元格转为 python 代码块，
单元格内嵌图片（attachments）导出到 site/static/img/llm-cookbook/att/，figures/ 与各课 images/ 目录
复制到 site/static/img/llm-cookbook/ 下并改写引用路径。不保留运行输出（依赖运行时 API 结果，不属于课程原文）。
仅做结构适配：去掉指向课程仓库/视频的外链导航条、标题层级整体下移两级、图片路径改写。
幂等：按 <!-- course-full-migration:llm-cookbook:<课程键>-<课时键> --> 标记整节替换。
"""
import os, re, sys, json, glob, base64, shutil, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from migrate_d2l_fulltext import apply  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "/Users/shengdaolin/Techs/Learning/LLMs/llm-cookbook"
CONTENT = os.path.join(SRC, "content")
STATIC = os.path.join(ROOT, "site/static/img/llm-cookbook")

# (课程目录名前缀, 课时文件名前缀, 技能 id)；课时键 = 课程键-序号
PLAN = [
    # 必修一 面向开发者的提示工程
    ("必修一", "2. 提示原则", "prompt-eng"), ("必修一", "3. 迭代优化", "prompt-eng"),
    ("必修一", "4. 文本概括", "summ"), ("必修一", "5. 推断", "ie"),
    ("必修一", "6. 文本转换", "prompt-eng"), ("必修一", "7. 文本扩展", "prompt-eng"),
    ("必修一", "8. 聊天机器人", "dialog-mgmt"), ("必修一", "附1", "prompt-eng"),
    # 必修二 使用 ChatGPT API 构建系统
    ("必修二", "2.", "llm"), ("必修二", "3.", "guardrails"), ("必修二", "4.", "guardrails"),
    ("必修二", "5.", "cot"), ("必修二", "6.", "prompt-eng"), ("必修二", "7.", "guardrails"),
    ("必修二", "8.", "llm-eval"), ("必修二", "9.", "llm-eval"), ("必修二", "10.", "llm-eval"),
    # 必修三 使用 LangChain 开发 LLM 应用
    ("必修三", "2.", "langchain"), ("必修三", "3.", "memory"), ("必修三", "4.", "langchain"),
    ("必修三", "5.", "rag"), ("必修三", "6.", "llm-eval"), ("必修三", "7.", "react"),
    # 必修四 使用 LangChain 访问私有数据
    ("必修四", "2.", "rag"), ("必修四", "3.", "rag"), ("必修四", "4.", "vecdb"),
    ("必修四", "5.", "rag"), ("必修四", "6.", "rag"), ("必修四", "7.", "rag"),
    # 选修 高级提示工程
    ("选修-Advanced Prompting", "2.", "cot"), ("选修-Advanced Prompting", "3.", "prompt-eng"),
    ("选修-Advanced Prompting", "4.", "react"), ("选修-Advanced Prompting", "5.", "prompt-eng"),
    ("选修-Advanced Prompting", "6.", "cot"), ("选修-Advanced Prompting", "7.", "code-as-action"),
    ("选修-Advanced Prompting", "8.", "tot"),
    # 选修 基于 Chroma 的高级检索
    ("选修-Advanced Retrieval", "2.", "vecdb"), ("选修-Advanced Retrieval", "3.", "rag"),
    ("选修-Advanced Retrieval", "4.", "rag"), ("选修-Advanced Retrieval", "5.", "rerank"),
    ("选修-Advanced Retrieval", "6.", "embedding"),
    # 选修 使用 Gradio 构建生成式 AI 应用
    ("选修-Building Generative", "2.", "agent-lowcode"), ("选修-Building Generative", "3.", "agent-lowcode"),
    ("选修-Building Generative", "4.", "agent-lowcode"), ("选修-Building Generative", "5.", "agent-lowcode"),
    ("选修-Building Generative", "6.", "agent-lowcode"),
    # 选修 构建和评估高级 RAG 应用
    ("选修-Building and Evaluating", "2.", "rag"), ("选修-Building and Evaluating", "3.", "rag"),
    ("选修-Building and Evaluating", "4.", "rag"), ("选修-Building and Evaluating", "5.", "rag"),
    # 选修 评估和调试生成式 AI
    ("选修-Evaluating and Debugging", "2.", "observability"), ("选修-Evaluating and Debugging", "3.", "observability"),
    ("选修-Evaluating and Debugging", "4.", "observability"), ("选修-Evaluating and Debugging", "5.", "observability"),
    ("选修-Evaluating and Debugging", "6.", "observability"),
    # 选修 微调大语言模型
    ("选修-Finetuning", "2.", "sft"), ("选修-Finetuning", "3.", "sft"), ("选修-Finetuning", "4.", "sft"),
    ("选修-Finetuning", "5.", "sft"), ("选修-Finetuning", "6.", "sft"), ("选修-Finetuning", "7.", "sft"),
    # 选修 LangChain 的函数、工具和代理
    ("选修-Functions", "2.", "func-call"), ("选修-Functions", "3.", "langchain"), ("选修-Functions", "4.", "func-call"),
    ("选修-Functions", "5.", "ie"), ("选修-Functions", "6.", "tool-routing"), ("选修-Functions", "7.", "agent-framework"),
    ("选修-Functions", "设置OpenAI", "func-call"),
    # 选修 大语言模型与语义搜索
    ("选修-Large Language Models", "2.", "rag"), ("选修-Large Language Models", "3.", "embedding"),
    ("选修-Large Language Models", "4.", "vecdb"), ("选修-Large Language Models", "5.", "rerank"),
    ("选修-Large Language Models", "6.", "rag"),
]
COURSE_TITLE = {
    "必修一": "面向开发者的提示工程", "必修二": "使用 ChatGPT API 构建系统", "必修三": "使用 LangChain 开发 LLM 应用",
    "必修四": "使用 LangChain 访问私有数据", "选修-Advanced Prompting": "高级提示工程",
    "选修-Advanced Retrieval": "基于 Chroma 的高级检索", "选修-Building Generative": "使用 Gradio 构建生成式 AI 应用",
    "选修-Building and Evaluating": "构建和评估高级 RAG 应用", "选修-Evaluating and Debugging": "评估和调试生成式 AI",
    "选修-Finetuning": "微调大语言模型", "选修-Functions": "LangChain 的函数、工具和代理",
    "选修-Large Language Models": "大语言模型与语义搜索",
}
NAV_A = re.compile(r'(?m)^\s*<a [^>]*href="https?://[^"]*"[^>]*>.*?</a>\s*$')   # 指向课程仓库/视频的导航条
IMG = re.compile(r'(!\[[^\]]*\]\()([^)\s]+)(\))')


def prepare_static():
    """figures/ 与各课 images/ 复制到站内静态目录；附件按 (课时顺序,单元格顺序) 确定性编号导出。"""
    os.makedirs(os.path.join(STATIC, 'att'), exist_ok=True)
    for name in os.listdir(os.path.join(SRC, 'figures')):
        s = os.path.join(SRC, 'figures', name)
        d = os.path.join(STATIC, 'figures', name)
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        elif not os.path.exists(d):
            shutil.copy2(s, d)
    for d in glob.glob(os.path.join(CONTENT, '*', 'images')):
        c = os.path.basename(os.path.dirname(d))
        shutil.copytree(d, os.path.join(STATIC, 'images', c), dirs_exist_ok=True)
    idx, n = {}, 0
    for p in sorted(glob.glob(os.path.join(CONTENT, '*', '*.ipynb'))):
        with open(p, encoding='utf-8') as f:
            nb = json.load(f)
        for ci, c in enumerate(nb['cells']):
            for k, v in c.get('attachments', {}).items():
                mime = list(v)[0]
                ext = '.png' if 'png' in mime else '.jpg'
                name = f"{n:03d}{ext}"
                out = os.path.join(STATIC, 'att', name)
                if not os.path.exists(out):
                    with open(out, 'wb') as g:
                        g.write(base64.b64decode(v[mime]))
                    r = subprocess.run(['sips', '-g', 'pixelWidth', out], capture_output=True, text=True).stdout
                    if 'pixelWidth' in r and int(r.split()[-1]) > 1400:
                        subprocess.run(['sips', '-Z', '1400', out], capture_output=True)
                idx[(p, ci, k)] = name
                n += 1
    return idx


def convert(path, course_dir, idx):
    with open(path, encoding='utf-8') as f:
        nb = json.load(f)
    out, title = [], None
    for ci, c in enumerate(nb['cells']):
        src = ''.join(c['source']).replace('\r\n', '\n').replace('\r', '\n').strip('\n')
        if not src.strip():
            continue
        if c['cell_type'] == 'code':
            if src.strip() in ('import os', ''):
                continue
            fence = '```'
            while any(re.match(r'^\s*' + re.escape(fence), ln) for ln in src.split('\n')):   # 单元格内含围栏 → 加长围栏
                fence += '`'
            out += [fence + 'python', src, fence, '']
            continue
        # 内嵌附件 → 站内路径
        def _att(m):
            k = m.group(2).replace('attachment:', '')
            name = idx.get((path, ci, k))
            return m.group(1) + (f"/img/llm-cookbook/att/{name}" if name else m.group(2)) + m.group(3)
        src = IMG.sub(_att, src)
        src = re.sub(r'(<img[^>]*src=")attachment:([^"]+)(")', _att, src)
        def _img(m):
            u = m.group(2)
            u = u.replace('%20', ' ')
            if u.startswith('../../figures/'):
                u = '/img/llm-cookbook/figures/' + u[len('../../figures/'):]
            elif u.startswith('./images/') or u.startswith('images/'):
                u = f"/img/llm-cookbook/images/{course_dir}/" + u.split('images/', 1)[1]
            return m.group(1) + u.replace(' ', '%20') + m.group(3)
        src = IMG.sub(_img, src)
        src = re.sub(r'(<img[^>]*src=")(\./)?images/', lambda m: m.group(1) + f"/img/llm-cookbook/images/{course_dir}/", src)
        src = NAV_A.sub('', src)
        lines = []
        for ln in src.split('\n'):
            mm = re.match(r'^(#{1,5})\s', ln)
            if mm:                                        # 标题整体下移两级（本节标题已占 ##）
                ln = '#' * (len(mm.group(1)) + 2) + ln[len(mm.group(1)):]
            if title is None and mm:
                title = re.sub(r'^#+\s*', '', ln).strip()
            lines.append(ln)
        out += ['\n'.join(lines), '']
    t = re.sub(r'\n{3,}', '\n\n', '\n'.join(out)).strip()
    return title, t


def main():
    idx = prepare_static()
    used = set()
    for cprefix, lprefix, sid in PLAN:
        cands = [d for d in glob.glob(os.path.join(CONTENT, cprefix + '*')) if os.path.isdir(d)]
        assert len(cands) == 1, (cprefix, cands)
        cd = cands[0]
        lessons = sorted(p for p in glob.glob(os.path.join(cd, '*.ipynb')) if os.path.basename(p).startswith(lprefix))
        assert len(lessons) == 1, (cprefix, lprefix, lessons)
        p = lessons[0]
        used.add(p)
        title, t = convert(p, os.path.basename(cd), idx)
        mn = re.match(r'([\d附]+)', os.path.basename(p))
        num = mn.group(1) if mn else os.path.basename(p)[:-6]
        key = f"{cprefix}-{num}"
        for bad in ('/Users/', 'shengdaolin', 'attachment:'):
            if bad in t:
                print(f"[fail] {key}: 残留 {bad}"); t = None; break
        if t is None:
            continue
        sec = f"<!-- course-full-migration:llm-cookbook:{key} -->\n## 吴恩达 LLM 课程 · {COURSE_TITLE[cprefix]} · {title or os.path.basename(p)[:-6]}\n\n{t}\n"
        done, msg = apply(sid, sec, key, course="llm-cookbook")
        print(f"[{'ok' if done else 'fail'}] {key:<32} → {sid:<16} {msg}")
    missing = sorted(set(glob.glob(os.path.join(CONTENT, '*', '*.ipynb'))) - used)
    print(f"\n未规划 notebook：{len(missing)}" + (''.join('\n  ' + m for m in missing) if missing else ''))


if __name__ == '__main__':
    main()
