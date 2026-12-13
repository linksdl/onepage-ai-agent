#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《动手学深度学习》（d2l）章节正文 1:1 完整迁移到技能文档。

保留章节全部内容：公式块、表格、代码块（含多框架 tab 代码）、推导、练习、讨论链接。
仅做结构适配（去锚点标签 / 图片改为公开站地址 / 代码围栏规范化 / 标题降级），不改正文一个字。
幂等：按 <!-- course-full-migration:d2l:<章节键> --> 标记整节替换。
用法：
  python3 scripts/migrate_d2l_fulltext.py --preview <章节键>
  python3 scripts/migrate_d2l_fulltext.py --only <章节键>
  python3 scripts/migrate_d2l_fulltext.py            # 只迁移 PLAN 中尚未迁移的章节
"""
import os, re, argparse, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D2L = "/Users/shengdaolin/Techs/AI Basics/Dive_Into_Deep_Learning-Pytorch/Version2/d2l-zh-master/d2l-zh-master"
SKILLS = os.path.join(ROOT, "sources/content/skills")
IMG_URL = "https://zh.d2l.ai/img/"
RES_HEADS = re.compile(r'(?m)^##\s+(推荐学习资源|推荐资源|参考资料|推荐阅读|公开资源|参考文献)\b')

# (章节键, 相对路径, 技能 id)
PLAN = [
    ("ndarray", "chapter_preliminaries/ndarray.md", "numpy"),
    ("pandas", "chapter_preliminaries/pandas.md", "pandas"),
    ("calculus", "chapter_preliminaries/calculus.md", "math-calc"),
    ("autograd", "chapter_preliminaries/autograd.md", "pt-autograd"),
    ("probability", "chapter_preliminaries/probability.md", "math-prob"),
    ("model-construction", "chapter_deep-learning-computation/model-construction.md", "pytorch"),
    ("read-write", "chapter_deep-learning-computation/read-write.md", "pytorch"),
    ("image-classification-dataset", "chapter_linear-networks/image-classification-dataset.md", "pt-data"),
    ("batch-norm", "chapter_convolutional-modern/batch-norm.md", "norm"),
    ("resnet", "chapter_convolutional-modern/resnet.md", "residual"),
    # 情感分析（已迁，纳入幂等管理）
    ("sentiment-dataset", "chapter_natural-language-processing-applications/sentiment-analysis-and-dataset.md", "sentiment"),
    ("sentiment-rnn", "chapter_natural-language-processing-applications/sentiment-analysis-rnn.md", "sentiment"),
    ("sentiment-cnn", "chapter_natural-language-processing-applications/sentiment-analysis-cnn.md", "sentiment"),
    # 第2章 预备知识
    ("linear-algebra", "chapter_preliminaries/linear-algebra.md", "math-linear"),
    ("lookup-api", "chapter_preliminaries/lookup-api.md", "python"),
    # 第3章 线性神经网络
    ("linear-regression", "chapter_linear-networks/linear-regression.md", "ml-linear"),
    ("linear-regression-scratch", "chapter_linear-networks/linear-regression-scratch.md", "ml-linear"),
    ("linear-regression-concise", "chapter_linear-networks/linear-regression-concise.md", "ml-linear"),
    ("softmax-regression", "chapter_linear-networks/softmax-regression.md", "ml-linear"),
    ("softmax-regression-scratch", "chapter_linear-networks/softmax-regression-scratch.md", "ml-linear"),
    ("softmax-regression-concise", "chapter_linear-networks/softmax-regression-concise.md", "ml-linear"),
    # 第4章 多层感知机
    ("mlp", "chapter_multilayer-perceptrons/mlp.md", "nn-basic"),
    ("mlp-scratch", "chapter_multilayer-perceptrons/mlp-scratch.md", "nn-basic"),
    ("mlp-concise", "chapter_multilayer-perceptrons/mlp-concise.md", "nn-basic"),
    ("underfit-overfit", "chapter_multilayer-perceptrons/underfit-overfit.md", "dl-train"),
    ("weight-decay", "chapter_multilayer-perceptrons/weight-decay.md", "dl-train"),
    ("dropout", "chapter_multilayer-perceptrons/dropout.md", "dl-train"),
    ("backprop", "chapter_multilayer-perceptrons/backprop.md", "dl-matrixcalc"),
    ("numerical-stability-and-init", "chapter_multilayer-perceptrons/numerical-stability-and-init.md", "init"),
    ("kaggle-house-price", "chapter_multilayer-perceptrons/kaggle-house-price.md", "feat-eng"),
    ("environment", "chapter_multilayer-perceptrons/environment.md", "distribution-shift"),
    # 第5章 深度学习计算
    ("use-gpu", "chapter_deep-learning-computation/use-gpu.md", "pytorch"),
    ("parameters", "chapter_deep-learning-computation/parameters.md", "pytorch"),
    ("deferred-init", "chapter_deep-learning-computation/deferred-init.md", "pytorch"),
    ("custom-layer", "chapter_deep-learning-computation/custom-layer.md", "pytorch"),
    # 第6章 卷积神经网络
    ("why-conv", "chapter_convolutional-neural-networks/why-conv.md", "dl-cnn"),
    ("conv-layer", "chapter_convolutional-neural-networks/conv-layer.md", "dl-cnn"),
    ("padding-and-strides", "chapter_convolutional-neural-networks/padding-and-strides.md", "dl-cnn"),
    ("channels", "chapter_convolutional-neural-networks/channels.md", "dl-cnn"),
    ("pooling", "chapter_convolutional-neural-networks/pooling.md", "dl-cnn"),
    ("lenet", "chapter_convolutional-neural-networks/lenet.md", "dl-cnn"),
    # 第7章 现代卷积网络
    ("alexnet", "chapter_convolutional-modern/alexnet.md", "image-cls"),
    ("vgg", "chapter_convolutional-modern/vgg.md", "image-cls"),
    ("nin", "chapter_convolutional-modern/nin.md", "image-cls"),
    ("googlenet", "chapter_convolutional-modern/googlenet.md", "image-cls"),
    ("densenet", "chapter_convolutional-modern/densenet.md", "image-cls"),
    # 第8章 循环神经网络
    ("sequence", "chapter_recurrent-neural-networks/sequence.md", "tokenization"),
    ("text-preprocessing", "chapter_recurrent-neural-networks/text-preprocessing.md", "tokenization"),
    ("language-models-and-dataset", "chapter_recurrent-neural-networks/language-models-and-dataset.md", "lm-objective"),
    ("rnn", "chapter_recurrent-neural-networks/rnn.md", "dl-rnn"),
    ("rnn-scratch", "chapter_recurrent-neural-networks/rnn-scratch.md", "dl-rnn"),
    ("rnn-concise", "chapter_recurrent-neural-networks/rnn-concise.md", "dl-rnn"),
    ("bptt", "chapter_recurrent-neural-networks/bptt.md", "dl-rnn"),
    # 第9章 现代循环神经网络
    ("gru", "chapter_recurrent-modern/gru.md", "dl-rnn"),
    ("lstm", "chapter_recurrent-modern/lstm.md", "dl-rnn"),
    ("deep-rnn", "chapter_recurrent-modern/deep-rnn.md", "dl-rnn"),
    ("bi-rnn", "chapter_recurrent-modern/bi-rnn.md", "dl-rnn"),
    ("machine-translation-and-dataset", "chapter_recurrent-modern/machine-translation-and-dataset.md", "mt"),
    ("encoder-decoder", "chapter_recurrent-modern/encoder-decoder.md", "mt"),
    ("seq2seq", "chapter_recurrent-modern/seq2seq.md", "mt"),
    ("beam-search", "chapter_recurrent-modern/beam-search.md", "mt"),
    # 第10章 注意力机制
    ("attention-cues", "chapter_attention-mechanisms/attention-cues.md", "tf-attention"),
    ("nadaraya-waston", "chapter_attention-mechanisms/nadaraya-waston.md", "tf-attention"),
    ("attention-scoring-functions", "chapter_attention-mechanisms/attention-scoring-functions.md", "tf-attention"),
    ("bahdanau-attention", "chapter_attention-mechanisms/bahdanau-attention.md", "tf-attention"),
    ("multihead-attention", "chapter_attention-mechanisms/multihead-attention.md", "transformer"),
    ("self-attention-and-positional-encoding", "chapter_attention-mechanisms/self-attention-and-positional-encoding.md", "tf-pos"),
    ("transformer", "chapter_attention-mechanisms/transformer.md", "transformer"),
    # 第11章 优化算法
    ("optimization-intro", "chapter_optimization/optimization-intro.md", "math-opt"),
    ("convexity", "chapter_optimization/convexity.md", "math-opt"),
    ("gd", "chapter_optimization/gd.md", "math-opt"),
    ("sgd", "chapter_optimization/sgd.md", "dl-opt"),
    ("minibatch-sgd", "chapter_optimization/minibatch-sgd.md", "dl-opt"),
    ("momentum", "chapter_optimization/momentum.md", "dl-opt"),
    ("adagrad", "chapter_optimization/adagrad.md", "dl-opt"),
    ("rmsprop", "chapter_optimization/rmsprop.md", "dl-opt"),
    ("adadelta", "chapter_optimization/adadelta.md", "dl-opt"),
    ("adam", "chapter_optimization/adam.md", "dl-opt"),
    ("lr-scheduler", "chapter_optimization/lr-scheduler.md", "tuning"),
    # 第12章 计算性能
    ("hardware", "chapter_computational-performance/hardware.md", "cuda"),
    ("hybridize", "chapter_computational-performance/hybridize.md", "pytorch"),
    ("async-computation", "chapter_computational-performance/async-computation.md", "pytorch"),
    ("auto-parallelism", "chapter_computational-performance/auto-parallelism.md", "pytorch"),
    ("multiple-gpus", "chapter_computational-performance/multiple-gpus.md", "dist-train"),
    ("multiple-gpus-concise", "chapter_computational-performance/multiple-gpus-concise.md", "dist-train"),
    ("parameterserver", "chapter_computational-performance/parameterserver.md", "dist-train"),
    # 第13章 计算机视觉
    ("image-augmentation", "chapter_computer-vision/image-augmentation.md", "data-aug"),
    ("fine-tuning", "chapter_computer-vision/fine-tuning.md", "transfer-learning"),
    ("bounding-box", "chapter_computer-vision/bounding-box.md", "cv-det"),
    ("anchor", "chapter_computer-vision/anchor.md", "cv-det"),
    ("multiscale-object-detection", "chapter_computer-vision/multiscale-object-detection.md", "cv-det"),
    ("object-detection-dataset", "chapter_computer-vision/object-detection-dataset.md", "cv-det"),
    ("ssd", "chapter_computer-vision/ssd.md", "cv-det"),
    ("rcnn", "chapter_computer-vision/rcnn.md", "cv-det"),
    ("semantic-segmentation-and-dataset", "chapter_computer-vision/semantic-segmentation-and-dataset.md", "cv-seg"),
    ("transposed-conv", "chapter_computer-vision/transposed-conv.md", "dl-cnn"),
    ("fcn", "chapter_computer-vision/fcn.md", "cv-seg"),
    ("neural-style", "chapter_computer-vision/neural-style.md", "img-edit"),
    ("kaggle-cifar10", "chapter_computer-vision/kaggle-cifar10.md", "image-cls"),
    ("kaggle-dog", "chapter_computer-vision/kaggle-dog.md", "image-cls"),
    # 第14章 自然语言处理：预训练
    ("word2vec", "chapter_natural-language-processing-pretraining/word2vec.md", "embedding"),
    ("approx-training", "chapter_natural-language-processing-pretraining/approx-training.md", "embedding"),
    ("word-embedding-dataset", "chapter_natural-language-processing-pretraining/word-embedding-dataset.md", "embedding"),
    ("word2vec-pretraining", "chapter_natural-language-processing-pretraining/word2vec-pretraining.md", "embedding"),
    ("subword-embedding", "chapter_natural-language-processing-pretraining/subword-embedding.md", "embedding"),
    ("glove", "chapter_natural-language-processing-pretraining/glove.md", "embedding"),
    ("similarity-analogy", "chapter_natural-language-processing-pretraining/similarity-analogy.md", "embedding"),
    ("bert", "chapter_natural-language-processing-pretraining/bert.md", "transformer"),
    ("bert-dataset", "chapter_natural-language-processing-pretraining/bert-dataset.md", "mask-recon"),
    ("bert-pretraining", "chapter_natural-language-processing-pretraining/bert-pretraining.md", "mask-recon"),
    # 第15章 自然语言处理：应用
    ("finetuning-bert", "chapter_natural-language-processing-applications/finetuning-bert.md", "nlp-cls"),
    ("natural-language-inference-and-dataset", "chapter_natural-language-processing-applications/natural-language-inference-and-dataset.md", "nlp-cls"),
    ("natural-language-inference-attention", "chapter_natural-language-processing-applications/natural-language-inference-attention.md", "nlp-cls"),
    ("natural-language-inference-bert", "chapter_natural-language-processing-applications/natural-language-inference-bert.md", "nlp-cls"),
    # 附录：选 GPU / Jupyter（AWS、SageMaker、贡献指南不属于课程知识，不迁）
    ("selecting-servers-gpus", "chapter_appendix-tools-for-deep-learning/selecting-servers-gpus.md", "cuda"),
    ("jupyter", "chapter_appendix-tools-for-deep-learning/jupyter.md", "python"),
    # 第16章 推荐系统（正式教材章节，仓库中位于 contrib/）
    ("rec-movielens", "contrib/chapter_recommender-systems/movielens.md", "rec-system"),
    ("rec-mf", "contrib/chapter_recommender-systems/mf.md", "rec-system"),
    ("rec-autorec", "contrib/chapter_recommender-systems/autorec.md", "rec-system"),
    ("rec-fm", "contrib/chapter_recommender-systems/fm.md", "rec-system"),
    ("rec-ctr", "contrib/chapter_recommender-systems/ctr.md", "rec-system"),
]


def mark_of(key):
    return f"<!-- course-full-migration:d2l:{key} -->"


# 公开站（zh.d2l.ai）已下线的图：改用站内静态副本（随正文一起部署到 site/static/img/d2l/）
IMG_FALLBACK = {
    "blocks.svg", "cat-dog-pixels.png", "residual-block.svg", "resnet-block.svg", "resnet18.svg",
}
CITE_RE = re.compile(r':cite:`([A-Za-z0-9.,\-]+?)(?:\*\d*)?`')


def _cite(mm):
    """文献引用键 He.Zhang.Ren.ea.2016 → He 等（2016）；多键以逗号分隔。"""
    outs = []
    for key in mm.group(1).split(','):
        parts = key.strip().split('.')
        year = parts[-1] if re.match(r'\d{4}', parts[-1]) else ''
        who = parts[0] + (' 等' if len(parts) > 2 else '')
        outs.append(f"{who}（{year}）" if year else who)
    return '、'.join(outs)


def adapt(raw):
    """结构适配：锚点标签 / 图片地址 / tab 指令 / 交叉引用 / 代码围栏 / 标题降级。正文一字不改。"""
    out, in_code = [], False
    for ln in raw.splitlines():
        s = ln.strip()
        if in_code:
            out.append(ln)
            if s.startswith('```') or s.startswith('~~~'):
                in_code = False
            continue
        if re.match(r'^:{1,2}(label|eqlabel):', s):
            continue                                      # 内部锚点，无正文含义
        m = re.match(r'^(`{3,}|~{3,})\s*\{(.*)\}\s*$', s)   # ```{.python .input} → ```python
        if m:
            langs = [c[1:] for c in m.group(2).split() if c.startswith('.') and c[1:] not in ('input', 'numberLines')]
            out.append(m.group(1)[0] * 3 + (langs[0] if langs else 'python')); in_code = True; continue
        if s.startswith('```') or s.startswith('~~~'):
            in_code = True
            out.append(ln); continue
        # 图片：公开站地址；公开站已下线的图用站内静态副本；去掉宽度指令
        def _img(mm):
            name = mm.group(2)
            local = os.path.join(ROOT, 'site/static/img/d2l', name)
            url = f"/img/d2l/{name}" if (name in IMG_FALLBACK or os.path.exists(local)) else IMG_URL + name
            return mm.group(1) + url
        ln = re.sub(r'(\]\()\.\./img/([^)\s]+)', _img, ln)
        ln = re.sub(r'\s+:width:`[^`]*`\s*$', '', ln)
        m = re.match(r'^:begin_tab:`([a-z, ]+)`\s*$', s)   # 多框架 tab → 可见的框架标识
        if m:
            out.append(f"**〔{m.group(1).strip()}〕**"); continue
        if s == ':end_tab:':
            continue
        # 交叉引用：图/表/公式指向本页对象；章节引用指向本教材其它章节
        ln = re.sub(r':eqref:`[^`]*`', '上式', ln)
        ln = re.sub(r':numref:`eq_[-\w]+`', '上式', ln)
        ln = re.sub(r':numref:`(?:fig|tab)_[-\w]+`', '下图', ln)
        ln = re.sub(r':numref:`(?:sec|subsec|chap)_[-\w]+`', '相关章节', ln)
        ln = re.sub(r':numref:`[-\w]+`', '下图', ln)
        ln = CITE_RE.sub(_cite, ln)
        if re.match(r'^#\s', ln):                         # 章节一级标题 → 节标题已表达
            continue
        m = re.match(r'^(#{2,5})(\s)', ln)
        if m:
            ln = '#' * (len(m.group(1)) + 1) + m.group(2) + ln[m.end():]
        out.append(ln)
    t = '\n'.join(out)
    t = re.sub(r'\n{3,}', '\n\n', t).strip()
    return t


def migrate(key, rel):
    p = os.path.join(D2L, rel)
    if not os.path.exists(p):
        return None, "章节文件不存在"
    raw = open(p, encoding='utf-8').read()
    mt = re.search(r'(?m)^#\s+(.+?)\s*$', raw)
    title = mt.group(1).strip() if mt else key
    t = adapt(raw)
    # 守卫只看代码块之外的正文：代码里的 '../img/xx.jpg'、docstring 里的 :numref: 是教材原代码，原样保留
    prose, in_code = [], False
    for ln in t.splitlines():
        s = ln.strip()
        if in_code:
            if s.startswith('```') or s.startswith('~~~'):
                in_code = False
            continue
        if s.startswith('```') or s.startswith('~~~'):
            in_code = True; continue
        prose.append(ln)
    prose = '\n'.join(prose)
    for bad in ('/Users/', 'shengdaolin', 'Techs/', '](../img/', ':begin_tab:', ':end_tab:', ':label:', '{.input}', ':numref:', ':cite:', ':eqref:'):
        if bad in prose:
            i = prose.index(bad)
            return None, f"结构适配残留 {bad}，拒绝迁移：{prose[max(0,i-40):i+60]!r}"
    return f"{mark_of(key)}\n## {title}\n\n{t}\n", None


def next_boundary(t, start):
    """从 start 起找下一个正文块边界（迁移标记或二级标题），按 CommonMark 规则跳过代码围栏内的行：
    开栏 = 以 ```/~~~ 开头（可带语言标注）；闭栏 = 仅由同种、不短于开栏的围栏字符组成。"""
    fence = None
    pos = start
    for ln in t[start:].split('\n'):
        if fence is None:
            m = re.match(r'^\s*(`{3,}|~{3,})', ln)
            if m:
                fence = (m.group(1)[0], len(m.group(1)))
            elif ln.startswith('<!-- course-full-migration:') or ln.startswith('## '):
                return pos
        else:
            m = re.match(r'^\s*(`{3,}|~{3,})\s*$', ln)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= fence[1]:
                fence = None
        pos += len(ln) + 1
    return -1


def apply(sid, sec, key, course="d2l"):
    """把一节正文插到技能文档「推荐学习资源」前（已有同键标记则整节替换）。其它课程复用时传 course。"""
    mark = f"<!-- course-full-migration:{course}:{key} -->"
    p = os.path.join(SKILLS, sid + '.md')
    if not os.path.exists(p):
        return False, "技能文档不存在"
    t = open(p, encoding='utf-8').read()
    start = t.find(mark)
    if start >= 0:                                       # 幂等：替换本章节已有的整节
        head_end = t.index('\n', start) + 1          # 跳过本节自己的节标题行
        nb = next_boundary(t, t.index('\n', head_end) + 1)
        end = nb if nb >= 0 else len(t)
        new = t[:start] + sec + '\n' + t[end:]
    else:
        m = RES_HEADS.search(t)
        if m:
            new = t[:m.start()] + sec + '\n' + t[m.start():]
        else:
            new = t.rstrip('\n') + '\n\n' + sec
    if new == t:                                         # 内容未变：不动版本号
        return True, "内容一致，跳过"
    new = re.sub(r'(?m)^version = \d+',
                 lambda mm: f"version = {int(mm.group().split('=')[1]) + 1}", new, count=1)
    today = datetime.date.today().isoformat()
    new = re.sub(r'(?m)^updated = "[^"]+"', f'updated = "{today}"', new, count=1)
    with open(p, 'w', encoding='utf-8') as f:
        f.write(new)
    return True, f"{len(sec)}字符"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', help='预览某章节适配后的正文')
    ap.add_argument('--only', help='只处理某章节键')
    ap.add_argument('--collect-images', action='store_true', help='只列出待迁章节引用的图片名（用于核查公开站可用性）')
    args = ap.parse_args()
    if args.collect_images:
        names = set()
        for key, rel, sid in PLAN:
            sec, err = migrate(key, rel)
            if err:
                continue
            names |= set(re.findall(r'zh\.d2l\.ai/img/([^\s)]+)', sec))
        with open('/tmp/iv/d2l_imgs.txt', 'w') as f:
            f.write('\n'.join(sorted(names)))
        print(len(names), '张图片 → /tmp/iv/d2l_imgs.txt')
        return
    ok = skip = fail = 0
    for key, rel, sid in PLAN:
        if (args.preview or args.only) and key not in (args.preview, args.only):
            continue
        sec, err = migrate(key, rel)
        if err:
            print(f"[fail] {key}: {err}"); fail += 1; continue
        if args.preview:
            print(sec); return
        done, msg = apply(sid, sec, key)
        print(f"[{'ok' if done else 'fail'}] {key:<28} → {sid:<12} {msg}")
        ok += done; fail += (not done)
    print(f"\n完成：迁移 {ok} 节，失败 {fail} 节")


if __name__ == '__main__':
    main()
