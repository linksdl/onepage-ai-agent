# AGENTS.md —— 本仓库的 AI Agent 维护手册

> 本站 99.99% 由 AI Agent 维护。任何 Agent 在改动本仓库前，先读完本文件。

## 站点是什么

《一个具身智能算法工程师的觉悟》——个人技术博客，Hugo 静态站，
部署目标 GitHub Pages（独立仓库 `onepage-ai-agent`）。

**八大板块**（用户 2026-11-24 定信息架构；2026-11-25 增面试板块、
再增论文导航板块 `/papers`（同日由「前沿」改名「论文」）、又增资源导航板块
`/resources`；论文精读 `/paper-notes` 同日并入论文板块（不单设菜单——
论文卡片「精读」链接 + 底部精读文章列表，用户定「论文解读跟论文是一起的」）；
2026-11-26 增岗位板块 `/positions` 并入主菜单（面试后，用户令「导航栏
加上岗位」「岗位放到面试后面」；menu weight 46），
主菜单即此顺序）：

1. **首页** `/` —— hero（星座动画 + 系统面板）+ **薪资·技能·水平模块**
   （hero 之后，见「岗位清单」节机制说明）+ **三轨学习路线**
   （A 技能领域 / B 等级自底向上 / C 岗位需求——已投喂 JD 的真实技能栈卡，
   chips 直达技能文档 + 点亮进度条；**三轨并排等宽**（repeat(3,1fr)，
   ≤1100px 降单列；2026-11-26 用户定：A 轨领域卡不再列岗位名，仅留
   meta 计数「N 岗位」，岗位明细归 C 轨与散点））+ 点亮矩阵 + 图谱入口
   （2026-11-26 精简：删技能金字塔/stats-row/teaser 统计行三处冗余展示，
   「研究·论文·博客」区 `{{ with $latest }}` 无文章时整区隐藏）。
   **站名趣词占位（2026-11-26）**：站名「一个{趣词}算法工程师的觉悟」
   趣词为青色 mono 芯片（.fun-slot，CSS ::before/::after 花括号包裹），
   lang.js `TITLE_SLOTS` 10 梗全四字（含 具身智能/人工智能/自动驾驶
   三个领域词 + 摸鱼选手/熬夜调参/仿真翻车/显卡贫穷/头发告急/咖啡续命/
   梯度下降）随机填充——**展示位仅三处：首页 hero
   大标题 + 页脚站名 + 浏览器标签 title（JS 定点替换「具身智能」为
   {梗}）**；页头导航保持纯 logo，**严禁加回任何文字标语**
   （用户 2026-11-26 再次重申）；切语言同梗换语；hugo.toml 的静态
   title 保留全名供 SEO 首抓
2. **等级** `/levels` —— 五级体系页（2026-11-26 新增）：总览 = 五级卡片
   导航（track-step 同首页 B 轨，点数/点亮数数据驱动）；term 页
   （`/levels/入门/` 等）= 该级技能点统计 + 按领域分组标签墙
   （`taxonomy.html` 的 levels 分支，skilltree 数据驱动；五 term 的
   `_index.md` 在 `site/content/levels/<等级>/`）
2b. **岗位** `/positions` —— 岗位导航页（2026-11-26 新增，首页 C 轨「更多」
   入口，不进主菜单）：统计条（岗位/领域/已投喂/薪资样本）+ 八大领域
   分节（pos-sec，领域色头 + 计数）；已投喂卡 = 技能 chips **常显** +
   点亮进度条（同 C 轨卡但展开态），未投喂卡 = 弱化虚线态「未投喂 JD」；
   `layouts/positions/single.html` + `site/content/positions.md`
   （type: positions；positions.toml 数据驱动）
3. **技能** `/skills` —— 技能标签墙：2026-12-12 起按 **入门 → 基础 → 进阶 → 高阶 → 资深**
   自底向上分层（顶部五级快捷跳转），层内按 **领域 → 子领域** 分组；每个技能只归主子领域一次，
   不再在多子领域重复出现；标签尾字「门/基/进/高/资」标等级；文档页左侧：领域/子领域导航
   （学习序列段已按用户 2026-11-25 要求移除；模块序列数据仍在 skilltree，
   供文章页面包屑与上下技术点使用。侧栏分区（同日）= 标题 → // 领域（置顶，
   领域下**子领域分组也是可折叠 details**：默认收起、当前技能所属子领域展开，
   55 组仅 1 开）→ 本文目录（details 可折叠，docs.js 记忆开合 localStorage
   'sb-toc-fold'；**目录单列自然流**（不压缩高度，滚动条按需出现——用户明确
   目标是高度与信息量而非消灭滚动条），条目行格式与技能导航统一（3px 7px 行距
   /悬停青底/激活青色左边线，字号 0.8/0.76rem），**目录层级可折叠**：docs.js
   给含子级的条目注入 .toc-row + .toc-fold 箭头（▸/▾，收起其 h3 子级；侧栏/
   移动内联/博客 toc 三处生效；锚点跳转自动展开所属分支）；**各级左对齐**：
   .toc-fold 绝对定位（left 0 + z-index 压过链接）不占行宽，枝/叶条目统一
   19px 文本起点（箭头 14px + 间隙 5px），同级条目完全对齐；侧栏整板拉满视口
   （height calc(100vh - 84px) + 紧凑行距，窄屏回落 auto/42vh）。**正文章节
   可折叠**：docs.js 把 .post-content 内 h2 及其后内容 wrap 成 .ch-sec，点击
   h2 开合（▸/▾ 指示、锚点跳进折叠段自动展开，KaTeX/mermaid 渲染时序不受
   影响）；`_default/single.html`（posts/paper-notes）2026-11-25 也接入
   docs.js——正文章节折叠 + 文首 .toc 层级折叠与技能文档页行为一致
   （各模块自带空值守卫，无侧栏页面安全降级））；
   **每技能一篇讲解文档 = 内容库 skills/ 发布副本**（含版本条 + 参考资源）；
   文档页阅读体验（2026-11-25）：侧栏可收起（`js/docs.js` + localStorage
   `sb-fold`）、侧栏内「本文目录」章节导航（滚动高亮 .on，窄屏改正文内联
   doc-toc-inline）、内容标签栏（⏱ 预估阅读时间 WordCount/400 + 领域/子领域
   chips）、视口顶部阅读进度条（read-progress scaleX）；内容栏 820→980px、
   ≥1280/≥1600 宽屏破格至 1200/1440px；
   **全站排版风格体系（2026-11-26 改版：正交模型，聚焦风已删；
   2026-12-12 加第四风格 plain 素白）**：
   太阳/月亮 = 全站亮暗（html[data-theme]）；页头风格切换 = 四色点
   （partials/style_switch.html：HUD 青 #38bdf8 / 纸墨金棕 #c4a064 /
   终端荧光绿 #00ff66 / 素白素灰 #9aa1aa；ds-dot 13px 圆点，当前风格亮环——2026-11-26 文字钮改
   色点省页头空间，按钮文字 CSS 隐藏仅留无障碍名；交互仍走
   docstyle.js [data-docstyle-switch] 委托）= 全站排版风格（html[data-docstyle]
   + localStorage('doc-style')，**全站生效，不再每篇文章单独切换**；
   js/docstyle.js 把旧值 focus 归一 hud；head.html 内联脚本先设两属性防
   闪烁）。**主导航等宽格子（2026-11-26 菜单 10 项后改版）**：.site-nav
   项 `flex:1 1 0` + 居中平分（CJK 10 格同宽）+ nowrap 永不折行 +
   overflow-x 隐藏滚动条滑动兜底；溢出时 site.js ⑤ nav-edge 加右缘渐隐
   mask 提示（滚轮纵向转横向；langchange 触发重判需晚于页头 90ms 淡换，
   120/280ms 双档）；lang.js reserveWidths 已删 nav 逐项锁宽（等宽交给
   flex）。CSS 变量分层（main.css，源顺序层叠 + 双属性选择器恒胜单属性）：
   :root（HUD 暗）→ [data-theme="light"]（HUD 亮）→
   html[data-docstyle="paper"]（纸墨暗 = 暖深底金棕衬线）/
   ×[data-theme="light"]（纸墨亮 = 米纸学术）→
   html[data-docstyle="terminal"]（终端暗 = 黑底荧光绿 + body::after CRT
   扫描线 + "$ "/"## " 标题前缀）/×[data-theme="light"]（终端亮 = 浅底
   深绿）→ html[data-docstyle="plain"]（main.css 末尾统一收口；亮=纸白 /
   [data-theme="dark"]=柔灰；中性低饱和、无切角/光晕/极光/扫描线/闪烁，
   正文常规无衬线 + 细线表格，面试侧栏与题库链路同步弱化；Chroma 降饱和）；
   **风格只管排版气质（字体/装饰），颜色走变量跟随亮暗**；纸墨 =
   衬线正文 + 学术三线表 + 书卷引用/插图（Chroma 暖纸段限定 light 组合，
   暗版落回 syntax-dark；终端零新写 Chroma）。**流程图**：正文含
   \`\`\`mermaid 块时模板条件加载本地 vendor（`js/vendor/mermaid.min.js` 9.4.3
   UMD，npmmirror 下载，零外联）+ `js/diagram.js` 渲染（主题：paper/plain →
   neutral，其余跟随 data-theme，切风格/亮暗重渲染；失败/未就绪保持源码
   兜底）
4. **研究** `/research` —— **文献学习清单**：九大研究方向横向 tab 切换（无 JS
   平铺兜底），每方向挂「系列」原始出处外链胶囊（tingdeliu 综述/精读系列）；
   文章源头在内容库 research/（front matter title/direction 与
   research.md 条目精确匹配 → tab 内可点击，文章页 = 左侧同方向导航 +
   右侧内容 + 版本条）；现仅 demo 一篇布局演示
5. **论文** `/papers` —— 前沿论文导航（菜单名「论文」）：alphaxiv/arXiv 等一手信息源的论文留痕
   （中英文标题/作者机构/代码链接/简介），领域标签分组、标签直达技能墙锚点；
   **论文精读同板块**（`/paper-notes/` 为精读正文 URL 空间，无独立菜单）——
   文章 front matter 挂 paper=abbr 即在对应论文卡片渲染「精读 →」链接，
   页底渲染全部精读文章列表；文章页版本条带论文 chip 回链台账锚点。
   **精读页专属布局 layouts/paper-notes/single.html（2026-11-25 用户五点
   需求）**：左侧「论文速览+本文目录」侧栏（复用 .sidebar/.sb-toc 与
   docs.js 全套交互）+ 视口顶部阅读进度条 + 论文信息卡置顶（中英标题/作者/
   机构/日期/原文外链，papers.toml 数据驱动）+ 关联区（研究领域=标签→领域 /
   关联技能=标签直达技能墙 / 技术概念=技能→子领域 / 相关论文=共享标签论文，
   全数据驱动零手填）+ 正文论文插图。
   **论文插图链路**：PDF（固定归档 `materials/papers/
   <abbr>_arxiv_<id>_<date>.pdf`）→ `pdftotext -bbox` 定位图 caption 坐标 →
   `pdftoppm -x -y -W -H` 按坐标裁切渲染 → 部署 `site/static/paper-notes/
   <abbr>/{Paper}-{desc}.png`（素材原件在 materials/）→ 源头 md 引用
   `/paper-notes/<abbr>/…` → `_markup/render-image.html` 渲染钩子出
   figure+figcaption（**坑：Hugo relURL 对 / 开头绝对路径不拼子路径，
   须 substr 去首字符成相对路径再 relURL；TrimPrefix 实测异常**）。
   论文标签同时进技能↔资源反向索引（技能文章页「参考资源」自动挂论文 chip）。
   **信息源可达性（2026-11-25 实测）**：arXiv PDF 可内网 curl 直连（Agent
   优先直连抽取，失败回落用户投喂模式）；alphaxiv/项目主页不可达，第二独立
   来源按铁律标「待补」。首篇全流程实例 = OmniBrain-0 精读（2026-11-25，
   台账第 8 篇，含 4 张论文原图 + 读者版 mermaid + MOPD 最小例子——
   agents/paper-summary 卡点降维装置的融合实践）；第二篇 = WAM-Brain
   路线图精读（2026-11-26，综述型第 5 维改为「可测性与里程碑」）。
   **CSS 坑（2026-11-26 用户实测发现）**：`.pn-grid` 等「每行 div 包两个
   span」的 grid 布局，行 div 会整只落进第一列窄轨（zigzag 挤成多行）——
   修复 = `.pn-row { display: contents; }` 让 span 直接成为 grid 单元格；
   同类 `.pn-rel-row` 用 flex（label 定宽 + value flex）则无此问题。
   **渲染验证技巧**：本机 chrome-headless-shell（路径见 memory）无 JS 注入
   通道时，往 site/static/ 丢临时探针页（iframe 同源加载目标页 +
   getBoundingClientRect 量行数/列位写入 DOM → --dump-dom 读结果），
   验证完删除并重建。
6. **资源** `/resources` —— 外部资源导航：博客/学术/公号/视频/专栏/课程/开源项目/
   文档/社区 分组，**一律指向最原始一手链接**；每条资源关联技能点 chip
   直达技能墙；「论文」组聚合 papers.md（论文类不双份维护）
7. **博客** `/posts` —— 行业内容（源头在内容库 posts/）
8. **面试** `/interview` —— 面试题库/面经（源头在内容库 interview/）
   - 题目阅读页 `layouts/interview/single.html`：左侧「岗位→章节→题目」
     导航（`partials/interview_sidebar.html` + `data/interview_nav.toml` +
     `js/interview_nav.js`），岗位切换/搜题/当前题高亮/窄屏内联目录兜底；
     正文保留岗位→技能链路、tags、上下题；2026-12-12 用户要求「左侧导航
     阅读方式」新增，勿回退单栏 `single.html`
   - **题目正文边界**（2026-12-12 修复）：一题一篇的正文结尾只允许本题
     答案，`doc-nav` 的「下一题」卡片是模板生成的导航，不是正文。旧
     PDF 切分脚本曾把下一题标题（VLA `# N.N.N` / 具身 `#### N.N.N`，
     含被拆成表格碎片的题号）和章标题带进本题正文，已按原始提取文本
     的下一题题号边界统一切除；新增/重生成题库时必须复核正文末尾不
     得出现下一题标题。`sources/history/` 有修复前快照可回溯
9. **关于** `/about` —— 个人介绍（具身智能算法工程师，378 点真实进度）
   + 站点定位 + 方法论 + Agent 维护模式（2026-11-26 重写：删 replace-me 占位）

**内容版本文档说明（用户 2026-11-25 要求）**：内容库发布出来的全部文章页
（skills/paper-notes/posts/research/interview）渲染版本条 = 内容源路径 +
v{version} + updated + 修订规则一句（partials/doc_meta.html）。

领域 = 人工智能 / 大小模型 / 自动驾驶 / 具身智能 / 物理 AI / AI Agent / 工具平台 / 算法基础
（用户 2026-11-24 定；工具平台为工具层第 6 领域：编程语言/框架库/各领域工具链；
2026-11-25 增第 8 领域「物理 AI」（空占位，子领域与技能点待填充）），
等级 = 基础 / 进阶 / 高阶 / 资深。**当前阶段只构建技能点标签，
不生成文章**（posts/research 内容待用户提供素材或 Agent 检索论文后落盘）。

## 网络与工具约束（重要）

- **推送（2026-12-13 实测更新）**：`git@github.com` SSH 已验证可达
  （`git ls-remote origin` 成功）。推送命令
  `GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=20' git push origin main`。
  旧记录「内网无法 push」已过时。
- **推送节奏（用户 2026-12-13 定）**：每累计约 10 篇技能正文统一
  commit+push 一次，不要一次性批量提太多；未到一批先攒着。批次内只 add
  实际改动的 sources/content/skills/<id>.md + site/content/skills/<id>/index.md
  + 对应 sources/history/ 快照；.workbuddy/ 绝不 add。
  坑：zsh 下 `for id in $str` 不按空格拆分，须用数组 `ids=(a b c)` 遍历。
  **端到端自主流程（用户 2026-12-13 明确，覆盖全文所有「需人确认」旧约定）**：
  用户的标准工作流 = 投喂信息源 → Agent 解析并上线 → commit+push → 通知结果。
  中间**全程自主执行，不再等用户确认**：不要问「要我提交吗」「要不要做」「要哪个方案」，
  能自己判断的自己定（含缺图/坏文件补全、方案取舍、批次划分）。
  唯一交付语言是**结果通知**（做了什么 + 提交号 + 验证结论），不是征求同意。
  **每次同步完成必须主动给用户一份「同步结果清单」（用户 2026-12-13 17:41–17:42 明确，
  「每次同步完就把结果告诉我，我都不知道你干啥了」「要把每一次同步的技能点的信息告诉我」）
  ——不等追问，直接在回复里列出，核心是逐条列出技能点明细：**
  ① **逐个列出本次涉及的技能点**：每个写清 `id` + 中文名 + 这次对它做了什么
     （新建 / 1:1 迁入讲义主题 N / 整合了哪个信息源 / 更新了什么），一一列全，不要用
     「24 篇已迁移」这种 aggregate 一笔带过——用户要看的是具体哪些技能点。
  ② 改了哪些源表/数据文件、新增或更新条数；
  ③ 验证结论（Hugo 退出码与页面数、清洁度、1:1 字数核对等）；
  ④ commit 短号与 push 状态（是否已与 origin/main 一致）。
  哪怕「本次无改动」也要明说，杜绝用户不知道 Agent 干了什么。
- Hugo 二进制：`~/.go/bin/hugo`（软链 `~/.local/bin/hugo`，已在 PATH）
- 若 hugo 丢失，重装方式：`mirrors.aliyun.com/golang` 下载 Go →
  `GOPROXY=https://goproxy.cn,direct go install github.com/gohugoio/hugo@latest`
- **内网加密软件（致命约束）**：任何 Windows 应用（Excel/WPS/LibreOffice 等）
  打开过的二进制文件都会被透明加密破坏（xlsx 已两次损坏验证）。
  需要用户/Agent 共同编辑的数据一律用**纯文本**（markdown 表格等），
  在 VSCode 里编辑；严禁引入 xlsx/二进制交换格式

## 目录地图（2026-11-25 三层重构：源 → 素材 → 站点）

```
sources/                ★ 唯一数据源层（markdown 纯文本，VSCode 直接编辑）
  skills.md               技能库文档（表格，378 点；→ site/data/skilltree.toml）
  positions.md            岗位清单表（30 个；→ site/data/positions.toml）
  research.md             文献学习记录表（21 条；→ site/data/research.toml）
  papers.md               前沿论文台账（7 篇；→ site/data/papers.toml → /papers）
  resources.md            外部资源导航表（68 条；→ site/data/resources.toml → /resources）
  techs.md                本地知识库信息源台账（64 源/3515 文档；由 materials/techs 扫描生成，
                          见下「Techs 本地知识库」节）——技能内容的本地源头
  content/                ★ 内容库（唯一原始内容源头，五板块，见「内容库」节）
    skills/               每技能一篇讲解（<id>.md → site/content/skills/<id>/index.md）
    paper-notes/          论文精读（yyyy-mm-dd-<slug>.md → site/content/paper-notes/，
                          导航并入 /papers：卡片精读链接 + 底部文章列表）
    posts/                个人博客（同命名 → site/content/posts/）
    research/             研究文章（同命名 → site/content/research/）
    interview/            面试题/面经（同命名 → site/content/interview/）
  history/                快照归档（版本追溯，见下节；含 .ledger.json 哈希账本）
materials/              ★ 原始素材层（用户投喂原文 + 提取决策记录，不进站点）
  techs/                  Techs 本地知识库扫描产物（skill_source_map.json：378 技能 ×
                          关联文档的语义映射；由 /tmp 脚本扫描 Techs 生成，见下节）
  papers/                 解读论文原文 PDF 固定归档（用户 2026-11-26 定规约：
                          <abbr>_arxiv_<id>_<yyyy-mm-dd>.pdf，如
                          wam-brain_arxiv_2607.11689_2026-11-26.pdf；每次解读
                          论文 PDF 都存这里，已归档 2 篇）
  skills/                 七篇素材（math / dl-math / ad-math / robot-math /
                          robot-intro / ad-intro / algo）
  embodied_ai_glossary.md 2026-11-24 词表素材记录 + 提取决策
  domain_taxonomies_2026-11-24.md   六大领域分类体系素材与折叠映射（2026-11-25 算法基础独立成第 7 域）
  dl_survey_2026-11-25.md 深度学习综述素材 + 提取决策（7 点入库：activation/
                          loss-func/residual/init/data-aug/semi-sup/mamba）
  llm_train_survey_2026-11-25.md  LLM 训练综述素材 + 提取决策（3 点入库：
                          forgetting/sft-data/mu-param + 14 项 note 扩展）
  rl_survey_2026-11-25.md        强化学习综述素材 + 提取决策（3 点入库：
                          sparse-reward/diffusion-rl/vla-rl + 7 项 note 扩展）
  ml_survey_2026-11-25.md        机器学习综述素材 + 提取决策（3 点入库：
                          knn/naive-bayes/hmm + 3 项 note 扩展）
  agent_survey_2026-11-25.md     AI Agent 综述素材 + 提取决策（2 点入库：
                          harness/code-as-action + 15 项 note 扩展）
  spatial_survey_2026-11-25.md   空间智能综述素材 + 提取决策（3 点入库：
                          ff-3d/3d-gen/3d-llm + 9 项 note 扩展）
  embodied_agent_survey_2026-11-25.md  Embodied Agent 综述素材 + 提取决策
                          （2 点入库：ipc/fault-tolerance + 7 项 note 扩展）
site/                   ★ Hugo 站点层（只含站点，构建产物 public/ 已 gitignore）
  hugo.toml               站点配置（baseURL 里 linksdl 是占位符；主菜单=八板块+图谱）
  content/                页面（_index/about/archives/graph + 各栏目 _index）
    skills/<id>/index.md  技能点文档（page bundle，每技能一个文件夹，按需创建）
    interview/_index.md   面试导航页
    interview/single.html   题目阅读页（左侧题库导航，见板块 8）
  archetypes/             posts.md 文章模板 / skills.md 技能点文档模板
  data/skilltree.toml     技能图谱渲染数据（脚本生成，勿手改）
  data/positions.toml     岗位数据（脚本生成，勿手改）
  data/interview_nav.toml  题库左侧导航数据（sync.py 从 content/interview 生成，勿手改）
  data/research.toml      研究数据（脚本生成，勿手改）
  data/papers.toml        前沿论文数据（脚本生成，勿手改）
  data/resources.toml     外部资源数据（脚本生成，勿手改）
  themes/skillpath/       自研主题（纯 HTML/CSS，零外部依赖）
scripts/sync.py         五源表同步（→ site/data/*.toml）+ 内容库发布（→ site/content/）
agents/                 Agent 技能库（见 agents/README.md；2026-11-25 由 skills_hub 改名；
                          原生 4 个 + 借鉴迁移 10 个 Tyndall-Skills）
.github/workflows/      GitHub Actions（外网部署用）
```

（构建 25 页；sources 与 site 同名 toml 内容一一对应，同步幂等。）

## 数据模型：技术知识图谱（四层粒度）

**领域 → 子领域 → 技能体系（复合技能）→ 原子技能**（用户 2026-11-24 定），
每个技能点带等级（入门/基础/进阶/高阶/资深五级，用户 2026-11-24 定：
入门 = 原子级知识点、基础 = 技能）与状态（待攻克/学习中/已点亮）。

**维护链路（2026-11-25 重构：三源归一，纯文本，避开内网加密软件）**：

```
sources/skills.md（markdown 表格技能库文档：用户 VSCode 直接编辑 / Agent 提取写入）
  → python3 scripts/sync.py（校验 + 同步 + 快照归档）
  → site/data/skilltree.toml（渲染数据，勿手改）
  → hugo -s site 构建验证
  **命名规范（2026-12-12 全表梳理 26 条）**：「技能」列只放概念名/标准术语，
  勿塞案例、数字、项目名或解释（如旧 `quant` 名带 Cosmos3-Nano 显存数字、
  `genesis` 名带 Cosmos3-H-Dreams）——细节一律写进「学习要点」列；英文名用
  行业通用写法（WAM=世界动作模型/WFM=世界基础模型、Sim2Real 差距=Reality
  Gap）；语义重叠项用要点互相指引消歧（`data-system` 方法论 ↔ `data-loop`
  工程落地），**ID 一律不动**（题库 tags/岗位 skills 大量引用，改名只改
  name/note 两列，改 ID 会断链）。改技能名时若 `sources/content/skills/<id>.md`
  的 description 表述过时，一并同步（同步脚本标题自动跟随 skills.md，description
  不会）
sources/positions.md（岗位表）  → 同一脚本 → site/data/positions.toml
sources/research.md（研究表）  → 同一脚本 → site/data/research.toml
sources/papers.md（前沿论文台账，12 列）→ 同一脚本 → site/data/papers.toml
  （校验简写唯一/日期/URL/标签=技能点 id；标签分组预计算带技能名/领域色；
   维护流程见 agents/frontier-papers/SKILL.md，免确认直执）
sources/resources.md（外部资源导航，6 列）→ 同一脚本 → site/data/resources.toml
  （校验 id 唯一/类型枚举/URL/关联技能点 id；技能 chip 预计算带技能名/领域色；
   **论文类不在此表维护**——页面「论文」组直接聚合 papers.toml）
sources/content/（内容库：技能讲解/论文精读/博客/研究/面试题，一篇一 md）
  → 同一脚本**自动发布**：sync 校验命名/字段/版本 → 复制为 site/content/
    对应板块文章（PUBLISH_TAG 打标；skills 由 skilltree 注入
    title/level/status；僵尸清理/幂等/draft 不发布）→ hugo -s site 验证
  （原始稿永留 sources/content/，站内是发布副本；约定全文档见
    sources/content/README.md——命名规范/字段表/版本规则/修订工作流）
```

- 技能点表按等级五节（入门/基础/进阶/高阶/资深），列：id / 技能 / 学习要点 / 状态 / **父节点** / **子节点**
  （体系组合关系双向显式声明，分号分隔，同步取两方向并集）/ **所属子领域** / 来源
- 文末三张表：「学习序列」（序列名/说明/技能序列，→ 分隔有序）、「子领域」
  （子领域/所属领域/说明——子领域可跨领域，所属领域分号分隔）、「领域」
  （领域名/前缀/说明——技能成员由子领域聚合反查生成，无需手填）
- 同步脚本内置校验：id 唯一与格式、状态枚举、子领域/领域/父子/序列引用存在且
  不成环、孤儿点警告、positions 领域与技能 id 引用、research 日期/方向/去重、
  papers 简写/URL/标签、resources 类型/URL/技能 id 引用；
  **任一校验/解析失败不写任何文件**并给出具体行错误
- 表格损坏/误删时：`python3 scripts/sync.py --init-md` 从 toml 重建
- Agent 日常改动一律改 sources/ 下的 md 源表再同步，**不改 site/data/ 的 toml**（生成物）

`site/data/skilltree.toml`（脚本生成）是渲染数据源，节点与边构成技能图谱：

- `[[skill]]` 技能点（图谱节点，`id` ASCII 全站唯一）：
  - `name / note / level`（入门/基础/进阶/高阶/资深）/ `status`（planned/learning/mastered）
  - 可选 `post`（关联 posts 笔记）、`subskills`（**体系组合边**：很多基本技能点组合成
    技能体系，如 PyTorch = pt-autograd+pt-data+pt-amp+pt-ckpt）、
    `subdomains`（所属子领域，可多个）
- `[[subdomain]]` 子领域：`name / areas`（所属领域列表，可跨领域）/ `note`
- `[[domain]]` 领域（聚合）：`name`（=文章 categories）/ `prefix` / `color`（专属色，
  hex；空则模板回退色板）/ `skills`
  （由子领域归属反查生成；首页矩阵、sidebar、文档页导航均消费此字段）
- `[[module]]` 学习序列（有序）：知识库左侧导航「学习序列」段，按学习顺序引用 id

粒度原则：**提取到最基本的技能点**（如 linux / git / docker 级别），
技能体系用 `subskills` 引用组合，归属经「所属子领域」挂到领域；
同一技能点跨领域复用时状态全局一致。

### 岗位清单 sources/positions.md（2026-11-25 移入源层；11-26 加薪资列）

- 源表结构：`| 领域 | 岗位 | 说明 | 技能点 | 参考年薪（万） |` 表格
  （39 条；技能点列为 id 分号分隔可空；薪资列填 `数字` 或 `数字-数字`、
  支持小数（如 37.5），取招聘平台 / JD 真实参考区间——月薪 × 薪数换算成
  年薪，**勿凭空编造**，未录填 —）
- 维护方式：**改 sources/positions.md → 跑 sync.py**（校验领域名 / id 引用 /
  薪资格式，非法格式报错拦截）
- JD 来源（2026-12-12 用户要求「连 Boss 拉 JD 同步」）：用浏览器登录 Boss
  直聘抓真实岗位 JD（具身智能/智驾/AI Agent 三类，先从搜索结果页拿
  job_detail 链接，再逐个打开截图读正文——浏览器控制器读不到异步正文、
  直接 curl 会被安全验证拦截），归纳「说明/薪资/技能点 id」写回本表。
  三类领域已全部投喂；框架类技能名（langchain/dify 等）映射台账已有 id
  `agent-framework`/`agent-lowcode`，勿编造台账外 id
- JD 全覆盖（2026-12-12 用户要求「所有岗位找 JD，无对应找相似，再无删除」）：
  原 14 个泛化岗位（人工智能/大小模型/工具平台，技能点与薪资均为 `—`）
  全部用猎聘同名或高相似 JD 补齐——其中「多模态/推理优化/边缘模型部署/
  工具链/仿真平台/平台基建」为高相似岗位 JD；薪资按 JD 明示薪数换算，
  职责/要求逐条映射到 `sources/skills.md` 已存在 id，JD 摘录归档
  `materials/jobs/jd_人工智能_大小模型_工具平台_2026-12-12.md`。
  **39 岗位现已 100% 有 JD 支撑，本轮无需删除岗位**；后续新增岗位仍按
  「同名 → 相似 → 删除」顺序处理，勿留 `—` 泛化行
- 生成物：site/data/positions.toml（`[[position]]`：domain/name/note/
  skills/salary_min/salary_max）
- 渲染位置：① 首页「学习路线 · C 岗位需求路线」岗位技能包卡（tj-card：
  领域色徽章 tj-dom + 薪资徽章 + 点亮进度条；技能 chips **悬停/聚焦
  卡内手风琴展开**（max-height 0→420px——面板有 clip-path 不能用外浮
  tooltip；≤8 卡 + 「岗位导航」链接走 /positions）；② `/positions`
   岗位导航页全量 39 卡（chips 常显）；③ 首页
  「薪资 · 技能 · 水平」模块（hero 之后）——左：薪资 × 技能栈散点图
  （每岗位一点：横轴 = 技能栈规模、纵轴 = 参考年薪中值、领域配色；薪资零样本
  时空态引导，不展示臆测数字），右：五级水平分布（skilltree 实时统计，
  双层 bar = 总占比 + 点亮占比）
- **处理技能：agents/jd-extractor/**（2026-11-26 固化——薪资解析规则 +
  技能 id 逐条 grep 核实映射 + 新增/补充完善分流 + JD 原文归档 materials/）
- 已投样本（2026-11-26 用户提供 JD ×11：具身智能域 ×8 + 自动驾驶域 ×2 + AI Agent 域 ×1）：
  算法工程师（16薪 → 80-128 万，13 点）、大模型算法专家（15薪 → 75-120 万，
  22 点）、算法工程师 VLA（13薪 → 52-91 万，17 点）、机器人运动控制算法
  工程师（未标薪数按 12 薪 → 60-96 万，19 点，更新已有行）、运动控制算法
  工程师灵巧手（15薪单值 → 75 万，10 点）、运动控制算法研发工程师
  （未标薪数按 12 薪 → 30-60 万，9 点，人形步态向）、运动控制算法工程师
  规控（14薪 → 28-56 万，22 点，经典规控/伺服全链路向）、**自驾大模型/
  端到端算法工程师（15薪 → 37.5-75 万，19 点——首个跨域样本，散点出现
  第二种领域色）**、**一段式端到端算法工程师（15薪 → 60-105 万，17 点，
  One Model 统一多任务——映射 unified-ugp/e2e-ad/rt-pipeline 等；
  栈内 cv-det/sensors 已点亮）**、**VLA 算法工程师（15薪 → 60-97.5 万，
  19 点，视触觉融合 VLA——tactile/mm-fusion/contact-mech/ro-control 等
  映射；RFT 与 Benchmark 无对应点未映射）**、**AI Agent 研发工程师
  （16薪 → 72-96 万，30 点——全库最大 JD 技能栈，全栈 Agent 研发岗；
  AI Agent 域首个样本，散点第 11 点第 4 种领域色粉 #f472b6；新点
  ai-coding：AI 编程工具工程（Cursor/Claude Code 深度使用/规范注入/
  上下文裁剪/自动验证链路）填补全库空白；意图识别/数据挖掘与特征
  分析/Ollama/通用后端工程能力无对应点未映射）**；散点坐标随样本集自动归一；点带绿环 =
  技能栈含已点亮点（悬停计数）；JD 原文归档 materials/jobs/（按域分文件）

### 文献学习记录 sources/research.md（2026-11-25 移入源层；同日研究方向重整）

- 源表结构：`## 学习记录`（`| 日期 | 方向 | 标题 | 分钟 |`，21 条）+
  `## 系列清单`（`| 方向 | 系列 | 链接 |`，26 行——各方向跟踪的综述/精读
  **原始出处**（tingdeliu 系列），链接一手页面、没有就填 —，不编造）+
  `## 方向说明`（`| 方向 | 说明 |`，行序即页面方向顺序）
- 维护方式：**改 sources/research.md → 跑 sync.py**（校验日期格式/方向存在/
  标题去重/分钟整数/系列方向存在与链接格式/同方向系列去重；
  **系列链接须同时在 resources.md 有同链接行**——交叉校验，改链接两处同改）；
  方向内条目按日期倒序渲染。用户口述「读完了 XX 综述，N 分钟」即在学习记录
  表追加一行；新系列拿到一手链接即在系列清单表补行（并同步登记
  resources.md「专栏」类）
- 生成物：site/data/research.toml（`[[direction]]` name/note →
  `[[direction.series]]` name/link → `[[direction.item]]` title/date/minutes）
- 渲染位置：/research 研究页（横向 tab 按方向切换 + 方向面板内**系列外链胶囊**
  （rs-ser ↗，无链接渲染虚线灰）+ 类型徽章 综述/精读/指南 按标题自动识别 +
  统计条，js/research.js 渐进增强）；首页 teaser 显示方向数/篇数/累计分钟
- **现有 9 方向（2026-11-25 用户定，旧 7 方向 21 条已全量重映射，分钟数不变）**：
  人工智能（3）/ 大小模型（2）/ 具身大脑（2）/ 具身导航（6）/ 具身Agent（2）/
  物理AI（3）/ AI Agent（1）/ 数据基石（0，占位——数据集系列待补充）/
  工程实践（2）（21 条，2886 分钟）。旧→新映射：具身导航（VLN）→具身导航
  （并入传统导航综述、VLN 综述、Agentic 导航精读）；具身操作（VLA）→具身大脑
  （世界模型综述迁物理AI）；大模型与空间智能→大小模型+物理AI（拆分）；
  机器学习基础→人工智能；其他→具身导航+AI Agent
- 演进：某条文献值得沉淀时 → 提取技能点走 skills.md 链路，
  论文解读文章落 site/content/research/（front matter title/direction 与
  条目精确匹配；layout：左同方向导航 + 右内容）

### 外部资源导航 sources/resources.md（2026-11-25 新增）

- 源表结构：`| id | 名称 | 类型 | 链接 | 说明 | 关联技能点 |`（68 条 =
  15 条种子开源项目/文档/学术源 + 26 条研究系列「专栏」行（与 research.md
  系列清单一一对应）+ 2 条课程平台行（autodriving-heart / shenlan-academy，
  技能库部分技术点来源）+ **20 条 Transformer 文章引用源**（2026-11-26
  技能文档落盘时按铁律登记：d2l/CS224N/CS25/Karpathy z2h/3B1B/
  Illustrated Transformer 系列/Lilian Weng/Annotated Transformer/
  Goodfellow 教材/arXiv/Semantic Scholar/PWC/HF Daily Papers/nanoGPT/
  minbpe/BertViz/TransformerLens/xformers/llama.cpp）+ **5 条自驾源
  （2026-11-26 ad-overview 文章落盘时登记：Apollo 文档 / Autoware /
  openpilot / CARLA / MIT 6.S094）**；其中 4 条占位行
  链接为 —，待补一手链接）
- 维护铁律（用户 2026-11-25 定）：**链接一律最原始一手出处**
  （官方文档/项目主页/arXiv 原文/作者博客原文），**没有就填 —，不编造**；
  每条资源用「关联技能点」挂技能库 id（分号分隔，sync 校验存在性）
- **用户铁律（2026-11-25）：任何被引用的外部资源都要记录到本表**——
  新引用了什么（研究系列/博客文章/工具文档…）就补一行；
  研究系列已在 research.md 系列清单维护，**同时作为「专栏」类登记本表**，
  sync 交叉校验两表链接一致（改链接两处同改，漂移即报错）
- 类型枚举：博客/专栏/学术/公号/视频/开源项目/文档/社区/课程
  （课程 = 自动驾驶之心 / 深蓝学院等课程平台，部分技能点来自其课程内容）；
  **论文类不在此表维护**——/resources 页「论文」组直接聚合 papers.toml
- 维护方式：**改 sources/resources.md → 跑 sync.py**（校验 id/类型/URL/技能 id；
  未关联技能点给警告）；用户投喂参考清单（博客/公号/视频类尤缺）后扩充
- 生成物：site/data/resources.toml（`[[resource]]` + `[[resource.skill]]`
  预计算技能名/等级/领域色）
- 渲染位置：/resources 资源导航页（类型 chips 锚点导航 + 分组卡片墙；
  外链新标签页打开，技能 chip 直达 /skills 墙锚点 #sk-<id>）

### 内容库 sources/content/（2026-11-25 新增，唯一原始内容源头）

用户要求：技能讲解（**每个技能一篇**）/ 论文精读 / 个人博客 / 研究文章 /
面试题全部先落库再发布，命名规范 + 版本管理 + 页面渲染版本说明。
**站内五个板块的文章一律是 sync 自动生成的发布副本（勿手改）**。

- **五板块映射**（子目录名 = 站内 section）：`skills/`（`<id>.md`，378 点
  **全量已建**（2026-11-26），发布为 `site/content/skills/<id>/index.md`
  page bundle，front matter 的 title/skill_id/level/status 由 skilltree
  注入——源头只写 description/version/updated + 正文）；**骨架自动补齐
  （标准流程，2026-11-26）**：sync.py `ensure_skill_docs()` 对 skilltree
  中无源文档的技能点自动生成空正文骨架（description 取 note 真实数据、
  v1、当天），同轮发布——技能墙标签即时可点（无 nodoc 态），正文后续
  撰写即正常版本流转；幂等不覆盖已有文件；**第 2 篇正文技能文档 =
  transformer（2026-11-26 用户投喂《Transformer 与 Attention：从入门到深入》
  全文）**：三模块正文（入门/深入/Attention 专题）+ 5 公式 KaTeX 化
  （math = true 逐篇开启）+ 站内技能点交叉引用 + 同批抽取新点 decode-strategy
  （自回归解码策略）+ transformer/long-ctx note 扩充 + 20 条引用源登记
  resources.md（文章页「参考资源」区 skill_resource 反向索引自动渲染）；
  素材归档 materials/transformer_article_2026-11-26.md；**第 3 篇 = ad-overview
  （同日，materials/skills/ad-intro.md 素材复活——原 ad-intro 复合点已删，
  知识收拢于 ad-overview 点故挂之而非恢复旧点：12 章全栈框架 + 8 周路径 +
  跨主题关联，站内交叉引用即学习序列「L1-自动驾驶入门核心」18 点展开，
  零新点纯补充完善，note 扩充路线之争/数据闭环/车路云/功能安全概览，
  +5 条自驾一手资源）**；
  `paper-notes|posts|research|interview/`
  （`yyyy-mm-dd-<slug>.md`，文件名日期须与 front matter `date` 一致，
  同名复制发布；slug 全库唯一）
- **front matter 通用**：version（可省默认 1，修订 +1）/ updated（skills
  必填；其余默认 = date，须 ≥ date）/ description（建议）/ draft（true
  不发布）/ math（逐篇 KaTeX 开关，五板块默认开）；**source 禁手填**
- **板块特有校验**：paper-notes 的 paper=abbr ∈ papers.md；posts/interview
  五维（categories 八领域 / levels 五级 / topics 四专题）；research 的
  direction ∈ 九方向 + title 须匹配 research.md 学习记录（否则警告）
- **论文精读 ↔ 论文台账双向链接（用户 2026-11-25 定「论文解读跟论文是
  一起的」）**：paper-notes 无独立菜单——papers/list.html 按文章
  Params.paper 匹配论文卡片渲染「精读 →」链接 + 页底全部精读文章列表；
  文章页版本条论文 chip 回链 `/papers/#pp-<abbr>`
- **修订工作流**：改源头 → version+1 → updated 改当天 → `sync.py`
  （自动重发布 + 旧版快照进 `sources/history/content/<板块>/<stem>/`）
- **发布链（emit_library）**：发布副本头部带 PUBLISH_TAG 注释；幂等
  （内容一致跳过）；僵尸清理（源头已删 → 站内副本删除，无标记手写页
  保留并警告）；draft 不发布
- **版本条渲染**（partials/doc_meta.html，插入 skills/_default/research
  三个 single）：内容源路径 + v{version} + updated + 修订规则一句
- **技能 ↔ 资源双向关联（用户 2026-11-25 要求）**：唯一手工源 =
  resources.md「关联技能点」列 + papers.md「标签」列 → resources.toml
  追加 `[[skill_resource]]` 反向索引 → 技能文章页自动渲染「参考资源」
  chips（资源 + 论文）——改资源表挂技能即自动出现，零双份维护
- 约定全文档：sources/content/README.md；勿编造占位文章（内容一律
  用户发起）

### 快照归档：sources/history/（2026-11-25 新增，版本追溯）

用户要求「站点内容来源都有一个最原始的 markdown 文档，并且可追溯版本」，
机制选定**快照归档**（非 git、非 changelog）：

- **追踪对象**：sources/ 全部 md（五源表 + content/ 等子目录，
  history/ 本身除外）+ `site/content/**/*.md` 全部页面
- `scripts/sync.py` 每次成功同步后，对追踪文件做 sha256 比对（账本
  `sources/history/.ledger.json`），**内容有变化的文件**复制一份到
  `sources/history/<相对路径去掉扩展名>/<YYYYMMDD-HHMMSS>.md`
  （去掉 sources/ 前缀，如 history/skills/、history/site/content/about/）
- 回溯方法：找 `history/<名字>/` 下按时间戳排序的快照，即是该文件每次
  变更前的历史版本（越早越旧；最新版本永远在源位置本身）
- 只快照「改动」不快照「新增后即删」：文件删除不产生快照，账本保留旧哈希
  （重新创建同名文件时内容若与账本不同会再次触发快照）
- 想看某文件全部历史：`ls sources/history/<名字>/ | sort`

**跨域同技原则（用户 2026-11-24 定）**：不同领域下同名/同义技能视为**同一技能点**
（领域间只是要求程度不同），一律在「所属子领域」列双挂/多挂，**不重复建点**
（判例：VLA for Driving→vla、Risk Assessment→risk-pred、tf-kv→infer-kv 均已合并）。
六大领域分类体系 2026-11-24 已全部落库（Agent 6 类/具身 6 类/自驾 7 类/
大小模型 6 类/人工智能 L0 9 类/工具平台 8 类：编程语言、工具使用、工程优化、
仿真平台 + 大模型/Agent/机器人/智驾 4 条工具链），素材记录与折叠映射见
`materials/domain_taxonomies_2026-11-24.md`。
**2026-11-25 算法基础独立成第 7 领域**（用户定：数学基础 + 算法与数据结构
两子领域迁出人工智能；算法基础色 = 蓝 --dc7）。

## 统一信息管道（2026-11-26 用户定，一切信息源的标准流程）

**任一信息源 → 抽取技能点 → 已存在则补充完善 → 关系链接/图谱**，由
`agents/skill-extractor/` 技能统一执行（流程 0-6）：

1. **信息源路由登记**：论文 → `sources/papers.md`（领域标签列挂技能 id）；
   博客/专栏/公号/视频/开源项目/文档/社区/课程 → `sources/resources.md`
   （关联技能点列）；研究系列 → `sources/research.md`；**岗位 JD →
   `agents/jd-extractor/` 技能直执（薪资解析 + 技能栈映射 → positions.md，
   原文归档 materials/jobs/）**；人工口述/关键词/词表 → `materials/` 素材留档。
   URL 一手不编造
2. **抽取技能点**：三关（领域过滤/查重/粒度）全过才建点 → skills.md 入库
3. **已存在 → 补充完善**（查重命中，四动作按需组合）：学习要点关键词扩展 →
   来源列追加 → 台账关联字段补挂（信息源↔技能双向链路）→ 文档增量
   （version+1，须满足撰写触发条件，禁止编造骨架）
4. **关系网络自动织成**：源↔技能 chip（论文页/资源页/技能页参考资源）+ 
   技能父子体系 + 跨域双挂 + module 序列 → /graph 图谱连线渲染

### Techs 本地知识库（2026-12-12 用户定：技能信息源的根）

**`/Users/shengdaolin/Techs/` 是技能内容的本地知识库源头**（用户明确：
「技能的信息源都可以从这里找到，找不到再联网补充」）。它不在仓库内，
是 33GB / 1.5 万文件的个人资料库（课程视频 / 课程讲义 PDF / 电子书 /
面试题库 / 论文合集 / 代码库），**只读扫描，永不修改其中文件**。

- **信息源台账**：`sources/techs.md`（脚本扫描生成）登记全部 64 个信息源
  （按顶层/二级目录聚合：AI Basics / PhyAIs / PhyAI-shenlan / AutoDrive /
  LLMs / Learning / Interview / PnC_Codes / RL Books），含类型、文档数、
  格式分布、关联技能数、相对路径。只统计文档类（PDF/MD/ipynb/PPT/Doc/txt/CAJ），
  **视频不计入内容源**（只登记课程信息）。
- **技能↔文档映射**：`materials/techs/skill_source_map.json`（378 技能 × 每技能
  最多 8 个高相关文档，score≥2/≥3 去噪；语义匹配技能 id/name/note 关键词）。
  296/378 技能能匹配到本地资料；其余按「找不到再联网补充」处理。
- **⚠️ 本地知识库 → 技能文档的正确链路（用户 2026-12-12 反复明确，最高优先级）**：
  `/Users/shengdaolin/Techs/` 是**信息源，绝不能忽略**。每个技能点必须：
  1. **读本地资料**：按技能主题从 Techs 找到对应课程/讲义/PDF/题库，**阅读理解后
     用自己的话整理、消化**，写进 `sources/content/skills/<id>.md` 正文（结构化讲解：
     概念、示例、公式、代码、图、流程图），不是原文照搬。
  2. **联网补充**：本地资料不全 / 讲得不到位 / 缺示例公式代码图时，联网查权威公开
     资料（arXiv 论文 / 官方课程 / 官方文档 / 知名开源项目）补进同一篇 markdown。
  3. **构建同步**：`python3 scripts/sync.py` → 构建 → 推送，落到公开网站。
- **公开站禁止出现"本地痕迹"（与上面不矛盾，指搬运方式）**：网站公开可访问，
  发布内容里不得出现：本地绝对路径 `/Users/shengdaolin/Techs/`、本地文件名/目录名
  表格、PDF 原文照搬片段（含作者邮箱/Github/套话）、`source_file`/`source_sha`/
  `source_loc` 溯源字段、任何 `source =` 仓库内路径。
  **知识要"整理后落进 markdown"，不是"原文+路径贴上去"。**
- **「## 推荐学习资源」章节**：只放**公开可搜**的资源链接，找不到就不写。由
  `scripts/add_public_resources.py` 维护（资源包 `P` + 映射 `M` 在脚本内，权威域名
  白名单 + 非权威链接 HTTP 校验）。资源链接是补充，不能替代正文里的知识整理。
- **清洗/重建工具**：`scripts/clean_local_traces.py all` 清除误搬运的本地痕迹；
  `scripts/add_public_resources.py` 补公开链接；两者都在正文整理之后按需跑。
- **已废弃工具（不要再跑）**：`scripts/sync_techs.py`、`scripts/techs.py`、
  `materials/techs/config.json`/`state.json`/`sync_index.json` 曾把本地原文/溯源字段
  写入公开内容，**现已停用**。若误跑导致本地痕迹回流，用
  `python3 scripts/clean_local_traces.py all` 清理，再跑 `sync.py` 重新生成站点。
- **校验发布前清洁度**（每次 sync 后必查）：
  `grep -rl '/Users/shengdaolin' site/content/ | wc -l` 必须为 0；
  `grep -rl 'source_file\|来自本地知识库' site/content/ | wc -l` 必须为 0。
- **推送节奏**：用户明确不要一次性全推——每天/每次推一点，长期过程；
  **commit/push 自动执行、无需人确认**（用户 2026-12-13 更新，见「网络与工具约束」节）。
- **Techs 台账保留**：`sources/techs.md`（信息源清单）与
  `materials/techs/skill_source_map.json`（技能↔文档语义映射）作为**离线参考数据**
  保留，但不再用于向公开站注入内容。Techs 目录只读扫描、永不修改。
- **四条通道，不得混放（2026-12-13 用户定）**：
  ① 课程原文 → 技能正文（`sources/content/skills/<id>.md`，1:1 照搬，保留公式 / 代码 / 表格 / 推导）；
  ② 面试题 → 面试导航（`sources/content/interview/`，只通过 `tags` 挂到技能点，**不把题目搬进技能正文**）；
  ③ 论文 → 论文导航（`sources/papers.md`）；④ 资源（文档 / 教程 / 博客 / 开源项目）→ 资源导航（`sources/resources.md`）。
- **技能点的提取与填充**：面试题、论文、博客、报告都可以用来**提取**技能点（颗粒度可大可小，以知识库里
  是否独立成章 / 成专题为准）。映射不上现有技能点就新建一个。新建后必须把正文填充完整：概念、公式、代码、
  流程图（mermaid）、表格，有条件时配图。正文内容要有依据：优先用本地课程原文；没有课程原文时依据权威来源
  （官方文档、原始论文）撰写，并联网核对——**引用的每个链接先访问验证，访问不到的不加**；引用的论文登记进
  `papers.md`，文档类来源登记进 `resources.md`。不写没有依据的内容。
- **执行清单（动手前必查）**：`materials/执行清单.md`（`python3 scripts/gen_execution_checklist.py` 生成）
  分四条通道登记每项的状态。**标「已完成」的不再执行；重跑只做校验式更新**（核对落点、补漏、纠错）或联网校正。
  每完成一批更新后重跑脚本刷新清单，再同步、构建、提交、推送。首页「最近更新 · 技能」区按更新时间自动展示，
  无需手动维护。
- **面试题映射**：按题目内容逐题判定落点（`python3 scripts/retag_interview.py`，先标题后正文，首个命中即落点），
  不按整套题库套默认标签。
- **Zone.Identifier**：Techs 里 Windows 下载标记文件（4158 个 0 字节垃圾）
  已于 2026-12-12 清理，备份在 `Techs_zoneid_backup_20261212/`。
- **Zone.Identifier**：Techs 里 Windows 下载标记文件（4158 个 0 字节垃圾）
  已于 2026-12-12 清理，备份在 `Techs_zoneid_backup_20261212/`。

## 现阶段定位：纯技能标签库

- 站点当前**只展示技能标签**（/skills 标签墙 2026-12-12 起按五级自底向上分层、
  层内按领域 → 子领域分组；标签带状态点与等级字标，无文章/文档正文；组合关系（subskills）在
  **/graph 技能关系图谱**页渲染——零依赖 canvas（主题 static/js/graph.js，
  数据由 layouts/graph/single.html 从 skilltree 生成 JSON 注入，注入顺序也按五级自底向上，
  同子领域内节点从入门排到资深）：
  节点 = 技能点（填充色 = 五级、外环 = 状态）、簇 = 领域 → 子领域、
  连线 = 体系父子关系（流光粒子）；支持拖拽/缩放/悬停/点击/等级与状态过滤。
  含入场散射、节点漂浮、已点亮呼吸光晕、领域环旋转等动效
  （prefers-reduced-motion 自动降级静态）。
  跨领域技能点会在其
  所属的每个领域分组下重复出现（如 点云 在 计算机视觉/感知/感知与表征 三组）
- 用户投喂的素材文档已归档在 `materials/skills/`（math / dl-math / ad-math /
  robot-math / robot-intro / ad-intro / algo 七篇），**不进 site/content/**；
  用户要求恢复某篇时整理成 `sources/content/skills/<id>.md` → sync 第六链
  自动发布 page bundle（文档页布局 skills/single.html、侧栏 sidebar.html 就绪）

### 素材投喂工作流（用户给大文档时，现阶段）

→ 由 `agents/skill-extractor/` 技能执行（判断/归类/入库/撰写全流程），要点：

1. **只提取技能点**：从素材提取原子技能点，**只收确定属于 8 大领域者**
   （人工智能/大小模型/自动驾驶/具身智能/物理 AI/AI Agent/工具平台/算法基础；模型名/数据集/公司/论文/
   纯物理学科不入库）→ 追加进 `sources/skills.md` 对应等级小节
   （父/子节点、所属子领域一并填写）→ 跑同步脚本
2. 技能体系与父子归属：在表格父/子节点列显式声明（Agent 提取时可预填，
   用户改表格随时调整）；页面暂不渲染组合
3. 素材原文不落盘 site/content/（避免出现"文章"），归档放 `materials/`
   （提取决策一并记录，参考 materials/embodied_ai_glossary.md 第三节格式）
4. `python3 scripts/sync.py && hugo -s site` 验证；标签墙自动刷新

### 未来恢复文档/文章时

- 技能点文档：`site/content/skills/<id>/index.md`（**page bundle，一个技能一个文件夹**，
  `cd site && hugo new skills/<id>/index.md` 从 archetypes/skills.md 生成骨架），
  front matter 含
  `skill_id`（=skilltree id）/`level`/`status`/`draft:false`；
  正文格式标准：章节化核心知识点（LaTeX 公式 `$…$`/`$$…$$`，KaTeX 已本地化）→
  每章验收自测 → 学习资源表 → 学习顺序表 → 跨领域交叉
- 论文解读进 research/，行业内容进 posts/

### 演进方向：论文自动补充

所有技能构成**技术知识图谱**；后续 Agent 自动检索论文/研究工作，
把新知识点作为图谱节点自动补充（新 [[skill]] + 文档 + 引用边）。

## 日常命令

```bash
python3 scripts/sync.py           # 三源表 → site/data/*.toml（改完源表必跑，含快照归档）
python3 scripts/sync.py --init-md # skills.md 损坏时从 toml 重建
hugo -s site                      # 构建到 site/public/，验证无报错
cd site && hugo server            # 本地预览（注意：页面在 /onepage-ai-agent/ 子路径下）
cd site && hugo new skills/<id>/index.md   # 从模板新建技能点文档（bundle）
cd site && hugo new posts/xx.md   # 从模板新建文章
```

本地预览访问 `http://localhost:1313/onepage-ai-agent/...`（与生产 baseURL 一致），
KaTeX 等静态资源按子路径服务。**不要给 server 传 --baseURL 覆盖**（模板热重建
后会被打回子路径，首页样式会白）。

## 约定（必须遵守）

1. **文章 front matter**：`title / date / description / categories / levels / topics / tags / series`，
   字段含义见 `site/archetypes/posts.md` 注释
2. **categories** 只能取 `site/data/skilltree.toml` 里的 domain name；
   **levels** 只能是 入门/基础/进阶/高阶/资深；
   **topics**（专题）只能是 前沿研究/工程优化/行业跟踪/面试题库，
   前沿研究的内容形式（总览/综述/论文解读）用 tags 表达
3. **技能点状态流转**：学习新技能点 → 落盘 skills 文档 → 把
   `sources/skills.md` 状态列改为 学习中/已点亮 → 跑 sync.py；
   新技能点先加进技能点源表，再被 学习序列/领域 引用（同步自动处理）
4. 正文中文、技术名词保留英文；站内链接用 `{{< relref "文件名" >}}`
5. 任何改动后必须 `hugo` 构建通过，再让用户在 `hugo server` 里过目
6. 不改 `baseURL` / GitHub 相关占位符（用户在外网推送时自行替换）

## 优先做的维护任务类型

- **构建技能点标签**（当前最高优先）：用户给素材/口述 → 提取原子技能点入图谱
  （用 `agents/skill-extractor/` 技能：判断 → 归类领域/子领域/体系 → 入库 → 按需撰写文档）
- **素材投喂处理**：用户给大文档 → 提取原子技能点 + 按需撰写技能点文档（见工作流）
- 更新技能树状态与统计
- 主题/样式的小步迭代（保持零外部依赖）
- 未来：检索论文 → research 板块论文解读 → 自动补充知识图谱节点；
  行业内容 → posts 博客

## 主题与界面机制（skillpath v3）

- **科幻风 + 多彩领域色**（用户 2026-11-24 定）：深空底 + 极光渐变背景、
  hero 星座动画（`static/js/fx.js`，canvas 零依赖）、渐变流光标题、
  数字滚动统计；八大领域各有主题色（数据驱动，领域表 color 列 → 内联 `--dcb`；
  人工智能=青 / 大小模型=紫 / 自动驾驶=橙 / 具身智能=绿 / 物理 AI=亮紫 /
  AI Agent=粉 / 工具平台=黄 / 算法基础=蓝），
  用于 首页 A 轨领域卡、矩阵行、标签墙分组、图谱节点等
- **界面中英切换**（用户 2026-11-24 要求，chrome 层双语）：
  `static/js/lang.js` + 模板 `data-i18n` 属性（属性值 = 中文原文即键）。
  **只切界面 chrome（菜单/标签/提示），正文与技能数据保持中文**。
  新增界面文案时：模板元素加 `data-i18n`，lang.js 的 EN 词典补一条
  （中文原文 → 英文）；漏词典则该元素保持中文，不会报错。
  语言存 localStorage('lang')，默认 zh；切语言会广播 `langchange` 事件，
  graph.js 的 tooltip 会跟随切语言
- **全站交互组件（2026-11-26 用户改版七件套落地）**：
  - 太阳/月亮亮暗：header 按钮（localStorage 'theme'，内联防闪烁脚本，
    切换广播 `themechange`，mermaid 跟随重渲染）；**绑定用 id
    `theme-toggle`**——querySelector('.theme-toggle') 会误中 lang-toggle
    复合类名（历史 bug 教训）
  - GitHub Star / 赞助胶囊（header `.hd-link`）：star 用 hugo.toml
    [params] github（octicon 内联 SVG，不显示数字）；赞助 = [params]
    sponsorUrl **有值直接外链；为空渲染按钮 → 点击弹双收款码浮层**
    （微信/支付宝双码：site/static/img/sponsor-wechatpay.png +
    sponsor-alipay.jpeg；根目录 assets/wechatpay.jpeg / alipay.jpeg
    为原始投喂留档，微信那张实为 PNG 故站内改名 .png；site.js 弹层
    开合/Esc/背板点击）
  - **页头双语零跳变**：lang.js 启动时 reserveWidths() 量每项两种语言
    文字 max 宽写 minWidth（导航 a/风格钮/赞助胶囊），中英切换横向布局
    不重排；lang.js 里 textContent 替换法勿用于含子元素按钮（svg 会被
    清掉），等宽量取只动纯文本节点
  - `static/js/site.js` 模块：①悬浮回顶 backtop（滚出 600px 显现，
    smooth 回顶）②文末红心点赞（localStorage 键 like-counts/liked-pages，
    data-like-key=RelPermalink）③赞助双收款码弹层开关 ④页脚**全站**
    访客/浏览（2026-11-27 改不蒜子 → **2026-12-12 改 Vercount**：
    footer.html 引入 `https://events.vercount.one/js`，因不蒜子官方
    `busuanzi.ibruce.info/busuanzi` 接口长期 502 取不到数；Vercount 完全
    兼容原元素 id `busuanzi_value_site_uv` / `site_pv`，首次访问自动迁移
    旧数据，勿回退 busuanzi 脚本。旧 localStorage 本地计数已移除，页脚
    文案「站点统计 / 全站访客累计」）⑤页头 GitHub Star 数字（site.js
    模块⑥：GitHub REST API `/repos/{owner}/{repo}` 取 stargazers_count，
    header.html 的 `#hd-star-count` data-repo 传仓库地址，30 分钟缓存键
    `gh-stars-*`，失败静默降级只留 "Star" 文字，CSS `.show` 控制显隐）
  - 文末反馈模块 partials/feedback.html：四入口 = GitHub Issues（报告
    错误/修改建议/推荐论文 三模板 + query 预填【标题】与本页回链及分节
    骨架；[params.feedback] 配模板文件名，仓库上线后建
    .github/ISSUE_TEMPLATE/，占位期 GitHub 自动回退普通表单不 404）+
    参与讨论 → /discussions；插入 4 个 single 模板文末；**partial 上下文
    坑：`{{ with .Site.Params.github }}` 内 `.` 变字符串，页面变量
    （Permalink/LinkTitle）须在 with 外预计算**
- 动画均有 `prefers-reduced-motion` 降级；无外部 JS/CSS 依赖

## 不要做（现阶段特别强调）

- **不要生成文章**（用户两次强调）：posts/research 的文章一律等真实素材
  （论文/行业动态/用户口述）再写，不要编造占位文章——种子文章已于 2026-11-24 清空
- 不要 push、不要 git 操作（用户明确：内网无法提交）
- 不要引入 CDN 字体/JS 等外部依赖（内网预览会挂）
- 不要大改主题结构，除非用户要求
