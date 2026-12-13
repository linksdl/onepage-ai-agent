/* ============================================================
   skillpath v3 —— 界面中/英切换（chrome 层双语）
   用法：模板给纯文本元素加 data-i18n 属性（文本本身即中文键），
   本脚本按词典替换/还原；内容正文与技能数据保持中文。
   持久化 localStorage('lang')，默认 zh。
   ============================================================ */
(function () {
  "use strict";

  var EN = {
    /* 导航与通用 */
    "首页": "Home", "技能": "Skills", "图谱": "Graph", "研究": "Research",
    "论文": "Papers", "资源": "Resources", "博客": "Blog", "精读文章": "Deep Reads",
    "面试": "Interview", "关于": "About",
    /* 等级 / 状态 */
    "入门": "Entry", "基础": "Basic", "进阶": "Advanced", "高阶": "Expert", "资深": "Master",
    "已点亮": "Mastered", "学习中": "Learning", "待攻克": "Planned",
    /* hero 系统面板 */
    "知识图谱节点": "Graph Nodes", "子领域簇": "Subdomain Clusters", "领域": "Domains",
    "体系连线": "Composite Edges", "已点亮 / 学习中": "Mastered / Learning",
    "点亮进度": "Light-up Progress",
    /* 统计 */
    "个领域": "Domains", "个子领域": "Subdomains", "个技能点": "Skill Points",
    /* 首页区块 */
    "学习路线": "Learning Tracks",
    /* 技能库视图切换 */
    "按教材": "By Textbook",
    "按教材的章节顺序映射技能点——每章按课程教学先后排列，点技能进入讲解文档。章节结构系统化整理自课程目录，沿一本教材从入门走到应用。":
      "Skills mapped in textbook chapter order — each chapter follows the course's teaching sequence; click a skill to open its doc. Chapter structure is systematized from course tables of contents.",
    "按领域": "By Domain", "由浅到深": "Beginner → Advanced",
    "技能点亮矩阵": "Skill Matrix",
    "技能关系图谱": "Skill Graph", "研究 · 博客": "Research · Blog",
    "技能库导航": "Skill Library", "// 领域": "// Domains",
    /* 首页：薪资 · 技能 · 水平模块 */
    "薪资 · 技能 · 水平": "Salary · Skills · Levels",
    "技能水平 · 五级分布": "Skill Levels · Five-Tier Distribution",
    "薪资 × 技能栈 关系图": "Salary × Skill-Stack Chart",
    "在岗位表（sources/positions.md）补「参考年薪（万）」列——取招聘平台 / JD 的真实参考区间，sync 后此处自动生成：每岗位一个点，横轴 = 技能栈规模，纵轴 = 参考年薪，颜色按领域。数据未投喂前不展示任何臆测数字。":
      "Add the \"Ref. salary (10k)\" column in sources/positions.md — real ranges from job platforms / JDs. After sync this chart fills in automatically: one dot per position, x = skill-stack size, y = ref. salary, color by domain. No fabricated numbers before data is fed.",
    "岗位": "Positions", " 个已登记": " registered", "薪资样本": "Salary samples",
    "读图：一个点 = 一个岗位——越靠右，JD 要求的技能点越多；越靠上，参考年薪越高；颜色 = 领域，绿环 = 该岗位技能栈里已有你点亮的点（悬停看详情）。右栏 = 技能库五级水平现状。":
      "How to read: one dot = one position — further right = more skill points the JD demands; higher up = higher ref. salary; color = domain, green ring = some of its stack you've already mastered (hover for detail). Right panel = your skill-library levels.",
    "JD 要求的技能点数 →": "Skill points the JD demands →",
    "参考年薪中值（万）↑": "Ref. salary mid (10k CNY) ↑",
    "—— 数据源：技能库": "—— Source: skill library",
    "点实时统计，五级即技能水平维度": " points, live stats — the five tiers are the skill-level dimension",
    /* 学习路线（三轨） */
    "A · 技能领域路线": "A · By Skill Domain",
    "B · 等级进阶路线": "B · By Skill Level",
    "C · 岗位需求路线": "C · By Job Requirements",
    "// 八大领域逐域攻克——领域内技能点成体系": "// Eight domains in turn — each domain is a coherent system",
    "// 自底向上：入门夯基 → 资深封顶": "// Bottom-up: Entry foundations → Master capstone",
    "// 已投喂 JD 的真实技能栈——按目标岗位直取技能包": "// Real skill stacks from fed JDs — grab the exact stack of a target role",
    "原子级知识点": "Atomic knowledge", "基础技能": "Basic skills",
    "主流方法与框架": "Mainstream methods & frameworks",
    "前沿方向与深度原理": "Frontier topics & deep theory",
    "体系性决策与架构": "System-level decisions & architecture",
    "三种切入方式：按技能领域逐域攻克、按等级自底向上，或按目标岗位的真实技能栈直取技能包。":
      "Three ways in: by skill domain, level by level, or straight to the real stack of a target role.",
    "岗位 JD 投喂后（agents/jd-extractor），此处按岗位生成真实技能包卡：技能栈 chips + 点亮进度。":
      "Once job JDs are fed (agents/jd-extractor), a skill-pack card per position appears here: stack chips + mastery progress.",
    "其余": "The other",
    "个岗位未投喂 JD——粘贴 JD 即自动生成技能包卡":
      "positions await JDs — paste one and its skill-pack card appears automatically",
    /* C 轨卡交互 + /positions 岗位导航页 */
    "悬停展开": "hover to expand",
    "已投喂": "fed",
    "个岗位，本栏展示前 8": "positions fed — first 8 shown here",
    "岗位导航 · 全部": "Position Hub · All",
    "个岗位 →": "positions →",
    "个岗位": "positions",
    "已投喂 JD": "JD-fed",
    "未投喂 JD": "no JD fed yet",
    /* 提示与说明 */
    "每格是一个技术点：学完一个，点亮一格。悬停查看名称，点击进入对应技能文档。":
      "Each cell is a skill: light one up when mastered. Hover for name, click for doc.",
    "—— 全部基本技能点与组合关系见": "—— All skill points and relations in the ",
    "打开技能图谱 →": "Open Skill Graph →",
    "查看研究 →": "Research →", "查看博客 →": "Blog →",
    /* 研究页 */
    "个研究方向": "Directions", "篇文献": "Notes", "累计分钟": "Total Minutes",
    "折合小时": "Hours", "篇": "notes", "分钟": "min",
    "综述": "Survey", "精读": "Deep Read", "指南": "Guide", "笔记": "Note",
    "← 全部方向": "← All Directions", "解读 ↗": "Notes ↗",
    "文献学习清单已上线：按研究方向跟踪综述与论文精读（日期 · 时长留痕）——":
      "The literature log is live: surveys & paper notes tracked by direction (date · duration) — ",
    "个方向": "directions", "行业博文（博客）待素材落地。": "Blog posts await real materials.",
    /* 论文页 */
    "篇论文": "Papers", "篇有代码/主页": "With Code / Homepage", "最新收录": "Latest Added",
    "研究 · 论文 · 博客": "Research · Papers · Blog", "查看论文 →": "Papers →",
    /* 资源页 */
    "条资源": "Resources", "个类型": "Types", "篇论文联动": "Papers Linked",
    "个技能关联": "Skills Linked", "条": "items",
    "博客": "Blogs", "学术": "Academic", "专栏": "Columns", "公号": "WeChat",
    "视频": "Videos", "开源项目": "Open Source", "文档": "Docs", "社区": "Community",
    "课程": "Courses",
    /* 内容库版本条 / 技能页参考资源 */
    "内容源": "Source", "改源头 → sync.py → 自动重新发布与快照":
      "Edit source → sync.py → auto republish & snapshot",
    "参考资源": "Related Resources",
    "聚合自论文台账": "aggregated from the papers ledger",
    "技能库": "skill library", "技能点知识库": "skill knowledge base", "技能图谱": "Skill Graph",
    "个技能标签": "Skill Tags",
    "论文解读（研究）与行业博文（博客）将陆续由 Agent 维护上线——当前阶段专注构建":
      "Paper notes (Research) and industry posts (Blog) will be maintained by the Agent soon — current focus: building the ",
    "—— 从入门到资深自底向上排列，层内按领域 → 子领域分组；标签尾字「门/基/进/高/资」= 等级；点击标签进入技能点。":
      "—— Bottom-up from Entry to Master; within each level, grouped by domain → subdomain. Tag suffix marks the level; click a tag to open its skill doc.",
    "技能间的组合与跨领域关系见": "Cross-domain and composite relations in the ",
    /* 技能页 */
    "// 相关笔记": "// Related Notes",
    "← 上一技术点": "← Prev Skill", "下一技术点 →": "Next Skill →",
    "« 收起": "« Hide", "» 展开导航": "» Show Nav",
    "本文目录": "On This Page",
    /* 论文精读页（paper-notes） */
    "论文速览": "Paper at a Glance", "// 导航": "// Navigation",
    "简写": "Abbr.", "标题（中）": "Title (ZH)", "标题（英）": "Title (EN)",
    "作者": "Authors", "机构": "Affiliations", "日期 · 来源": "Date · Source",
    "论文原文 ↗": "Paper ↗", "项目主页 ↗": "Project ↗", "代码 ↗": "Code ↗",
    "研究领域": "Research Areas", "关联技能": "Related Skills",
    "技术概念": "Tech Concepts", "相关论文": "Related Papers",
    "暂无同标签论文": "No papers share a tag yet",
    /* 全站排版风格切换（hud/纸墨/终端/素白）+ 页头胶囊 */
    "排版风格": "Layout", "纸墨": "Paper", "终端": "Terminal", "素白": "Plain",
    "赞助": "Sponsor",
    /* 赞赏二维码弹层 */
    "赞赏支持": "Support This Site",
    "微信支付": "WeChat Pay", "支付宝": "Alipay",
    "扫码赞赏 · 支持本站持续维护": "Scan to sponsor · keep this site running",
    /* 文末反馈模块 */
    "// 反馈": "// Feedback", "报告错误": "Report a Bug",
    "修改建议": "Suggest an Edit", "参与讨论": "Join Discussion",
    "推荐论文": "Recommend a Paper", "点赞": "Like",
    "（全站访客累计）": "(site-wide cumulative)",
    /* 回顶 + 页脚全站统计（不蒜子） */
    "回到顶部": "Back to Top", "站点统计": "Site Stats",
    "访客": "Visitors", "浏览": "Views",
    /* 图谱页控件 */
    "等级": "Level", "进度": "Status",
    "≡ 父子连线": "≡ Edges", "重置视图": "Reset View",
    "// 拖拽平移 · 滚轮缩放 · 悬停高亮连线 · 点击技能进文档 / 点领域名或胶囊飞入分区 · 双击空白复位":
      "// Drag to pan · Scroll to zoom · Hover to highlight edges · Click a chip to open doc / Click domain name or pill to fly in · Double-click blank to reset",
    /* footer */
    "GitHub 仓库": "GitHub Repo", "主题": "theme",
    "本站 99.99% 内容由 AI Agent 维护": "99.99% of content is maintained by an AI Agent"
  };

  var lang = "zh";
  try { lang = localStorage.getItem("lang") || "zh"; } catch (e) {}
  if (lang !== "zh" && lang !== "en") lang = "zh";

  function collect() {
    var els = document.querySelectorAll("[data-i18n]");
    els.forEach(function (el) {
      if (el.dataset.i18nOrig === undefined) {
        el.dataset.i18nOrig = el.textContent;
      }
    });
    return els;
  }

  var swapSeq = 0; /* 淡换排程序号：连点切换时旧排程作废，防竞态闪字 */
  var firstApply = true; /* 首次（页面加载）直接替换不淡换：非交互场景 */

  function apply() {
    var els = collect();
    swapSeq++;
    var stale = document.querySelectorAll(".i18n-fade");
    Array.prototype.forEach.call(stale, function (e) { e.classList.remove("i18n-fade"); });
    document.documentElement.setAttribute("lang", lang === "en" ? "en" : "zh-CN");
    var interactive = !firstApply;
    firstApply = false;
    Array.prototype.forEach.call(els, function (el) {
      var t = lang === "en" ? EN[el.dataset.i18nOrig] : el.dataset.i18nOrig;
      if (t === undefined || el.textContent === t) return;
      /* 页头组件（导航/风格钮/赞助）淡换：90ms 淡出 → 换字 → 淡入，
         弱化双语内容宽度突变的"拉伸"观感；其余区块直接替换 */
      if (interactive && el.closest(".site-header")) {
        el.classList.add("i18n-fade");
        var my = swapSeq;
        setTimeout(function () {
          if (my !== swapSeq) return; /* 已有更新的 apply 接管 */
          el.textContent = t;
          el.classList.remove("i18n-fade");
        }, 90);
      } else {
        el.textContent = t;
      }
    });
    var btn = document.getElementById("lang-toggle");
    if (btn) {
      var lb = btn.querySelector(".lang-label");
      if (lb) lb.textContent = lang === "en" ? "中" : "EN";
    }
    /* 通知其他组件（图谱 tooltip 等）语言已变 */
    document.documentElement.dispatchEvent(new CustomEvent("langchange", { detail: { lang: lang } }));
  }

  /* 页头双语等宽格子：量每项两种语言文字的最大宽锁定 min-width，
     中英切换时横向布局零重排（宽度跳变根治） */
  /* 页头组件锁宽（2026-11-26 改版）：导航项不再逐项锁 min-width——
     等宽改由 CSS flex 平分（.site-nav a { flex: 1 1 0 }）承担，
     语言切换宽度差交给 nav overflow-x 滑动（site.js 检测 .nav-edge 渐隐提示）；
     风格切换器已是固定尺寸色点，无需锁宽。赞助胶囊与语言按钮 label 仍锁。 */
  function reserveWidths() {
    document.querySelectorAll(".hd-sponsor").forEach(function (a) {
      var sp = a.querySelector("[data-i18n]");
      if (!sp || !EN[sp.textContent]) return;
      var w0 = a.getBoundingClientRect().width;
      var orig = sp.textContent;
      sp.textContent = EN[orig];
      var w1 = a.getBoundingClientRect().width;
      sp.textContent = orig;
      a.style.minWidth = Math.ceil(Math.max(w0, w1)) + "px";
    });
    /* 语言按钮 label（EN ↔ 中）也锁宽：CJK fallback 字形 advance 不精确
       1em 时的残余 1px 抖动兜底 */
    var lb = document.querySelector("#lang-toggle .lang-label");
    if (lb) {
      var cur = lb.textContent;
      lb.textContent = "中";
      var wC = lb.getBoundingClientRect().width;
      lb.textContent = "EN";
      var wE = lb.getBoundingClientRect().width;
      lb.textContent = cur;
      lb.style.display = "inline-block";
      lb.style.textAlign = "center";
      lb.style.minWidth = Math.ceil(Math.max(wC, wE)) + "px";
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    apply();
    reserveWidths();
    var btn = document.getElementById("lang-toggle");
    if (btn) {
      btn.addEventListener("click", function () {
        lang = lang === "zh" ? "en" : "zh";
        try { localStorage.setItem("lang", lang); } catch (e) {}
        apply();
      });
    }
    document.documentElement.addEventListener("langchange", function (e) {
      fillTitleSlot(e.detail.lang);
    });
    fillTitleSlot(lang);
  });

  /* 站名趣词占位：「一个{}算法工程师的觉悟」——每次刷新随机换词，
     切语言同梗换语（索引对齐，中英同一梗）。
     展示位：首页 hero 大标题 + 页脚站名（页头保持纯 logo，勿加回）。
     词表 10 个、全部四字（用户 2026-11-26 定，含三个领域词） */
  var TITLE_SLOTS = [
    ["具身智能", "Embodied-AI"],
    ["人工智能", "AGI-Adjacent"],
    ["自动驾驶", "Auto-Pilot"],
    ["摸鱼选手", "Fish-Slacker"],
    ["熬夜调参", "Night-Tuner"],
    ["仿真翻车", "Sim-Crasher"],
    ["显卡贫穷", "GPU-Poor"],
    ["头发告急", "Hair-Crisis"],
    ["咖啡续命", "Coffee-Driven"],
    ["梯度下降", "Descending"]
  ];
  var slotIdx = Math.floor(Math.random() * TITLE_SLOTS.length);
  var rawTitle = null;

  function fillTitleSlot(cur) {
    var pair = TITLE_SLOTS[slotIdx];
    if (!pair) return;
    var word = cur === "en" ? pair[1] : pair[0];
    document.querySelectorAll(".fun-slot").forEach(function (el) {
      el.textContent = word;
      el.title = "本词每次刷新随机轮换，共 " + TITLE_SLOTS.length + " 梗";
    });
    /* 浏览器标签页标题同步趣词（首次存原始 title，定点替换「具身智能」；
       原静态 title 供 SEO 首抓） */
    if (rawTitle === null) rawTitle = document.title;
    if (rawTitle.indexOf("具身智能") !== -1) {
      document.title = rawTitle.replace("具身智能", "{" + word + "}");
    }
  }
})();
