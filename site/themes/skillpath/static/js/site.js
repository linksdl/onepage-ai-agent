/* ============================================================
   skillpath v3 —— 全站交互件（2026-11-26 改版新增）
   ① backtop：悬浮回顶（滚出 600px 显现，smooth 回顶）
   ② likes：文末红心点赞（每文章独立计数，localStorage 本浏览器计数）
   ③ sponsor：页头赞助 → 二维码弹层（sponsorUrl 为空时；图片缺失自动
     降级提示文案，投图 site/static/img/sponsor-qr.png 即显示）
   ④ visitor-stats：页脚总访客/总浏览（UV = 首访 UUID 标记，恒为 1 个
     本浏览器访客；PV = 每次页面加载累加；纯静态站无后端，语义诚实）
   ⑤ nav-edge：主导航溢出态（2026-11-26 菜单 10 项 + 等宽格子后，EN 或
     窄窗口下 nav 内容超宽）——右缘渐隐 mask 提示可滑（滑到底自动摘除），
     悬停导航时滚轮纵向转横向滚动
   各模块对缺失元素自带空值守卫；storage 键英文原生命名。
   ============================================================ */
(function () {
  "use strict";

  function readJSON(key, fallback) {
    try {
      var raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch (e) { return fallback; }
  }
  function writeJSON(key, val) {
    try { localStorage.setItem(key, JSON.stringify(val)); } catch (e) {}
  }

  function ready(fn) {
    if (document.readyState !== "loading") fn();
    else document.addEventListener("DOMContentLoaded", fn);
  }

  ready(function () {
    /* ---------- ① backtop ---------- */
    var top = document.getElementById("backtop");
    if (top) {
      var tick = function () { top.classList.toggle("show", window.scrollY > 600); };
      window.addEventListener("scroll", tick, { passive: true });
      tick();
      top.addEventListener("click", function () {
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    }

    /* ---------- ② likes（反馈模块 partial 注入按钮） ---------- */
    var likeBtn = document.querySelector(".like-btn");
    if (likeBtn) {
      var key = likeBtn.getAttribute("data-like-key");
      var counts = readJSON("like-counts", {});
      var liked = readJSON("liked-pages", {});
      var countEl = likeBtn.querySelector(".like-count");
      function render() {
        if (countEl) countEl.textContent = String(counts[key] || 0);
        likeBtn.classList.toggle("liked", !!liked[key]);
        likeBtn.setAttribute("aria-pressed", liked[key] ? "true" : "false");
      }
      likeBtn.addEventListener("click", function () {
        if (liked[key]) { delete liked[key]; counts[key] = Math.max(0, (counts[key] || 0) - 1); }
        else { liked[key] = 1; counts[key] = (counts[key] || 0) + 1; }
        writeJSON("like-counts", counts);
        writeJSON("liked-pages", liked);
        render();
      });
      render();
    }

    /* ---------- ③ 赞赏二维码弹层（页头赞助按钮，sponsorUrl 为空时渲染） ---------- */
    var spBtn = document.getElementById("sponsor-btn");
    var spPop = document.getElementById("sponsor-pop");
    if (spBtn && spPop) {
      var spClose = document.getElementById("sponsor-close");
      function spToggle(show) { spPop.hidden = !show; }
      spBtn.addEventListener("click", function () { spToggle(true); });
      spClose.addEventListener("click", function () { spToggle(false); });
      spPop.addEventListener("click", function (e) { if (e.target === spPop) spToggle(false); });
      document.addEventListener("keydown", function (e) { if (e.key === "Escape" && !spPop.hidden) spToggle(false); });
      var qr = document.getElementById("sponsor-qr");
      if (qr) {
        qr.addEventListener("error", function () { qr.classList.add("fallback"); });
        if (qr.complete && qr.naturalWidth === 0) qr.classList.add("fallback");
      }
    }

    /* ---------- ④ visitor-stats（页脚 footer-stats） ---------- */
    var uvEl = document.getElementById("stat-uv");
    var pvEl = document.getElementById("stat-pv");
    if (uvEl || pvEl) {
      var id = null;
      try { id = localStorage.getItem("visitor-id"); } catch (e) {}
      if (!id) {
        id = (window.crypto && crypto.randomUUID)
          ? crypto.randomUUID()
          : "u-" + Date.now() + "-" + Math.random().toString(36).slice(2, 10);
        try { localStorage.setItem("visitor-id", id); } catch (e) {}
      }
      var views = 0;
      try { views = parseInt(localStorage.getItem("page-views") || "0", 10) || 0; } catch (e) {}
      views++;
      try { localStorage.setItem("page-views", String(views)); } catch (e) {}
      /* 本地语义：本浏览器 = 1 位访客（诚实计数，靠页脚标注说明） */
      if (uvEl) uvEl.textContent = "1";
      if (pvEl) pvEl.textContent = String(views);
    }

    /* ---------- ⑤ nav-edge：主导航溢出渐隐提示 + 滚轮横向转发 ---------- */
    var nav = document.querySelector(".site-nav");
    if (nav) {
      var updateEdge = function () {
        var over = nav.scrollWidth - nav.clientWidth > 1;
        var atEnd = nav.scrollLeft + nav.clientWidth >= nav.scrollWidth - 1;
        nav.classList.toggle("nav-edge", over && !atEnd);
      };
      updateEdge();
      nav.addEventListener("scroll", updateEdge, { passive: true });
      window.addEventListener("resize", updateEdge);
      /* 导航悬停时滚轮纵向转横向（纯横向可滑时才拦截） */
      nav.addEventListener("wheel", function (e) {
        if (nav.scrollWidth <= nav.clientWidth) return;
        if (Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
        nav.scrollLeft += e.deltaY;
        e.preventDefault();
      }, { passive: false });
      /* 语言切换后 nav 宽度变化，重新判定溢出态。注意：页头元素文字替换
         走 90ms 淡换（lang.js i18n-fade），langchange 触发时文字尚未换宽——
         必须在淡换完成后再判（120ms/280ms 双档兜底） */
      document.documentElement.addEventListener("langchange", function () {
        setTimeout(updateEdge, 120);
        setTimeout(updateEdge, 280);
      });
    }
  });
})();
