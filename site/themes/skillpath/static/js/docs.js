/* ============================================================
   skillpath v3 —— 知识库文档页交互
   1. 左侧导航收起/展开（localStorage 持久化）
   1b. 侧栏「本文目录」折叠/展开（localStorage 记忆开合）
   2. 阅读进度条（视口顶部 scaleX）
   3. 章节目录滚动高亮（当前阅读小节）
   4. 正文章节折叠：h2 分段包 .ch-sec，点击标题开合；锚点进入
      折叠段自动展开（hashchange + 初始）
   ============================================================ */
(function () {
  "use strict";

  /* ---------- 1. 侧栏收起 / 展开 ---------- */
  var layout = document.getElementById("docs-layout");
  if (layout) {
    var KEY = "sb-fold";
    try {
      if (localStorage.getItem(KEY) === "1") layout.classList.add("sb-fold");
    } catch (e) {}

    var foldBtn = document.getElementById("sb-fold");
    var restoreBtn = document.getElementById("sb-restore");
    function setFold(on) {
      layout.classList.toggle("sb-fold", on);
      try { localStorage.setItem(KEY, on ? "1" : "0"); } catch (e) {}
    }
    if (foldBtn) foldBtn.addEventListener("click", function () { setFold(true); });
    if (restoreBtn) restoreBtn.addEventListener("click", function () { setFold(false); restoreBtn.blur(); });
  }

  /* ---------- 1b. 侧栏「本文目录」折叠/展开（localStorage 记忆开合） ---------- */
  var toc = document.getElementById("sb-toc");
  if (toc) {
    var TKEY = "sb-toc-fold";
    try { if (localStorage.getItem(TKEY) === "1") toc.open = false; } catch (e) {}
    toc.addEventListener("toggle", function () {
      try { localStorage.setItem(TKEY, toc.open ? "0" : "1"); } catch (e) {}
    });
  }

  /* ---------- 2. 阅读进度条 ---------- */
  var bar = document.getElementById("read-bar");
  var article = document.querySelector(".doc-content");
  if (bar && article) {
    var tick = function () {
      var r = article.getBoundingClientRect();
      var total = r.height - window.innerHeight;
      var done = total > 0 ? Math.min(Math.max(-r.top, 0), total) : (r.top < 0 ? 1 : 0);
      bar.style.transform = "scaleX(" + (total > 0 ? done / total : done) + ")";
    };
    window.addEventListener("scroll", tick, { passive: true });
    window.addEventListener("resize", tick);
    tick();
  }

  /* ---------- 3. 章节目录滚动高亮 ---------- */
  var heads = Array.prototype.slice.call(
    document.querySelectorAll(".doc-body h2[id], .doc-body h3[id]")
  );
  var links = Array.prototype.slice.call(
    document.querySelectorAll(".sb-toc a, .doc-toc-inline a")
  );
  if (heads.length && links.length) {
    var byId = {};
    links.forEach(function (a) {
      var h = (a.getAttribute("href") || "").replace(/^#/, "");
      if (h) byId[h] = a;
    });
    var current = null;
    function pick() {
      var line = window.innerHeight * 0.28;
      var active = null;
      for (var i = 0; i < heads.length; i++) {
        if (heads[i].getBoundingClientRect().top <= line) active = heads[i].id;
        else break;
      }
      if (active !== current) {
        current = active;
        links.forEach(function (a) { a.classList.remove("on"); });
        if (active && byId[active]) byId[active].classList.add("on");
      }
    }
    window.addEventListener("scroll", pick, { passive: true });
    pick();
  }

  /* ---------- 3b. 目录层级折叠：有子级的条目（h2）可收起其 h3 子级；
         行格式与左侧技能导航统一（.toc-row + .toc-fold 箭头）。 ---------- */
  var tocNavs = Array.prototype.slice.call(
    document.querySelectorAll(".sb-toc nav, .doc-toc-inline nav, .post > .toc nav")
  );
  tocNavs.forEach(function (nav) {
    Array.prototype.slice.call(nav.querySelectorAll("li")).forEach(function (li) {
      var ul = li.querySelector(":scope > ul");
      var a = li.querySelector(":scope > a");
      if (!ul || !a) return;
      var btn = document.createElement("span");
      btn.className = "toc-fold";
      btn.textContent = "▸";
      var row = document.createElement("span");
      row.className = "toc-row";
      li.insertBefore(row, a);
      row.appendChild(btn);
      row.appendChild(a);
      li.classList.add("toc-node");
      btn.addEventListener("click", function (e) {
        e.stopPropagation();
        li.classList.toggle("toc-folded");
      });
    });
  });
  /* 锚点跳转：自动展开目标所属的已折叠目录分支 */
  function unfoldTocByHash() {
    var id = (location.hash || "").slice(1);
    if (!id) return;
    var link = document.querySelector(
      '.sb-toc a[href="#' + id + '"], .doc-toc-inline a[href="#' + id + '"]'
    );
    if (!link) return;
    var li = link.closest("li");
    while (li) {
      li.classList.remove("toc-folded");
      li = li.parentElement ? li.parentElement.closest("li") : null;
    }
  }
  window.addEventListener("hashchange", unfoldTocByHash);
  unfoldTocByHash();

  /* ---------- 4. 正文章节折叠（h2 分段 wrap 成 .ch-sec，点击标题开合） ---------- */
  var chHost = document.body.classList.contains("is-article")
    ? document.querySelector(".post-content")
    : null;
  if (chHost) {
    var h2s = Array.prototype.slice.call(chHost.querySelectorAll("h2[id]"));
    h2s.forEach(function (h2) {
      /* 收集 h2 后直到下一个 h2 的同级节点，包进 section */
      var nodes = [];
      var n = h2.nextElementSibling;
      while (n && n.tagName !== "H2") { nodes.push(n); n = n.nextElementSibling; }
      var sec = document.createElement("section");
      sec.className = "ch-sec";
      h2.parentNode.insertBefore(sec, h2);
      sec.appendChild(h2);
      nodes.forEach(function (nd) { sec.appendChild(nd); });
      h2.classList.add("ch-head");
      h2.addEventListener("click", function () {
        sec.classList.toggle("folded");
      });
    });
    /* 目录/外链锚点跳进折叠章节时自动展开 */
    function unfoldByHash() {
      var id = (location.hash || "").slice(1);
      if (!id) return;
      var el = document.getElementById(id);
      if (el && el.closest) {
        var sec = el.closest(".ch-sec");
        if (sec) sec.classList.remove("folded");
      }
    }
    window.addEventListener("hashchange", unfoldByHash);
    unfoldByHash();
  }
})();
