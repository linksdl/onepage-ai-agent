/* ============================================================
   skillpath —— 面试题库左侧导航交互（渐进增强，元素缺失即空守卫）
   1. 岗位标签切换（VLA / 具身）
   2. 题目搜索：按题号/关键词过滤，自动展开命中章节
   3. 当前题滚动进可视区（首屏定位）
   ============================================================ */
(function () {
  "use strict";

  var root = document.querySelector(".ib-sidebar");
  if (!root) return;

  /* ---------- 1. 岗位切换 ---------- */
  var tabs = Array.prototype.slice.call(root.querySelectorAll(".ib-job-tab"));
  var panes = Array.prototype.slice.call(root.querySelectorAll(".ib-job-pane"));
  tabs.forEach(function (tab) {
    tab.addEventListener("click", function () {
      var pos = tab.getAttribute("data-pos");
      tabs.forEach(function (t) { t.classList.toggle("on", t === tab); });
      panes.forEach(function (p) {
        p.classList.toggle("on", p.getAttribute("data-pos") === pos);
      });
      try { localStorage.setItem("ib-pos", pos); } catch (e) {}
    });
  });
  /* 记住上次岗位（无当前高亮题时才恢复，避免覆盖本机所在岗位） */
  if (!root.querySelector(".ib-q.active")) {
    try {
      var saved = localStorage.getItem("ib-pos");
      if (saved !== null) {
        var t = root.querySelector('.ib-job-tab[data-pos="' + saved + '"]');
        if (t) t.click();
      }
    } catch (e) {}
  }

  /* ---------- 2. 搜索过滤 ---------- */
  var search = document.getElementById("ib-search");
  if (search) {
    search.addEventListener("input", function () {
      var kw = search.value.trim().toLowerCase();
      panes.forEach(function (pane) {
        var shownInPane = 0;
        Array.prototype.slice.call(pane.querySelectorAll(".ib-chapter")).forEach(function (ch) {
          var hit = 0;
          Array.prototype.slice.call(ch.querySelectorAll(".ib-q")).forEach(function (a) {
            var text = (a.textContent || "").toLowerCase();
            var ok = !kw || text.indexOf(kw) !== -1;
            a.style.display = ok ? "" : "none";
            if (ok) hit++;
          });
          ch.style.display = hit ? "" : "none";
          if (kw && hit) ch.open = true;
          shownInPane += hit;
        });
        pane.classList.toggle("ib-nohit", kw && shownInPane === 0);
      });
    });
    /* Esc 清空搜索 */
    search.addEventListener("keydown", function (e) {
      if (e.key === "Escape") { search.value = ""; search.dispatchEvent(new Event("input")); }
    });
  }

  /* ---------- 3. 当前题滚入侧栏可视区 ---------- */
  var active = root.querySelector(".ib-q.active");
  if (active && root.scrollTo) {
    try {
      var top = active.offsetTop - root.clientHeight / 2;
      root.scrollTo({ top: Math.max(0, top), behavior: "auto" });
    } catch (e) {}
  }
})();
