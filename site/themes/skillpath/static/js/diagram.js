/* ============================================================
   skillpath v3 —— 流程图渲染（mermaid 9 UMD，本地 vendor 零外联）
   模板检测正文含 ```mermaid 块才加载本脚本 + vendor/mermaid.min.js。
   主题随风格+亮暗正交联动：paper/plain → neutral；hud/terminal 跟随
   data-theme（暗 → dark、亮 → neutral）；docstylechange /
   themechange 时重渲染。渲染失败/未就绪则保持源码展示（渐进增强）。
   ============================================================ */
(function () {
  "use strict";

  function pickTheme() {
    var ds = document.documentElement.getAttribute("data-docstyle");
    if (ds === "paper" || ds === "plain") return "neutral";
    return document.documentElement.getAttribute("data-theme") === "light" ? "neutral" : "dark";
  }

  function ready(fn) {
    if (document.readyState !== "loading") fn();
    else document.addEventListener("DOMContentLoaded", fn);
  }

  ready(function () {
    var codes = Array.prototype.slice.call(
      document.querySelectorAll(".post-content code.language-mermaid")
    );
    if (!codes.length || typeof mermaid === "undefined") return;

    function renderAll() {
      mermaid.initialize({ startOnLoad: false, theme: pickTheme(), securityLevel: "strict" });
      codes.forEach(function (code, i) {
        var pre = code.closest("pre");
        if (!pre) return;
        var src = code.textContent;
        var holder = document.createElement("div");
        holder.className = "diagram";
        pre.parentNode.insertBefore(holder, pre);
        var id = "mmd-" + i + "-" + Math.floor(Math.random() * 1e4);
        new Promise(function (resolve, reject) {
          mermaid.render(id, src, function (svg) { resolve(svg); });
        }).then(function (svg) {
          holder.innerHTML = svg;
          pre.style.display = "none";
        }).catch(function () {
          holder.remove();
          pre.style.display = "";
        });
      });
    }

    renderAll();
    function rerender() {
      /* 切风格/亮暗 → 换主题重渲染（先还原源码块，再重建图容器） */
      codes.forEach(function (code) {
        var pre = code.closest("pre");
        if (pre) pre.style.display = "";
      });
      document.querySelectorAll(".post-content .diagram").forEach(function (d) { d.remove(); });
      renderAll();
    }
    document.documentElement.addEventListener("docstylechange", rerender);
    document.documentElement.addEventListener("themechange", rerender);
  });
})();
