/* ============================================================
   skillpath v3 —— 全站排版风格切换（hud / paper / terminal / plain）
   正交模型：风格（本脚本管）只管排版气质，颜色跟随全站亮暗
   （data-theme，header 内联 JS 管）。四风格：HUD 科幻（默认）、
   纸墨书卷（衬线）、终端 CRT（mono + 荧光绿 + 扫描线）、
   素白 plain（低饱和无光效的平缓阅读风，2026-12-12 加）。
   head.html 内联脚本已提前设 html[data-docstyle] 防闪烁；
   本脚本负责页头四钮态 + 点击切换 + localStorage('doc-style')
   持久化，并广播 docstylechange 事件（diagram.js 据此重配流程图主题）。
   旧值 focus（聚焦皮肤，2026-11-26 移除）天然归一为 hud。
   ============================================================ */
(function () {
  "use strict";

  var KEY = "doc-style";
  var html = document.documentElement;

  function normalize(v) {
    return v === "paper" || v === "terminal" || v === "plain" ? v : "hud";
  }

  function apply(v) {
    v = normalize(v);
    if (v === "hud") html.removeAttribute("data-docstyle");
    else html.setAttribute("data-docstyle", v);
    var btns = document.querySelectorAll("[data-docstyle-switch] .ds-btn");
    btns.forEach(function (b) {
      b.classList.toggle("on", b.getAttribute("data-ds") === v);
    });
    return v;
  }

  var current = "hud";
  try { current = normalize(localStorage.getItem(KEY)); } catch (e) {}
  apply(current);

  document.addEventListener("DOMContentLoaded", function () {
    var btns = document.querySelectorAll("[data-docstyle-switch] .ds-btn");
    btns.forEach(function (b) {
      b.addEventListener("click", function () {
        current = apply(b.getAttribute("data-ds"));
        try { localStorage.setItem(KEY, current); } catch (e) {}
        html.dispatchEvent(new CustomEvent("docstylechange", { detail: { style: current } }));
      });
    });
  });
})();
