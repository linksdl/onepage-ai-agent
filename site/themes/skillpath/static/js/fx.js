/* ============================================================
   skillpath v3 站点动效（全站，零依赖）
   ① .stat-num 数字滚动递增（进入视口时触发一次）
   ② #hero-net 首页星座粒子画布：节点漂移 + 邻近连线（知识图谱隐喻）
   尊重 prefers-reduced-motion；主题切换时自动换配色
   ============================================================ */
(function () {
  "use strict";
  var RM = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- ① 数字递增 ---------- */
  function countUp(el) {
    var m = el.textContent.trim().match(/^(\d+)/);
    if (!m) return;
    var target = parseInt(m[1], 10);
    if (RM || target === 0) return;
    var t0 = null, DUR = 900;
    el.textContent = "0";
    el.setAttribute("data-count-up", target);
    function step(ts) {
      if (t0 === null) t0 = ts;
      var p = Math.min((ts - t0) / DUR, 1);
      var e = 1 - Math.pow(1 - p, 3);
      el.textContent = Math.round(target * e);
      if (p < 1) requestAnimationFrame(step);
      else el.textContent = String(target);
    }
    requestAnimationFrame(step);
  }
  function initCountUp() {
    var els = document.querySelectorAll(".stat-num");
    if (!els.length) return;
    if (!("IntersectionObserver" in window)) { els.forEach(countUp); return; }
    var seen = new WeakSet();
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting && !seen.has(en.target)) {
          seen.add(en.target);
          countUp(en.target);
          io.unobserve(en.target);
        }
      });
    }, { threshold: 0.4 });
    els.forEach(function (el) { io.observe(el); });
  }

  /* ---------- ② 首页星座粒子 ---------- */
  function initNet() {
    var cv = document.getElementById("hero-net");
    if (!cv || RM) return;
    var host = cv.parentElement;
    var ctx = cv.getContext("2d");
    var nodes = [], W = 0, H = 0;
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var LINK = 120;

    function palette() {
      return document.documentElement.getAttribute("data-theme") === "light"
        ? { dot: "rgba(2,132,199,", line: "rgba(2,132,199,", glow: "rgba(5,150,105,0.9)" }
        : { dot: "rgba(56,189,248,", line: "rgba(56,189,248,", glow: "rgba(0,255,157,0.9)" };
    }
    function resize() {
      W = host.clientWidth; H = host.clientHeight;
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      cv.style.width = W + "px"; cv.style.height = H + "px";
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      var n = Math.max(26, Math.min(72, Math.round(W * H / 15000)));
      nodes = [];
      for (var i = 0; i < n; i++) {
        nodes.push({
          x: Math.random() * W, y: Math.random() * H,
          vx: (Math.random() - 0.5) * 0.30, vy: (Math.random() - 0.5) * 0.30,
          r: Math.random() * 1.5 + 0.8,
          g: Math.random() < 0.16   /* 少量绿色“已点亮”节点 */
        });
      }
    }
    var running = true;
    document.addEventListener("visibilitychange", function () {
      running = !document.hidden;
      if (running) requestAnimationFrame(frame);
    });
    function frame() {
      if (!running) return;
      var P = palette();
      ctx.clearRect(0, 0, W, H);
      var i, j, a, b;
      for (i = 0; i < nodes.length; i++) {
        a = nodes[i];
        a.x += a.vx; a.y += a.vy;
        if (a.x < -12) a.x = W + 12; else if (a.x > W + 12) a.x = -12;
        if (a.y < -12) a.y = H + 12; else if (a.y > H + 12) a.y = -12;
      }
      for (i = 0; i < nodes.length; i++) {
        for (j = i + 1; j < nodes.length; j++) {
          a = nodes[i]; b = nodes[j];
          var dx = a.x - b.x, dy = a.y - b.y, d2 = dx * dx + dy * dy;
          if (d2 < LINK * LINK) {
            var al = (1 - Math.sqrt(d2) / LINK) * 0.32;
            ctx.strokeStyle = P.line + al + ")";
            ctx.lineWidth = 1;
            ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
          }
        }
      }
      for (i = 0; i < nodes.length; i++) {
        a = nodes[i];
        ctx.beginPath();
        ctx.arc(a.x, a.y, a.g ? a.r + 0.7 : a.r, 0, 6.2832);
        ctx.fillStyle = a.g ? P.glow : P.dot + "0.85)";
        ctx.fill();
      }
      requestAnimationFrame(frame);
    }
    resize();
    window.addEventListener("resize", resize);
    requestAnimationFrame(frame);
  }

  function boot() { initCountUp(); initNet(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
