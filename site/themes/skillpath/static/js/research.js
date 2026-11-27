// 研究页横向 tab：点击切换方向面板，hash #rt-N 直达。
// 纯渐进增强（~20 行）：无 JS 时全部方向平铺可读。
document.addEventListener('DOMContentLoaded', function () {
  'use strict';
  var tabs = Array.prototype.slice.call(document.querySelectorAll('.rs-tab'));
  var panels = Array.prototype.slice.call(document.querySelectorAll('.rs-tab-panel'));
  if (!tabs.length || panels.length !== tabs.length) return;

  function activate(idx) {
    tabs.forEach(function (t, i) {
      t.classList.toggle('active', i === idx);
      t.setAttribute('aria-selected', i === idx ? 'true' : 'false');
    });
    panels.forEach(function (p, i) { p.classList.toggle('hidden', i !== idx); });
  }

  tabs.forEach(function (t, i) {
    t.addEventListener('click', function () {
      activate(i);
      if (history.replaceState) history.replaceState(null, '', '#rt-' + i);
    });
  });

  var m = /^#rt-(\d+)$/.exec(location.hash);
  activate(m ? Math.min(parseInt(m[1], 10), tabs.length - 1) : 0);
});
