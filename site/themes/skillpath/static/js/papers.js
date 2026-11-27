// 前沿论文卡片：悬浮详情自动向左上/右上展开
// 规则：卡片中心在视口左半 → 详情锚左缘向右上展开；右半 → 锚右缘向左上展开。
// 纯定位辅助（~15 行），不改动内容渲染；无 JS 时默认向右上展开。
document.addEventListener('DOMContentLoaded', function () {
  'use strict';
  document.querySelectorAll('.pp-card').forEach(function (card) {
    var tip = card.querySelector('.pp-tip');
    if (!tip) return;
    card.addEventListener('mouseenter', function () {
      var r = card.getBoundingClientRect();
      var extendRight = r.left + r.width / 2 < window.innerWidth / 2;
      tip.classList.toggle('tip-up-right', extendRight);
      tip.classList.toggle('tip-up-left', !extendRight);
    });
  });
});
