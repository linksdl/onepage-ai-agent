/* ============================================================
   技能关系图谱（/graph）—— SVG 分区连线图 v4
   数据：#skill-graph-data（由 data/skilltree.toml 同步生成）
   形态：八大领域 = 纵向分区列 → 子领域分组 → 技能 chip（名称常显，
         颜色=五级、左点=点亮进度）；复合技能 ⊃ 原子技能用弧线连接
         （数据当前 7 条：rag/pytorch），配流光动画与箭头。
   交互：拖拽平移 / 滚轮+双指缩放 / 悬停 chip 高亮其连线 / 点击 chip
         进文档 / 点击领域标题或顶部领域胶囊飞入该分区 / 双击空白复位
   实现：纯 SVG viewBox 相机（矢量文字任意缩放清晰），主题或语言切换
         时重建；入场按领域列渐显；reduced-motion 全静态
   ============================================================ */
(function () {
  "use strict";

  var dataEl = document.getElementById("skill-graph-data");
  var svg = document.getElementById("skill-graph-svg");
  if (!dataEl || !svg) return;
  var DATA;
  try { DATA = JSON.parse(dataEl.textContent); } catch (e) { return; }

  var wrap = svg.parentElement;
  var tip = document.getElementById("graph-tooltip");
  var NS = "http://www.w3.org/2000/svg";
  var REDUCED = !!(window.matchMedia
    && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  var LANG = document.documentElement.lang === "en" ? "en" : "zh";
  var MONO = 'ui-monospace, "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace';
  var measCtx = document.createElement("canvas").getContext("2d");

  /* ---------- 调色板（跟随主题 CSS 变量） ---------- */
  function cssVar(name, fb) {
    var v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fb;
  }
  function palette() {
    var light = document.documentElement.getAttribute("data-theme") === "light";
    return {
      light: light,
      level: {
        "入门": cssVar("--lv-entry", "#94a3b8"),
        "基础": cssVar("--lv-basic", "#00ff9d"),
        "进阶": cssVar("--lv-adv", "#38bdf8"),
        "高阶": cssVar("--lv-high", "#a78bfa"),
        "资深": cssVar("--lv-senior", "#ff9f43")
      },
      stMastered: cssVar("--hud-green", "#00ff9d"),
      stLearning: cssVar("--hud-cyan", "#38bdf8"),
      stMuted: cssVar("--c-text-muted", "#7c8fa8"),
      text: cssVar("--c-text", "#d8e6f5"),
      panel: light ? "#ffffff" : "#0d1626",
      border: light ? "#c9d6e6" : "#1e2f47",
      domain: light
        ? ["#0284c7", "#059669", "#ea580c", "#7c3aed", "#be185d", "#a16207", "#2563eb"]
        : ["#38bdf8", "#00ff9d", "#ff9f43", "#a78bfa", "#f472b6", "#facc15", "#60a5fa"]
    };
  }
  function hexA(hex, a) {
    if (!/^#([0-9a-f]{6})$/i.test(hex)) return hex;
    var n = parseInt(hex.slice(1), 16);
    return "rgba(" + (n >> 16) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + a + ")";
  }
  function domainColor(d, i) {
    return (d && d.color) || PAL.domain[i % PAL.domain.length];
  }
  var PAL = palette();

  /* ---------- 数据整理 ---------- */
  var domains = (DATA.domains || []).map(function (d) {
    return (typeof d === "string") ? { name: d, color: "" } : d;
  });
  var skills = DATA.skills || [];
  var byId = {};
  skills.forEach(function (s) { byId[s.id] = s; });
  var sdByName = {};
  (DATA.subdomains || []).forEach(function (sd) { sdByName[sd.name] = sd; });
  skills.forEach(function (s) {
    var sd = sdByName[(s.subdomains && s.subdomains[0]) || ""];
    if (sd) sd._count = (sd._count || 0) + 1;
  });

  /* 子领域 → 主领域（areas 第一个在领域表里的） */
  var subByDomain = domains.map(function () { return []; });
  (DATA.subdomains || []).forEach(function (sd) {
    var primary = null;
    (sd.areas || []).forEach(function (a) {
      if (domains.some(function (d) { return d.name === a; }) && primary === null) primary = a;
    });
    if (primary === null) primary = domains[0].name;
    sd._domain = primary;
    subByDomain[domains.findIndex(function (d) { return d.name === primary; })].push(sd);
  });

  /* 父子连线：复合技能 → 原子技能 */
  var edges = [];
  skills.forEach(function (s, si) {
    (s.subskills || []).forEach(function (cid, ci) {
      var c = byId[cid];
      if (c && c !== s) edges.push({ src: s.id, dst: cid, side: (si + ci) % 2 });
    });
  });

  /* ---------- 布局常量 ---------- */
  var COL_W = 340, COL_GAP = 58, PAD = 26, LEGEND_H = 62;
  var CHIP_H = 24, CHIP_GY = 8, CHIP_GX = 7, DOM_HEAD_H = 36, GRP_HEAD_H = 27, GRP_GAP = 16;

  /* ---------- 构图 ---------- */
  var chipEls = {};     /* id → { el, x, y, w, skill } */
  var edgeEls = [];     /* { el, src, dst } */
  var colInfo = [];     /* { x, w, h, cy } 每列 */
  var worldW = 0, worldH = 0;

  function el(tag, attrs, parent) {
    var n = document.createElementNS(NS, tag);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function txt(parent, x, y, str, size, fill, weight, anchor) {
    var t = el("text", {
      x: x, y: y, fill: fill, "font-size": size,
      "font-family": MONO, "font-weight": weight || 400,
      "text-anchor": anchor || "start", "pointer-events": "none"
    }, parent);
    t.textContent = str;
    return t;
  }
  function fitText(str, maxW, font) {
    measCtx.font = font;
    var w = measCtx.measureText(str).width;
    if (w <= maxW) return { text: str, w: w };
    var s = str;
    while (s.length > 1 && measCtx.measureText(s + "…").width > maxW) s = s.slice(0, -1);
    return { text: s + "…", w: measCtx.measureText(s + "…").width };
  }

  function build() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    chipEls = {}; edgeEls = []; colInfo = [];

    /* defs：每级一个箭头 marker */
    var defs = el("defs", {}, svg);
    var lvKeys = ["入门", "基础", "进阶", "高阶", "资深"];
    lvKeys.forEach(function (k) {
      var c = PAL.level[k] || PAL.stMuted;
      var m = el("marker", {
        id: "sk-arr-" + k, viewBox: "0 0 10 10", refX: 8, refY: 5,
        markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse"
      }, defs);
      el("path", { d: "M0,0 L10,5 L0,10 z", fill: hexA(c, 0.9) }, m);
    });

    var gEdges = el("g", { id: "sk-edge-layer" }, svg);
    var gCols = el("g", { id: "sk-col-layer" }, svg);
    var gLegend = el("g", { id: "sk-legend-layer" }, svg);

    /* 每列：领域分区 */
    var colX = PAD;
    var maxColH = 0;
    domains.forEach(function (d, di) {
      var col = el("g", { class: "sk-col" }, gCols);
      var dcol = domainColor(d, di);
      var list = subByDomain[di];
      var alive = list.filter(function (sd) { return sd._count > 0; });

      /* 一次排版：组头 → chip 换行（chip 绝对坐标存 sd._chips） */
      var y = DOM_HEAD_H + 10;
      alive.forEach(function (sd) {
        sd._headY = y;
        y += GRP_HEAD_H;
        var items = [];
        skills.forEach(function (s) {
          if ((s.subdomains && s.subdomains[0]) === sd.name) items.push(s);
        });
        sd._chips = [];
        var cx = 0;
        items.forEach(function (s) {
          var f = fitText(s.name, COL_W - 36, "10.5px " + MONO);
          var w = Math.min(COL_W - 8, f.w + 26);
          if (cx > 0 && cx + w > COL_W - 6) { cx = 0; y += CHIP_H + CHIP_GY; }
          sd._chips.push({ s: s, x: cx, y: y, w: w, text: f.text });
          cx += w + CHIP_GX;
        });
        y += CHIP_H + CHIP_GY + GRP_GAP;
      });
      var colH = y;

      /* 列底板 */
      el("rect", {
        x: colX - 10, y: 0, width: COL_W + 20, height: colH,
        rx: 10, fill: hexA(PAL.panel, PAL.light ? 0.55 : 0.4),
        stroke: hexA(PAL.border, 0.5), "stroke-width": 1
      }, col);

      /* 领域标题（可点击飞入） */
      var head = el("g", { class: "sk-dom-head", "data-di": di }, col);
      el("rect", {
        x: colX - 2, y: 6, width: COL_W + 4, height: DOM_HEAD_H - 12,
        rx: 5, fill: hexA(dcol, 0.14), stroke: hexA(dcol, 0.4), "stroke-width": 1
      }, head);
      el("rect", { x: colX - 2, y: 6, width: 3, height: DOM_HEAD_H - 12, fill: dcol }, head);
      txt(head, colX + 10, 24, d.name, 13, dcol, 700);
      measCtx.font = "10.5px " + MONO;
      var cntTxt = String(alive.reduce(function (a, sd) { return a + sd._count; }, 0));
      txt(head, colX + COL_W - 8, 23, cntTxt, 10.5, hexA(PAL.stMuted, 0.9), 700, "end");

      /* 子领域分组 + chips（坐标取 pass-1 存档） */
      alive.forEach(function (sd) {
        txt(col, colX + 2, sd._headY + 12, sd.name + " " + sd._count, 11, dcol, 700);
        el("line", {
          x1: colX, y1: sd._headY + 17, x2: colX + COL_W - 4, y2: sd._headY + 17,
          stroke: hexA(dcol, 0.28), "stroke-width": 1
        }, col);
        sd._chips.forEach(function (c) {
          var s = c.s;
          var lv = PAL.level[s.level] || PAL.stMuted;
          var g = el("g", {
            class: "sk-chip" + (s.status === "mastered" ? " st-mastered" : ""),
            "data-id": s.id
          }, col);
          var fa = s.status === "mastered" ? 0.3 : (s.status === "learning" ? 0.17 : 0.09);
          el("rect", {
            x: colX + c.x, y: c.y, width: c.w, height: CHIP_H, rx: 6,
            fill: hexA(lv, fa),
            stroke: hexA(lv, s.status === "planned" ? 0.45 : 0.8),
            "stroke-width": s.status === "mastered" ? 1.5 : 1
          }, g);
          /* 状态点 */
          var dot = c.x + 11, dcy = c.y + CHIP_H / 2;
          if (s.status === "mastered") {
            el("circle", { cx: colX + dot, cy: dcy, r: 3, fill: PAL.stMastered }, g);
          } else if (s.status === "learning") {
            el("circle", { cx: colX + dot, cy: dcy, r: 2.6, fill: PAL.stLearning }, g);
            el("circle", {
              cx: colX + dot, cy: dcy, r: 4.6, fill: "none",
              stroke: hexA(PAL.stLearning, 0.4), "stroke-width": 1
            }, g);
          } else {
            el("circle", {
              cx: colX + dot, cy: dcy, r: 2.4, fill: hexA(PAL.stMuted, 0.55)
            }, g);
          }
          txt(g, colX + c.x + 20, c.y + CHIP_H / 2 + 3.5, c.text, 10.5, PAL.text, 600);
          chipEls[s.id] = { el: g, x: colX + c.x, y: c.y, w: c.w, skill: s };
        });
      });

      colInfo.push({ x: colX - 10, w: COL_W + 20, h: colH, di: di, d: d });
      if (colH > maxColH) maxColH = colH;
      colX += COL_W + COL_GAP;
    });

    worldW = colX - COL_GAP + PAD;
    worldH = maxColH + PAD;

    /* 顶部图例带（world 坐标，列上方） */
    buildLegend(gLegend);

    /* 弧线连线：复合 → 原子 */
    edges.forEach(function (e) {
      var a = chipEls[e.src], b = chipEls[e.dst];
      if (!a || !b) return;
      var ax = a.x + a.w / 2, ay = a.y + CHIP_H / 2;
      var bx = b.x + b.w / 2, by = b.y + CHIP_H / 2;
      var lv = (byId[e.src].level || "进阶");
      var d;
      if (Math.abs(ax - bx) < 60) {
        /* 同列：右侧绕行 */
        var bulge = Math.max(ax, bx) + 90;
        d = "M" + ax + "," + ay
          + " C" + bulge + "," + ay + " " + bulge + "," + by + " " + bx + "," + by;
      } else {
        var mx = (ax + bx) / 2, my = (ay + by) / 2;
        var dx = bx - ax, dy = by - ay;
        var k = 0.14 * (e.side ? 1 : -1);
        var cxp = mx - dy * k, cyp = my + dx * k;
        d = "M" + ax + "," + ay + " Q" + cxp + "," + cyp + " " + bx + "," + by;
      }
      var p = el("path", {
        class: "sk-edge", d: d,
        stroke: PAL.level[lv] || PAL.stMuted,
        "stroke-width": 1.8, "stroke-opacity": 0.5,
        "marker-end": "url(#sk-arr-" + lv + ")"
      }, gEdges);
      edgeEls.push({ el: p, src: e.src, dst: e.dst });
    });

    /* 入场：按领域列渐显（edges 最后） */
    var cols = svg.querySelectorAll(".sk-col");
    cols.forEach(function (c, i) {
      if (REDUCED) return;
      c.style.opacity = "0";
      c.style.transition = "opacity .45s ease " + (i * 90) + "ms";
      requestAnimationFrame(function () { requestAnimationFrame(function () { c.style.opacity = "1"; }); });
    });
    if (!REDUCED) {
      gEdges.style.opacity = "0";
      gEdges.style.transition = "opacity .6s ease .75s";
      requestAnimationFrame(function () { requestAnimationFrame(function () { gEdges.style.opacity = "1"; }); });
    }
    gLegend.style.opacity = "0";
    gLegend.style.transition = "opacity .4s ease .3s";
    requestAnimationFrame(function () { requestAnimationFrame(function () { gLegend.style.opacity = "1"; }); });

    applyFilters();
    applyCam();
    buildDomNav();
  }

  /* 图例：五级配色 + 三种进度 */
  function buildLegend(g) {
    var lvKeys = ["入门", "基础", "进阶", "高阶", "资深"];
    var lvNames = LANG === "en" ? ["Entry", "Basic", "Advanced", "High", "Senior"] : lvKeys;
    var stNames = LANG === "en" ? ["Mastered", "Learning", "Planned"] : ["已点亮", "学习中", "待攻克"];

    var x = PAD;
    var y = 18;
    measCtx.font = "10.5px " + MONO;
    lvKeys.forEach(function (k, i) {
      var c = PAL.level[k] || PAL.stMuted;
      el("rect", { x: x, y: y - 6, width: 11, height: 11, rx: 3, fill: hexA(c, 0.2), stroke: hexA(c, 0.7), "stroke-width": 1 }, g);
      txt(g, x + 17, y + 3, lvNames[i], 10.5, PAL.text, 600);
      x += 17 + measCtx.measureText(lvNames[i]).width + 22;
    });
    x += 16;
    stNames.forEach(function (n, i) {
      var c = i === 0 ? PAL.stMastered : (i === 1 ? PAL.stLearning : PAL.stMuted);
      if (i === 0) {
        el("circle", { cx: x + 5, cy: y - 0.5, r: 3.5, fill: c }, g);
      } else if (i === 1) {
        el("circle", { cx: x + 5, cy: y - 0.5, r: 3, fill: c }, g);
        el("circle", { cx: x + 5, cy: y - 0.5, r: 5.4, fill: "none", stroke: hexA(c, 0.45), "stroke-width": 1 }, g);
      } else {
        el("circle", { cx: x + 5, cy: y - 0.5, r: 3, fill: hexA(c, 0.5) }, g);
      }
      txt(g, x + 13, y + 3, n, 10.5, PAL.text, 600);
      x += 13 + measCtx.measureText(n).width + 22;
    });
  }

  /* ---------- 相机（viewBox） ---------- */
  var cam = { x: 0, y: 0, s: 0.5 };
  var interacted = false;
  var tween = null;
  var cw = 0, ch = 0;

  function applyCam() {
    var w = cw / cam.s, h = ch / cam.s;
    svg.setAttribute("viewBox",
      (cam.x - w / 2) + " " + (cam.y - h / 2) + " " + w + " " + h);
  }
  function fitView() {
    if (!worldW) return;
    cam.s = Math.min(cw / (worldW + 24), ch / (worldH + 24));
    cam.s = Math.min(cam.s, 1.6);
    cam.x = worldW / 2;
    cam.y = worldH / 2 + (LEGEND_H - PAD) / 2;
    applyCam();
  }
  function flyTo(tx, ty, ts) {
    interacted = true;
    if (REDUCED) { cam.x = tx; cam.y = ty; cam.s = ts; applyCam(); return; }
    tween = { t0: performance.now(), dur: 520, fx: cam.x, fy: cam.y, fs: cam.s, tx: tx, ty: ty, ts: ts };
  }
  function tick() {
    if (tween) {
      var p = Math.min(1, (performance.now() - tween.t0) / tween.dur);
      var q = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
      cam.x = tween.fx + (tween.tx - tween.fx) * q;
      cam.y = tween.fy + (tween.ty - tween.fy) * q;
      cam.s = tween.fs + (tween.ts - tween.fs) * q;
      applyCam();
      if (p >= 1) tween = null;
    }
    requestAnimationFrame(tick);
  }

  function resize(refit) {
    cw = wrap.clientWidth;
    ch = wrap.clientHeight;
    svg.setAttribute("width", cw);
    svg.setAttribute("height", ch);
    if (refit || !interacted) fitView(); else applyCam();
  }

  function s2w(mx, my) {
    return {
      x: cam.x + (mx - cw / 2) / cam.s,
      y: cam.y + (my - ch / 2) / cam.s
    };
  }
  function zoomAt(mx, my, factor) {
    var w = s2w(mx, my);
    cam.s = Math.max(0.12, Math.min(5, cam.s * factor));
    cam.x = w.x - (mx - cw / 2) / cam.s;
    cam.y = w.y - (my - ch / 2) / cam.s;
    interacted = true;
    tween = null;
    applyCam();
  }

  /* ---------- 交互 ---------- */
  var pointers = {};
  var lastPinch = 0;
  var downPos = null;
  var dragged = false;

  function relPos(e) {
    var b = svg.getBoundingClientRect();
    return { x: e.clientX - b.left, y: e.clientY - b.top };
  }

  svg.addEventListener("pointerdown", function (e) {
    svg.setPointerCapture(e.pointerId);
    pointers[e.pointerId] = relPos(e);
    downPos = relPos(e);
    dragged = false;
    interacted = true;
    tween = null;
    svg.classList.add("dragging");
  });

  svg.addEventListener("pointermove", function (e) {
    var p = relPos(e);
    var ids = Object.keys(pointers);
    if (pointers[e.pointerId]) {
      if (ids.length === 1) {
        var prev = pointers[e.pointerId];
        var dx = p.x - prev.x, dy = p.y - prev.y;
        if (Math.abs(dx) + Math.abs(dy) > 0.4) {
          if (downPos) {
            var md = p.x - downPos.x, myd = p.y - downPos.y;
            if (md * md + myd * myd > 25) dragged = true;
          }
          cam.x -= dx / cam.s;
          cam.y -= dy / cam.s;
          applyCam();
        }
        pointers[e.pointerId] = p;
      } else if (ids.length === 2) {
        pointers[e.pointerId] = p;
        var a = pointers[ids[0]], b = pointers[ids[1]];
        if (a && b) {
          var d = Math.hypot(a.x - b.x, a.y - b.y);
          if (lastPinch > 0 && d > 0) zoomAt((a.x + b.x) / 2, (a.y + b.y) / 2, d / lastPinch);
          lastPinch = d;
          dragged = true;
        }
      }
    }
  });

  function endPointer(e) {
    delete pointers[e.pointerId];
    if (Object.keys(pointers).length < 2) lastPinch = 0;
    svg.classList.remove("dragging");
    downPos = null;
  }
  svg.addEventListener("pointerup", endPointer);
  svg.addEventListener("pointercancel", endPointer);
  svg.addEventListener("pointerleave", function () { hovered = null; hideTip(); unhi(); });
  svg.addEventListener("wheel", function (e) {
    e.preventDefault();
    var p = relPos(e);
    zoomAt(p.x, p.y, e.deltaY < 0 ? 1.15 : 1 / 1.15);
  }, { passive: false });
  svg.addEventListener("dblclick", function (e) {
    if (e.target.closest(".sk-chip") || e.target.closest(".sk-dom-head")) return;
    interacted = false;
    fitView();
  });

  /* chip / 领域标题：点击导航与飞入（委托） */
  svg.addEventListener("click", function (e) {
    if (dragged) return;
    var chip = e.target.closest(".sk-chip");
    if (chip) {
      var s = byId[chip.getAttribute("data-id")];
      if (s && s.href) window.location.href = s.href;
      return;
    }
    var head = e.target.closest(".sk-dom-head");
    if (head) {
      var info = colInfo[+head.getAttribute("data-di")];
      if (info) {
        var ts = Math.max(0.55, Math.min(1.25, cw / (info.w + 90)));
        flyTo(info.x + info.w / 2, info.h / 2, ts);
      }
    }
  });

  /* ---------- 悬停高亮 + tooltip ---------- */
  var hovered = null;
  function unhi() {
    svg.querySelectorAll(".sk-chip.hi, .sk-edge.hi").forEach(function (n) {
      n.classList.remove("hi");
    });
  }
  svg.addEventListener("pointerover", function (e) {
    var chip = e.target.closest(".sk-chip");
    var s = chip ? byId[chip.getAttribute("data-id")] : null;
    if (s) {
      hovered = s;
      chip.classList.add("hi");
      edgeEls.forEach(function (ed) {
        if (ed.src === s.id || ed.dst === s.id) {
          ed.el.classList.add("hi");
          var other = chipEls[ed.src === s.id ? ed.dst : ed.src];
          if (other) other.el.classList.add("hi");
        }
      });
      svg.style.cursor = "pointer";
    } else if (e.target.closest(".sk-dom-head")) {
      svg.style.cursor = "pointer";
    } else if (!Object.keys(pointers).length) {
      if (hovered) { hovered = null; unhi(); }
      svg.style.cursor = "";
    }
  });
  svg.addEventListener("pointermove", function (e) {
    var chip = e.target.closest(".sk-chip");
    if (chip && hovered) showTip(hovered, relPos(e));
  });

  var lastMouse = { x: 0, y: 0 };
  var ST_TXT = {
    zh: { mastered: "已点亮", learning: "学习中", planned: "待攻克" },
    en: { mastered: "Mastered", learning: "Learning", planned: "Planned" }
  };
  function showTip(n, p) {
    if (!tip) return;
    lastMouse.x = p.x; lastMouse.y = p.y;
    var sd = (n.subdomains && n.subdomains.join(" / ")) || "";
    var html = '<div class="graph-tip-head">'
      + '<span class="sb-dot sb-' + n.status + '"></span>'
      + '<span class="graph-tip-name">' + n.name + "</span></div>"
      + '<div class="graph-tip-meta">' + n.level + " · " + ((ST_TXT[LANG] || ST_TXT.zh)[n.status] || n.status)
      + (sd ? " · " + sd : "") + "</div>";
    if (n.note) html += '<div class="graph-tip-note">' + n.note + "</div>";
    if (n.subskills && n.subskills.length) html += '<div class="graph-tip-meta">⊃ ' + n.subskills.length
      + (LANG === "en" ? " sub-skills" : " 个原子技能") + "</div>";
    html += '<div class="graph-tip-go">' + (n.href
      ? (LANG === "en" ? "Click to open doc →" : "点击进入文档 →")
      : (LANG === "en" ? "Doc pending" : "文档待建")) + "</div>";
    tip.innerHTML = html;
    tip.style.display = "block";
    var tw = tip.offsetWidth, th = tip.offsetHeight;
    var x = p.x + 16, y = p.y + 14;
    if (x + tw > cw - 8) x = p.x - tw - 14;
    if (y + th > ch - 8) y = p.y - th - 12;
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }
  function hideTip() { if (tip) tip.style.display = "none"; }
  document.documentElement.addEventListener("langchange", function (e) {
    LANG = e.detail && e.detail.lang === "en" ? "en" : "zh";
    build();
  });

  /* ---------- 过滤器 ---------- */
  var levelOn = { "入门": true, "基础": true, "进阶": true, "高阶": true, "资深": true };
  var statusOn = { mastered: true, learning: true, planned: true };
  var edgesOn = true;

  function applyFilters() {
    skills.forEach(function (s) {
      var c = chipEls[s.id];
      if (!c) return;
      var off = !levelOn[s.level] || !statusOn[s.status];
      c.el.classList.toggle("off", off);
    });
    edgeEls.forEach(function (ed) {
      var a = byId[ed.src], b = byId[ed.dst];
      var off = !levelOn[a.level] || !statusOn[a.status]
        || !levelOn[b.level] || !statusOn[b.status];
      ed.el.classList.toggle("off", off);
    });
  }

  var ctrl = document.getElementById("graph-ctrl");
  function syncChip(btn) {
    var on = btn.getAttribute("aria-pressed") === "true";
    btn.classList.toggle("on", on);
  }
  if (ctrl) {
    ctrl.querySelectorAll("button.g-chip").forEach(function (b) { syncChip(b); });
    ctrl.addEventListener("click", function (e) {
      var btn = e.target.closest("button");
      if (!btn || !(btn.dataset.level || btn.dataset.status)) return;
      var on = btn.getAttribute("aria-pressed") === "true";
      btn.setAttribute("aria-pressed", on ? "false" : "true");
      syncChip(btn);
      if (btn.dataset.level) levelOn[btn.dataset.level] = !on;
      else statusOn[btn.dataset.status] = !on;
      applyFilters();
    });
  }
  var edgesBtn = document.getElementById("graph-edges");
  if (edgesBtn) {
    edgesBtn.classList.add("active");
    edgesBtn.addEventListener("click", function () {
      edgesOn = !edgesOn;
      var layer = document.getElementById("sk-edge-layer");
      if (layer) layer.style.display = edgesOn ? "" : "none";
      edgesBtn.classList.toggle("active", edgesOn);
      edgesBtn.setAttribute("aria-pressed", edgesOn ? "true" : "false");
    });
  }
  var resetBtn = document.getElementById("graph-reset");
  if (resetBtn) {
    resetBtn.addEventListener("click", function () {
      ["入门", "基础", "进阶", "高阶", "资深"].forEach(function (l) { levelOn[l] = true; });
      ["mastered", "learning", "planned"].forEach(function (t) { statusOn[t] = true; });
      edgesOn = true;
      var layer = document.getElementById("sk-edge-layer");
      if (layer) layer.style.display = "";
      if (ctrl) ctrl.querySelectorAll("button.g-chip").forEach(function (b) {
        b.setAttribute("aria-pressed", "true"); syncChip(b);
      });
      if (edgesBtn) { edgesBtn.classList.add("active"); edgesBtn.setAttribute("aria-pressed", "true"); }
      applyFilters();
      interacted = false;
      tween = null;
      fitView();
    });
  }

  /* ---------- 顶部领域快捷导航 ---------- */
  function buildDomNav() {
    var nav = document.getElementById("g-dom-nav");
    if (!nav) return;
    while (nav.firstChild) nav.removeChild(nav.firstChild);
    domains.forEach(function (d, i) {
      var info = colInfo[i];
      if (!info) return;
      var btn = document.createElement("button");
      btn.className = "g-dom-btn";
      btn.type = "button";
      var col = domainColor(d, i);
      btn.innerHTML = '<span class="g-dot" style="background:' + col + '"></span>' + d.name;
      btn.addEventListener("click", function () {
        var ts = Math.max(0.55, Math.min(1.25, cw / (info.w + 90)));
        flyTo(info.x + info.w / 2, info.h / 2, ts);
      });
      nav.appendChild(btn);
    });
  }

  /* ---------- 启动 ---------- */
  window.addEventListener("resize", function () { resize(false); });
  window.addEventListener("load", function () { resize(true); });
  if (window.MutationObserver) {
    new MutationObserver(function () {
      PAL = palette();
      build();
    }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }
  resize(true);
  build();
  resize(true);
  requestAnimationFrame(tick);
})();
