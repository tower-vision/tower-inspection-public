/* App de la exposición: recorre el pipeline siguiendo una foto de T02.
   Los datos vienen precalculados en data/data.js (ver build_data.py). */
"use strict";

const D = window.DATA;
const $ = (s) => document.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt = (n) => Number(n).toLocaleString("es-AR");
const pct = (x) => `${Math.round(x * 100)}%`;
const IDLE_MS = 60000;   // sin tocar la pantalla → modo vidriera
const AUTO_MS = 9000;    // tiempo por paso en modo vidriera

const app = $("#app"), stage = $("#stage"), photo = $("#photo"), plotEl = $("#plot"), hud = $("#hud");
const cover = $("#cover"), inset = $("#inset"), insetSvg = inset.querySelector("svg"), insetCap = inset.querySelector("figcaption");
const controls = $("#controls"), statsEl = $("#stats"), stepsNav = $("#steps");
const { w: W, h: H } = D.foto;
const T = D.totales;
photo.setAttribute("viewBox", `0 0 ${W} ${H}`);

const ARROW = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6" stroke="currentColor" stroke-width="2.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const RESTART = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12a8 8 0 1 0 2.4-5.7M4 4v4h4" stroke="currentColor" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>';

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function html(tag, attrs = {}, inner = "") {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (inner) e.innerHTML = inner;
  return e;
}

/* ---------- piezas reutilizables ---------- */

function drawPhoto(svg = photo) {
  svg.innerHTML = "";
  const layer = svg === photo ? el("g", { class: "photo-base" }, svg) : svg;
  el("image", { href: D.foto.src, x: 0, y: 0, width: W, height: H }, layer);
  return layer;
}
function drawCenters(svg, thr, r = 19) {
  const g = el("g", {}, svg);
  D.deteccion.centros.forEach(([x, y, c], i) => {
    if (c >= thr) el("circle", { cx: x, cy: y, r, class: "dot hit", "data-i": i }, g);
  });
  return g;
}
function drawManual(svg, s = 30) {
  const g = el("g", {}, svg);
  for (const [x, y] of D.deteccion.manual) el("path", { d: `M${x - s} ${y}H${x + s}M${x} ${y - s}V${y + s}`, class: "man" }, g);
  return g;
}
function showInset(box, caption, decorate, cls = "") {
  inset.className = `inset ${cls}`;
  insetSvg.setAttribute("viewBox", box.join(" "));
  drawPhoto(insetSvg);
  if (decorate) decorate(insetSvg);
  insetCap.innerHTML = caption;
  inset.hidden = false;
}
function around(x, y, half = 260) {
  return [Math.min(Math.max(x - half, 0), W - 2 * half), Math.min(Math.max(y - half, 0), H - 2 * half), 2 * half, 2 * half];
}
function toSvg(evt, svg = photo) {
  const p = svg.createSVGPoint();
  p.x = evt.clientX; p.y = evt.clientY;
  return p.matrixTransform(svg.getScreenCTM().inverse());
}
function tag(text, style, cls = "") {
  hud.appendChild(html("span", { class: `tag ${cls}`, style }, text));
}
function legendHtml(items) {
  return items.map(([c, t]) => `<span><i style="background:${c}"></i>${t}</span>`).join("");
}
function legendBox(items) {
  hud.appendChild(html("div", { class: "legend-box" }, legendHtml(items)));
}
function toggle(label, on, onChange) {
  const b = html("button", { class: "toggle", "aria-pressed": String(on) }, `<span>${label}</span><span class="sw" aria-hidden="true"></span>`);
  b.onclick = () => { on = !on; b.setAttribute("aria-pressed", String(on)); onChange(on); };
  return b;
}
function slider(label, { min, max, step, value }, scale, onInput) {
  const box = html("div", { class: "card slider" });
  box.innerHTML = `<label for="sl">${label}<output>${value.toFixed(2)}</output></label>
    <input id="sl" type="range" min="${min}" max="${max}" step="${step}" value="${value}">
    <div class="scale"><span>${scale[0]}</span><span>${scale[1]}</span></div>`;
  const out = box.querySelector("output"), inp = box.querySelector("input");
  inp.oninput = () => { out.textContent = (+inp.value).toFixed(2); onInput(+inp.value); };
  return box;
}

/* ---------- 3D (Plotly) ---------- */

const CLOUD_RGB = (() => {
  const c = D.nube.rgb, out = new Array(c.length / 3);
  for (let i = 0; i < out.length; i++) out[i] = `rgb(${c[3 * i]},${c[3 * i + 1]},${c[3 * i + 2]})`;
  return out;
})();
const col = (a, k) => a.map((p) => p[k]);
const LENSES = { 1: "Tele 70 mm", 2: "Gran angular 24 mm", 3: "Gran angular 24 mm", 4: "Alta resolución" };

// Los mismos arreglos en cada dibujo: Plotly ve que la nube no cambió y no la vuelve a procesar.
const CLOUD = { x: col(D.nube.xyz, 0), y: col(D.nube.xyz, 1), z: col(D.nube.xyz, 2) };
function cloudTrace(opacity = 1) {
  return { type: "scatter3d", mode: "markers", ...CLOUD,
    marker: { size: 1.6, color: CLOUD_RGB, opacity }, hoverinfo: "skip" };
}
function segments(pairs) {
  const x = [], y = [], z = [];
  for (const [a, b] of pairs) { x.push(a[0], b[0], null); y.push(a[1], b[1], null); z.push(a[2], b[2], null); }
  return { x, y, z };
}
function frustumTrace(color) {
  const [c, ...k] = D.camaras.foto;
  const pairs = k.map((p) => [c, p]).concat(k.map((p, i) => [p, k[(i + 1) % 4]]));
  return { type: "scatter3d", mode: "lines", ...segments(pairs), line: { color, width: 5 }, hoverinfo: "skip" };
}
/* Caja fija centrada en el eje de la torre, con las cámaras cercanas adentro: la torre queda en
   el medio de la escena y la cámara siempre la mira a ella. */
const NEAR_CAMS = D.camaras.centros.filter((c) => Math.hypot(c[0], c[1]) < 4.5);
const BOX = (() => {
  const P = D.nube.xyz;
  let x0 = 0, y0 = 0, zt0 = Infinity, zt1 = -Infinity;
  for (const [x, y, z] of P) { x0 += x; y0 += y; zt0 = Math.min(zt0, z); zt1 = Math.max(zt1, z); }
  x0 /= P.length; y0 /= P.length;
  let R = 0, z0 = zt0, z1 = zt1;
  for (const [x, y, z] of NEAR_CAMS) { R = Math.max(R, Math.hypot(x - x0, y - y0)); z0 = Math.min(z0, z); z1 = Math.max(z1, z); }
  R *= 1.02;
  const span = Math.max(2 * R, z1 - z0), az = (z1 - z0) / span;
  const nz = (z) => ((z - (z0 + z1) / 2) / (z1 - z0)) * az;   // altura → coordenada normalizada de Plotly
  return { x: [x0 - R, x0 + R], y: [y0 - R, y0 + R], z: [z0, z1], aspect: { x: 2 * R / span, y: 2 * R / span, z: az },
    mid: nz((zt0 + zt1) / 2), lo: nz(zt0), hi: nz(zt1) };
})();

/* Vista: gira solo alrededor del eje vertical de la torre, sube y baja por ese eje y se acerca
   o aleja. La elevación queda fija, así la torre nunca se va de cuadro. */
const view = { az: 0, el: 0, d: 1, cz: 0 };
function camera() {
  const ce = Math.cos(view.el);
  return { up: { x: 0, y: 0, z: 1 }, center: { x: 0, y: 0, z: view.cz },
    eye: { x: view.d * ce * Math.cos(view.az), y: view.d * ce * Math.sin(view.az), z: view.cz + view.d * Math.sin(view.el) } };
}
let camRaf = 0;
function moveCamera() {
  if (camRaf) return;
  camRaf = requestAnimationFrame(() => { camRaf = 0; if (plotEl._fullLayout) Plotly.relayout(plotEl, { "scene.camera": camera() }); });
}
(() => {
  const pts = new Map();
  let pinch = 0;
  const spread = () => { const [a, b] = [...pts.values()]; return Math.hypot(a.x - b.x, a.y - b.y); };
  const zoom = (k) => { view.d = Math.min(2.6, Math.max(0.35, view.d * k)); moveCamera(); };
  plotEl.addEventListener("pointerdown", (e) => {
    pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pts.size === 2) pinch = spread();
  });
  addEventListener("pointermove", (e) => {
    const p = pts.get(e.pointerId);
    if (!p) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX; p.y = e.clientY;
    if (pts.size === 2) { const s = spread(); if (pinch) zoom(pinch / s); pinch = s; return; }
    const h = plotEl.clientHeight || 1;
    view.az -= (dx / plotEl.clientWidth) * 2 * Math.PI;
    view.cz = Math.min(BOX.hi, Math.max(BOX.lo, view.cz + (dy / h) * view.d));
    moveCamera();
  });
  const up = (e) => { pts.delete(e.pointerId); pinch = 0; };
  addEventListener("pointerup", up);
  addEventListener("pointercancel", up);
  plotEl.addEventListener("wheel", (e) => { e.preventDefault(); zoom(Math.exp(e.deltaY * 0.0012)); }, { passive: false });
})();

function plot3d(traces, eye) {
  stage.dataset.view = "plot";
  const flat = Math.hypot(eye.x, eye.y);
  Object.assign(view, { az: Math.atan2(eye.y, eye.x), el: Math.atan2(eye.z, flat), d: Math.hypot(flat, eye.z), cz: BOX.mid });
  return drawPlot(traces);
}
function drawPlot(traces) {
  plotEl.removeAllListeners?.("plotly_click");
  const axis = (range) => ({ visible: false, range, autorange: false });
  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)", margin: { l: 0, r: 0, t: 0, b: 0 }, showlegend: false,
    scene: { aspectmode: "manual", aspectratio: BOX.aspect, bgcolor: "rgba(0,0,0,0)", dragmode: false,
      xaxis: axis(BOX.x), yaxis: axis(BOX.y), zaxis: axis(BOX.z), camera: camera() },
    hoverlabel: { font: { family: css("--font"), size: 16 } },
  };
  pendingPlot = Plotly.react(plotEl, traces, layout, { displayModeBar: false, responsive: true, scrollZoom: false, plotGlPixelRatio: Math.max(2, devicePixelRatio) })
    .then(() => Plotly.Plots.resize(plotEl));
  return pendingPlot;
}
let pendingPlot = null;

/* ---------- torre giratoria de la portada ----------
   Render propio en canvas (sin Plotly): proyecta la nube girando sobre su eje vertical,
   con z-buffer para que la estructura tape los puntos y daños de atrás. */

/* overlays: grupos de puntos dibujados encima de la nube, cada uno {pts, color, r, bounds}.
   bounds: el encuadre los incluye (p. ej. las cámaras alrededor de la torre). */
function turntable(canvas, overlays = [], secondsPerTurn = 32) {
  const P = D.nube.xyz, C = D.nube.rgb, N = P.length;
  let x0 = 0, y0 = 0;
  for (const [x, y] of P) { x0 += x; y0 += y; }
  x0 /= N; y0 /= N;
  let R = 0, zmin = Infinity, zmax = -Infinity;
  const extent = (pts) => pts.forEach(([x, y, z]) => {
    R = Math.max(R, Math.hypot(x - x0, y - y0)); zmin = Math.min(zmin, z); zmax = Math.max(zmax, z);
  });
  extent(P);
  overlays.filter((o) => o.bounds).forEach((o) => extent(o.pts));
  const zc = (zmin + zmax) / 2, elev = 0.16, ce = Math.cos(elev), se = Math.sin(elev);
  const ctx = canvas.getContext("2d");
  let w = 0, h = 0, img, zbuf, raf = 0;
  const t0 = performance.now();
  const observer = REDUCE ? new ResizeObserver(() => frame(t0)) : null;

  function frame(now) {
    const dpr = Math.max(1, devicePixelRatio);
    const W2 = Math.round(canvas.clientWidth * dpr), H2 = Math.round(canvas.clientHeight * dpr);
    if (!W2 || !H2) return;
    if (W2 !== w || H2 !== h) {
      w = canvas.width = W2; h = canvas.height = H2;
      img = ctx.createImageData(w, h); zbuf = new Float32Array(w * h);
    }
    const a = ((REDUCE ? 0 : now - t0) / 1000) * (2 * Math.PI / secondsPerTurn), ca = Math.cos(a), sa = Math.sin(a);
    const scale = Math.min((w * 0.96) / (2 * R), (h * 0.95) / ((zmax - zmin) * ce + 2 * R * se));
    const cx = w / 2, cy = h / 2, px = Math.max(1, Math.round(1.3 * dpr));
    const buf = img.data;
    buf.fill(0); zbuf.fill(Infinity);
    const project = (x, y, z) => {
      x -= x0; y -= y0; z -= zc;
      const xr = x * ca - y * sa, yr = x * sa + y * ca;
      return [cx + xr * scale, cy - (z * ce + yr * se) * scale, yr * ce - z * se];
    };
    for (let i = 0; i < N; i++) {
      const [u, v, d] = project(P[i][0], P[i][1], P[i][2]);
      const u0 = u | 0, v0 = v | 0;
      for (let dy = 0; dy < px; dy++) {
        const yy = v0 + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = 0; dx < px; dx++) {
          const xx = u0 + dx;
          if (xx < 0 || xx >= w) continue;
          const k = yy * w + xx;
          if (d < zbuf[k]) {
            zbuf[k] = d;
            const o = k * 4;
            buf[o] = C[3 * i]; buf[o + 1] = C[3 * i + 1]; buf[o + 2] = C[3 * i + 2]; buf[o + 3] = 255;
          }
        }
      }
    }
    ctx.putImageData(img, 0, 0);
    const tol = 0.06;                          // un punto tapado por la estructura no se dibuja
    for (const o of overlays) {
      ctx.fillStyle = o.color;
      ctx.beginPath();
      const r = o.r * dpr;
      for (const [x, y, z] of o.pts) {
        const [u, v, d] = project(x, y, z);
        if (u < 0 || u >= w || v < 0 || v >= h || d > zbuf[(v | 0) * w + (u | 0)] + tol) continue;
        ctx.moveTo(u + r, v);
        ctx.arc(u, v, r, 0, 2 * Math.PI);
      }
      ctx.fill();
    }
    if (!REDUCE) raf = requestAnimationFrame(frame);
  }
  raf = requestAnimationFrame(frame);
  observer?.observe(canvas);
  return () => { cancelAnimationFrame(raf); observer?.disconnect(); };
}
let stepCleanup = null;

/* ---------- dataset (ejemplos precalculados en data/dataset.js, ver build_dataset.py) ---------- */

const DS = window.DATASET;
const DS_GROUPS = [
  { id: "reales", label: "Fotos reales", sub: "Así llegan del dron",
    stats: () => [["Fotos de dron", fmt(DS.totales.fotos)], ["Torres", fmt(DS.totales.torres)]],
    legend: () => [] },
  { id: "sam", label: "Etiquetas de SAM 3", sub: `Prompt: “${DS.prompt}”`,
    stats: () => [["Máscaras automáticas", fmt(DS.totales.fotos), "tower"], ["Revisadas después a mano", fmt(DS.totales.mascaras_revisadas), "pink"]],
    legend: () => [[css("--tower"), "Torre según SAM 3"]] },
  { id: "mano", label: "Etiquetas a mano", sub: "Máscara revisada y centros de cada daño",
    stats: () => [["Fotos con centros a mano", fmt(DS.totales.revisadas), "pink"], ["Centros marcados", fmt(DS.totales.centros), "pink"]],
    legend: () => [[css("--tower"), "Máscara revisada y rellenada"], [css("--manual"), "Centro de un daño, marcado a mano"]] },
  { id: "sinteticas", label: "Daño sintético", sub: "Daños pintados sobre fotos reales",
    stats: () => [["Fotos sintéticas", fmt(DS.totales.sinteticas), "damage"], ["Daños pintados", fmt(DS.totales.trazos), "damage"]],
    legend: () => [[css("--synthetic"), "Daño pintado (su centro se agrega a las etiquetas)"]] },
];

/* ---------- pasos ---------- */

const STEPS = [
  {
    nav: "Inicio", cover: true,
    render() {
      cover.innerHTML = `
        <div class="hero">
          <div class="hero-copy">
            <p class="eyebrow">Trabajo final <span>/</span> Visión artificial</p>
            <h1>Inspección de torres <em>con drones.</em></h1>
            <p class="intro">Seguí una foto de dron desde el vuelo hasta el mapa 3D con cada desprendimiento de pintura de la estructura.</p>
            <div class="cta-row">
              <button class="cta" id="start">Empezar el recorrido ${ARROW}</button>
              <button class="cta ghost" id="pipeline">Realizar inferencia ${ARROW}</button>
            </div>
            <div class="mode-switch" id="mode-switch" role="group" aria-label="Cómo avanzan el recorrido y la inferencia">
              <span class="mode-label">Avance del recorrido y la inferencia</span>
              <div class="mode-options">
                <button type="button" data-mode="auto">Automático</button>
                <button type="button" data-mode="manual">Manual, con flechas</button>
              </div>
            </div>
          </div>
          <figure class="tower-orbit">
            <canvas id="turn" role="img" aria-label="Reconstrucción giratoria de T02 con las posiciones de las cámaras a su alrededor"></canvas>
            <figcaption>
              <strong>Cámaras del dron</strong>
              <span><i style="background:var(--camera)"></i>Gran angular</span>
              <span><i style="background:var(--tele)"></i>Teleobjetivo</span>
              <span><i style="background:var(--accent)"></i>Alta resolución</span>
            </figcaption>
          </figure>
          <dl class="summary">
            <div><dt>Fotos de dron registradas</dt><dd>${fmt(T.fotos_registradas)}</dd></div>
            <div><dt>Puntos en la reconstrucción</dt><dd>${fmt(D.nube.puntos)}</dd></div>
            <div><dt>Daños ubicados en 3D</dt><dd>${fmt(T.danos)}</dd></div>
          </dl>
        </div>`;
      $("#start").onclick = () => go(1);
      cover.querySelectorAll("#mode-switch [data-mode]").forEach((b) => { b.onclick = () => setTourMode(b.dataset.mode === "manual"); });
      setTourMode(manualTour);
      $("#pipeline").onclick = () => {
        const p = document.documentElement.dataset.palette;
        location.href = "pipeline.html" + (p && p !== "original" ? `?paleta=${encodeURIComponent(p)}` : "");
      };
      const cams = D.camaras.centros.filter((c) => Math.hypot(c[0], c[1]) < 4.5);
      const lens = (ids, color) => ({ pts: cams.filter((c) => ids.includes(c[3])), color, r: 2.4, bounds: true });
      stepCleanup = turntable($("#turn"), [lens([2, 3], css("--camera")), lens([1], css("--tele")), lens([4], css("--accent"))]);
    },
  },
  {
    nav: "Captura", kicker: "CAPTURA",
    title: "Un dron recorre la torre",
    lead: `Se tomaron ${fmt(T.fotos_registradas)} fotos desde distintas alturas y ángulos. Seguimos una de ellas por todo el proceso.`,
    hint: "Buscamos los puntos donde la pintura se desprendió de la estructura.",
    stats: () => [["Cámara", `${D.foto.modelo} · ${D.foto.focal35} mm`, "", true], ["Resolución", `${D.foto.w} × ${D.foto.h}`, "", true],
      ["Altura del dron", D.foto.altura != null ? `${fmt(D.foto.altura)} m` : "—", "", true], ["Hora", (D.foto.fecha || "").slice(11, 16), "", true]],
    render() {
      stage.dataset.view = "photo"; drawPhoto();
      tag(`${D.foto.nombre.replace(".JPG", "")} · ${W} × ${H} px`, "left:2rem;bottom:2rem");
    },
  },
  {
    nav: "Dataset", kicker: "DATASET",
    title: "Con qué aprendieron los modelos",
    lead: `${fmt(DS.totales.fotos)} fotos de dron de ${DS.totales.torres} torres. SAM 3 propuso dónde está la torre, revisamos y marcamos los daños a mano, y sumamos fotos con daño sintético.`,
    hint: "Tocá cada tipo de muestra para ver ejemplos",
    render() {
      stage.dataset.view = "dataset";
      photo.innerHTML = "";
      // Se precargan las 16 imágenes para que cambiar de tipo no muestre cuadros vacíos.
      for (const t of Object.values(DS.grupos).flat()) new Image().src = t.src;
      const grid = html("div", { class: "ds-grid" });
      hud.appendChild(grid);
      const tabs = html("div", { class: "ds-tabs", role: "tablist", "aria-label": "Tipos de muestra" });
      const legend = html("div", { class: "legend" });
      controls.append(tabs, legend);
      const [tw, th] = DS.tile;
      const show = (k) => {
        const g = DS_GROUPS[k];
        [...tabs.children].forEach((b, j) => b.setAttribute("aria-selected", String(j === k)));
        grid.innerHTML = "";
        for (const t of DS.grupos[g.id]) {
          const fig = html("figure", { class: "ds-tile" }, `<img src="${t.src}" alt="" decoding="async">`);
          if (t.cross || t.ring) {
            const svg = el("svg", { viewBox: `0 0 ${tw} ${th}`, preserveAspectRatio: "xMidYMid slice", "aria-hidden": "true" }, fig);
            for (const [x, y] of t.cross || []) el("path", { d: `M${x - 16} ${y}H${x + 16}M${x} ${y - 16}V${y + 16}`, class: "man" }, svg);
            for (const [x, y] of t.ring || []) el("circle", { cx: x, cy: y, r: 42, class: "ds-ring" }, svg);
          }
          fig.appendChild(html("figcaption", { class: "tag" }, t.tag));
          grid.appendChild(fig);
        }
        setStats(g.stats());
        legend.innerHTML = legendHtml(g.legend());
      };
      // En el recorrido automático los tipos se muestran solos, hasta que se toca uno.
      let k = 0, timer = null;
      const stop = () => { clearInterval(timer); timer = null; };
      DS_GROUPS.forEach((g, j) => {
        const b = html("button", { class: "ds-tab", type: "button", role: "tab" }, `<span>${g.label}</span><small>${g.sub}</small>`);
        b.onclick = () => { stop(); k = j; show(k); };
        tabs.appendChild(b);
      });
      show(0);
      if (!manualTour) timer = setInterval(() => { k = (k + 1) % DS_GROUPS.length; show(k); }, Math.floor(TOUR_MS / DS_GROUPS.length) - 200);
      stepCleanup = stop;
    },
  },
  {
    nav: "Segmentación", kicker: "SEGMENTACIÓN",
    title: "¿Qué es torre y qué es fondo?",
    lead: "Un modelo de segmentación pinta cada píxel de la torre del frente. Desde acá, el pasto, los camiones y las estructuras del fondo quedan afuera.",
    hint: "Arrastrá sobre la foto para comparar",
    stats: () => {
      // Porcentaje de recortes (ventanas) que tocan la torre: los demás no pasan al detector.
      const v = D.recortes.ventanas, n = v.filter((w) => w[4]).length, k = n / v.length;
      const de = (m) => `<small style="font-size:.5em;color:var(--muted)"> ${m} de ${v.length}</small>`;
      return [["Recortes con torre", pct(k) + de(n), "tower"], ["Se descartan", pct(1 - k) + de(v.length - n)]];
    },
    render() {
      stage.dataset.view = "photo";
      const base = drawPhoto();
      const clip = el("clipPath", { id: "cut" }, el("defs", {}, photo));
      const rect = el("rect", { x: 0, y: 0, width: W, height: H }, clip);
      el("rect", { x: 0, y: 0, width: W, height: H, class: "shade", "clip-path": "url(#cut)" }, base);
      el("image", { href: D.mascara.src, x: 0, y: 0, width: W, height: H, "clip-path": "url(#cut)" }, base);
      const line = el("line", { y1: 0, y2: H, class: "divider" }, photo);
      tag("FOTO ORIGINAL", "left:2rem;top:2rem");
      tag("MÁSCARA · TORRE DEL FRENTE", "right:2rem;top:2rem", "tower");
      const knob = html("div", { "aria-hidden": "true", style: "position:absolute;top:50%;width:6.4rem;height:6.4rem;margin:-3.2rem 0 0 -3.2rem;border-radius:50%;background:#fff;box-shadow:0 .6rem 2.4rem rgb(0 0 0 / .45);display:grid;place-items:center;pointer-events:none" },
        '<svg viewBox="0 0 24 24" style="width:3rem;height:3rem"><path d="M9 6l-6 6 6 6M15 6l6 6-6 6" stroke="#0B0F12" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>');
      hud.appendChild(knob);
      const set = (x) => {
        x = Math.max(0, Math.min(W, x));
        rect.setAttribute("x", x); rect.setAttribute("width", W - x);
        line.setAttribute("x1", x); line.setAttribute("x2", x);
        knob.style.left = `${(100 * x) / W}%`;
      };
      let dragging = false;
      photo.style.cursor = "ew-resize";
      photo.onpointerdown = (e) => { dragging = true; photo.setPointerCapture(e.pointerId); set(toSvg(e).x); };
      photo.onpointermove = (e) => { if (dragging) set(toSvg(e).x); };
      photo.onpointerup = () => { dragging = false; };
      let t0 = null;
      const anim = (t) => {
        t0 ??= t;
        const k = Math.min((t - t0) / 1400, 1);
        if (!dragging) set(W * (1 - 0.42 * (1 - (1 - k) ** 3)));
        if (k < 1 && current === 3) requestAnimationFrame(anim);
      };
      requestAnimationFrame(anim);
      controls.append(html("div", { class: "card row-card" }, `<span class="k">MODELO</span><span class="v">${D.mascara.modelo ?? "YOLO-seg"} · una máscara por foto</span>`));
    },
  },
  {
    nav: "Recortes", kicker: "RECORTES",
    title: "Mirar de cerca, por partes",
    lead: `Los daños miden pocos píxeles: si se achica la foto, desaparecen. Se recorre en ventanas de ${D.recortes.ventana} px que se solapan y solo se analizan las que tocan la torre.`,
    hint: "Tocá una ventana celeste para verla como la ve el modelo",
    stats: () => {
      const v = D.recortes.ventanas;
      return [["Ventanas analizadas", `${v.filter((w) => w[4]).length}<small style="font-size:.5em;color:var(--muted)"> / ${v.length}</small>`, "tower"],
        ["Solapamiento", `${D.recortes.ventana - D.recortes.paso}<small style="font-size:.5em;color:var(--muted)"> px</small>`]];
    },
    render() {
      stage.dataset.view = "photo";
      const base = drawPhoto();
      el("image", { href: D.mascara.src, x: 0, y: 0, width: W, height: H, opacity: 0.3 }, base);
      tag(`VENTANAS DE ${D.recortes.ventana} px · PASO ${D.recortes.paso} px`, "left:2rem;top:2rem");
      const g = el("g", {}, photo);
      const pick = (r, w) => {
        g.querySelectorAll(".active").forEach((n) => n.classList.remove("active"));
        r.classList.add("active");
        showInset(w.slice(0, 4), `<span>ENTRADA DEL DETECTOR</span><b>${w[2]} × ${w[3]} px</b>`);
      };
      const ex = D.recortes.ejemplo, n = D.recortes.ventanas.length;
      D.recortes.ventanas.forEach((w, i) => {
        const r = el("rect", { x: w[0] + 10, y: w[1] + 10, width: w[2] - 20, height: w[3] - 20, class: "win sel", opacity: 0 }, g);
        setTimeout(() => {
          if (current !== 4) return;
          r.setAttribute("opacity", 1);
          if (!w[4]) setTimeout(() => r.setAttribute("class", "win"), 700);
        }, 90 * i);
        if (w[4]) r.onclick = () => pick(r, w);
        if (w[0] === ex.x0 && w[1] === ex.y0) setTimeout(() => current === 4 && pick(r, w), 90 * n + 300);
      });
    },
  },
  {
    nav: "Detección", kicker: "DETECCIÓN",
    title: "Encontrar cada desprendimiento",
    lead: D.deteccion.modelo === "resnet18_t01_t04_100_real_100_edited"
      ? "El detector de centros se entrenó con 100 fotos reales y otras 100 fotos reales editadas con daños sintéticos. Ajustá el umbral para explorar sus detecciones."
      : "Una red neuronal marca el centro de cada desprendimiento de pintura y le asigna una confianza. Vos elegís cuán segura tiene que estar.",
    hint: "Mové el umbral o tocá un punto para ampliarlo",
    render() {
      stage.dataset.view = "photo";
      let thr = D.deteccion.umbral, manual = false, layer, man, zoom = null;
      const ex = D.recortes.ejemplo;
      const loupe = () => {
        const b = zoom ? zoom.box : [ex.x0, ex.y0, ex.w, ex.h];
        const n = D.deteccion.centros.filter(([x, y, c]) => c >= thr && x >= b[0] && x < b[0] + b[2] && y >= b[1] && y < b[1] + b[3]).length;
        showInset(b, `<span>${zoom ? zoom.title : "ZOOM · 1024 × 1024 px"}</span><b>${n} PUNTOS</b>`,
          (s) => { drawCenters(s, thr, 12); if (manual) drawManual(s, 22); });
      };
      const redraw = () => {
        layer?.remove();
        layer = drawCenters(photo, thr);
        layer.onclick = (e) => {
          const i = e.target.dataset.i;
          if (i == null) return;
          const [x, y, c] = D.deteccion.centros[i];
          layer.querySelectorAll(".focus").forEach((n) => { n.classList.remove("focus"); n.setAttribute("r", 19); });
          e.target.classList.add("focus");
          e.target.setAttribute("r", 32);
          zoom = { box: around(x, y), title: `CONFIANZA ${c.toFixed(2)}` };
          loupe();
        };
        setStats([["Puntos aceptados", fmt(D.deteccion.centros.filter((c) => c[2] >= thr).length), "damage"],
          ["Marcados a mano", fmt(D.deteccion.manual.length), "pink"]]);
        loupe();
      };
      drawPhoto();
      el("rect", { x: ex.x0, y: ex.y0, width: ex.w, height: ex.h, class: "frame" }, photo);
      tag("CENTER-VOTING · RESNET18 + FPN", "left:2rem;top:2rem");
      redraw();
      controls.append(
        slider("Umbral de confianza", { min: D.deteccion.umbral_minimo ?? 0.4, max: 0.99, step: 0.01, value: thr }, [(D.deteccion.umbral_minimo ?? 0.4).toFixed(2) + " · MÁS PUNTOS", "0.99 · MÁS SEGUROS"], (v) => { thr = v; redraw(); }),
        toggle("Comparar con lo marcado a mano", false, (on) => {
          manual = on;
          if (on) man = drawManual(photo); else man?.remove();
          loupe();
        }),
        html("div", { class: "legend" }, legendHtml([[css("--damage"), "Detectado por el modelo"], [css("--manual"), "Marcado a mano"]])));
    },
  },
  {
    nav: "3D", kicker: "RECONSTRUCCIÓN 3D",
    title: "La torre en 3D",
    lead: "Con todas las fotos, COLMAP calcula desde dónde se sacó cada una y reconstruye la torre como una nube de puntos.",
    hint: "Arrastrá de costado para girar la torre y hacia arriba o abajo para recorrerla; pellizcá para acercar",
    stats: () => [["Puntos de la torre", fmt(D.nube.puntos)], ["Fotos ubicadas", fmt(T.fotos_registradas), "amber"]],
    render() {
      const cams = NEAR_CAMS;
      const colors = { 1: css("--tele"), 2: css("--camera"), 3: css("--camera"), 4: css("--accent") };
      plot3d([
        cloudTrace(),
        { type: "scatter3d", mode: "markers", x: col(cams, 0), y: col(cams, 1), z: col(cams, 2),
          marker: { size: 3, color: cams.map((c) => colors[c[3]]) },
          text: cams.map((c) => LENSES[c[3]]), hovertemplate: "%{text}<extra></extra>" },
      ], { x: 0.95, y: -0.95, z: 0.3 });
      legendBox([[css("--camera"), "Gran angular 24 mm"], [css("--tele"), "Tele 70 mm"], [css("--accent"), "Alta resolución"]]);
      tag(`NUBE DENSA · ${fmt(D.nube.puntos)} PUNTOS`, "left:2.4rem;top:2.4rem");
    },
  },
  {
    nav: "Fusión", kicker: "FUSIÓN 2D → 3D",
    title: "Del píxel a la torre",
    lead: "Juntando la detección con la reconstrucción, cada daño de cada foto se ubica en un lugar exacto de la estructura.",
    hint: "Tocá un punto amarillo para ver de dónde viene en la foto",
    render() {
      const F = D.fusion, c = D.camaras.foto[0];
      let all = false, howto, legend;
      const inPhoto = (focus) => showInset([0, 0, W, H], `<span>NUESTRA FOTO</span><b>${F.px.length} CENTROS</b>`, (s) => {
        F.px.forEach(([x, y], i) => el("circle", { cx: x, cy: y, r: i === focus ? 60 : 30, class: i === focus ? "dot focus" : "dot" }, s));
      }, "top-left");
      const draw = () => {
        const traces = [cloudTrace(all ? 0.55 : 0.4), frustumTrace(css("--frustum"))];
        if (all) {
          const pick = (v) => F.danos.filter((_, i) => F.confirmado[i] === v);
          const single = pick(0), conf = pick(1);
          traces.push(
            { type: "scatter3d", mode: "markers", x: col(single, 0), y: col(single, 1), z: col(single, 2),
              marker: { size: 2.6, color: css("--damage"), opacity: 0.75 }, hoverinfo: "skip" },
            { type: "scatter3d", mode: "markers", x: col(conf, 0), y: col(conf, 1), z: col(conf, 2),
              marker: { size: 3.8, color: css("--ok") }, hoverinfo: "skip" });
        } else {
          traces.push(
            { type: "scatter3d", mode: "lines", ...segments(F.xyz.map((p) => [c, p])),
              line: { color: css("--damage"), width: 1.5 }, opacity: 0.4, hoverinfo: "skip" },
            { type: "scatter3d", mode: "markers", x: col(F.xyz, 0), y: col(F.xyz, 1), z: col(F.xyz, 2),
              marker: { size: 3.6, color: css("--damage"), line: { color: "#000", width: 1 } }, hoverinfo: "none" });
        }
        plot3d(traces, all ? { x: 0.95, y: -0.95, z: 0.3 } : { x: 0.85, y: -0.85, z: 0.25 }).then(() => {
          plotEl.removeAllListeners?.("plotly_click");
          plotEl.on("plotly_click", (ev) => {
            const p = ev.points[0];
            if (!all && p.curveNumber === 3) inPhoto(p.pointNumber);
          });
        });
        howto?.remove(); legend?.remove();
        if (!all) {
          howto = html("div", { class: "howto" }, [
            "Cada centro de la foto sale como un rayo desde la cámara.",
            "Donde el rayo toca la nube de puntos, ahí está el daño.",
            "Si otras fotos ven el mismo punto, el daño queda confirmado.",
          ].map((t, i) => `<div><b>0${i + 1}</b>${t}</div>`).join(""));
          hud.appendChild(howto);
        }
        legend = html("div", { class: "legend-box" }, legendHtml(all
          ? [[css("--ok"), "Confirmado por 2 fotos o más"], [css("--damage"), "Visto en una sola foto"]]
          : [[css("--damage"), "Daños de nuestra foto"], [css("--frustum"), "Cámara del dron"]]));
        hud.appendChild(legend);
        inset.hidden = all;
        if (!all) inPhoto();
      };
      const seg = html("div", { class: "segmented", role: "group", "aria-label": "Qué mostrar" },
        '<button aria-pressed="true">Nuestra foto</button><button aria-pressed="false">Toda la torre</button>');
      const [b1, b2] = seg.querySelectorAll("button");
      const setView = (v) => { all = v; b1.setAttribute("aria-pressed", String(!v)); b2.setAttribute("aria-pressed", String(v)); draw(); };
      b1.onclick = () => setView(false);
      b2.onclick = () => setView(true);
      const rows = [[`Centros detectados en ${T.fotos} fotos`, T.detecciones], ["Ubicados sobre la torre", T.ubicadas],
        ["Daños distintos en 3D", T.danos], ["Confirmados por 2 fotos o más", T.confirmados]];
      controls.append(seg,
        html("div", { class: "funnel" }, rows.map(([t, v], i) => `<div class="f ${i === 3 ? "last" : ""}">
          <div><span>${t}</span><b>${fmt(v)}</b></div>
          <span class="bar" style="width:${(100 * v) / T.detecciones}%;opacity:${[0.45, 0.65, 1, 1][i]}"></span></div>`).join("")));
      if (F.visor) {
        controls.append(html("a", { class: "link", href: F.visor, target: "_blank", rel: "noopener" }, "Abrir el visor completo de daños"));
      }
      draw();
    },
  },
  {
    nav: "Resultado", cover: true,
    render() {
      const tiles = [[fmt(T.fotos_registradas), "FOTOS DE DRON"], [fmt(D.nube.puntos), "PUNTOS EN LA TORRE 3D"],
        [fmt(T.detecciones), "CENTROS DETECTADOS"], [fmt(T.ubicadas), "UBICADOS SOBRE LA TORRE"],
        [fmt(T.danos), "DAÑOS DISTINTOS EN 3D", "amber"], [fmt(T.confirmados), "CONFIRMADOS POR VARIAS FOTOS", "blue"]];
      cover.innerHTML = `
        <div class="result">
          <div class="result-copy">
            <p class="kicker">Resultado</p>
            <h1>De fotos sueltas a un <em>mapa</em> de la torre</h1>
            <p class="intro">En lugar de revisar cientos de fotos a mano, mantenimiento recibe la torre en 3D con cada desprendimiento de pintura ubicado.</p>
            <dl class="tiles">${tiles.map(([v, t, c]) => `<div class="${c || ""}"><dt>${t}</dt><dd>${v}</dd></div>`).join("")}</dl>
          </div>
          <figure class="result-plate">
            <img src="data/torre_danos.png" alt="Torre en 3D con todos los daños ubicados">
            <figcaption class="legend">${legendHtml([[css("--ok"), "Confirmado por varias fotos"], [css("--damage"), "Visto en una sola foto"]])}</figcaption>
          </figure>
        </div>
        <footer class="result-footer">
          <p class="credit">Universidad de San Andrés · Visión Artificial I308 · 2026</p>
          <button class="nav primary" id="restart">${RESTART}Volver al inicio</button>
        </footer>`;
      $("#restart").onclick = () => go(0);
    },
  },
];

/* ---------- navegación ---------- */

let current = -1;
let idleTimer = null, autoTimer = null;

/* Avance del recorrido: manual (flechas y botones) o automático (cada paso pasa solo al
   siguiente después de TOUR_MS; las flechas siguen funcionando). Es la única opción de avance:
   se guarda en el navegador y la página de inferencia la lee al abrirse. */
const TOUR_MS = 12000;
let manualTour = localStorage.getItem("tv-avance") === "manual", tourTimer = null;
function setTourMode(manual) {
  manualTour = manual;
  localStorage.setItem("tv-avance", manual ? "manual" : "auto");
  document.querySelectorAll("#mode-switch [data-mode]").forEach((b) => b.setAttribute("aria-pressed", String((b.dataset.mode === "manual") === manual)));
  if (manual || !autoTimer) poke();
  scheduleTour();
}
function scheduleTour() {
  clearTimeout(tourTimer);
  tourTimer = null;
  // el avance cuenta como actividad (así el modo vidriera no corta el recorrido a la mitad)
  if (!manualTour && !autoTimer && current > 0 && current < STEPS.length - 1) tourTimer = setTimeout(() => { poke(); go(current + 1); }, TOUR_MS);
}

function setStats(items) {
  statsEl.innerHTML = items.map(([t, v, cls, small]) =>
    `<div class="${cls || ""}"><dd class="${small ? "small" : ""}">${v}</dd><dt>${t}</dt></div>`).join("");
}

STEPS.slice(1).forEach((s, k) => {
  const b = html("button", {}, `<span class="n">0${k + 1}</span>${s.nav}`);
  b.onclick = () => go(k + 1);
  stepsNav.appendChild(b);
});
$(".brand").onclick = () => go(0);


/* ---------- transición entre pasos ----------
   Sale: la escena se corre y se apaga, el texto sube y se desvanece.
   Entra: la escena llega desde el lado del avance y el texto aparece en cascada. */

const REDUCE = matchMedia("(prefers-reduced-motion: reduce)").matches;
const EASE_OUT = "cubic-bezier(.16,.84,.3,1)";
let goToken = 0;
const panelParts = () => [...document.querySelector(".panel").children].filter((e) => e.childNodes.length);
const stopAnims = (els) => els.forEach((e) => e.getAnimations().forEach((a) => a.cancel()));

async function go(i) {
  i = Math.max(0, Math.min(STEPS.length - 1, i));
  if (i === current) return;
  const first = current < 0, dir = first ? 1 : Math.sign(i - current);
  current = i;
  scheduleTour();
  const token = ++goToken;
  [...stepsNav.children].forEach((b, k) => { b.setAttribute("aria-current", k + 1 === i ? "step" : "false"); b.classList.toggle("on", k + 1 === i); b.classList.toggle("done", k + 1 < i); });

  const moving = [stage, cover, ...panelParts()];
  stopAnims(moving);
  if (!first && !REDUCE) {
    const outs = [stage, cover].map((e) => e.animate(
      [{ opacity: 1, transform: "none" }, { opacity: 0, transform: `translateX(${-dir * 2.4}rem)` }],
      { duration: 260, easing: "cubic-bezier(.4,0,1,1)", fill: "forwards" }));
    panelParts().forEach((e, k) => outs.push(e.animate(
      [{ opacity: 1, transform: "none" }, { opacity: 0, transform: "translateY(-1.2rem)" }],
      { duration: 200, delay: 25 * k, easing: "ease-in", fill: "forwards" })));
    await Promise.all(outs.map((a) => a.finished.catch(() => {})));
    if (token !== goToken) return;
  }
  pendingPlot = null;
  renderStep(i);
  stopAnims([stage, cover, ...panelParts()]);
  if (pendingPlot) {
    // El primer dibujo 3D bloquea la página: se espera con la escena oculta y recién después entra.
    const hide = [stage, ...panelParts()];
    hide.forEach((e) => { e.style.opacity = 0; });
    await pendingPlot.catch(() => {});
    hide.forEach((e) => { e.style.opacity = ""; });
    if (token !== goToken) return;
  }
  if (REDUCE) return;
  const s = STEPS[i];
  if (s.cover) {
    [...cover.children].forEach((e, k) => e.animate(
      [{ opacity: 0, transform: "translateY(3rem)", filter: "blur(6px)" }, { opacity: 1, transform: "none", filter: "blur(0)" }],
      { duration: 850, delay: 90 * k, easing: EASE_OUT, fill: "backwards" }));
  } else {
    stage.animate(
      [{ opacity: 0, transform: `translateX(${dir * 4}rem) scale(1.015)` }, { opacity: 1, transform: "none" }],
      { duration: 750, easing: EASE_OUT });
    panelParts().forEach((e, k) => e.animate(
      [{ opacity: 0, transform: "translateY(2.4rem)" }, { opacity: 1, transform: "none" }],
      { duration: 620, delay: 120 + 70 * k, easing: EASE_OUT, fill: "backwards" }));
  }
}

function renderStep(i) {
  const s = STEPS[i];
  stepCleanup?.();
  stepCleanup = null;
  app.dataset.mode = s.cover ? "cover" : "step";
  app.dataset.step = i;
  if (matchMedia("(max-width: 850px)").matches) {
    window.scrollTo(0, 0);
    const active = stepsNav.children[Math.max(0, i - 1)];
    stepsNav.scrollLeft = active.offsetLeft - stepsNav.offsetLeft - stepsNav.clientWidth / 2 + active.offsetWidth / 2;
  }
  hud.innerHTML = "";
  controls.innerHTML = "";
  inset.hidden = true;
  photo.onpointerdown = photo.onpointermove = photo.onpointerup = null;
  photo.style.cursor = "";
  if (!s.cover) {
    $("#kicker").innerHTML = `<span>0${i} / 0${STEPS.length - 1}</span> ${s.kicker}`;
    $("#progress").value = i;
    $("#progress").max = STEPS.length - 1;
    $("#title").textContent = s.title;
    $("#lead").textContent = s.lead;
    $("#hint").textContent = s.hint || "";
    setStats(typeof s.stats === "function" ? s.stats() : []);
    const next = STEPS[i + 1].nav;
    $("#next").innerHTML = `${next === "3D" ? "Reconstrucción 3D" : next}${ARROW}`;
  }
  s.render();
}

$("#prev").onclick = () => go(current - 1);
$("#next").onclick = () => go(current + 1);
document.addEventListener("keydown", (e) => {
  if (e.target.closest("select, input")) return;
  if (e.key === "ArrowRight") go(current + 1);
  if (e.key === "ArrowLeft") go(current - 1);
});

/* ---------- modo vidriera ---------- */

function stopAuto() { clearInterval(autoTimer); autoTimer = null; }
function startAuto() {
  idleTimer = null;
  if (manualTour) return;
  autoTimer = setInterval(() => go((current + 1) % STEPS.length), AUTO_MS);
  go(0);
}
function poke() {
  if (autoTimer) stopAuto();
  clearTimeout(idleTimer);
  idleTimer = manualTour ? null : setTimeout(startAuto, IDLE_MS);
}
["pointerdown", "keydown", "wheel"].forEach((ev) => document.addEventListener(ev, poke, { capture: true }));

const palette = $("#palette");
const pageUrl = new URL(location.href);
const requestedPalette = pageUrl.searchParams.get("paleta");
if ([...palette.options].some((option) => option.value === requestedPalette)) {
  palette.value = requestedPalette;
}
document.documentElement.dataset.palette = palette.value;
palette.onchange = () => {
  document.documentElement.dataset.palette = palette.value;
  if (palette.value === "original") pageUrl.searchParams.delete("paleta");
  else pageUrl.searchParams.set("paleta", palette.value);
  // Algunos navegadores restringen replaceState al abrir el HTML como archivo local.
  try { history.replaceState(null, "", pageUrl); } catch {}
  renderStep(current);
};

go(0);
poke();
