/* "Ejecutar pipeline": fichero de fotos del vuelo (izquierda) y foto elegida (centro).
   Rueda hacia adelante (o flechas, o deslizar) recorre las fichas; tocar una foto la
   lleva al centro de la página. Las fotos vienen de data/pipeline.js (ver build_pipeline.py). */
"use strict";

const FOTOS = window.PIPELINE.fotos;
const $ = (s) => document.querySelector(s);
const fmt = (n, d = 0) => Number(n).toLocaleString("es-AR", { minimumFractionDigits: d, maximumFractionDigits: d });
const deck = $("#deck"), frame = $("#frame"), shownImg = $("#shown-img");
const VISIBLE = 5;            // fichas que se ven detrás de la actual
const PASSED = 3;             // fichas ya pasadas que siguen a la vista adelante
const REDUCE = matchMedia("(prefers-reduced-motion: reduce)").matches;
let active = 0, chosen = -1, swiped = false;

/* La paleta elegida en la portada viaja en la URL (?paleta=…). */
const palette = new URL(location.href).searchParams.get("paleta");
if (palette) {
  document.documentElement.dataset.palette = palette;
  for (const a of [$("#home"), $("#back")]) a.href = `index.html?paleta=${encodeURIComponent(palette)}`;
}

const num = (i) => String(i + 1).padStart(2, "0");
const cards = FOTOS.map((f, i) => {
  const card = document.createElement("button");
  card.type = "button";
  card.className = "card";
  card.setAttribute("aria-label", `Mostrar en el centro la foto ${i + 1} de ${FOTOS.length}`);
  card.innerHTML = `<span class="tab" style="left:${3 + (i % 4) * 22}%">${num(i)}</span>
    <img src="${f.src}" alt="" decoding="async">`;
  const img = card.querySelector("img");
  if (img.complete) img.classList.add("ok");
  else img.onload = () => img.classList.add("ok");
  card.onclick = () => {
    if (swiped) { swiped = false; return; }        // el gesto de deslizar no cuenta como toque
    show(i);
  };
  deck.appendChild(card);
  return card;
});

/* Posición de cada ficha según cuántas hay entre ella y la actual (donde está parada la
   rueda). El mazo ya está inclinado en CSS: las de atrás van hacia el fondo (z negativo)
   y suben; las ya pasadas quedan adelante, caídas hacia el que mira. Las dos se ven un
   poco borrosas, y la actual se levanta por encima de todas. */
function layout() {
  cards.forEach((card, i) => {
    const rel = i - active;
    const jitter = rel !== 0 ? (((i * 37) % 7) - 3) * 0.3 : 0;   // el mazo no queda perfecto
    const r = Math.abs(rel);
    const hidden = rel > VISIBLE || rel < -PASSED;
    let t;
    if (rel === 0) t = "translate3d(0, -7rem, 2rem) scale(1.04)";          // la actual sobresale
    else if (rel > 0) {
      const k = Math.min(r, VISIBLE);                                         // atrás: escalonadas hacia arriba
      t = `translate3d(${jitter}rem, ${-k * 3.4}rem, ${-k * 6.5}rem)`;
    } else {
      const k = Math.min(r, PASSED);                                          // pasadas: caen hacia el que mira
      t = `translate3d(${jitter}rem, ${6 + k * 2.6}rem, ${k * 4.5}rem) rotateX(${-18 - k * 7}deg)`;
    }
    card.style.transform = t;
    card.style.opacity = hidden ? 0 : rel === 0 ? 1 : rel > 0 ? 1 - r * 0.1 : 0.9 - r * 0.14;
    card.style.filter = rel === 0 ? "none"
      : `blur(${(Math.min(r, VISIBLE) * 0.7).toFixed(1)}px) brightness(${1 - r * 0.04}) saturate(${1 - r * 0.1})`;
    card.style.zIndex = 100 - rel;
    card.style.pointerEvents = hidden ? "none" : "auto";
    card.tabIndex = rel === 0 ? 0 : -1;
    card.classList.toggle("front", rel === 0);
    card.classList.toggle("chosen", i === chosen);
  });
}

function go(i) {
  i = Math.max(0, Math.min(FOTOS.length - 1, i));
  if (i === active) return;
  active = i;
  layout();
}

/* Mostrar en el centro: la foto vuela desde su ficha hasta el recuadro del medio
   (técnica FLIP: se mide dónde está la ficha y dónde queda la foto, y se anima la
   diferencia). El resto de la página no cambia. */
function show(i) {
  const wasRunning = running;
  stopFilm();
  go(i);
  if (i === chosen && !wasRunning) return;
  chosen = i;
  layout();
  const f = FOTOS[i];
  shownImg.src = f.src;
  shownImg.alt = `Foto ${i + 1} del vuelo, ${fmt(f.altura, 1)} m de altura`;
  shownImg.hidden = false;
  $("#empty").hidden = true;
  frame.classList.add("has-photo");
  $("#view-meta").innerHTML = `<span>Foto <b>${num(i)}</b> de ${FOTOS.length}</span><span><b>${fmt(f.altura, 1)} m</b> de altura</span>
    <span class="damage"><b>${f.detecciones}</b> desprendimientos</span>`;
  $("#bar").hidden = false;
  $("#run").hidden = !f.seg;                   // sin las imágenes del pipeline no hay nada que ejecutar
  for (const el of [$("#bar")]) { el.classList.remove("reveal"); void el.offsetWidth; el.classList.add("reveal"); }
  if (REDUCE) return;
  const from = cards[i].getBoundingClientRect(), to = frame.getBoundingClientRect();
  shownImg.animate([
    { transform: `translate(${from.left - to.left}px, ${from.top - to.top}px) scale(${from.width / to.width}, ${from.height / to.height})`, borderRadius: "1.6rem" },
    { transform: "none", borderRadius: "0" },
  ], { duration: 620, easing: "cubic-bezier(.2,.8,.2,1)" });
}

/* ---------- Etapa 1 · Segmentación: la foto atraviesa YOLO26M-seg ----------
   Escenario con cuatro capítulos (entrada, capas, prototipos y máscara). Todo lo que se ve son salidas reales de la red para la foto elegida
   (ver build_pipeline.py). Las escenas se arman en un lienzo de 1600 × 720 unidades. */

const film = $("#film"), stage = $("#film-stage"), world = $("#film-world"), lines = $("#film-lines");
const VW = 1600, VH = 720, SVGNS = "http://www.w3.org/2000/svg", EASE = "cubic-bezier(.2,.8,.2,1)";
const ABORT = Symbol("abort");
const LAYER_INFO = {
  0: "Primeros filtros: bordes, colores y texturas finas.",
  1: "Baja otra vez a la mitad y une bordes en trazos.",
  2: "Bloque residual: arma formas simples, barras y cruces.",
  3: "Vuelve a bajar la resolución a la mitad.",
  4: "Partes de la estructura. Esta salida vuelve más tarde por un atajo.",
  5: "Otra reducción a la mitad.",
  6: "Zonas grandes: torre o fondo. También vuelve por un atajo.",
  7: "Última reducción: queda una grilla de 33 × 25.",
  8: "Una visión global, casi sin detalle.",
  9: "Mira el contexto a varias escalas a la vez, con pooling.",
  10: "Atención: cada zona se compara con todas las demás.",
  11: "Empieza el cuello: duplica la resolución para recuperar detalle.",
  12: "Se une con la capa 6, que trae detalle de escala media.",
  13: "Mezcla el contexto con ese detalle.",
  14: "Duplica otra vez la resolución.",
  15: "Se une con la capa 4, que trae detalle fino.",
  16: "Salida fina del cuello: va a la cabeza y arma los prototipos.",
  17: "Vuelve a bajar la resolución para mirar más grande.",
  18: "Se une con la capa 13.",
  19: "Salida media del cuello: va a la cabeza.",
  20: "Baja una vez más.",
  21: "Se une con la capa 10, la de la atención.",
  22: "Salida gruesa del cuello: va a la cabeza.",
};
const sub = (k) => `<sub>${k}</sub>`;
const OPS = {
  Conv: { sym: "∗", name: "Convolución", math: (k) => `h${sub(k)} = SiLU( W ∗ h${sub(k - 1)} + b ),&nbsp; paso 2` },
  C3k2: { sym: "ℱ", name: "Bloque residual", math: (k) => `h${sub(k)} = h${sub(k - 1)} + ℱ( h${sub(k - 1)} )` },
  SPPF: { sym: "𝒫", name: "Pooling piramidal", math: (k) => `h${sub(k)} = W ∗ [ x , 𝒫x , 𝒫²x , 𝒫³x ]` },
  PSA: { sym: "𝒜", name: "Atención", math: (k) => `h${sub(k)} = x + softmax( QKᵀ ⁄ √d ) V` },
  Up: { sym: "↑", name: "Agrandar", math: (k) => `h${sub(k)} = ↑${sub(2)} h${sub(k - 1)}` },
  Cat: { sym: "‖", name: "Concatenar", math: (k) => `h${sub(k)} = [ h${sub(k - 1)} ‖ h${sub(SKIP_FROM[k])} ]` },
  Seg: { sym: "σ", name: "Cabeza", math: () => `M = σ( Σ c${sub("j")} P${sub("j")} )` },
};
let running = false, paused = false, token = 0, frozen = [];

/* Piezas: posiciones en unidades del lienzo, convertidas a porcentajes. */
const P = (v, total) => `${(v / total) * 100}%`;
function put(node, x, y, w, h) {
  Object.assign(node.style, { left: P(x, VW), top: P(y, VH), width: w == null ? "" : P(w, VW), height: h == null ? "" : P(h, VH) });
  world.appendChild(node);
  return node;
}
function pic(src, cls = "f-img") { const i = new Image(); i.src = src; i.className = cls; i.alt = ""; i.decoding = "async"; return i; }
/* Una pieza de un atlas (varias imágenes de un grupo en un solo archivo): un div que
   muestra solo su rectángulo, estirado al tamaño del elemento. */
function tile(dir, a, k, cls = "f-img") {
  const [x, y, w, h] = a.tiles[k], [W, H] = a.size, d = document.createElement("div");
  d.className = `${cls} f-tile`;
  Object.assign(d.style, {
    backgroundImage: `url("${dir}/${a.src}")`,
    backgroundSize: `${(W / w) * 100}% ${(H / h) * 100}%`,
    backgroundPosition: `${W > w ? (x / (W - w)) * 100 : 0}% ${H > h ? (y / (H - h)) * 100 : 0}%`,
  });
  return d;
}
function box(cls, html = "") { const d = document.createElement("div"); d.className = cls; d.innerHTML = html; return d; }

/* Tiempo: todo se puede pausar y cortar al saltar de capítulo. */
function alive(t) { if (t !== token) throw ABORT; }
function wait(ms, t) {
  return new Promise((res) => {
    let left = ms, last = performance.now();
    (function tick(now) {
      if (t !== token) return res();
      if (!paused) left -= now - last;
      last = now;
      left <= 0 ? res() : requestAnimationFrame(tick);
    })(last);
  }).then(() => alive(t));
}
function anim(node, frames, opts, t) {
  const a = node.animate(frames, { duration: 700, easing: EASE, fill: "forwards", ...opts });
  if (paused) a.pause();
  const done = a.finished.catch(() => {}).then(() => alive(t));
  done.catch(() => {});                              // las que no se esperan no dejan errores al cortar
  return done;
}
function line(x1, y1, x2, y2, cls, ms, t) {
  const p = document.createElementNS(SVGNS, "path");
  p.setAttribute("d", `M${x1} ${y1} L${x2} ${y2}`);
  p.setAttribute("pathLength", "1");
  if (cls) p.setAttribute("class", cls);
  p.style.strokeDasharray = "1";
  p.style.strokeDashoffset = "1";
  lines.appendChild(p);
  return anim(p, [{ strokeDashoffset: 1 }, { strokeDashoffset: 0 }], { duration: ms, easing: "cubic-bezier(.4,0,.2,1)" }, t);
}
function caption(title, text) {
  const tt = $("#film-title"), tx = $("#film-text");
  if (tt.innerHTML === title && tx.textContent === text) return;   // mismo texto: no se vuelve a animar
  tt.innerHTML = title; tx.textContent = text;
  for (const el of [tt, tx]) { el.classList.remove("film-swap"); void el.offsetWidth; el.classList.add("film-swap"); }
}
function formula(html) {
  const f = $("#film-formula");
  f.innerHTML = html;
  f.classList.remove("film-swap"); void f.offsetWidth; if (html) f.classList.add("film-swap");
}
function clearStage() { carry3D = null; world.innerHTML = ""; lines.innerHTML = ""; lines.classList.remove("f-fade"); formula(""); }

/* Lugar de la foto al entrar: a la derecha del escenario (ahí la deja el deslizamiento). */
const INPUT_SLOT = [930, 170, 520, 390];

/* 1 · La foto entra: se separa en sus tres planos de color. */
async function sceneInput(t, f) {
  const s = f.seg, d = s.dir;
  caption("La foto entra <br>a la red", `Para la red, la foto es una grilla de números: tres planos de ${s.entrada[1]} × ${s.entrada[0]}, uno por color.`);
  const R = INPUT_SLOT;
  const photo = put(pic(`${d}/entrada.jpg`), ...R);
  await wait(900, t);
  const wrap = put(box("f-stack"), ...R);
  wrap.style.transform = "rotateY(-24deg) rotateX(6deg)";
  const planes = [0, 1, 2].map((c) => {
    const im = tile(d, s.atlas.rgb, c, "f-slice");
    im.style.opacity = 0;
    wrap.appendChild(im);
    return im;
  });
  anim(photo, [{ opacity: 1 }, { opacity: 0 }], { duration: 700 }, t);
  await Promise.all(planes.map((im) => anim(im, [{ opacity: 0 }, { opacity: 1 }], { duration: 700 }, t)));
  await Promise.all(planes.map((im, k) => anim(im, [{ transform: "none" }, { transform: `translate3d(${(k - 1) * 22}%, ${(k - 1) * -14}%, ${(1 - k) * 90}px)` }],
    { duration: 1400, delay: k * 120 }, t)));
  const lab = put(box("f-label", `<b>3 planos</b>rojo · verde · azul`), R[0] + R[2] / 2, R[1] + R[3] + 60);
  anim(lab, [{ opacity: 0 }, { opacity: 1 }], { duration: 600 }, t);
  formula(`x ∈ ℝ<sup>3 × ${s.entrada[1]} × ${s.entrada[0]}</sup>`);
  await wait(2600, t);
}

/* Arquitectura de YOLO26M-seg: los 24 bloques en orden y de dónde toma cada
   concatenación la capa que trae por un atajo. */
const ARCH = ["Conv", "Conv", "C3k2", "Conv", "C3k2", "Conv", "C3k2", "Conv", "C3k2", "SPPF", "PSA",
  "Up", "Cat", "C3k2", "Up", "Cat", "C3k2", "Conv", "Cat", "C3k2", "Conv", "Cat", "C3k2", "Seg"];
const SKIP_FROM = { 12: 6, 15: 4, 18: 13, 21: 10 };
const SKIPS = [[6, 12], [4, 15], [13, 18], [10, 21], [16, 23], [19, 23]];

/* Capa tras capa (sirve para las dos redes): arriba a la derecha, los canales de la
   capa; a la izquierda, su fórmula y su tensor; abajo, la arquitectura completa en
   notación matemática con la capa actual resaltada. Un pulso recorre el diagrama de una
   capa a la siguiente; donde entra un atajo se enciende también su arco. */
async function layersScene(t, cfg) {
  const { nodes, skips, skipFrom, groups, legend, layers, src } = cfg;
  const GW = 736, GH = 372, g = 14, gx = 700, gy = 150;                 // zona de los canales
  const ax0 = 60, slot = (VW - 2 * ax0) / (nodes.length - 1), ay = 598, bw = cfg.bw || 50, bh = 38;
  const ax = (i) => ax0 + i * slot;
  formula("");
  const flow = document.createElementNS(SVGNS, "path");
  flow.setAttribute("d", `M${ax(0)} ${ay} L${ax(nodes.length - 1)} ${ay}`);
  flow.setAttribute("class", "flow");
  lines.appendChild(flow);
  const arcs = {};
  for (const [a, b] of skips) {
    const c = document.createElementNS(SVGNS, "path");
    const top = ay - bh / 2 - 6, peak = top - 26 - Math.min(30, (b - a) * 2.4 * (24 / nodes.length));
    c.setAttribute("d", `M${ax(a)} ${top} C${ax(a)} ${peak}, ${ax(b)} ${peak}, ${ax(b)} ${top}`);
    c.setAttribute("class", "faint");
    c.dataset.to = b;
    lines.appendChild(c);
    arcs[b] = arcs[b] || c;
  }
  const blocks = nodes.map((n, i) => {
    const el = put(box("f-arch", n.sym), ax(i), ay, bw, bh);
    el.title = n.name;
    put(box("f-idx", n.tag ?? String(i)), ax(i), ay + bh / 2 + 8);
    return el;
  });
  const idxs = [...world.querySelectorAll(".f-idx")];
  for (const [label, a, b] of groups) {
    put(box("f-group", label), (ax(a) + ax(b)) / 2, ay + bh / 2 + 34);
    if (b > a) {
      const br = document.createElementNS(SVGNS, "path");
      br.setAttribute("d", `M${ax(a) - 10} ${ay + bh / 2 + 28} L${ax(b) + 10} ${ay + bh / 2 + 28}`);
      br.setAttribute("class", "flow");
      lines.appendChild(br);
    }
  }
  put(box("f-legend", legend.map(([s, n]) => `<span><i>${s}</i>${n}</span>`).join("")), 42, 430, 560);
  world.querySelectorAll(".f-arch, .f-idx, .f-group, .f-legend").forEach((el, k) =>
    el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 400, delay: k * 12, fill: "both" }));
  const math = put(box("f-math"), 42, 262, 600);
  await wait(1100, t);

  const pulse = put(box("f-pulse"), ax(0), ay);
  pulse.style.opacity = 0;
  let cells = [], note = null, link = null, prev = null;
  const highlight = (i) => {
    blocks.forEach((el, k) => { el.classList.toggle("on", k === i); el.classList.toggle("past", k < i); el.classList.remove("src"); });
    idxs.forEach((el, k) => el.classList.toggle("on", k === i));
    Object.values(arcs).forEach((a) => a.setAttribute("class", "faint"));
    if (skipFrom[i] !== undefined) {
      blocks[skipFrom[i]].classList.add("src");
      arcs[i]?.setAttribute("class", "acc");
    }
  };
  const writeMath = (html) => {
    math.innerHTML = html;
    math.classList.remove("film-swap"); void math.offsetWidth; math.classList.add("film-swap");
  };
  const fadeOld = () => cells.concat(note ? [note] : []).forEach((el) =>
    anim(el, [{ opacity: 1, transform: "none" }, { opacity: 0, transform: "translateX(-14%)" }], { duration: 420, easing: "ease-in" }, t).then(() => el.remove(), () => {}));
  for (const [n, c] of layers.entries()) {
    const node = nodes[c.idx], shown = c.n ?? 6;
    caption(cfg.label(c.idx) ? `${cfg.label(c.idx)} · ${node.name}` : node.name, node.info);
    const from = prev === null ? 0 : prev;
    pulse.style.opacity = 1;
    await anim(pulse, [{ left: P(ax(from), VW) }, { left: P(ax(c.idx), VW) }], { duration: 260 + (c.idx - from) * 110 * (24 / nodes.length), easing: "cubic-bezier(.45,0,.25,1)" }, t);
    pulse.style.opacity = 0;
    prev = c.idx;
    highlight(c.idx);
    writeMath(`<p>${node.math(c.idx)}</p><p class="f-shape">${node.out ?? `h${sub(c.idx)}`} ∈ ℝ<sup>${c.canales} × ${c.h} × ${c.w}</sup></p>`);
    fadeOld();
    link?.remove();
    link = document.createElementNS(SVGNS, "path");
    link.setAttribute("d", `M${ax(c.idx)} ${ay - bh / 2 - 12} L${gx + GW / 2} ${gy + GH + 8}`);
    link.setAttribute("class", "acc");
    link.setAttribute("pathLength", "1");
    link.style.strokeDasharray = "1";
    lines.appendChild(link);
    link.animate([{ strokeDashoffset: 1 }, { strokeDashoffset: 0 }], { duration: 450, easing: EASE, fill: "both" });
    const many = c.canales > shown;
    note = put(box("f-note", `<b>${c.canales}</b> ${c.canales > 1 ? "canales" : "canal"} · ${c.w} × ${c.h} px${many ? ` · se ven ${shown}` : ""}`), gx, gy - 36);
    anim(note, [{ opacity: 0 }, { opacity: 1 }], { duration: 450, delay: 200 }, t);
    // Una sola imagen con los canales de la capa en grilla (fondo transparente),
    // ajustada a la zona de la derecha.
    const TW = 264, TH = TW * c.h / c.w, GAP = 16;
    const sw = c.cols * TW + (c.cols - 1) * GAP, sh = c.rows * TH + (c.rows - 1) * GAP;
    const k = Math.min(GW / sw, (GH - (cfg.tags?.[c.idx] ? 40 : 0)) / sh), w = sw * k, h = sh * k;
    const x0 = gx + (GW - w) / 2, y0 = gy + (GH - h) / 2;
    const sheet = put(pic(src(c.idx), "f-sheet"), x0, y0, w, h);
    sheet.style.opacity = 0;
    anim(sheet, [{ opacity: 0, transform: "translateX(6%)" }, { opacity: 1, transform: "none" }], { duration: 700, delay: 180 }, t);
    cells = [sheet];
    for (const [j, label] of (cfg.tags?.[c.idx] || []).entries()) {
      const tx = x0 + ((j % c.cols) * (TW + GAP) + TW / 2) * k, ty = y0 + ((Math.floor(j / c.cols) + 1) * TH + Math.floor(j / c.cols) * GAP) * k + 10;
      const tag = put(box("f-label", `<b>${label}</b>`), tx, ty);
      anim(tag, [{ opacity: 0 }, { opacity: 1 }], { duration: 500, delay: 400 }, t);
      cells.push(tag);
    }
    await wait(n === 0 ? 3000 : (cfg.hold || 2000), t);
  }
  return { pulse, prev, ax, highlight, writeMath, drop: () => { link?.remove(); fadeOld(); } };
}

/* 2 · Capas de YOLO26M-seg, y al final la cabeza que junta las tres salidas del cuello. */
async function sceneLayers(t, f) {
  const s = f.seg;
  const nodes = ARCH.map((name, i) => ({ ...OPS[name], info: LAYER_INFO[i] }));
  const end = await layersScene(t, {
    nodes, skips: SKIPS, skipFrom: SKIP_FROM, layers: s.capas, src: (k) => `${s.dir}/L${k}.webp`,
    groups: [["Backbone", 0, 10], ["Cuello", 11, 22], ["Cabeza", 23, 23]],
    legend: Object.values(OPS).map((o) => [o.sym, o.name.toLowerCase()]), label: (k) => `Capa ${k}`,
  });
  const { pulse, prev, ax } = end;
  pulse.style.opacity = 1;
  await anim(pulse, [{ left: P(ax(prev), VW) }, { left: P(ax(ARCH.length - 1), VW) }], { duration: 500, easing: "cubic-bezier(.45,0,.25,1)" }, t);
  pulse.style.opacity = 0;
  end.highlight(ARCH.length - 1);
  lines.querySelectorAll("path.faint").forEach((a) => { if (a.dataset.to === "23") a.setAttribute("class", "acc"); });
  end.drop();
  end.writeMath(`<p>${OPS.Seg.math()}</p><p class="f-shape">usa h${sub(16)}, h${sub(19)} y h${sub(22)}</p>`);
  caption("Y al final, <br>la cabeza", "Cada capa resume un poco más: de colores a bordes, de bordes a formas, de formas a “acá hay una torre”. La cabeza junta las tres salidas del cuello y arma la máscara.");
  await wait(3600, t);
}

/* 3 · Prototipos: 32 patrones con su peso se funden en la máscara suave. */
async function sceneProtos(t, f) {
  const s = f.seg, d = s.dir, n = s.protos[2];
  caption("32 patrones <br>de máscara", `La red arma ${n} prototipos de ${s.protos[0]} × ${s.protos[1]}. Para la torre calcula un peso por cada uno: amarillo suma, azul resta.`);
  const cw = 112, chh = 85, gx = 16, gy = 34, x0 = 590, y0 = 150, thumbs = [];
  for (let k = 0; k < n; k++) {
    const x = x0 + (k % 8) * (cw + gx), y = y0 + Math.floor(k / 8) * (chh + gy);
    const im = put(tile(d, s.atlas.protos, k), x, y, cw, chh);
    im.style.opacity = 0;
    thumbs.push([im, x, y]);
    anim(im, [{ opacity: 0, transform: "scale(.7)" }, { opacity: 1, transform: "none" }], { duration: 500, delay: k * 35 }, t);
  }
  await wait(n * 35 + 700, t);
  const weights = s.coefs.map((c, k) => {
    const [, x, y] = thumbs[k];
    const w = put(box(`f-weight ${c < 0 ? "neg" : "pos"}`, `${c > 0 ? "+" : ""}${fmt(c, 1)}`), x + cw / 2, y + chh + 6);
    w.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 400, delay: k * 25, fill: "both" });
    return w;
  });
  await wait(n * 25 + 1400, t);
  formula("M = σ( <b>Σ</b><sub>k</sub> c<sub>k</sub> · P<sub>k</sub> )");
  caption("Se suman <br>con sus pesos", "Cada prototipo se multiplica por su peso y se suman. Una sigmoide lo vuelve probabilidad: cuanto más claro, más seguro de que es torre.");
  weights.forEach((w) => w.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 400, fill: "forwards" }));
  const T = [250, 300];
  await Promise.all(thumbs.map(([im, x, y], k) => anim(im,
    [{ transform: "none", opacity: 1 }, { transform: `translate(${((T[0] - x - cw / 2) / cw) * 100}%, ${((T[1] - y - chh / 2) / chh) * 100}%) scale(.3)`, opacity: 0 }],
    { duration: 1100, delay: k * 22, easing: "cubic-bezier(.5,0,.3,1)" }, t)));
  const soft = put(pic(`${d}/suave.webp`), T[0] - 180, T[1] - 135 + 120, 360, 270);
  await anim(soft, [{ opacity: 0, transform: "scale(.6)" }, { opacity: 1, transform: "none" }], { duration: 900 }, t);
  await wait(2600, t);
}

/* 4 · Máscara: la torre se pinta sobre la foto, dentro de su caja. */
async function sceneMask(t, f) {
  const s = f.seg, d = s.dir;
  caption("La torre, <br>separada", `Se queda lo que supera el 50 %, dentro de la caja detectada (confianza ${fmt(s.conf, 2)}). La torre ocupa el ${Math.round(s.cobertura * 100)} % de la foto; el resto se descarta.`);
  const R = [640, 130, 600, 450];
  const photo = put(pic(f.src), ...R);
  await anim(photo, [{ opacity: 0 }, { opacity: 1 }], { duration: 600 }, t);
  const mask = put(pic(`${d}/mascara.png`, "f-img"), ...R);
  mask.style.boxShadow = "none";
  formula("M &gt; 0,5");
  await anim(mask, [{ clipPath: "inset(0 100% 0 0)" }, { clipPath: "inset(0 0% 0 0)" }], { duration: 1600, easing: "cubic-bezier(.4,0,.2,1)" }, t);
  const [x0, y0, x1, y1] = s.caja;
  const bx = put(box("f-box"), R[0] + x0 * R[2], R[1] + y0 * R[3], (x1 - x0) * R[2], (y1 - y0) * R[3]);
  const tag = put(box("f-tag", `torre · ${fmt(s.conf, 2)}`), R[0] + x0 * R[2], R[1] + y0 * R[3] - 34);
  for (const el of [bx, tag]) el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 500, fill: "both" });
  await wait(3000, t);
}

/* ---------- Etapa 2 · Recortes ---------- */

const winRect = (w, f, R) => [R[0] + (w[0] / f.w) * R[2], R[1] + (w[1] / f.h) * R[3], (w[2] / f.w) * R[2], (w[3] / f.h) * R[3]];

/* 1 · ¿Por qué recortar? El mismo daño con la foto achicada y a resolución completa. */
async function sceneWhy(t, f) {
  const r = f.recortes, z = r.zoom, d = f.seg.dir;
  caption("¿Por qué <br>recortar?", `Los desprendimientos miden pocos píxeles. Si la foto entera se achica a ${f.seg.entrada[0]} px de ancho para la red, casi desaparecen.`);
  const PH = [60, 300, 400, 300];
  await anim(put(pic(f.src), ...PH), [{ opacity: 0 }, { opacity: 1 }], { duration: 500 }, t);
  const mx = PH[0] + z.pt[0] * PH[2], my = PH[1] + z.pt[1] * PH[3];
  const ring = put(box("f-ring"), mx - 14, my - 14, 28, 28);
  anim(ring, [{ opacity: 0, transform: "scale(2)" }, { opacity: 1, transform: "none" }], { duration: 600 }, t);
  const A = [620, 150, 400, 400], B = [1110, 150, 400, 400];
  line(mx + 14, my, A[0], A[1] + A[3] / 2, "faint", 600, t);
  await wait(500, t);
  const low = put(pic(`${d}/zoom_low.webp`, "f-img f-px"), ...A);
  await anim(low, [{ opacity: 0, transform: "scale(.9)" }, { opacity: 1, transform: "none" }], { duration: 700 }, t);
  put(box("f-note", `foto achicada · el daño en <b>${z.bajo} × ${z.bajo}</b> px`), A[0], A[1] + A[3] + 16);
  put(box("f-ring big"), A[0] + A[2] / 2 - 40, A[1] + A[3] / 2 - 40, 80, 80);
  await wait(1600, t);
  caption("Mejor, <br>por partes", "Recortando la foto en partes, cada recorte entra a la red con todos sus píxeles: el mismo daño se ve nítido.");
  line(A[0] + A[2] + 20, A[1] + A[3] / 2, B[0] - 20, B[1] + B[3] / 2, "hot", 500, t);
  const full = put(pic(`${d}/zoom_full.webp`), ...B);
  await anim(full, [{ opacity: 0, transform: "scale(.9)" }, { opacity: 1, transform: "none" }], { duration: 700 }, t);
  put(box("f-note", `recorte · el daño en <b>${z.lado} × ${z.lado}</b> px`), B[0], B[1] + B[3] + 16);
  put(box("f-ring big"), B[0] + B[2] / 2 - 40, B[1] + B[3] / 2 - 40, 80, 80);
  await wait(3000, t);
}

/* 2 · La grilla: ventanas de 1024 px que se solapan. */
const GRID_PH = [720, 90, 640, 480];
function drawWindows(f, style) {
  return f.recortes.ventanas.map((w) => {
    const el = put(box("f-win" + (style ? ` ${style(w)}` : "")), ...winRect(w, f, GRID_PH));
    return el;
  });
}
async function sceneGrid(t, f) {
  const r = f.recortes;
  caption("Una grilla <br>de ventanas", `Es la grilla de SAHI (Slicing Aided Hyper Inference): la foto de ${f.w} × ${f.h} se recorre con ventanas de ${r.ventana} px que avanzan de a ${r.paso} y se solapan ${r.ventana - r.paso} px, así ningún daño queda cortado.`);
  const photo = put(pic(f.src), ...GRID_PH);
  await anim(photo, [{ opacity: 0 }, { opacity: 1 }], { duration: 500 }, t);
  const wins = drawWindows(f);
  wins.forEach((el, k) => { el.style.opacity = 0; anim(el, [{ opacity: 0, transform: "scale(.94)" }, { opacity: 1, transform: "none" }], { duration: 420, delay: k * 120 }, t); });
  const count = put(box("f-note"), GRID_PH[0], GRID_PH[1] + GRID_PH[3] + 16);
  for (let k = 1; k <= wins.length; k++) { count.innerHTML = `<b>${k}</b> ventanas de ${r.ventana} × ${r.ventana} px`; await wait(120, t); }
  formula(`${r.ventana} px − ${r.paso} px = <b>${r.ventana - r.paso}</b> px de solapamiento`);
  await wait(3000, t);
}

/* 3 · Solo donde hay torre: la máscara descarta las ventanas de puro fondo. */
async function sceneSelect(t, f) {
  const r = f.recortes, n = r.ventanas.filter((w) => w[4]).length;
  caption("Solo donde <br>hay torre", "Lo que le agregamos a SAHI: con la máscara de la segmentación se descartan las ventanas que solo ven fondo. Menos trabajo y menos falsas alarmas.");
  put(pic(f.src), ...GRID_PH);
  const mask = put(pic(`${f.seg.dir}/mascara.png`, "f-img"), ...GRID_PH);
  mask.style.boxShadow = "none";
  const wins = drawWindows(f);
  await anim(mask, [{ opacity: 0 }, { opacity: 1 }], { duration: 800 }, t);
  await wait(500, t);
  r.ventanas.forEach((w, k) => setTimeout(() => wins[k].classList.add(w[4] ? "keep" : "off"), k * 90));
  await wait(r.ventanas.length * 90 + 600, t);
  await anim(mask, [{ opacity: 1 }, { opacity: .35 }], { duration: 600 }, t);
  put(box("f-note", `<b>${n} de ${r.ventanas.length}</b> ventanas tocan la torre`), GRID_PH[0], GRID_PH[1] + GRID_PH[3] + 16);
  formula(`${r.ventanas.length} → <b>${n}</b> recortes`);
  await wait(3000, t);
}

/* 4 · A la red: las ventanas elegidas salen de la foto como recortes. */
async function sceneCrops(t, f) {
  const r = f.recortes, d = f.seg.dir;
  const kept = r.ventanas.map((w, k) => [w, k]).filter(([w]) => w[4]);
  caption("Cada recorte, <br>a la red", `Las ${kept.length} ventanas elegidas se recortan a resolución completa, ${r.ventana} × ${r.ventana} px cada una: son las entradas del detector.`);
  const photo = put(pic(f.src), ...GRID_PH);
  const wins = drawWindows(f, (w) => (w[4] ? "keep" : "off"));
  await wait(700, t);
  const cols = 6, ts = 128, tg = 14, x0 = 700, y0 = 160;
  anim(photo, [{ opacity: 1 }, { opacity: 0 }], { duration: 900, delay: 300 }, t);
  wins.forEach((el) => anim(el, [{ opacity: 1 }, { opacity: 0 }], { duration: 500 }, t));
  await Promise.all(kept.map(([w, k], q) => {
    const from = winRect(w, f, GRID_PH), x = x0 + (q % cols) * (ts + tg), y = y0 + Math.floor(q / cols) * (ts + tg);
    const crop = put(tile(d, r.atlas, q), ...from);
    return anim(crop, [
      { left: P(from[0], VW), top: P(from[1], VH), width: P(from[2], VW), height: P(from[3], VH) },
      { left: P(x, VW), top: P(y, VH), width: P(ts, VW), height: P(ts, VH) },
    ], { duration: 1100, delay: 400 + q * 70, easing: "cubic-bezier(.65,0,.35,1)" }, t);
  }));
  const rows = Math.ceil(kept.length / cols);
  put(box("f-note", `<b>${kept.length}</b> recortes de ${r.ventana} × ${r.ventana} px → detector`), x0, y0 + rows * (ts + tg) + 4);
  formula(`x<sub>k</sub> ∈ ℝ<sup>3 × ${r.ventana} × ${r.ventana}</sup>,&nbsp; k = 1 … ${kept.length}`);
  await wait(3400, t);
}

/* ---------- Etapa 3 · Detección (center-voting) ---------- */

function svg(tag, attrs, cls) {
  const n = document.createElementNS(SVGNS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (cls) n.setAttribute("class", cls);
  lines.appendChild(n);
  return n;
}
const pop = (n, delay, t, ms = 380) =>
  anim(n, [{ opacity: 0, transform: "scale(0)" }, { opacity: 1, transform: "none" }], { duration: ms, delay, easing: "cubic-bezier(.3,1.6,.5,1)" }, t);
const fadeIn = (n, ms, t, delay = 0) => anim(n, [{ opacity: 0 }, { opacity: 1 }], { duration: ms, delay }, t);
/* Un punto del recorte (coordenadas 0–1) dentro de un rectángulo del lienzo. */
const at = (R, u, v) => [R[0] + u * R[2], R[1] + v * R[3]];

/* Arquitectura del detector de centros: ResNet18 (stem y C2–C5), la pirámide FPN que
   baja de P5 a P2 sumando cada escala por un atajo, el refinado y las dos cabezas. */
const DET_NODES = [
  { sym: "∗", tag: "h", name: "Stem", out: "h", math: () => `h = maxpool( ReLU( BN( W<sub>7×7</sub> ∗ x ) ) )`,
    info: "Primeros filtros de la ResNet18 y dos reducciones: el recorte de 1024 px pasa a una grilla de 256 × 256." },
  { sym: "ℛ", tag: "C2", name: "Bloque residual", out: `C${sub(2)}`, math: () => `C${sub(2)} = ReLU( h + ℱ(h) )`,
    info: "Bordes y texturas finas. Acá todavía se distingue la pintura descascarada del metal sano." },
  { sym: "ℛ", tag: "C3", name: "Bloque residual", out: `C${sub(3)}`, math: () => `C${sub(3)} = ReLU( ↓C${sub(2)} + ℱ(C${sub(2)}) ),&nbsp; paso 2`,
    info: "Baja a la mitad y arma formas: barras, uniones, manchas." },
  { sym: "ℛ", tag: "C4", name: "Bloque residual", out: `C${sub(4)}`, math: () => `C${sub(4)} = ReLU( ↓C${sub(3)} + ℱ(C${sub(3)}) ),&nbsp; paso 2`,
    info: "Partes más grandes de la estructura, con menos detalle." },
  { sym: "ℛ", tag: "C5", name: "Bloque residual", out: `C${sub(5)}`, math: () => `C${sub(5)} = ReLU( ↓C${sub(4)} + ℱ(C${sub(4)}) ),&nbsp; paso 2`,
    info: "La visión más global: 32 × 32 celdas que miran zonas amplias. Es el único bloque de la ResNet que se reentrenó para los daños." },
  { sym: "⊕", tag: "P5", name: "Pirámide (FPN)", out: `P${sub(5)}`, math: () => `P${sub(5)} = W${sub(5)} ∗ C${sub(5)}`,
    info: "Empieza la pirámide: una convolución 1 × 1 lleva C5 a 128 canales." },
  { sym: "⊕", tag: "P4", name: "Pirámide (FPN)", out: `P${sub(4)}`, math: () => `P${sub(4)} = W${sub(4)} ∗ C${sub(4)} + ↑${sub(2)}P${sub(5)}`,
    info: "Agranda P5 al doble y le suma C4, que llega por un atajo: contexto global con más detalle." },
  { sym: "⊕", tag: "P3", name: "Pirámide (FPN)", out: `P${sub(3)}`, math: () => `P${sub(3)} = W${sub(3)} ∗ C${sub(3)} + ↑${sub(2)}P${sub(4)}`,
    info: "Suma C3: el contexto baja hacia más resolución." },
  { sym: "⊕", tag: "P2", name: "Pirámide (FPN)", out: `P${sub(2)}`, math: () => `P${sub(2)} = W${sub(2)} ∗ C${sub(2)} + ↑${sub(2)}P${sub(3)}`,
    info: "Suma C2: un mapa de 256 × 256 que sabe qué hay alrededor y dónde está cada borde." },
  { sym: "∗", tag: "F", name: "Refinado", out: "F", math: () => `F = ReLU( GN( W<sub>3×3</sub> ∗ P${sub(2)} ) )`,
    info: "Una convolución 3 × 3 mezcla cada celda con sus vecinas y deja todo listo para las dos cabezas." },
  { sym: "σ", tag: "s", name: "Puntaje", out: "s", math: () => `s = σ( g(F) )`,
    info: "Una salida por celda: ¿hay un centro de daño cerca? Es el mapa de calor." },
  { sym: "Δ", tag: "Δ", name: "Desplazamiento", out: "Δ", math: () => `Δ = ( Δx, Δy ) = h(F)`,
    info: "Dos salidas por celda: cuánto moverse en x y en y hasta el centro. Son las flechas de los votos." },
];

/* 1 · Capas del detector: el recorte atraviesa la ResNet18, la FPN y las cabezas. */
async function sceneDetLayers(t, f) {
  const e = f.deteccion;
  const end = await layersScene(t, {
    nodes: DET_NODES, skips: [[3, 6], [2, 7], [1, 8], [9, 11]], skipFrom: { 6: 3, 7: 2, 8: 1, 11: 9 },
    layers: e.capas, src: (k) => `${f.seg.dir}/D${k}.webp`, bw: 58, hold: 2600,
    groups: [["ResNet18", 0, 4], ["FPN", 5, 8], ["Cabezas", 9, 11]],
    legend: [["∗", "convolución"], ["ℛ", "bloque residual"], ["⊕", "suma de escalas"], ["σ", "puntaje"], ["Δ", "desplazamiento"]],
    label: (k) => (k ? DET_NODES[k].tag : ""), tags: { 11: ["Δx", "Δy"] },
  });
  end.drop();
  end.highlight(DET_NODES.length);
  end.writeMath(`<p>( s , Δ ) = f<sub>θ</sub>( x )</p><p class="f-shape">x ∈ ℝ<sup>3 × ${e.caja[3]} × ${e.caja[2]}</sup> → ${e.celdas[1]} × ${e.celdas[0]} celdas</p>`);
  caption("Del recorte <br>al voto", "La ResNet18 resume el recorte; la FPN devuelve ese resumen a alta resolución sumando cada escala; y las dos cabezas dicen, celda por celda, si hay daño cerca y hacia dónde está su centro.");
  await wait(3600, t);
}

/* 1 · Mapa de calor: el recorte entra al detector y sale un puntaje por celda. */
async function sceneHeat(t, f) {
  const e = f.deteccion, d = f.seg.dir;
  caption("¿Hay un daño <br>cerca?", `El detector (ResNet18 + FPN) mira el recorte y responde en una grilla de ${e.celdas[0]} × ${e.celdas[1]} celdas, una cada ${e.paso} px: qué tan probable es que haya un centro de daño cerca.`);
  const A = [600, 140, 400, 400], B = [1140, 140, 400, 400];
  await anim(put(pic(`${d}/det_crop.webp`), ...A), [{ opacity: 0, transform: "scale(.94)" }, { opacity: 1, transform: "none" }], { duration: 600 }, t);
  put(box("f-note", `recorte · ${e.caja[2]} × ${e.caja[3]} px`), A[0], A[1] + A[3] + 16);
  await wait(500, t);
  line(A[0] + A[2] + 18, A[1] + A[3] / 2, B[0] - 18, B[1] + B[3] / 2, "acc", 600, t);
  fadeIn(put(box("f-label", `<b>f<sub>θ</sub></b>ResNet18 + FPN`), (A[0] + A[2] + B[0]) / 2, A[1] + A[3] / 2 + 14), 500, t);
  await wait(650, t);
  const hm = put(pic(`${d}/det_heat.webp`), ...B);
  await anim(hm, [{ clipPath: "inset(0 100% 0 0)" }, { clipPath: "inset(0 0 0 0)" }], { duration: 2000, easing: "cubic-bezier(.45,0,.55,1)" }, t);
  put(box("f-note", `puntaje · ${e.celdas[0]} × ${e.celdas[1]} celdas`), B[0], B[1] + B[3] + 16);
  formula(`s = σ(f<sub>θ</sub>(x)) ∈ [0, 1]<sup>${e.celdas[1]} × ${e.celdas[0]}</sup>`);
  await wait(1800, t);
  caption("Donde se enciende, <br>hay daño", "Superpuesto al recorte, el mapa se enciende justo sobre los desprendimientos de pintura.");
  const over = put(pic(`${d}/det_heat.webp`, "f-img f-blend"), ...B);
  await anim(over, [{ left: P(B[0], VW) }, { left: P(A[0], VW) }], { duration: 1300, easing: "cubic-bezier(.65,0,.35,1)" }, t);
  const z = e.zona, [zx, zy] = at(A, z[0], z[1]);
  await pop(put(box("f-win keep"), zx, zy, z[2] * A[2], z[2] * A[3]), 300, t);
  await wait(2600, t);
}

/* 2 · Votos: en una zona chica, cada celda encendida apunta al centro que cree ver. */
async function sceneVotes(t, f) {
  const e = f.deteccion, d = f.seg.dir, z = e.zona;
  caption("Cada celda <br>vota", "Una celda encendida no es el centro: predice un desplazamiento Δ hacia el centro del daño y vota ahí. Los votos de muchas celdas caen en el mismo lugar.");
  const S = [620, 260, 240, 240], Z = [950, 80, 540, 540];
  put(pic(`${d}/det_crop.webp`), ...S);
  const [zx, zy] = at(S, z[0], z[1]), zs = z[2] * S[2];
  put(box("f-win keep"), zx, zy, zs, zs);
  await wait(300, t);
  line(zx + zs, zy, Z[0], Z[1], "faint", 500, t);
  line(zx + zs, zy + zs, Z[0], Z[1] + Z[3], "faint", 500, t);
  await anim(put(pic(`${d}/det_zone.webp`), ...Z), [{ opacity: 0, transform: "scale(.92)" }, { opacity: 1, transform: "none" }], { duration: 700 }, t);
  const cell = (e.paso / (z[2] * e.caja[2])) * Z[2];
  const field = [...e.campo].sort((a, b) => a[4] - b[4]);
  // Las celdas encendidas, coloreadas por su puntaje.
  const cells = field.map(([cx, cy, , , s]) => {
    const [x, y] = at(Z, cx, cy);
    const r = svg("rect", { x: x - cell / 2, y: y - cell / 2, width: cell, height: cell }, "cell");
    r.style.fillOpacity = (0.15 + 0.6 * s).toFixed(2);
    r.style.opacity = 0;
    return r;
  });
  cells.forEach((r, k) => fadeIn(r, 300, t, k * (900 / cells.length)));
  put(box("f-note", `<b>${field.length}</b> celdas con s ≥ 0.3`), Z[0], Z[1] + Z[3] + 16);
  await wait(1400, t);
  formula(`v = ${e.paso} · (c + Δ)`);
  // Las flechas: de cada celda a su voto, las más seguras al final.
  const span = 2600 / field.length;
  await Promise.all(field.map(([cx, cy, vx, vy, s], k) => {
    const [x1, y1] = at(Z, cx, cy), [x2, y2] = at(Z, vx, vy);
    const p = svg("path", { d: `M${x1} ${y1} L${x2} ${y2}`, pathLength: 1 }, "arrow");
    p.style.strokeDasharray = "1"; p.style.strokeDashoffset = "1"; p.style.opacity = (0.25 + 0.75 * s).toFixed(2);
    const tip = svg("circle", { cx: x2, cy: y2, r: 4.5 }, "tip");
    tip.style.opacity = 0;
    anim(p, [{ strokeDashoffset: 1 }, { strokeDashoffset: 0 }], { duration: 650, delay: k * span }, t);
    return anim(tip, [{ opacity: 0 }, { opacity: (0.3 + 0.7 * s).toFixed(2) }], { duration: 250, delay: k * span + 600 }, t);
  }));
  cells.forEach((r) => anim(r, [{ opacity: 1 }, { opacity: .35 }], { duration: 800 }, t));
  caption("Los votos <br>se apilan", "Las flechas convergen como un campo vectorial: donde se amontonan los votos está el centro del desprendimiento.");
  await wait(3200, t);
}

/* 3 · Fusión: los votos firmes del recorte se juntan en un centro por daño. */
async function sceneMerge(t, f) {
  const e = f.deteccion, d = f.seg.dir;
  caption("Votos que <br>se juntan", `Quedan los votos con puntaje ≥ ${e.umbral}. El más seguro absorbe a sus vecinos a menos de ${e.radio} px: lo que sobrevive es un centro por daño.`);
  const C = [700, 90, 540, 540];
  const crop = put(pic(`${d}/det_crop.webp`), ...C);
  await fadeIn(crop, 500, t);
  const cx = 1420, count = put(box("f-count", `<b>${e.votos.length}</b>votos`), cx, 250);
  fadeIn(count, 400, t);
  const dots = e.votos.map(([u, v]) => {
    const [x, y] = at(C, u, v);
    const n = svg("circle", { cx: x, cy: y, r: 3.2 }, "vote");
    n.style.opacity = 0;
    return n;
  });
  const step = Math.min(8, 1400 / dots.length);
  await Promise.all(dots.map((n, k) => pop(n, k * step, t, 260)));
  await wait(700, t);
  formula(`‖v<sub>i</sub> − v<sub>j</sub>‖ &lt; ${e.radio} px &nbsp;⇒&nbsp; <b>un solo centro</b>`);
  // Cada voto viaja a su centro.
  await Promise.all(e.votos.map(([u, v, o], k) => {
    const [x, y] = at(C, u, v), [X, Y] = at(C, e.centros[o][0], e.centros[o][1]);
    return anim(dots[k], [{ transform: "none" }, { transform: `translate(${X - x}px, ${Y - y}px)`, opacity: 0.25 }],
      { duration: 1000, delay: (k % 40) * 12, easing: "cubic-bezier(.65,0,.35,1)" }, t);
  }));
  const centers = e.centros.map(([u, v]) => { const [x, y] = at(C, u, v); const n = svg("circle", { cx: x, cy: y, r: 7 }, "center"); n.style.opacity = 0; return n; });
  dots.forEach((n) => anim(n, [{ opacity: .25 }, { opacity: 0 }], { duration: 400 }, t));
  await Promise.all(centers.map((n, k) => pop(n, k * 40, t)));
  count.innerHTML = `<b>${e.centros.length}</b>centros`;
  count.classList.remove("film-swap"); void count.offsetWidth; count.classList.add("film-swap");
  put(box("f-note", `${e.votos.length} votos → <b>${e.centros.length}</b> centros`), C[0], C[1] + C[3] + 16);
  await wait(3200, t);
}

/* 4 · Toda la foto: lo mismo en cada recorte, y los centros vuelven a la foto. */
async function scenePhoto(t, f) {
  const e = f.deteccion, n = e.foto.length;
  caption("Toda <br>la foto", "Lo mismo en cada recorte. Los votos se fusionan sobre la foto completa: un daño que ven dos ventanas solapadas da un solo centro.");
  await fadeIn(put(pic(f.src), ...GRID_PH), 500, t);
  const W = winRect(e.caja, f, GRID_PH);
  await pop(put(box("f-win keep"), ...W), 0, t, 500);
  const local = e.centros.map(([u, v]) => { const [x, y] = at(W, u, v); const c = svg("circle", { cx: x, cy: y, r: 4.5 }, "center"); c.style.opacity = 0; return c; });
  await Promise.all(local.map((c, k) => pop(c, k * 30, t)));
  await wait(700, t);
  local.forEach((c) => c.remove());
  const [ox, oy] = [W[0] + W[2] / 2, W[1] + W[3] / 2];
  const pts = e.foto.map(([u, v, s]) => [...at(GRID_PH, u, v), s]).sort((a, b) => Math.hypot(a[0] - ox, a[1] - oy) - Math.hypot(b[0] - ox, b[1] - oy));
  const note = put(box("f-note"), GRID_PH[0], GRID_PH[1] + GRID_PH[3] + 16);
  const far = Math.hypot(...pts.at(-1).slice(0, 2).map((v, i) => v - [ox, oy][i])) || 1;
  await Promise.all(pts.map(([x, y], k) => {
    const c = svg("circle", { cx: x, cy: y, r: 4.5 }, "center");
    c.style.opacity = 0;
    const delay = (Math.hypot(x - ox, y - oy) / far) * 2200;
    setTimeout(() => { if (running) note.innerHTML = `<b>${k + 1}</b> centros de daño`; }, delay);
    return pop(c, delay, t);
  }));
  note.innerHTML = `<b>${n}</b> centros de daño en la foto · conf ≥ ${e.umbral}`;
  await wait(3600, t);
}

/* ---------- Versión rápida: una escena por etapa ----------
   Para la inferencia en vivo: la foto se transforma sin pausas largas (unos 6 s por
   etapa). Cada etapa se puede ver en detalle desde la barra. */

/* Segmentación: la foto entra, cuatro capas clave se encienden y sale la máscara. */
async function fastSeg(t, f) {
  const s = f.seg, d = s.dir;
  caption("La torre, <br>separada del fondo", `YOLO26M-seg mira la foto capa por capa y marca qué píxeles son torre (confianza ${fmt(s.conf, 2)}).`);
  // Usa todo el escenario: la foto baja debajo del texto, las capas en una columna alta en
  // el medio y la máscara grande a la derecha.
  const A = [60, 255, 470, 352], B = [1000, 190, 560, 420];
  const photo = put(pic(f.src), ...INPUT_SLOT);
  await anim(photo, [
    { left: P(INPUT_SLOT[0], VW), top: P(INPUT_SLOT[1], VH), width: P(INPUT_SLOT[2], VW), height: P(INPUT_SLOT[3], VH) },
    { left: P(A[0], VW), top: P(A[1], VH), width: P(A[2], VW), height: P(A[3], VH) },
  ], { duration: 650, easing: "cubic-bezier(.65,0,.35,1)" }, t);
  // Cuatro capas, de bordes a "acá hay una torre": se encienden una tras otra.
  const picks = [[0, "bordes"], [4, "partes"], [8, "visión global"], [16, "salida"]];
  const LX = 600, LW = 330, LH = 165, LG = 4, LY = 360 - (picks.length * (LH + LG) - LG) / 2;
  line(A[0] + A[2] + 8, A[1] + A[3] / 2, LX - 8, A[1] + A[3] / 2, "faint", 400, t);
  for (const [k, [idx, what]] of picks.entries()) {
    const y = LY + k * (LH + LG);
    const sh = put(pic(`${d}/L${idx}.webp`, "f-sheet"), LX, y, LW, LH - 22);
    const lb = put(box("f-note", `capa ${idx} · ${what}`), LX, y + LH - 20);
    anim(sh, [{ opacity: 0, transform: "translateX(-8%)" }, { opacity: 1, transform: "none" }], { duration: 380 }, t);
    anim(lb, [{ opacity: 0 }, { opacity: 1 }], { duration: 300 }, t);
    await wait(520, t);
  }
  line(LX + LW + 8, B[1] + B[3] / 2, B[0] - 8, B[1] + B[3] / 2, "acc", 400, t);
  await wait(250, t);
  put(pic(f.src), ...B);
  const mask = put(pic(`${d}/mascara.png`, "f-img"), ...B);
  mask.style.boxShadow = "none";
  await anim(mask, [{ clipPath: "inset(0 100% 0 0)" }, { clipPath: "inset(0 0% 0 0)" }], { duration: 1300, easing: "cubic-bezier(.4,0,.2,1)" }, t);
  put(box("f-note", `torre · <b>${Math.round(s.cobertura * 100)} %</b> de la foto`), B[0], B[1] + B[3] + 14);
  await wait(2000, t);
}

/* Recortes: la grilla sobre la foto, se apagan las ventanas sin torre y las demás salen. */
async function fastCrops(t, f) {
  const r = f.recortes, d = f.seg.dir;
  const kept = r.ventanas.map((w, k) => [w, k]).filter(([w]) => w[4]);
  caption("Recortes <br>con SAHI", `SAHI recorre la foto con ventanas de ${r.ventana} px a resolución completa; con la máscara solo siguen las que tocan la torre: ${kept.length} de ${r.ventanas.length}.`);
  const photo = put(pic(f.src), ...GRID_PH);
  const mask = put(pic(`${f.seg.dir}/mascara.png`, "f-img"), ...GRID_PH);
  mask.style.boxShadow = "none";
  fadeIn(photo, 300, t);
  await anim(mask, [{ opacity: 0 }, { opacity: 0.6 }], { duration: 300 }, t);
  const wins = drawWindows(f);
  wins.forEach((el, k) => { el.style.opacity = 0; anim(el, [{ opacity: 0, transform: "scale(.94)" }, { opacity: 1, transform: "none" }], { duration: 300, delay: k * 25 }, t); });
  await wait(wins.length * 25 + 350, t);
  r.ventanas.forEach((w, k) => setTimeout(() => { if (running) wins[k].classList.add(w[4] ? "keep" : "off"); }, k * 30));
  await wait(r.ventanas.length * 30 + 800, t);
  const cols = 6, ts = 128, tg = 14, x0 = 700, y0 = 160;
  for (const el of [photo, mask, ...wins]) anim(el, [{ opacity: getComputedStyle(el).opacity }, { opacity: 0 }], { duration: 500, delay: 150 }, t);
  await Promise.all(kept.map(([w], q) => {
    const from = winRect(w, f, GRID_PH), x = x0 + (q % cols) * (ts + tg), y = y0 + Math.floor(q / cols) * (ts + tg);
    const crop = put(tile(d, r.atlas, q), ...from);
    return anim(crop, [
      { left: P(from[0], VW), top: P(from[1], VH), width: P(from[2], VW), height: P(from[3], VH) },
      { left: P(x, VW), top: P(y, VH), width: P(ts, VW), height: P(ts, VH) },
    ], { duration: 800, delay: q * 35, easing: "cubic-bezier(.65,0,.35,1)" }, t);
  }));
  put(box("f-note", `<b>${kept.length}</b> recortes de ${r.ventana} × ${r.ventana} px → detector`), x0, y0 + Math.ceil(kept.length / cols) * (ts + tg) + 4);
  await wait(1600, t);
}

/* Detección: en un recorte se enciende el mapa de calor, los votos se juntan en centros,
   y después aparecen todos los centros sobre la foto completa. */
async function fastDet(t, f) {
  const e = f.deteccion, d = f.seg.dir;
  caption("Cada celda <br>vota un centro", "ResNet18 + FPN enciende las celdas cerca de un daño; sus votos se juntan en un centro por desprendimiento.");
  const A = [700, 110, 500, 500];
  const crop = put(pic(`${d}/det_crop.webp`), ...A);
  await anim(crop, [{ opacity: 0, transform: "scale(.94)" }, { opacity: 1, transform: "none" }], { duration: 350 }, t);
  const heat = put(pic(`${d}/det_heat.webp`, "f-img f-blend"), ...A);
  await anim(heat, [{ clipPath: "inset(0 100% 0 0)" }, { clipPath: "inset(0 0 0 0)" }], { duration: 1100, easing: "cubic-bezier(.45,0,.55,1)" }, t);
  const dots = e.votos.map(([u, v]) => { const [x, y] = at(A, u, v); const n = svg("circle", { cx: x, cy: y, r: 5 }, "vote"); n.style.opacity = 0; return n; });
  const step = Math.min(4, 500 / dots.length);
  await Promise.all(dots.map((n, k) => pop(n, k * step, t, 220)));
  anim(heat, [{ opacity: .85 }, { opacity: .3 }], { duration: 600 }, t);
  await Promise.all(e.votos.map(([u, v, o], k) => {
    const [x, y] = at(A, u, v), [X, Y] = at(A, e.centros[o][0], e.centros[o][1]);
    return anim(dots[k], [{ transform: "none" }, { transform: `translate(${X - x}px, ${Y - y}px)`, opacity: 0.2 }],
      { duration: 650, delay: (k % 30) * 6, easing: "cubic-bezier(.65,0,.35,1)" }, t);
  }));
  dots.forEach((n) => n.remove());
  const centers = e.centros.map(([u, v]) => { const [x, y] = at(A, u, v); const n = svg("circle", { cx: x, cy: y, r: 11 }, "center"); n.style.opacity = 0; return n; });
  await Promise.all(centers.map((n, k) => pop(n, k * 25, t, 300)));
  await wait(1000, t);
  // Lo mismo en todos los recortes: la foto completa con todos los centros.
  caption("Todos los <br>desprendimientos", `Lo mismo en cada recorte, fusionado sobre la foto: ${e.foto.length} centros de daño con confianza ≥ ${e.umbral}.`);
  for (const el of [crop, heat]) anim(el, [{ opacity: getComputedStyle(el).opacity }, { opacity: 0 }], { duration: 400 }, t);
  centers.forEach((n) => anim(n, [{ opacity: 1 }, { opacity: 0 }], { duration: 300 }, t));
  const photo = put(pic(f.src), ...GRID_PH);
  await fadeIn(photo, 400, t);
  centers.forEach((n) => n.remove());
  const W = winRect(e.caja, f, GRID_PH), [ox, oy] = [W[0] + W[2] / 2, W[1] + W[3] / 2];
  const pts = e.foto.map(([u, v]) => at(GRID_PH, u, v));
  const far = Math.max(1, ...pts.map(([x, y]) => Math.hypot(x - ox, y - oy)));
  const note = put(box("f-note"), GRID_PH[0], GRID_PH[1] + GRID_PH[3] + 16);
  await Promise.all(pts.map(([x, y]) => {
    const c = svg("circle", { cx: x, cy: y, r: 4.5 }, "center");
    c.style.opacity = 0;
    return pop(c, (Math.hypot(x - ox, y - oy) / far) * 1100, t, 300);
  }));
  note.innerHTML = `<b>${e.foto.length}</b> centros de daño en la foto`;
  fadeIn(note, 300, t);
  await wait(2200, t);
}

/* ---------- Etapa 4 · De 2D a 3D ---------- */

/* La nube densa pesa varios MB: se carga recién al llegar a esta etapa. */
let cloudLoading = null;
function loadCloud() {
  if (window.NUBE) return Promise.resolve();
  return (cloudLoading ||= new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = "data/nube.js"; s.onload = res; s.onerror = rej;
    document.head.appendChild(s);
  }));
}
const easeInOut = (s) => (s < 0.5 ? 4 * s * s * s : 1 - Math.pow(-2 * s + 2, 3) / 2);
/* Una animación cuadro a cuadro que respeta la pausa y se corta al saltar de capítulo. */
function tween(ms, t, fn, ease = easeInOut) {
  return new Promise((res) => {
    let el = 0, last = performance.now();
    (function tick(now) {
      if (t !== token) return res();
      if (!paused) el += now - last;
      last = now;
      const s = Math.min(1, el / ms);
      fn(ease(s));
      s >= 1 ? res() : requestAnimationFrame(tick);
    })(last);
  }).then(() => alive(t));
}
const lerp = (a, b, s) => a + (b - a) * s;
const FUS_RECT = [656, 72, 768, 576];      // donde queda la foto elegida (unidades del lienzo)
let gl3d = null, carry3D = null;    // carry3D: el visor que la Ronda le deja a la Reconstrucción

/* Arma el visor: cada foto de la ronda como un plano en su pose, la cámara virtual de cada
   una (la foto llena FUS_RECT) y una capa SVG para los rayos y el punto del daño. */
function make3D(f) {
  if (gl3d) gl3d.gl.getExtension("WEBGL_lose_context")?.loseContext();
  const canvas = put(document.createElement("canvas"), 0, 0, VW, VH);
  canvas.className = "f-gl";
  lines.classList.add("f-fade");                                  // los rayos también se esfuman del lado del texto
  const r = (gl3d = new Fusion3D(canvas));
  const fu = f.fusion, P = fu.punto, k = canvas.width / VW;
  const rect = FUS_RECT.map((v) => v * k), rectPx = [rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]];
  const cams = fu.vistas.map((v) => ({ R: v.R, C: v.C, f: v.f * rect[3] / v.H, px: rect[0] + rect[2] / 2, py: rect[1] + rect[3] / 2 }));
  // La elegida es su propia foto; las demás salen del atlas de la ronda (un solo archivo).
  const A = fu.atlas, uv = (i) => { const [x, y, w, h] = A.tiles[i - 1]; return [x / A.size[0], y / A.size[1], (x + w) / A.size[0], (y + h) / A.size[1]]; };
  const quads = fu.vistas.map((v, i) => r.addPhoto(i ? `${f.seg.dir}/${A.src}` : f.src, v,
    0.085 * Math.hypot(v.C[0] - P[0], v.C[1] - P[1], v.C[2] - P[2]), i ? uv(i) : undefined));
  const sph = cams.map((c) => {
    const d = [c.C[0] - P[0], c.C[1] - P[1], c.C[2] - P[2]], rr = Math.hypot(...d);
    return { r: rr, az: Math.atan2(d[1], d[0]), el: Math.asin(d[2] / rr), q: Fusion3D.toQuat(c.R) };
  });
  // Rótulos de los ejes (texto encima; los ejes mismos se dibujan en 3D).
  const axisTags = ["x", "y", "z", "O"].map((s) => {
    const el = document.createElementNS(SVGNS, "text");
    el.textContent = s; el.setAttribute("class", `axis-tag ax-${s}`); el.style.opacity = 0;
    lines.appendChild(el);
    return el;
  });
  // Cada foto ubica el daño por su cuenta (su rayo contra la nube): su propio impacto 3D.
  // Los impactos a menos de EPS se juntan en el daño fusionado F.
  const hits = fu.vistas.map((v) => v.impacto || P), F = fu.fusionado || P;
  const S = { r, cams, quads, sph, P, F, hits, rectPx, k, cam: cams[0], opts: {}, rayAlpha: quads.map(() => 0), dotAlpha: 0, dot0: 0, axesAlpha: 0, cardDots: 1, view0: fu.vistas[0],
    dotPos: P, hitAlpha: 0, hitMix: 0, sphereAlpha: 0, beam: null, cands: [], candAlpha: 0 };
  /* Cada cuadro: la nube y las fotos, y encima (con profundidad, así las fotos de adelante
     los tapan) el cono de cada cámara, los rayos al daño, el punto y los ejes de la torre. */
  const INK = [0.11, 0.17, 0.15], RAY = [1, 0.76, 0.2], AX = { x: [0.89, 0.34, 0.18], y: [0.31, 0.56, 0.23], z: [0.18, 0.5, 0.65] };
  const O = [0, 0, 0], AXL = 1.4;
  S.draw = (cam = S.cam) => {
    S.cam = cam;
    const segs = [];
    quads.forEach((q, i) => {
      const a = q.alpha * 0.8;
      if (a > 0.003) {
        const c = q.corners;
        for (let j = 0; j < 4; j++) {
          segs.push({ a: q.apex, b: c[j], color: INK, alpha: a, width: 1.3 });
          segs.push({ a: c[j], b: c[(j + 1) % 4], color: INK, alpha: a, width: 1.3 });
        }
      }
      segs.push({ a: q.point, b: hits[i], color: RAY, alpha: S.rayAlpha[i], width: 2.6 });   // cada rayo termina en SU impacto
    });
    if (S.beam) segs.push({ a: S.beam.a, b: S.beam.b, color: RAY, alpha: S.beam.alpha, width: 2.6 });
    for (const [s, j] of [["x", 0], ["y", 1], ["z", 2]]) {
      const tip = O.map((v, i) => v + (i === j ? AXL : 0));
      segs.push({ a: O, b: tip, color: AX[s], alpha: S.axesAlpha, width: 3 });
    }
    S.opts.lines = segs;
    // La esfera de radio EPS alrededor del daño fusionado, del tamaño que tiene en pantalla.
    const zF = cam.R[6] * (F[0] - cam.C[0]) + cam.R[7] * (F[1] - cam.C[1]) + cam.R[8] * (F[2] - cam.C[2]);
    const sphere = Math.max(40, (2 * fu.eps * cam.f) / Math.max(zF, 1e-3) / r.dpr);
    S.opts.dots = [
      ...S.cands.map((c) => ({ p: c.p, color: c.color, alpha: S.candAlpha * c.a, size: c.size })),   // la nube alrededor del rayo
      { p: F, color: RAY, alpha: S.sphereAlpha * 0.35, size: sphere },
      ...hits.map((h, i) => ({ p: h.map((v, j) => lerp(v, F[j], S.hitMix)), color: RAY, size: 9, alpha: Math.min(S.rayAlpha[i], S.hitAlpha) })),
      { p: S.dotPos, color: RAY, alpha: S.dotAlpha, size: S.cands.length ? 11 : 15 }, { p: O, color: [1, 1, 1], alpha: S.axesAlpha, size: 9 },
      ...quads.map((q, i) => ({ p: q.point, color: RAY, size: i ? 11 : 15,                  // el daño en cada foto
        alpha: Math.max(Math.min(q.alpha, S.rayAlpha[i]) * S.cardDots, i ? 0 : q.alpha * S.dot0) }))];   // en la elegida, siempre
    r.render(cam, S.opts);
    [[AXL, 0, 0], [0, AXL, 0], [0, 0, AXL], [0, 0, 0]].forEach((tip, i) => {
      const p = r.project(cam, tip.map((v) => v * (i < 3 ? 1.12 : 1)));
      const show = p[2] > 0.05 && S.axesAlpha > 0.01;
      axisTags[i].style.opacity = show ? S.axesAlpha : 0;
      if (show) { axisTags[i].setAttribute("x", p[0] / k + (i === 3 ? -22 : 0)); axisTags[i].setAttribute("y", p[1] / k + (i === 3 ? 22 : 6)); }
    });
  };
  return S;
}

const v3 = {
  add: (a, b) => a.map((v, i) => v + b[i]), sub: (a, b) => a.map((v, i) => v - b[i]), mul: (a, s) => a.map((v) => v * s),
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], norm: (a) => { const n = Math.hypot(...a) || 1; return a.map((v) => v / n); },
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
};
/* Interpola entre dos cámaras del visor (orientación por slerp). */
function camLerp(a, b, e) {
  return { R: Fusion3D.fromQuat(Fusion3D.slerp(Fusion3D.toQuat(a.R), Fusion3D.toQuat(b.R), e)), C: a.C.map((v, i) => lerp(v, b.C[i], e)),
    f: lerp(a.f, b.f, e), px: lerp(a.px, b.px, e), py: lerp(a.py, b.py, e) };
}
const groupCaption = (fu) => ["Los impactos <br>se agrupan",
  `Cada foto ubicó el daño por su cuenta, con su rayo y la nube; ninguna se empareja con otra. Los impactos a menos de ${String(fu.eps).replace(".", ",")} (unidades del modelo) son el mismo daño: detectado en ${fu.fotos} fotos, queda confirmado (≥ 2).`];

/* 1 · Un rayo por centro: la nube densa ya existe (SfM + MVS). Desde la foto elegida la
   cámara se corre de costado: el rayo del centro atraviesa la nube y el daño queda en el
   grupo de puntos más cercano a la cámara. Una sola foto, sin triangular. */
async function sceneRay(t, f) {
  const fu = f.fusion, ry = fu.rayo;
  caption("Un rayo <br>por centro", "Con la pose de SfM, el centro detectado es un rayo que sale de la cámara. El daño está en algún punto de ese rayo.");
  const S = make3D(f);
  const cloudReady = loadCloud().catch(() => {});
  await S.quads[0].loaded;
  alive(t);
  await tween(300, t, (e) => { S.quads[0].alpha = e; S.dot0 = e; S.draw(); });
  await cloudReady;
  alive(t);
  if (window.NUBE && !S.r.cloud) S.r.setCloud(window.NUBE);

  // Cámara de costado: perpendicular al rayo y un poco desde arriba, encuadrando el
  // tramo a–b del rayo (primero entero, después de cerca, alrededor del impacto).
  const c0 = S.cams[0], C0 = c0.C, q = S.quads[0], H = S.r.canvas.height, rp = S.rectPx;
  const dir = v3.norm(v3.sub(S.P, C0)), at = (d) => v3.add(C0, v3.mul(dir, d));
  const dP = v3.dot(v3.sub(S.P, C0), dir);
  const pts = ry ? [...ry.delante, ...ry.grupo, ...ry.detras] : [];
  const last = Math.max(dP, ...pts.map((p) => v3.dot(v3.sub(p, C0), dir)));
  const far = Math.max(last + 0.25 * dP, dP * 1.12);
  let side = v3.cross(dir, [0, 0, 1]);
  side = Math.hypot(...side) < 1e-3 ? [1, 0, 0] : v3.norm(side);
  const fS = H * 0.9;
  const frame = (a, b) => {
    const M = v3.mul(v3.add(at(a), at(b)), 0.5), D = ((b - a) * fS) / ((rp[2] - rp[0]) * 0.85);
    const C = v3.add(M, v3.add(v3.mul(side, D), [0, 0, 0.3 * D]));
    return { R: Fusion3D.lookAt(C, M), C, f: fS, px: (rp[0] + rp[2]) / 2, py: H / 2 };
  };
  // De cerca: siempre centrado en el impacto, con el mismo encuadre relativo en todas las fotos.
  const camS = frame(0, far), zA = Math.max(0, dP - 0.3 * dP), camZ = frame(dP - 0.14 * dP, dP + 0.14 * dP);
  const GREY = [0.42, 0.45, 0.44], GROUP = [0.09, 0.62, 0.45];
  S.cands = ry ? [...ry.delante.map((p) => ({ p, color: GREY, a: 1, size: 9 })), ...ry.detras.map((p) => ({ p, color: GREY, a: 1, size: 9 })),
    ...ry.grupo.map((p) => ({ p, color: GROUP, a: 1, size: 12 }))] : [];
  // Rótulos de los dos grupos, en la vista de cerca (la cámara queda quieta mientras se ven).
  const mean = (ps) => [0, 1, 2].map((j) => ps.reduce((m, p) => m + p[j], 0) / ps.length);
  const tags = ry ? [[ry.grupo, "grupo elegido", "grupo", 34], [ry.detras, "más atrás", "", -22]].filter(([ps]) => ps.length).map(([ps, txt, cls, dy]) => {
    const el = document.createElementNS(SVGNS, "text");
    el.textContent = txt; el.setAttribute("class", `ray-tag ${cls}`); el.style.opacity = 0;
    lines.appendChild(el);
    const [x, y, z] = S.r.project(camZ, mean(ps));
    const ok = Number.isFinite(x) && Number.isFinite(y);
    el.setAttribute("x", ok ? x / S.k + 18 : 0); el.setAttribute("y", ok ? y / S.k + dy : 0);
    el.dataset.inside = ok && z > 0 && x > rp[0] && x < rp[2] - 60 * S.k && y > rp[1] && y < rp[3] ? 1 : 0;   // fuera del cuadro: no se rotula
    return el;
  }) : [];
  if (tags.length === 2) {                                         // rótulos muy cerca: se separan en vertical
    const [g, d] = tags, gy = +g.getAttribute("y"), dy = +d.getAttribute("y");
    if (Math.abs(+g.getAttribute("x") - +d.getAttribute("x")) < 170 && Math.abs(gy - dy) < 46) {
      g.setAttribute("y", Math.max(gy, dy) + 24); d.setAttribute("y", Math.min(gy, dy) - 24);
    }
  }
  // La nube: nítida (puntos chicos, opaca) cerca del rayo y apenas insinuada lejos de él.
  const focus = { a: at(zA), b: at(far), r: 0.06 * dP, dim: 1 };
  S.opts = { cloud: 0, mix: 1, scale: 1.2, overlay: true, focus };   // colores de la torre, puntos más chicos
  S.beam = { a: C0, b: C0, alpha: 1 };
  await tween(1400, t, (e) => { S.opts.cloud = e; q.scale(lerp(1, 2.2, e)); S.draw(camLerp(c0, camS, e)); });
  await tween(600, t, (e) => { S.beam.b = at(far * e); S.draw(camS); });
  S.dotAlpha = 1;
  await tween(700, t, (e) => { S.dotPos = q.point.map((v, i) => lerp(v, S.P[i], e)); S.draw(camS); });

  // De cerca: los puntos de la nube alrededor del rayo y el grupo que se elige.
  const n = ry ? ry.n : { grupo: 0, detras: 0, delante: 0 };
  caption("Pega en la torre <br>más cercana", `Los puntos de la nube que caen a menos de 15 px del centro se ordenan por distancia a la cámara. El daño va al grupo más cercano con al menos 5 puntos a una distancia parecida (acá, ${n.grupo} puntos)${n.detras ? `; los ${n.detras} de más atrás (otra barra o el suelo) se descartan` : ""}.`);
  // De cerca se saca solo lo que tapa el impacto (un cono de la cámara al grupo): el resto
  // de la torre alrededor sigue a la vista.
  const cut = (e) => ({ p: S.P, r: 0.08 * dP * e, margin: 0.03 * dP });
  await tween(1000, t, (e) => { const cam = camLerp(camS, camZ, e); S.candAlpha = e; S.opts.occlude = cut(e); S.opts.maxPoint = lerp(20, 4, e); S.draw(cam); });   // de cerca, puntos chicos: se ve el detalle
  tags.forEach((el) => (el.style.opacity = el.dataset.inside === "1" ? 1 : 0));
  await wait(1600, t);
  tags.forEach((el) => el.remove());
  // De vuelta a la foto: el mismo pase que en la Torre, pero al revés. La cámara vuelve a
  // la pose de la foto ya acercada sobre el daño, mientras la nube toma los colores de la
  // foto y el cuadro se cierra sobre su marco; en el primer plano la nube se vuelve foto y,
  // sin detenerse, el encuadre se abre hasta la foto entera. La foto queda oculta mientras
  // la cámara cruza su plano (si no, se vería gigante un instante).
  const Wc = S.r.canvas.width, img = await q.loaded;
  if (img && !S.painted) { S.r.paintFromPhoto(img, S.view0); S.painted = true; }
  const sm = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };
  const ZOOM = 2.8, ptZoom = 2.1 / Math.sqrt(ZOOM), [u, v] = S.r.project(c0, S.P);
  const zoomCam = (z) => {                                         // como en la Torre: la cámara quieta, f crece y el daño va al centro
    const kz = lerp(1, ZOOM, z);
    return { R: c0.R, C: c0.C, f: c0.f * kz, px: lerp(u, c0.px, z) - kz * (u - c0.px), py: lerp(v, c0.py, z) - kz * (v - c0.py) };
  };
  const cz = zoomCam(1), BACK = 0.6;                               // fracción del tiempo que dura la vuelta
  S.opts.rect = [0, 0, Wc, H];
  await tween(3400, t, (s) => {
    q.alpha = s < BACK - 0.1 ? 1 - sm(0, 0.12, s) : sm(BACK - 0.08, BACK + 0.12, s);   // la foto aparece alrededor del máximo zoom
    q.scale(s < 0.3 ? 2.2 : 1);
    if (s <= BACK) {                                               // volviendo a la pose, acercada sobre el daño
      const e = easeInOut(s / BACK);
      S.candAlpha = 1 - e; S.beam.alpha = 1 - e;
      S.opts.occlude = cut(1 - e); S.opts.maxPoint = lerp(4, 20, e);
      if (S.painted) S.opts.mix = 1 - e;
      const rect = [lerp(0, rp[0], e), lerp(0, rp[1], e), lerp(Wc, rp[2], e), lerp(H, rp[3], e)];
      S.opts.rect = rect; S.opts.clip = rect; S.opts.scale = lerp(1.2, ptZoom, e);
      S.draw(camLerp(camZ, cz, e));
      return;
    }
    const z = 1 - easeInOut((s - BACK) / (1 - BACK));             // se abre el encuadre hasta la foto entera
    S.opts.scale = lerp(2.1, ptZoom, z);
    S.draw(zoomCam(z));
  }, (s) => s);
  // Ya solo se ve la foto (llena el cuadro y tapa la nube): se apaga la nube sin que se note.
  S.beam = null; S.cands = []; q.alpha = 1;
  S.opts = { clip: S.rectPx };
  S.draw(c0);
  formula("");
  carry3D = { S, f };
}

/* 2 · La ronda, de un solo movimiento: desde la foto elegida la cámara se aleja, da una
   vuelta alrededor del daño mostrando todas las fotos que lo detectaron (cada una en su
   pose, con su rayo hasta su propio impacto), los impactos se juntan en un daño y vuelve
   a la original, lista para ver la torre. */
async function sceneOrbit(t, f) {
  const fu = f.fusion, n = fu.vistas.length;
  caption("El mismo daño, <br>desde otras fotos", `El detector marcó este desprendimiento en ${fu.fotos} fotos. Cada una hace lo mismo: su rayo contra la nube da su propio punto 3D.`);
  const kept = carry3D && carry3D.f === f && world.contains(carry3D.S.r.canvas);
  const S = kept ? carry3D.S : make3D(f);
  carry3D = null;
  loadCloud().catch(() => {});                                    // la nube se va cargando mientras dura la ronda
  await S.quads[0].loaded;
  alive(t);
  if (!kept) await tween(350, t, (e) => { S.quads[0].alpha = e; S.dot0 = e; S.draw(); });
  if (kept) { S.dotAlpha = 1; S.dot0 = 1; S.dotPos = S.P; }        // viene del Rayo: sigue sin pausa
  else await tween(200, t, (e) => { S.dotAlpha = e; S.dot0 = 1; S.dotPos = S.P; S.draw(); });
  const note = put(box("f-note", `<b>${n}</b> fotos del mismo desprendimiento, cada una en su pose`), FUS_RECT[0], FUS_RECT[1] + FUS_RECT[3] + 14);
  anim(note, [{ opacity: 0 }, { opacity: 1 }], { duration: 400 }, t);

  // Órbita: más lejos que todas las cámaras y un poco desde arriba, mirando siempre al daño.
  const P = S.P, c0 = S.cams[0], s0 = S.sph[0], q0 = s0.q, H = S.r.canvas.height;
  const rs = S.sph.map((v) => v.r).sort((a, b) => a - b), rRef = rs[rs.length >> 1];
  const rO = rRef * 1.9, elO = Math.max(0.6, s0.el);
  const fO = (0.42 * H * rO) / (rRef * 1.25);                     // entra todo el anillo de cámaras
  const lift = 0.5 * S.sph.reduce((m, v) => m + v.r * Math.sin(v.el), 0) / S.sph.length;   // las cámaras están más arriba que el daño
  const smooth = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };
  // Distancia y zoom en escala geométrica: la foto se achica a ritmo parejo. Con lerp
  // lineal casi todo el alejamiento caía en el primer instante y se veía como un salto.
  const geo = (a, b, u) => a * Math.pow(b / a, u);
  let told = false;
  await tween(6000, t, (s) => {
    const out = smooth(0, 0.3, s) * (1 - smooth(0.75, 1, s));      // 0 en la foto, 1 en la órbita
    const az = s0.az + 2 * Math.PI * easeInOut(s), el = lerp(s0.el, elO, out), rr = geo(s0.r, rO, out);
    const C = [P[0] + rr * Math.cos(el) * Math.cos(az), P[1] + rr * Math.cos(el) * Math.sin(az), P[2] + rr * Math.sin(el)];
    const q = Fusion3D.slerp(q0, Fusion3D.toQuat(Fusion3D.lookAt(C, [P[0], P[1], P[2] + lift * out])), out);
    const appear = smooth(0.04, 0.18, s), show = appear * (1 - smooth(0.8, 0.94, s));   // rayos y ejes se van al volver
    // Al volver, el cuadro se cierra sobre el marco de la foto original: las demás fotos
    // siguen ahí mientras la cámara se acerca y quedan afuera del marco, sin esfumarse.
    // Al salir pasa lo mismo al revés: el cuadro se abre desde el marco de la foto.
    const shut = s > 0.5 ? 1 - smooth(0.75, 1, s) : smooth(0, 0.28, s), W = S.r.canvas.width, r0 = S.rectPx;
    S.opts.clip = [lerp(r0[0], 0, shut), lerp(r0[1], 0, shut), lerp(r0[2], W, shut), lerp(r0[3], H, shut)];
    // De lejos las fotos se agrandan para que se vean, pero las cámaras que pasan cerca
    // se achican según su distancia: así no tapan a las demás (y ninguna desaparece).
    S.quads.forEach((qd, i) => {
      const d = Math.hypot(qd.apex[0] - C[0], qd.apex[1] - C[1], qd.apex[2] - C[2]) / rO, near = Math.min(1, d / 0.9);
      qd.scale(lerp(1, (3.8 * near * near * rRef) / S.sph[i].r, out));     // todas del mismo tamaño en el espacio
      if (i) qd.alpha = appear;                                     // siempre visibles: solo cambian de tamaño
    });
    S.rayAlpha.fill(show); S.axesAlpha = show;
    // Cada rayo termina en su impacto; a mitad de la vuelta aparece la esfera de radio EPS
    // y los impactos se funden en el daño fusionado.
    const merge = smooth(0.45, 0.7, s);
    S.hitAlpha = appear; S.hitMix = merge;
    S.sphereAlpha = smooth(0.38, 0.5, s) * (1 - smooth(0.78, 0.9, s));
    S.dotAlpha = Math.max(1 - appear, merge); S.dotPos = merge > 0.5 ? S.F : S.P;
    if (s > 0.42 && !told) { told = true; caption(...groupCaption(fu)); }
    S.draw({ R: Fusion3D.fromQuat(q), C, f: geo(c0.f, fO, out), px: c0.px, py: c0.py });
  }, (s) => s);
  S.quads.forEach((qd, i) => { if (i) qd.alpha = 0; });          // ya quedaron afuera del marco
  S.opts.clip = S.rectPx;
  S.draw(c0);
  // De vuelta en la original: mientras la foto está quieta se prepara la nube detrás.
  S.hitAlpha = 0; S.sphereAlpha = 0; S.dotAlpha = 1; S.dotPos = S.F;
  anim(note, [{ opacity: 1 }, { opacity: 0 }], { duration: 400 }, t);
  await Promise.all([wait(300, t), prepareCloud(S, t)]);
  // La Reconstrucción sigue con este mismo visor, sin corte entre capítulos.
  carry3D = { S, f };
}

/* La nube, pintada con los colores de la foto elegida, lista detrás de esa foto. */
async function prepareCloud(S, t) {
  const img = await S.quads[0].loaded;
  await loadCloud();
  alive(t);
  if (!S.r.cloud) S.r.setCloud(window.NUBE);
  if (img && !S.painted) { S.r.paintFromPhoto(img, S.view0); S.painted = true; }
  S.opts = { cloud: 1, mix: 0, rect: S.rectPx, clip: S.rectPx };
  S.draw();
}

/* 2 · La reconstrucción: parado en la foto elegida, la nube (pintada con los colores de
   esa misma foto) aparece detrás y la foto se disuelve sin que se note. Después la
   cámara se aleja y gira: era la torre en 3D. */
async function sceneRecon(t, f) {
  const fu = f.fusion;
  caption(...groupCaption(fu));
  // Si viene de la Ronda, sigue con el mismo visor (ya con la nube lista); si se entró
  // directo a este capítulo, se arma de cero.
  const kept = carry3D && carry3D.f === f && world.contains(carry3D.S.r.canvas);
  const S = kept ? carry3D.S : make3D(f);
  carry3D = null;
  if (!kept) {
    await S.quads[0].loaded;
    S.quads[0].alpha = 1;
    S.draw();
    await prepareCloud(S, t);
  }
  S.dotAlpha = 1; S.dot0 = 1;                                     // el punto amarillo sigue marcando el daño en el zoom
  if (!kept) await wait(400, t);
  // Zoom a la foto sobre el daño; en el primer plano la foto se disuelve en la nube
  // (pintada con sus colores, así no se nota el cambio) y desde ahí la cámara se aleja
  // hasta ver la torre entera.
  // Solo queda el punto del daño: sin poses, fotos ni ejes, para que se lea la torre.
  const N = window.NUBE, W = S.r.canvas.width, H = S.r.canvas.height;
  const c0 = S.cams[0], T = [N.centro[0], N.centro[1], -2.2];
  const a0 = Math.atan2(c0.C[1] - T[1], c0.C[0] - T[0]);
  const orbit = (az) => { const C = [T[0] + 9.5 * Math.cos(az), T[1] + 9.5 * Math.sin(az), T[2] + 4.2]; return { R: Fusion3D.lookAt(C, T), C }; };
  const end = orbit(a0), q0 = Fusion3D.toQuat(c0.R), fEnd = H * 0.78, r0 = S.rectPx;
  const look0 = S.P;                                               // al principio mira al daño
  const smooth = (a, b, s) => { const x = Math.min(1, Math.max(0, (s - a) / (b - a))); return x * x * (3 - 2 * x); };
  // Zoom: la cámara no se mueve, se cierra el encuadre (f crece) y el daño va al centro.
  const ZOOM = 2.8, [u, v] = S.r.project(c0, look0);
  const zoomCam = (e) => {
    const k = lerp(1, ZOOM, e);
    return { R: c0.R, C: c0.C, f: c0.f * k, px: lerp(u, c0.px, e) - k * (u - c0.px), py: lerp(v, c0.py, e) - k * (v - c0.py) };
  };
  // Los puntos crecen con f: de cerca se achican para que la nube no se vea a manchones.
  const ptZoom = 2.1 / Math.sqrt(ZOOM), cz = zoomCam(1);
  // Un solo movimiento, sin paradas: entra el zoom, justo en el punto más cercano la foto
  // se vuelve nube y, sin detenerse, la cámara se aleja hasta ver la torre entera.
  const IN = 0.3;                                                  // fracción del tiempo que dura el zoom
  let told = false;
  await tween(5000, t, (s) => {
    S.quads[0].alpha = 1 - smooth(IN - 0.12, IN + 0.08, s);        // la foto se disuelve alrededor del máximo zoom
    if (s > IN && !told) { told = true; caption("El daño <br>sobre la torre", "La misma vista en la nube densa de COLMAP: el desprendimiento queda ubicado en 3D sobre la estructura, confirmado por varias fotos."); }
    if (s <= IN) {                                                 // acercándose: la cámara quieta, se cierra el encuadre
      const z = easeInOut(s / IN);
      S.opts.scale = lerp(2.1, ptZoom, z); S.opts.clip = r0;
      S.draw(zoomCam(z));
      return;
    }
    const e = easeInOut((s - IN) / (1 - IN));                      // alejándose desde el primer plano
    const rect = [lerp(r0[0], 0, e), lerp(r0[1], 0, e), lerp(r0[2], W, e), lerp(r0[3], H, e)];
    S.opts.rect = rect; S.opts.clip = e < 0.999 ? rect : null;
    S.opts.mix = e; S.opts.scale = lerp(ptZoom, 2.1, e);
    // La cámara viaja mirando siempre hacia la torre: el blanco pasa del daño al centro.
    const C = c0.C.map((v, i) => lerp(v, end.C[i], e)), aim = look0.map((v, i) => lerp(v, T[i], e));
    const q = e < 1e-4 ? q0 : Fusion3D.slerp(q0, Fusion3D.toQuat(Fusion3D.lookAt(C, aim)), Math.min(1, e * 1.6));
    S.draw({ R: Fusion3D.fromQuat(q), C, f: lerp(cz.f, fEnd, e), px: lerp(cz.px, c0.px, e), py: lerp(cz.py, H / 2, e) });
  }, (s) => s);
  S.opts.clip = null;
  const label = put(box("f-note", `detectado en <b>${fu.fotos}</b> fotos · confirmado`), FUS_RECT[0], FUS_RECT[1] + FUS_RECT[3] + 14);
  anim(label, [{ opacity: 0 }, { opacity: 1 }], { duration: 500 }, t);
  // El giro arranca de a poco, así no hay tirón al terminar el alejamiento.
  await tween(9000, t, (e) => { const o = orbit(a0 + e * 2.1); S.draw({ ...o, f: fEnd, px: c0.px, py: H / 2 }); }, (s) => 1 - Math.cos(s * Math.PI / 2));
  // Y sigue girando sin cortar, a la misma velocidad con la que terminó el arranque. Con el
  // bucle activado, al completar media vuelta el recorrido vuelve a empezar desde la
  // segmentación; si no, gira hasta que se cambie de capítulo o se vuelva al fichero.
  const speed = 2.1 * Math.PI / 2 / 9000;                          // rad por ms al final del arranque
  const spin = (az, ms) => tween(ms, t, (e) => { const o = orbit(az + e * speed * ms); S.draw({ ...o, f: fEnd, px: c0.px, py: H / 2 }); }, (s) => s);
  const halfMs = Math.PI / speed;                                  // lo que tarda media vuelta a esta velocidad
  let az = a0 + 2.1;
  await spin(az, (Math.PI - 2.1) / speed); az = a0 + Math.PI;      // completa la primera media vuelta
  for (;;) {
    if (looping) return restartLoop(t);
    await spin(az, halfMs); az += Math.PI;
  }
}

/* Bucle: el escenario se esfuma y el recorrido arranca de nuevo desde la segmentación. */
async function restartLoop(t) {
  const out = stage.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 700, easing: "ease", fill: "forwards" });
  await out.finished.catch(() => {});
  if (t !== token) { out.cancel(); throw ABORT; }                  // se salió o se saltó de capítulo durante el fundido
  play(0);                                                        // corta este recorrido (cambia el token) y arranca otro
  const back = stage.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 500, easing: "ease" });
  out.cancel();                                                   // el fundido de entrada toma el control de la opacidad
  back.finished.catch(() => {});
  alive(t);                                                       // este recorrido termina acá
}

const STAGES = ["Segmentación", "Recortes", "Detección", "De 2D a 3D"];
/* Cada etapa tiene su escena rápida ("fast"), que es lo que corre por defecto, y sus
   capítulos en detalle ("detail"), que solo corren si se eligen desde la barra; al
   terminarlos, la película sigue con la escena rápida de la etapa siguiente. */
const CHAPTERS = [
  { stage: 0, fast: true, run: fastSeg },
  { stage: 0, detail: true, nav: "Entrada", run: sceneInput },
  { stage: 0, detail: true, nav: "Capas", run: sceneLayers },
  { stage: 0, detail: true, nav: "Prototipos", run: sceneProtos },
  { stage: 0, detail: true, nav: "Máscara", run: sceneMask },
  { stage: 1, fast: true, run: fastCrops },
  { stage: 1, detail: true, nav: "Por qué", run: sceneWhy },
  { stage: 1, detail: true, nav: "Grilla", run: sceneGrid },
  { stage: 1, detail: true, nav: "Selección", run: sceneSelect },
  { stage: 1, detail: true, nav: "A la red", run: sceneCrops },
  { stage: 2, fast: true, run: fastDet },
  { stage: 2, detail: true, nav: "Capas", run: sceneDetLayers },
  { stage: 2, detail: true, nav: "Mapa de calor", run: sceneHeat },
  { stage: 2, detail: true, nav: "Votos", run: sceneVotes },
  { stage: 2, detail: true, nav: "Fusión", run: sceneMerge },
  { stage: 2, detail: true, nav: "Toda la foto", run: scenePhoto },
  { stage: 3, nav: "Rayo", run: sceneRay },
  { stage: 3, nav: "Ronda", run: sceneOrbit, keep: true },
  { stage: 3, nav: "Torre", run: sceneRecon, keep: true },
];

/* Barra: solo las etapas; la que está corriendo se despliega y muestra sus capítulos. */
const chapterButtons = [], stageItems = [];
STAGES.forEach((name, s) => {
  const first = CHAPTERS.findIndex((c) => c.stage === s);
  const li = document.createElement("li");
  li.className = "film-step";
  li.innerHTML = `<button type="button" class="stage-btn"><span class="n">${s + 1}</span>${name}</button>
    <div class="subs-wrap"><ol class="subs" aria-label="Capítulos de ${name}"></ol></div>`;
  li.querySelector(".stage-btn").onclick = () => { setPaused(false); play(first); };
  if (CHAPTERS.some((c) => c.stage === s && c.detail)) {
    const lab = document.createElement("li");
    lab.className = "subs-label";
    lab.textContent = "detalle";
    li.querySelector(".subs").appendChild(lab);
  }
  CHAPTERS.forEach((c, k) => {
    if (c.stage !== s || c.fast) return;
    const sub = document.createElement("li");
    sub.innerHTML = `<button type="button" tabindex="-1">${c.nav}</button>`;
    sub.firstChild.onclick = () => { setPaused(false); play(k, c.detail ? s : null); };
    li.querySelector(".subs").appendChild(sub);
    chapterButtons[k] = sub.firstChild;
  });
  $("#film-chapters").appendChild(li);
  stageItems.push(li);
});

function markChapter(c) {
  const now = CHAPTERS[c] ? CHAPTERS[c].stage : STAGES.length;
  chapterButtons.forEach((b, k) => {
    b.setAttribute("aria-current", String(k === c));
    b.classList.toggle("done", k < c && !(CHAPTERS[c] && CHAPTERS[c].fast));
    b.tabIndex = CHAPTERS[k].stage === now ? 0 : -1;
  });
  stageItems.forEach((li, s) => {
    li.classList.toggle("open", s === now);
    li.classList.toggle("done", s < now);
    li.querySelector(".stage-btn").setAttribute("aria-current", String(s === now));
  });
  if (CHAPTERS[c]) $("#film-kicker").textContent = `Etapa ${now + 1} · ${STAGES[now]}`;
}

/* Avance: automático (cada capítulo sigue solo al terminar) o manual (al terminar, espera
   la flecha "Siguiente"; las flechas también saltan de capítulo en cualquier momento). */
let manual = localStorage.getItem("tv-avance") === "manual";   // se elige en la portada del recorrido
let playing = { at: -1, detail: null }, nextWaiter = null;
const visible = (c, detailStage) => !((CHAPTERS[c].detail && CHAPTERS[c].stage !== detailStage) || (CHAPTERS[c].fast && CHAPTERS[c].stage === detailStage));
const neighbor = (c, dir, detailStage) => { for (let k = c + dir; k >= 0 && k < CHAPTERS.length; k += dir) if (visible(k, detailStage)) return k; return -1; };

function setManual(on) {
  manual = on;
  $("#film-prev").hidden = $("#film-next").hidden = !on;
  updateArrows();
}
function updateArrows(ready = false) {
  const { at, detail } = playing;
  $("#film-prev").disabled = at < 0 || neighbor(at, -1, detail) < 0;
  $("#film-next").disabled = at < 0 || neighbor(at, 1, detail) < 0;
  $("#film-next").classList.toggle("ready", ready && !$("#film-next").disabled);
}
/* En modo manual, al terminar un capítulo se espera la flecha (o un salto de capítulo). */
function waitNext(t) {
  updateArrows(true);
  return new Promise((res) => { nextWaiter = res; }).then(() => { nextWaiter = null; updateArrows(); alive(t); });
}
function stepChapter(dir) {
  const { at, detail } = playing;
  if (at < 0) return;
  if (dir > 0 && nextWaiter) return nextWaiter();                 // ya terminó: sigue sin cortar (respeta "keep")
  const k = neighbor(at, dir, detail);
  if (k >= 0) { setPaused(false); play(k, detail); }
}

/* detailStage: la etapa que se está viendo en detalle (sus capítulos "detail" corren en
   vez de su escena rápida); las demás etapas corren en su versión rápida. */
async function play(from, detailStage = null) {
  const t = ++token;
  if (nextWaiter) { const w = nextWaiter; nextWaiter = null; w(); }   // libera la espera del capítulo anterior
  for (let c = from; c < CHAPTERS.length; c++) {
    if (!visible(c, detailStage)) continue;
    playing = { at: c, detail: detailStage };
    markChapter(c);
    updateArrows();
    if (!(CHAPTERS[c].keep && c > from)) clearStage();     // "keep": sigue sobre lo que dejó el anterior
    try {
      await CHAPTERS[c].run(t, FOTOS[chosen]);
      if (manual && neighbor(c, 1, detailStage) >= 0) await waitNext(t);
    } catch (e) {
      if (e === ABORT) return;
      throw e;
    }
  }
  markChapter(CHAPTERS.length);
  updateArrows();
  $("#film-pause").textContent = "Repetir";
}

function setPaused(on) {
  paused = on;
  $("#film-pause").textContent = on ? "Seguir" : "Pausa";
  if (on) {
    frozen = stage.getAnimations({ subtree: true }).filter((a) => a.playState === "running");
    frozen.forEach((a) => a.pause());
  } else {
    frozen.forEach((a) => a.play());
    frozen = [];
  }
}

/* Al tocar "Ejecutar pipeline": todo lo demás se desvanece, y la foto elegida se
   desliza sola hacia la derecha hasta su lugar en el escenario blanco. */
async function startFilm() {
  if (chosen < 0 || !FOTOS[chosen].seg) return;
  running = true;
  const others = [$("#fichero"), $(".panel"), $("#bar")];
  if (!REDUCE) {
    frame.classList.remove("has-photo");
    await Promise.all(others.map((el) => el.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 450, easing: "ease", fill: "forwards" }).finished));
  }
  const from = shownImg.getBoundingClientRect();
  const ghost = pic(shownImg.src, "f-img");
  Object.assign(ghost.style, { position: "fixed", left: `${from.left}px`, top: `${from.top}px`, width: `${from.width}px`, height: `${from.height}px`,
    zIndex: 60, margin: 0, transformOrigin: "0 0", boxShadow: "0 1.6rem 4rem #10211d30" });
  document.body.appendChild(ghost);
  $("#app").dataset.film = "on";
  film.hidden = false;
  clearStage();
  caption("", "");
  markChapter(0);
  setPaused(false);
  const st = stage.getBoundingClientRect(), [sx, sy, sw, sh] = INPUT_SLOT;
  const to = { left: st.left + st.width * sx / VW, top: st.top + st.height * sy / VH, width: st.width * sw / VW, height: st.height * sh / VH };
  if (!REDUCE) {
    stage.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 700, easing: "ease" });
    await ghost.animate([
      { transform: "none" },
      { transform: `translate(${to.left - from.left}px, ${to.top - from.top}px) scale(${to.width / from.width}, ${to.height / from.height})` },
    ], { duration: 1200, easing: "cubic-bezier(.65,0,.35,1)", fill: "forwards" }).finished;
  }
  others.forEach((el) => el.getAnimations().forEach((a) => a.cancel()));   // vuelven a verse al salir
  frame.classList.add("has-photo");
  ghost.remove();
  play(0);
}

function stopFilm() {
  if (!running) return;
  running = false;
  token++;
  nextWaiter = null; playing = { at: -1, detail: null };
  setPaused(false);
  film.hidden = true;
  delete $("#app").dataset.film;
  clearStage();
}

$("#run").onclick = startFilm;
$("#film-prev").onclick = () => stepChapter(-1);
$("#film-next").onclick = () => stepChapter(1);
setManual(manual);
$("#film-exit").onclick = stopFilm;
let looping = localStorage.getItem("tv-bucle") === "1";          // al terminar 2D → 3D, vuelve a empezar
function setLooping(on) {
  looping = on;
  localStorage.setItem("tv-bucle", on ? "1" : "0");
  $("#film-loop").setAttribute("aria-pressed", String(on));
}
setLooping(looping);
$("#film-loop").onclick = () => setLooping(!looping);
$("#film-pause").onclick = () => {
  if ($("#film-pause").textContent === "Repetir") { setPaused(false); play(0); $("#film-pause").textContent = "Pausa"; }
  else setPaused(!paused);
};

/* Rueda: girarla hacia adelante (alejándola, deltaY < 0) avanza. Se acumula el giro y
   cada ~40 px pasa una ficha, así un giro largo desliza por varias seguidas. */
let acc = 0, lock = 0;
$("#fichero").addEventListener("wheel", (e) => {
  e.preventDefault();
  if (performance.now() < lock) return;
  acc += e.deltaY;
  if (Math.abs(acc) < 40) return;
  go(active + (acc < 0 ? 1 : -1));
  acc = 0;
  lock = performance.now() + 130;
}, { passive: false });

document.addEventListener("keydown", (e) => {
  if (running) {                                                   // en la película, las flechas pasan de capítulo (modo manual)
    if (manual && ["ArrowRight", "PageDown"].includes(e.key)) { e.preventDefault(); stepChapter(1); }
    if (manual && ["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); stepChapter(-1); }
    return;
  }
  if (["ArrowDown", "ArrowRight", "PageDown"].includes(e.key)) { e.preventDefault(); go(active + 1); }
  if (["ArrowUp", "ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); go(active - 1); }
  if (e.key === "Enter" && document.activeElement === document.body) show(active);
});

let touchY = null;
$("#fichero").addEventListener("pointerdown", (e) => { touchY = e.clientY; });
$("#fichero").addEventListener("pointerup", (e) => {
  if (touchY !== null && Math.abs(e.clientY - touchY) > 50) {
    swiped = true;
    setTimeout(() => { swiped = false; }, 0);
    go(active + (e.clientY < touchY ? 1 : -1));
  }
  touchY = null;
});

layout();
