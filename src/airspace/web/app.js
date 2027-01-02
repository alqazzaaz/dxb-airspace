"use strict";
// DXB Arrival Flow: Leaflet base map + one canvas for aircraft, trails, radar sweep and ripples.
// Data contains no identifiers: replay ids are random per file, live ids random per server day.

const $ = id => document.getElementById(id);
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const RAMP = ["--r0", "--r1", "--r2", "--r3"].map(css);
const NONE = css("--none"), BG = css("--bg"), AMBER = css("--amber"), CYAN = css("--cyan");
const RING = css("--ring") || "#3d4c5c", RING2 = css("--ring-2") || "#25313d", RUNWAY = css("--runway") || "#c9d2da";
const SWEEP = css("--sweep-rgb") || "42,159,208";
// aircraft symbology, user toggle: "plane" silhouettes or "radar" symbols (history dots, speed vector,
// data block with the predicted extra minutes only)
let SYMBOL = localStorage.getItem("symbology") === "radar" ? "radar" : "plane";
const SWEEP_ON = true, LABEL = css("--text"), RIPPLE = AMBER, MONO = css("--mono");
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
// One scale everywhere (aircraft, sectors, status, warning): cut-offs = P50/P75/P90 of half-hour averages
// in the training period, delivered by /api/meta.
let CUTS = [4.6, 7.2, 10.8], LEVELS = ["Normal", "Elevated", "Heavy", "Severe"];
const levelOf = m => m == null ? null : CUTS.filter(c => m >= c).length;
const colorFor = m => m == null ? NONE : RAMP[levelOf(m)];
const fmt = v => v == null ? "–" : v.toFixed(1);
const dubai = (t, opts) => new Date(t * 1000).toLocaleString("en-GB", { timeZone: "Asia/Dubai", ...opts });
const hhmm = t => dubai(t, { hour: "2-digit", minute: "2-digit" });
const lerp = (a, b, k) => a + (b - a) * k;
const lerpAngle = (a, b, k) => a + ((((b - a) % 360) + 540) % 360 - 180) * k;
const bearing = (la1, lo1, la2, lo2) =>
  (Math.atan2((lo2 - lo1) * Math.cos(la1 * Math.PI / 180), la2 - la1) * 180 / Math.PI + 360) % 360;

let meta, replay = null, mode = "replay", playing = false, speed = 60, simT = 0, lastFrame = -1;
let live = { snaps: new Map(), data: null, timer: null };
let drawn = [];            // screen positions of drawn planes, for hover
const ripples = [];

// ---------------------------------------------------------------- map + canvas
const map = L.map("map", { zoomControl: true, attributionControl: true, minZoom: 6, maxZoom: 12, zoomSnap: .25 });
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 12, attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
}).addTo(map);
const sky = $("sky"), ctx = sky.getContext("2d");
let W = 0, H = 0;
function resizeSky() {
  const r = map.getContainer().getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  W = r.width; H = r.height;
  sky.width = W * dpr; sky.height = H * dpr; sky.style.width = W + "px"; sky.style.height = H + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
map.on("resize", resizeSky);
map.on("zoomstart", () => sky.classList.add("zooming"));
map.on("zoomend", () => sky.classList.remove("zooming"));

// Airliner silhouette, nose up, ~22 units across.
const PLANE = new Path2D("M0-10C1.4-9 1.5-7 1.5-5L1.5-2 10 3.2 10 5.2 1.5 2.6 1.1 7.2 4 9.4 4 11 0 10-4 11-4 9.4-1.1 7.2-1.5 2.6-10 5.2-10 3.2-1.5-2-1.5-5C-1.5-7-1.4-9 0-10Z");

function destination([lat, lon], bearingDeg, distM) {
  const R = 6371000, d = distM / R, b = bearingDeg * Math.PI / 180;
  const p1 = lat * Math.PI / 180, l1 = lon * Math.PI / 180;
  const p2 = Math.asin(Math.sin(p1) * Math.cos(d) + Math.cos(p1) * Math.sin(d) * Math.cos(b));
  const l2 = l1 + Math.atan2(Math.sin(b) * Math.sin(d) * Math.cos(p1), Math.cos(d) - Math.sin(p1) * Math.sin(p2));
  return [p2 * 180 / Math.PI, l2 * 180 / Math.PI];
}

const sectorArcs = {};
function drawGeometry() {
  L.circle(meta.center, { radius: meta.ring_radius_m / 2, color: RING2, weight: 1, fill: false, interactive: false }).addTo(map);
  L.circle(meta.center, { radius: meta.ring_radius_m, color: RING, weight: 1, dashArray: "2 6", fill: false, interactive: false }).addTo(map);
  for (const ends of meta.runways) L.polyline(Object.values(ends), { color: RUNWAY, weight: 3, interactive: false }).addTo(map);
  for (const [name, [lo, hi]] of Object.entries(meta.sectors)) {
    const pts = [];
    for (let b = lo; b <= hi; b += 2) pts.push(destination(meta.center, b, meta.ring_radius_m));
    sectorArcs[name] = L.polyline(pts, { color: NONE, weight: 5, opacity: .9, lineCap: "butt", className: "sector-arc" })
      .bindTooltip(`${name} entry sector`, { sticky: true }).addTo(map);
    L.marker(destination(meta.center, (lo + hi) / 2, meta.ring_radius_m * 1.17), {
      interactive: false, icon: L.divIcon({ className: "", iconSize: [0, 0], html: `<div class="sector-label">${name}<b id="sl-${name}">–</b></div>` }),
    }).addTo(map);
  }
  const wide = innerWidth > 820;
  map.fitBounds(L.latLng(meta.center).toBounds(meta.ring_radius_m * 2.3),
    { paddingTopLeft: [10, 10], paddingBottomRight: wide ? [350, 140] : [0, 0] });
}

// ---------------------------------------------------------------- scene (replay + live share this)
// A dot is [id, lat, lon, track|null, pred|null]; maps are id -> dot.
function interp(A, B, k) {
  const out = [];
  for (const [id, d] of A) {
    const e = B.get(id);
    if (e) {
      const tA = d[3] ?? bearing(d[1], d[2], e[1], e[2]), tB = e[3] ?? tA;
      out.push({ id, lat: lerp(d[1], e[1], k), lon: lerp(d[2], e[2], k), track: lerpAngle(tA, tB, k),
                 pred: (k < .5 ? d[4] : e[4]) ?? null, hold: (k < .5 ? d[5] : e[5]) === 1, alpha: 1 });
    } else out.push({ id, lat: d[1], lon: d[2], track: d[3] ?? 0, pred: d[4] ?? null, hold: d[5] === 1, alpha: 1 - k });
  }
  for (const [id, e] of B) if (!A.has(id)) out.push({ id, lat: e[1], lon: e[2], track: e[3] ?? 0, pred: e[4] ?? null, hold: e[5] === 1, alpha: k });
  return out;
}

function frameMap(i) {
  const f = replay.frames[i];
  if (!f) return null;
  return f._m ??= new Map(f.dots.map(d => [d[0], d]));
}

function replayScene() {
  const n = replay.frames.length, t0 = replay.frames[0].t, pos = (simT - t0) / replay.step_s;
  const i = Math.max(0, Math.min(n - 1, Math.floor(pos))), k = Math.max(0, Math.min(1, pos - i));
  const A = frameMap(i), B = frameMap(i + 1) ?? A;
  const history = [];
  for (let j = 6; j >= 1; j--) { const m = frameMap(i - j); if (m) history.push(m); }
  history.push(A);
  return { t: simT, frame: i, planes: interp(A, B, k), history };
}

function liveScene() {
  const ts = [...live.snaps.keys()].sort((a, b) => a - b);
  if (!ts.length || !live.data) return null;
  // Display time trails real time by delay + one poll, so there are always two snapshots to glide between.
  let t = Date.now() / 1000 - live.data.delay_s - (live.data.poll_s ?? 180);
  t = Math.max(ts[0], Math.min(ts[ts.length - 1], t));
  let j = ts.findIndex(x => x > t) - 1;
  if (j < 0) j = ts.length - 1;
  const A = live.snaps.get(ts[j]), B = live.snaps.get(ts[j + 1]) ?? A;
  const k = ts[j + 1] ? (t - ts[j]) / (ts[j + 1] - ts[j]) : 0;
  return { t, planes: interp(A, B, k), history: ts.slice(Math.max(0, j - 3), j + 1).map(x => live.snaps.get(x)) };
}

// ---------------------------------------------------------------- drawing
function drawSweep(now) {
  const c = map.latLngToContainerPoint(meta.center);
  const R = map.latLngToContainerPoint(destination(meta.center, 90, meta.ring_radius_m)).x - c.x;
  const a = (now / 6000 % 1) * Math.PI * 2 - Math.PI / 2;
  if (ctx.createConicGradient) {
    const g = ctx.createConicGradient(a, c.x, c.y);
    g.addColorStop(0, `rgba(${SWEEP},0)`);
    g.addColorStop(.86, `rgba(${SWEEP},0)`);
    g.addColorStop(1, `rgba(${SWEEP},.13)`);
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(c.x, c.y, R, 0, Math.PI * 2); ctx.fill();
  }
  ctx.strokeStyle = `rgba(${SWEEP},.35)`; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(c.x, c.y); ctx.lineTo(c.x + R * Math.cos(a), c.y + R * Math.sin(a)); ctx.stroke();
}

function drawPlanes(sc) {
  const z = map.getZoom(), s = Math.max(.55, Math.min(1.1, .78 + (z - 8) * .13));
  const planes = sc.planes.slice().sort((p, q) => (p.pred ?? -1) - (q.pred ?? -1)); // highest prediction on top
  drawn = [];
  const hist = p => {
    const pts = [];
    for (const m of sc.history) { const d = m.get(p.id); if (d) pts.push(map.latLngToContainerPoint([d[1], d[2]])); }
    return pts;
  };
  drawHoldRings(planes);
  if (SYMBOL === "radar") return drawRadar(planes, hist);
  // trails
  ctx.lineWidth = 1.2; ctx.lineJoin = "round";
  for (const p of planes) {
    const pts = hist(p);
    if (pts.length < 2) continue;
    pts.push(map.latLngToContainerPoint([p.lat, p.lon]));
    ctx.globalAlpha = .3 * p.alpha; ctx.strokeStyle = colorFor(p.pred);
    ctx.beginPath(); pts.forEach((q, i) => i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y)); ctx.stroke();
  }
  // aircraft
  for (const p of planes) {
    const q = map.latLngToContainerPoint([p.lat, p.lon]);
    if (q.x < -20 || q.y < -20 || q.x > W + 20 || q.y > H + 20) continue;
    drawn.push({ x: q.x, y: q.y, p });
    ctx.save();
    ctx.globalAlpha = p.alpha;
    ctx.translate(q.x, q.y); ctx.rotate(p.track * Math.PI / 180); ctx.scale(s, s);
    ctx.lineWidth = 2.4 / s; ctx.strokeStyle = BG; ctx.stroke(PLANE);
    ctx.fillStyle = colorFor(p.pred); ctx.fill(PLANE);
    ctx.restore();
  }
  ctx.globalAlpha = 1;
}

// Aircraft that flew a full 360-degree loop in the last 15 min (holding / orbit): dashed violet ring.
function drawHoldRings(planes) {
  ctx.strokeStyle = HOLD; ctx.lineWidth = 1.3; ctx.setLineDash([3, 3]);
  for (const p of planes) {
    if (!p.hold) continue;
    const q = map.latLngToContainerPoint([p.lat, p.lon]);
    ctx.globalAlpha = .9 * p.alpha;
    ctx.beginPath(); ctx.arc(q.x, q.y, 13, 0, Math.PI * 2); ctx.stroke();
  }
  ctx.setLineDash([]); ctx.globalAlpha = 1;
}

// ---------------------------------------------------------------- holding areas (H3 hex layer)
const HOLD = "#c8b4ff";
const HOLD_RAMP = ["#5a43a0", "#7a5ccc", "#9d82ee", "#c8b4ff"];   // validated ordinal ramp on the map surface
const HOLD_CUTS = [0.5, 2, 5, 15];                                  // holding minutes per day per cell
let hexLayer = null;
const holdColor = v => HOLD_RAMP[HOLD_CUTS.filter(c => v >= c).length - 1];

async function toggleHex(on) {
  localStorage.setItem("holdingLayer", on ? "1" : "0");
  $("hold-toggle").setAttribute("aria-pressed", on);
  $("hold-legend").hidden = !on;
  if (!on) { hexLayer?.remove(); return; }
  if (!hexLayer) {
    const gj = await (await fetch("api/holding-areas")).json();
    $("hold-legend-days").textContent = `${gj.n_days} days, ${gj.days[0]} to ${gj.days[1]}`;
    hexLayer = L.geoJSON(gj, {
      filter: f => f.properties.holding_min_per_day >= HOLD_CUTS[0],
      style: f => ({ stroke: true, color: holdColor(f.properties.holding_min_per_day), weight: 1, opacity: .6,
                     fillColor: holdColor(f.properties.holding_min_per_day), fillOpacity: .45 }),
      onEachFeature: (f, l) => l.bindTooltip(
        `<b>${mins(f.properties.holding_min_per_day)}</b> of holding per day<br>` +
        `<span class="muted">arrivals spend ${mins(f.properties.arrival_min_per_day)} per day here in total</span>`, { sticky: true }),
    });
  }
  hexLayer.addTo(map);
  hexLayer.bringToBack();
}

// Radar-display symbology: history dots, position symbol, speed vector, data block (predicted extra min only).
function drawRadar(planes, hist) {
  ctx.font = `11px ${MONO}`; ctx.textBaseline = "middle";
  for (const p of planes) {
    const q = map.latLngToContainerPoint([p.lat, p.lon]);
    if (q.x < -40 || q.y < -40 || q.x > W + 40 || q.y > H + 40) continue;
    drawn.push({ x: q.x, y: q.y, p });
    const col = colorFor(p.pred), pts = hist(p);
    ctx.fillStyle = col;
    pts.forEach((h, i) => { ctx.globalAlpha = p.alpha * (.15 + .5 * (i + 1) / pts.length); ctx.fillRect(h.x - 1, h.y - 1, 2, 2); });
    ctx.globalAlpha = p.alpha; ctx.strokeStyle = col; ctx.lineWidth = 1.4;
    const r = Math.PI * p.track / 180, vx = Math.sin(r), vy = -Math.cos(r);
    ctx.beginPath(); ctx.moveTo(q.x + vx * 5, q.y + vy * 5); ctx.lineTo(q.x + vx * 18, q.y + vy * 18); ctx.stroke();
    if (p.pred != null) {
      ctx.strokeRect(q.x - 3.5, q.y - 3.5, 7, 7);
      ctx.strokeStyle = LABEL; ctx.globalAlpha = p.alpha * .55; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(q.x + 5, q.y - 5); ctx.lineTo(q.x + 14, q.y - 14); ctx.stroke();
      ctx.globalAlpha = p.alpha; ctx.fillStyle = LABEL;
      ctx.fillText(`+${Math.round(p.pred)}`, q.x + 16, q.y - 16);
    } else {
      ctx.beginPath(); ctx.moveTo(q.x - 3, q.y); ctx.lineTo(q.x + 3, q.y); ctx.moveTo(q.x, q.y - 3); ctx.lineTo(q.x, q.y + 3); ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
}

function drawRipples(now) {
  for (let i = ripples.length - 1; i >= 0; i--) {
    const r = ripples[i], e = (now - r.start) / 1400;
    if (e >= 1) { ripples.splice(i, 1); continue; }
    const q = map.latLngToContainerPoint(r.at), ease = 1 - Math.pow(1 - e, 3);
    ctx.strokeStyle = RIPPLE; ctx.globalAlpha = .8 * (1 - e); ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(q.x, q.y, 5 + ease * 26, 0, Math.PI * 2); ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

// Flights that just got a prediction (= just entered the 40 NM ring) get a ripple.
function spawnRipples(from, to, now) {
  if (REDUCED || to - from > 40 || to <= from) return;
  for (let f = from + 1; f <= to; f++) {
    const cur = frameMap(f), prev = frameMap(f - 1);
    if (!cur || !prev) continue;
    for (const [id, d] of cur) {
      if (d[4] != null && (prev.get(id)?.[4] ?? null) == null && ripples.length < 40) ripples.push({ at: [d[1], d[2]], start: now });
    }
  }
}

// ---------------------------------------------------------------- panel
function tween(el, to, dec = 1) {
  const from = el._v;
  el._v = to;
  cancelAnimationFrame(el._raf);
  if (to == null) { el.textContent = "–"; return; }
  if (REDUCED || from == null) { el.textContent = to.toFixed(dec); return; }
  const st = performance.now(), dur = 450;
  const step = n => {
    const k = Math.min(1, (n - st) / dur), e = 1 - Math.pow(1 - k, 3);
    el.textContent = lerp(from, to, e).toFixed(dec);
    if (k < 1) el._raf = requestAnimationFrame(step);
  };
  el._raf = requestAnimationFrame(step);
}

const SECTOR_NAMES = { NNE: "North-east", ESE: "East", WSW: "South-west", WNW: "North-west" };
const mins = v => `${v.toFixed(1)} min`;   // one decimal so text and level always agree

function buildSectorList() {
  $("sectors").innerHTML = Object.keys(meta.sectors).map(n =>
    `<li><span class="name">${SECTOR_NAMES[n] ?? n} <small>${n}</small></span><span class="bar"><i id="sb-${n}"></i></span><span class="val" id="sv-${n}">–</span></li>`).join("");
}

function showSectors(values) {
  for (const n of Object.keys(meta.sectors)) {
    const v = values?.[n];
    sectorArcs[n].setStyle({ color: colorFor(v ?? null) });
    const bar = $(`sb-${n}`), val = $(`sv-${n}`);
    bar.style.width = v == null ? "0%" : `${Math.min(100, Math.max(4, v / (CUTS[2] * 1.8) * 100))}%`;
    bar.style.background = colorFor(v ?? null);
    val.textContent = v == null ? "no arrivals" : `+${Math.round(v)} min`;
    val.classList.toggle("empty", v == null);
    $(`sl-${n}`).textContent = v == null ? "–" : `+${Math.round(v)}`;
  }
}

function setLevel(textId, swatchId, m, emptyText = "–") {
  const L = levelOf(m);
  $(textId).textContent = L == null ? emptyText : LEVELS[L];
  $(swatchId).style.background = L == null ? "transparent" : RAMP[L];
  $(swatchId).style.borderColor = L == null ? css("--line-2") : RAMP[L];
  return L;
}

const hourMean = t => {
  const h = +dubai(t, { hour: "2-digit", hour12: false }) % 24;
  return { h, v: meta.model.hour_mean_min[String(h)] ?? meta.model.train_mean_min };
};

function showReplayFrame(f, i) {
  // ---- status now: mean prediction for the arrivals that entered the ring in the last 30 min
  const L = setLevel("level-text", "level-swatch", f.now_pred, "Quiet");
  let since = null, trend = "";
  if (L != null) {
    let j = i;
    while (j > 0 && replay.levels[j - 1] === L) j--;
    since = j > 0 ? replay.frames[j].t : null;
    const before = replay.frames[i - 30]?.now_pred;      // 15 min earlier
    if (before != null) trend = f.now_pred - before >= 1 ? "↑ rising" : f.now_pred - before <= -1 ? "↓ easing" : "→ steady";
  }
  $("trend").textContent = [since ? `since ${hhmm(since)}` : "", trend].filter(Boolean).join(" · ");
  const hm = hourMean(f.t);
  $("status-lead").textContent = f.now_pred == null
    ? "No arrivals entered the area in the last 30 minutes."
    : `Arrivals entering the Dubai area now are expected to need about ${mins(f.now_pred)} longer than a straight-in approach.`;
  $("status-sub").textContent = `Typical for ${String(hm.h).padStart(2, "0")}:00: about ${mins(hm.v)}. ` +
    `${f.n_in_ring} arrival${f.n_in_ring === 1 ? "" : "s"} inside the 40 NM ring now` +
    (f.n_holding != null ? `, ${f.n_holding} of them holding (circled).` : ".");

  // ---- early warning: forecast for arrivals entering in 30-60 min
  const fc = f.fc?.["30"];
  const FL = setLevel("fc-text", "fc-swatch", fc);
  const win = `${hhmm(f.t + 1800)}–${hhmm(f.t + 3600)}`;
  const change = L == null || FL == null ? "" : FL > L ? "Delays are expected to increase. " : FL < L ? "Delays are expected to ease. " : "Expected to stay at this level. ";
  $("fc-lead").textContent = fc == null ? "–" : `${change}Arrivals entering between ${win}: about ${mins(fc)} extra.`;
  $("outlook-card").classList.toggle("alert", !!f._warn);
  $("outlook-label").textContent = f._warn ? "Early warning · Heavy delays expected" : "Early warning · next 30–60 min";

  // ---- did it hold: the same flights, predicted at entry vs actual at landing
  $("check-lead").textContent = f.check_n
    ? `${f.check_n} flight${f.check_n === 1 ? "" : "s"} landed in the last 30 min. Predicted when they entered: ` +
      `+${fmt(f.check_pred)} min on average. Actual: +${fmt(f.check_actual)} min.`
    : "No landings in the last 30 minutes.";
  showSectors(f.sectors);
}

// ---------------------------------------------------------------- timeline chart
const SVGNS = "http://www.w3.org/2000/svg";
let chart = null;   // {x, y, samples, t0, t1, ...}
const el = (tag, attrs, parent) => {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  parent?.appendChild(e);
  return e;
};

function drawChart() {
  const svg = $("chart");
  svg.innerHTML = "";
  if (!replay) return;
  const w = svg.clientWidth, h = svg.clientHeight, m = { l: 28, r: 74, t: 6, b: 16 };
  const samples = replay.frames.filter((_, i) => i % 10 === 9).map(f => ({ t: f.t, p: f.now_pred, a: f.now_actual, warn: f._warn }));
  const t0 = replay.frames[0].t - replay.step_s, t1 = replay.frames[replay.frames.length - 1].t;
  const vmax = Math.max(5, CUTS[2], ...samples.flatMap(s => [s.p ?? 0, s.a ?? 0]));
  const stepY = vmax > 30 ? 20 : vmax > 15 ? 10 : 5, ymax = Math.ceil(vmax / stepY) * stepY;
  const x = t => m.l + (t - t0) / (t1 - t0) * (w - m.l - m.r);
  const y = v => h - m.b - v / ymax * (h - m.t - m.b);
  const grid = el("g", { class: "grid" }, svg), axis = el("g", { class: "axis" }, svg);
  for (let v = 0; v <= ymax; v += stepY) {
    el("line", { x1: m.l, x2: w - m.r, y1: y(v), y2: y(v) }, grid);
    el("text", { x: m.l - 6, y: y(v) + 3, "text-anchor": "end" }, axis).textContent = v;
  }
  for (let t = Math.ceil((t0 + 4 * 3600) / 14400) * 14400 - 4 * 3600; t <= t1; t += 14400) {  // every 4 h, Dubai time
    el("text", { x: x(t), y: h - 3, "text-anchor": "middle" }, axis).textContent = hhmm(t);
  }
  const path = key => {
    let d = "", pen = false;
    for (const s of samples) {
      if (s[key] == null) { pen = false; continue; }
      d += `${pen ? "L" : "M"}${x(s.t).toFixed(1)},${y(s[key]).toFixed(1)}`; pen = true;
    }
    return d;
  };
  // "Heavy" starts at the P75 cut-off
  el("line", { class: "heavy-line", x1: m.l, x2: w - m.r, y1: y(CUTS[1]), y2: y(CUTS[1]) }, svg);
  el("text", { class: "heavy-label", x: m.l + 4, y: y(CUTS[1]) - 3 }, svg).textContent = "Heavy";
  // early-warning markers: the 30-60 min forecast says Heavy+ while it is not Heavy yet (first frame of each run)
  for (const t of replay.warnings) el("path", { class: "warn-mark", d: `M${x(t) - 4},${m.t}L${x(t) + 4},${m.t}L${x(t)},${m.t + 7}Z` }, svg);
  el("path", { class: "series s-act", d: path("a") }, svg);
  el("path", { class: "series s-pred", d: path("p") }, svg);
  // direct labels at the series ends, nudged apart if they collide
  const last = key => [...samples].reverse().find(s => s[key] != null);
  const lp = last("p"), la = last("a");
  if (lp && la) {
    let yp = y(lp.p), ya = y(la.a);
    if (Math.abs(yp - ya) < 12) { const mid = (yp + ya) / 2; [yp, ya] = yp <= ya ? [mid - 6, mid + 6] : [mid + 6, mid - 6]; }
    el("text", { class: "end-label", x: w - m.r + 6, y: yp + 4 }, svg).textContent = "Predicted";
    el("text", { class: "end-label", x: w - m.r + 6, y: ya + 4 }, svg).textContent = "Actual";
  }
  const cross = el("line", { class: "cross", y1: m.t, y2: h - m.b, visibility: "hidden" }, svg);
  const dp = el("circle", { class: "hover-dot", r: 4, fill: css("--pred"), visibility: "hidden" }, svg);
  const da = el("circle", { class: "hover-dot", r: 4, fill: css("--act"), visibility: "hidden" }, svg);
  const head = el("line", { class: "playhead", y1: m.t, y2: h - m.b }, svg);
  const cap = el("path", { class: "playhead-cap", d: "M-5,0L5,0L0,6Z" }, svg);
  chart = { x, y, m, w, h, t0, t1, samples, cross, dp, da, head, cap };
}

function updatePlayhead() {
  if (!chart) return;
  const px = chart.x(simT).toFixed(1);
  chart.head.setAttribute("x1", px); chart.head.setAttribute("x2", px);
  chart.cap.setAttribute("transform", `translate(${px},${chart.m.t})`);
}

function chartTime(evt) {
  const r = $("chart").getBoundingClientRect(), px = evt.clientX - r.left;
  const k = (px - chart.m.l) / (chart.w - chart.m.l - chart.m.r);
  return chart.t0 + Math.max(0, Math.min(1, k)) * (chart.t1 - chart.t0);
}

function chartHover(evt) {
  if (!chart || mode !== "replay") return;
  const t = chartTime(evt);
  const s = chart.samples.reduce((b, q) => Math.abs(q.t - t) < Math.abs(b.t - t) ? q : b);
  const px = chart.x(s.t);
  for (const [c, v] of [[chart.dp, s.p], [chart.da, s.a]]) {
    c.setAttribute("visibility", v == null ? "hidden" : "visible");
    if (v != null) { c.setAttribute("cx", px); c.setAttribute("cy", chart.y(v)); }
  }
  chart.cross.setAttribute("x1", px); chart.cross.setAttribute("x2", px); chart.cross.setAttribute("visibility", "visible");
  const tip = $("chart-tip");
  tip.hidden = false;
  tip.style.left = `${Math.min(Math.max(px + 14, 90), chart.w - 60)}px`;
  tip.innerHTML = `<span class="t">${hhmm(s.t)}</span> &nbsp;Predicted ${fmt(s.p)} · Actual ${fmt(s.a)} min` +
    (s.warn ? ` · <span class="w">warning active</span>` : "");
}

function chartLeave() {
  if (!chart) return;
  for (const c of [chart.cross, chart.dp, chart.da]) c.setAttribute("visibility", "hidden");
  $("chart-tip").hidden = true;
}

// ---------------------------------------------------------------- replay control
function setPlaying(on) {
  playing = on && mode === "replay";
  $("play").classList.toggle("playing", playing);
  $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
}

function seek(t) {
  simT = Math.max(replay.frames[0].t, Math.min(replay.frames[replay.frames.length - 1].t, t));
}

const dayLabel = d => {
  const dt = new Date(d + "T00:00:00Z");
  return { dw: dt.toLocaleDateString("en-GB", { weekday: "short", timeZone: "UTC" }),
           dd: dt.toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" }) };
};

async function loadReplay(day) {
  setPlaying(false);
  for (const b of document.querySelectorAll(".days button")) b.setAttribute("aria-checked", b.dataset.day === day);
  replay = await (await fetch(`api/replay/${day}`)).json();
  simT = replay.frames[0].t; lastFrame = -1; ripples.length = 0;
  replay.levels = replay.frames.map(f => levelOf(f.now_pred));
  // Early warning with hysteresis (no flicker around the cut-off): ON when the 30-60 min forecast reaches
  // Heavy while it is not Heavy yet; OFF when the forecast drops 0.5 min below the cut-off or Heavy has arrived.
  replay.warnings = [];
  let on = false, lastMark = -Infinity;
  replay.frames.forEach((f, i) => {
    const fc = f.fc?.["30"], heavyNow = (replay.levels[i] ?? 0) >= 2;
    const was = on;
    if (!on && fc != null && fc >= CUTS[1] && !heavyNow) on = true;
    else if (on && (fc == null || fc < CUTS[1] - 0.5 || heavyNow)) on = false;
    f._warn = on;
    // one marker per episode: a warning within 30 min of the previous marker continues that episode
    if (on && !was && f.t - lastMark > 1800) { replay.warnings.push(f.t); lastMark = f.t; }
  });
  const s = replay.day_stats, fcd = replay.forecast_day?.["30"];
  $("day-stats").innerHTML = `<b>This day (${day}).</b> ${s.arrivals_predicted} arrivals. Per-flight model error ` +
    `${s.mae_model.toFixed(1)} min vs ${s.mae_hour_mean.toFixed(1)} for the typical value of the hour.` +
    (fcd ? ` 30–60 min forecast error ${fcd.mae_model.toFixed(1)} min vs ${fcd.mae_hour_mean.toFixed(1)}.` : "") +
    ` ${replay.warnings.length} early warning${replay.warnings.length === 1 ? "" : "s"} issued (markers on the timeline).`;
  if (mode === "replay") $("status-text").textContent = `Replay · ${dayLabel(day).dd} ${day.slice(0, 4)}`;
  drawChart();
}

// ---------------------------------------------------------------- live
async function refreshLive() {
  let d;
  try { d = await (await fetch("api/live")).json(); } catch { return; }
  // paused by the author while this page was open: switch to the paused view
  if (d.paused) { meta.live_paused = true; live.snaps.clear(); live.data = null; if (mode === "live") setMode("live"); return; }
  live.data = d;
  for (const s of d.snapshots) live.snaps.set(s.t, new Map(s.dots.map(x => [x[0], x])));
  const keep = [...live.snaps.keys()].sort((a, b) => a - b).slice(-6);
  for (const t of [...live.snaps.keys()]) if (!keep.includes(t)) live.snaps.delete(t);

  const lm = d.live_model, useModel = !!(lm && d.model_usable);
  if (!useModel) for (const m of live.snaps.values()) for (const dot of m.values()) dot[4] = null;
  const period = d.baseline_period ? ` (${d.baseline_period} average)` : "";
  $("trend").textContent = "";
  if (useModel && lm.now_pred != null) {
    $("status-label").textContent = "Arrival congestion status · live";
    setLevel("level-text", "level-swatch", lm.now_pred);
    $("status-lead").textContent = `Arrivals that entered the Dubai area in the last 30 min are expected to need about ` +
      `${mins(lm.now_pred)} longer than a straight-in approach.`;
    $("status-sub").textContent = `Live model estimate. Typical for ${String(d.hour).padStart(2, "0")}:00: about ${mins(d.baseline_min)}${period}. ` +
      `${lm.n_visible} arrival${lm.n_visible === 1 ? "" : "s"} with a prediction on the map now.`;
  } else {
    $("status-label").textContent = "Typical extra time at this hour";
    setLevel("level-text", "level-swatch", d.baseline_min);
    $("status-lead").textContent = `At ${String(d.hour).padStart(2, "0")}:00 Dubai time, arrivals typically need about ` +
      `${mins(d.baseline_min)} longer than a straight-in approach.`;
    $("status-sub").textContent = useModel ? `No arrivals entered the area in the last 30 minutes, so this is the typical value for the hour${period}.`
      : "This is the typical value from the training period, not a live prediction.";
  }
  const q = d.quality, t = d.live_model_test;
  const card = $("coverage-card");
  card.hidden = false;
  card.classList.toggle("warn", !d.model_usable);
  const seen = q ? `Yesterday (${q.day}) the public receivers saw ${q.landings} DXB landings, ` +
    `and ${Math.round(q.complete_share * 100)}% of arrivals were tracked completely. ` : "No recent data check available. ";
  const few = d.traffic && d.traffic.low;
  if (few) card.classList.add("warn");
  const now = few ? `Right now far fewer aircraft than usual are visible: about ${Math.round(d.traffic.seen)} inside the ring ` +
    `instead of about ${Math.round(d.traffic.usual)} at this hour. The map may be missing flights. ` : "";
  card.textContent = now + seen + (useModel
    ? `That is enough data, so live predictions are shown. The live feed gives one position every ${d.poll_s ?? 180} s, so a separate live model is used` +
      (t ? `; on held-out days it was off by about ${t.mae_model.toFixed(1)} min, vs ${Math.min(t.mae_persistence, t.mae_hour_mean).toFixed(1)} for the best baseline.` : ".")
    : d.model_usable ? "That is enough data, but the live model is not available right now, so this is the typical value for the hour."
    : "That is too little data for reliable predictions, so live mode shows the typical value for the hour.") +
    " The map shows only the aircraft the receivers can see." + (d.last_error ? ` Last poll: ${d.last_error}.` : "");
  if (!d.snapshots.length) $("status-sub").textContent += " Waiting for the first delayed aircraft snapshot…";
}

// anonymous visit counter: no cookies, nothing stored in the browser; referrer host + language only
const usedModes = new Set();
function countVisit(m) {
  if (usedModes.has(m)) return;
  const view = usedModes.size === 0;
  usedModes.add(m);
  let ref = "";
  try { const r = new URL(document.referrer); if (r.host !== location.host) ref = r.hostname; } catch {}
  fetch("api/hit", { method: "POST", headers: { "Content-Type": "application/json" }, keepalive: true,
    body: JSON.stringify({ mode: m, ref, lang: navigator.language || "", view }) }).catch(() => {});
}

function setMode(m) {
  mode = m;
  countVisit(m);
  setPlaying(false);
  $("tab-replay").setAttribute("aria-selected", m === "replay");
  $("tab-live").setAttribute("aria-selected", m === "live");
  $("status").className = `status ${m}`;
  $("timeline").classList.toggle("live", m === "live");
  $("sectors-card").hidden = $("day-card").hidden = $("check-card").hidden = $("outlook-card").hidden = m === "live";
  clearInterval(live.timer);
  ripples.length = 0;
  // live mode paused by the author (api.live_paused): overlay on the map, no live data requested
  const paused = m === "live" && !!meta.live_paused;
  document.body.classList.toggle("live-paused", paused);
  $("paused-ov").hidden = $("paused-card").hidden = !paused;
  if (paused) {
    $("status-text").textContent = "Live · paused";
    showSectors(null);
    return;
  }
  if (m === "live") {
    $("status-text").textContent = `Live · ≥ ${meta.live_delay_s / 60} min delay`;
    showSectors(null);
    refreshLive();
    live.timer = setInterval(refreshLive, 30000);
  } else {
    $("status-label").textContent = "Arrival congestion status";
    $("coverage-card").hidden = true;
    if (replay) { $("status-text").textContent = `Replay · ${dayLabel(replay.day).dd} ${replay.day.slice(0, 4)}`; lastFrame = -1; }
  }
}

// ---------------------------------------------------------------- hover on aircraft
map.on("mousemove", e => {
  const tip = $("plane-tip"), q = e.containerPoint;
  let best = null, bd = 14 * 14;
  for (const d of drawn) { const dd = (d.x - q.x) ** 2 + (d.y - q.y) ** 2; if (dd < bd) { bd = dd; best = d; } }
  if (!best) { tip.hidden = true; return; }
  tip.hidden = false;
  tip.style.left = `${best.x}px`; tip.style.top = `${best.y}px`;
  tip.textContent = best.p.pred != null ? `Predicted +${fmt(best.p.pred)} min (${LEVELS[levelOf(best.p.pred)]})`
    : mode === "live" ? "Airline aircraft" : "No prediction (outside the ring or not arriving)";
});
map.on("mouseout", () => { $("plane-tip").hidden = true; });

// ---------------------------------------------------------------- main loop
let lastNow = performance.now();
function loop(now) {
  const dt = Math.min(.1, (now - lastNow) / 1000);
  lastNow = now;
  ctx.clearRect(0, 0, W, H);
  if (meta) {
    if (!REDUCED && SWEEP_ON) drawSweep(now);
    let sc = null;
    if (mode === "replay" && replay) {
      if (playing) {
        simT += dt * speed;
        const end = replay.frames[replay.frames.length - 1].t;
        if (simT >= end) { simT = end; setPlaying(false); }
      }
      sc = replayScene();
      if (sc.frame !== lastFrame) {
        if (playing) spawnRipples(lastFrame, sc.frame, now);
        lastFrame = sc.frame;
        showReplayFrame(replay.frames[sc.frame], sc.frame);
      }
      updatePlayhead();
    } else if (mode === "live") {
      sc = liveScene();
      if (meta.live_paused) $("clock-time").textContent = hhmm(Date.now() / 1000);   // paused: current Dubai time
    }
    if (sc) {
      drawPlanes(sc);
      $("clock-time").textContent = hhmm(sc.t);
    }
    drawRipples(now);
  }
  requestAnimationFrame(loop);
}

// ---------------------------------------------------------------- accuracy as data grows
let acc = null, accModel = "per_flight";
const ACC_NAMES = { per_flight: "Per-flight prediction", forecast_30: "30–60 min forecast" };

function drawAcc() {
  const pts = acc?.learning_curve?.points;
  const svg = $("acc-chart");
  svg.innerHTML = "";
  if (!pts?.length) return;
  const rows = pts.map(p => {
    const m = p[accModel];
    const base = Math.min(m.mae_hour_mean, m.mae_persistence);
    return { days: p.train_days, model: m.mae_model, base, which: base === m.mae_hour_mean ? "typical value of the hour" : "same as the last hour" };
  });
  const W = 300, H = 150, L = 30, R = 92, T = 10, B = 26;
  const xs = rows.map(r => r.days), ys = rows.flatMap(r => [r.model, r.base]);
  const x0 = 0, x1 = Math.max(...xs), y1 = Math.ceil(Math.max(...ys) + 0.5);
  const x = v => L + (v - x0) / (x1 - x0) * (W - L - R);
  const y = v => T + (1 - v / y1) * (H - T - B);
  const g = el("g", { class: "grid" }, svg), ax = el("g", { class: "axis" }, svg);
  const step = y1 > 6 ? 2 : 1;
  for (let v = 0; v <= y1; v += step) {
    el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v) }, g);
    el("text", { x: L - 6, y: y(v) + 3, "text-anchor": "end" }, ax).textContent = v;
  }
  for (const d of xs) el("text", { x: x(d), y: H - B + 14, "text-anchor": "middle" }, ax).textContent = d;
  el("text", { x: (L + W - R) / 2, y: H - 2, "text-anchor": "middle", class: "axis-title" }, ax).textContent = "days of training data";
  el("text", { x: 2, y: T - 2, class: "axis-title" }, ax).textContent = "min";
  const path = k => rows.map((r, i) => `${i ? "L" : "M"}${x(r.days)},${y(r[k])}`).join("");
  el("path", { d: path("base"), class: "series s-base" }, svg);
  el("path", { d: path("model"), class: "series s-model" }, svg);
  for (const r of rows) {
    el("circle", { cx: x(r.days), cy: y(r.base), r: 3, class: "dot d-base" }, svg);
    el("circle", { cx: x(r.days), cy: y(r.model), r: 3.5, class: "dot d-model" }, svg);
  }
  const last = rows[rows.length - 1];
  let ym = y(last.model) + 4, yb = y(last.base) + 4;
  if (Math.abs(ym - yb) < 13) { if (ym > yb) ym = yb + 13; else yb = ym + 13; }
  el("text", { x: W - R + 8, y: ym, class: "end-label" }, svg).textContent = `Model ${last.model.toFixed(1)}`;
  el("text", { x: W - R + 8, y: yb, class: "end-label" }, svg).textContent = `Baseline ${last.base.toFixed(1)}`;

  // hover: nearest training size
  const hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, svg);
  const tip = $("acc-tip");
  const cross = el("line", { y1: T, y2: H - B, class: "cross", visibility: "hidden" }, svg);
  hit.onmousemove = e => {
    const b = svg.getBoundingClientRect(), vx = (e.clientX - b.left) / b.width * W;
    const r = rows.reduce((a, c) => Math.abs(x(c.days) - vx) < Math.abs(x(a.days) - vx) ? c : a);
    cross.setAttribute("x1", x(r.days)); cross.setAttribute("x2", x(r.days)); cross.setAttribute("visibility", "visible");
    tip.hidden = false;
    tip.style.left = `${x(r.days) / W * b.width}px`;
    tip.innerHTML = `<span class="t">${r.days} days of training</span><br>Model ${r.model.toFixed(2)} min<br>` +
      `<span class="t">Best baseline ${r.base.toFixed(2)} (${r.which})</span>`;
  };
  hit.onmouseleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };

  const first = rows[0];
  const lc = acc.learning_curve;
  const sel = lc.select ?? lc.benchmark, nSel = lc.select_days ?? lc.benchmark_days;
  $("acc-text").innerHTML = `Each point is the same model trained on the N days right before ${sel[0]} and ` +
    `scored on the same ${nSel} later days (${sel[0]} to ${sel[1]}), so the points are comparable. ` +
    `${ACC_NAMES[accModel]}: average error ${first.model.toFixed(1)} min with ${first.days} days, ${last.model.toFixed(1)} with ${last.days}` +
    ` (best baseline ${last.base.toFixed(1)}).`;
}

function renderMonitoring(d) {
  const reps = d?.reports ?? [];
  if (!reps.length) return;
  $("mon-card").hidden = false;
  const st = r => r.status === "ok" ? "OK" : r.status === "alert" ? "Alert" : "Too little data";
  const pf = r => r.per_flight ? `${r.per_flight.mae_model.toFixed(1)} <span class="muted">/ ${r.per_flight.mae_hour_mean.toFixed(1)}</span>` : "–";
  const lv = reps.find(r => r.live?.mae_model != null)?.live;
  const liveTxt = lv ? `. Live predictions (${lv.n_checked} checked): ${lv.mae_model.toFixed(1)} min vs ` +
    `${Math.min(lv.mae_hour_mean, lv.mae_persistence).toFixed(1)} for the best baseline` : "";
  $("mon-table").innerHTML = `<caption>Error: model / typical value of the hour (min)${liveTxt}</caption>` +
    `<tr><th>Day</th><th title="DXB landings seen · share of arrivals tracked completely">Data</th><th>Error</th><th>Status</th></tr>` +
    reps.map(r => `<tr title="${esc((r.alerts || []).join("; "))}"><td>${r.day.slice(5)}</td>` +
      `<td>${r.quality ? `${r.quality.landings} · ${Math.round(r.quality.complete_share * 100)}%` : "–"}</td><td>${pf(r)}</td>` +
      `<td class="st-${esc(r.status.split(" ")[0])}">${st(r)}</td></tr>`).join("");
}

const esc = v => String(v ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function renderAccuracy() {
  if (!acc?.learning_curve) return;
  $("acc-card").hidden = false;
  document.querySelectorAll(".acc-tabs button").forEach(b => b.onclick = () => {
    accModel = b.dataset.m;
    document.querySelectorAll(".acc-tabs button").forEach(x => x.setAttribute("aria-checked", x === b));
    drawAcc();
  });
  drawAcc();
  // training history: one row per training run, scored on the same held-out report days
  const runs = {};
  for (const h of acc.history) {
    const k = `${h.trained_at}|${h.train_range.join()}`;
    (runs[k] ??= { at: h.trained_at, days: h.train_days, range: h.train_range })[h.model] = h;
  }
  const list = Object.values(runs).sort((a, b) => b.at.localeCompare(a.at));
  if (!list.length) { $("acc-hist").innerHTML = ""; return; }
  const f = h => h ? `${h.mae_model.toFixed(2)} <span class="muted">/ ${h.mae_best_baseline.toFixed(2)}</span>` : "–";
  $("acc-hist").innerHTML = `<caption>Training runs (error on the held-out report days: model / best baseline, min)</caption>` +
    `<tr><th>Trained</th><th>Data</th><th>Per-flight</th><th>Forecast</th></tr>` +
    list.map(r => `<tr><td>${r.at.slice(0, 10)}</td><td>${r.days} d</td><td>${f(r.per_flight)}</td><td>${f(r.forecast_30_60)}</td></tr>` +
      ((r.per_flight?.note || r.forecast_30_60?.note) ? `<tr class="note-row"><td colspan="4">${esc(r.per_flight?.note || r.forecast_30_60?.note)}</td></tr>` : "")).join("");
}

// ---------------------------------------------------------------- init
(async () => {
  meta = await (await fetch("api/meta")).json();
  fetch("api/monitoring?days=14").then(r => r.json()).then(renderMonitoring).catch(() => {});
  fetch("api/accuracy").then(r => r.json()).then(d => { acc = d; renderAccuracy(); }).catch(() => {});
  resizeSky();
  drawGeometry();
  buildSectorList();
  $("delay").textContent = meta.live_delay_s / 60;
  CUTS = meta.thresholds_min; LEVELS = meta.levels;
  const c = CUTS.map(v => v.toFixed(1));
  $("ramp").innerHTML = LEVELS.map((n, i) =>
    `<span><i style="--c:${RAMP[i]}"></i>${n} <em>${i === 0 ? `&lt; ${c[0]}` : i === 3 ? `≥ ${c[2]}` : `${c[i - 1]}–${c[i]}`}</em></span>`).join("") +
    `<span><i style="--c:${NONE}"></i>no prediction</span>`;
  $("levels-text").textContent = `The cut-offs are the 50th, 75th and 90th percentiles of half-hour averages in the ` +
    `training period (${meta.model.train_range[0]} to ${meta.model.train_range[1]}): Normal below ${c[0]} min, Elevated ` +
    `${c[0]}–${c[1]}, Heavy ${c[1]}–${c[2]}, Severe from ${c[2]}. "Heavy" therefore means worse than 75% of half-hours in training.`;
  const t = meta.model.test, fc = meta.forecast, wm = fc.warn.model, wh = fc.warn.hour_mean;
  $("model-card").innerHTML =
    `<b>How good it is</b> (held-out test days ${meta.model.test_range[0]} to ${meta.model.test_range[1]}, never used for training). ` +
    `Per-flight prediction: average error ${t.mae_model.toFixed(1)} min, vs ${t.mae_hour_mean.toFixed(1)} for the typical value of the hour ` +
    `and ${t.mae_persistence.toFixed(1)} for "same as the last hour". 30–60 min forecast: ${fc.mae_model.toFixed(1)} min vs ` +
    `${fc.mae_hour_mean.toFixed(1)} for the typical value. As a warning for Heavy or worse: ${Math.round(wm.precision * 100)}% of its ` +
    `warnings were right and it caught ${Math.round(wm.recall * 100)}% of Heavy periods (the hour-of-day baseline: ` +
    `${Math.round(wh.precision * 100)}% / ${Math.round(wh.recall * 100)}%). A modest gain: without flight schedules it only sees ` +
    `traffic once it is close to Dubai.`;

  $("days").innerHTML = meta.replay_days.map(d => {
    const { dw, dd } = dayLabel(d);
    return `<button role="radio" data-day="${d}" aria-checked="false"><span class="dw">${dw}</span><span class="dd">${dd}</span></button>`;
  }).join("");
  document.querySelectorAll(".days button").forEach(b => b.onclick = () => loadReplay(b.dataset.day));
  $("play").onclick = () => {
    if (replay && simT >= replay.frames[replay.frames.length - 1].t) seek(replay.frames[0].t);
    setPlaying(!playing);
  };
  const speedBtns = [...document.querySelectorAll(".speed button")];
  speedBtns.forEach((b, i) => b.onclick = () => {
    // phones show only the active speed: tapping it cycles 60x -> 300x -> 900x
    if (b.classList.contains("active") && matchMedia("(max-width: 820px)").matches) b = speedBtns[(i + 1) % speedBtns.length];
    speed = +b.dataset.speed;
    speedBtns.forEach(x => x.classList.toggle("active", x === b));
  });
  const syms = document.querySelectorAll(".symbology button");
  const setSym = v => { SYMBOL = v; localStorage.setItem("symbology", v); syms.forEach(b => b.setAttribute("aria-checked", b.dataset.sym === v)); };
  syms.forEach(b => b.onclick = () => setSym(b.dataset.sym));
  setSym(SYMBOL);
  $("hold-toggle").onclick = () => toggleHex($("hold-toggle").getAttribute("aria-pressed") !== "true");
  if (localStorage.getItem("holdingLayer") === "1" || new URLSearchParams(location.search).has("holding")) toggleHex(true);
  // phones: the panel is a bottom sheet
  $("sheet-handle").onclick = () => {
    const open = $("panel").classList.toggle("open");
    // half-height sheet: shift the map so the airport and ring stay in the visible top half
    const shift = ($("panel").offsetHeight - $("sheet-handle").offsetHeight) / 2;
    map.panBy([0, open ? shift : -shift], { animate: true, duration: .3 });
    $("sheet-handle").setAttribute("aria-expanded", open);
    $("sheet-label").textContent = open ? "Hide details" : "Show details";
    if (!open) $("panel").scrollTop = 0;
  };
  if (new URLSearchParams(location.search).get("sheet") === "open") $("sheet-handle").click();
  $("tab-replay").onclick = () => setMode("replay");
  $("tab-live").onclick = () => setMode("live");
  $("paused-replay").onclick = () => setMode("replay");

  const svg = $("chart");
  let dragging = false;
  svg.addEventListener("pointerdown", e => { if (mode !== "replay" || !chart) return; dragging = true; svg.setPointerCapture(e.pointerId); seek(chartTime(e)); ripples.length = 0; });
  svg.addEventListener("pointermove", e => { chartHover(e); if (dragging) seek(chartTime(e)); });
  svg.addEventListener("pointerup", () => { dragging = false; });
  svg.addEventListener("pointerleave", chartLeave);
  addEventListener("resize", () => { drawChart(); resizeSky(); });
  addEventListener("keydown", e => {
    if (mode !== "replay" || !replay || e.target.closest("button, input, select, summary")) return;
    if (e.code === "Space") { e.preventDefault(); setPlaying(!playing); }
    if (e.code === "ArrowRight") seek(simT + 300);
    if (e.code === "ArrowLeft") seek(simT - 300);
  });

  setMode(location.hash === "#live" ? "live" : "replay");
  const days = meta.replay_days;
  // deep link: #YYYY-MM-DD or #YYYY-MM-DD@HH:MM (Dubai time)
  const h = location.hash.match(/^#(\d{4}-\d{2}-\d{2})(?:@(\d{2}):(\d{2}))?$/);
  const start = h && days.includes(h[1]) ? h[1] : days.includes("2025-12-30") ? "2025-12-30" : days[days.length - 1];
  requestAnimationFrame(loop);
  if (start) {
    await loadReplay(start);
    if (h?.[2]) seek(Date.parse(start + "T00:00:00Z") / 1000 + (((+h[2] - 4) * 3600 + +h[3] * 60) + 86400) % 86400);
  }
})();
