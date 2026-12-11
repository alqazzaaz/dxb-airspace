"use strict";
// DXB Arrival Flow: Leaflet base map + one canvas for aircraft, trails, radar sweep and ripples.
// Data contains no identifiers: replay ids are random per file, live ids random per server day.

const $ = id => document.getElementById(id);
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const RAMP = ["--r0", "--r1", "--r2", "--r3"].map(css);
const NONE = css("--none"), BG = css("--bg"), AMBER = css("--amber"), CYAN = css("--cyan");
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const colorFor = m => m == null ? NONE : m < 2 ? RAMP[0] : m < 5 ? RAMP[1] : m < 10 ? RAMP[2] : RAMP[3];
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
  L.circle(meta.center, { radius: meta.ring_radius_m / 2, color: "#25313d", weight: 1, fill: false, interactive: false }).addTo(map);
  L.circle(meta.center, { radius: meta.ring_radius_m, color: "#3d4c5c", weight: 1, dashArray: "2 6", fill: false, interactive: false }).addTo(map);
  for (const ends of meta.runways) L.polyline(Object.values(ends), { color: "#c9d2da", weight: 3, interactive: false }).addTo(map);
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
                 pred: (k < .5 ? d[4] : e[4]) ?? null, alpha: 1 });
    } else out.push({ id, lat: d[1], lon: d[2], track: d[3] ?? 0, pred: d[4] ?? null, alpha: 1 - k });
  }
  for (const [id, e] of B) if (!A.has(id)) out.push({ id, lat: e[1], lon: e[2], track: e[3] ?? 0, pred: e[4] ?? null, alpha: k });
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
    g.addColorStop(0, "rgba(42,159,208,0)");
    g.addColorStop(.86, "rgba(42,159,208,0)");
    g.addColorStop(1, "rgba(42,159,208,.13)");
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(c.x, c.y, R, 0, Math.PI * 2); ctx.fill();
  }
  ctx.strokeStyle = "rgba(42,159,208,.35)"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(c.x, c.y); ctx.lineTo(c.x + R * Math.cos(a), c.y + R * Math.sin(a)); ctx.stroke();
}

function drawPlanes(sc) {
  const z = map.getZoom(), s = Math.max(.55, Math.min(1.1, .78 + (z - 8) * .13));
  const planes = sc.planes.slice().sort((p, q) => (p.pred ?? -1) - (q.pred ?? -1)); // highest prediction on top
  drawn = [];
  // trails
  ctx.lineWidth = 1.2; ctx.lineJoin = "round";
  for (const p of planes) {
    const pts = [];
    for (const m of sc.history) { const d = m.get(p.id); if (d) pts.push(map.latLngToContainerPoint([d[1], d[2]])); }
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

function drawRipples(now) {
  for (let i = ripples.length - 1; i >= 0; i--) {
    const r = ripples[i], e = (now - r.start) / 1400;
    if (e >= 1) { ripples.splice(i, 1); continue; }
    const q = map.latLngToContainerPoint(r.at), ease = 1 - Math.pow(1 - e, 3);
    ctx.strokeStyle = AMBER; ctx.globalAlpha = .8 * (1 - e); ctx.lineWidth = 1.5;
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

function buildSectorList() {
  $("sectors").innerHTML = Object.keys(meta.sectors).map(n =>
    `<li><span class="name">${n}</span><span class="bar"><i id="sb-${n}"></i></span><span class="val" id="sv-${n}">–</span></li>`).join("");
}

function showSectors(values) {
  for (const n of Object.keys(meta.sectors)) {
    const v = values?.[n];
    sectorArcs[n].setStyle({ color: colorFor(v ?? null) });
    const bar = $(`sb-${n}`), val = $(`sv-${n}`);
    bar.style.width = v == null ? "0%" : `${Math.min(100, Math.max(4, v / 20 * 100))}%`;
    bar.style.background = colorFor(v ?? null);
    val.textContent = v == null ? "none" : `${fmt(v)} min`;
    val.classList.toggle("empty", v == null);
    $(`sl-${n}`).textContent = v == null ? "–" : fmt(v);
  }
}

function showReplayFrame(f) {
  tween($("headline"), f.pred_recent);
  tween($("actual"), f.actual_recent);
  $("inring").textContent = f.n_in_ring;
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
  const samples = replay.frames.filter((_, i) => i % 10 === 9).map(f => ({ t: f.t, p: f.pred_recent, a: f.actual_recent }));
  const t0 = replay.frames[0].t - replay.step_s, t1 = replay.frames[replay.frames.length - 1].t;
  const vmax = Math.max(5, ...samples.flatMap(s => [s.p ?? 0, s.a ?? 0]));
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
  tip.innerHTML = `<span class="t">${hhmm(s.t)}</span> &nbsp;Predicted ${fmt(s.p)} · Actual ${fmt(s.a)} min`;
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
  const s = replay.day_stats;
  const rows = [["Model", s.mae_model], ["Time-of-day average", s.mae_hour_mean], ["“No extra time”", s.mae_zero]];
  const best = Math.min(...rows.map(r => r[1]));
  $("daystats").innerHTML = `${s.arrivals_predicted} arrivals predicted. Mean absolute error over the day:` +
    `<div class="mae">${rows.map(([k, v]) => `<span>${k}</span><span class="${v === best ? "best" : ""}">${v.toFixed(2)} min</span>`).join("")}</div>`;
  if (mode === "replay") $("status-text").textContent = `Replay · ${dayLabel(day).dd} ${day.slice(0, 4)}`;
  drawChart();
}

// ---------------------------------------------------------------- live
async function refreshLive() {
  let d;
  try { d = await (await fetch("api/live")).json(); } catch { return; }
  live.data = d;
  for (const s of d.snapshots) live.snaps.set(s.t, new Map(s.dots.map(x => [x[0], x])));
  const keep = [...live.snaps.keys()].sort((a, b) => a - b).slice(-6);
  for (const t of [...live.snaps.keys()]) if (!keep.includes(t)) live.snaps.delete(t);

  $("headline-label").textContent = "Typical extra arrival time at this hour";
  tween($("headline"), d.baseline_min);
  $("headline-sub").textContent = `Time-of-day average from the training period, ${String(d.hour).padStart(2, "0")}:00 Dubai time.`;
  const cov = d.coverage == null ? "unknown" : `${Math.round(d.coverage * 100)}%`;
  $("actual").textContent = cov;
  const card = $("coverage-card");
  card.hidden = false;
  card.classList.toggle("warn", !d.model_usable);
  card.textContent = d.model_usable
    ? `The public receiver network saw about ${cov} of DXB arrivals yesterday (${d.coverage_day}). Live model predictions are planned; until then this is the time-of-day average.`
    : `The public receiver network saw only about ${cov} of DXB arrivals yesterday (${d.coverage_day ?? "n/a"}). ` +
      `Below ${Math.round(meta.model.min_coverage_for_model * 100)}% the model is not reliable, so live mode shows the time-of-day average. ` +
      `The map shows only the aircraft the network can see.` + (d.last_error ? ` Last poll: ${d.last_error}.` : "");
  if (!d.snapshots.length) $("headline-sub").textContent += " Waiting for the first delayed snapshot…";
}

function setMode(m) {
  mode = m;
  setPlaying(false);
  $("tab-replay").setAttribute("aria-selected", m === "replay");
  $("tab-live").setAttribute("aria-selected", m === "live");
  $("status").className = `status ${m}`;
  $("timeline").classList.toggle("live", m === "live");
  $("sectors-card").hidden = $("day-card").hidden = m === "live";
  document.querySelector("#split .k").textContent = m === "live" ? "Network coverage, yesterday" : "Actual, landed last 30 min";
  document.querySelectorAll("#split .k")[1].textContent = m === "live" ? "Visible aircraft in the ring" : "Arrivals in the 40 NM ring";
  clearInterval(live.timer);
  ripples.length = 0;
  if (m === "live") {
    $("status-text").textContent = `Live · ≥ ${meta.live_delay_s / 60} min delay`;
    showSectors(null);
    $("actual")._v = null;
    refreshLive();
    live.timer = setInterval(refreshLive, 30000);
  } else {
    $("headline-label").textContent = "Predicted extra arrival time";
    $("headline-sub").textContent = "Mean prediction for flights that entered the ring in the last 30 min.";
    $("coverage-card").hidden = true;
    $("actual")._v = null;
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
  tip.textContent = best.p.pred != null ? `Predicted +${fmt(best.p.pred)} min`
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
    if (!REDUCED) drawSweep(now);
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
        showReplayFrame(replay.frames[sc.frame]);
      }
      updatePlayhead();
    } else if (mode === "live") {
      sc = liveScene();
      if (sc) {
        const c = map.latLngToContainerPoint(meta.center);
        const R = map.latLngToContainerPoint(destination(meta.center, 90, meta.ring_radius_m)).x - c.x;
        const inRing = sc.planes.filter(p => {
          const q = map.latLngToContainerPoint([p.lat, p.lon]);
          return (q.x - c.x) ** 2 + (q.y - c.y) ** 2 <= R * R;
        }).length;
        $("inring").textContent = inRing;
      }
    }
    if (sc) {
      drawPlanes(sc);
      $("clock-time").textContent = hhmm(sc.t);
    }
    drawRipples(now);
  }
  requestAnimationFrame(loop);
}

// ---------------------------------------------------------------- init
(async () => {
  meta = await (await fetch("api/meta")).json();
  resizeSky();
  drawGeometry();
  buildSectorList();
  $("delay").textContent = meta.live_delay_s / 60;
  const t = meta.model.test;
  $("model-card").textContent =
    `Model trained on ${meta.model.train_range[0]} to ${meta.model.train_range[1]}. ` +
    `On the held-out test period (${meta.model.test_range[0]} to ${meta.model.test_range[1]}) its mean absolute error was ` +
    `${t.mae_model.toFixed(2)} min, vs ${t.mae_hour_mean.toFixed(2)} for the time-of-day average and ` +
    `${t.mae_zero.toFixed(2)} for predicting no extra time.`;
  $("headline-sub").textContent = "Mean prediction for flights that entered the ring in the last 30 min.";

  $("days").innerHTML = meta.replay_days.map(d => {
    const { dw, dd } = dayLabel(d);
    return `<button role="radio" data-day="${d}" aria-checked="false"><span class="dw">${dw}</span><span class="dd">${dd}</span></button>`;
  }).join("");
  document.querySelectorAll(".days button").forEach(b => b.onclick = () => loadReplay(b.dataset.day));
  $("play").onclick = () => {
    if (replay && simT >= replay.frames[replay.frames.length - 1].t) seek(replay.frames[0].t);
    setPlaying(!playing);
  };
  document.querySelectorAll(".speed button").forEach(b => b.onclick = () => {
    speed = +b.dataset.speed;
    document.querySelectorAll(".speed button").forEach(x => x.classList.toggle("active", x === b));
  });
  $("tab-replay").onclick = () => setMode("replay");
  $("tab-live").onclick = () => setMode("live");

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
