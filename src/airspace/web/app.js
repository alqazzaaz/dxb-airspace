"use strict";

const COLORS = ["--c0", "--c1", "--c2", "--c3"].map(v => getComputedStyle(document.documentElement).getPropertyValue(v).trim());
const NONE = getComputedStyle(document.documentElement).getPropertyValue("--cn").trim();
const colorFor = m => m == null ? NONE : m < 2 ? COLORS[0] : m < 5 ? COLORS[1] : m < 10 ? COLORS[2] : COLORS[3];
const fmt = v => v == null ? "–" : v.toFixed(1);
const dubaiTime = t => new Date(t * 1000).toLocaleTimeString("en-GB", { timeZone: "Asia/Dubai", hour: "2-digit", minute: "2-digit" });

const $ = id => document.getElementById(id);
let meta, replay = null, frameIdx = 0, playing = false, speed = 60, lastTick = 0, liveTimer = null, mode = "replay";

const map = L.map("map", { zoomControl: true, preferCanvas: true }).setView([25.25, 55.36], 8);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 12, attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
}).addTo(map);
const dotLayer = L.layerGroup().addTo(map);
const sectorArcs = {};

function destination([lat, lon], bearingDeg, distM) {
  const R = 6371000, d = distM / R, b = bearingDeg * Math.PI / 180;
  const p1 = lat * Math.PI / 180, l1 = lon * Math.PI / 180;
  const p2 = Math.asin(Math.sin(p1) * Math.cos(d) + Math.cos(p1) * Math.sin(d) * Math.cos(b));
  const l2 = l1 + Math.atan2(Math.sin(b) * Math.sin(d) * Math.cos(p1), Math.cos(d) - Math.sin(p1) * Math.sin(p2));
  return [p2 * 180 / Math.PI, l2 * 180 / Math.PI];
}

function drawGeometry() {
  L.circle(meta.center, { radius: meta.ring_radius_m, color: "#5f6368", weight: 1, dashArray: "4 4", fill: false }).addTo(map);
  for (const ends of meta.runways) {
    L.polyline(Object.values(ends), { color: "#3c4043", weight: 4 }).addTo(map);
  }
  for (const [name, [lo, hi]] of Object.entries(meta.sectors)) {
    const pts = [];
    for (let b = lo; b <= hi; b += 2) pts.push(destination(meta.center, b, meta.ring_radius_m));
    sectorArcs[name] = L.polyline(pts, { color: NONE, weight: 10, opacity: 0.85 }).addTo(map)
      .bindTooltip(`${name} entry sector`);
    const mid = destination(meta.center, (lo + hi) / 2, meta.ring_radius_m * 1.12);
    L.marker(mid, { icon: L.divIcon({ className: "", html: `<b style="font-size:12px;color:#3c4043">${name}</b>` }) }).addTo(map);
  }
  map.fitBounds(L.latLng(meta.center).toBounds(meta.ring_radius_m * 2.6));
}

function drawDots(dots) {
  dotLayer.clearLayers();
  for (const [lat, lon, pred] of dots) {
    L.circleMarker([lat, lon], { radius: 5, weight: 1, color: "#ffffff", fillColor: colorFor(pred ?? null), fillOpacity: 0.95 })
      .addTo(dotLayer);
  }
}

function drawSectors(values) {
  const list = $("sectors");
  list.innerHTML = "";
  for (const name of Object.keys(meta.sectors)) {
    const v = values ? values[name] : undefined;
    sectorArcs[name].setStyle({ color: v == null ? NONE : colorFor(v) });
    const li = document.createElement("li");
    li.innerHTML = `<span>${name}</span><span>${v == null ? "no arrivals" : fmt(v) + " min"}</span>`;
    list.appendChild(li);
  }
}

// ---------------------------------------------------------------- replay
function showFrame(i) {
  frameIdx = Math.max(0, Math.min(i, replay.frames.length - 1));
  const f = replay.frames[frameIdx];
  $("slider").value = frameIdx;
  $("clock").textContent = `${replay.day} · ${dubaiTime(f.t)} Dubai time`;
  drawDots(f.dots);
  drawSectors(f.sectors);
  $("headline").textContent = fmt(f.pred_recent);
  $("headline-sub").textContent =
    `Mean prediction for flights that entered the ring in the last 30 min. Actual for flights that landed in the last 30 min: ${fmt(f.actual_recent)} min. ${f.n_in_ring} arrivals inside the ring.`;
}

async function loadReplay(day) {
  playing = false; $("play").textContent = "Play";
  replay = await (await fetch(`api/replay/${day}`)).json();
  $("slider").max = replay.frames.length - 1;
  const s = replay.day_stats;
  $("coverage-box").hidden = false;
  $("coverage-box").textContent =
    `${day}: ${s.arrivals_predicted} arrivals predicted. Mean error over the day: model ${s.mae_model} min, ` +
    `time-of-day average ${s.mae_hour_mean} min, "no extra time" ${s.mae_zero} min. ` +
    `This day was not used for training.`;
  showFrame(0);
}

function tick(now) {
  if (playing && mode === "replay") {
    const dt = (now - lastTick) / 1000;
    const advance = Math.floor(dt * speed / replay.step_s);
    if (advance >= 1) {
      lastTick = now;
      if (frameIdx + advance >= replay.frames.length) { playing = false; $("play").textContent = "Play"; }
      showFrame(frameIdx + advance);
    }
  } else {
    lastTick = now;
  }
  requestAnimationFrame(tick);
}

// ---------------------------------------------------------------- live
async function refreshLive() {
  const d = await (await fetch("api/live")).json();
  drawDots(d.dots.map(([a, b]) => [a, b, null]));
  drawSectors(null);
  $("clock").textContent = d.snapshot_t ? `Positions as of ${dubaiTime(d.snapshot_t)} Dubai time (delayed ${d.delay_s / 60} min)` : "Waiting for the first delayed snapshot…";
  $("headline-label").textContent = "Typical extra arrival time at this hour";
  $("headline").textContent = fmt(d.baseline_min);
  const cov = d.coverage == null ? "unknown" : `${Math.round(d.coverage * 100)}%`;
  $("headline-sub").textContent = `Time-of-day average from the training period (${String(d.hour).padStart(2, "0")}:00 Dubai time).`;
  $("coverage-box").hidden = false;
  $("coverage-box").textContent = d.model_usable
    ? `Coverage of the public receiver network yesterday: ${cov}. Live model predictions are planned; until then this is the time-of-day average.`
    : `The public receiver network saw only about ${cov} of DXB arrivals yesterday (${d.coverage_day ?? "n/a"}). ` +
      `Below ${Math.round(meta.model.min_coverage_for_model * 100)}% the model is not reliable, so live mode shows the time-of-day average. ` +
      `Dots show only the aircraft the network can see.` + (d.last_error ? ` Last poll: ${d.last_error}.` : "");
}

function setMode(m) {
  mode = m;
  $("tab-replay").setAttribute("aria-selected", m === "replay");
  $("tab-live").setAttribute("aria-selected", m === "live");
  $("replay-controls").hidden = m !== "replay";
  $("sectors-box").hidden = m !== "replay";
  clearInterval(liveTimer);
  if (m === "live") {
    refreshLive();
    liveTimer = setInterval(refreshLive, 60000);
  } else {
    $("headline-label").textContent = "Predicted extra arrival time";
    if (replay) loadReplay(replay.day);
  }
}

// ---------------------------------------------------------------- init
(async () => {
  meta = await (await fetch("api/meta")).json();
  drawGeometry();
  $("delay").textContent = meta.live_delay_s / 60;
  const t = meta.model.test;
  $("model-card").textContent =
    `Model trained on ${meta.model.train_range[0]} to ${meta.model.train_range[1]}. ` +
    `Test period ${meta.model.test_range[0]} to ${meta.model.test_range[1]}: mean absolute error ${t.mae_model.toFixed(2)} min ` +
    `vs ${t.mae_hour_mean.toFixed(2)} (time-of-day average) and ${t.mae_zero.toFixed(2)} (predicting no extra time).`;
  const sel = $("day");
  for (const d of meta.replay_days) sel.add(new Option(d, d));
  sel.onchange = () => loadReplay(sel.value);
  $("slider").oninput = e => showFrame(+e.target.value);
  $("play").onclick = () => { playing = !playing; $("play").textContent = playing ? "Pause" : "Play"; };
  document.querySelectorAll(".speed button").forEach(b => b.onclick = () => {
    speed = +b.dataset.speed;
    document.querySelectorAll(".speed button").forEach(x => x.classList.toggle("active", x === b));
  });
  $("tab-replay").onclick = () => setMode("replay");
  $("tab-live").onclick = () => setMode("live");
  if (meta.replay_days.length) await loadReplay(meta.replay_days[meta.replay_days.length - 1]);
  requestAnimationFrame(tick);
})();
