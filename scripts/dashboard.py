#!/usr/bin/env python3
"""Build results/dashboard.html: one self-contained page with every result.

    python scripts/dashboard.py

Reads results/csv/{cpu,gpu,barrier}.csv, runs the serial programs once on the
largest grid to draw the maps, and writes a single HTML file (data, charts and
images inline) that opens offline in any browser. Needs matplotlib.
"""
import base64, csv, io, json, os, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = ".exe" if os.name == "nt" else ""


def load(name):
    path = os.path.join(ROOT, "results", "csv", name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def grid(prefix):
    meta = dict(l.strip().split("=", 1) for l in open(prefix + ".meta") if "=" in l)
    return np.fromfile(prefix + ".bin", dtype=np.float32).reshape(int(meta["rows"]), int(meta["cols"]))


def jpeg(rgb):
    buf = io.BytesIO()
    plt.imsave(buf, np.clip(rgb, 0, 1), format="jpeg", pil_kwargs={"quality": 85})
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def maps(size):
    """Run the serial programs on the largest grid and render four maps."""
    side = size.split("x")[0]
    data = os.path.join(ROOT, "data", f"kodagu_{side}")
    out = os.path.join(ROOT, "out")
    os.makedirs(out, exist_ok=True)
    runs = {"hillshade": ["hillshade_serial", data, f"{out}/map_hs"],
            "viewshed": ["viewshed_serial", data, f"{out}/map_vs", "peak"],
            "flood": ["flood_serial", data, f"{out}/map_fl", "30"]}
    for name, cmd in runs.items():
        exe = os.path.join(ROOT, "bin", cmd[0] + EXE)
        if not os.path.exists(exe):
            print(f"(no {cmd[0]} - build with make; maps skipped)")
            return None
        subprocess.run([exe] + cmd[1:], check=True, capture_output=True)

    step = max(1, int(side) // 1024)                      # keep the page small
    dem = grid(data)[::step, ::step]
    hs = grid(f"{out}/map_hs")[::step, ::step] / 255.0
    vs = grid(f"{out}/map_vs")[::step, ::step]
    fl = grid(f"{out}/map_fl")[::step, ::step]
    full = grid(data)
    peak = np.unravel_index(np.argmax(full), full.shape)
    low = np.unravel_index(np.argmin(full), full.shape)

    shade = np.repeat(hs[..., None], 3, axis=2)
    norm = (dem - dem.min()) / (dem.max() - dem.min())
    relief = plt.get_cmap("terrain")(norm)[..., :3] * (0.55 + 0.45 * shade)

    seen = shade * 0.85
    seen[vs != 0] = 0.45 * seen[vs != 0] + 0.55 * np.array([0.89, 0.29, 0.28])
    wet = shade * 0.85
    wet[fl != 0] = np.array([0.16, 0.47, 0.84])

    return {
        "relief": jpeg(relief), "hillshade": jpeg(shade), "viewshed": jpeg(seen), "flood": jpeg(wet),
        "size": size, "elev_min": round(float(full.min()), 1), "elev_max": round(float(full.max()), 1),
        "peak": [int(peak[0]) / full.shape[0], int(peak[1]) / full.shape[1]],
        "low": [int(low[0]) / full.shape[0], int(low[1]) / full.shape[1]],
        "visible_pct": round(100.0 * float((grid(f"{out}/map_vs") != 0).mean()), 2),
        "wet_cells": int((grid(f"{out}/map_fl") != 0).sum()),
    }


def main():
    cpu, gpu, barrier = load("cpu.csv"), load("gpu.csv"), load("barrier.csv")
    if not cpu and not gpu:
        sys.exit("no results yet: run scripts/bench.py cpu first")
    sizes = sorted({r["size"] for r in cpu + gpu}, key=lambda s: int(s.split("x")[0]))
    payload = {"cpu": cpu, "gpu": gpu, "barrier": barrier, "maps": maps(sizes[-1])}
    page = TEMPLATE.replace("/*DATA*/null", json.dumps(payload))
    path = os.path.join(ROOT, "results", "dashboard.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote results/dashboard.html ({len(page) // 1024} KB) - open it in a browser")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PAGP Terrain Parallel</title>
<style>
:root {
  --bg: #f7f6f2; --card: #ffffff; --ink: #1f1f1e; --ink2: #55544e; --muted: #8a897f;
  --line: #e4e3dd; --grid: #eeede8;
  --c1: #2a78d6; --c2: #eb6834; --c3: #1baf7a; --c4: #eda100; --c5: #e87ba4; --c7: #6250d6;
  --ok: #008300; --bad: #e34948;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #121211; --card: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --muted: #8f8e85;
    --line: #2e2e2b; --grid: #262624;
    --c1: #3987e5; --c2: #d95926; --c3: #199e70; --c4: #c98500; --c5: #d55181; --c7: #9085e9;
    --ok: #0ca30c; --bad: #e66767;
  }
}
:root[data-theme="dark"] {
  --bg: #121211; --card: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --muted: #8f8e85;
  --line: #2e2e2b; --grid: #262624;
  --c1: #3987e5; --c2: #d95926; --c3: #199e70; --c4: #c98500; --c5: #d55181; --c7: #9085e9;
  --ok: #0ca30c; --bad: #e66767;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 24px 16px 64px; }
header { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 0 0 4px; }
.sub { color: var(--ink2); margin: 0; max-width: 760px; }
.note { color: var(--ink2); font-size: 13px; margin: 4px 0 12px; max-width: 900px; }
section { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 18px; margin-top: 16px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-top: 18px; }
.tile { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; }
.tile .k { color: var(--ink2); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
.tile .v { font-size: 28px; font-weight: 650; margin: 2px 0; font-variant-numeric: tabular-nums; }
.tile .d { color: var(--muted); font-size: 12px; }
.maps { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 12px; }
figure { margin: 0; }
.mapbox { position: relative; }
figure img { width: 100%; display: block; border-radius: 8px; border: 1px solid var(--line); }
.pin { position: absolute; transform: translate(-50%, -50%); font-size: 18px; text-shadow: 0 0 3px #000; }
figcaption { font-size: 13px; color: var(--ink2); margin-top: 6px; }
figcaption b { color: var(--ink); font-weight: 600; }
.controls { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin: 8px 0 12px; }
.seg { display: inline-flex; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.seg button { border: 0; background: transparent; color: var(--ink2); padding: 6px 12px; font: inherit; cursor: pointer; }
.seg button.on { background: var(--ink); color: var(--card); }
select, .themebtn { font: inherit; color: var(--ink); background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 5px 8px; }
.themebtn { cursor: pointer; }
.row2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 18px; }
.chart { width: 100%; position: relative; }
.chart svg { width: 100%; height: auto; display: block; overflow: visible; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: var(--ink2); margin-top: 6px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 18px; height: 0; border-top: 2px solid; display: inline-block; }
.legend i.box { height: 10px; border: 0; border-radius: 2px; }
.tip { position: fixed; pointer-events: none; background: var(--card); color: var(--ink); border: 1px solid var(--line);
  border-radius: 8px; padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 16px rgba(0,0,0,.15); display: none; z-index: 10;
  font-variant-numeric: tabular-nums; max-width: 280px; }
.tip b { font-weight: 600; }
.axis text { fill: var(--muted); font-size: 11px; }
.axis line, .axis path { stroke: var(--line); }
.gridl { stroke: var(--grid); }
.lbl { fill: var(--ink2); font-size: 11px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { color: var(--ink2); font-weight: 600; position: sticky; top: 0; background: var(--card); }
td.n, th.n { text-align: right; }
.tablewrap { max-height: 460px; overflow: auto; border: 1px solid var(--line); border-radius: 8px; }
.pass { color: var(--ok); } .fail { color: var(--bad); }
.empty { color: var(--ink2); border: 1px dashed var(--line); border-radius: 8px; padding: 18px; }
code { font-size: 12px; background: var(--grid); padding: 1px 5px; border-radius: 4px; }
</style>
</head>
<body>
<main>
<header>
  <div>
    <h1>PAGP Terrain Parallel</h1>
    <p class="sub">How much faster do three grid computations run with OpenMP threads, MPI processes and a GPU, and what limits each one?
      Every number below was measured; every parallel output was checked cell by cell against the serial result.</p>
  </div>
  <button class="themebtn" id="theme">Theme: auto</button>
</header>

<div class="tiles" id="tiles"></div>

<section>
  <h2>What is computed</h2>
  <p class="note" id="mapnote"></p>
  <div class="maps" id="maps"></div>
</section>

<section>
  <h2>Strong scaling</h2>
  <p class="note">Speedup = serial time / parallel time for the same grid. Dotted line = ideal (p workers, p times faster).
    This machine has 4 performance and 6 efficiency cores, so workers 5 to 10 are slower.</p>
  <div class="controls">
    <div class="seg" id="wl"></div>
    <select id="size" aria-label="grid size"></select>
  </div>
  <div class="row2">
    <div><div class="chart" id="scaling"></div><div class="legend" id="scalingLeg"></div></div>
    <div><div class="chart" id="eff"></div><div class="legend" id="effLeg"></div></div>
  </div>
  <p class="note" id="wlnote"></p>
</section>

<section>
  <h2>Load balance: viewshed from the peak</h2>
  <p class="note">Rays to distant cells are long, rays near the observer are short, so some rows cost far more than others.
    Imbalance = busiest worker / average worker (1.00 = perfectly even). Static blocks give one worker the expensive band;
    dynamic scheduling and cyclic rows spread it out.</p>
  <div class="controls"><span class="note" style="margin:0">workers</span><div class="seg" id="pSel"></div></div>
  <div class="row2">
    <div><div class="chart" id="balance"></div></div>
    <div><div class="chart" id="imb"></div><div class="legend" id="imbLeg"></div></div>
  </div>
</section>

<section>
  <h2>Communication and synchronisation</h2>
  <p class="note">MPI processes share nothing, so data must be sent: hillshade scatters the grid and gathers the result;
    flood exchanges halo rows and runs an Allreduce on every pass. OpenMP threads share memory but must meet at barriers.</p>
  <div class="row2">
    <div><div class="chart" id="mpiHs"></div><div class="legend" id="mpiHsLeg"></div></div>
    <div><div class="chart" id="mpiFl"></div><div class="legend" id="mpiFlLeg"></div></div>
  </div>
  <div class="row2" style="margin-top:18px">
    <div><div class="chart" id="barrier"></div></div>
    <div><p class="note" id="barrierNote" style="margin-top:28px"></p></div>
  </div>
</section>

<section>
  <h2>Problem size</h2>
  <p class="note">Best speedup over all worker counts, per grid size. Bigger grids give each worker more work between
    synchronisation points, so parallel efficiency recovers (Gustafson).</p>
  <div class="row2" id="sizeCharts"></div>
  <div class="legend" id="sizeLeg"></div>
</section>

<section id="gpuSec">
  <h2>GPU: CUDA and OpenACC</h2>
  <div id="gpu"></div>
</section>

<section>
  <h2>All runs</h2>
  <div class="controls">
    <select id="fWl" aria-label="workload"><option value="">all workloads</option></select>
    <select id="fImpl" aria-label="version"><option value="">all versions</option></select>
    <select id="fSize" aria-label="size"><option value="">all sizes</option></select>
    <span class="note" id="count" style="margin:0"></span>
  </div>
  <div class="tablewrap"><table id="runs"></table></div>
</section>
</main>
<div class="tip" id="tip"></div>

<script>
const D = /*DATA*/null;
const WL = ["hillshade", "viewshed", "flood"];
const STY = {
  "OpenMP static":  {c: "--c1", dash: "", m: "circle"},
  "OpenMP dynamic": {c: "--c2", dash: "", m: "square"},
  "OpenMP guided":  {c: "--c3", dash: "", m: "tri"},
  "MPI block":      {c: "--c7", dash: "6 4", m: "diamond"},
  "MPI cyclic":     {c: "--c5", dash: "6 4", m: "tri"},
};
const NOTES = {
  hillshade: "Regular stencil: every cell costs the same and needs only its neighbours. OpenMP scales well up to the 4 performance cores; MPI pays to scatter the grid and gather the result.",
  viewshed: "Irregular: cost per cell ranges from 1 to 2000 ray steps. Dynamic scheduling (OpenMP) and cyclic rows (MPI) balance the load and win.",
  flood: "Iterative: 124 to 1412 passes, each ending in a global 'did anything change?' test. Barriers (OpenMP) and halo exchange + Allreduce (MPI) every pass limit scaling, badly on small grids.",
};
const num = v => +v;
const sizeKey = s => +s.split("x")[0];
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt = (v, d = 1) => v >= 100 ? v.toFixed(0) : v.toFixed(d);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

function seriesName(r) {
  if (r.impl === "openmp") return "OpenMP " + (r.schedule || "static").split(",")[0];
  if (r.impl === "mpi") return "MPI " + (r.schedule || "block");
  return r.impl;
}
function serialMs(rows, w, size, obs = "peak") {
  const r = rows.find(r => r.impl === "serial" && r.workload === w && r.size === size && (w !== "viewshed" || r.observer === obs));
  return r ? num(r.time_ms) : NaN;
}
function scaling(w, size) {
  const out = {};
  for (const r of D.cpu) {
    if (r.workload !== w || r.size !== size || (r.impl !== "openmp" && r.impl !== "mpi")) continue;
    const name = seriesName(r), t = num(r.time_ms), s = serialMs(D.cpu, w, size) / t, p = num(r.workers);
    (out[name] = out[name] || []).push({x: p, y: s, t, eff: s / p, r});
  }
  for (const k in out) out[k].sort((a, b) => a.x - b.x);
  return out;
}

/* ---------- tiny SVG chart kit ---------- */
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
const tip = document.getElementById("tip");
function showTip(ev, html) {
  tip.innerHTML = html; tip.style.display = "block";
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + w > innerWidth - 8) x = ev.clientX - w - 14;
  if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function hideTip() { tip.style.display = "none"; }
function nice(max) {
  const p = Math.pow(10, Math.floor(Math.log10(max || 1))), f = max / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p;
}
function frame(node, {W = 520, H = 300, xLabel = "", yLabel = "", ymax, xs, xcat, title}) {
  node.innerHTML = "";
  const m = {l: 52, r: 14, t: title ? 30 : 12, b: 40};
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title || yLabel}, node);
  if (title) el("text", {x: 0, y: 14, class: "lbl", style: "font-size:13px;fill:var(--ink);font-weight:600"}, svg).textContent = title;
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const step = nice(ymax / 5), nt = Math.max(1, Math.ceil(ymax / step - 1e-9)), top = step * nt;
  const y = v => m.t + ih - v / top * ih;
  let x;
  if (xcat) { const bw = iw / xcat.length; x = i => m.l + bw * (i + 0.5); x.bw = bw; }
  else { const lo = Math.min(...xs), hi = Math.max(...xs); x = v => m.l + (hi === lo ? iw / 2 : (v - lo) / (hi - lo) * iw); }
  const ax = el("g", {class: "axis"}, svg);
  for (let i = 0; i <= nt; i++) {
    const v = step * i, yy = y(v);
    el("line", {x1: m.l, x2: m.l + iw, y1: yy, y2: yy, class: "gridl"}, ax);
    el("text", {x: m.l - 8, y: yy + 4, "text-anchor": "end"}, ax).textContent = +v.toFixed(3);
  }
  const ticks = xcat ? xcat.map((c, i) => [x(i), c]) : xs.map(v => [x(v), v]);
  for (const [xx, label] of ticks) el("text", {x: xx, y: m.t + ih + 18, "text-anchor": "middle"}, ax).textContent = label;
  el("line", {x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih}, ax);
  el("text", {x: m.l + iw / 2, y: H - 4, "text-anchor": "middle", class: "lbl"}, svg).textContent = xLabel;
  el("text", {x: 12, y: m.t + ih / 2, "text-anchor": "middle", class: "lbl", transform: `rotate(-90 12 ${m.t + ih / 2})`}, svg).textContent = yLabel;
  return {svg, x, y, m, iw, ih, top};
}
function marker(g, kind, cx, cy, color) {
  const s = 4.5, st = `fill:var(${color});stroke:var(--card);stroke-width:1.5`;
  if (kind === "square") return el("rect", {x: cx - s, y: cy - s, width: 2 * s, height: 2 * s, style: st}, g);
  if (kind === "tri") return el("path", {d: `M${cx} ${cy - s - 1}L${cx + s + 1} ${cy + s}L${cx - s - 1} ${cy + s}Z`, style: st}, g);
  if (kind === "diamond") return el("path", {d: `M${cx} ${cy - s - 1}L${cx + s + 1} ${cy}L${cx} ${cy + s + 1}L${cx - s - 1} ${cy}Z`, style: st}, g);
  return el("circle", {cx, cy, r: s, style: st}, g);
}
function lineChart(node, series, o) {
  const xs = [...new Set(Object.values(series).flat().map(p => p.x))].sort((a, b) => a - b);
  const ymax = Math.max(o.ideal ? Math.max(...xs) : 0, ...Object.values(series).flat().map(p => p.y)) * 1.05;
  const f = frame(node, {...o, xs, ymax});
  if (o.ideal) el("line", {x1: f.x(xs[0]), y1: f.y(xs[0]), x2: f.x(xs.at(-1)), y2: f.y(Math.min(xs.at(-1), f.top)),
    style: "stroke:var(--muted);stroke-width:1.2;stroke-dasharray:2 4"}, f.svg);
  const g = el("g", {}, f.svg);
  for (const [name, pts] of Object.entries(series)) {
    const st = o.style ? o.style(name) : STY[name];
    el("path", {d: pts.map((p, i) => (i ? "L" : "M") + f.x(p.x) + " " + f.y(p.y)).join(""),
      style: `fill:none;stroke:var(${st.c});stroke-width:2;stroke-dasharray:${st.dash || "none"};stroke-linejoin:round`}, g);
    for (const p of pts) marker(g, st.m, f.x(p.x), f.y(p.y), st.c);
  }
  // crosshair + tooltip on the nearest x
  const hair = el("line", {y1: f.m.t, y2: f.m.t + f.ih, style: "stroke:var(--muted);stroke-width:1;display:none"}, f.svg);
  const hit = el("rect", {x: f.m.l, y: f.m.t, width: f.iw, height: f.ih, style: "fill:transparent"}, f.svg);
  hit.addEventListener("mousemove", ev => {
    const pt = f.svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const lx = pt.matrixTransform(f.svg.getScreenCTM().inverse()).x;
    const xv = xs.reduce((a, b) => Math.abs(f.x(b) - lx) < Math.abs(f.x(a) - lx) ? b : a);
    hair.setAttribute("x1", f.x(xv)); hair.setAttribute("x2", f.x(xv)); hair.style.display = "";
    const rows = Object.entries(series).map(([n, pts]) => [n, pts.find(p => p.x === xv)]).filter(r => r[1])
      .sort((a, b) => b[1].y - a[1].y)
      .map(([n, p]) => `<div><span style="color:var(${(o.style ? o.style(n) : STY[n]).c})">&#9632;</span> ${esc(n)}: <b>${o.tipVal(p)}</b></div>`).join("");
    showTip(ev, `<div style="margin-bottom:4px;color:var(--ink2)">${esc(o.xName || "p")} = ${xv}</div>${rows}`);
  });
  hit.addEventListener("mouseleave", () => { hair.style.display = "none"; hideTip(); });
}
function legend(node, names, styleOf = n => STY[n], extra = []) {
  node.innerHTML = names.map(n => { const s = styleOf(n);
    return `<span><i style="border-top-color:var(${s.c});border-top-style:${s.dash ? "dashed" : "solid"}"></i>${esc(n)}</span>`; }).join("")
    + extra.join("");
}
function barChart(node, cats, stacks, o) {
  // stacks: [{name, color, values[]}]
  const tot = cats.map((_, i) => stacks.reduce((s, k) => s + (k.values[i] || 0), 0));
  const f = frame(node, {...o, xcat: cats, ymax: Math.max(...tot) * 1.12});
  const bw = Math.min(46, f.x.bw * 0.6);
  cats.forEach((c, i) => {
    let base = 0;
    stacks.forEach((k, j) => {
      const v = k.values[i] || 0; if (!v) return;
      const y0 = f.y(base), y1 = f.y(base + v), last = j === stacks.length - 1 || stacks.slice(j + 1).every(s => !s.values[i]);
      const h = Math.max(0, y0 - y1 - (base > 0 ? 2 : 0));
      const r = el(last ? "path" : "rect", last
        ? {d: roundTop(f.x(i) - bw / 2, y1, bw, h, Math.min(4, h)), style: `fill:var(${k.color})`}
        : {x: f.x(i) - bw / 2, y: y1, width: bw, height: h, style: `fill:var(${k.color})`}, f.svg);
      r.addEventListener("mousemove", ev => showTip(ev, o.tip(i, k, v)));
      r.addEventListener("mouseleave", hideTip);
      base += v;
    });
    if (o.top) el("text", {x: f.x(i), y: f.y(tot[i]) - 6, "text-anchor": "middle", class: "lbl"}, f.svg).textContent = o.top(i, tot[i]);
  });
}
function roundTop(x, y, w, h, r) {
  return `M${x} ${y + h}V${y + r}Q${x} ${y} ${x + r} ${y}H${x + w - r}Q${x + w} ${y} ${x + w} ${y + r}V${y + h}Z`;
}

/* ---------- page ---------- */
const sizes = [...new Set(D.cpu.map(r => r.size))].sort((a, b) => sizeKey(a) - sizeKey(b));
const big = sizes.at(-1);
let curWl = "hillshade", curSize = big;

function tiles() {
  const par = D.cpu.concat(D.gpu).filter(r => r.verified && r.verified !== "reference");
  const ok = par.filter(r => r.verified === "PASS").length;
  const t = [`<div class="tile"><div class="k">Verified against serial</div><div class="v">${ok} / ${par.length}</div>
    <div class="d">parallel runs whose output grid matches serial cell by cell</div></div>`];
  for (const w of WL) {
    let best = null;
    for (const [n, pts] of Object.entries(scaling(w, big))) for (const p of pts) if (!best || p.y > best.y) best = {...p, n};
    if (best) t.push(`<div class="tile"><div class="k">${w}, best speedup</div><div class="v">${best.y.toFixed(2)}x</div>
      <div class="d">${esc(best.n)}, p=${best.x}, ${big} (${fmt(serialMs(D.cpu, w, big))} ms serial)</div></div>`);
  }
  document.getElementById("tiles").innerHTML = t.join("");
}

function mapsSec() {
  const M = D.maps, box = document.getElementById("maps");
  if (!M) { box.innerHTML = `<div class="empty">Maps need the serial binaries: run <code>make</code>, then <code>python scripts/dashboard.py</code> again.</div>`; return; }
  document.getElementById("mapnote").textContent =
    `Input: Copernicus 30 m elevation model of Kodagu (Western Ghats), ${M.size} cells, ${M.elev_min} to ${M.elev_max} m. ` +
    `Outputs below come from the serial programs; every parallel version produces the same grids.`;
  const pin = (pos, sym, col) => `<span class="pin" style="top:${pos[0] * 100}%;left:${pos[1] * 100}%;color:${col}">${sym}</span>`;
  box.innerHTML = [
    ["relief", "", "<b>Input elevation</b>, tinted low (blue/green) to high (brown/white)"],
    ["hillshade", "", "<b>Hillshade</b>: 3x3 stencil per cell, sun from the north-west"],
    ["viewshed", pin(M.peak, "&#9650;", "#25d9e6"), `<b>Viewshed</b> from the highest point (&#9650;): red cells are visible, ${M.visible_pct}% of the grid`],
    ["flood", pin(M.low, "&#9733;", "#ffd23f"), `<b>Flood</b> 30 m above the lowest point (&#9733;): ${M.wet_cells.toLocaleString()} cells reached`],
  ].map(([k, extra, cap]) => `<figure><div class="mapbox"><img src="${M[k]}" alt="${k} map">${extra}</div><figcaption>${cap}</figcaption></figure>`).join("");
}

function scalingSec() {
  const wl = document.getElementById("wl");
  wl.innerHTML = WL.map(w => `<button data-w="${w}" class="${w === curWl ? "on" : ""}">${w}</button>`).join("");
  wl.onclick = e => { if (e.target.dataset.w) { curWl = e.target.dataset.w; scalingSec(); } };
  const sel = document.getElementById("size");
  sel.innerHTML = sizes.map(s => `<option ${s === curSize ? "selected" : ""}>${s}</option>`).join("");
  sel.onchange = () => { curSize = sel.value; scalingSec(); };
  const S = scaling(curWl, curSize), ms = serialMs(D.cpu, curWl, curSize);
  lineChart(document.getElementById("scaling"), S, {title: `Speedup, ${curWl} ${curSize}`, xLabel: "threads / processes (p)",
    yLabel: "speedup", ideal: true, tipVal: p => `${p.y.toFixed(2)}x (${fmt(p.t)} ms)`});
  legend(document.getElementById("scalingLeg"), Object.keys(S), n => STY[n],
    [`<span><i style="border-top:2px dotted var(--muted)"></i>ideal</span>`]);
  const E = {}; for (const k in S) E[k] = S[k].map(p => ({...p, y: p.eff * 100}));
  lineChart(document.getElementById("eff"), E, {title: "Efficiency = speedup / p", xLabel: "threads / processes (p)",
    yLabel: "efficiency (%)", tipVal: p => {
      const kf = p.x > 1 ? ((1 / (p.eff * p.x) - 1 / p.x) / (1 - 1 / p.x)).toFixed(3) : "-";
      return `${p.y.toFixed(0)}%, Karp-Flatt e = ${kf}`; }});
  legend(document.getElementById("effLeg"), Object.keys(S));
  document.getElementById("wlnote").textContent = `${NOTES[curWl]} Serial time on ${curSize}: ${fmt(ms)} ms.`;
  balanceSec(); commSec();
}

let curP = null;
function balanceSec() {
  const vs = D.cpu.filter(r => r.workload === "viewshed" && r.size === curSize && (r.impl === "openmp" || r.impl === "mpi"));
  const ps = [...new Set(vs.map(r => num(r.workers)))].sort((a, b) => a - b).filter(p => p > 1);
  if (!ps.length) return;
  if (!ps.includes(curP)) curP = ps.includes(8) ? 8 : ps.at(-1);
  const sel = document.getElementById("pSel");
  sel.innerHTML = ps.map(p => `<button data-p="${p}" class="${p === curP ? "on" : ""}">${p}</button>`).join("");
  sel.onclick = e => { if (e.target.dataset.p) { curP = +e.target.dataset.p; balanceSec(); } };
  const at = vs.filter(r => num(r.workers) === curP), names = at.map(seriesName);
  const node = document.getElementById("balance");
  const ser = serialMs(D.cpu, "viewshed", curSize);
  // one coloured bar per version
  barChart(node, names, names.map((n, j) => ({name: n, color: STY[n].c, values: names.map((_, i) => i === j ? num(at[i].time_ms) : 0)})),
    {title: `Time at p=${curP}, ${curSize}`, yLabel: "time (ms)", xLabel: "",
     top: i => `imb ${num(at[i].imbalance).toFixed(2)}`,
     tip: (i, k, v) => `<b>${esc(names[i])}</b><br>${fmt(v)} ms, speedup ${(ser / v).toFixed(2)}x<br>imbalance ${num(at[i].imbalance).toFixed(2)}`});
  const I = {};
  for (const r of vs) (I[seriesName(r)] = I[seriesName(r)] || []).push({x: num(r.workers), y: num(r.imbalance)});
  for (const k in I) I[k].sort((a, b) => a.x - b.x);
  lineChart(document.getElementById("imb"), I, {title: "Imbalance vs workers", xLabel: "threads / processes (p)",
    yLabel: "busiest / average", tipVal: p => p.y.toFixed(2)});
  legend(document.getElementById("imbLeg"), Object.keys(I));
}

function commSec() {
  const hs = D.cpu.filter(r => r.impl === "mpi" && r.workload === "hillshade" && r.size === curSize).sort((a, b) => a.workers - b.workers);
  const fl = D.cpu.filter(r => r.impl === "mpi" && r.workload === "flood" && r.size === curSize).sort((a, b) => a.workers - b.workers);
  if (hs.length) {
    const parts = [["scatter_ms", "scatter", "--c4"], ["compute_ms", "compute + halo", "--c1"], ["gather_ms", "gather", "--c2"]];
    barChart(document.getElementById("mpiHs"), hs.map(r => r.workers),
      parts.map(([k, n, c]) => ({name: n, color: c, values: hs.map(r => num(r[k]))})),
      {title: `MPI hillshade ${curSize}: where the time goes`, xLabel: "processes (p)", yLabel: "time (ms)",
       tip: (i, k, v) => { const t = num(hs[i].time_ms);
         return `<b>p=${hs[i].workers}, ${k.name}</b><br>${fmt(v, 2)} ms (${(v / t * 100).toFixed(0)}% of ${fmt(t, 2)} ms)`; }});
    document.getElementById("mpiHsLeg").innerHTML = parts.map(([, n, c]) => `<span><i class="box" style="background:var(${c})"></i>${n}</span>`).join("");
  }
  if (fl.length) {
    const comm = fl.map(r => num(r.comm_ms)), rest = fl.map((r, i) => num(r.time_ms) - comm[i]);
    barChart(document.getElementById("mpiFl"), fl.map(r => r.workers),
      [{name: "compute + distribution", color: "--c1", values: rest}, {name: "halo exchange + Allreduce", color: "--c2", values: comm}],
      {title: `MPI flood ${curSize}: communication every pass`, xLabel: "processes (p)", yLabel: "time (ms)",
       tip: (i, k, v) => `<b>p=${fl[i].workers}, ${k.name}</b><br>${fmt(v)} ms of ${fmt(num(fl[i].time_ms))} ms, ${fl[i].iters} passes`});
    document.getElementById("mpiFlLeg").innerHTML = [["compute + distribution", "--c1"], ["halo exchange + Allreduce", "--c2"]]
      .map(([n, c]) => `<span><i class="box" style="background:var(${c})"></i>${n}</span>`).join("");
  }
  const B = D.barrier.map(r => ({x: num(r.threads), y: num(r.barrier_us)}));
  const fs = D.cpu.find(r => r.impl === "serial" && r.workload === "flood" && r.size === curSize);
  if (B.length) {
    lineChart(document.getElementById("barrier"), {"one barrier": B}, {title: "Cost of one OpenMP barrier", xLabel: "threads",
      yLabel: "microseconds", style: () => ({c: "--c1", m: "circle"}), xName: "threads", tipVal: p => `${p.y.toFixed(1)} us`});
    if (fs) {
      const pass = num(fs.time_ms) / num(fs.iters) * 1000, b8 = B.find(b => b.x === 8) || B.at(-1);
      document.getElementById("barrierNote").innerHTML =
        `Flood on ${curSize} runs <b>${fs.iters}</b> passes of about <b>${pass.toFixed(0)} us</b> of serial work each. ` +
        `OpenMP flood has 4 barriers per pass: at ${b8.x} threads that is <b>${(4 * b8.y).toFixed(0)} us</b> of synchronisation ` +
        `against ${(pass / b8.x).toFixed(0)} us of work per thread. ` +
        (4 * b8.y > pass / b8.x ? "Synchronisation costs more than the work, so adding threads makes it slower."
                                 : "The work still outweighs the synchronisation, so threads help, with diminishing returns.");
    }
  }
}

function sizeSec() {
  const box = document.getElementById("sizeCharts"); box.innerHTML = "";
  const all = new Set();
  for (const w of WL) {
    const div = document.createElement("div"); div.className = "chart"; box.appendChild(div);
    const S = {};
    sizes.forEach(sz => { for (const [n, pts] of Object.entries(scaling(w, sz))) {
      const b = pts.reduce((a, p) => p.y > a.y ? p : a); (S[n] = S[n] || []).push({x: sizeKey(sz), y: b.y, p: b.x}); all.add(n); } });
    lineChart(div, S, {title: w, xLabel: "grid side (cells)", yLabel: "best speedup", W: 360, H: 260, xName: "grid side",
      tipVal: p => `${p.y.toFixed(2)}x at p=${p.p}`});
  }
  legend(document.getElementById("sizeLeg"), [...all]);
}

function gpuSec() {
  const box = document.getElementById("gpu");
  if (!D.gpu.length) {
    box.innerHTML = `<div class="empty">No GPU results yet. Open <code>colab/gpu_runs.ipynb</code> in Google Colab with a GPU runtime,
      run it, copy <code>results/csv/gpu.csv</code> into this project, then run <code>python scripts/dashboard.py</code> again.
      This section will then show the CUDA block-size sweep, global vs shared memory, kernel time vs PCIe copies,
      warp divergence (peak vs valley) and OpenACC resident vs copied data.</div>`;
    return;
  }
  const g = D.gpu, gs = [...new Set(g.map(r => r.size))].sort((a, b) => sizeKey(a) - sizeKey(b)).at(-1);
  box.innerHTML = `<p class="note">Speedups are against the serial run on the same machine (${gs}).</p>
    <div class="row2"><div><div class="chart" id="gBlocks"></div><div class="legend" id="gBlocksLeg"></div></div>
    <div><div class="chart" id="gXfer"></div><div class="legend" id="gXferLeg"></div></div></div>
    <div class="tablewrap" style="margin-top:16px"><table id="gTable"></table></div>`;
  const hs = g.filter(r => r.impl === "cuda" && r.workload === "hillshade" && r.size === gs);
  const S = {};
  for (const r of hs) (S["CUDA " + r.variant] = S["CUDA " + r.variant] || []).push({x: num(r.block), y: num(r.time_ms)});
  for (const k in S) S[k].sort((a, b) => a.x - b.x);
  const gst = n => n.endsWith("shared") ? {c: "--c2", m: "square"} : {c: "--c1", m: "circle"};
  if (hs.length) {
    lineChart(document.getElementById("gBlocks"), S, {title: `CUDA hillshade kernel, ${gs}`, xLabel: "block side (threads)",
      yLabel: "kernel time (ms)", style: gst, xName: "block", tipVal: p => `${p.y.toFixed(4)} ms`});
    legend(document.getElementById("gBlocksLeg"), Object.keys(S), gst);
  }
  const picks = g.filter(r => r.size === gs && r.impl === "cuda" && r.total_ms &&
    ((r.workload === "hillshade" && r.variant === "shared" && r.block === "16") || (r.workload === "viewshed" && r.observer === "peak") || r.workload === "flood"));
  if (picks.length) {
    const k = picks.map(r => num(r.time_ms)), x = picks.map(r => num(r.total_ms) - num(r.time_ms));
    barChart(document.getElementById("gXfer"), picks.map(r => r.workload),
      [{name: "kernel", color: "--c1", values: k}, {name: "PCIe copies", color: "--c4", values: x}],
      {title: `CUDA ${gs}: kernel vs end-to-end`, xLabel: "", yLabel: "time (ms)",
       tip: (i, s, v) => { const ser = serialMs(g, picks[i].workload, gs);
         return `<b>${picks[i].workload}, ${s.name}</b><br>${v.toFixed(3)} ms<br>kernel speedup ${(ser / k[i]).toFixed(0)}x, end-to-end ${(ser / (k[i] + x[i])).toFixed(0)}x`; }});
    document.getElementById("gXferLeg").innerHTML = [["kernel", "--c1"], ["PCIe copies (H2D + D2H)", "--c4"]]
      .map(([n, c]) => `<span><i class="box" style="background:var(${c})"></i>${n}</span>`).join("");
  }
  const rows = g.filter(r => r.impl !== "serial");
  document.getElementById("gTable").innerHTML = `<tr><th>workload</th><th>size</th><th>version</th><th class="n">kernel ms</th>
    <th class="n">end-to-end ms</th><th class="n">kernel speedup</th><th class="n">end-to-end speedup</th><th>verified</th></tr>` +
    rows.map(r => { const ser = serialMs(g, r.workload, r.size, r.observer || "peak"), k = num(r.time_ms), t = num(r.total_ms || r.time_ms);
      const v = [r.variant, r.block && r.block + "x" + r.block, r.observer, r.schedule].filter(Boolean).join(" ");
      return `<tr><td>${r.workload}</td><td>${r.size}</td><td>${r.impl === "cuda" ? "CUDA" : "OpenACC"} ${esc(v)}</td>
        <td class="n">${k.toFixed(3)}</td><td class="n">${t.toFixed(3)}</td><td class="n">${(ser / k).toFixed(1)}x</td>
        <td class="n">${(ser / t).toFixed(1)}x</td><td class="${r.verified === "PASS" ? "pass" : "fail"}">${r.verified}</td></tr>`; }).join("");
}

function tableSec() {
  const rows = D.cpu.map(r => ({...r, src: "cpu"})).concat(D.gpu.map(r => ({...r, src: "gpu"})));
  const fill = (id, vals) => document.getElementById(id).insertAdjacentHTML("beforeend", vals.map(v => `<option>${v}</option>`).join(""));
  fill("fWl", WL); fill("fImpl", [...new Set(rows.map(r => r.impl))]);
  fill("fSize", [...new Set(rows.map(r => r.size))].sort((a, b) => sizeKey(a) - sizeKey(b)));
  const draw = () => {
    const [w, im, sz] = ["fWl", "fImpl", "fSize"].map(id => document.getElementById(id).value);
    const shown = rows.filter(r => (!w || r.workload === w) && (!im || r.impl === im) && (!sz || r.size === sz));
    document.getElementById("count").textContent = `${shown.length} runs`;
    document.getElementById("runs").innerHTML = `<tr><th>workload</th><th>version</th><th>size</th><th class="n">p</th>
      <th class="n">time (ms)</th><th class="n">speedup</th><th class="n">efficiency</th><th>detail</th><th>verified</th></tr>` +
      shown.map(r => {
        const ser = serialMs(r.src === "cpu" ? D.cpu : D.gpu, r.workload, r.size, r.observer || "peak"), t = num(r.time_ms);
        const p = num(r.workers), s = ser / t;
        const detail = [r.schedule && "schedule " + r.schedule, r.variant, r.block && "block " + r.block, r.observer && "observer " + r.observer,
          r.imbalance && "imbalance " + r.imbalance, r.iters && r.iters + " passes", r.comm_ms && "comm " + fmt(num(r.comm_ms)) + " ms"].filter(Boolean).join(", ");
        return `<tr><td>${r.workload}</td><td>${r.impl}</td><td>${r.size}</td><td class="n">${r.workers}</td><td class="n">${fmt(t, 2)}</td>
          <td class="n">${r.impl === "serial" ? "1.00" : s.toFixed(2) + "x"}</td><td class="n">${p > 0 ? (s / p * 100).toFixed(0) + "%" : "-"}</td>
          <td>${esc(detail)}</td><td class="${r.verified === "PASS" ? "pass" : r.verified === "reference" ? "" : "fail"}">${r.verified}</td></tr>`;
      }).join("");
  };
  for (const id of ["fWl", "fImpl", "fSize"]) document.getElementById(id).onchange = draw;
  draw();
}

function renderAll() { tiles(); mapsSec(); scalingSec(); sizeSec(); gpuSec(); }
(function theme() {
  const b = document.getElementById("theme"), modes = ["auto", "light", "dark"];
  let i = 0;
  try { i = Math.max(0, modes.indexOf(localStorage.getItem("theme") || "auto")); } catch (e) {}
  const apply = () => {
    if (modes[i] === "auto") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", modes[i]);
    b.textContent = "Theme: " + modes[i];
  };
  b.onclick = () => { i = (i + 1) % 3; apply(); try { localStorage.setItem("theme", modes[i]); } catch (e) {} };
  apply();
})();
renderAll(); tableSec();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
