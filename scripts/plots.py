#!/usr/bin/env python3
"""Turn results/csv/*.csv into graphs and a summary table.

    python scripts/plots.py     -> results/graphs/*.png, results/summary.md

Speedup S = T_serial / T_parallel, efficiency E = S / p.
Two estimates of the serial fraction f (Unit I):
  Karp-Flatt   e(p) = (1/S - 1/p) / (1 - 1/p)       measured at each p
  Amdahl fit   1/S = f + (1 - f)/p, least squares over all p
"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPHS = os.path.join(ROOT, "results", "graphs")
WORKLOADS = ["hillshade", "viewshed", "flood"]

# one fixed colour + marker + line style per series, used in every figure
STYLE = {
    "OpenMP static":  ("#2a78d6", "o", "-"),
    "OpenMP dynamic": ("#eb6834", "s", "-"),
    "OpenMP guided":  ("#1baf7a", "^", "-"),
    "MPI block":      ("#6250d6", "D", "--"),
    "MPI cyclic":     ("#e87ba4", "v", "--"),
    "CUDA global":    ("#2a78d6", "o", "-"),
    "CUDA shared":    ("#eb6834", "s", "-"),
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "lines.markersize": 6, "legend.frameon": False, "savefig.dpi": 150,
})


def load(name):
    path = os.path.join(ROOT, "results", "csv", name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def series_name(r):
    if r["impl"] == "openmp":
        return f"OpenMP {r['schedule'].split(',')[0]}"
    return f"MPI {r.get('schedule') or 'block'}"


def serial_time(rows, workload, size, observer="peak"):
    for r in rows:
        if r["impl"] == "serial" and r["workload"] == workload and r["size"] == size and \
                (workload != "viewshed" or r["observer"] == observer):
            return float(r["time_ms"])
    return None


def scaling_table(rows):
    """{(workload, size, series): [(p, time, speedup)]} for OpenMP / MPI rows."""
    out = {}
    for r in rows:
        if r["impl"] not in ("openmp", "mpi"):
            continue
        ts = serial_time(rows, r["workload"], r["size"])
        t = float(r["time_ms"])
        key = (r["workload"], r["size"], series_name(r))
        out.setdefault(key, []).append((int(r["workers"]), t, ts / t, r["verified"]))
    for v in out.values():
        v.sort()
    return out


def amdahl_fit(points):
    """Least-squares serial fraction f from (p, speedup) pairs with p > 1."""
    xs = [(1 - 1 / p, 1 / s - 1 / p) for p, _, s, _ in points if p > 1]
    num = sum(x * y for x, y in xs)
    den = sum(x * x for x, _ in xs)
    return max(0.0, num / den) if den else float("nan")


def fmt_f(points):
    """Amdahl f for the table; f >= 1 means the version never beat serial."""
    if not points:
        return "-"
    f = amdahl_fit(points)
    return "no speedup" if f >= 1 else f"{f:.3f}"


def largest(rows):
    return max((r["size"] for r in rows), key=lambda s: int(s.split("x")[0]))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS, name))
    plt.close(fig)
    print("wrote results/graphs/" + name)


# ------------------------------------------------------------------ CPU
def plot_scaling(table, size):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, w in zip(axes, WORKLOADS):
        maxp = 1
        for (wl, sz, name), pts in sorted(table.items()):
            if wl != w or sz != size:
                continue
            col, mk, ls = STYLE[name]
            ps = [p for p, *_ in pts]
            maxp = max(maxp, max(ps))
            ax.plot(ps, [s for _, _, s, _ in pts], color=col, marker=mk, linestyle=ls,
                    label=f"{name} (f={fmt_f(pts)})")
        ax.plot([1, maxp], [1, maxp], color=MUTED, linestyle=":", linewidth=1, label="ideal")
        ax.set_title(f"{w} - {size}")
        ax.set_xlabel("threads / processes (p)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("speedup over serial")
    save(fig, "1_strong_scaling.png")


def plot_size(table, rows):
    sizes = sorted({r["size"] for r in rows}, key=lambda s: int(s.split("x")[0]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, w in zip(axes, WORKLOADS):
        for name in STYLE:
            ys = []
            for sz in sizes:
                pts = table.get((w, sz, name))
                ys.append(max(sp for _, _, sp, _ in pts) if pts else None)
            if any(y is not None for y in ys):
                col, mk, ls = STYLE[name]
                ax.plot(sizes, ys, color=col, marker=mk, linestyle=ls, label=name)
        ax.set_title(f"{w} - best speedup over p")
        ax.set_xlabel("grid size")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("speedup over serial")
    save(fig, "2_problem_size.png")


def plot_balance(rows, size):
    vs = [r for r in rows if r["workload"] == "viewshed" and r["size"] == size and r["impl"] in ("openmp", "mpi")]
    if not vs:
        return
    maxp = max(int(r["workers"]) for r in vs)
    vs = [r for r in vs if int(r["workers"]) == maxp]
    names = [series_name(r) for r in vs]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, [float(r["time_ms"]) for r in vs],
                  color=[STYLE[n][0] for n in names], width=0.6)
    for b, r in zip(bars, vs):
        ax.annotate(f"imbalance {float(r['imbalance']):.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, color=INK, xytext=(0, 3), textcoords="offset points")
    ax.set_ylabel("time (ms)")
    ax.set_title(f"viewshed (peak observer), {size}, p={maxp}\nimbalance = slowest worker / average worker")
    ax.grid(axis="x", visible=False)
    save(fig, "3_viewshed_load_balance.png")


def plot_mpi_comm(rows, size):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    hs = sorted((r for r in rows if r["impl"] == "mpi" and r["workload"] == "hillshade" and r["size"] == size),
                key=lambda r: int(r["workers"]))
    fl = sorted((r for r in rows if r["impl"] == "mpi" and r["workload"] == "flood" and r["size"] == size),
                key=lambda r: int(r["workers"]))
    if not hs:
        plt.close(fig)
        return
    ps = [r["workers"] for r in hs]
    bottom = [0.0] * len(hs)
    for key, label, col in (("scatter_ms", "scatter", "#eda100"), ("compute_ms", "compute + halo", "#2a78d6"),
                            ("gather_ms", "gather", "#eb6834")):
        vals = [float(r[key]) for r in hs]
        axes[0].bar(ps, vals, bottom=bottom, label=label, color=col, width=0.6, edgecolor="white", linewidth=2)
        bottom = [b + v for b, v in zip(bottom, vals)]
    axes[0].set_title(f"MPI hillshade {size}: where the time goes")
    ps = [r["workers"] for r in fl]
    comm = [float(r["comm_ms"]) for r in fl]
    rest = [float(r["time_ms"]) - c for r, c in zip(fl, comm)]
    axes[1].bar(ps, rest, label="compute + distribution", color="#2a78d6", width=0.6, edgecolor="white", linewidth=2)
    axes[1].bar(ps, comm, bottom=rest, label="halo + Allreduce", color="#eb6834", width=0.6, edgecolor="white", linewidth=2)
    axes[1].set_title(f"MPI flood {size}: communication every pass")
    for ax in axes:
        ax.set_xlabel("processes (p)")
        ax.set_ylabel("time (ms)")
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=8)
    save(fig, "4_mpi_communication.png")


# ------------------------------------------------------------------ GPU
def plot_cuda_blocks(rows, size):
    hs = [r for r in rows if r["impl"] == "cuda" and r["workload"] == "hillshade" and r["size"] == size]
    if not hs:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for variant in ("global", "shared"):
        pts = sorted((int(r["block"]), float(r["time_ms"])) for r in hs if r["variant"] == variant)
        col, mk, ls = STYLE["CUDA " + variant]
        ax.plot([f"{b}x{b}" for b, _ in pts], [t for _, t in pts], color=col, marker=mk, linestyle=ls,
                label=f"{variant} memory")
    ax.set_xlabel("thread block")
    ax.set_ylabel("kernel time (ms)")
    ax.set_title(f"CUDA hillshade {size}: block size and tiling")
    ax.legend()
    save(fig, "5_cuda_block_size.png")


def plot_transfers(rows, size):
    picks = []
    for w, extra in (("hillshade", {"variant": "shared", "block": "16"}), ("viewshed", {"observer": "peak"}),
                     ("flood", {})):
        for r in rows:
            if r["impl"] == "cuda" and r["workload"] == w and r["size"] == size and \
                    all(r.get(k) == v for k, v in extra.items()):
                picks.append(r)
                break
    if not picks:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    names = [r["workload"] for r in picks]
    kern = [float(r["time_ms"]) for r in picks]
    xfer = [float(r["h2d_ms"]) + float(r["d2h_ms"]) for r in picks]
    total = [k + x for k, x in zip(kern, xfer)]
    ax.barh(names, [k / t * 100 for k, t in zip(kern, total)], color="#2a78d6", label="kernel", height=0.5,
            edgecolor="white", linewidth=2)
    ax.barh(names, [x / t * 100 for x, t in zip(xfer, total)], left=[k / t * 100 for k, t in zip(kern, total)],
            color="#eda100", label="PCIe copies (H2D + D2H)", height=0.5, edgecolor="white", linewidth=2)
    ax.set_xlabel("% of end-to-end GPU time")
    ax.set_title(f"CUDA {size}: compute vs data movement")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "6_gpu_transfers.png")


# ------------------------------------------------------------------ summary
def summary(cpu, gpu):
    lines = ["# Results summary", "", "Generated by `scripts/plots.py` from `results/csv/`. Do not edit by hand.", ""]
    if cpu:
        table = scaling_table(cpu)
        size = largest(cpu)
        lines += [f"## CPU strong scaling ({size})", "",
                  "| workload | version | p | time (ms) | speedup | efficiency | Karp-Flatt e | verified |",
                  "|---|---|---|---|---|---|---|---|"]
        for w in WORKLOADS:
            lines.append(f"| {w} | serial | 1 | {serial_time(cpu, w, size):.1f} | 1.00 | 100% | - | reference |")
            for (wl, sz, name), pts in sorted(table.items()):
                if wl != w or sz != size:
                    continue
                for p, t, s, ok in pts:
                    kf = f"{(1 / s - 1 / p) / (1 - 1 / p):.3f}" if p > 1 else "-"
                    lines.append(f"| {w} | {name} | {p} | {t:.1f} | {s:.2f} | {100 * s / p:.0f}% | {kf} | {ok} |")
        lines += ["", "## Amdahl serial fraction f (least-squares fit over p)", "",
                  "| workload | version | " + " | ".join(sorted({k[1] for k in table}, key=lambda s: int(s.split('x')[0]))) + " |",
                  "|---|---|" + "---|" * len({k[1] for k in table})]
        sizes = sorted({k[1] for k in table}, key=lambda s: int(s.split("x")[0]))
        for w in WORKLOADS:
            for name in STYLE:
                if (w, sizes[0], name) in table:
                    lines.append(f"| {w} | {name} | " + " | ".join(fmt_f(table.get((w, s, name))) for s in sizes) + " |")
        lines += ["", "## Flood iterations and viewshed visibility (serial)", "",
                  "| size | flood passes | flooded cells | viewshed peak visible | valley visible | viewshed peak (ms) | valley (ms) |",
                  "|---|---|---|---|---|---|---|"]
        for sz in sizes:
            f = next(r for r in cpu if r["impl"] == "serial" and r["workload"] == "flood" and r["size"] == sz)
            pk = next(r for r in cpu if r["impl"] == "serial" and r["workload"] == "viewshed" and r["size"] == sz and r["observer"] == "peak")
            vl = next(r for r in cpu if r["impl"] == "serial" and r["workload"] == "viewshed" and r["size"] == sz and r["observer"] == "valley")
            lines.append(f"| {sz} | {f['iters']} | {f['wet_cells']} | {pk['visible_pct']}% | {vl['visible_pct']}% | "
                         f"{float(pk['time_ms']):.1f} | {float(vl['time_ms']):.1f} |")
        lines.append("")
    if gpu:
        lines += ["## GPU (speedup against the serial CPU run on the same machine)", "",
                  "| workload | size | version | kernel (ms) | end-to-end (ms) | kernel speedup | end-to-end speedup | verified |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in gpu:
            if r["impl"] == "serial":
                continue
            ts = serial_time(gpu, r["workload"], r["size"], r.get("observer") or "peak")
            k = float(r["time_ms"])
            tot = float(r.get("total_ms") or k)
            ver = r["impl"].upper() if r["impl"] == "cuda" else "OpenACC"
            detail = " ".join(x for x in (r.get("variant"), r.get("block") and r["block"] + "x" + r["block"],
                                          r.get("observer"), r.get("schedule")) if x)
            lines.append(f"| {r['workload']} | {r['size']} | {ver} {detail} | {k:.3f} | {tot:.3f} | "
                         f"{ts / k:.1f} | {ts / tot:.1f} | {r['verified']} (max diff {r.get('max_diff', '-')}) |")
        lines.append("")
    with open(os.path.join(ROOT, "results", "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("wrote results/summary.md")


def main():
    os.makedirs(GRAPHS, exist_ok=True)
    cpu, gpu = load("cpu.csv"), load("gpu.csv")
    if not cpu and not gpu:
        raise SystemExit("no results yet: run scripts/bench.py cpu (and/or gpu) first")
    if cpu:
        table, size = scaling_table(cpu), largest(cpu)
        plot_scaling(table, size)
        plot_size(table, cpu)
        plot_balance(cpu, size)
        plot_mpi_comm(cpu, size)
    if gpu:
        size = largest(gpu)
        plot_cuda_blocks(gpu, size)
        plot_transfers(gpu, size)
    summary(cpu, gpu)


if __name__ == "__main__":
    main()
