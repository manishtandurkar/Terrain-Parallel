#!/usr/bin/env python3
"""Run the experiments and record them.

    python scripts/bench.py cpu     serial, OpenMP, MPI     -> results/csv/cpu.csv
    python scripts/bench.py gpu     serial, CUDA, OpenACC   -> results/csv/gpu.csv
    python scripts/bench.py barrier cost of one OpenMP barrier -> results/csv/barrier.csv
                                    (also done as part of `cpu`)

Every run is repeated (--reps, fastest kept: least disturbed by the OS) and its output grid is checked
cell by cell against the serial result with bin/compare. Standard library only.
"""
import argparse, csv, os, platform, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = ".exe" if os.name == "nt" else ""
OUT = os.path.join(ROOT, "out")
DEPTH = "30"                      # flood: water rises 30 m above the lowest cell
TOL = {"hillshade": "0.05", "viewshed": "0", "flood": "0"}   # max |diff| allowed


def binary(name):
    return os.path.join(ROOT, "bin", name + EXE)


def data(size):
    return os.path.join(ROOT, "data", f"kodagu_{size}")


def parse(stdout):
    for line in stdout.splitlines():
        if line.startswith("RESULT "):
            return dict(kv.split("=", 1) for kv in line.split()[1:])
    raise RuntimeError("no RESULT line in output:\n" + stdout)


def run(cmd, env=None):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(" ".join(cmd) + "\n" + p.stdout + p.stderr)
    return p.stdout


def mpi_launcher():
    exe = shutil.which("mpiexec") or shutil.which("mpirun")
    if not exe:
        return None
    version = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout
    if "Open MPI" in version or "OpenRTE" in version:
        return [exe, "--oversubscribe"]    # allow more ranks than physical cores
    return [exe]                           # MPICH, MS-MPI


class Bench:
    def __init__(self, reps, csv_path):
        self.reps, self.csv_path, self.rows = reps, csv_path, []
        os.makedirs(OUT, exist_ok=True)

    def ref(self, workload, size, tag=""):
        return os.path.join(OUT, f"ref_{workload}{tag}_{size}")

    def measure(self, workload, size, cmd, out, ref=None, env=None):
        """Run cmd `reps` times, keep the fastest run, verify its output."""
        runs = []
        for _ in range(self.reps):
            runs.append(parse(run(cmd, env)))
        runs.sort(key=lambda r: float(r["time_ms"]))
        row = runs[0]
        row["verified"] = "reference"
        if ref:
            res = run_compare(ref, out, TOL[workload])
            row["verified"] = res["status"]
            row["max_diff"] = res["max_diff"]
        self.rows.append(row)
        print("  " + "  ".join(f"{k}={v}" for k, v in row.items()
                               if k in ("workload", "impl", "size", "workers", "schedule",
                                        "variant", "block", "observer", "time_ms", "verified")))
        return row

    def serial_refs(self, size):
        d = data(size)
        self.measure("hillshade", size, [binary("hillshade_serial"), d, self.ref("hillshade", size)],
                     self.ref("hillshade", size))
        for obs in ("peak", "valley"):
            out = self.ref("viewshed", size, "_" + obs)
            self.measure("viewshed", size, [binary("viewshed_serial"), d, out, obs], out)
        self.measure("flood", size, [binary("flood_serial"), d, self.ref("flood", size), DEPTH],
                     self.ref("flood", size))

    def save(self):
        keys = []
        for r in self.rows:
            keys += [k for k in r if k not in keys]
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        with open(self.csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)
        print(f"\nwrote {len(self.rows)} rows to {os.path.relpath(self.csv_path, ROOT)}")


def run_compare(ref, cand, tol):
    p = subprocess.run([binary("compare"), ref, cand, tol], capture_output=True, text=True)
    line = p.stdout.strip()
    fields = dict(kv.split("=", 1) for kv in line.split()[1:-1])
    return {"status": line.split()[-1], "max_diff": fields["max_diff"]}


def barrier(args):
    rows = []
    for p in args.workers:
        out = run([binary("omp_barrier")], dict(os.environ, OMP_NUM_THREADS=str(p)))
        rows.append(parse(out))
        print(f"  barrier  threads={p}  {rows[-1]['barrier_us']} us")
    path = os.path.join(ROOT, "results", "csv", "barrier.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["threads", "barrier_us"])
        w.writeheader()
        w.writerows(rows)


def cpu(args):
    barrier(args)
    b = Bench(args.reps, os.path.join(ROOT, "results", "csv", "cpu.csv"))
    mpi = mpi_launcher() if os.path.exists(binary("hillshade_mpi")) else None
    if not mpi:
        print("(MPI binaries or launcher not found - skipping MPI; run `make mpi` first)")
    cand = os.path.join(OUT, "cand")

    for size in args.sizes:
        print(f"\n== {size}x{size} ==")
        b.serial_refs(size)
        d = data(size)
        for p in args.workers:
            env = dict(os.environ, OMP_NUM_THREADS=str(p), OMP_SCHEDULE="static")
            b.measure("hillshade", size, [binary("hillshade_omp"), d, cand], cand,
                      b.ref("hillshade", size), env)
            for sched in ("static", "dynamic,1", "guided"):
                env = dict(os.environ, OMP_NUM_THREADS=str(p), OMP_SCHEDULE=sched)
                b.measure("viewshed", size, [binary("viewshed_omp"), d, cand, "peak"], cand,
                          b.ref("viewshed", size, "_peak"), env)
            env = dict(os.environ, OMP_NUM_THREADS=str(p), OMP_SCHEDULE="static")
            b.measure("flood", size, [binary("flood_omp"), d, cand, DEPTH], cand,
                      b.ref("flood", size), env)

            if mpi:
                np_ = ["-n", str(p)]
                b.measure("hillshade", size, mpi + np_ + [binary("hillshade_mpi"), d, cand], cand,
                          b.ref("hillshade", size))
                for dist in ("block", "cyclic"):
                    b.measure("viewshed", size, mpi + np_ + [binary("viewshed_mpi"), d, cand, "peak", dist],
                              cand, b.ref("viewshed", size, "_peak"))
                b.measure("flood", size, mpi + np_ + [binary("flood_mpi"), d, cand, DEPTH], cand,
                          b.ref("flood", size))
    b.save()


def gpu(args):
    b = Bench(args.reps, os.path.join(ROOT, "results", "csv", "gpu.csv"))
    cand = os.path.join(OUT, "cand")
    have_acc = os.path.exists(binary("hillshade_acc"))

    for size in args.sizes:
        print(f"\n== {size}x{size} ==")
        b.serial_refs(size)
        d = data(size)
        for variant in ("global", "shared"):
            for block in ("8", "16", "32"):
                b.measure("hillshade", size, [binary("hillshade_cuda"), d, cand, variant, block], cand,
                          b.ref("hillshade", size))
        for obs in ("peak", "valley"):
            b.measure("viewshed", size, [binary("viewshed_cuda"), d, cand, obs], cand,
                      b.ref("viewshed", size, "_" + obs))
        b.measure("flood", size, [binary("flood_cuda"), d, cand, DEPTH], cand, b.ref("flood", size))

        if have_acc:
            b.measure("hillshade", size, [binary("hillshade_acc"), d, cand], cand, b.ref("hillshade", size))
            for obs in ("peak", "valley"):
                b.measure("viewshed", size, [binary("viewshed_acc"), d, cand, obs], cand,
                          b.ref("viewshed", size, "_" + obs))
            for mode in ("resident", "copy"):
                b.measure("flood", size, [binary("flood_acc"), d, cand, DEPTH, mode], cand,
                          b.ref("flood", size))
    b.save()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", choices=["cpu", "gpu", "barrier"])
    ap.add_argument("--sizes", nargs="+", default=["512", "1024", "2048"])
    ap.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    if not os.path.exists(binary("compare")):
        sys.exit("build first: make" + (" && make mpi" if args.target == "cpu" else " gpu"))
    print(f"host: {platform.platform()}  cpus: {os.cpu_count()}")
    {"cpu": cpu, "gpu": gpu, "barrier": barrier}[args.target](args)


if __name__ == "__main__":
    main()
