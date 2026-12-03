"""Library-scale speed: ligmint (CPU only, CPU + GPU) vs Gypsum-DL, each with its defaults.

Runs each tool on the same .smi file, one at a time (nothing else should run
on the machine), and records wall time, peak RSS of the largest child process,
inputs with at least one model, models written, software versions and
hardware in OUTDIR/speed.json. Each tool runs --runs times (default 3),
reported as the median wall time and its range, per input and per output model
(the per-model figure is the fairer one, since the tools write different
numbers of models). Runs already in speed.json are skipped, so an interrupted
series resumes and the long Gypsum-DL runs are not repeated by accident;
--force starts over.

usage: python bench/speed.py OUTDIR INPUT.smi [--tools ligmint-cpu,ligmint-gpu,gypsum] [--runs 3] [--force]
       matched work: --tools ligmint-cpu-mv9,gypsum-mv3 (variant caps chosen to match the other's model count)
"""

import argparse
import json
import os
import shutil
import subprocess
import time
import numpy as np
import psutil
from rdkit import Chem, RDLogger

import provenance

RDLogger.DisableLog("rdApp.*")
LIGMINT = os.environ.get("LIGMINT", "ligmint")
GYPSUM = os.environ.get("GYPSUM", "gypsum-dl")


def split(tool):
    """'ligmint-cpu-mv9' -> ('ligmint-cpu', ['--max-variants', '9']). The -mv<N> runs cap
    variants so one tool writes about as many models as the other does by default
    (matched work); the plain names are each tool's defaults."""
    base, _, n = tool.partition("-mv")
    if not n:
        return tool, []
    return base, ["--max-variants", n] if base.startswith("ligmint") else ["--max_variants_per_compound", n]


def environment(tool):
    exe = GYPSUM if split(tool)[0] == "gypsum" else LIGMINT
    return {"executable": shutil.which(exe) or exe, **provenance.environment(provenance.interpreter(exe))}


def _tree_pss(proc):
    """Summed PSS (bytes) of a process and its descendants: shared pages (libraries,
    copy-on-write after fork) are split between processes, not counted once per worker."""
    total = 0
    for p in [proc] + proc.children(recursive=True):
        try:
            total += p.memory_full_info().pss
        except psutil.Error:
            pass
    return total


def count(sdf, need_prop=None):
    names, models = set(), 0
    for m in Chem.SDMolSupplier(sdf, removeHs=False, sanitize=False):
        if m is None or (need_prop and not m.HasProp(need_prop)):
            continue
        models += 1
        names.add(m.GetProp("_Name"))
    return len(names), models


def run_tool(tool, smi, out):
    os.makedirs(out, exist_ok=True)
    base, extra = split(tool)
    if base.startswith("ligmint"):
        sdf = os.path.join(out, f"{tool}.sdf")
        cmd = [LIGMINT, smi, "-o", sdf, "--gpu", "off" if base == "ligmint-cpu" else "on", *extra]
    else:
        gdir = os.path.join(out, f"{tool}_out")
        os.makedirs(gdir, exist_ok=True)
        sdf = os.path.join(gdir, "gypsum_dl_success.sdf")
        cmd = [GYPSUM, "--source", smi, "--output_folder", gdir, "--num_processors", str(os.cpu_count()),
               "--job_manager", "multiprocessing", "--random_seed", "42", *extra]  # 42 = ligmint's default --seed
    rss = os.path.join(out, f"{tool}.maxrss")
    peak_sum = 0
    t = time.perf_counter()
    with open(os.path.join(out, f"{tool}.log"), "w") as log:
        # GNU time %M: the largest single process (wait4 folds in waited-for descendants)
        p = subprocess.Popen(["/usr/bin/time", "-f", "%M", "-o", rss] + cmd, stdout=log, stderr=subprocess.STDOUT)
        ps = psutil.Process(p.pid)
        while p.poll() is None:  # whole process tree, sampled every 0.5 s
            peak_sum = max(peak_sum, _tree_pss(ps))
            time.sleep(0.5)
    wall = time.perf_counter() - t
    if p.returncode:
        raise SystemExit(f"{tool} exited with {p.returncode}; see {out}/{tool}.log")
    peak = int(open(rss).read().split()[-1]) / 1024 ** 2
    inputs, models = count(sdf, "SMILES" if base == "gypsum" else None)  # Gypsum's first record holds parameters
    return {"command": cmd, "wall_s": round(wall, 1), "peak_rss_gb_largest_process": round(peak, 2),
            "peak_pss_gb_process_tree_sampled": round(peak_sum / 1024 ** 3, 2),
            "inputs_with_models": inputs, "models": models}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("smi")
    ap.add_argument("--tools", default="ligmint-cpu,ligmint-gpu,gypsum")
    ap.add_argument("--runs", type=int, default=3, help="timed runs per tool, reported as median and range")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    path = os.path.join(a.out, "speed.json")
    res = json.load(open(path)) if os.path.exists(path) and not a.force else {}
    n = sum(1 for l in open(a.smi) if l.strip())
    tools = a.tools.split(",")
    # Round-robin (run 1 of every tool, then run 2 ...), so slow drift in machine
    # state (thermals, background load) spreads over all tools rather than one.
    for k in range(a.runs):
        for tool in tools:
            if len(res.setdefault(tool, [])) > k:
                continue
            r = run_tool(tool, os.path.abspath(a.smi), a.out)
            r.update(inputs=n, input_file=os.path.abspath(a.smi), environment=environment(tool),
                     finished=time.strftime("%Y-%m-%d %H:%M:%S"))
            res[tool].append(r)
            json.dump(res, open(path, "w"), indent=1)
            print(f"{tool} run {k + 1}: {r['wall_s'] / 60:.1f} min, {r['inputs_with_models']}/{n} inputs, "
                  f"{r['models']} models", flush=True)
    med = {t: float(np.median([r["wall_s"] for r in rs])) for t, rs in res.items() if rs}
    for tool, rs in res.items():
        walls, r = [x["wall_s"] for x in rs], rs[-1]
        speedup = med["gypsum"] / med[tool] if "gypsum" in med else float("nan")
        print(f"{tool:10s} {med[tool] / 60:7.1f} min (range {min(walls) / 60:.1f}-{max(walls) / 60:.1f}, "
              f"{len(rs)} runs)  {speedup:5.1f}x  {r['inputs_with_models']} inputs  {r['models']} models  "
              f"{med[tool] / n * 1000:.0f} ms/input  {med[tool] / r['models'] * 1000:.0f} ms/model")


if __name__ == "__main__":
    main()
