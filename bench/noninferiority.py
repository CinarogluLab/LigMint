"""Pre-specified non-inferiority test of ligmint against Gypsum-DL in redocking.

PRE-SPECIFICATION. Written 2026-10-23, before the PoseBusters and CASF-2016
runs; it is not to be edited after them. A change after results exist is a
deviation, reported as one in the commit message and the manuscript.

Hypothesis   ligmint's top-1 redocking success is no worse than Gypsum-DL's by
             more than the margin.
Margin       5 percentage points. It was proposed before any Gypsum-DL 2.0.0
             result existed (benchmark plan, 2026-10-22). It is larger than
             the run-to-run noise of this protocol (ligmint's identical Astex
             models moved 1.2 points between two docking runs).
Data         Astex Diverse Set (85), PoseBusters Benchmark (428) and the
             CASF-2016 core set (285), one entry per PDB code: the 4 CASF
             complexes that duplicate Astex entries are dropped, leaving 794.
Endpoint     per complex, the success of the top-scored pose over all of a
             method's models (within 2 A heavy-atom RMSD of the crystal ligand,
             with its stereochemistry), averaged over Vina-ACO seeds 1-5; stereo
             given in the input. This is bench/dockval.py's top-1 success.
Comparator   Gypsum-DL 2.0.0 with its defaults (--random_seed 42), in the pinned
             environment (bench/environment.yml).
Analysis     paired per-complex difference ligmint minus Gypsum-DL; 95% two-sided
             CI from 10,000 bootstrap resamples of complexes (seed 0). A method
             with no model for a complex scores 0 there.
Decision     non-inferior if the CI's lower bound is above -5.0 points;
             superior only if it is also above 0. Otherwise inconclusive or
             inferior, reported as such.
Sensitivity  the same test on the 709 PoseBusters and CASF-2016 complexes only,
             because Astex results (ligmint minus Gypsum-DL -2.4 points, 95% CI
             -10.4 to +5.6) were known when this was written. Where the two
             disagree, both are reported.
Exploratory  no decisions and no multiplicity claims: the stereo-removed run, the
             molscrub and RDKit comparisons, win/loss/tie counts, success per
             model written.
Power        from the Astex per-complex spread, the 794-complex CI half-width is
             about 2.6 points; if the true difference is the Astex estimate
             (-2.4), the lower bound sits near the margin, so an inconclusive
             result is a real possibility and will be reported as one.

usage: python bench/noninferiority.py WORKDIR
       WORKDIR: a bench/dockval.py --engine aco run; reads summary_aco.json and
       manifest.json. Astex complexes are recognised by their dataset path.
"""

import argparse
import json
import os

import numpy as np

MARGIN = 5.0  # percentage points
RESAMPLES, SEED = 10_000, 0


def paired(a, b, cids):
    d = np.array([a.get(c, 0.0) - b.get(c, 0.0) for c in cids]) * 100
    rng = np.random.default_rng(SEED)
    boots = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(RESAMPLES)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return d, d.mean(), lo, hi


def verdict(lo):
    if lo > 0:
        return "non-inferior and superior"
    if lo > -MARGIN:
        return "non-inferior"
    return "not shown non-inferior (inconclusive or inferior)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    a = ap.parse_args()
    summary = json.load(open(os.path.join(a.work, "summary_aco.json")))
    manifest = json.load(open(os.path.join(a.work, "manifest.json")))
    vs, gy = summary["ligmint"]["per_complex"], summary["gypsum"]["per_complex"]
    everything = sorted(manifest)
    unseen = [c for c in everything if "astex" not in manifest[c]["ligand"].lower()]
    for name, cids in (("primary, all complexes", everything), ("sensitivity, PoseBusters + CASF-2016", unseen)):
        if not cids:
            print(f"{name}: no complexes")
            continue
        d, mean, lo, hi = paired(vs, gy, cids)
        print(f"{name}: n = {len(cids)}; ligmint {np.mean([vs.get(c, 0) for c in cids]):.1%}, "
              f"Gypsum-DL {np.mean([gy.get(c, 0) for c in cids]):.1%}")
        print(f"  ligmint - Gypsum-DL {mean:+.1f} points (95% CI {lo:+.1f} to {hi:+.1f}); "
              f"better on {(d > 0).sum()}, worse on {(d < 0).sum()}, tied on {(d == 0).sum()}")
        print(f"  margin -{MARGIN:.0f} points: {verdict(lo)}")
    for m in ("ligmint", "gypsum"):
        s = summary[m]
        print(f"exploratory: {m} {s['models'] / len(everything):.2f} models per input, top-1 {s['top1']:.1%}")


if __name__ == "__main__":
    main()
