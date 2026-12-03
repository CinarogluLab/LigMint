"""Structural case study (benchmark plan, figure F9): complexes where ligmint's
microstate (charge state or tautomer), not its sampling, decides the redocking.

pick    lists complexes from a bench/dockval.py --engine aco run where ligmint's
        top-scored pose is within 2 A (crystal stereo) in >= 3 of 5 seeds,
        Gypsum-DL's in <= 1, and the models that most often give each tool's
        top-scored pose are different microstates (canonical SMILES without
        stereo differ). molscrub's rate, if it was run, is shown alongside.
render  draws one complex with PyMOL: pocket residues within 5 A, the crystal
        ligand, ligmint's and Gypsum-DL's top-scored poses (seed 1) and their
        polar contacts, as a PNG and a PyMOL session.

Selection is by the outcome, so these are illustrations, not evidence: the
evidence is the paired test in bench/noninferiority.py.

usage: python bench/case_study.py pick WORKDIR
       python bench/case_study.py render WORKDIR CID OUTDIR   (PYMOL: the pymol binary)
"""

import json
import os
import subprocess
import sys
from collections import Counter

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
PYMOL = os.environ.get("PYMOL", "pymol")


def top_poses(docked, method, cid):
    """Per seed, the top-scored pose record over all of a method's models."""
    out = {}
    for r in docked:
        if r["method"] == method and r["cid"] == cid and r["score"] is not None:
            if r["seed"] not in out or r["score"] < out[r["seed"]]["score"]:
                out[r["seed"]] = r
    return out


def flat(smi):
    """Microstate identity: canonical SMILES without stereo."""
    return Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=False)


def charge(work, method, idx, cache={}):
    if method not in cache:
        cache[method] = [m for m in Chem.SDMolSupplier(os.path.join(work, f"{method}.sdf"), removeHs=False)]
    m = cache[method][idx]
    return Chem.GetFormalCharge(m), m.GetProp("SMILES") if m.HasProp("SMILES") else Chem.MolToSmiles(m)


def pick(work):
    docked = json.load(open(os.path.join(work, "results_aco.json")))["docked"]
    cids = sorted({r["cid"] for r in docked})
    methods = {r["method"] for r in docked}
    rows = []
    for c in cids:
        tops = {m: top_poses(docked, m, c) for m in methods}
        rate = {m: sum(r["rmsd"] is not None and r["rmsd"] <= 2.0 for r in t.values()) for m, t in tops.items()}
        if rate.get("ligmint", 0) < 3 or rate.get("gypsum", 5) > 1:
            continue
        # the model that most often gives each method's top-scored pose
        idx = {m: Counter(r["idx"] for r in tops[m].values()).most_common(1)[0][0] for m in ("ligmint", "gypsum")}
        (qv, sv), (qg, sg) = charge(work, "ligmint", idx["ligmint"]), charge(work, "gypsum", idx["gypsum"])
        if flat(sv) != flat(sg):
            rows.append((rate["ligmint"] - rate["gypsum"], c, rate, qv, sv, qg, sg))
    print(f"{len(rows)} candidates of {len(cids)} complexes (seeds within 2 A, of 5)")
    for _, c, rate, qv, sv, qg, sg in sorted(rows, reverse=True):
        print(f"{c}: " + " ".join(f"{m} {n}/5" for m, n in sorted(rate.items())))
        print(f"   ligmint  charge {qv:+d}  {sv}\n   gypsum charge {qg:+d}  {sg}")


def render(work, cid, outdir):
    docked = json.load(open(os.path.join(work, "results_aco.json")))["docked"]
    manifest = json.load(open(os.path.join(work, "manifest.json")))[cid]
    os.makedirs(outdir, exist_ok=True)
    poses = {}
    for m in ("ligmint", "gypsum"):
        r = top_poses(docked, m, cid)["1"]
        poses[m] = os.path.join(work, "dock", "aco", cid, "seed1", f"{m}_{r['idx']}_top.sdf")
    png, pse = (os.path.abspath(os.path.join(outdir, f"{cid}.{x}")) for x in ("png", "pse"))
    script = os.path.join(outdir, f"{cid}.pml")
    with open(script, "w") as f:
        f.write(f"""load {os.path.abspath(manifest['protein'])}, protein
load {os.path.abspath(manifest['ligand'])}, crystal
load {os.path.abspath(poses['ligmint'])}, ligmint
load {os.path.abspath(poses['gypsum'])}, gypsum
remove hydro and not (elem H and neighbor (elem N+O))
select pocket, byres (protein within 5 of crystal)
hide everything
show sticks, (pocket and sidechain) or crystal or ligmint or gypsum
set stick_radius, 0.1, pocket
set stick_radius, 0.22, crystal or ligmint or gypsum
set stick_transparency, 0.5, crystal
color grey80, pocket and elem C
color grey40, crystal and elem C
color marine, ligmint and elem C
color salmon, gypsum and elem C
distance ligmint_hb, ligmint, pocket, mode=2
distance gypsum_hb, gypsum, pocket, mode=2
color marine, ligmint_hb
color salmon, gypsum_hb
hide labels
orient crystal
zoom crystal, 4
set ray_opaque_background, 0
bg_color white
png {png}, width=1600, height=1200, dpi=300, ray=1
save {pse}
""")
    subprocess.run([PYMOL, "-cq", script], check=True)
    print(f"wrote {png} and {pse}")


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        pick(sys.argv[2])
    else:
        render(sys.argv[2], sys.argv[3], sys.argv[4])
