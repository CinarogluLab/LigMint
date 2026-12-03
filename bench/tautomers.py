"""Tautomer enumeration against measured aqueous tautomer preferences (Tautobase).

Tautobase (Wahl & Sander, J. Chem. Inf. Model. 2020, 60, 1085; CC BY 4.0;
github.com/WahlOya/Tautobase) lists tautomer pairs T1 >> T2 with
K = [T2]/[T1] (checked on 4-hydroxypyridine >> 4-pyridone, log K +3.9, and
acetylacetone keto >> enol, -0.83, in water). Used here: water, measured (not
calculated or estimated), both tautomers neutral, and a clear preference:
|log K| >= 1 (the minor form <= ~9%), a bound such as ">2", or only the
"Preferred" column ("preferred-only", magnitude unknown, reported apart).

Each tool's tautomer step runs on each tautomer of a pair as input, with
protonation off, so a shared cation cannot blur which tautomer was meant:
  ligmint          chem.tautomers() on the neutral input (what prepare_2d calls per protomer)
  gypsum         Gypsum-DL 2D, --skip_adding_hydrogen, stereo enumeration off
  molscrub       --skip_acidbase --skip_gen3d
  rdkit-canon    RDKit's canonical tautomer only
  rdkit-all      every tautomer RDKit enumerates (a recall ceiling, not a method)
Tautomers are compared as canonical SMILES without stereo.

Reported per tool, from each input direction:
  major recall    the preferred tautomer is among the outputs
  minor emitted   the disfavoured (<= ~9%) tautomer is among the outputs
  tautomers per input
A tool that keeps the input form will always emit the minor tautomer when
given it; that is a design choice (the user's drawing is kept), reported, not
scored as an error. No pass mark: ligmint does not re-rank tautomers for pH or
solvent (README, Limits), and this measures what that costs.

usage: python bench/tautomers.py TAUTOBASE_SMIRKS.txt [--tools ligmint,gypsum,molscrub,rdkit-canon,rdkit-all]
                                 [--work DIR] [--procs 16]
"""

import argparse
import csv
import json
import os
import subprocess
import tempfile
from multiprocessing import Pool

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

import provenance

RDLogger.DisableLog("rdApp.*")
GYPSUM = os.environ.get("GYPSUM", "gypsum-dl")
MOLSCRUB_PY = os.environ.get("MOLSCRUB_PYTHON", "python")


def key(smi):
    """Tautomer identity: canonical SMILES without stereo, or None."""
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None


def _side(smirks_side):
    m = Chem.MolFromSmiles(smirks_side)
    if m is None:
        return None
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolFromSmiles(Chem.MolToSmiles(m))  # re-parse: drops the H counts the atom maps forced


def _bound(text):
    """log K as a number, or a bound like ">2" / "<-4" as its limit; None otherwise."""
    t = text.strip()
    try:
        return float(t.lstrip("<>"))
    except ValueError:
        return None


def load(path):
    """[(row, major, minor, stratum)] and a count of rows left out, by reason."""
    pairs, skipped = [], {}
    for r in csv.DictReader(open(path), delimiter="\t"):
        why = None
        if r["State/Solvent"] != "Water":
            why = "not water"
        elif r["Meas/Calc/Est"] not in ("", "M"):
            why = "calculated or estimated"
        if why is None:
            t1, t2 = (_side(s) for s in r["Smirks"].split(">>"))
            if t1 is None or t2 is None:
                why = "unparseable"
            elif Chem.GetFormalCharge(t1) or Chem.GetFormalCharge(t2) or any(
                    a.GetFormalCharge() for m in (t1, t2) for a in m.GetAtoms()):
                why = "charged or zwitterionic tautomer"
        if why is None:
            k = _bound(r["log K"]) if r["log K"] else None
            if k is not None and abs(k) >= 1 and not (r["log K"].startswith(">") and k < 0) \
                    and not (r["log K"].startswith("<") and k > 0):
                major, stratum = ("2" if k > 0 else "1"), "|log K| >= 1"
            elif k is None and r["Preferred"] in ("1", "2"):
                major, stratum = r["Preferred"], "preferred-only"
            else:
                why = "no clear preference (|log K| < 1, open bound or none)"
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        s1, s2 = Chem.MolToSmiles(t1), Chem.MolToSmiles(t2)
        if key(s1) == key(s2):
            skipped["same tautomer without stereo"] = skipped.get("same tautomer without stereo", 0) + 1
            continue
        pairs.append((r["Row Nr"], *((s2, s1) if major == "2" else (s1, s2)), stratum))
    return pairs, skipped


# ---------- tools: input SMILES -> set of output tautomer keys ----------

def _ligmint_one(smi):
    from ligmint.chem import Options, tautomers

    return smi, sorted({key(Chem.MolToSmiles(t)) for t in tautomers(Chem.MolFromSmiles(smi), Options())})


def _rdkit_one(args):
    smi, mode = args
    enum = rdMolStandardize.TautomerEnumerator()
    m = Chem.MolFromSmiles(smi)
    outs = [enum.Canonicalize(m)] if mode == "canon" else list(enum.Enumerate(m))
    return smi, sorted({key(Chem.MolToSmiles(t)) for t in outs})


def _run_named(cmd_for, smiles, work, name_of):
    """Run an external tool on m<i>-named inputs; collect outputs by input index."""
    src = os.path.join(work, "in.smi")
    with open(src, "w") as f:
        f.writelines(f"{s} m{i}\n" for i, s in enumerate(smiles))
    sdf = cmd_for(src, work)
    out = {}
    for m in Chem.SDMolSupplier(sdf, removeHs=False):
        if m is None:
            continue
        i, smi = name_of(m)
        if i is not None:
            out.setdefault(smiles[i], set()).add(key(smi))
    return {s: sorted(v) for s, v in out.items()}


def run_gypsum(smiles, work, procs):
    def cmd(src, d):
        subprocess.run([GYPSUM, "--source", src, "--output_folder", d, "--num_processors", str(procs),
                        "--job_manager", "multiprocessing", "--random_seed", "42", "--2d_output_only",
                        "--skip_adding_hydrogen", "--skip_enumerate_chiral_mol", "--skip_enumerate_double_bonds"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=14400)
        return os.path.join(d, "gypsum_dl_success.sdf")

    def name_of(m):  # the first record holds run parameters
        return (int(m.GetProp("_Name")[1:]), m.GetProp("SMILES")) if m.HasProp("SMILES") else (None, None)

    return _run_named(cmd, smiles, work, name_of)


def run_molscrub(smiles, work, procs):
    def cmd(src, d):
        sdf = os.path.join(d, "out.sdf")
        subprocess.run([MOLSCRUB_PY, os.path.join(os.path.dirname(MOLSCRUB_PY), "scrub.py"), src, "-o", sdf,
                        "--cpu", str(procs), "--skip_acidbase", "--skip_gen3d"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=14400)
        return sdf

    def name_of(m):  # "m12" or "m12_i0"
        return int(m.GetProp("_Name")[1:].split("_")[0]), Chem.MolToSmiles(Chem.RemoveHs(m))

    return _run_named(cmd, smiles, work, name_of)


def predict(tool, smiles, work, procs):
    if tool == "ligmint":
        with Pool(procs) as p:
            return dict(p.map(_ligmint_one, smiles, chunksize=8))
    if tool.startswith("rdkit-"):
        with Pool(procs) as p:
            return dict(p.map(_rdkit_one, [(s, tool[6:]) for s in smiles], chunksize=8))
    d = tempfile.mkdtemp(prefix=f"{tool}_", dir=work)
    return run_gypsum(smiles, d, procs) if tool == "gypsum" else run_molscrub(smiles, d, procs)


# ---------- scoring ----------

def score(tool, pairs, outs):
    print(f"== {tool}")
    for stratum in ("|log K| >= 1", "preferred-only"):
        rows = [p for p in pairs if p[3] == stratum]
        if not rows:
            continue
        print(f"  {stratum}: {len(rows)} pairs")
        for direction, inp in (("input = major", 1), ("input = minor", 2)):
            got = [(set(outs.get(p[inp]) or ()), key(p[1]), key(p[2])) for p in rows]
            failed = sum(not g for g, _, _ in got)
            recall = sum(maj in g for g, maj, _ in got) / len(got)
            minor = sum(mnr in g for g, _, mnr in got) / len(got)
            per = sum(len(g) for g, _, _ in got) / len(got)
            print(f"    {direction}: major recall {recall:6.1%}  minor emitted {minor:6.1%}  "
                  f"tautomers per input {per:.2f}  no output {failed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tautobase")
    ap.add_argument("--tools", default="ligmint,gypsum,molscrub,rdkit-canon,rdkit-all")
    ap.add_argument("--work", default=None, help="keeps per-tool outputs (JSON) here; reused if present")
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    provenance.log_header()
    pairs, skipped = load(a.tautobase)
    print(f"{len(pairs)} pairs used; left out: {json.dumps(skipped)}")
    smiles = sorted({s for p in pairs for s in p[1:3]})
    work = a.work or tempfile.mkdtemp(prefix="tautomers_")
    os.makedirs(work, exist_ok=True)
    for tool in a.tools.split(","):
        path = os.path.join(work, f"{tool}.json")
        if os.path.exists(path):
            outs = json.load(open(path))
        else:
            outs = predict(tool, smiles, work, a.procs)
            json.dump(outs, open(path, "w"), indent=0)
        score(tool, pairs, outs)


if __name__ == "__main__":
    main()
