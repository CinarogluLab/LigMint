"""Faithfulness of ligmint's NumPy MolGpKa port to the original PyTorch MolGpKa.

tests/test_pka.py pins 6 molecules; this checks the port on thousands. Both
sides see the same neutral parent (largest fragment, uncharged, re-parsed from
SMILES, then AddHs), so heavy-atom indices match. The original predicts acid
pKa per acidic H; like ligmint.pka it is reduced to the heavy atom (lowest value
over equivalent H).

reference  runs the original (MolGpKa checkout at MOLGPKA_DIR, in an env with
           torch and torch_geometric, e.g. bench/pka_backends.py's) -> JSONL
compare    runs ligmint.pka on the same molecules and scores the difference

Pass: the same ionizable sites on every molecule, and max |pKa difference|
<= 1e-3 (the tolerance of tests/test_pka.py).

usage: MOLGPKA_DIR=... python bench/molgpka_parity.py reference SMILES_FILE REF.jsonl
       python bench/molgpka_parity.py compare SMILES_FILE REF.jsonl
SMILES_FILE: one SMILES per line, optional name after whitespace.
"""

import json
import os
import sys

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
TOL = 1e-3


def parents(path):
    """input SMILES -> neutral parent SMILES, in file order, skipping unparseable lines."""
    un = rdMolStandardize.Uncharger()
    out = {}
    for line in open(path):
        if not line.split():
            continue
        smi = line.split()[0]
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            out[smi] = Chem.MolToSmiles(un.uncharge(rdMolStandardize.FragmentParent(m)))
    return out


def reference(smiles_file, out):
    smiles_file, out = os.path.abspath(smiles_file), os.path.abspath(out)
    src = os.path.join(os.environ["MOLGPKA_DIR"], "src")
    os.chdir(src)  # the original opens utils/smarts_pattern.tsv relative to the working directory
    sys.path.insert(0, src)
    from predict_pka import load_model, model_pred  # noqa: E402  (the original's own code)
    from utils.ionization_group import get_ionization_aid  # noqa: E402

    models = {k: load_model(os.path.join(os.environ["MOLGPKA_DIR"], "models", f"weight_{k}.pth"))
              for k in ("acid", "base")}  # loaded once; the original's predict() reloads per molecule
    with open(out, "w") as f:
        for smi, parent in parents(smiles_file).items():
            mol_h = Chem.AddHs(Chem.MolFromSmiles(parent))
            try:
                acids, bases = {}, {}
                for h in get_ionization_aid(mol_h, acid_or_base="acid"):
                    heavy = mol_h.GetAtomWithIdx(h).GetNeighbors()[0].GetIdx()
                    p = float(model_pred(mol_h, h, models["acid"]))
                    acids[heavy] = min(p, acids.get(heavy, p))
                for b in get_ionization_aid(mol_h, acid_or_base="base"):
                    bases[b] = float(model_pred(mol_h, b, models["base"]))
                rec = {"smiles": smi, "parent": parent, "acids": acids, "bases": bases}
            except Exception as e:  # recorded, never dropped
                rec = {"smiles": smi, "parent": parent, "error": f"{type(e).__name__}: {e}"}
            f.write(json.dumps(rec) + "\n")


def compare(smiles_file, ref_path):
    from ligmint import pka

    ref = {r["smiles"]: r for r in map(json.loads, open(ref_path))}
    n_mol = n_sites = 0
    site_mismatch, missing, errors, diffs = [], [], [], []
    for smi, parent in parents(smiles_file).items():
        r = ref.get(smi)
        if r is None:
            missing.append(smi)
            continue
        if "error" in r:
            errors.append((smi, r["error"]))
            continue
        _, acids, bases = pka.predict(Chem.MolFromSmiles(parent))
        n_mol += 1
        for kind, got, want in (("acid", acids, r["acids"]), ("base", bases, r["bases"])):
            want = {int(k): v for k, v in want.items()}
            if set(got) != set(want):
                site_mismatch.append((smi, kind, sorted(got), sorted(want)))
            for k in set(got) & set(want):
                n_sites += 1
                diffs.append((abs(got[k] - want[k]), smi, kind, k))
    diffs.sort(reverse=True)
    print(f"{n_mol} molecules, {n_sites} sites compared; reference missing for {len(missing)}, "
          f"reference errors {len(errors)}")
    print(f"site sets differ: {len(site_mismatch)} (molecule, kind)")
    for row in site_mismatch[:10]:
        print("  ", *row)
    if diffs:
        print(f"max |dpKa| {diffs[0][0]:.2e}; > {TOL:g}: {sum(d > TOL for d, *_ in diffs)}; "
              f"> 0.01: {sum(d > 0.01 for d, *_ in diffs)}; mean {sum(d for d, *_ in diffs) / len(diffs):.2e}")
        for d, smi, kind, k in diffs[:10]:
            print(f"   {d:.2e}  {kind} atom {k}  {smi}")
    ok = bool(n_mol and diffs and not site_mismatch and not missing and not errors and diffs[0][0] <= TOL)
    print("PASS" if ok else "FAIL")
    for smi, err in errors[:10]:
        print("   reference error:", smi, err)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "reference":
        reference(sys.argv[2], sys.argv[3])
    elif cmd == "compare":
        import provenance

        provenance.log_header()
        compare(sys.argv[2], sys.argv[3])
    else:
        sys.exit(f"unknown subcommand: {cmd!r} (expected 'reference' or 'compare')")
