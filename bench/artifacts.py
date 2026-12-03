"""Improbable microstates in each tool's output, by Gypsum-DL's own definition.

Gypsum-DL ships the Durrant-lab substructure filters (gypsum_dl/steps/smiles/
DurrantLabFilter.py; copied into ligmint/chem.py as DURRANT_SMARTS): forms such as
amide iminols (imidic acids), enamine-ols and C=[N-] that its authors judged
improbable. Gypsum-DL applies them only with --use_durrant_lab_filters, which is
off by default. This counts, per tool, the models that contain such a form when
their input did not, i.e. forms the preparation introduced. Metals are not
counted (the filter's metal rule removes whole inputs, not microstates).

No pass mark: descriptive. Inputs are matched by name (the SDF _Name).

usage: python bench/artifacts.py INPUT.smi NAME=MODELS.sdf [NAME=MODELS.sdf ...]
       e.g. bench/.external/runs/ni/inputs.smi ligmint=.../ligmint.sdf gypsum=.../gypsum.sdf
"""

import sys

from rdkit import Chem, RDLogger

import provenance
from ligmint.chem import DURRANT_SMARTS

RDLogger.DisableLog("rdApp.*")
LABEL = {  # readable names, in DURRANT_SMARTS order
    "C=[N-]": "C=N anion",
    "[N-]C=[N+]": "N-/N+ amidine",
    "[nH+]c[n-]": "aromatic n+/n- pair",
    "[#7+]~[#7+]": "adjacent N+ N+",
    "[#7-]~[#7-]": "adjacent N- N-",
    "[!#7]~[#7+]~[#7-]~[!#7]": "N+ N- pair",
    "[#5]": "boron",
    "O=[PH](=O)([#8])([#8])": "P-H phosphate",
    "[#7]=C1[#7]=C[#7]C=C1": "odd adenine tautomer",
    "N=c1cc[#7]c[#7]1": "odd aminopyrimidine tautomer",
    "[$(N)]=C[$([OH]),$([O-])]": "imidic acid (amide iminol)",
    "[$(N)]C(=C)[$([OH]),$([O-])]": "enamine-ol",
}


def main():
    smi, tools = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
    provenance.log_header()
    queries = [(LABEL[s], Chem.MolFromSmarts(s)) for s in DURRANT_SMARTS]
    inputs = {}
    for line in open(smi):
        parts = line.split()
        if len(parts) >= 2:
            m = Chem.MolFromSmiles(parts[0])
            if m is not None:
                inputs[parts[1]] = {lab for lab, q in queries if m.HasSubstructMatch(q)}
    print(f"{len(inputs)} inputs from {smi}")
    for name, path in tools:
        n = 0
        hit_models, hit_inputs, per_label = 0, set(), {}
        for mol in Chem.SDMolSupplier(path, removeHs=False):
            if mol is None or not mol.HasProp("SMILES") and name.startswith("gypsum"):
                continue  # Gypsum-DL's first record holds its run parameters
            key = mol.GetProp("_Name")
            if key not in inputs:
                continue
            n += 1
            new = {lab for lab, q in queries if mol.HasSubstructMatch(q)} - inputs[key]
            if new:
                hit_models += 1
                hit_inputs.add(key)
            for lab in new:
                per_label[lab] = per_label.get(lab, 0) + 1
        print(f"{name:16s} {n:6d} models  introduced improbable form: {hit_models:5d} models "
              f"({100 * hit_models / max(n, 1):.1f}%), {len(hit_inputs)} inputs "
              f"({100 * len(hit_inputs) / len(inputs):.1f}%)")
        for lab, k in sorted(per_label.items(), key=lambda kv: -kv[1]):
            print(f"    {lab:30s} {k:5d} models")


if __name__ == "__main__":
    main()
