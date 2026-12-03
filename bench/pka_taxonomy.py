"""Descriptive single-site protonation range coverage; no pass criterion.

For [6.4, 8.4], inclusive, both neutral and ionized charges are required
when pKa lies inside the interval. Outside it the appropriate single charge
is required. Missing required charges take precedence over extra charges,
then exact match; failures count as missing and are also reported separately.
Other net charges are included as extras and separately reported. The SMARTS
classes below are independent, fixed and non-exclusive, not a complete chemical
ontology. Predictions retain each backend's native window/population semantics.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from collections import Counter
import hashlib
import json
import math
from multiprocessing import Pool
from pathlib import Path

from rdkit import Chem
from ligmint import chem
import pka_eval as ev
import provenance

# Fixed before analysis. Benzoic acid is deliberately a subset of carboxylic
# acid; aromatic N and amidine motifs may overlap other labels.
SMARTS = {
    "aliphatic amine": "[NX3;!$(N[!#6;!#1]);!$(NC=[O,N,S]);!$(Na);!$(NC#N)][CX4]",
    "carboxylic acid": "[CX3](=O)[OX2H1]",
    "benzoic acid": "[c][CX3](=O)[OX2H1]",
    "phenol": "[OX2H1][c]",
    "sulfonamide": "[NX3H1,NX3H2][SX4](=O)=O",
    "aromatic N base": "[nX2]",
    "amidine/guanidine": "[CX3](=[NX2;!$(N[O,N])])[NX3]",
}
CATEGORIES = ("missing_required", "extra", "exact")
BACKENDS = ("molgpka", "dimorphite", "molscrub_rules", "molscrub_etr1")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run_one(smi):
    try:
        states = ev.emitted(smi)
        return sorted(states), None if states else "no states"
    except Exception as e:
        return [], f"{type(e).__name__}: {e}"


def reference(pka, charge):
    if 6.4 <= pka <= 8.4:
        return {0, charge}
    if charge < 0:
        return {charge if pka < 6.4 else 0}
    return {0 if pka < 6.4 else charge}


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    d = 1 + z*z/n
    center = (p + z*z/(2*n))/d
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return [max(0, center-half), min(1, center+half)]


def summarize(rows):
    n = len(rows)
    counts = Counter(r["category"] for r in rows)
    assert sum(counts.values()) == n
    return {c: {"n": counts[c], "N": n, "percent": 100*counts[c]/n if n else None,
                "wilson_95": wilson(counts[c], n)} for c in CATEGORIES}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("--exclude-keys", default="bench/.external/pka/seen_keys.txt")
    ap.add_argument("--prediction-dir", default="bench/.external/pka")
    ap.add_argument("--out", default="bench/.external/pka/iupac_taxonomy.jsonl")
    a = ap.parse_args()
    provenance.log_header()
    paths = {b: Path(a.prediction_dir) / f"iupac_{b}.jsonl" for b in BACKENDS[2:]}
    for name, path in {"iupac_csv": a.csv, "seen_keys": a.exclude_keys, **paths}.items():
        print(f"input {name}: {path} sha256={digest(path)}")
    drop = set(Path(a.exclude_keys).read_text().split())
    all_rows = ev.load(a.csv)
    cohort = [(s, float(p), q) for s, p, q in all_rows if ev._conn_key(s) not in drop]
    assert cohort and all(ev._conn_key(s) not in drop for s, _, _ in cohort)
    assert len({s for s, _, _ in cohort}) == len(cohort), "duplicate SMILES in cohort"
    print(f"cohort: {len(cohort)}/{len(all_rows)} after connectivity exclusion; unique SMILES verified")
    print("settings: pH [6.4, 8.4] inclusive; MolGpKa margin 0.5; Dimorphite-DL precision 1.0; molscrub stored states at min_pop 0.03 unless specified")
    print("classes: non-exclusive; benzoic acid overlaps carboxylic acid; patterns " + json.dumps(SMARTS, sort_keys=True))
    patterns = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
    assert all(patterns.values())
    predictions = {}
    for b, path in paths.items():
        records = {}
        with path.open() as f:
            for line in f:
                rec = json.loads(line)
                assert rec["smiles"] not in records, f"duplicate prediction: {b} {rec['smiles']}"
                records[rec["smiles"]] = rec
        predictions[b] = records
    all_states = {}
    for b in BACKENDS[:2]:
        opts = chem.Options(pka_model=b, pka_margin=0.5, pka_precision=1.0)
        with Pool(2, initializer=ev.init, initargs=(opts,)) as pool:
            all_states[b] = pool.map(run_one, [s for s, _, _ in cohort], chunksize=50)
    opts = chem.Options(pka_margin=0.5, pka_precision=1.0)
    output = []
    for i, (smi, pka, charge) in enumerate(cohort):
        mol = Chem.MolFromSmiles(smi)
        classes = [name for name, pattern in patterns.items() if mol.HasSubstructMatch(pattern)]
        ref = reference(pka, charge)
        outcomes = {}
        for b in BACKENDS:
            present = True
            if b in all_states:
                states, failure = all_states[b][i]
            else:
                pred = predictions[b].get(smi)
                present = pred is not None
                try:
                    got = ev.charges_from_prediction(smi, pred, opts)
                    states = sorted(got or set())
                    failure = ("missing prediction" if pred is None else str(pred.get("error")) if pred.get("error") else "no states" if not states else None)
                except Exception as e:
                    states, failure = [], f"{type(e).__name__}: {e}"
            got = set(states)
            category = "missing_required" if ref - got else "extra" if got - ref else "exact"
            outcomes[b] = {"emitted": states, "failure": failure, "prediction_present": present,
                           "category": category, "other_charges": sorted(got - {0, charge})}
        output.append({"key": smi, "connectivity_key": ev._conn_key(smi), "smiles": smi,
                       "pka": pka, "ionized_charge": charge, "reference": sorted(ref),
                       "classes": classes, "backends": outcomes})
    with open(a.out, "w") as f:
        for row in output:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"per-molecule JSONL: {a.out} sha256={digest(a.out)}")
    for b in BACKENDS:
        outcomes = [r["backends"][b] for r in output]
        print(f"\n{b}: coverage={sum(x['prediction_present'] for x in outcomes)}/{len(output)} failures={sum(x['failure'] is not None for x in outcomes)} other_charge_molecules={sum(bool(x['other_charges']) for x in outcomes)}")
        print("overall " + json.dumps(summarize(outcomes)))
        dom = impl = 0
        for r, x in zip(output, outcomes):
            dominant, acceptable = ev.expected(r["pka"], r["ionized_charge"])
            got = set(x["emitted"])
            dom += dominant in got
            impl += bool(got - acceptable)
        print(f"legacy endpoint: dominant {dom}/{len(output)} ({100*dom/len(output):.1f}%) implausible {impl}/{len(output)} ({100*impl/len(output):.1f}%)")
        for name in SMARTS:
            subset = [r["backends"][b] for r in output if name in r["classes"]]
            print(f"class {name}: " + json.dumps(summarize(subset)))
    unmatched = sum(not r["classes"] for r in output)
    overlapping = sum(len(r["classes"]) > 1 for r in output)
    print(f"\nunmatched={unmatched}/{len(output)} overlapping={overlapping}/{len(output)}")
    print("Failure categories: " + json.dumps({b: dict(Counter(r['backends'][b]['failure'] for r in output if r['backends'][b]['failure'])) for b in BACKENDS}, sort_keys=True))


if __name__ == "__main__":
    main()
