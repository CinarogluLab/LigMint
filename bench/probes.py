"""Diagnostic protonation, tautomer, stereo and ring-conformer examples.

Six probes follow Ropp et al. 2019, Figure 6; salicylic acid is additional.
Results are descriptive, with no pass criterion. Each tool runs with its defaults
(except worker count, CPU execution and the seed convention used in dockval).
usage: python bench/probes.py WORKDIR
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolTransforms
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
from rdkit.Chem.MolStandardize import rdMolStandardize
import provenance

RDLogger.DisableLog('rdApp.*')
PROBES = [
    ('oseltamivir carboxylate', 'CCC(CC)O[C@@H]1C=C(C[C@@H]([C@H]1NC(=O)C)N)C(=O)O'),  # oseltamivir acid
    ('butan-2-one', 'CCC(C)=O'),  # butan-2-one
    ('bromochlorofluoroiodomethane', 'FC(Cl)(Br)I'),  # bromochlorofluoroiodomethane
    ('1-bromo-2-chloro-2-fluoro-1-iodoethene', 'BrC(I)=C(Cl)F'),  # 1-bromo-2-chloro-2-fluoro-1-iodoethene
    ('cis-1,4-di-tert-butylcyclohexane', 'CC(C)(C)[C@H]1CC[C@H](CC1)C(C)(C)C'),  # cis-1,4-di-tert-butylcyclohexane
    ('propan-1-ol', 'CCCO'),  # propan-1-ol
    ('salicylic acid', 'O=C(O)c1ccccc1O'),  # salicylic acid
]
TOOLS = ('ligmint', 'gypsum', 'molscrub')


def stereo_key(m):
    # Normalize protonation and tautomerism before comparing stereo; this is an
    # approximation where tautomerization destroys a stereogenic element.
    m = rdMolStandardize.Uncharger().uncharge(Chem.RemoveHs(m))
    m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
    return Chem.MolToSmiles(m, isomericSmiles=True)


def ring_shape(m):
    rings = [r for r in m.GetRingInfo().AtomRings() if len(r) == 6]
    if len(rings) != 1 or not m.GetNumConformers():
        return 'unclassified'
    r = rings[0]
    angles = [rdMolTransforms.GetDihedralDeg(m.GetConformer(), *(r[(i+j) % 6] for j in range(4))) for i in range(6)]
    # A chair has six substantial, alternating torsions; a boat/twist-boat
    # has a non-alternating pattern. Near-planar rings are left unclassified.
    if max(map(abs, angles)) < 20:
        return 'unclassified'
    if min(map(abs, angles)) >= 20 and all(angles[i] * angles[(i+1) % 6] < 0 for i in range(6)):
        return 'chair'
    return 'twist-boat/boat'


def run_tool(work, i, smi, tool):
    folder = work / str(i) / tool
    folder.mkdir(parents=True, exist_ok=True)
    inp = folder / 'input.smi'
    input_text = f'{smi} probe{i}\n'
    changed = not inp.exists() or inp.read_text() != input_text
    inp.write_text(input_text)
    out = folder / ('gypsum_dl_success.sdf' if tool == 'gypsum' else 'output.sdf')
    done = folder / 'complete'
    if not changed and done.exists() and out.exists():
        return out
    envbin = Path(sys.executable).parent
    ligmint = os.environ.get('LIGMINT', str(envbin / 'ligmint'))
    gypsum = os.environ.get('GYPSUM', str(envbin / 'gypsum-dl'))
    scrubpy = os.environ.get('MOLSCRUB_PYTHON', sys.executable)
    if tool == 'ligmint':
        cmd = [ligmint, str(inp), '-o', str(out), '--gpu', 'off', '--procs', '1']
    elif tool == 'gypsum':
        cmd = [gypsum, '--source', str(inp), '--output_folder', str(folder), '--num_processors', '1', '--job_manager', 'multiprocessing', '--random_seed', '42']
    else:
        cmd = [scrubpy, str(Path(scrubpy).parent / 'scrub.py'), str(inp), '-o', str(out), '--cpu', '1', '--ph', '7.4']
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    with (folder / 'run.log').open('w') as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    if not out.exists():
        raise RuntimeError(f'{tool} did not create {out}; see {folder / "run.log"}')
    done.write_text(' '.join(cmd) + '\n')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=Path)
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    provenance.log_header()
    env = {'gypsum': provenance.environment(provenance.interpreter(os.environ.get('GYPSUM', str(Path(sys.executable).parent / 'gypsum-dl')))),
           'molscrub': provenance.environment(os.environ.get('MOLSCRUB_PYTHON', sys.executable))}
    print('# comparator environments ' + json.dumps(env), flush=True)
    print('Probe | Tool | Models | States (canonical SMILES, charge) | Stereoisomers | Stereo coverage | Ring conformers', flush=True)
    records = []
    for i, (name, smi) in enumerate(PROBES, 1):
        inp = Chem.MolFromSmiles(smi)
        if inp is None:
            raise ValueError(f'unparseable probe {name}: {smi}')
        expected = {stereo_key(m) for m in EnumerateStereoisomers(inp, options=StereoEnumerationOptions(onlyUnassigned=True, unique=True))}
        for tool in TOOLS:
            path = run_tool(args.work, i, smi, tool)
            models = [m for m in Chem.SDMolSupplier(str(path), removeHs=False) if m is not None and (tool != 'gypsum' or m.HasProp('SMILES'))]
            states = sorted({(Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=False), Chem.GetFormalCharge(m)) for m in models})
            observed = {stereo_key(m) for m in models}  # stereoisomers after normalizing charge and tautomer
            stereos = observed
            coverage = f'{len(expected & observed)}/{len(expected)}' if models else 'no models'
            shapes = [ring_shape(m) for m in models] if i == 5 else []
            record = dict(probe=name, tool=tool, models=len(models), states=states, stereoisomers=len(stereos), coverage=coverage, rings=shapes)
            records.append(record)
            print(f'{name} | {tool} | {len(models)} | ' + ', '.join(f'{s} ({q:+d})' for s, q in states) + f' | {len(stereos)} | {coverage} | ' + (', '.join(shapes) if shapes else '--'), flush=True)
    (args.work / 'results.json').write_text(json.dumps(records, indent=2) + '\n')
    print('# results ' + json.dumps(records), flush=True)


if __name__ == '__main__':
    main()
