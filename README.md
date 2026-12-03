# LigMint

Fast, deterministic 3D ligand preparation for docking. Give it SMILES or SDF; it writes
protonated, tautomer- and stereo-enumerated 3D models as SDF for Vina, smina,
Vina-ACO or any other docking program.

LigMint (`ligmint`) does the job of [Gypsum-DL](https://github.com/durrantlab/gypsum_dl)
2.0.0 about 20x faster on CPU and 34x faster with a GPU (13x and 20x per
model written). Its models redock as well as Gypsum-DL's within the
uncertainty of the Astex set, and it emits a third as many charge states
that experiment rules out.

## Install

```bash
mamba create -n ligmint -c conda-forge python=3.12 rdkit numpy
mamba activate ligmint
pip install .                            # RDKit, NumPy, Dimorphite-DL 2.1.0
mamba install -c conda-forge nvmolkit    # optional: NVIDIA GPU backend
pip install ".[unipka]"                  # optional: Uni-pKa protonation
```

Python 3.10 or newer. The default pKa model ships with the package (11 MB, no
PyTorch). The NumPy port of MolGpKa matches the original PyTorch model on
8,210 molecules (17,733 sites; largest difference 1.2e-5 pKa units).

## Use

```bash
ligmint library.smi -o prepared.sdf                  # uses a GPU if one is present
ligmint library.smi -o prepared.sdf --gpu off        # reproducible from --seed
ligmint library.smi -o prepared.sdf --max-variants 2 --no-tautomers   # cheaper, for huge libraries
```

Each `.smi` line is `SMILES [name]`; SDF input keeps its properties. Failed
inputs go to `prepared_failed.tsv` with a reason. Every model records its
variant `SMILES`, `lineage` (protomer, tautomer, stereoisomer), `energy`,
`force_field` and `seed`. Run `ligmint --help` for all options.

## How it works

1. **2D.** Keep the largest fragment, protonate for pH 7.4 (window 6.4-8.4)
   from per-atom pKa predicted by MolGpKa, enumerate tautomers and any
   stereocentres the input leaves open. At most 5 variants per input; open
   stereo gets the budget first.
2. **3D.** Embed 15 ETKDGv3 starts, minimize them with MMFF94s and a
   distance-dependent dielectric (eps = 4r), and keep the lowest-energy model
   whose stereochemistry survived, plus up to one alternative ring conformation.
3. **Scheduling.** CPU workers take the most expensive molecules first, an
   optional GPU worker takes batches of the cheapest, and memory stays flat
   because input streams through a bounded window.

| | Gypsum-DL 2.0.0 | ligmint |
|---|---|---|
| Protonation | Dimorphite-DL group pKa ranges, ranked by probability | per-atom pKa (MolGpKa; Uni-pKa optional) |
| Force field | UFF | MMFF94s, eps = 4r; UFF fallback |
| Variant selection | UFF energy culling, mostly on one core | fixed ranking, no extra embedding |
| Hardware | CPU | CPU, or CPU + NVIDIA GPU |

## Results

All numbers come from `bench/rerun.sh` on one laptop (Ryzen 7 7745HX,
RTX 4070 Laptop) in the pinned environment `bench/environment.yml`. Raw
outputs, with the software versions of each run, are in `bench/results/`.

**Speed**, 5,000 compounds from NCI and ChEMBL, each tool with its defaults,
median of 3 runs:

| Tool | Wall time (range) | Speedup | Models | Time per model | Peak memory |
|---|---|---|---|---|---|
| Gypsum-DL 2.0.0, 16 processes | 175.4 min (175.2-175.7) | 1x | 17,835 | 590 ms | 4.9 GB |
| ligmint, CPU | 8.6 min (8.6-8.7) | 20.4x | 10,885 | 47 ms | 1.2 GB |
| ligmint, CPU + GPU | 5.2 min (5.2-5.3) | 33.6x | 10,889 | 29 ms | 2.0 GB |

ligmint writes 39% fewer models, mostly because it emits fewer unlikely charge
states, so the table compares defaults rather than identical work; per model
written, ligmint is 12.6x faster on CPU and 20.3x with a GPU. Gypsum-DL spends
most of its time ranking variants on a single core, whatever
`--num_processors` says.

**Redocking**, 85 Astex Diverse Set complexes, Vina-ACO, 5 seeds. A success is a
top-scored pose within 2 A of the crystal ligand with the crystal's
stereochemistry.

| Preparation | Models | PoseBusters-valid | Success, stereo given | Success, stereo removed |
|---|---|---|---|---|
| Crystal ligand + H (ceiling) | 85 | 97.6% | 71.3% | 71.5% |
| **ligmint** | 256 | 100% | **62.6%** | **42.6%** |
| Gypsum-DL 2.0.0 | 371 | 100% | 64.9% | 42.6% |
| molscrub, defaults | 97 | 100% | 58.6% | 41.4% |
| molscrub, `--do_stereoisomers` | 597 * | 100% | - | 47.5% |
| One RDKit conformer, no protonation | 85 | 100% | 57.6% | 31.1% |

\* stereo-removed run; the other model counts are for stereo given.

ligmint and Gypsum-DL redock equally well within the uncertainty of 85
complexes (ligmint minus Gypsum-DL: -2.4 points, 95% CI -10.4 to +5.6, with
stereo given; 0.0, -6.6 to +6.8, with it removed). Re-docking ligmint's
identical models in a second run moved its success by 1.2 points, so
differences of a few points are noise here. With stereo removed, ligmint
produces the crystal stereoisomer for 87% of ligands and beats naive
preparation (+11.5 points, +4.7 to +18.4); molscrub with stereo enumeration
does best, using 60% more models than ligmint.

**Protonation** against measured pKa: 1,453 IUPAC molecules with one ionizable
group that are absent from the pKaSolver, Uni-pKa and QupKake training sets,
plus the blind SAMPL6-8 challenges. An "unlikely" state is one the measured pKa
puts more than about 1 unit on the wrong side of pH 7.4.

| Model | MAE on SAMPL | Dominant state emitted | Unlikely charge states emitted | Cost per molecule |
|---|---|---|---|---|
| **MolGpKa** (default) | 0.78 | 98.3% | 12.9% | ~5 ms |
| Uni-pKa (optional) ‡ | 0.64 | 98.8% | 11.2% | 0.1-1.1 s |
| Dimorphite-DL 2.1.0 (= Gypsum-DL 2.0.0's states) | 1.79 * | 97.4% | 38.6% | ~1 ms |
| molscrub, rules (its default) | 1.37 † | 82.6% | 11.2% | - |
| molscrub, etr1 | 1.15 † | 84.8% | 9.2% | - |

\* Dimorphite-DL assigns states from class pKa ranges and predicts no pKa; the
MAE uses each class's mean.
† on the 44 of 74 SAMPL entries molscrub gives a pKa for.
‡ the official Uni-pKa checkpoint, from the 2026-10-18 run; not rerun in the
pinned environment.

molscrub emits one charge state per molecule, so it emits fewer unlikely
states but misses the dominant one for about 1 in 6 molecules.

**Geometry** against 492 small-molecule crystal structures from the
Crystallography Open Database: bond lengths off by 0.015 A and angles by
1.46 degrees on average; amides and esters keep the crystal's cis/trans
arrangement; 85% of molecules with a saturated ring have a model within 0.3 A
of the crystal's ring pucker.

## Uni-pKa backend (optional)

Use it on subsets where protonation decides the answer. It costs about 100x the
default, so it runs as a separate, resumable step:

```bash
pip install "ligmint[unipka]"
export UNIPKA_CHECKPOINT=/path/to/checkpoint.pt
ligmint-protomers library.smi -o protomers.jsonl
ligmint library.smi -o prepared.sdf --protomers-from protomers.jsonl
```

ligmint ships Uni-pKa's microstate enumerator but no weights, because the
checkpoint carries no stated license. Get one from
[Uni-pKa](https://github.com/dptech-corp/Uni-pKa).

## Limits

- Give ligmint defined stereochemistry when you have it. With 5 variants per
  input it misses the crystal stereoisomer for about 1 in 8 Astex ligands, and
  redocking drops from 63% to 43%.
- Protonation and tautomers are predictions. Tautomers are not re-ranked for
  pH or solvent: on 179 measured aqueous tautomer pairs with a clear
  preference (Tautobase), ligmint given the minor tautomer also outputs the
  major one 72% of the time (Gypsum-DL 74%, molscrub 76%), and given the
  major it adds the minor one 45% of the time (Gypsum-DL 68%, molscrub 20%).
  Acid-base coupling inside zwitterions is not modelled.
- Each model is one MMFF94s minimum. Docking re-samples rotatable bonds, but
  rings and amides stay as ligmint built them.
- Molecules no force field can type keep raw ETKDG coordinates and carry
  `force_field=none`.
- GPU runs are not bitwise reproducible; use `--gpu off` when that matters.

## Tests and benchmarks

```bash
pip install -e ".[test]" && pytest -q
```

`bench/` holds the validation, each script with its pass criterion:
`dockval.py` (redocking), `pka_eval.py` and `pka_external.py` (protonation),
`cod_geom.py` (geometry), `ionpair.py` (charged groups), `regress.py`
(minimization), `speed.py` (throughput), `tautomers.py` (Tautobase) and
`molgpka_parity.py` (the pKa port against the original). They run in one pinned
environment holding ligmint and the comparator tools
(`mamba env create -f bench/environment.yml`), and each run records the
software versions and hardware it used. `bash bench/rerun.sh` reproduces the
Results section; its header lists the external datasets it needs.

## License and credits

Apache-2.0. ligmint builds on [Gypsum-DL](https://github.com/durrantlab/gypsum_dl),
[MolGpKa](https://github.com/Xundrug/MolGpKa),
[Uni-pKa](https://github.com/dptech-corp/Uni-pKa),
[Dimorphite-DL](https://github.com/durrantlab/dimorphite_dl) and
[RDKit](https://www.rdkit.org/). `NOTICE` says what it takes from each.
