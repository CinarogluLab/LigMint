# Benchmarks

All benchmark numbers come from `bench/rerun.sh` on a single workstation (AMD Ryzen 7 7745HX, NVIDIA RTX 4070 Laptop) in the pinned environment `bench/environment.yml`. Raw outputs and software versions are archived in `bench/results/`.

## Throughput (5,000 NCI & ChEMBL Compounds)

Median of 3 runs using each tool's defaults:

| Tool | Wall time (range) | Speedup | Models | Time / model | Peak memory |
|---|---|---:|---:|---:|---:|
| Gypsum-DL 2.0.0 (16 processes) | 175.4 min (175.2–175.7) | 1.0× | 17,835 | 590 ms | 4.9 GB |
| **LigMint (CPU)** | **8.6 min** (8.6–8.7) | **20.4×** | 10,885 | 47 ms | 1.2 GB |
| **LigMint (CPU + GPU)** | **5.2 min** (5.2–5.3) | **33.6×** | 10,889 | 29 ms | 2.0 GB |

LigMint emits 39% fewer models primarily because it avoids unlikely charge states. On a per-model basis, LigMint is **12.6× faster on CPU** and **20.3× faster with a GPU**.

## Redocking (85 Astex Diverse Set Complexes)

Docked with Vina-ACO across 5 seeds. Success is a top-scored pose within 2 Å RMSD of the crystal ligand with matching stereochemistry.

| Preparation | Models | PoseBusters-valid | Success (stereo given) | Success (stereo removed) |
|---|---:|---:|---:|---:|
| Crystal ligand + H (ceiling) | 85 | 97.6% | 71.3% | 71.5% |
| **LigMint** | 256 | 100% | **62.6%** | **42.6%** |
| Gypsum-DL 2.0.0 | 371 | 100% | 64.9% | 42.6% |
| molscrub (defaults) | 97 | 100% | 58.6% | 41.4% |
| molscrub (`--do_stereoisomers`) | 597* | 100% | — | 47.5% |
| One RDKit conformer, no protonation | 85 | 100% | 57.6% | 31.1% |

*\* Stereo-removed run; other model counts are for stereo given.*

## Protonation Accuracy (IUPAC + Blind SAMPL6–8)

Evaluated on 1,453 monoprotic IUPAC molecules absent from the pKaSolver, Uni-pKa, and QupKake training sets, plus SAMPL6–8 blind challenges:

| Model | MAE on SAMPL | Dominant state emitted | Unlikely states emitted | Cost / molecule |
|---|---:|---:|---:|---:|
| **MolGpKa (default)** | **0.78** | **98.3%** | **12.9%** | ~5 ms |
| Uni-pKa (optional) | 0.64 | 98.8% | 11.2% | 0.1–1.1 s |
| Dimorphite-DL 2.1.0 | 1.79 | 97.4% | 38.6% | ~1 ms |
| molscrub (rules) | 1.37 | 82.6% | 11.2% | — |
| molscrub (etr1) | 1.15 | 84.8% | 9.2% | — |

## 3D Geometry (492 COD Crystal Structures)

- Mean bond length error: **0.015 Å**
- Mean bond angle error: **1.46°**
- Amide and ester *cis*/*trans* configurations preserved
- **85%** of molecules with a saturated ring have a generated conformer within **0.3 Å** of the crystal ring pucker.

## Reproducing Benchmarks

```bash
mamba env create -f bench/environment.yml
bash bench/rerun.sh
```
