# Methodology

LigMint separates ligand preparation into three clean stages designed for chemical accuracy, flat memory usage, and high multicore/GPU utilization.

## 1. 2D Enumeration & Protonation

1. **Desalting:** Keeps the largest covalent fragment.
2. **Protonation (pH 7.4, window 6.4–8.4):** Predicts per-atom pKa values with the bundled NumPy port of MolGpKa (or optional Uni-pKa) instead of broad functional-group pKa ranges.
3. **Tautomers & Stereocenters:** Enumerates tautomers and any undefined stereocenters up to a default budget of **5 variants per input**. Undefined stereocenters receive budget priority first.

## 2. 3D Conformer Generation & Minimization

1. **Embedding:** Generates 15 ETKDGv3 conformer starts per variant.
2. **Minimization:** Minimizes each start with **MMFF94s** using a distance-dependent dielectric ($\varepsilon = 4r$), falling back to UFF when MMFF94s parameters are unavailable.
3. **Selection:** Keeps the lowest-energy conformer whose stereochemistry survived minimization, plus up to one alternative saturated ring conformation.

## 3. CPU + GPU Scheduling

- **Work partitioning:** CPU worker processes take the most expensive molecules first, while an optional NVIDIA GPU worker processes batches of cheaper molecules via `nvmolkit`.
- **Bounded memory:** Input streams through a bounded sliding window so peak RAM stays flat (~1.2–2.0 GB) even on large virtual screening libraries.

## Comparison with Gypsum-DL

| Stage | Gypsum-DL 2.0.0 | LigMint |
|---|---|---|
| Protonation | Dimorphite-DL group pKa ranges, ranked by probability | Per-atom pKa (MolGpKa; Uni-pKa optional) |
| Force field | UFF | MMFF94s ($\varepsilon = 4r$); UFF fallback |
| Variant selection | UFF energy culling, mostly single-core | Fixed ranking, no extra embedding |
| Hardware | CPU | CPU, or CPU + NVIDIA GPU |
