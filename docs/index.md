# LigMint

**Fast, deterministic 3D ligand preparation for molecular docking.**

Give LigMint SMILES or SDF input; it writes protonated, tautomer- and stereo-enumerated 3D models as SDF for AutoDock Vina, smina, Vina-ACO, VinaVerse, or any other docking program.

!!! tip "Headline performance"
    `ligmint` performs the job of [Gypsum-DL](https://github.com/durrantlab/gypsum_dl) 2.0.0 about **20× faster on CPU** and **34× faster with a GPU** (13× and 20× per model written). Its models redock as well as Gypsum-DL's within the uncertainty of the Astex Diverse Set while emitting a third as many charge states that experiment rules out.

## Quickstart

```bash
ligmint library.smi -o prepared.sdf                  # uses a GPU if one is present
ligmint library.smi -o prepared.sdf --gpu off        # bitwise reproducible from --seed
ligmint library.smi -o prepared.sdf --max-variants 2 --no-tautomers   # faster, for huge libraries
```

## Key Features

- **Per-atom pKa protonation** at physiological pH (7.4, window 6.4–8.4) using a shipped NumPy port of **MolGpKa** (11 MB, no PyTorch required), with optional **Uni-pKa** support.
- **Tautomer & stereoisomer enumeration** with a bounded variant budget (default 5 per input; open stereocenters get priority).
- **High-quality 3D geometries** via 15 ETKDGv3 starts minimized with MMFF94s (`eps = 4r`, UFF fallback), retaining stereochemistry and up to one alternative ring pucker.
- **Bounded-memory CPU + GPU scheduling** that streams large libraries without memory blowup.
- **Full provenance in every SDF record:** variant `SMILES`, `lineage` (protomer, tautomer, stereoisomer), `energy`, `force_field`, and `seed`.

## At a Glance vs. Gypsum-DL

| Feature | Gypsum-DL 2.0.0 | LigMint |
|---|---|---|
| Protonation | Dimorphite-DL group pKa ranges | Per-atom pKa (MolGpKa; Uni-pKa optional) |
| Force field | UFF | MMFF94s (`eps = 4r`); UFF fallback |
| Variant selection | UFF energy culling (mostly 1 core) | Fixed ranking, no extra embedding |
| Hardware | CPU | CPU, or CPU + NVIDIA GPU |
