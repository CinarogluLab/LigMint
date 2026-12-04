# Usage

## Command-Line Interface

```bash
ligmint library.smi -o prepared.sdf
```

Common workflows:

=== "Default (auto GPU)"

    ```bash
    ligmint library.smi -o prepared.sdf
    ```

=== "Deterministic CPU"

    ```bash
    ligmint library.smi -o prepared.sdf --gpu off --seed 42
    ```

=== "Large-Library Fast Mode"

    ```bash
    ligmint library.smi -o prepared.sdf --max-variants 2 --no-tautomers
    ```

Run `ligmint --help` to inspect all available flags.

## Input and Output Formats

- **SMILES (`.smi`)**: Each line is `SMILES [name]`.
- **SDF (`.sdf`)**: Existing molecular properties are preserved in output records.
- **Output SDF**: Every written 3D model records:
  - `SMILES` (variant SMILES)
  - `lineage` (protomer, tautomer, stereoisomer trace)
  - `energy`
  - `force_field` (`MMFF94s`, `UFF`, or `none` if untypeable)
  - `seed`
- **Failures**: Any failed inputs are logged to `<output>_failed.tsv` with the failure reason.

## Optional Uni-pKa Workflow

Use Uni-pKa on subsets where protonation state is critical. Because it is ~100× slower than the default MolGpKa model, it runs as a separate, resumable pre-step:

```bash
pip install "ligmint[unipka]"
export UNIPKA_CHECKPOINT=/path/to/checkpoint.pt
ligmint-protomers library.smi -o protomers.jsonl
ligmint library.smi -o prepared.sdf --protomers-from protomers.jsonl
```

## Reproducibility & Limits

- **Defined stereochemistry:** Supply defined stereochemistry whenever known. With 5 variants per input, undefined stereocenters miss the crystal stereoisomer in ~1 in 8 Astex ligands (redocking drops from 63% to 43%).
- **GPU nondeterminism:** GPU runs are not bitwise reproducible; pass `--gpu off` when bitwise reproducibility is required.
- **Force-field fallback:** Molecules that neither MMFF94s nor UFF can type retain raw ETKDGv3 coordinates and are tagged `force_field=none`.
- **Rigid substructures during docking:** Docking re-samples rotatable bonds, while ring puckers and amide geometries remain as LigMint built them.
