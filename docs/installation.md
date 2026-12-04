# Installation

LigMint requires **Python 3.10 or newer**, RDKit, and NumPy.

## Standard Installation (CPU)

```bash
mamba create -n ligmint -c conda-forge python=3.12 rdkit numpy
mamba activate ligmint
git clone https://github.com/CinarogluLab/LigMint.git
cd LigMint
pip install .
```

The default pKa model (NumPy port of MolGpKa, 11 MB) ships directly with the package and requires **no PyTorch**. It matches the original PyTorch model across 8,210 molecules (17,733 sites; largest discrepancy $1.2 \times 10^{-5}$ pKa units).

## Optional Backends

### NVIDIA GPU Acceleration (`nvmolkit`)

```bash
mamba install -c conda-forge nvmolkit
```

When `nvmolkit` and a compatible NVIDIA GPU are present, `ligmint` automatically offloads batches of cheaper molecules to the GPU while CPU workers process the most expensive molecules concurrently.

### Uni-pKa Protonation Backend

```bash
pip install ".[unipka]"
```

!!! note "Uni-pKa weights"
    LigMint ships Uni-pKa's microstate enumerator but does not redistribute model weights because the checkpoint carries no stated license. Download the checkpoint from [dptech-corp/Uni-pKa](https://github.com/dptech-corp/Uni-pKa) and set `UNIPKA_CHECKPOINT`.

## Running the Test Suite

```bash
pip install -e ".[test]"
pytest -q
```
