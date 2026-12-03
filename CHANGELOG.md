# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
ligmint uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `bench/environment.yml` and `bench/environment.lock`: one pinned environment
  for ligmint and its comparators (RDKit 2026.03.6, nvMolKit 0.7.0, Gypsum-DL
  2.0.0, Dimorphite-DL 2.1.0, molscrub at commit 0f8de09); Open Babel 3.1.1 in
  its own environment, as it cannot share RDKit 2026.03's libraries.
- `bench/rerun.sh`: reruns every benchmark behind the README numbers.
- `speed.py --runs` (default 3): median and range of wall time, per input and
  per output model; runs are interleaved across tools.
- `dockval.py` methods `molscrub-etr1` and `molscrub-stereo`, and molscrub's
  log in WORKDIR; the `etr1` model's checksum goes into `environment.json`.
- `pka_backends.py gypsum`: the charge states Gypsum-DL emits, for
  `pka_eval.py`; `pka_backends.py molscrub --molscrub-pka-model etr1`.
- `bench/molgpka_parity.py`: the NumPy MolGpKa port against the original
  PyTorch MolGpKa on every molecule the pKa and speed benchmarks use, not only
  the 6 in `tests/test_pka.py`.
- `bench/tautomers.py`: tautomer enumeration of ligmint, Gypsum-DL, molscrub and
  RDKit against measured aqueous tautomer preferences from Tautobase.
- `bench/noninferiority.py`: the pre-specified redocking non-inferiority test
  (5-point margin, 794 complexes from Astex, PoseBusters and CASF-2016);
  `bench/rerun.sh ni` runs it.
- `bench/case_study.py`: picks and renders complexes where the microstate
  decides the redocking (figure F9).
- `speed.py` matched-work tools, `<tool>-mv<N>`, which cap variants so both
  tools write about as many models.
- `bench/provenance.py`: every benchmark records software versions, ligmint's
  commit and the hardware, and flags a run whose comparator versions differ
  from the pins. `dockval.py` writes `WORKDIR/environment.json`; the scripts
  that report on stdout print it as the first line of their log.
- `NOTICE`, stating what ligmint takes from Gypsum-DL, Uni-pKa, MolGpKa and
  Dimorphite-DL.
- CI runs the tests on Python 3.10 to 3.13.

### Changed

- The benchmarks compare against Gypsum-DL 2.0.0 instead of 1.3.0, run with
  `--random_seed 42` (ligmint's default seed).
- `dockval.py` keys its cached Gypsum-DL and molscrub models on the tool
  version, so a cache from another version is not reused.
- README results rerun against Gypsum-DL 2.0.0 and molscrub: speed 10.5x/17.7x
  -> 20.4x/33.6x (median of 3 runs); redocking ligmint minus Gypsum-DL +1.6 ->
  -2.4 points (both within the 95% CI); "beats naive preparation" now claimed
  only with stereo removed, where it holds; molscrub rows, a dominant-state
  column and a measured tautomer limit added.

### Removed

- Committed benchmark results (`bench/results/`, `bench/pka_results/`,
  `bench/dockval_astex_*.md`), `docs/VALIDATION.md`, `CITATION.cff` and
  `CONTRIBUTING.md`.

### Fixed

- `dockval.py` ran the rdkit control for any unknown method name; it now stops.
- `dockval.py` silently skipped complexes whose crystal ligand RDKit could not
  read (91 of the 285 CASF-2016 complexes), and took others from PDBbind SDFs
  that describe a different molecule than the curated mol2 (73 of 285). It now
  reads the mol2 whenever a dataset ships one, rejects any input whose SMILES
  does not parse back, and records every skipped complex with its reason in
  `WORKDIR/skipped.json`.
- `pka_backends.py` could not read molscrub `etr1` output, whose pKa values are
  written as NumPy 2 reprs (`np.float64(9.3)`).

- `test_double_bond_stereo_enumerated` compared raw SMILES strings, which
  RDKit 2025.09 writes differently for the same E/Z isomers.
- `test_microstates_cover_both_directions` failed without the `[unipka]` extra
  (the vendored enumerator needs pandas); it now skips, like the other
  Uni-pKa tests.

## [0.1.0] - 2026-10-18

First release.
