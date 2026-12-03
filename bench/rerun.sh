#!/usr/bin/env bash
# Rerun the benchmark suite behind the README numbers, in the pinned environment
# (bench/environment.yml), against the pinned comparators.
#
# Logs, summaries and speed.json go to bench/results/; working directories
# (docked poses, intermediate SDF) to bench/.external/runs/. Every stage caches
# or is cheap to repeat, so an interrupted run resumes where it stopped.
# speed.py goes last and needs the machine to itself (about 7 h for 3 runs).
#
# Inputs this repository does not ship, given as environment variables:
#   IUPAC_CSV      IUPAC Digitized pKa Dataset, iupac_high-confidence_v2_4.csv (CC BY-NC 4.0)
#   UNIPKA_DATA    Uni-pKa checkout's dataset/ (Novartis + SAMPL6-8, dwar-iBond.tsv)
#   PKASOLVER_SDF  pkasolver data/Baltruschat/combined_training_datasets_unique.sdf
#   QUPKAKE_SDF    QupKake data/exp_training_data.sdf
#   ASTEX          bench/fetch_astex.py output
#   ACO_PYTHON     a Python with Meeko (bench/aco_dock.py);  VINA_ACO: the vina_aco binary
#   OBABEL         obabel from Open Babel 3.1.1, in its own env (see bench/environment.yml)
#   MOLGPKA_DIR    MolGpKa checkout (github.com/Xundrug/MolGpKa, commit 4dc8352)
#   TORCH_PYTHON   a Python with torch, torch_geometric and torch_scatter (runs MolGpKa)
#   TAUTOBASE      Tautobase checkout's Tautobase_SMIRKS.txt (commit cd9590a)
#   POSEBUSTERS    PoseBusters Benchmark set (428 complexes, <id>/<id>_ligand.sdf, _protein.pdb)
#   CASF           CASF-2016 core set (285 complexes; PDBbind licence, not redistributable)
#
# usage: bash bench/rerun.sh [quick|pka|parity|tautomers|dock|ni|speed|all]   (default: all)

set -euo pipefail
cd "$(dirname "$0")/.."
ENV_BIN=${ENV_BIN:-$(conda run -n ligmint-bench python -c 'import os, sys; print(os.path.dirname(sys.executable))')}
PY=$ENV_BIN/python
export LIGMINT=$ENV_BIN/ligmint GYPSUM=$ENV_BIN/gypsum-dl MOLSCRUB_PYTHON=$PY OBABEL
export MOLSCRUB_DIR=$($PY -c 'import os, sysconfig; print(sysconfig.get_paths()["purelib"])')  # holds molscrub/data
RES=bench/results RUNS=bench/.external/runs PKA=bench/.external/pka
mkdir -p $RES $RUNS $PKA
stage=${1:-all}

if [[ $stage == quick || $stage == all ]]; then
    $PY bench/cod_geom.py eval bench/cod_ref.sdf --force-fields mmff94s > $RES/cod_geom.log
    $PY bench/ionpair.py bench/corpus5000.smi --out $RES/ionpair.jsonl > $RES/ionpair.log
    $PY bench/regress.py bench/variants500.sdf --force-field mmff94s > $RES/regress_mmff94s.log
    $PY bench/probes.py bench/.external/probes > $RES/probes.log  # Gypsum-DL paper Fig. 6 probes
fi

if [[ $stage == pka || $stage == all ]]; then
    keys=$PKA/seen_keys.txt  # derived from third-party training sets: not committed
    [[ -s $keys ]] || $PY bench/seen_keys.py "$PKASOLVER_SDF" "$UNIPKA_DATA/dwar-iBond.tsv" "$QUPKAKE_SDF" $keys
    $PY bench/pka_eval.py export "$IUPAC_CSV" $PKA/iupac_smiles.txt > /dev/null
    $PY bench/pka_external.py export "$UNIPKA_DATA" $PKA/external_smiles.txt > /dev/null
    for set in iupac external; do
        [[ -s $PKA/${set}_gypsum.jsonl ]] || $PY bench/pka_backends.py gypsum $PKA/${set}_smiles.txt $PKA/${set}_gypsum.jsonl --procs 16
        for model in rules etr1; do
            out=$PKA/${set}_molscrub_$model.jsonl
            [[ -s $out ]] || $PY bench/pka_backends.py molscrub $PKA/${set}_smiles.txt $out --procs 16 --molscrub-pka-model $model
        done
    done
    for held in all heldout; do
        ex=(); [[ $held == heldout ]] && ex=(--exclude-keys $keys)
        $PY bench/pka_eval.py score "$IUPAC_CSV" --model molgpka "${ex[@]}" > $RES/pka_molgpka_$held.log
        $PY bench/pka_eval.py score "$IUPAC_CSV" --model dimorphite "${ex[@]}" > $RES/pka_dimorphite_$held.log
        for tool in gypsum molscrub_rules molscrub_etr1; do
            $PY bench/pka_eval.py score "$IUPAC_CSV" --predictions $PKA/iupac_$tool.jsonl "${ex[@]}" > $RES/pka_${tool}_$held.log
        done
    done
    $PY bench/pka_taxonomy.py "$IUPAC_CSV" --exclude-keys "$keys" > $RES/pka_taxonomy.log
    # Gypsum-DL predicts no pKa, so it has no row here; pka_eval scores its charge states.
    $PY bench/pka_external.py score "$UNIPKA_DATA" molgpka=molgpka dimorphite=dimorphite \
        molscrub_rules=$PKA/external_molscrub_rules.jsonl molscrub_etr1=$PKA/external_molscrub_etr1.jsonl > $RES/pka_external.log
    # Sensitivity (exploratory, held-out set): each method's excess-vs-incorrect dial; defaults are 1.0 and 0.5.
    for n in 0.0 0.5 1.5 2.0; do
        $PY bench/pka_eval.py score "$IUPAC_CSV" --model dimorphite --precision $n --exclude-keys $keys > $RES/pka_sweep_dimorphite_$n.log
    done
    for m in 0.0 0.25 1.0 1.5; do
        $PY bench/pka_eval.py score "$IUPAC_CSV" --model molgpka --margin $m --exclude-keys $keys > $RES/pka_sweep_molgpka_$m.log
    done
fi

if [[ $stage == parity || $stage == all ]]; then
    # every molecule the pKa and speed benchmarks feed MolGpKa: drug-like, IUPAC and external sets
    cat bench/corpus5000.smi $PKA/iupac_smiles.txt $PKA/external_smiles.txt | awk '{print $1}' | sort -u > $PKA/parity_smiles.txt
    [[ -s $PKA/parity_reference.jsonl ]] || CUDA_VISIBLE_DEVICES= MOLGPKA_DIR=$MOLGPKA_DIR \
        $TORCH_PYTHON -I -W ignore bench/molgpka_parity.py reference $PKA/parity_smiles.txt $PKA/parity_reference.jsonl
    $PY bench/molgpka_parity.py compare $PKA/parity_smiles.txt $PKA/parity_reference.jsonl > $RES/molgpka_parity.log
fi

if [[ $stage == tautomers || $stage == all ]]; then
    $PY bench/tautomers.py "$TAUTOBASE" --work $RUNS/tautomers > $RES/tautomers.log
fi

if [[ $stage == dock || $stage == all ]]; then
    common=(--engine aco --seeds 1,2,3,4,5 --gpu off)
    $PY bench/dockval.py $RUNS/astex "$ASTEX" "${common[@]}" \
        --methods crystal,ligmint,gypsum,rdkit,molscrub,molscrub-etr1 > $RES/dockval_astex.log
    $PY bench/dockval.py $RUNS/astex_nostereo "$ASTEX" "${common[@]}" --strip-stereo \
        --methods crystal,ligmint,gypsum,rdkit,molscrub,molscrub-stereo > $RES/dockval_astex_nostereo.log
    for w in astex astex_nostereo; do
        cp $RUNS/$w/report_aco.md $RES/dockval_${w}_report.md
        cp $RUNS/$w/summary_aco.json $RES/dockval_${w}_summary.json
        cp $RUNS/$w/environment.json $RES/dockval_${w}_environment.json
    done
fi

if [[ $stage == ni || $stage == all ]]; then
    # bench/noninferiority.py's pre-specified test: 794 complexes, one per PDB code
    # (CASF-2016 entries that duplicate Astex are left out).
    ids=$RUNS/ni_ids.txt
    $PY - "$ASTEX" "$POSEBUSTERS" "$CASF" $ids <<'PY'
import os, sys
astex, pb, casf, out = sys.argv[1:]
codes = {d.split("_")[0].upper() for d in os.listdir(astex)}
ids = sorted(os.listdir(astex)) + sorted(os.listdir(pb)) + [c for c in sorted(os.listdir(casf)) if c.upper() not in codes]
open(out, "w").write("\n".join(ids) + "\n")
PY
    common=(--engine aco --seeds 1,2,3,4,5 --gpu off --ids $ids)
    $PY bench/dockval.py $RUNS/ni "$ASTEX" "$POSEBUSTERS" "$CASF" "${common[@]}" \
        --methods crystal,ligmint,gypsum,rdkit,molscrub,gypsum-durrant > $RES/dockval_ni.log
    $PY bench/noninferiority.py $RUNS/ni > $RES/noninferiority.log
    $PY bench/docking_selection.py $RUNS/ni > $RES/docking_selection_ni.log
    $PY bench/dockval.py $RUNS/ni_nostereo "$ASTEX" "$POSEBUSTERS" "$CASF" "${common[@]}" --strip-stereo \
        --methods crystal,ligmint,gypsum,rdkit,molscrub,molscrub-stereo > $RES/dockval_ni_nostereo.log
    $PY bench/docking_selection.py $RUNS/ni_nostereo > $RES/docking_selection_ni_nostereo.log
    # Second scoring function: Vinardo, reusing the receptors and boxes of the run above.
    $PY bench/dockval.py $RUNS/ni "$ASTEX" "$POSEBUSTERS" "$CASF" --engine vinardo --seeds 1,2,3,4,5 --gpu off --ids $ids \
        --methods crystal,ligmint,gypsum > $RES/dockval_ni_vinardo.log
    cp $RUNS/ni/report_vinardo.md $RES/dockval_ni_vinardo_report.md
    cp $RUNS/ni/summary_vinardo.json $RES/dockval_ni_vinardo_summary.json
    for w in ni ni_nostereo; do
        cp $RUNS/$w/report_aco.md $RES/dockval_${w}_report.md
        cp $RUNS/$w/summary_aco.json $RES/dockval_${w}_summary.json
        cp $RUNS/$w/environment.json $RES/dockval_${w}_environment.json
    done
fi

if [[ $stage == speed || $stage == all ]]; then
    $PY bench/speed.py $RUNS/speed5000 bench/corpus5000.smi --runs 3 > $RES/speed5000.log
    # Matched work: ligmint and Gypsum-DL capped to write about the same number of models.
    $PY bench/speed.py $RUNS/speed5000 bench/corpus5000.smi --tools ligmint-cpu-mv10,ligmint-gpu-mv10,gypsum-mv3 \
        --runs 3 > $RES/speed5000_mv.log
    cp $RUNS/speed5000/speed.json $RES/speed5000.json
fi
