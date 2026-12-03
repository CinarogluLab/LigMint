import io

import numpy as np
import pytest
from rdkit import Chem

from ligmint.run import RunConfig, _gpu_ok, run

SMILES = """CC(=O)Oc1ccccc1C(=O)O aspirin
not_a_smiles broken
CN1CCC[C@H]1c1cccnc1 nicotine
CCN.Cl ethylamine_hcl
C(=Cc1ccccc1)c1ccccc1 stilbene
"""


def _run(tmp_path, gpu="off", name="out"):
    src = tmp_path / "in.smi"
    src.write_text(SMILES)
    out = tmp_path / f"{name}.sdf"
    summary = run(str(src), str(out), RunConfig(gpu=gpu, procs=2), log=io.StringIO())
    return summary, [m for m in Chem.SDMolSupplier(str(out), removeHs=False)], tmp_path / f"{name}_failed.tsv"


def test_end_to_end_cpu(tmp_path):
    summary, mols, failed = _run(tmp_path)
    assert summary["inputs"] == 5 and summary["inputs_with_models"] == 4
    names = [m.GetProp("_Name") for m in mols]
    assert names == sorted(names, key=["aspirin", "nicotine", "ethylamine_hcl", "stilbene"].index)  # input order
    assert all(m.GetConformer().Is3D() and m.GetProp("backend") == "cpu" for m in mols)
    assert "broken" in failed.read_text()


def test_cpu_runs_are_reproducible(tmp_path):
    """Bitwise-identical SDF and failure TSV output across different worker counts (invariant 1)."""
    src = tmp_path / "in.smi"
    src.write_text(SMILES)
    out1 = tmp_path / "p1.sdf"
    out3 = tmp_path / "p3.sdf"
    run(str(src), str(out1), RunConfig(gpu="off", procs=1), log=io.StringIO())
    run(str(src), str(out3), RunConfig(gpu="off", procs=3), log=io.StringIO())
    assert out1.read_bytes() == out3.read_bytes()
    assert (tmp_path / "p1_failed.tsv").read_bytes() == (tmp_path / "p3_failed.tsv").read_bytes()


def test_provenance_tags_survive_multiprocessing(tmp_path):
    """Every output record carries SMILES, lineage, energy, force_field and seed (invariant 2)."""
    src = tmp_path / "in.smi"
    src.write_text("CC(=O)Oc1ccccc1C(=O)O aspirin\nOB(O)c1ccccc1 boronic\n[U] uranium\n")
    out = tmp_path / "out.sdf"
    summary = run(str(src), str(out), RunConfig(gpu="off", procs=2), log=io.StringIO())
    assert summary["inputs_with_models"] == 3
    mols = [m for m in Chem.SDMolSupplier(str(out), removeHs=False)]
    assert mols and all(m is not None for m in mols)
    required = ("SMILES", "input_smiles", "lineage", "energy", "force_field", "seed")
    for m in mols:
        for prop in required:
            assert m.HasProp(prop), f"missing {prop} on {m.GetProp('_Name')}"
    by_name = {m.GetProp("_Name"): m for m in mols}
    assert by_name["aspirin"].GetProp("force_field") == "MMFF94s"
    assert by_name["boronic"].GetProp("force_field") == "UFF"
    assert by_name["uranium"].GetProp("force_field") == "none"
    assert by_name["uranium"].GetProp("energy") == "unavailable"


def test_sdf_input_preserves_raw_props_and_protects_provenance(tmp_path):
    """Input SDF string IDs keep leading zeros; stale provenance tags cannot overwrite ligmint's."""
    inp = tmp_path / "in.sdf"
    w = Chem.SDWriter(str(inp))
    m = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    m.SetProp("_Name", "aspirin")
    m.SetProp("compound_id", "00042")
    m.SetProp("force_field", "STALE_FF")
    m.SetProp("energy", "99999")
    m.SetProp("stereo_coverage", "truncated (1 of 2 stereoisomers)")
    w.write(m)
    w.close()
    # Append a corrupt SDF record to ensure it is logged as unreadable, not dropped.
    with open(inp, "a") as f:
        f.write("bad_record\n  bad\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nBAD\n$$$$\n")
    out = tmp_path / "out.sdf"
    summary = run(str(inp), str(out), RunConfig(gpu="off", procs=2), log=io.StringIO())
    assert summary["inputs"] == 2 and summary["inputs_with_models"] == 1
    mols = [x for x in Chem.SDMolSupplier(str(out), removeHs=False)]
    assert len(mols) == 1
    assert mols[0].GetProp("compound_id") == "00042"
    assert mols[0].GetProp("force_field") == "MMFF94s"
    assert mols[0].GetProp("energy") != "99999"
    assert not mols[0].HasProp("stereo_coverage")
    assert "unreadable SDF record" in (tmp_path / "out_failed.tsv").read_text()


def test_many_undefined_stereocenters_reported_as_truncated(tmp_path):
    """20+ undefined stereocenters (stereo_total == -1) must report truncated, never complete."""
    smi = "C" + "C(F)" * 20 + "C"
    src = tmp_path / "in.smi"
    src.write_text(f"{smi} poly\n")
    out = tmp_path / "out.sdf"
    summary = run(str(src), str(out), RunConfig(gpu="off", procs=1), log=io.StringIO())
    assert summary["inputs_with_truncated_stereo"] == 1
    mols = [m for m in Chem.SDMolSupplier(str(out), removeHs=False)]
    assert mols and all(m.GetProp("stereo_coverage").startswith("truncated (") for m in mols)


def test_path_collision_and_dotted_output_dir(tmp_path):
    src = tmp_path / "in.smi"
    src.write_text("CCO ethanol\n")
    with pytest.raises(ValueError, match="collides"):
        run(str(src), str(src), RunConfig(gpu="off", procs=1), log=io.StringIO())
    assert src.read_text() == "CCO ethanol\n"  # input untouched
    dotted = tmp_path / "run.v2"
    dotted.mkdir()
    summary = run(str(src), str(dotted / "out"), RunConfig(gpu="off", procs=1), log=io.StringIO())
    assert summary["failed_log"] == str(dotted / "out_failed.tsv")


@pytest.mark.skipif(not _gpu_ok(), reason="needs nvMolKit and an NVIDIA GPU")
def test_end_to_end_gpu(tmp_path):
    summary, mols, _ = _run(tmp_path, gpu="on")
    assert summary["gpu"] and summary["inputs_with_models"] == 4
    assert {m.GetProp("backend") for m in mols} <= {"cpu", "gpu"} and "gpu" in {m.GetProp("backend") for m in mols}
    assert all(m.GetConformer().Is3D() and m.HasProp("force_field") for m in mols)
