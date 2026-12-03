"""Per-atom pKa prediction with MolGpKa, ported to NumPy (no PyTorch needed).

MolGpKa (Pan et al., J. Chem. Inf. Model. 2021; MIT, https://github.com/Xundrug/MolGpKa)
is a graph-convolutional network with separate acid and base models. Site
detection and atom features are taken from its code unchanged; the forward
pass reimplements its GCNNet (5 GCN layers + batch norm, attention pooling,
3 dense layers). bench/convert_molgpka.py made the weight archives, and
tests/test_pka.py checks this port against the PyTorch original's outputs.
"""

import csv
import os
from functools import lru_cache

import numpy as np
from rdkit import Chem

DATA = os.path.join(os.path.dirname(__file__), "data")
_HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
        Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]
_HYB_IDX = {h: i for i, h in enumerate(_HYB)}
_ELEMENTS = ["C", "H", "O", "N", "S", "Cl", "F", "Br", "P", "I"]
_ELEM_IDX = {e: i for i, e in enumerate(_ELEMENTS)}
_VALENCE_IMPLICIT = getattr(Chem, "ValenceType", None)


@lru_cache(maxsize=None)
def _patterns():
    acid, base = [], []
    with open(os.path.join(DATA, "molgpka_smarts.tsv")) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            row = {k.strip(): v.strip() for k, v in row.items()}
            idx = [int(i) for i in row["Index"].split(",")]
            (acid if row["Acid_or_base"] == "A" else base).append((Chem.MolFromSmarts(row["SMARTS"]), idx))
    return acid, base


@lru_cache(maxsize=None)
def _weights(kind):
    raw = np.load(os.path.join(DATA, f"molgpka_{kind}.npz"))
    convs = []
    for k in range(1, 6):
        # Fold batch norm into (scale, shift) once so inference does one multiply-add per layer.
        var = raw[f"bn{k}.running_var"].astype(np.float32)
        scale = (raw[f"bn{k}.weight"].astype(np.float32) / np.sqrt(var + np.float32(1e-5))).astype(np.float32)
        shift = (raw[f"bn{k}.bias"].astype(np.float32) - raw[f"bn{k}.running_mean"].astype(np.float32) * scale).astype(np.float32)
        convs.append((
            np.ascontiguousarray(raw[f"conv{k}.weight"], dtype=np.float32),
            np.ascontiguousarray(raw[f"conv{k}.bias"], dtype=np.float32),
            scale,
            shift,
        ))
    return {
        "convs": convs,
        "att_w": np.ascontiguousarray(raw["att.gate_nn.weight"].T, dtype=np.float32),
        "att_b": np.ascontiguousarray(raw["att.gate_nn.bias"], dtype=np.float32),
        "fc2_w": np.ascontiguousarray(raw["fc2.weight"].T, dtype=np.float32),
        "fc2_b": np.ascontiguousarray(raw["fc2.bias"], dtype=np.float32),
        "fc3_w": np.ascontiguousarray(raw["fc3.weight"].T, dtype=np.float32),
        "fc3_b": np.ascontiguousarray(raw["fc3.bias"], dtype=np.float32),
        "fc4_w": np.ascontiguousarray(raw["fc4.weight"].T, dtype=np.float32),
        "fc4_b": np.ascontiguousarray(raw["fc4.bias"], dtype=np.float32),
    }


def _unique(matches):
    singles = sorted({m[0] for m in matches if len(m) == 1})
    out = [m for m in matches if len(m) == 2] + [[s] for s in singles]
    return [a for m in out for a in m]


def sites(mol_h):
    """Ionizable atoms of an H-added molecule, as MolGpKa defines them:
    acid sites are the acidic H atoms, base sites the atoms that accept H+."""
    acid_p, base_p = _patterns()
    acid, base = [], []
    for pat, idx in acid_p:
        for m in mol_h.GetSubstructMatches(pat):
            acid.append([m[i] for i in idx] if len(idx) == 2 else [m[idx[0]]])
    for pat, idx in base_p:
        for m in mol_h.GetSubstructMatches(pat):
            base.extend([m[i]] for i in idx)
    return _unique(acid), _unique(base)


def _base_features(mol_h):
    """Site-invariant atom features (columns 0..26); columns 27..28 are filled per site."""
    n = mol_h.GetNumAtoms()
    feats = np.zeros((n, 29), dtype=np.float32)
    ring = mol_h.GetRingInfo()
    imp_flag = _VALENCE_IMPLICIT.IMPLICIT if _VALENCE_IMPLICIT is not None else None
    for i in range(n):
        atom = mol_h.GetAtomWithIdx(i)
        feats[i, _ELEM_IDX.get(atom.GetSymbol(), len(_ELEMENTS) - 1)] = 1.0
        feats[i, 10] = atom.GetDegree()
        feats[i, 11 + _HYB_IDX.get(atom.GetHybridization(), len(_HYB) - 1)] = 1.0
        feats[i, 16] = atom.GetValence(imp_flag) if imp_flag is not None else atom.GetImplicitValence()
        feats[i, 17] = float(atom.GetIsAromatic())
        for offset, size in enumerate(range(3, 9)):
            if ring.IsAtomInRingOfSize(i, size):
                feats[i, 18 + offset] = 1.0
        # Columns 24..25: MolGpKa's donor/acceptor flags test an int against a list of
        # match tuples, so they were always False (0.0) in training; reproduce that.
        feats[i, 26] = atom.GetFormalCharge()
    return feats


def _norm_adj(mol_h):
    n = mol_h.GetNumAtoms()
    a = Chem.GetAdjacencyMatrix(mol_h).astype(np.float32) + np.eye(n, dtype=np.float32)
    d = np.float32(1.0) / np.sqrt(a.sum(1))
    return a * d[:, None] * d[None, :]


def _forward(w, x, adj):
    for conv_w, conv_b, bn_scale, bn_shift in w["convs"]:
        x = np.maximum(adj @ (x @ conv_w) + conv_b, 0.0)
        x = x * bn_scale + bn_shift
    gate = x @ w["att_w"] + w["att_b"]
    gate = np.exp(gate - gate.max())
    x = (gate / gate.sum() * x).sum(0)
    x = np.maximum(x @ w["fc2_w"] + w["fc2_b"], 0.0)
    x = np.maximum(x @ w["fc3_w"] + w["fc3_b"], 0.0)
    return float((x @ w["fc4_w"] + w["fc4_b"])[0])


def predict(mol):
    """pKa of each ionizable site of a neutral molecule.

    Returns (mol_h, acids, bases): the H-added molecule, and dicts mapping heavy
    atom index -> pKa. An acid entry is the atom that loses H+ (MolGpKa
    predicts per acidic H; equivalent H on one atom keep the lowest value).
    """
    mol_h = Chem.AddHs(mol)
    acid_h, base_idx = sites(mol_h)
    if not acid_h and not base_idx:
        return mol_h, {}, {}
    adj = _norm_adj(mol_h)
    base_x = _base_features(mol_h)
    dist_mat = Chem.GetDistanceMatrix(mol_h).astype(np.float32)
    acids, bases = {}, {}
    if acid_h:
        w_acid = _weights("acid")
        for h in acid_h:
            heavy = mol_h.GetAtomWithIdx(h).GetNeighbors()[0].GetIdx()
            # MolGpKa used len(GetShortestPath) = bond distance + 1 for other atoms, 0 for the site
            base_x[:, 27] = dist_mat[h] + np.float32(1.0)
            base_x[h, 27] = 0.0
            base_x[:, 28] = 0.0
            base_x[h, 28] = 1.0
            p = _forward(w_acid, base_x, adj)
            acids[heavy] = min(p, acids.get(heavy, p))
    if base_idx:
        w_base = _weights("base")
        for b in base_idx:
            base_x[:, 27] = dist_mat[b] + np.float32(1.0)
            base_x[b, 27] = 0.0
            base_x[:, 28] = 0.0
            base_x[b, 28] = 1.0
            bases[b] = _forward(w_base, base_x, adj)
    return mol_h, acids, bases
