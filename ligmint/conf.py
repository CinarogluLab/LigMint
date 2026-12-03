"""3D: ETKDGv3 embedding + staged force-field minimization, on CPU (RDKit) or GPU (nvMolKit).

Force field: UFF, or MMFF94s with a distance-dependent dielectric (eps = 4r),
an empirical screening (not a solvent model) so charged groups do not collapse
onto each other as in vacuum; molecules MMFF cannot type fall back to UFF.
Fast mode: embed N starts, 100 minimization steps on all, full minimization (2000) on
the best 3, keep the lowest; plus up to (ring_confs - 1) extra models whose
non-aromatic ring geometry differs. Thorough mode fully minimizes every start.
Embedding is capped at 50 iterations so impossible stereoisomers fail in
seconds instead of minutes (a cap that changed nothing on normal molecules).
"""

import math
from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDistGeom, rdMolAlign
from rdkit.Chem.rdForceFieldHelpers import OptimizeMoleculeConfs, UFFHasAllMoleculeParams

RDLogger.DisableLog("rdApp.*")


@dataclass(frozen=True)
class Conf3D:
    starts: int = 15
    max_embed_iters: int = 50
    stage_steps: int = 100
    full_steps: int = 2000
    keep_top: int = 3
    thorough: bool = False
    ring_confs: int = 2
    ring_rmsd: float = 0.3
    force_field: str = "mmff94s"  # mmff94s (falls back to UFF per molecule) | uff

    def __post_init__(self):
        for name in ("starts", "max_embed_iters", "stage_steps", "full_steps", "keep_top", "ring_confs"):
            val = getattr(self, name)
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
        if not math.isfinite(self.ring_rmsd) or self.ring_rmsd < 0:
            raise ValueError(f"ring_rmsd must be finite and >= 0, got {self.ring_rmsd}")
        if self.force_field not in ("mmff94s", "uff"):
            raise ValueError(f"unsupported force_field: {self.force_field!r}")


def mmff_props(mol):
    """MMFF94s properties with a distance-dependent dielectric (eps = 4r), or None."""
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    if props is None:
        return None
    props.SetMMFFDielectricModel(2)  # RDKit: 1 = constant, 2 = distance-dependent
    props.SetMMFFDielectricConstant(4.0)
    return props


def _field(mol, cfg):
    """(name, props) of the force field used for this molecule; props None for UFF.
    name is None when no force field can type the molecule."""
    if cfg.force_field == "mmff94s":
        props = mmff_props(mol)
        if props is not None:
            return "MMFF94s", props
    return ("UFF", None) if UFFHasAllMoleculeParams(mol) else (None, None)


def _ff(mol, props, conf_id):
    if props is not None:
        return AllChem.MMFFGetMoleculeForceField(mol, props, confId=conf_id)
    return AllChem.UFFGetMoleculeForceField(mol, confId=conf_id)


def embed_params(seed, cfg):
    p = rdDistGeom.ETKDGv3()
    p.enforceChirality = True
    p.useRandomCoords = True
    p.randomSeed = seed
    p.maxIterations = cfg.max_embed_iters
    p.numThreads = 1
    return p


def _stereo(mol):
    centers = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False))
    # FindMolChiralCenters(useLegacyImplementation=False) converts STEREOE/Z to STEREOTRANS/CIS
    # and populates _CIPCode ("E"/"Z"), so compare canonical _CIPCode labels.
    bonds = {}
    for b in mol.GetBonds():
        if b.HasProp("_CIPCode"):
            bonds[(b.GetBeginAtomIdx(), b.GetEndAtomIdx())] = b.GetProp("_CIPCode")
        elif b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
            bonds[(b.GetBeginAtomIdx(), b.GetEndAtomIdx())] = "E" if b.GetStereo() == Chem.BondStereo.STEREOE else "Z"
    return centers, bonds


def stereo_preserved(ref_noh, model, _ref_stereo=None):
    """Assigned centers and E/Z of the 2D variant survive in the 3D model."""
    noh = Chem.RemoveHs(model)
    Chem.AssignStereochemistryFrom3D(noh)
    rc, rb = _stereo(ref_noh) if _ref_stereo is None else _ref_stereo
    gc, gb = _stereo(noh)
    return all(gc.get(i) == v for i, v in rc.items()) and all(gb.get(k) == v for k, v in rb.items())


def _ring_atom_sets(mol):
    ri = mol.GetRingInfo()
    return [[(i, i) for i in r] for r in ri.AtomRings() if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]


def _ring_differs(mol, cid_a, cid_b, rings, cutoff):
    for atom_map in rings:
        rmsd, _ = rdMolAlign.GetAlignmentTransform(mol, mol, prbCid=cid_a, refCid=cid_b, atomMap=atom_map)
        if rmsd > cutoff:
            return True
    return False


def select_models(smiles, mol, energies, cfg, field=None):
    """mol: H-added, with conformers aligned to `energies` (inf = not a candidate).
    Returns [(Chem.Mol single-conformer, energy, kind)]."""
    ref = Chem.MolFromSmiles(smiles)
    ref_stereo = _stereo(ref)
    ids = [c.GetId() for c in mol.GetConformers()]
    order = [j for j in np.argsort(energies) if np.isfinite(energies[j])]
    if not order:
        if field is not None:  # force field ran but produced no finite energies
            return []
        order = list(range(len(ids)))  # no force field (e.g. unsupported atoms): keep raw embeddings
    field = field or "none"  # no force field: raw ETKDG coordinates, flagged so users can filter them
    rings = _ring_atom_sets(mol) if cfg.ring_confs > 1 else []
    picked = []
    for j in order:
        model = Chem.Mol(mol, confId=ids[j])
        if not np.all(np.isfinite(model.GetConformer().GetPositions())):
            continue
        model.GetConformer().SetId(0)
        model.SetProp("force_field", field)
        if not stereo_preserved(ref, model, _ref_stereo=ref_stereo):
            continue
        if picked and not (rings and all(_ring_differs(mol, ids[j], ids[k], rings, cfg.ring_rmsd) for k, _ in picked)):
            continue
        picked.append((j, model))
        if len(picked) >= max(1, cfg.ring_confs if rings else 1):
            break
    e = lambda j: float(energies[j]) if np.isfinite(energies[j]) else None
    return [(m, e(j), "best" if n == 0 else "ring_alt") for n, (j, m) in enumerate(picked)]


def _cpu_minimize(mol, cfg):
    name, props = _field(mol, cfg)
    if name is None:
        return [float("inf")] * mol.GetNumConformers(), None, None, None
    ids = [c.GetId() for c in mol.GetConformers()]
    ff = _ff(mol, props, ids[0])
    if cfg.thorough:
        return [e for _, e in OptimizeMoleculeConfs(mol, ff, numThreads=1, maxIters=cfg.full_steps)], name, props, None
    staged_res = OptimizeMoleculeConfs(mol, ff, numThreads=1, maxIters=cfg.stage_steps)
    staged = [e for _, e in staged_res]
    order = list(np.argsort(staged))
    energies = [float("inf")] * len(staged)
    for j in order[: cfg.keep_top]:
        not_conv, e = staged_res[j]
        if not_conv == 0:
            energies[j] = e
        else:
            ff = _ff(mol, props, ids[j])
            ff.Minimize(maxIts=cfg.full_steps)
            energies[j] = ff.CalcEnergy()
    return energies, name, props, (order[cfg.keep_top:], staged_res)


def _embed_cpu(mol, seed, cfg):
    """Probe with one start before paying for all of them: an impossible
    stereoisomer fails the probes in ~2 s instead of ~23 s for 15 capped starts."""
    for cap in (10, cfg.max_embed_iters):
        p = embed_params(seed, cfg)
        p.maxIterations = cap
        if rdDistGeom.EmbedMultipleConfs(mol, 1, p):
            break
    else:
        return False
    if cfg.starts > 1:
        p = embed_params((seed + 1) & 0x7FFFFFFF, cfg)
        p.clearConfs = False
        rdDistGeom.EmbedMultipleConfs(mol, cfg.starts - 1, p)
    return True


def build_cpu(smiles, seed, cfg=Conf3D()):
    """One variant on CPU. Returns (models, error)."""
    base = Chem.MolFromSmiles(smiles)
    if base is None:
        return [], "unparseable SMILES"
    mol = Chem.AddHs(base)
    if not _embed_cpu(mol, seed, cfg):
        return [], "ETKDG embedding failed within the iteration cap"
    energies, field, props, remaining = _cpu_minimize(mol, cfg)
    models = select_models(smiles, mol, energies, cfg, field)
    if not models and remaining is not None:
        # All keep_top starts drifted in stereo: try remaining starts in staged-energy order.
        ids = [c.GetId() for c in mol.GetConformers()]
        rest_order, staged_res = remaining
        for j in rest_order:
            not_conv, e = staged_res[j]
            if not_conv == 0:
                energies[j] = e
            else:
                ff = _ff(mol, props, ids[j])
                ff.Minimize(maxIts=cfg.full_steps)
                energies[j] = ff.CalcEnergy()
            models = select_models(smiles, mol, energies, cfg, field)
            if models:
                break
    return (models, None) if models else ([], "no conformer preserved the assigned stereochemistry")


def build_gpu_batch(items, cfg=Conf3D(), batch_size=500):
    """items: [(smiles, seed)]. Same algorithm as build_cpu, batched on GPU.
    nvMolKit takes one seed per call (first item's), so coordinates are
    reproducible for a given batch composition, not per variant.
    Returns [(models, error) | None]; None = hand back to the CPU."""
    from nvmolkit.embedMolecules import EmbedMolecules
    from nvmolkit.types import HardwareOptions
    from nvmolkit.mmffOptimization import MMFFOptimizeMoleculesConfs
    from nvmolkit.uffOptimization import UFFOptimizeMoleculesConfs

    mmff = cfg.force_field == "mmff94s"
    field = "MMFF94s" if mmff else "UFF"
    mols, props_map, gpu_idx = [], {}, []
    for idx, (s, _) in enumerate(items):
        base = Chem.MolFromSmiles(s)
        if base is None:
            mols.append(None)
            continue
        m = Chem.AddHs(base)
        fname, props = _field(m, cfg)
        if fname == field and m.GetNumAtoms() <= 256:
            mols.append(m)
            props_map[idx] = props
            gpu_idx.append(idx)
        else:
            mols.append(None)
    if not gpu_idx:
        return [None] * len(items)

    hw = HardwareOptions()
    hw.batchSize = batch_size  # small batches were fastest on an 8 GB laptop GPU
    hw.batchesPerGpu = 1
    gpu_mols = [mols[i] for i in gpu_idx]
    EmbedMolecules(gpu_mols, embed_params(items[gpu_idx[0]][1], cfg), confsPerMolecule=cfg.starts,
                   maxIterations=cfg.max_embed_iters, hardwareOptions=hw)
    ok = [i for i in gpu_idx if mols[i].GetNumConformers() > 0]

    def optimize(ms, iters, cached_props=None):
        if mmff:
            p = cached_props if cached_props is not None else [mmff_props(m) for m in ms]
            return MMFFOptimizeMoleculesConfs(ms, maxIters=iters, properties=p)
        return UFFOptimizeMoleculesConfs(ms, maxIters=iters)

    energies = {}
    if ok:
        first = optimize(
            [mols[i] for i in ok],
            cfg.full_steps if cfg.thorough else cfg.stage_steps,
            cached_props=[props_map[i] for i in ok] if mmff else None,
        )
        if cfg.thorough:
            energies = {i: list(e) for i, e in zip(ok, first)}
        else:
            # Full minimization of each molecule's best keep_top starts, as one batch.
            subs, keep_ids = [], []
            for i, e in zip(ok, first):
                ids = [c.GetId() for c in mols[i].GetConformers()]
                top = list(np.argsort(e)[: cfg.keep_top])
                sub = Chem.Mol(mols[i])
                sub.RemoveAllConformers()
                for j in top:
                    sub.AddConformer(mols[i].GetConformer(ids[j]), assignId=True)
                subs.append(sub)
                keep_ids.append(top)
            second = optimize(subs, cfg.full_steps)
            for i, sub, top, e2 in zip(ok, subs, keep_ids, second):
                full = [float("inf")] * mols[i].GetNumConformers()
                ids = [c.GetId() for c in mols[i].GetConformers()]
                for slot, (j, conf) in enumerate(zip(top, sub.GetConformers())):
                    mols[i].GetConformer(ids[j]).SetPositions(conf.GetPositions())
                    full[j] = float(e2[slot])
                energies[i] = full
    out = []
    for i, (smiles, _) in enumerate(items):
        if i not in energies:
            out.append(None)  # unsupported or 0 conformers: let the CPU path try (and report) it
            continue
        models = select_models(smiles, mols[i], energies[i], cfg, field)
        out.append((models, None) if models else None)
    return out
