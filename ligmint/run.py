"""Streaming scheduler: CPU process pool + optional GPU worker process.

Variants wait in one cost-sorted pool. CPU workers take the most expensive
first (longest-processing-time scheduling: the slow tail starts early instead
of idling cores at the end); the GPU worker takes batches of the cheapest,
which pack well. Inputs are read in windows so memory stays bounded, and
models are written in input order.
"""

import multiprocessing as mp
import os
import re
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field

from rdkit import Chem, RDLogger

from ligmint import chem, conf, pka_unipka

RDLogger.DisableLog("rdApp.*")

_LINEAGE_RE = re.compile(r"\d+")
_PROVENANCE_KEYS = frozenset({
    "_Name", "SMILES", "input_smiles", "lineage", "model", "backend",
    "seed", "force_field", "energy", "stereo_undefined", "stereo_coverage",
})


def _available_cpus():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return mp.cpu_count()


@dataclass
class RunConfig:
    chemistry: chem.Options = field(default_factory=chem.Options)
    three_d: conf.Conf3D = field(default_factory=conf.Conf3D)
    procs: int = 0  # 0 = all cores (minus GPU feeder cores when the GPU is used)
    gpu: str = "auto"  # auto | on | off
    gpu_batch_variants: int = 256
    window: int = 4000  # variants held in memory at once
    protomers_from: str = ""  # ligmint-protomers cache (Uni-pKa microstates) instead of the pKa model
    protomers_fallback: bool = False  # use --pka-model for inputs the cache does not cover
    two_d_chunk: int = 64

    def __post_init__(self):
        if not isinstance(self.procs, int) or isinstance(self.procs, bool) or self.procs < 0:
            raise ValueError(f"procs must be an integer >= 0, got {self.procs!r}")
        if self.gpu not in ("auto", "on", "off"):
            raise ValueError(f"unsupported gpu mode: {self.gpu!r}")
        for name in ("gpu_batch_variants", "window", "two_d_chunk"):
            val = getattr(self, name)
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {val!r}")


def read_inputs(path):
    """Yield (index, name, smiles, props) from .smi/.smiles/.txt or .sdf."""
    if path.lower().endswith(".sdf"):
        with open(path, "rb") as fh:
            for i, m in enumerate(Chem.ForwardSDMolSupplier(fh)):
                if m is None:
                    yield i, f"record{i}", None, {}
                    continue
                name = m.GetProp("_Name") if m.HasProp("_Name") and m.GetProp("_Name") else f"mol{i}"
                props = {k: m.GetProp(k) for k in m.GetPropNames()}
                yield i, name, Chem.MolToSmiles(m), props
        return
    with open(path) as f:
        i = 0
        for line in f:
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            yield i, parts[1] if len(parts) > 1 else f"mol{i}", parts[0], {}
            i += 1


def _two_d(batch, opts, cache, require_cache):
    out = []
    for i, name, smi in batch:
        if smi is None:
            out.append((i, ([], "unreadable SDF record")))
            continue
        try:
            states = cache.get(chem.cache_key(smi)) if cache or require_cache else None
            if require_cache and not states:  # missing entry, or one the cache marks as failed
                out.append((i, ([], "no usable entry in the protomer cache; rerun ligmint-protomers "
                                    "for this input or pass --protomers-fallback")))
                continue
            variants, err = chem.prepare_2d(i, name, smi, opts, states)
            costed = [(_cost(v), v) for v in variants]
            out.append((i, (costed, err)))
        except Exception as exc:
            out.append((i, ([], f"2D error: {exc}")))
    return out


def _cpu_task(variant, cfg):
    models, err = conf.build_cpu(variant.smiles, variant.seed, cfg)
    packed = [(m, e, k, m.GetProp("force_field") if m.HasProp("force_field") else "none", "cpu")
              for m, e, k in models]
    return variant, packed, err


def _gpu_task(costed_variants, cfg):
    res = conf.build_gpu_batch([(v.smiles, v.seed) for _, v in costed_variants], cfg)
    packed = []
    for item in res:
        if item is None:
            packed.append(None)
        else:
            models, err = item
            packed.append(([(m, e, k, m.GetProp("force_field") if m.HasProp("force_field") else "none", "gpu")
                            for m, e, k in models], err))
    return costed_variants, packed


def _gpu_ok():
    try:
        import nvmolkit.embedMolecules  # noqa: F401
        import subprocess

        return subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0
    except Exception:
        return False


def _cost(v):
    mol = Chem.MolFromSmiles(v.smiles)
    return Chem.AddHs(mol).GetNumAtoms() ** 2 if mol is not None else 0


def _tsv_field(val):
    return str(val).replace("\t", " ").replace("\r", " ").replace("\n", " ")


class _Writer:
    """Writes each input's models once it and every earlier input are done."""

    def __init__(self, out_path, failed_path):
        self.sdf = Chem.SDWriter(out_path)
        self.failed = open(failed_path, "w")
        self.failed.write("index\tname\tinput_smiles\tvariant_smiles\treason\n")
        self.pending, self.done, self.props, self.failures = {}, {}, {}, {}
        self.next, self.models, self.inputs_ok, self.truncated = 0, 0, 0, 0

    def expect(self, index, n, props):
        self.pending[index] = n
        self.done[index] = []
        self.props[index] = props
        self.failures[index] = []

    def add(self, index, item):
        self.done[index].append(item)
        self.pending[index] -= 1

    def fail(self, index, name, smi, variant_smi, reason):
        row = "\t".join((_tsv_field(index), _tsv_field(name), _tsv_field(smi or ""),
                         _tsv_field(variant_smi), _tsv_field(reason))) + "\n"
        if index in self.failures:
            self.failures[index].append((variant_smi, reason, row))
        else:
            self.failed.write(row)

    def flush(self):
        while self.next in self.pending and self.pending[self.next] == 0:
            i = self.next
            for _, _, row in sorted(self.failures.pop(i, [])):
                self.failed.write(row)
            items = sorted(
                self.done.pop(i),
                key=lambda it: (tuple(int(x) for x in _LINEAGE_RE.findall(it[0].lineage)), it[0].smiles),
            )
            in_props = self.props.pop(i, {})
            for v, models in items:
                for n, (m, energy, kind, field_name, backend) in enumerate(models):
                    for k, val in in_props.items():
                        if k not in _PROVENANCE_KEYS:
                            m.SetProp(k, val)
                    m.SetProp("_Name", v.name)
                    m.SetProp("SMILES", v.smiles)
                    m.SetProp("input_smiles", v.input_smiles)
                    m.SetProp("lineage", v.lineage)
                    m.SetProp("model", f"{kind}{n}" if n else kind)
                    m.SetProp("force_field", field_name)
                    m.SetProp("backend", backend)
                    m.SetProp("seed", str(v.seed))
                    if v.stereo_undefined:
                        # so nobody reads an enumerated guess as an asserted structure
                        m.SetIntProp("stereo_undefined", v.stereo_undefined)
                        if v.stereo_total >= 0 and v.stereo_emitted >= v.stereo_total:
                            cov = "complete"
                        elif v.stereo_total < 0:
                            cov = f"truncated ({v.stereo_emitted} of 2^{v.stereo_undefined} stereoisomers)"
                        else:
                            cov = f"truncated ({v.stereo_emitted} of {v.stereo_total} stereoisomers)"
                        m.SetProp("stereo_coverage", cov)
                    if energy is not None:
                        m.SetDoubleProp("energy", round(energy, 3))  # kcal/mol, in the force_field property's force field
                    else:
                        m.SetProp("energy", "unavailable")
                    self.sdf.write(m)
                    self.models += 1
            self.inputs_ok += any(models for _, models in items)
            self.truncated += any(
                v.stereo_undefined > 0 and (v.stereo_total < 0 or v.stereo_emitted < v.stereo_total)
                for v, models in items if models
            )
            del self.pending[i]
            self.next += 1

    def close(self):
        self.flush()
        self.sdf.close()
        self.failed.close()


def _same_path(a, b):
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    try:
        return os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b)
    except OSError:
        return False


def run(input_path, out_path, cfg=None, log=sys.stderr):
    """Prepare every input; returns a summary dict."""
    cfg = RunConfig() if cfg is None else cfg
    t0 = time.perf_counter()
    failed_path = os.path.splitext(out_path)[0] + "_failed.tsv"
    if _same_path(input_path, out_path) or _same_path(input_path, failed_path):
        raise ValueError("output or failure log path collides with input path")
    use_gpu = cfg.gpu == "on" or (cfg.gpu == "auto" and _gpu_ok())
    if cfg.gpu == "on" and not _gpu_ok():
        raise RuntimeError("--gpu on, but nvMolKit or an NVIDIA GPU is not available")
    n_cpu = cfg.procs or max(1, _available_cpus() - (4 if use_gpu else 0))
    protomer_cache = pka_unipka.load_cache(cfg.protomers_from) if cfg.protomers_from else {}
    if cfg.protomers_from:
        failed = sum(v is None for v in protomer_cache.values())
        print(f"protomer cache: {len(protomer_cache) - failed} inputs from {cfg.protomers_from}"
              + (f", {failed} recorded as failed" if failed else "")
              + (" (uncached inputs fall back to --pka-model)" if cfg.protomers_fallback else ""), file=log)
    writer = _Writer(out_path, failed_path)
    inputs = read_inputs(input_path)
    exhausted = False
    queue = deque()  # (cost, Variant) sorted by cost, most expensive first
    cpu_only = deque()  # variants returned by GPU (unsupported or failed): CPU only, never re-queued to GPU
    names = {}  # index -> (name, smiles) for failure reports
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")  # one BLAS thread per worker; 16 workers x 16 threads thrash
    ctx = mp.get_context("spawn")  # nvMolKit/CUDA and RDKit are not fork-safe together
    cpu = ProcessPoolExecutor(n_cpu, mp_context=ctx)
    gpu = ProcessPoolExecutor(1, mp_context=ctx) if use_gpu else None
    cpu_busy, gpu_busy, gpu_take, two_d = {}, None, [], set()
    n_inputs = n_variants = 0
    last_log = t0

    def cpu_submit(v):
        cpu_busy[cpu.submit(_cpu_task, v, cfg.three_d)] = v

    try:
        while True:
            # Keep the 2D stage ahead of the 3D stage, within the memory window.
            in_flight_variants = len(queue) + len(cpu_only) + len(cpu_busy) + len(gpu_take)
            unwritten_inputs = n_inputs - writer.next
            while (not exhausted and len(two_d) < 2
                   and in_flight_variants < cfg.window and unwritten_inputs < cfg.window):
                batch = []
                for _ in range(cfg.two_d_chunk):
                    item = next(inputs, None)
                    if item is None:
                        exhausted = True
                        break
                    idx, name, smi, props = item
                    batch.append((idx, name, smi))
                    names[idx] = (name, smi or "")
                    writer.expect(idx, 1, props)  # placeholder until 2D reports
                    n_inputs += 1
                    unwritten_inputs += 1
                if batch:
                    chunk_cache = {}  # only this chunk's entries travel to the worker
                    if protomer_cache:
                        for _, _, smi in batch:
                            if smi is not None:
                                try:
                                    key = chem.cache_key(smi)
                                except Exception:
                                    continue
                                if key in protomer_cache:
                                    chunk_cache[key] = protomer_cache[key]
                    two_d.add(cpu.submit(_two_d, batch, cfg.chemistry, chunk_cache,
                                         bool(cfg.protomers_from) and not cfg.protomers_fallback))
            # GPU takes the cheapest variants in batches.
            if gpu is not None and gpu_busy is None and queue and (len(queue) >= cfg.gpu_batch_variants or exhausted):
                take = []
                while queue and len(take) < cfg.gpu_batch_variants:
                    take.append(queue.pop())
                if take:
                    gpu_busy, gpu_take = gpu.submit(_gpu_task, take, cfg.three_d), take
            # CPU takes fallbacks and the most expensive variants; few in flight so the order holds.
            while (cpu_only or queue) and len(cpu_busy) < 2 * n_cpu:
                _, v = cpu_only.popleft() if cpu_only else queue.popleft()
                cpu_submit(v)
            pending = set(cpu_busy) | two_d | ({gpu_busy} if gpu_busy else set())
            if not pending:
                if exhausted and not queue and not cpu_only:
                    break
                continue
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            new = []
            for fut in done:
                if fut in two_d:
                    two_d.discard(fut)
                    for i, (costed, err) in fut.result():
                        writer.pending[i] = len(costed)
                        if err:
                            writer.fail(i, *names[i], "", err)
                        new.extend(costed)
                        n_variants += len(costed)
                elif fut is gpu_busy:
                    gpu_busy = None
                    batch_taken = gpu_take
                    gpu_take = []
                    try:
                        costed_variants, results = fut.result()
                    except BrokenProcessPool as exc:  # GPU worker died: disable GPU and finish on CPU
                        print(f"GPU worker exited ({exc}); disabling GPU and falling back to CPU", file=log)
                        gpu.shutdown(cancel_futures=True)
                        gpu = None
                        costed_variants, results = batch_taken, [None] * len(batch_taken)
                    except Exception as exc:  # whole batch failed: CPU redoes it
                        print(f"GPU batch failed ({exc}); falling back to CPU", file=log)
                        costed_variants, results = batch_taken, [None] * len(batch_taken)
                    for cv, res in zip(costed_variants, results):
                        if res is None:
                            cpu_only.append(cv)
                        else:
                            writer.add(cv[1].input_index, (cv[1], res[0]))
                else:
                    v = cpu_busy.pop(fut)
                    try:
                        v, models, err = fut.result()
                    except Exception as exc:
                        models, err = [], f"worker error: {exc}"
                    if err:
                        writer.fail(v.input_index, v.name, v.input_smiles, v.smiles, err)
                    writer.add(v.input_index, (v, models))
            if new:
                merged = list(queue) + new
                merged.sort(key=lambda cv: cv[0], reverse=True)
                queue = deque(merged)
            old_next = writer.next
            writer.flush()
            for i in range(old_next, writer.next):
                names.pop(i, None)
            now = time.perf_counter()
            if now - last_log > 10:
                print(f"  {writer.next}/{n_inputs}{'' if exhausted else '+'} inputs written, "
                      f"{writer.models} models, {writer.next / (now - t0):.1f} inputs/s", file=log, flush=True)
                last_log = now
    finally:
        cpu.shutdown(cancel_futures=True)
        if gpu is not None:
            gpu.shutdown(cancel_futures=True)
        writer.close()
    wall = max(time.perf_counter() - t0, 1e-9)
    summary = {"inputs": n_inputs, "inputs_with_models": writer.inputs_ok, "variants": n_variants,
               "inputs_with_truncated_stereo": writer.truncated,
               "models": writer.models, "seconds": round(wall, 1), "inputs_per_s": round(n_inputs / wall, 2),
               "cpu_workers": n_cpu, "gpu": use_gpu, "failed_log": failed_path}
    print(f"done: {summary}", file=log)
    return summary
