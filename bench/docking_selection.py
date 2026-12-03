"""Exploratory docking selection diagnostics; no pass criterion.

Use the completed ACO results and the manifest's full complex denominator, with
seeds 1-5 unless specified. Each record is the top docked pose of one prepared
model. The winner has the lowest finite score; exact ties use the first record
in results order, as dockval.report does. Missing scores and RMSDs are failures.
Oracle success means any scored model's top pose succeeds. The primary RMSD is
stereo-gated; rmsd_any is a separately labelled ungated sensitivity. Cutoffs
are <=2 A and <3 A. Seeds are averaged within complexes; 95% percentile
intervals resample whole complexes (10,000 draws, seed 0).

A model is flagged if any Durrant SMARTS has more unique substructure matches
than in its named input. Counts improve on artifacts.py's label subtraction,
but do not track atom-mapped occurrences; compensating loss and gain can hide an
introduced occurrence. Sanitization failures stop analysis rather than becoming
unflagged. Steal opportunities contain a scored flagged model and a scored,
unflagged stereo-consistent <=2 A pose. A steal has a flagged unsuccessful
winner with RMSD >2 A; score gap is qualifying unflagged score minus winner score. These are
observational associations, not proof of incorrect chemistry or causation.

usage: python bench/docking_selection.py WORKDIR [--out JSON] [--seeds 1,2,3,4,5]
"""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

import provenance
from artifacts import LABEL
from ligmint.chem import DURRANT_SMARTS

RDLogger.DisableLog('rdApp.*')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def finite(x):
    return x is not None and math.isfinite(x)


def success(row, field, threshold):
    x = row.get(field) if row else None
    return finite(x) and (x <= 2.0 if threshold == 'le2' else x < 3.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--seeds', default='1,2,3,4,5')
    a = ap.parse_args()
    provenance.log_header()
    work, seeds = a.work, a.seeds.split(',')
    paths = [work / x for x in ('results_aco.json', 'summary_aco.json', 'manifest.json', 'inputs.smi')]
    if not all(p.is_file() for p in paths):
        raise SystemExit('Completed results, summary, manifest and inputs are required; do not analyze partial caches')
    hashes = {str(p): digest(p) for p in paths}
    results, summary, manifest = (json.loads(p.read_text()) for p in paths[:3])
    cids, methods = sorted(manifest), list(summary)
    if not cids or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Empty manifest or duplicate/empty seeds')
    queries = [(LABEL[s], Chem.MolFromSmarts(s)) for s in DURRANT_SMARTS]
    if any(q is None for _, q in queries):
        raise ValueError('Invalid Durrant SMARTS')
    def counts(mol):
        return {label: len(mol.GetSubstructMatches(q, uniquify=True, maxMatches=1000000)) for label, q in queries}
    inputs = {}
    for line in paths[3].read_text().splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[1] in inputs:
            raise ValueError('Invalid or duplicate input name: ' + line)
        mol = Chem.MolFromSmiles(parts[0])
        if mol is None:
            raise ValueError('Invalid input: ' + parts[1])
        inputs[parts[1]] = counts(mol)
    if set(inputs) != set(cids):
        raise ValueError('Input names differ from manifest')
    flags, model_counts, audit = {}, defaultdict(Counter), {}
    for method in methods:
        path = work / (method + '.sdf')
        hashes[str(path)] = digest(path)
        skipped, label_only, count_only = 0, 0, 0
        for idx, mol in enumerate(Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)):
            if mol is None or not mol.HasProp('_Name') or mol.GetProp('_Name') not in manifest:
                skipped += 1
                continue
            cid = mol.GetProp('_Name')
            try:
                Chem.SanitizeMol(mol)
                mc = counts(mol)
            except Exception as exc:
                raise ValueError(f'Cannot sanitize/match {method} index {idx} {cid}: {exc}') from exc
            introduced = [lab for lab in mc if mc[lab] > inputs[cid][lab]]
            old = [lab for lab in mc if mc[lab] and not inputs[cid][lab]]
            count_only += bool(introduced and not old)
            label_only += bool(old and not introduced)
            flags[(method, idx)] = {'cid': cid, 'flagged': bool(introduced), 'patterns': introduced,
                                    'input_counts': {x: inputs[cid][x] for x in introduced},
                                    'model_counts': {x: mc[x] for x in introduced}}
            model_counts[method][cid] += 1
        audit[method] = {'models': sum(model_counts[method].values()), 'skipped_sdf_records': skipped,
                         'count_only_flags_vs_label_subtraction': count_only, 'label_only_flags': label_only}
    grouped, keys = defaultdict(list), set()
    for r in results['docked']:
        k = (r['method'], r['idx'], r['cid'], r['seed'])
        if k in keys or r['method'] not in methods or r['cid'] not in manifest or r['seed'] not in seeds:
            raise ValueError(f'Duplicate or unexpected docking record: {k}')
        keys.add(k)
        model = flags.get((r['method'], r['idx']))
        if model is None or model['cid'] != r['cid']:
            raise ValueError(f'SDF join mismatch: {k}')
        grouped[(r['method'], r['cid'], r['seed'])].append(r)
    # Each prepared model is expected to produce one record per seed, including failures.
    if len(keys) != len(flags) * len(seeds):
        raise ValueError(f'Incomplete docking records: {len(keys)} vs {len(flags) * len(seeds)} expected')
    rng = np.random.default_rng(0)
    draws = rng.integers(len(cids), size=(10000, len(cids)))
    def interval(numer, denom=None):
        n = np.asarray(numer, dtype=float)
        d = np.ones(len(cids)) if denom is None else np.asarray(denom, dtype=float)
        total = d.sum()
        bs_n, bs_d = n[draws].sum(axis=1), d[draws].sum(axis=1)
        valid = bs_d > 0
        return {'numerator': float(n.sum()), 'denominator': float(total),
                'complex_seed_numerator': float(n.sum() * len(seeds)),
                'complex_seed_denominator': float(total * len(seeds)),
                'estimate': float(n.sum() / total) if total else None,
                'ci95': np.percentile(bs_n[valid] / bs_d[valid], [2.5, 97.5]).tolist() if valid.any() else None,
                'bootstrap_valid': int(valid.sum())}
    out = {'workdir': str(work), 'hashes_sha256': hashes, 'seeds': seeds, 'complexes': len(cids),
           'bootstrap': {'resamples': 10000, 'seed': 0, 'unit': 'complex'}, 'audit': audit,
           'models': [dict(method=m, idx=i, **v) for (m, i), v in flags.items()],
           'methods': {}, 'paired_ligmint_minus_gypsum': {}}
    matrices = {}
    for method in methods:
        rows = []
        for cid in cids:
            for seed in seeds:
                rs = grouped[(method, cid, seed)]
                scored = [r for r in rs if finite(r['score'])]
                best = min(scored, key=lambda r: r['score']) if scored else None
                flagged = bool(best and flags[(method, best['idx'])]['flagged'])
                eligible = [r for r in scored if not flags[(method, r['idx'])]['flagged'] and success(r, 'rmsd', 'le2')]
                opportunity = bool(eligible and any(flags[(method, r['idx'])]['flagged'] for r in scored))
                steal = bool(opportunity and flagged and best.get('rmsd') is not None and best['rmsd'] > 2.0)
                row = {'cid': cid, 'seed': seed, 'models': model_counts[method][cid],
                       'no_score_records': len(rs) - len(scored), 'winner_idx': best['idx'] if best else None,
                       'winner_group': 'flagged' if flagged else 'unflagged' if best else 'no_score',
                       'winner_tied': bool(best and sum(r['score'] == best['score'] for r in scored) > 1),
                       'opportunity': opportunity, 'steal': steal,
                       'steal_gap': min(r['score'] for r in eligible) - best['score'] if steal else None}
                for field in ('rmsd', 'rmsd_any'):
                    for threshold in ('le2', 'lt3'):
                        top = success(best, field, threshold)
                        oracle = any(success(r, field, threshold) for r in scored)
                        row[f'{field}_{threshold}_top'] = top
                        row[f'{field}_{threshold}_oracle'] = oracle
                        row[f'{field}_{threshold}_category'] = 'top_succeeds' if top else 'available_top_fails' if oracle else 'no_successful_model'
                rows.append(row)
        def vector(predicate):
            return np.array([sum(predicate(r) for r in rows[i:i+len(seeds)]) / len(seeds) for i in range(0, len(rows), len(seeds))])
        def metric(predicate, denominator=None):
            return interval(vector(predicate), vector(denominator) if denominator else None)
        result = {'complex_seeds': len(rows), 'rows': rows, 'no_score_records': sum(r['no_score_records'] for r in rows),
                  'winner_ties': sum(r['winner_tied'] for r in rows), 'a3': {}, 'endpoints': {}, 'model_count_bins': {}}
        for group in ('flagged', 'unflagged', 'no_score'):
            belongs = lambda r, g=group: r['winner_group'] == g
            result['a3'][group + '_winner_fraction'] = metric(belongs)
            result['a3'][group + '_winner_success'] = metric(lambda r, g=group: r['winner_group'] == g and r['rmsd_le2_top'], belongs)
        fn = vector(lambda r: r['winner_group'] == 'flagged' and r['rmsd_le2_top'])
        fd = vector(lambda r: r['winner_group'] == 'flagged')
        un = vector(lambda r: r['winner_group'] == 'unflagged' and r['rmsd_le2_top'])
        ud = vector(lambda r: r['winner_group'] == 'unflagged')
        bf, bu = fd[draws].sum(axis=1), ud[draws].sum(axis=1)
        valid = (bf > 0) & (bu > 0)
        delta = fn[draws][valid].sum(axis=1) / bf[valid] - un[draws][valid].sum(axis=1) / bu[valid]
        result['a3']['flagged_minus_unflagged_success'] = {
            'estimate': float(fn.sum() / fd.sum() - un.sum() / ud.sum()) if fd.sum() and ud.sum() else None,
            'ci95': np.percentile(delta, [2.5, 97.5]).tolist() if valid.any() else None,
            'bootstrap_valid': int(valid.sum())}
        result['a3']['opportunity_fraction'] = metric(lambda r: r['opportunity'])
        result['a3']['steal_fraction_all'] = metric(lambda r: r['steal'])
        result['a3']['steal_fraction_opportunities'] = metric(lambda r: r['steal'], lambda r: r['opportunity'])
        result['a3']['steal_score_gaps'] = [r['steal_gap'] for r in rows if r['steal']]
        for field in ('rmsd', 'rmsd_any'):
            for threshold in ('le2', 'lt3'):
                prefix = f'{field}_{threshold}'
                for kind in ('top', 'oracle'):
                    key = f'{prefix}_{kind}'
                    matrices[(method, key)] = vector(lambda r, k=key: r[k])
                    result['endpoints'][key] = interval(matrices[(method, key)])
                for category in ('no_successful_model', 'available_top_fails', 'top_succeeds'):
                    key = f'{prefix}_{category}'
                    matrices[(method, key)] = vector(lambda r, p=prefix, c=category: r[p + '_category'] == c)
                    result['endpoints'][key] = interval(matrices[(method, key)])
        for label, low, high in [('0', 0, 0), ('1', 1, 1), ('2-5', 2, 5), ('6-10', 6, 10), ('11+', 11, float('inf'))]:
            belongs = lambda r, lo=low, hi=high: lo <= r['models'] <= hi
            result['model_count_bins'][label] = {cat: metric(lambda r, c=cat: belongs(r) and r['rmsd_le2_category'] == c, belongs) for cat in ('no_successful_model', 'available_top_fails', 'top_succeeds')}
        observed = result['endpoints']['rmsd_le2_oracle']['estimate']
        expected = summary[method]['any_model']
        if observed != expected and not math.isclose(observed, expected, abs_tol=1e-15):
            raise ValueError(f'Oracle does not reconcile for {method}: {observed} != {expected}')
        result['reconciliation'] = {'calculated': observed, 'dockval_any_model': expected, 'difference': observed - expected}
        out['methods'][method] = result
        print(f"{method}: model audit {json.dumps(audit[method])}; no-score records {result['no_score_records']}; ties {result['winner_ties']}; oracle reconciliation {observed:.12f} vs {expected:.12f}")
        for name, val in result['a3'].items():
            if name != 'steal_score_gaps': print('  A3', name, json.dumps(val))
        print('  steal gaps:', json.dumps(result['a3']['steal_score_gaps']))
        for name, val in result['endpoints'].items(): print(' ', name, json.dumps(val))
        print('  model-count bins:', json.dumps(result['model_count_bins']))
    if 'ligmint' in methods and 'gypsum' in methods:
        for method, key in matrices:
            if method != 'ligmint': continue
            diff = matrices[('ligmint', key)] - matrices[('gypsum', key)]
            out['paired_ligmint_minus_gypsum'][key] = interval(diff)
            print('paired ligmint - gypsum', key, json.dumps(out['paired_ligmint_minus_gypsum'][key]))
    # Reject inputs that changed during analysis, including an in-progress writer.
    for path, sha in hashes.items():
        if digest(path) != sha: raise ValueError(f'Input changed during analysis: {path}')
    target = a.out or Path('bench/results') / f'docking_selection_{work.name}.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    print('Wrote', target)


if __name__ == '__main__':
    main()
