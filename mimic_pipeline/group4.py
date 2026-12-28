"""Independent Step 2 retrieval and local reporting for group 4."""
import json

import numpy as np
import pandas as pd
import torch

from .common import Runtime, load_cache, output, results, sha256, write_json
from .retrieval_report import render
from .metric import load_head, ranks, run_dir
from .prompt_ensemble import transform_cache
from .retrieval import group_masks, group_metrics

METRICS = ['R@1', 'R@5', 'R@10', 'mAP']
DIRECTIONS = ('I2T', 'T2I')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rank_top5(matrix):
    """Same-study rank and stable full-library top five, including tied scores."""
    rank = ranks(matrix)
    top = np.argsort(-matrix, axis=1, kind='stable')[:, :5]
    return rank, top, np.take_along_axis(matrix, top, axis=1)


def historical(root, ids, v, t):
    files = ['features.npz', 'candidate_order.csv', 'query_ranks.csv']
    if not all((root / f).exists() for f in files):
        return None
    np.testing.assert_array_equal(pd.read_csv(root/'candidate_order.csv').candidate_id, ids)
    with np.load(root/'features.npz') as z:
        np.testing.assert_array_equal(z['study_id'], ids)
        np.testing.assert_allclose(z['image_feature'], v, atol=1e-6)
        np.testing.assert_allclose(z['text_feature'], t, atol=1e-6)
    return pd.read_csv(root/'query_ranks.csv')


def audit(c, split, cache, masks):
    base = results(c, 'evaluation', split)
    ids = cache['study_id']
    n = len(ids)
    if len(set(ids)) != n or len(set(cache['patient_id'])) != n or n != c['data']['split_counts'][split]:
        raise ValueError('Expected one query per patient in the complete split')
    config_hash = sha256(c['_config_path'])
    models, tables, queries, timings, scores = {}, [], [], [], {}
    for method in c['methods']:
        for seed in ([None] if method == 'R0' else c['training']['seeds']):
            folder = 'frozen' if seed is None else f'seed_{seed}'
            if seed is not None:
                path = run_dir(c, method, seed) / 'model.pt'
                state = torch.load(path, map_location='cpu', weights_only=True)
                if state['config_sha256'] != config_hash:
                    raise ValueError(f'Config mismatch: {path}')
                models[f'{method}/{folder}'] = sha256(path)
            head = load_head(c, method, seed, 'cpu')
            for p in (1, 5):
                root = base / method / folder / f'prompts_{p}'
                key = dict(method=method, seed=seed, prompts=p, split=split)
                with Runtime() as timer:
                    v, t = transform_cache(cache, head, 'cpu', p)
                    sim = v @ t.T
                    matches = [rank_top5(x) for x in (sim, sim.T)]
                timings.append(dict(**key, seconds=timer.elapsed_seconds, device='cpu'))
                if p == 1:
                    original = v
                else:
                    np.testing.assert_array_equal(v, original)
                q = historical(root, ids, v, t)
                if q is not None and len(q) != 2*n:
                    raise ValueError(f'Incomplete queries: {root}')
                by_direction = []
                for direction, matrix, (rank, top, values) in zip(DIRECTIONS, (sim, sim.T), matches):
                    part = pd.DataFrame(dict(direction=direction, query_id=ids, correct_id=ids,
                                            candidate_id=ids[top[:,0]], rank=rank, AP=1/rank,
                                            correct_similarity=matrix.diagonal(), top1_similarity=values[:,0]))
                    if q is not None:
                        part = q[q.direction == direction].copy()
                        for col in ['query_id','correct_id']:
                            np.testing.assert_array_equal(part[col], ids)
                    for k in range(5):
                        part[f'top{k+1}_id'] = ids[top[:,k]]
                        part[f'top{k+1}_score'] = values[:,k].astype(float)
                    part['history_checked'] = q is not None
                    part['negative_mean'] = (matrix.sum(1, dtype=float)-matrix.diagonal())/(n-1)
                    old = part['rank'].to_numpy()
                    truth = matrix.diagonal()[:, None]
                    if np.any((old < 1+(matrix > truth+1e-6).sum(1)) |
                              (old > (matrix >= truth-1e-6).sum(1))):
                        raise ValueError(f'Ranking outside numerical tolerance: {root}')
                    np.testing.assert_allclose(part.AP, 1/old)
                    locations = pd.Index(ids).get_indexer(part.candidate_id)
                    if (locations < 0).any():
                        raise ValueError('Unknown top candidate')
                    np.testing.assert_allclose(matrix[np.arange(n), locations], matrix.max(1), atol=1e-6)
                    np.testing.assert_allclose(part.correct_similarity, matrix.diagonal(), atol=1e-6)
                    np.testing.assert_allclose(part.top1_similarity, matrix.max(1), atol=1e-6)
                    tables.extend(group_metrics(rank, masks, direction=direction, **key))
                    queries.append(part.assign(**key, patient_id=cache['patient_id'],
                        source_rank=old, source_top1=part.candidate_id, candidate_id=ids[top[:,0]],
                        rank=rank, AP=1/rank, correct_similarity=matrix.diagonal(), top1_similarity=matrix.max(1),
                        high_frequency=masks['high_frequency'], low_frequency=masks['low_frequency']))
                    by_direction.append(rank)
                scores.setdefault((method, p), []).append(by_direction)
    return (pd.DataFrame(tables), pd.concat(queries, ignore_index=True),
            pd.DataFrame(timings), scores, models)


def paired(scores, masks, iterations, seed):
    # Collapse matched seeds and directions before sampling patient indices.
    draws = np.random.default_rng(seed).integers(len(masks['all']), size=(iterations, len(masks['all'])))
    rows = []

    def summarize(h, name, metric, group, point, samples):
        lo, hi = np.nanquantile(samples, [.025, .975])
        rows.append(dict(hypothesis=h, comparison=name, metric=metric, group=group,
                         delta=point, lower_95=lo, upper_95=hi, valid_draws=np.isfinite(samples).sum()))

    for metric, fn in [('R@5', lambda r: r <= 5), ('mAP', lambda r: 1/r)]:
        x = {k: fn(np.array(v)).mean((0, 1)) for k, v in scores.items()}
        comparisons = [('H1', 'B', 'A'), ('H1', 'D', 'C'), ('H2', 'C', 'A'), ('H2', 'D', 'B')]
        comparisons += [('H3', m, m) for m, p in x if p == 1]
        for h, a, b in comparisons:
            name = f'{a} 5-1' if h == 'H3' else f'{a}-{b}'
            diff = x[a, 5 if h == 'H3' else 1] - x[b, 1]
            effects = []
            for group in ['all', 'high_frequency', 'low_frequency']:
                keep = masks[group]
                count = keep[draws].sum(1)
                sample = (diff*keep)[draws].sum(1) / np.where(count, count, np.nan)
                point = diff[keep].mean()
                summarize(h, name, metric, group, point, sample)
                effects.append((point, sample))
            if h == 'H1':
                high, low = effects[1:]
                summarize(h, name, metric, 'high-low', high[0]-low[0], high[1]-low[1])
    return pd.DataFrame(rows)


def generate(c, split):
    cache = load_cache(c, split)
    masks = group_masks(c, cache)
    metrics, queries, times, scores, models = audit(c, split, cache, masks)
    dest = results(c).parent / 'Step2' / split
    dest.mkdir(parents=True, exist_ok=True)
    keys = ['method', 'prompts', 'direction', 'group', 'queries']
    summary = metrics.groupby(keys, sort=False)[METRICS].agg(['mean', 'std'])
    summary.columns = ['_'.join(k) for k in summary.columns]
    summary = summary.reset_index()
    pd.DataFrame({'position': np.arange(1, len(cache['study_id'])+1),
                  'candidate_id': cache['study_id']}).to_csv(dest/'candidate_order.csv', index=False)
    effects = paired(scores, masks, c['evaluation']['bootstrap_iterations'], c['seed'])
    changes = queries[(queries['rank'] != queries.source_rank) | (queries.candidate_id != queries.source_top1)]
    changes.to_csv(dest/'ranking_changes.csv', index=False)
    for name, df in [('metrics', metrics), ('summary', summary), ('query_ranks', queries),
                     ('runtime', times), ('paired', effects)]:
        df.to_csv(dest/f'{name}.csv', index=False)
    columns = ['method','seed','prompts','direction','query_id','rank','correct_similarity']
    columns.extend(f'top{k}_{field}' for k in range(1,6) for field in ('id','score'))
    queries[columns].to_csv(dest/'top5.csv', index=False)
    write_json(dest/'audit.json', dict(split=split, config=sha256(c['_config_path']),
               train=sha256(output(c,'features/train.npz')), cache=sha256(output(c,f'features/{split}.npz')),
               models=models, runs=len(times), rankings=len(queries), historical_queries=int(queries.history_checked.sum())))
    render(c, split, dest, cache, queries, summary, effects, times)
    print(dest, flush=True)
