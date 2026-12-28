"""Group 5 fixed-validation geometry and paired retrieval analysis."""
import json
import time

import numpy as np
import pandas as pd
import torch

from .common import ROOT, LABELS, Runtime, load_cache, output, results, sha256, write_json
from .geometry import space_statistics
from .metric import load_head, run_dir
from .prompt_ensemble import transform_cache
from .retrieval import group_masks, group_metrics

ACTIVE = dict(R0='base', A='ordinary', B='ordinary', C='shared', D='shared')
RUN = ['method', 'training_seed', 'prompts']
SETTING = ['method', 'branch', 'prompts']
CLASS = ['modality', 'group_type', 'group']
DISTANCES = ['within_cosine_distance', 'between_cosine_distance', 'within_between_ratio',
             'mean_distance_to_all_others', 'mean_paired_cosine_distance']
RECALL = ['R@1', 'R@5', 'R@10', 'mAP']
BIDIR = ['bidir_R@5', 'bidir_mAP']
DIRECTIONS = ('I2T', 'T2I')


def summarize(frame, keys, values):
    grouped = frame.groupby(keys, sort=False, dropna=False)
    stats = grouped[values].agg(['mean', 'std'])  # pandas sample std, undefined for R0
    stats.columns = ['_'.join(pair) for pair in stats.columns]
    stats.insert(0, 'runs', grouped.size())
    return stats.reset_index()


def active(frame):
    return frame.loc[frame.branch.eq(frame.method.map(ACTIVE))]


def exact_join(left, right, keys):
    joined = left.merge(right, on=keys, validate='one_to_one')
    if len(joined) != len(left) or len(joined) != len(right):
        raise ValueError(f'Incomplete key match on {keys}')
    return joined


def spectral_stats(decomposition):
    power = decomposition['singular_values'] ** 2
    ratio = power / power.sum() if power.any() else np.zeros_like(power)
    p = ratio[ratio > 0]
    rank = float(np.exp(-np.dot(p, np.log(p)))) if p.size else 0.
    d = decomposition['dimension_std']
    stats = dict(mean=d.mean(), std=d.std(), min=d.min(), p10=np.percentile(d, 10),
                 median=np.median(d), p90=np.percentile(d, 90), max=d.max(),
                 collapsed_dims_1e3=int((d < 1e-3).sum()),
                 collapsed_dims_1e2=int((d < 1e-2).sum()))
    return rank, ratio, stats


def class_distances(v, t, positive, masks):
    high, low = masks['high_frequency'], masks['low_frequency']
    groups = {k: m for k, m in masks.items() if k != 'all'}
    groups.update(only_high_frequency=high & ~low, only_low_frequency=low & ~high,
                  both_high_and_low=high & low)
    n = len(v)
    i, j = np.triu_indices(n, 1)
    known = positive.any(1)
    disjoint = known[i] & known[j] & ~(positive[i] & positive[j]).any(1)
    paired = 1 - (v * t).sum(1)
    for modality, x in [('image', v), ('text', t)]:
        matrix = np.clip(1 - x.astype(float) @ x.T, 0, 2)
        np.fill_diagonal(matrix, 0)
        others = matrix.sum(1) / (n - 1)
        distance = matrix[i, j]
        for group, keep in groups.items():
            within = keep[i] & keep[j]
            # Unordered pairs, including disjoint diagnoses inside a broad group.
            between = disjoint & (keep[i] | keep[j])
            intra = distance[within].mean() if within.any() else np.nan
            inter = distance[between].mean() if between.any() else np.nan
            yield dict(modality=modality, group=group,
                       group_type='disease' if group in LABELS else 'frequency_group',
                       positive_samples=keep.sum(), within_pairs=within.sum(), between_pairs=between.sum(),
                       comorbidity_fraction=(positive[keep].sum(1) > 1).mean() if keep.any() else np.nan,
                       within_cosine_distance=intra, between_cosine_distance=inter,
                       within_between_ratio=intra / inter if inter > 0 else np.nan,
                       mean_distance_to_all_others=others[keep].mean() if keep.any() else np.nan,
                       mean_paired_cosine_distance=paired[keep].mean() if keep.any() else np.nan)


def align_queries(distances, queries):
    """Expand each study into both directions and match by ID even for shuffled CSVs."""
    keys = RUN + ['direction', 'query_id']
    extra_cols = [c for c in ['high_frequency', 'low_frequency'] if c in queries.columns]
    expected = distances.merge(pd.DataFrame({'direction': DIRECTIONS}), how='cross')
    merged = exact_join(expected, queries[keys + ['patient_id', 'rank', 'AP'] + extra_cols], keys)
    if not merged.patient_id_x.equals(merged.patient_id_y):
        raise ValueError('Patient mismatch in query table')
    merged = merged.rename(columns={'patient_id_x': 'patient_id'}).drop(columns='patient_id_y')
    if not merged.prompts.isin([1, 5]).all():
        raise ValueError('Unexpected prompt count')
    join_keys = ['method', 'training_seed'] + [c for c in ['branch', 'split'] if c in merged.columns] + [
        'direction', 'query_id', 'patient_id'] + extra_cols
    parts = [merged[merged.prompts == p].drop(columns='prompts').rename(
        columns={k: f'{k}_{p}' for k in ['rank', 'AP', 'paired_dist']}) for p in (1, 5)]
    result = exact_join(*parts, join_keys)
    for k in ['rank', 'AP', 'paired_dist']:
        result['delta_' + k] = result[k + '_5'] - result[k + '_1']
    for name, sign in [('closer', -1), ('farther', 1)]:
        for outcome, change in [('improved', -1), ('worse', 1)]:
            result[f'{name}_and_{outcome}'] = ((sign * result.delta_paired_dist > 0)
                                               & (change * result.delta_rank > 0))
    return result.rename(columns={'training_seed': 'seed'})


def correlations(frame):
    for method, part in frame.groupby('method', sort=False):
        for direction, rows in [*part.groupby('direction'), ('BOTH', part)]:
            x = rows.delta_paired_dist
            better = rows.delta_rank < 0
            stats = dict(method=method, direction=direction, n=len(rows),
                         mean_delta_paired_dist=x.mean(), mean_delta_rank=rows.delta_rank.mean(),
                         mean_delta_AP=rows.delta_AP.mean(), frac_dist_decreased=(x < 0).mean(),
                         frac_rank_improved=better.mean(),
                         frac_rank_improved_given_closer=better[x < 0].mean())
            for name in ['delta_rank', 'delta_AP']:
                y = rows[name]
                defined = x.nunique() > 1 and y.nunique() > 1
                stats['pearson_dist_vs_' + name] = x.corr(y) if defined else np.nan
                stats['spearman_dist_vs_' + name] = x.rank().corr(y.rank()) if defined else np.nan
            yield stats


def retrieval_tables(metrics):
    keys = RUN + ['group']
    means = metrics.groupby(keys, sort=False, dropna=False)[RECALL].mean().reset_index()
    wide = means.loc[means.group == 'all', RUN].copy()
    for group in ['all', 'high_frequency', 'low_frequency']:
        part = means.loc[means.group == group, RUN + RECALL]
        wide = exact_join(wide, part.rename(columns={k: f'{group}_bidir_{k}' for k in RECALL}), RUN)
    for direction in DIRECTIONS:
        part = metrics.loc[(metrics.group == 'all') & (metrics.direction == direction),
                           RUN + ['R@5', 'mAP']]
        wide = exact_join(wide, part.rename(columns={k: f'all_{direction}_{k}' for k in ['R@5', 'mAP']}), RUN)
    return wide, means[keys + ['R@5', 'mAP']].rename(columns={'R@5': BIDIR[0], 'mAP': BIDIR[1]})


def paired_delta(after, before, keys, values):
    left, right = [f.set_index(keys, verify_integrity=True)[values] for f in (after, before)]
    if not left.index.sort_values().equals(right.index.sort_values()):
        raise ValueError('Unmatched paired comparison')
    return (left - right.reindex(left.index)).reset_index()


def h1_table(classes, retrieval):
    data = active(classes).merge(retrieval, on=RUN + ['branch', 'group'], how='left', validate='many_to_one')
    values = DISTANCES + BIDIR
    rows = []
    for a, b in [('B', 'A'), ('D', 'C')]:
        d = paired_delta(data[data.method == a], data[data.method == b], ['training_seed'] + CLASS, values)
        rows.append(d.assign(comparison=f'{a} - {b}'))
    names = {k: 'delta_' + k for k in values}
    return summarize(pd.concat(rows).rename(columns=names), ['comparison'] + CLASS, list(names.values()))


def h2_table(geometry, retrieval, values):
    data = geometry[geometry.prompts == 1].merge(
        retrieval[retrieval.group == 'all'].drop(columns='group'), on=RUN + ['branch'],
        how='left', validate='one_to_one')
    values = values + BIDIR
    groups = summarize(data, SETTING, values)
    groups['row_type'] = 'summary'
    groups['comparison'] = groups.method + ' (' + groups.branch + ')'
    rows = []
    for method, baseline in [('C', 'A'), ('D', 'B')]:
        shared = data[(data.method == method) & (data.branch == 'shared')]
        private = data[(data.method == method) & (data.branch == 'private')]
        for a, b, label in [(shared, data[data.method == baseline], f'{method}_shared - {baseline}'),
                            (private, shared, f'{method}_private - {method}_shared')]:
            d = paired_delta(a, b, ['training_seed', 'prompts'], values)
            rows.append(d.assign(comparison=label))
    deltas = summarize(pd.concat(rows), ['comparison', 'prompts'], values)
    return pd.concat([groups, deltas.assign(row_type='delta')], ignore_index=True)


def h3_table(aligned):
    values = ['alignment_squared_l2', 'paired_cosine_distance', 'modality_gap', 'text_uniformity',
              'text_energy_top10', 'text_dimensions_90', 'text_effective_rank', 'text_mean_dimension_std',
              'R@5', 'mAP']
    data = aligned.rename(columns={f'all_bidir_{k}': k for k in values[-2:]})
    keys = ['method', 'training_seed']
    one, five = [data.loc[data.prompts == p, keys + values] for p in (1, 5)]
    delta = paired_delta(five, one, keys, values)
    combined = exact_join(one.rename(columns={k: k+'_1' for k in values}),
                          five.rename(columns={k: k+'_5' for k in values}), keys)
    combined = exact_join(combined, delta.rename(columns={
        k: ('delta_' if k in values[-2:] else 'delta_5_minus_1_') + k for k in values}), keys)
    return summarize(combined, ['method'], [k for k in combined if k not in keys])

def check_retrieval(root, distances, cache, masks):
    metrics = pd.read_csv(root / 'metrics.csv', dtype={'seed': 'Int64'})
    queries = pd.read_csv(root / 'query_ranks.csv', dtype={'seed': 'Int64'},
                          usecols=['method', 'seed', 'split', 'prompts', 'direction', 'query_id',
                                   'patient_id', 'rank', 'AP', 'correct_id',
                                   'high_frequency', 'low_frequency'])
    for table in (metrics, queries):
        if not table.split.eq('val').all():
            raise ValueError('Expected val retrieval only')
        table.rename(columns={'seed': 'training_seed'}, inplace=True)
    if not queries.correct_id.equals(queries.query_id) or not queries['rank'].isin(range(1, 501)).all():
        raise ValueError('Invalid Step 2 target or rank')
    np.testing.assert_allclose(queries.AP, 1 / queries['rank'], atol=1e-12, rtol=0)
    paired = align_queries(distances, queries)
    if len(paired) != 13000:
        raise ValueError('Incomplete H3 query pairs')
    # Cross-check Step 2 tables against each other in the fixed study order.
    keys = RUN + ['direction']
    rows = []
    for key, part in queries.groupby(keys, dropna=False):
        rank = part.set_index('query_id').loc[cache['study_id'], 'rank'].to_numpy()
        rows.extend(group_metrics(rank, masks, **dict(zip(keys, key))))
    reference = pd.DataFrame(rows).astype({'training_seed': 'Int64'})
    matched = exact_join(metrics, reference, keys + ['group', 'queries'])
    for k in RECALL:
        np.testing.assert_allclose(matched[k+'_x'], matched[k+'_y'], atol=1e-12, rtol=0, equal_nan=False)
    return paired, retrieval_tables(metrics)


def check_geometry(c, geometry):
    old = pd.read_csv(results(c, 'geometry/metrics.csv'), dtype={'training_seed': 'Int64'})
    old.rename(columns={'seed': 'geometry_seed'}, inplace=True)
    joined = exact_join(geometry[geometry.prompts == 1], old, ['method', 'training_seed', 'branch', 'split'])
    diffs = {}
    for k in old.select_dtypes('number'):
        if k == 'training_seed':
            continue
        diffs[k] = max_diff(joined[k+'_x'].to_numpy(), joined[k+'_y'].to_numpy(), 1e-5)
    return diffs


def max_diff(x, y, tolerance):
    np.testing.assert_allclose(x, y, atol=tolerance, rtol=0, equal_nan=False)
    return float(np.abs(x - y).max())


def projections(c, cache, audit, source):
    for method, branch in ACTIVE.items():
        for seed in ([None] if method == 'R0' else c['training']['seeds']):
            folder = 'frozen' if seed is None else f'seed_{seed}'
            name = f'{method}/{folder}'
            if seed is not None:
                path = run_dir(c, method, seed) / 'model.pt'
                digest = sha256(path)
                state = torch.load(path, map_location='cpu', weights_only=True)
                if digest != source['models'][name] or state['config_sha256'] != audit['config_sha256']:
                    raise ValueError('Checkpoint mismatch: ' + name)
                audit['models'][name] = digest
            head = load_head(c, method, seed, 'cpu')
            key = dict(method=method, training_seed=seed, branch=branch, split='val')
            for p in (1, 5):
                v, t = transform_cache(cache, head, 'cpu', p)
                if p == 1:
                    original = v.copy()
                else:
                    audit['prompt_image_max_abs_diff'][name] = max_diff(original, v, 1e-7)
                path = results(c, 'evaluation', 'val', name, f'prompts_{p}', 'features.npz')
                with np.load(path, allow_pickle=False) as saved:
                    for field in ['study_id', 'patient_id']:
                        if not np.array_equal(cache[field], saved[field]):
                            raise ValueError(f'Cached {field} order mismatch: {name}')
                    audit['feature_max_abs_diff'][f'{name}/prompts_{p}'] = {
                        k: max_diff(x, saved[k], 1e-5) for k, x in [('image_feature', v), ('text_feature', t)]}
                yield dict(key, prompts=p), v, t
            if branch == 'shared':
                yield dict(key, prompts=1, branch='private'), *transform_cache(cache, head, 'cpu', 1, 'private')


def compute(c, cache, masks, audit, source):
    geo, classes, curves, dimensions, distances = [], [], [], [], []
    positive = (cache['labels'] == 1) & (cache['mask'] == 1)
    for key, v, t in projections(c, cache, audit, source):
        row, decompositions = space_statistics(v, t, cache['labels'], cache['mask'],
                                              c['seed'], c['geometry']['uniformity_pairs'])
        row.pop('class_distances')
        row['geometry_seed'] = row.pop('seed')
        for modality, decomposition in decompositions.items():
            rank, ratio, stats = spectral_stats(decomposition)
            row[modality+'_effective_rank'] = rank
            for k in ['min', 'p10', 'median', 'p90', 'max']:
                row[f'{modality}_{k}_dimension_std'] = stats[k]
            row[modality+'_collapsed_dims_1e3'] = stats['collapsed_dims_1e3']
            dimensions.append(dict(**key, modality=modality, **stats))
            curves.append(pd.DataFrame(dict(**key, modality=modality, component=np.arange(1, len(ratio)+1),
                                            singular_value=decomposition['singular_values'],
                                            explained_variance_ratio=ratio,
                                            cumulative_energy=decomposition['cumulative_energy'])))
        geo.append({**key, **row})
        if key['prompts'] == 1:
            classes.extend({**key, **item} for item in class_distances(v, t, positive, masks))
        if key['branch'] != 'private':
            distances.append(pd.DataFrame(dict(**key, query_id=cache['study_id'], patient_id=cache['patient_id'],
                                               paired_dist=1 - (v*t).sum(1))))
    def frame(rows):
        return pd.DataFrame(rows).astype({'training_seed': 'Int64'})

    return (frame(geo), frame(classes), frame(pd.concat(curves, ignore_index=True)), frame(dimensions),
            frame(pd.concat(distances, ignore_index=True)))


def generate(c):
    root = ROOT / 'outputs' / 'Step2' / 'val'
    dest = ROOT / 'outputs' / 'Step4'
    with Runtime() as timer:
        start = time.process_time()
        if c['geometry']['split'] != 'val':
            raise ValueError('Group 5 requires fixed val')
        cache = load_cache(c, 'val')
        masks = group_masks(c, cache)
        if any(len(np.unique(cache[k])) != 500 or len(cache[k]) != 500 for k in ['study_id', 'patient_id']):
            raise ValueError('Expected 500 distinct validation studies and patients')
        np.testing.assert_array_equal(pd.read_csv(root/'candidate_order.csv').candidate_id, cache['study_id'])
        source = json.loads((root/'audit.json').read_text(encoding='utf-8-sig'))
        audit = dict(split='val', samples=500, config_sha256=sha256(c['_config_path']),
                     val_cache_sha256=sha256(output(c, 'features/val.npz')), models={},
                     step2_sha256={k: sha256(root/k) for k in ['metrics.csv', 'query_ranks.csv']},
                     prompt_image_max_abs_diff={}, feature_max_abs_diff={})
        if (source['split'], source['config'], source['cache']) != ('val', audit['config_sha256'],
                                                                    audit['val_cache_sha256']):
            raise ValueError('Step 2 provenance mismatch')
        geo, classes, curves, dims, distances = compute(c, cache, masks, audit, source)
        diffs = check_geometry(c, geo)
        audit.update(geometry_max_abs_diff=max(diffs.values()), geometry_by_column=diffs)
        paired, (wide, retrieval) = check_retrieval(root, distances, cache, masks)
        aligned = exact_join(active(geo), wide, RUN)
        retrieval['branch'] = retrieval.method.map(ACTIVE)
        values = [k for k in geo if k not in SETTING + ['split', 'training_seed', 'geometry_seed']]
        metric_values = [k for k in values if k not in ['samples', 'dimension', 'uniformity_pairs']]
        class_values = ['positive_samples', 'comorbidity_fraction', 'within_pairs', 'between_pairs'] + DISTANCES
        tables = {
            'geometry_by_seed': geo,
            'geometry_summary': summarize(geo, SETTING, values),
            'shared_private_comparison': h2_table(geo, retrieval, metric_values),
            'class_distances_by_seed': classes,
            'class_distances_summary': summarize(classes, ['method', 'branch'] + CLASS, class_values),
            'h1_class_distance_deltas': h1_table(classes, retrieval),
            'h3_prompt_geometry': h3_table(aligned),
            'h3_query_distance_rank': paired,
            'h3_query_correlation_summary': pd.DataFrame(correlations(paired)),
            'geometry_retrieval_aligned': aligned,
            'geometry_retrieval_summary': summarize(aligned, SETTING, values + [k for k in wide if k not in RUN]),
            'svd_curves': curves,
            'dimension_std_summary': dims,
        }
        audit.update(rows={name: len(table) for name, table in tables.items()}, checks_passed=True,
                     checks=['fixed_val_and_candidate_order', 'model_config_and_cache', 'prompt_image_identity',
                             'evaluation_features_and_ids', 'original_geometry', 'query_keys_and_patients',
                             'step2_metrics_from_ranks'])
        dest.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(dest / (name+'.csv'), index=False)
        write_json(dest/'audit.json', audit)
    write_json(dest/'runtime.json', dict(split='val', runs=len(geo), cpu_seconds=time.process_time()-start,
                                        **timer.record()))
    print(f'PASS: {len(geo)} geometry runs, {len(aligned)} retrieval settings, {len(paired)} paired queries')
