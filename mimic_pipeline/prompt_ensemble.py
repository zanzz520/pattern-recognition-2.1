"""Frozen prompt projection and test-time text aggregation."""
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd


def transform_cache(cache, head, device, prompts=1, branch='shared', *, variant=None):
    """Project cached features through ``head`` and return image/text embeddings.

    For the 5-prompt ensemble, each text variant is projected and L2-normalized
    first, then averaged, then normalized once more (never average raw features
    before the head). ``branch`` selects shared vs private heads for C / D.
    """
    if prompts not in [1, 5]:
        raise ValueError('Use one or five prompt variants')
    if variant is not None and (prompts != 1 or variant not in range(5)):
        raise ValueError('A single variant must be between 0 and 4')
    variants = cache['text_prompt_features']
    offset = 0 if variant is None else variant
    if variants.shape[0] < offset + prompts:
        raise ValueError('Missing prompt variants: rerun extract_features for this split')

    with torch.inference_mode():
        image = torch.as_tensor(cache['image_feature'], device=device)
        texts = torch.as_tensor(variants[offset:offset + prompts], device=device)
        if head is None:
            visual = image
            projected_texts = texts
        else:
            image_head = head.image_private if branch == 'private' else head.image_shared
            text_head = head.text_private if branch == 'private' else head.text_shared
            visual = F.normalize(image_head(image), dim=-1)
            projected_texts = F.normalize(text_head(texts), dim=-1)
        textual = F.normalize(projected_texts.mean(0), dim=-1)

    return visual.cpu().numpy(), textual.cpu().numpy()


def paired_prompt_effects(directory, cache, methods, seeds, iterations, resampling_seed):
    """Compare one and five prompts within a method on the same patients."""
    study_ids = cache['study_id']
    patient_ids = cache['patient_id']
    if len(np.unique(patient_ids)) != len(study_ids):
        raise ValueError('Paired resampling expects exactly one study per patient')

    n = len(study_ids)
    draws = np.random.default_rng(resampling_seed).integers(0, n, size=(iterations, n))
    query_index = pd.MultiIndex.from_product([['I2T', 'T2I'], study_ids], names=['direction', 'query_id'])
    statistics = []
    comparisons = []
    query_tables = []
    for method in methods:
        hit_differences = []
        rank5 = []
        distances = []
        for seed in ([None] if method == 'R0' else seeds):
            folder = directory / method / ('frozen' if seed is None else f'seed_{seed}')
            single = folder / 'prompts_1'
            ensemble = folder / 'prompts_5'
            with np.load(single / 'features.npz') as before, np.load(ensemble / 'features.npz') as after:
                if not np.array_equal(before['image_feature'], after['image_feature']):
                    raise ValueError(f'Image features differ by prompt count: {folder}')
            queries = []
            for path in (single, ensemble):
                order = pd.read_csv(path / 'candidate_order.csv')['candidate_id'].to_numpy()
                if not np.array_equal(order, study_ids):
                    raise ValueError(f'Candidate order differs from the fixed split: {path}')
                table = pd.read_csv(path / 'query_ranks.csv', index_col=['direction', 'query_id'])
                if not table.index.equals(query_index) or not np.array_equal(table['correct_id'], np.tile(study_ids, 2)):
                    raise ValueError(f'Query order or correct item differs from the fixed split: {path}')
                queries.append(table)
            before, after = queries
            hits_before = (before['rank'].to_numpy().reshape(2, n) <= 5).mean(axis=0)
            hits_after = (after['rank'].to_numpy().reshape(2, n) <= 5).mean(axis=0)
            difference = hits_after - hits_before
            hit_differences.append(difference)
            rank5.append((hits_before.mean(), hits_after.mean()))
            distance_before = 1 - before['correct_similarity'].to_numpy().reshape(2, n)[0]
            distance_after = 1 - after['correct_similarity'].to_numpy().reshape(2, n)[0]
            distances.append((distance_before.mean(), distance_after.mean()))
            lower, upper = np.quantile(difference[draws].mean(axis=1), [.025, .975])
            statistics.append({'method': method, 'seed': seed, 'patients': n,
                               'R@5_1': hits_before.mean(), 'R@5_5': hits_after.mean(),
                               'delta': difference.mean(), 'lower_95': lower, 'upper_95': upper,
                               'paired_cosine_distance_1': distance_before.mean(),
                               'paired_cosine_distance_5': distance_after.mean()})
            query_tables.append(pd.DataFrame({
                'method': method, 'seed': seed, 'patient_id': patient_ids, 'study_id': study_ids,
                'I2T_rank_1': before['rank'].to_numpy()[:n], 'I2T_rank_5': after['rank'].to_numpy()[:n],
                'T2I_rank_1': before['rank'].to_numpy()[n:], 'T2I_rank_5': after['rank'].to_numpy()[n:],
                'paired_cosine_distance_1': distance_before, 'paired_cosine_distance_5': distance_after,
            }))
        rank5 = np.asarray(rank5)
        by_seed = np.asarray(hit_differences).mean(axis=1)
        patient_difference = np.asarray(hit_differences).mean(axis=0)
        lower, upper = np.quantile(patient_difference[draws].mean(axis=1), [.025, .975])
        distance_1, distance_5 = np.mean(distances, axis=0)
        comparisons.append({'method': method, 'patients': n, 'runs': len(rank5), 'iterations': iterations,
                            'R@5_1': rank5[:, 0].mean(), 'R@5_5': rank5[:, 1].mean(),
                            'std_R@5_1': rank5[:, 0].std(ddof=1) if len(rank5) > 1 else None,
                            'std_R@5_5': rank5[:, 1].std(ddof=1) if len(rank5) > 1 else None,
                            'delta': patient_difference.mean(),
                            'delta_seed_std': by_seed.std(ddof=1) if len(rank5) > 1 else None,
                            'lower_95': lower, 'upper_95': upper,
                            'paired_cosine_distance_1': distance_1, 'paired_cosine_distance_5': distance_5,
                            'assessment': ('supports' if lower > 0 else
                                           'does_not_support' if upper <= 0 and patient_difference.mean() < 0 else
                                           'inconclusive')})
    return pd.DataFrame(comparisons), pd.DataFrame(statistics), pd.concat(query_tables, ignore_index=True)


