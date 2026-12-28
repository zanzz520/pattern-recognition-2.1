"""Audit the three-seed budget runs and prepare a local report-review sheet."""
from collections import Counter, defaultdict
import csv
import gzip
import json

import numpy as np
import pandas as pd

from .common import manifest_path, results, sha256, write_json
from .prompt_scoring import conflict_flags, write_conflicts


STRATEGIES = ('top20', 'conflict_first20')
DIRECTIONS = ('I2T', 'T2I')
REVIEW_LABELS = ('near_equivalent', 'different', 'unclear')


def prepare_review(config, cache):
    base = results(config, 'group3')
    evidence = base / 'budget_evidence'
    train_hash = sha256(evidence / 'features/train.npz')
    config_path = evidence / 'delivery_config.json'
    config_hash = sha256(config_path)
    source_config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    if sha256(manifest_path(config)) != source_config['expected_manifest_sha256']:
        raise ValueError('Fixed-budget evidence uses another data manifest')
    if any(source_config[key] != config[key] for key in ('seed', 'training', 'mining')):
        raise ValueError('Fixed-budget evidence uses another experimental protocol')
    with np.load(evidence / 'features/train.npz') as original:
        for key in ('study_id', 'patient_id', 'labels', 'mask'):
            if not np.array_equal(original[key], cache[key]):
                raise ValueError(f'Budget evidence uses another training split: {key}')
        details = conflict_flags(config, original, details=True, prompt_path=evidence / 'features/disease_prompts.npz')
        write_conflicts(config, original, details, base / 'fixed_budget_prompt_scoring')

    train_ids = set(cache['study_id'])
    rng = np.random.default_rng(config['seed'])
    visited = set()
    samples = []
    budget_rows = []
    review_allocations = ((4, 3), (3, 4), (3, 3))
    for seed, allocations in zip(config['training']['seeds'], review_allocations, strict=True):
        folder = evidence / f'seed_{seed}'
        pools = {selection: set() for selection in STRATEGIES}
        with (folder / 'negatives.csv').open(encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                query, candidate = int(row['query_id']), int(row['candidate_id'])
                if query not in train_ids or candidate not in train_ids or query == candidate:
                    raise ValueError('Fixed-budget candidate outside the training split')
                pools[row['selection']].add((row['direction'], query, candidate))
        edge_difference = len(pools['top20'] ^ pools['conflict_first20'])
        if edge_difference:
            raise ValueError('This paired review requires the identical candidates of the delivered zero-conflict runs')

        runtimes = []
        for strategy in STRATEGIES:
            run = evidence / 'training' / 'B' / f'seed_{seed}_{strategy}'
            record = json.loads((run / 'runtime.json').read_text(encoding='utf-8'))
            if (record['seed'], record['hard_source'], record['config_sha256'], record['train_cache_sha256']) != (
                seed, strategy, config_hash, train_hash,
            ):
                raise ValueError(f'Budget evidence provenance mismatch: {run}')
            runtimes.append(record)
        counts = Counter()
        overlaps = Counter()
        by_query = {direction: defaultdict(set) for direction in DIRECTIONS}
        logs = [evidence / 'training' / 'B' / f'seed_{seed}_{strategy}' / 'training_negatives.csv.gz'
                for strategy in STRATEGIES]
        with (gzip.open(logs[0], 'rt', encoding='utf-8') as first,
              gzip.open(logs[1], 'rt', encoding='utf-8') as second):
            for left, right in zip(csv.DictReader(first), csv.DictReader(second), strict=True):
                direction = left['direction']
                query, candidate = int(left['query_id']), int(left['candidate_id'])
                if left != right or (direction, query, candidate) not in pools['top20']:
                    raise ValueError('Weighted negatives differ across the paired budget runs')
                if float(left['weight']) != config['mining']['hard_weight']:
                    raise ValueError('Unexpected weight in the budget evidence')
                counts[direction] += 1
                overlap = left['known_positive_overlap']
                if overlap not in ('True', 'False'):
                    raise ValueError('Weighted-negative log does not contain a boolean overlap flag')
                overlaps[direction] += overlap == 'True'
                by_query[direction][query].add(candidate)

        n = counts.total()
        for strategy, record in zip(STRATEGIES, runtimes, strict=True):
            rate = overlaps.total() / n
            if record['hard_negative_count'] != n or not np.isclose(record['hard_negative_label_overlap_rate'], rate):
                raise ValueError('Training log and budget run summary disagree')
            for direction in ('both', *DIRECTIONS):
                occurrences = n if direction == 'both' else counts[direction]
                overlap = overlaps.total() if direction == 'both' else overlaps[direction]
                edges = len(pools[strategy]) if direction == 'both' else sum(
                    edge[0] == direction for edge in pools[strategy]
                )
                budget_rows.append({'seed': seed, 'strategy': strategy, 'direction': direction,
                                    'candidate_edges': edges, 'candidate_edge_difference': edge_difference,
                                    'weighted_occurrences': occurrences, 'label_overlap_occurrences': overlap,
                                    'label_overlap_rate': overlap / occurrences,
                                    'val_bidirectional_R@5': record['best_val_R5']})

        for direction, count in zip(DIRECTIONS, allocations, strict=True):
            candidates = by_query[direction]
            chosen = rng.choice(sorted(candidates.keys() - visited), size=count, replace=False)
            for query in chosen:
                candidate = rng.choice(sorted(candidates[query]))
                samples.append({'seed': seed, 'direction': direction,
                                'query_id': int(query), 'candidate_id': int(candidate)})
                visited.add(query)

    base.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(budget_rows).to_csv(base / 'budget_comparison.csv', index=False)
    review = pd.DataFrame(samples)
    reports = pd.read_csv(manifest_path(config), usecols=['study_id', 'report']).set_index('study_id')['report']
    review['query_report'] = review['query_id'].map(reports)
    review['candidate_report'] = review['candidate_id'].map(reports)
    review_path = base / 'review_20.csv'
    if review_path.exists():
        previous = pd.read_csv(review_path, keep_default_na=False, encoding='utf-8-sig')
        if not review.equals(previous[review.columns]):
            raise ValueError('Existing review sheet belongs to a different sample')
        labels = previous['adjudication']
        if not labels.isin((*REVIEW_LABELS, '')).all():
            raise ValueError('Unknown adjudication in the review sheet')
    else:
        review['adjudication'] = ''
        review['reviewer_note'] = ''
        review.to_csv(review_path, index=False, encoding='utf-8-sig')
        labels = review['adjudication']

    counts = labels.value_counts()
    pending = int(counts.get('', 0))
    near, different, unclear = (int(counts.get(label, 0)) for label in REVIEW_LABELS)
    summary = {'status': 'awaiting_review' if pending else 'complete', 'samples': len(review),
               'configuration_sha256': config_hash, 'train_cache_sha256': train_hash,
               'sample_unit': 'distinct training queries across 3 seeds and 2 directions; one actual weighted negative per query',
               'shared_by_both_strategies': True, 'near_equivalent': near, 'different': different,
               'unclear': unclear, 'pending': pending, 'decidable_reviewed': near + different,
               'false_negative_fraction': near / (near + different) if near + different else None}
    write_json(base / 'review_status.json', summary)
    print(f'Budget comparison saved, {pending} of {len(review)} review items awaiting human adjudication')
