"""Synthetic Group 5 checks. No project caches or patient records required."""
import unittest

import numpy as np
import pandas as pd

from mimic_pipeline.geometry import space_statistics
from mimic_pipeline.group5 import (active, align_queries, class_distances, correlations,
                                   paired_delta, spectral_stats, summarize)
from mimic_pipeline.prompt_ensemble import transform_cache


def geometry(x, y):
    labels = np.zeros((len(x), 5), dtype=int)
    return space_statistics(x, y, labels, labels)


class Group5Tests(unittest.TestCase):
    def test_text_only_ensemble(self):
        image = np.eye(4, dtype=np.float32)
        variants = np.stack([image] + [np.tile(image[0], (4, 1))] * 4)
        cache = dict(image_feature=image, text_prompt_features=variants)
        one, five = [geometry(*transform_cache(cache, None, 'cpu', p))[0] for p in (1, 5)]
        for k in one:
            if k.startswith('image_'):
                self.assertEqual(one[k], five[k])
        for k in ['paired_cosine_distance', 'modality_gap']:
            self.assertGreater(five[k], one[k])

    def test_spectrum(self):
        for x, rank, collapsed in [(np.array([[1., 0], [-1., 0]]), 1, 1),
                                   (np.vstack([np.eye(2), -np.eye(2)]), 2, 0)]:
            effective, ratio, stats = spectral_stats(geometry(x, x)[1]['image'])
            self.assertAlmostEqual(effective, rank)
            self.assertAlmostEqual(ratio.sum(), 1)
            self.assertEqual(stats['collapsed_dims_1e3'], collapsed)

    def test_summary_and_active_branches(self):
        frame = pd.DataFrame(dict(method=['R0'] + ['C'] * 4,
                                  branch=['base'] + ['shared'] * 3 + ['private'],
                                  training_seed=[None, 42, 43, 44, 42], value=[4, 1, 2, 3, 100]))
        stats = summarize(active(frame), ['method'], ['value']).set_index('method')
        self.assertTrue(np.isnan(stats.loc['R0', 'value_std']))
        self.assertEqual(stats.loc['C', 'runs'], 3)
        self.assertEqual(stats.loc['C', 'value_mean'], 2)
        self.assertEqual(stats.loc['C', 'value_std'], 1)
        shared = active(frame).iloc[1:]
        delta = paired_delta(shared.iloc[::-1], shared, ['training_seed'], ['value'])
        self.assertTrue(delta.value.eq(0).all())

    def test_groups_and_disjoint_pairs(self):
        positive = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], dtype=bool)
        masks = dict(high_frequency=positive[:, 0], low_frequency=positive[:, 1])
        x = np.array([[1., 0], [0, 1], [-1, 0], [1, 0]])
        rows = {r['group']: r for r in class_distances(x, x, positive, masks) if r['modality'] == 'image'}
        high = rows['high_frequency']
        self.assertEqual(high['positive_samples'], 2)
        self.assertEqual(high['comorbidity_fraction'], .5)
        self.assertEqual(high['within_pairs'], 1)
        self.assertEqual(high['between_pairs'], 1)
        self.assertEqual(high['between_cosine_distance'], 2)
        self.assertEqual(high['within_between_ratio'], .5)
        self.assertEqual(high['mean_distance_to_all_others'], 1)
        self.assertEqual(rows['both_high_and_low']['between_pairs'], 0)
        self.assertEqual(rows['only_low_frequency']['positive_samples'], 1)
        self.assertAlmostEqual(rows['only_low_frequency']['mean_distance_to_all_others'], 5/3)

    def test_query_join_and_correlations(self):
        distances, ranks = [], []
        for p in (1, 5):
            for i in range(3):
                key = dict(method='R0', training_seed=None, prompts=p, query_id=i, patient_id=i+10)
                distances.append(dict(**key, branch='base', split='val', paired_dist=1 if p == 1 else i))
                for direction in ('I2T', 'T2I'):
                    rank = 2 if p == 1 else i+1
                    ranks.append(dict(**key, direction=direction, rank=rank, AP=1/rank, source_rank=3,
                                      high_frequency=(i == 0), low_frequency=(i == 2)))
        d, q = pd.DataFrame(distances), pd.DataFrame(ranks[::-1])
        paired = align_queries(d, q)
        self.assertEqual(len(paired), 6)
        self.assertTrue({'branch', 'split', 'high_frequency', 'low_frequency'}.issubset(paired.columns))
        self.assertFalse(any(c.endswith('_x') or c.endswith('_y') for c in paired.columns))
        self.assertEqual(paired.closer_and_improved.sum(), 2)
        self.assertEqual(paired.farther_and_worse.sum(), 2)
        stats = {r['direction']: r for r in correlations(paired)}
        self.assertEqual(stats['I2T']['n'], 3)
        both = stats['BOTH']
        self.assertEqual(both['n'], 6)
        self.assertAlmostEqual(both['frac_rank_improved'], 1/3)
        self.assertEqual(both['frac_rank_improved_given_closer'], 1)
        self.assertAlmostEqual(both['pearson_dist_vs_delta_rank'], 1)
        self.assertAlmostEqual(both['spearman_dist_vs_delta_AP'], -1)
        for bad in [q.iloc[1:], pd.concat([q, q.iloc[:1]]), q.assign(patient_id=-1)]:
            with self.assertRaises(ValueError):
                align_queries(d, bad)
