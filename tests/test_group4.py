import unittest

import numpy as np

from mimic_pipeline.group4 import paired, rank_top5
from mimic_pipeline.retrieval_analysis import transitions
import pandas as pd


class StepTwoTests(unittest.TestCase):
    def test_top5_ties_and_directions(self):
        matrix = np.ones((6, 6))
        matrix[0, 5] = 2
        for scores in (matrix, matrix.T):
            rank, top, values = rank_top5(scores)
            for i, row in enumerate(scores):
                order = sorted(range(6), key=lambda j: -row[j])
                self.assertEqual(order[:5], top[i].tolist())
                self.assertEqual(order.index(i)+1, rank[i])
                np.testing.assert_array_equal(values[i], row[order[:5]])

    def test_prompt_turnover(self):
        a = pd.DataFrame(dict(seed=[42,42],direction='I2T',query_id=[1,6],rank=[1,6],
                              **{f'top{k}_id':k for k in range(1,6)}))
        b = a.assign(rank=[6,1],top1_id=6)
        result = transitions(a,b)
        self.assertEqual((result['gained'], result['lost']), (1,1))
        self.assertAlmostEqual(result['overlap'], .8)
        with self.assertRaises(ValueError):
            transitions(a,b.iloc[::-1])

    def test_overlap_and_paired_differences(self):
        masks = dict(all=np.ones(3, bool), high_frequency=np.array([True, True, False]),
                     low_frequency=np.array([False, True, True]))
        scores = {(m, p): np.full((1 if m == 'R0' else 3, 2, 3), 9)
                  for m in ['R0', 'A', 'B', 'C', 'D'] for p in (1, 5)}
        scores['B', 1][:, :, :2] = 1
        table = paired(scores, masks, 100, 42)
        delta = table[table.metric == 'R@5'].set_index(['comparison', 'group']).delta
        self.assertAlmostEqual(delta['B-A', 'high-low'], .5)
        self.assertAlmostEqual(delta['B 5-1', 'all'], -2/3)
        self.assertEqual(delta['D-B', 'low_frequency'], -.5)
        self.assertEqual(delta['R0 5-1', 'all'], 0)
