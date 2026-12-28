"""Synthetic reporting checks; no private dataset or torch dependency."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from PIL import Image

from mimic_pipeline.group5_report import (bidirectional_summary, expand_tables,
                                          render_docx, unique_row, validate_queries)


class Group5ReportTests(unittest.TestCase):
    def test_bidirectional_std_uses_seed_pairs_not_direction_std(self):
        rows = []
        for method, seed, values in [('A', 42, (0., 1.)), ('A', 43, (1., 0.)),
                                     ('A', 44, (.5, .5)), ('R0', np.nan, (.1, .3))]:
            for direction, value in zip(['I2T', 'T2I'], values):
                rows.append(dict(method=method, seed=seed, prompts=1, group='all',
                                 direction=direction, **{m: value for m in ['R@1', 'R@5', 'R@10', 'mAP']}))
        frame = pd.DataFrame(rows)
        result = bidirectional_summary(frame)
        self.assertEqual(unique_row(result, method='A')['R@5_std'], 0)
        self.assertAlmostEqual(unique_row(result, method='R0')['R@5_mean'], .2)
        self.assertTrue(np.isnan(unique_row(result, method='R0')['R@5_std']))
        with self.assertRaises(ValueError):
            bidirectional_summary(frame.iloc[1:])

    def query_data(self):
        index = pd.DataFrame(dict(study_id=[1, 2], patient_id=[10, 20]))
        queries, pairs = [], []
        for q, patient in zip(index.study_id, index.patient_id):
            for direction in ['I2T', 'T2I']:
                pairs.append(dict(method='R0', seed=np.nan, direction=direction, query_id=q,
                                  split='val', rank_1=2, rank_5=1,
                                  paired_dist_1=.3, paired_dist_5=.2))
                for prompts, rank, score in [(1, 2, .7), (5, 1, .8)]:
                    queries.append(dict(method='R0', seed=np.nan, direction=direction, query_id=q,
                                        patient_id=patient, split='val', prompts=prompts, rank=rank,
                                        AP=1/rank, correct_similarity=score))
        return pd.DataFrame(queries), pd.DataFrame(pairs), index

    def test_queries_join_by_id_not_file_order(self):
        queries, pairs, index = self.query_data()
        validate_queries(queries.iloc[::-1], pairs, index)

    def test_queries_reject_wrong_split_patient_and_missing_record(self):
        queries, pairs, index = self.query_data()
        for bad in [queries.assign(split='test'), queries.assign(patient_id=0), queries.iloc[1:],
                    pd.concat([queries, queries.iloc[:1]])]:
            with self.subTest(rows=len(bad)):
                with self.assertRaises(ValueError):
                    validate_queries(bad, pairs, index)

    def test_queries_reject_wrong_distance_or_rank(self):
        queries, pairs, index = self.query_data()
        for bad in [pairs.assign(rank_5=2), pairs.assign(paired_dist_5=.5)]:
            with self.assertRaises(AssertionError):
                validate_queries(queries, bad, index)

    def test_unique_row_rejects_ambiguous_selection(self):
        with self.assertRaises(ValueError):
            unique_row(pd.DataFrame(dict(method=['A', 'A'])), method='A')

    def test_documents_embed_table_and_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({'指标': ['R@5'], '值': ['1.00 ± 0.20']}).to_csv(root/'case_H1.csv', index=False)
            Image.new('RGB', (100, 50), 'white').save(root/'image.png')
            text = expand_tables('# 标题\n\n{{table:case_H1}}\n\n![案例](image.png)\n\n**结论**正文。', root)
            source = root/'report.md'
            source.write_text(text, encoding='utf-8')
            render_docx(source, root/'report.docx')
            result = Document(root/'report.docx')
            self.assertEqual(result.tables[0].cell(1, 1).text, '1.00 ± 0.20')
            self.assertEqual(len(result.inline_shapes), 1)
            self.assertIn('结论正文。', [p.text for p in result.paragraphs])


if __name__ == '__main__':
    unittest.main()
